# SEQREF-V07XRC v0.2 -- scripts.v07xr.v07xr_calib
# LIFETIME: KEEP
# =============================================================================
# Purpose: M2 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): training-only
#   calibration for V07XR, computed from the V07XR training volumes only
#   (validation and test volumes never enter). Three stages in one run:
#   (1) CENSUS -- per-column free support over the registered mask-
#       statistics frame (train-mode masks, epoch set {0}) restricted to
#       the training slices; Kish effective cluster counts per column.
#       ACCEPTANCE (v0.2, frozen before any host census; reviewer
#       2026-12-01): every non-centre column needs Kish n_eff >= 817,
#       i.e. ceil((kappa* - 1) / (4 eps^2)) with kappa* = 10 and eps =
#       0.0525 (the historical 900 used eps = 0.05 and cannot be met with
#       ~876 training volumes). Integer form: n_free_raw^2 >= 817 *
#       sum_w2. Any failing column -> BLOCK: the census is published with
#       the failing columns, statistics and spline bound are NOT computed,
#       exit 1. The historical 900 classification is recorded as
#       reference only.
#   (2) STATISTICS -- per-location two-channel Welford moments of F x_norm
#       at free columns over the same frame, finalised by the REGISTERED
#       P4 /2 functions (floor, STRICT-< hits, integer branch rule, applied
#       pair, C7 round-trip). Statistics columns = non-centre columns with
#       positive support (no support threshold applied, see (1)). Location
#       records use the P4 /2 schema, so free_flow_runtime.build_location_
#       index consumes them unchanged.
#   (3) SPLINE BOUND -- IMPL-B rule (q = p99.9 of |u_scaled| scalar,
#       method linear, B = 1.1 q) on the frozen P0S 256-slice subset
#       RESTRICTED TO V07XR TRAINING VOLUMES (P0S slices in validation
#       volumes are excluded and counted), eval-mode masks, standardised
#       with the statistics of (2). Requires the PER-LOCATION branch
#       (registered IMPL-B consumption validity).
#   P0S provenance: the P0S subset (and S_ref) were drawn over all 973
#   pool volumes; the overlap with V07XR validation volumes is recorded.
#   S_ref is not consumed by V07XR training. The retained spline-corpus
#   slices are listed with their identity hash (reviewer 2026-12-01).
# Taxonomy: PASS (exit 0) / BLOCK (exit 1, support criterion failed,
#   facts published) / ERROR (exit 2).
# Reused unchanged (imported): P4 census functions (p4_scaling_stats
#   v0.2), P4 /2 accumulation/finalisation/C7 (p4_scaling_stats2 v0.1),
#   IMPL-B statistic compute_q_b (implb_calibration v0.3), production
#   dataset/masks (fastmri_data), _prepare/_collate (train_base),
#   coordinate maps (residual_decoder), standardisation (free_flow_runtime).
# Fixture-only parameters: `p0s_sha256`, `p0s_value` (synthetic pins) and
#   `n_eff_min` (a synthetic census of a few volumes cannot reach 817);
#   production uses the registered P0S pin and N_EFF_MIN_V07XR. The
#   split-manifest hash is always given on the command line.
# CONVENTION: logger.error + V07XRCError(code); exit 0 PASS / 2 failure.
#   No fallback, no mock, no placeholder, no silent pass.
# Changelog
#   v0.2 (2026-12-01): reviewer decisions after G0a review -- frozen
#     support criterion 817 with BLOCK publication; spline corpus kept as
#     P0S subset restricted to training volumes, now recording the
#     retained (file, slice) list and its sha256.
#   v0.1 (2026-12-01): created under G0a (278 M2).
# =============================================================================
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from seqref_mri.scripts import p4_scaling_stats as p4cs
from seqref_mri.scripts import p4_scaling_stats2 as p4s2
from seqref_mri.scripts import implb_calibration as implb
from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.train_base import _collate, _prepare
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.src import fastmri_data as fdm
from seqref_mri.src import free_flow_runtime as ffr
from seqref_mri.src import residual_decoder as dec

logger = logging.getLogger("seqref_mri.v07xr_calib")

__version__ = "0.2"
__abbr__ = "SEQREF-V07XRC"

SCHEMA = "seqref-v07xr-calib-facts/1"
FACTS_FILE = "v07xr_calib_facts.json"
EPOCH_FRAME = 0                       # registered mask-statistics frame
HISTORICAL_N_EFF_MIN = p4cs.N_EFF_MIN  # 900, reference only
KAPPA_STAR = 10                        # fourth-moment design bound (A5)
EPSILON = Fraction(21, 400)            # 0.0525 relative precision (V07XR)
N_EFF_MIN_V07XR = 817                  # frozen 2026-12-01, before census
EXIT_PASS, EXIT_BLOCK, EXIT_ERROR = 0, 1, 2
StageError = p4cs.StageError           # registered P4/IMPL-B error class


class V07XRCError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRCError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _registered(fn, *a, **k):
    """Registered P4/IMPL-B/runtime functions raise StageError or
    FreeFlowError; re-type both (code preserved)."""
    try:
        return fn(*a, **k)
    except StageError as exc:
        fail(f"P4_{exc.error_code}", exc.reason)
    except ffr.FreeFlowError as exc:
        fail(f"FFR_{getattr(exc, 'code', 'ERROR')}", str(exc))


# ---------------------------------------------------------------------------
# Frame: training slices of the split manifest, located in the dataset
# ---------------------------------------------------------------------------
def training_positions(ds, split: dict) -> list:
    """Dataset positions of every manifest training slice, in manifest
    order. Each (file, slice) must exist exactly once, and the dataset
    position must equal the recorded V02 dataset index (traversal order
    unchanged since V02)."""
    pos = {}
    for k, (path, s) in enumerate(ds.index):
        key = (path.relative_to(ds.data_root).as_posix(), int(s))
        require(key not in pos, "DATASET_DUPLICATE", str(key))
        pos[key] = k
    out = []
    for r in split["train_slices"]:
        key = (r["file"], int(r["slice_index"]))
        require(key in pos, "TRAIN_SLICE_MISSING", str(key))
        require(pos[key] == int(r["v02_dataset_index"]),
                "DATASET_ORDER_CHANGED",
                f"{key}: position {pos[key]} != V02 index "
                f"{r['v02_dataset_index']}")
        out.append(pos[key])
    require(len(set(out)) == len(out), "TRAIN_POSITION_DUPLICATE", "")
    return out


def traverse(data_root: str, split: dict) -> dict:
    """One pass over the training frame (train mode, epoch 0): per-slice
    seed/mask guardrails as P4 /2, census rows, Welford accumulation."""
    ds = fdm.FastMRISliceDataset(data_root, split="train", mode="train")
    ds.set_epoch(EPOCH_FRAME)
    positions = training_positions(ds, split)
    n_acq = p4s2.expected_acquired_count(fdm.CELL_HW)
    acc = p4s2.new_accumulator(fdm.CELL_HW)
    rows = []
    for k in positions:
        path, s = ds.index[k]
        rel = path.relative_to(ds.data_root).as_posix()
        item = ds[k]
        seed_pub = fdm.canonical_mask_seed(fdm.TRAIN_BASE_SEED, rel, int(s),
                                           epoch=EPOCH_FRAME)
        require(seed_pub == ds._mask_seed(path, int(s))
                == int(item["meta"]["mask_seed"]), "SEED_DERIVATION_MISMATCH",
                f"({rel}, {s})")
        mask = np.asarray(item["mask"].numpy(), dtype=bool)
        require(np.array_equal(mask, fdm.make_cartesian_mask(fdm.CELL_HW,
                                                             seed_pub)),
                "MASK_BINDING_MISMATCH", f"({rel}, {s})")
        require(int(mask.sum()) == n_acq, "ACQUIRED_COUNT_MISMATCH",
                f"({rel}, {s})")
        free = p4s2.free_columns_of(mask)
        amax = float(item["meta"]["file_attr_max"])
        xt = item["x_true"].to(torch.float64)
        x_norm = torch.complex(xt[0] / amax, xt[1] / amax)
        vals = fdm.fft2c(x_norm).numpy()[:, np.asarray(free, dtype=np.int64)]
        _registered(p4s2.accumulate_observations, acc, free, vals)
        rows.append((rel, free))
    return {"acc": acc, "rows": rows, "n_slices": len(positions),
            "files": sorted({r for r, _ in rows})}


# ---------------------------------------------------------------------------
# (1) Census
# ---------------------------------------------------------------------------
def n_eff_min_derived() -> int:
    v = Fraction(KAPPA_STAR - 1) / (4 * EPSILON * EPSILON)
    n = -((-v.numerator) // v.denominator)        # exact ceiling
    require(n == N_EFF_MIN_V07XR, "CRITERION_DERIVATION",
            f"derived {n} != frozen {N_EFF_MIN_V07XR}")
    return n


def census(rows: list, n_train_files: int,
           n_eff_min: int = N_EFF_MIN_V07XR) -> dict:
    centre = p4cs.centre_columns(fdm.CELL_HW)
    weights, n_rows = p4cs.accumulate_weights(rows)
    cols = _registered(p4cs.column_statistics, weights, fdm.CELL_HW)
    guard = _registered(p4cs.structural_guard, cols, centre, True)
    inv = _registered(p4cs.counting_invariants, cols)
    hist = {"never-free": 0, "under-supported": 0, "eligible": 0}
    for c in cols:
        c["historical_class"] = p4cs.classify_column(c["n_free_raw"],
                                                     c["sum_w2"])
        hist[c["historical_class"]] += 1
        c.pop("weights")
    support = [c for c in cols if c["column"] not in centre
               and c["n_free_raw"] > 0]
    kish = [c["n_eff_kish"] for c in support]
    require(kish, "NO_SUPPORTED_COLUMN", "no non-centre column observed free")
    failing = [c["column"] for c in cols if c["column"] not in centre
               and c["n_free_raw"] * c["n_free_raw"]
               < n_eff_min * c["sum_w2"]]
    return {
        "n_rows": n_rows, "n_files": n_train_files,
        "max_possible_kish": n_train_files,
        "columns": cols, "structural_guard": guard,
        "counting_invariants": inv,
        "statistics_columns": [c["column"] for c in support],
        "kish_min": float(min(kish)), "kish_median": float(np.median(kish)),
        "kish_max": float(max(kish)),
        "historical_reference": {
            "rule": "eligible iff n_free_raw^2 >= 900 * sum_w2 (P4 A5)",
            "n_eff_min": HISTORICAL_N_EFF_MIN, "classes": hist,
            "status": "reference only; not inherited"},
        "criterion": {
            "rule": "every non-centre column: n_free_raw^2 >= n_eff_min * "
                    "sum_w2 (Kish n_eff >= n_eff_min)",
            "n_eff_min": n_eff_min, "registered_n_eff_min": N_EFF_MIN_V07XR,
            "derivation": "ceil((kappa*-1)/(4 eps^2)), kappa*=10, "
                          "eps=0.0525",
            "frozen": "2026-12-01, before the host census",
            "failing_columns": failing},
        "acceptance": "BLOCK" if failing else "PASS"}


# ---------------------------------------------------------------------------
# (2) Statistics
# ---------------------------------------------------------------------------
def statistics(acc: dict, stat_cols: list) -> dict:
    st = _registered(p4s2.finalize_statistics, acc, stat_cols, True)
    c7 = _registered(p4s2.c7_roundtrip,
                     st["applied_mean"][st["observed"]],
                     st["applied_scale"][st["observed"]])
    locs = p4s2._location_records(st, stat_cols)
    _registered(ffr.build_location_index, locs)  # consumer-side gate
    return {"channels": st["channels"], "decision": st["decision"],
            "n_floor_hits": st["n_floor_hits"],
            "n_locations": len(locs),
            "n_eligible_locations": st["n_eligible_locations"],
            "full_coverage": st["full_coverage"], "c7": c7,
            "locations": locs}


# ---------------------------------------------------------------------------
# (3) Spline bound on the P0S subset restricted to training volumes
# ---------------------------------------------------------------------------
def load_p0s(path: Path, sha256: str, value: float) -> dict:
    try:
        s_ref = C.verify_p0s(path, sha256, value)
    except C.V05LTError as exc:
        fail(f"P0S_{getattr(exc, 'code', 'INVALID')}", str(exc))
    doc = json.loads(path.read_bytes())
    idx = doc.get("sampling", {}).get("canonical_sorted_indices")
    pop = doc.get("dataset", {}).get("population_size")
    require(isinstance(idx, list) and idx and isinstance(pop, int),
            "P0S_FIELD_MISSING", "sampling.canonical_sorted_indices / "
            "dataset.population_size")
    require(idx == sorted(set(int(i) for i in idx)), "P0S_INDICES_INVALID",
            "indices not sorted and unique")
    return {"s_ref": s_ref, "indices": [int(i) for i in idx],
            "population_size": pop}


def spline_bound(data_root: str, split: dict, p0s: dict,
                 loc_index: dict) -> dict:
    ds = fdm.FastMRISliceDataset(data_root, split="train", mode="eval")
    require(len(ds) == p0s["population_size"], "P0S_POPULATION_CHANGED",
            f"{len(ds)} != {p0s['population_size']}")
    train_files = {v["file"] for v in split["train_volumes"]}
    val_files = {v["file"] for v in split["validation"]}
    keep, excluded = [], 0
    for i in p0s["indices"]:
        require(0 <= i < len(ds), "P0S_INDEX_RANGE", str(i))
        rel = ds.index[i][0].relative_to(ds.data_root).as_posix()
        if rel in train_files:
            keep.append(i)
        else:
            require(rel in val_files, "P0S_OUTSIDE_POOL", rel)
            excluded += 1
    require(keep, "SPLINE_CORPUS_EMPTY", "no P0S slice in training volumes")
    torch.set_num_threads(1)
    corpus = np.empty((len(keep), ffr.FLOW_DIM_REAL), dtype=np.float64)
    for n, i in enumerate(keep):
        b = _collate([ds[i]])
        p = _prepare(b, "cpu", test0=False)
        cols = [int(c) for c in np.flatnonzero(b["mask"][0].numpy())]
        cmap = dec.build_coordinate_map(cols, ffr.GRID_H, ffr.GRID_W)
        require(cmap.flow_dim_real == ffr.FLOW_DIM_REAL, "MAP_DIM",
                str(cmap.flow_dim_real))
        x_c = torch.complex(p["x_norm"][0][0], p["x_norm"][0][1])
        c_c = torch.complex(p["cond_in"][0][0], p["cond_in"][0][1])
        u = dec.gather_unmeasured(fdm.fft2c(x_c - c_c), cmap)
        vecs = _registered(ffr.standardisation_vectors, cmap, loc_index)
        re_s, im_s = _registered(
            ffr.standardise_free, u.detach().to(torch.complex128).numpy(),
            cmap, vecs)
        corpus[n] = _registered(ffr.pack_scalars, re_s, im_s)
    qb = _registered(implb.compute_q_b, corpus.reshape(-1),
                     expected_count=len(keep) * ffr.FLOW_DIM_REAL)
    kept_ids = [f"{ds.index[i][0].relative_to(ds.data_root).as_posix()}|"
                f"{int(ds.index[i][1])}" for i in keep]
    return {"rule": "IMPL-B: q = p99.9(|u_scaled|), method linear, "
                    "B = 1.1 q; corpus = P0S subset restricted to V07XR "
                    "training volumes, eval masks",
            "p0s_subset_size": len(p0s["indices"]),
            "corpus_slices": len(keep),
            "retained": kept_ids,
            "retained_sha256": hashlib.sha256(
                ("\n".join(kept_ids) + "\n").encode("utf-8")).hexdigest(),
            "excluded_validation_slices":
            excluded, "q": qb["q"], "B": qb["B"],
            "observation_count": qb["observation_count"],
            "diagnostics": qb["diagnostics"],
            "historical_B": ffr.SPLINE_B}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(split_path: Path, split_sha256: str, data_root: str, p0s_path: Path,
        out_dir: Path, *, p0s_sha256: str = C.P0S_SHA256,
        p0s_value: float = C.S_REF,
        n_eff_min: int = N_EFF_MIN_V07XR) -> dict:
    """Returns {"verdict": PASS|BLOCK, "facts_sha256": ...}. Facts are
    published for both verdicts; BLOCK carries no statistics or bound."""
    t0 = time.time()
    n_eff_min_derived()
    try:
        split = M1.load_split_manifest(split_path, split_sha256)
    except M1.V07XRMError as exc:
        fail(exc.code, str(exc))
    p0s = load_p0s(p0s_path, p0s_sha256, p0s_value)
    trav = traverse(data_root, split)
    require(trav["n_slices"] == split["counts"]["train_slices"],
            "FRAME_POPULATION", f"{trav['n_slices']} != "
            f"{split['counts']['train_slices']}")
    require(len(trav["files"]) == split["counts"]["train_volumes"],
            "FRAME_FILES", f"{len(trav['files'])} files")
    cen = census(trav["rows"], len(trav["files"]), n_eff_min)
    facts = {
        "schema": SCHEMA, "abbr": __abbr__, "version": __version__,
        "spec": "276 §2; 278 M2", "split_manifest_sha256": split_sha256,
        "verdict": cen["acceptance"],
        "p0s": {"sha256": p0s_sha256, "s_ref": p0s["s_ref"],
                "subset_size": len(p0s["indices"]),
                "note": "P0S subset and S_ref were drawn over the full "
                        "973-volume pool; S_ref is not consumed by V07XR "
                        "training"},
        "frame": {"mode": "train", "epoch": EPOCH_FRAME,
                  "n_slices": trav["n_slices"], "n_files": len(trav["files"])},
        "census": cen,
        "environment": {"python": sys.version.split()[0],
                        "numpy": np.__version__, "torch": torch.__version__}}
    if cen["acceptance"] == "PASS":
        st = statistics(trav["acc"], cen["statistics_columns"])
        require(st["decision"]["selected"] == "PER-LOCATION",
                "BRANCH_NOT_PER_LOCATION",
                "IMPL-B consumption validity requires PER-LOCATION")
        loc_index = _registered(ffr.build_location_index, st["locations"])
        sb = spline_bound(data_root, split, p0s, loc_index)
        facts["p0s"]["overlap_with_validation_slices"] = \
            sb["excluded_validation_slices"]
        facts["statistics"] = st
        facts["spline_bound"] = sb
    digest = M1.write_new(out_dir / FACTS_FILE, M1.canon(facts))
    if cen["acceptance"] == "PASS":
        logger.info("[%s] PASS: B=%.17g (historical %.17g), %d locations, "
                    "kish min %.1f >= %d; facts sha256 %s", __abbr__,
                    facts["spline_bound"]["B"], ffr.SPLINE_B,
                    facts["statistics"]["n_locations"], cen["kish_min"],
                    n_eff_min, digest)
    else:
        logger.warning("[%s] BLOCK: %d columns below n_eff %d (kish min "
                       "%.1f); census published, no statistics; facts "
                       "sha256 %s", __abbr__,
                       len(cen["criterion"]["failing_columns"]), n_eff_min,
                       cen["kish_min"], digest)
    logger.info("[%s] elapsed %.1f s (log only; facts stay reproducible)",
                __abbr__, time.time() - t0)
    return {"verdict": cen["acceptance"], "facts_sha256": digest}


def load_calibration(path: Path, expected_sha256: str) -> dict:
    """Consumer entry point (G0b onward): verified facts -> location index
    and spline bound."""
    require(path.is_file(), "CALIB_MISSING", str(path))
    raw = path.read_bytes()
    got = M1.sha_bytes(raw)
    require(got == expected_sha256, "CALIB_HASH_MISMATCH",
            f"{got} != {expected_sha256}")
    doc = json.loads(raw)
    require(doc.get("schema") == SCHEMA, "CALIB_SCHEMA",
            repr(doc.get("schema")))
    require(doc.get("verdict") == "PASS", "CALIB_NOT_PASS",
            f"verdict {doc.get('verdict')!r}; a BLOCK calibration cannot "
            f"be consumed")
    b = float(doc["spline_bound"]["B"])
    require(np.isfinite(b) and b > 0.0, "CALIB_B_INVALID", repr(b))
    return {"location_index": _registered(
                ffr.build_location_index, doc["statistics"]["locations"]),
            "spline_B": b, "verdict": doc["verdict"],
            "split_manifest_sha256": doc["split_manifest_sha256"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v07xr_calib")
    ap.add_argument("--split-manifest", required=True, type=Path)
    ap.add_argument("--split-sha256", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--p0s-facts", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    try:
        res = run(a.split_manifest, a.split_sha256, a.data_root,
                  a.p0s_facts, a.out_dir)
        print(json.dumps(res))
        return EXIT_PASS if res["verdict"] == "PASS" else EXIT_BLOCK
    except (V07XRCError, M1.V07XRMError):
        return EXIT_ERROR
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())

# SEQREF-V07XRE v0.3 -- scripts.v07xr.v07xr_eval
# LIFETIME: KEEP
# =============================================================================
# Purpose: M7 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): seal the selected
#   checkpoints (G6), then one sealed test evaluation (G7).
#   * seal      completed runs {arm: {seed: run_dir}} -> seal.json (write
#               once): run_end/weights hashes, selections, parent mapping
#               (residual parent == nsf_alone run of the same seed), analysis
#               code hashes, figure choices, contrasts and bootstrap rules.
#   * evaluate  verifies the seal and code, takes the one-use benchmark
#               marker (fixed location keyed to the sealed test-ID hash and
#               phase, created exclusively, never removed; a crashed attempt
#               counts as test use; fixtures name their own marker
#               directory), scores the test set (split "val", eval mode,
#               V02 dataset index) with M5 eval_cases, and writes
#               per-volume x
#               seed x arm rows, figure-case panels and the summary.
#   * Contrasts vs nsf_alone, child - reference PSNR paired per volume and
#     seed, seeds averaged within volume; 10,000 volume resamples (seed 707),
#     all contrasts resampled together; 95% percentile interval. Label:
#     supported (mean >= +0.10 dB and lower > 0), excludes_0.10 (upper <
#     0.10), else inconclusive. Per-seed means reported.
#   * A parent-only selection scores through ResidualStage.zero_correction,
#     so its contrast vs nsf_alone is exactly 0 dB (checked in T1 E1).
#   * Rows must form exactly the sealed volume x seed x arm grid (one row
#     each) before any contrast is computed.
#   * test_cost.json (separate, not byte-reproducible): per arm/seed batch
#     preparation (incl. frozen-parent prediction) and z=0 reconstruction
#     time, chain latency per case, parameter counts, training epochs,
#     steps and wall time from the run ledger.
#   No fallback, placeholder or dummy return; errors are typed and logged.
#
# Changelog
#   v0.3 (2026-12-01): fifth review -- training wall time from the M5
#     `epoch_timing` records (through the completed checkpoint commit,
#     epochs 0..final), with train+validation and commit parts separated.
#   v0.2 (2026-12-01): fourth review -- exact row grid check (duplicate,
#     missing, unexpected refused); one-use marker keyed to benchmark and
#     phase at a fixed production location (was the seal filename); cost
#     capture (inference timing, chain latency, parameters, training cost).
#   v0.1 (2026-12-01): initial M7 (seal, single sealed evaluation, paired
#     contrasts, joint bootstrap, decision labels, per-seed means, parent
#     PSNR consistency check, zero-fill baseline consistency check).
# =============================================================================
from __future__ import annotations

import argparse
import collections
import io
import json
import logging
import os
from pathlib import Path

import torch

import numpy as np

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.v07xr import v07xr_calib as M2
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.scripts.v07xr import v07xr_train as TR
from seqref_mri.src import fastmri_data as fdm

__abbr__ = "SEQREF-V07XRE"
__version__ = "0.3"
logger = logging.getLogger(__name__)

SEAL_SCHEMA = "v07xr_seal_v1"
EVAL_SCHEMA = "v07xr_test_eval_v1"
REF_ARM = "nsf_alone"
CONTRASTS = (("rnvp_on_nsf", REF_ARM),          # primary (276)
             ("nsf_on_nsf", REF_ARM),           # capacity control
             ("rnvp_alone", REF_ARM))           # standalone vs NSF
PRIMARY = "rnvp_on_nsf-nsf_alone"
N_BOOT, BOOT_SEED, MARGIN_DB = 10_000, 707, 0.10
ANALYSIS_CODE = ("v07xr_eval.py", "v07xr_figs.py", "v07xr_train.py",
                 "v07xr_metrics.py", "v07xr_models.py")
HERE = Path(__file__).resolve().parent
PHASE = "V07XR-P1-nsf-realnvp"                  # NICE later: its own phase
MARKER_DIR = HERE.parents[1] / "results" / "v07xr" / "benchmark_use"


class V07XREError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XREError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def code_hashes() -> dict:
    return {n: C.sha256_file(HERE / n) for n in ANALYSIS_CODE}


def _read_json(path: Path, sha256: str, code: str) -> dict:
    raw = Path(path).read_bytes()
    require(M1.sha_bytes(raw) == sha256, code, f"{path}: hash mismatch")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# G6 seal
# ---------------------------------------------------------------------------
def _run_facts(run_dir: Path) -> dict:
    try:
        r = TR.load_selected(run_dir)
    except TR.V07XRTError as exc:
        fail("SEAL_RUN_INVALID", f"{run_dir}: {exc}")
    cfg = r["config"]
    out = {"run_dir": str(Path(run_dir).resolve()), "arm": r["arm"],
           "seed": r["seed"], "selected": r["selected"],
           "weights_sha256": r["weights_sha256"],
           "run_end_sha256": r["run_end_sha256"], "lam": r["lam"],
           "fixture": bool(cfg["fixture"]),
           "split_sha256": cfg["split_sha256"],
           "calib_sha256": cfg["calib_sha256"]}
    if r["parent"] is not None:
        out["parent"] = {"run_dir": str(Path(cfg["parent_run_dir"])
                                        .resolve()),
                         "sha256": r["parent"]["sha256"],
                         "run_end_sha256": r["parent"]["run_end_sha256"]}
    return out


def seal(runs: dict, split_manifest: Path, split_sha256: str,
         out_path: Path, phase: str = PHASE) -> str:
    split = M1.load_split_manifest(Path(split_manifest), split_sha256)
    require(set(runs) == set(TR.ARMS), "SEAL_ARMS",
            f"need all arms {sorted(TR.ARMS)}, got {sorted(runs)}")
    seeds = {a: sorted(int(s) for s in v) for a, v in runs.items()}
    require(len({tuple(v) for v in seeds.values()}) == 1 and seeds[REF_ARM],
            "SEAL_SEEDS", f"seed sets differ across arms: {seeds}")
    facts = {a: {str(s): _run_facts(Path(d)) for s, d in v.items()}
             for a, v in runs.items()}
    fixture = {f["fixture"] for v in facts.values() for f in v.values()}
    require(len(fixture) == 1, "SEAL_FIXTURE_MIX", "fixture and production")
    fixture = fixture.pop()
    if not fixture:
        require(seeds[REF_ARM] == list(TR.SEEDS), "SEAL_PRODUCTION_SEEDS",
                str(seeds[REF_ARM]))
    for a, v in facts.items():
        for s, f in v.items():
            require(f["arm"] == a and str(f["seed"]) == s, "SEAL_RUN_LABEL",
                    f"{f['run_dir']} is {f['arm']}/{f['seed']}, "
                    f"listed as {a}/{s}")
            require(f["split_sha256"] == split_sha256, "SEAL_SPLIT", a)
            if TR.ARMS[a][1] == "residual":
                ref = facts[REF_ARM][s]
                require(f["parent"]["run_dir"] == ref["run_dir"]
                        and f["parent"]["run_end_sha256"]
                        == ref["run_end_sha256"]
                        and f["parent"]["sha256"] == ref["weights_sha256"],
                        "SEAL_PARENT_MAPPING",
                        f"{a}/{s} parent is not the sealed {REF_ARM}/{s}")
    calib = {f["calib_sha256"] for v in facts.values() for f in v.values()}
    require(len(calib) == 1, "SEAL_CALIB", str(calib))
    fig_seed = 101 if 101 in seeds[REF_ARM] else seeds[REF_ARM][0]
    doc = {"schema": SEAL_SCHEMA, "code": {"abbr": __abbr__,
                                           "version": __version__},
           "fixture": fixture, "split_manifest": str(split_manifest),
           "split_sha256": split_sha256, "calib_sha256": calib.pop(),
           "seeds": seeds[REF_ARM], "runs": facts, "phase": phase,
           "benchmark": {"test_ids_sha256": split["ids_sha256"]["test"],
                         "volumes": [t["volume_id"] for t in split["test"]]},
           "analysis_code_sha256": code_hashes(),
           "contrasts": [f"{c}-{r}" for c, r in CONTRASTS],
           "primary": PRIMARY,
           "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "interval": 0.95,
                         "margin_db": MARGIN_DB,
                         "unit": "volume (seeds averaged within volume)"},
           "figures": {"test_figure_cases": split["test_figure_cases"],
                       "figure4_seed": fig_seed}}
    try:
        sha = M1.write_new(Path(out_path), M1.canon(doc))
    except M1.V07XRMError as exc:
        fail("SEAL_EXISTS", str(exc))
    logger.info("[%s] sealed %d runs -> %s (%s)", __abbr__,
                sum(len(v) for v in facts.values()), out_path, sha)
    return sha


# ---------------------------------------------------------------------------
# G7 single sealed evaluation
# ---------------------------------------------------------------------------
def _test_positions(ds, test: list) -> list:
    pos = []
    for r in test:
        k = int(r["v02_dataset_index"])
        path, s = ds.index[k]
        require(path.relative_to(ds.data_root).as_posix() == r["file"]
                and int(s) == r["slice_index"], "TEST_ROW_BINDING", r["file"])
        pos.append(k)
    return pos


def marker_path(sl: dict, marker_dir: Path | None) -> Path:
    """One use per benchmark and phase, independent of the seal file."""
    if sl["fixture"]:
        require(marker_dir is not None, "MARKER_DIR_REQUIRED",
                "fixture evaluations name their own marker directory")
        md = Path(marker_dir).resolve()
        require("results/v07xr" not in md.as_posix(),
                "FIXTURE_TARGETS_PRODUCTION", str(md))
    else:
        require(marker_dir is None, "MARKER_DIR_FIXED",
                "production uses the fixed benchmark marker location")
        md = MARKER_DIR
    return md / (f"{sl['benchmark']['test_ids_sha256']}__{sl['phase']}"
                 ".used")


def _lock(marker: Path, seal_sha256: str, out: Path) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        fail("TEST_ALREADY_EVALUATED", f"{marker}: this benchmark/phase was "
             "already evaluated or attempted; reuse needs authorisation")
    os.write(fd, M1.canon({"utc": C.utc_now(), "seal_sha256": seal_sha256,
                           "out": str(out)}))
    os.fsync(fd)
    os.close(fd)


def bootstrap(diffs: dict, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """diffs: {contrast: array over volumes (same order)}; one shared index
    draw so every contrast is resampled together."""
    names = sorted(diffs)
    mat = np.stack([np.asarray(diffs[k], dtype=np.float64) for k in names])
    require(np.all(np.isfinite(mat)), "BOOT_NON_FINITE", "")
    v = mat.shape[1]
    idx = np.random.default_rng(seed).integers(0, v, size=(n, v))
    means = mat[:, idx].mean(axis=2)                 # (contrasts, n)
    out = {}
    for i, k in enumerate(names):
        mean = float(mat[i].mean())
        lo, hi = (float(x) for x in np.percentile(means[i], [2.5, 97.5]))
        label = ("supported" if mean >= MARGIN_DB and lo > 0.0 else
                 "excludes_0.10" if hi < MARGIN_DB else "inconclusive")
        out[k] = {"mean_db": mean, "ci95": [lo, hi], "decision": label,
                  "n_volumes": v}
    return out


def check_grid(rows: list, seeds: list, volumes: list) -> dict:
    """Exactly one row per sealed (arm, seed, volume)."""
    cnt = collections.Counter((r["arm"], int(r["seed"]), r["volume_id"])
                              for r in rows)
    want = {(a, int(s), v) for a in TR.ARMS for s in seeds for v in volumes}
    dup = sorted(k for k, n in cnt.items() if n > 1)
    require(not dup, "TEST_ROWS_DUPLICATE", f"{len(dup)}: {dup[:3]}")
    extra = sorted(set(cnt) - want)
    require(not extra, "TEST_ROWS_UNEXPECTED", f"{len(extra)}: {extra[:3]}")
    miss = sorted(want - set(cnt))
    require(not miss, "TEST_ROWS_MISSING", f"{len(miss)}: {miss[:3]}")
    return {(r["arm"], int(r["seed"]), r["volume_id"]): r for r in rows}


def summarise(rows: list, seeds: list, volumes: list) -> dict:
    by = check_grid(rows, seeds, volumes)
    vols = sorted(volumes)
    for s in seeds:                                  # consistency checks
        for v in vols:
            ref = by[(REF_ARM, s, v)]
            for a in TR.ARMS:
                r = by[(a, s, v)]
                require(r["zero_filled"] == ref["zero_filled"],
                        "ZERO_FILL_MISMATCH", f"{a}/{s}/{v}")
                if "parent_psnr" in r:
                    require(r["parent_psnr"] == ref["psnr"],
                            "PARENT_PSNR_MISMATCH",
                            f"{a}/{s}/{v}: {r['parent_psnr']!r} vs "
                            f"{ref['psnr']!r}")
    diffs, per_seed, per_vol = {}, {}, {}
    for c, rf in CONTRASTS:
        k = f"{c}-{rf}"
        d = np.array([[by[(c, s, v)]["psnr"] - by[(rf, s, v)]["psnr"]
                       for v in vols] for s in seeds])
        diffs[k] = d.mean(axis=0)
        per_vol[k] = dict(zip(vols, (float(x) for x in diffs[k])))
        per_seed[k] = {str(s): float(d[i].mean())
                       for i, s in enumerate(seeds)}
    boot = bootstrap(diffs)
    for k in boot:
        boot[k]["per_seed_mean_db"] = per_seed[k]
        boot[k]["per_volume_db"] = per_vol[k]

    def nmse_mean(rs):
        vals = [r["nmse_u"]["value"] for r in rs
                if r["nmse_u"]["value"] is not None]
        return {"mean": float(np.mean(vals)) if vals else None,
                "n_defined": len(vals), "n_undefined": len(rs) - len(vals)}

    table = {"zero_fill": {
        "psnr": float(np.mean([by[(REF_ARM, seeds[0], v)]["zero_filled"]
                               ["psnr"] for v in vols])),
        "ssim": float(np.mean([by[(REF_ARM, seeds[0], v)]["zero_filled"]
                               ["ssim"] for v in vols]))}}
    for a in TR.ARMS:
        rs = [by[(a, s, v)] for s in seeds for v in vols]
        k = next((f"{c}-{rf}" for c, rf in CONTRASTS if c == a), None)
        table[a] = {
            "psnr": float(np.mean([r["psnr"] for r in rs])),
            "ssim": float(np.mean([r["ssim"] for r in rs])),
            "nmse_u": nmse_mean(rs),
            "per_seed_psnr": {str(s): float(np.mean(
                [by[(a, s, v)]["psnr"] for v in vols])) for s in seeds},
            "delta_vs_nsf_db": (0.0 if a == REF_ARM else boot[k]["mean_db"]),
            "delta_vs_parent_db": (float(np.mean(
                [r["delta_psnr_vs_parent"] for r in rs]))
                if "delta_psnr_vs_parent" in rs[0] else None)}
    return {"volumes": vols, "seeds": seeds, "contrasts": boot,
            "primary": PRIMARY, "table1": table}


def _params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _run_cost(r: dict, run_dir: Path, tm: dict) -> dict:
    recs = C.Ledger(Path(run_dir) / "ledger.jsonl").records()
    end = [x["body"] for x in recs if x["kind"] == "run_end"][0]
    committed = sorted(x["body"]["epoch"] for x in recs
                       if x["kind"] == C.COMMIT_KIND)
    tim = {x["body"]["epoch"]: x["body"] for x in recs
           if x["kind"] == "epoch_timing"}
    complete = sorted(tim) == committed
    m = r["model"]
    child = _params(m.child) if r["stage"] is not None else _params(m)
    parent = _params(m.parent) if r["stage"] is not None else 0
    n = tm["n_cases"]
    po = r["selected"] == TR.PARENT_ONLY
    return {"n_cases": n, "prepare_s": tm["prepare_s"],
            "reconstruct_s": tm["reconstruct_s"],
            "chain_ms_per_case": 1e3 * (tm["prepare_s"]
                                        + tm["reconstruct_s"]) / n,
            "params_trainable": child, "params_parent": parent,
            "params_chain": parent if po else child + parent,
            "parent_only_note": ("deployed chain is the parent; measured "
                                 "latency includes the residual wrapper "
                                 "(parent evaluated twice)") if po else None,
            "selected": r["selected"], "epochs": end["epochs"],
            "steps": end["steps"],
            "train_wall_s": (float(sum(t["total_s"] for t in tim.values()))
                             if complete else None),
            "train_val_s": (float(sum(t["train_val_s"] for t in
                                      tim.values())) if complete else None),
            "checkpoint_commit_s": (float(sum(t["commit_s"] for t in
                                              tim.values()))
                                    if complete else None),
            "train_wall_note": (
                "epochs 0..final incl. validation and checkpoint I/O; "
                "excludes setup and evaluation" if complete else
                f"epoch_timing missing for epochs "
                f"{sorted(set(committed) - set(tim))}")}


def evaluate(seal_path: Path, seal_sha256: str, data_root: str, out: Path,
             device: str = "cpu", marker_dir: Path | None = None) -> dict:
    sl = _read_json(Path(seal_path), seal_sha256, "SEAL_HASH")
    require(sl.get("schema") == SEAL_SCHEMA, "SEAL_SCHEMA", "")
    require(sl["analysis_code_sha256"] == code_hashes(),
            "ANALYSIS_CODE_CHANGED", "analysis code differs from the seal")
    split = M1.load_split_manifest(Path(sl["split_manifest"]),
                                   sl["split_sha256"])
    require(sl["benchmark"]["volumes"]
            == [t["volume_id"] for t in split["test"]]
            and sl["benchmark"]["test_ids_sha256"]
            == split["ids_sha256"]["test"], "SEAL_BENCHMARK", "")
    out = Path(out)
    require(not out.exists(), "EVAL_OUT_EXISTS", str(out))
    marker = marker_path(sl, marker_dir)
    _lock(marker, seal_sha256, out)
    ds = fdm.FastMRISliceDataset(data_root, split="val", mode="eval")
    test = [dict(t, rank=i) for i, t in enumerate(split["test"])]
    pos = _test_positions(ds, test)
    figs = set(sl["figures"]["test_figure_cases"])
    fig_ranks = [t["rank"] for t in test if t["volume_id"] in figs]
    require(len(fig_ranks) == len(figs), "TEST_FIGURE_CASES", str(figs))
    rows, panels, cal, cost = [], {}, None, {}
    for arm in TR.ARMS:
        for s, f in sorted(sl["runs"][arm].items()):
            try:
                r = TR.load_selected(Path(f["run_dir"]), device)
            except TR.V07XRTError as exc:
                fail("EVAL_RUN_INVALID", f"{arm}/{s}: {exc}")
            require(r["weights_sha256"] == f["weights_sha256"]
                    and r["run_end_sha256"] == f["run_end_sha256"]
                    and r["selected"] == f["selected"],
                    "SEAL_RUN_CHANGED", f"{arm}/{s}")
            if cal is None:
                cal = r["calib"]
            tm = {}
            try:
                rs, pn = TR.eval_cases(
                    r["model"], r["stage"], ds, pos, test,
                    cal["location_index"], device, r["lam"], fig_ranks,
                    label=f"test {arm}/{s}", timing=tm)
            except TR.V07XRTError as exc:
                fail("EVAL_FAILED", f"{arm}/{s}: {exc}")
            cost.setdefault(arm, {})[s] = _run_cost(r, Path(f["run_dir"]), tm)
            for row in rs:
                row.update(arm=arm, seed=int(s),
                           selected=f["selected"])
            rows += rs
            for rank, pan in pn.items():
                for k, v in pan.items():
                    panels[f"{arm}__s{s}__r{rank}__{k}"] = v
            del r
    summ = summarise(rows, sl["seeds"], sl["benchmark"]["volumes"])
    cost_doc = {"device": device, "torch": torch.__version__,
                "cpu_threads": torch.get_num_threads(),
                "batch": TR.BATCH, "runs": cost,
                "definition": "chain = batch preparation (incl. frozen-"
                              "parent prediction) + z=0 reconstruction; "
                              "metrics, NLL and panels excluded"}
    buf = io.BytesIO()
    np.savez(buf, **panels)
    files = {"test_rows.json": M1.canon({"rows": rows}),
             "test_panels.npz": buf.getvalue(),
             "test_summary.json": M1.canon(summ),
             "test_cost.json": M1.canon(cost_doc)}
    digests = {}
    try:
        for n, b in files.items():
            digests[n] = M1.write_new(out / n, b)
        doc = {"schema": EVAL_SCHEMA, "seal_sha256": seal_sha256,
               "code": {"abbr": __abbr__, "version": __version__},
               "device": device, "files": digests,
               "marker": str(marker),
               "fig_ranks": fig_ranks, "utc": C.utc_now()}
        M1.write_new(out / "test_eval.json", M1.canon(doc))
    except M1.V07XRMError as exc:
        fail("EVAL_WRITE", str(exc))
    p = summ["contrasts"][PRIMARY]
    logger.info("[%s] test evaluated: %s mean %.4f dB CI [%.4f, %.4f] -> %s",
                __abbr__, PRIMARY, p["mean_db"], *p["ci95"], p["decision"])
    return summ


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__abbr__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("seal")
    a.add_argument("--runs", required=True, help="json {arm: {seed: dir}}")
    a.add_argument("--split-manifest", required=True)
    a.add_argument("--split-sha256", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("evaluate")
    b.add_argument("--seal", required=True)
    b.add_argument("--seal-sha256", required=True)
    b.add_argument("--data-root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--device", default="cpu")
    b.add_argument("--marker-dir", default=None,
                   help="fixtures only; production uses the fixed location")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "seal":
            runs = json.loads(Path(args.runs).read_text(encoding="utf-8"))
            seal(runs, Path(args.split_manifest), args.split_sha256,
                 Path(args.out))
        else:
            evaluate(Path(args.seal), args.seal_sha256, args.data_root,
                     Path(args.out), args.device,
                     Path(args.marker_dir) if args.marker_dir else None)
    except (V07XREError, M1.V07XRMError, M2.V07XRCError) as exc:
        logger.error("[%s] refused: %s", __abbr__, exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

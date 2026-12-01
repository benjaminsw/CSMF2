# SEQREF-V07XRM v0.1 -- scripts.v07xr.v07xr_manifest
# LIFETIME: KEEP
# =============================================================================
# Purpose: M1 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): build and verify
#   the V07XR split manifest from the frozen V02 manifests. NO MRI data is
#   read (masks are pure functions of (relpath, slice, seed)).
# Rules (protocol 276 §2, plan 277 §1, 278 M1):
#   * Volume ID = basename of V02 entries[].file; relative path kept.
#   * Development pool = the 973 V02 training volumes (34,742 slices);
#     test = the 199 V02 holdout entries (previously used holdout
#     benchmark; sealed until G7).
#   * Rank key = sha256("V07XR-v1|<volume_id>" UTF-8) hex, ties by volume
#     ID. Validation = first N_VAL_TARGET (97) ranked volumes; train = the
#     rest (876 target). 876/97 are TARGET counts: subject grouping would
#     move whole groups, but the V02 manifests carry no subject identity
#     (basename only), so grouping is recorded as NOT identifiable and the
#     actual counts are recorded.
#   * Training uses ALL slices of training volumes; updates per epoch =
#     ceil(N_train_slices / 32), computed from this manifest.
#   * Validation and test use ONE slice per volume: lower-middle
#     floor((n-1)/2) (= V02 midpoint_slice); test rows are the V02 holdout
#     entries (already midpoint) in their registered order.
#   * Masks: validation/test fixed eval masks, canonical_mask_seed(
#     EVAL_BASE_SEED, relpath, slice) -> make_cartesian_mask (production
#     generator, recorded per row). Training masks are the production
#     train-mode stream canonical_mask_seed(TRAIN_BASE_SEED, relpath,
#     slice, epoch=e-1): identical across arms for a given epoch.
#   * Figure cases (277 §3/§4): first, middle and last position in the
#     hash-ranked validation list; benchmark cases likewise over the
#     hash-ranked test list (recorded now, used only after sealing).
# Modes: build (refuses to overwrite) / verify (regenerate in memory and
#   compare byte-for-byte with the written file).
# Fixture-only parameters: `sources`, `expect` (synthetic pins/counts for
#   sandbox tests). Production passes the registered values. Declared, not
#   a fallback.
# CONVENTION: logger.error + V07XRMError(code); exit 0 PASS / 2 failure.
#   No fallback, no mock, no placeholder, no silent pass.
# Changelog
#   v0.1 (2026-12-01): created under G0a (278 M1).
# =============================================================================
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.src import fastmri_data as fdm

logger = logging.getLogger("seqref_mri.v07xr_manifest")

__version__ = "0.1"
__abbr__ = "SEQREF-V07XRM"

SCHEMA = "seqref-v07xr-split-manifest/1"
RUN_SCHEMA = "seqref-v07xr-manifest-run/1"
SALT = "V07XR-v1"
BATCH = 32
SPLIT_FILE = "v07xr_split_manifest.json"
RUN_FILE = "v07xr_manifest_run.json"
V02_SOURCES = C.V02_SOURCES          # registered V02 file + content pins
SUBJECT_GROUPING = {
    "identifiable": False,
    "reason": "the V02 manifests carry only file paths (volume basename); "
              "no subject identity is available, so every volume is its "
              "own group and target counts are the actual counts"}


@dataclass(frozen=True)
class Expect:
    train_pool_volumes: int = 973
    train_pool_slices: int = 34742
    holdout_volumes: int = 199
    n_val_target: int = 97


REGISTERED = Expect()


class V07XRMError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRMError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rank_key(volume_id: str) -> tuple:
    return (sha_bytes(f"{SALT}|{volume_id}".encode("utf-8")), volume_id)


def lower_middle(n: int) -> int:
    require(isinstance(n, int) and n > 0, "SLICE_COUNT_INVALID", repr(n))
    return (n - 1) // 2


def eval_mask(relpath: str, slice_index: int) -> dict:
    seed = fdm.canonical_mask_seed(fdm.EVAL_BASE_SEED, relpath,
                                   int(slice_index))
    m = fdm.make_cartesian_mask(fdm.CELL_HW, seed)
    return {"eval_mask_seed": int(seed),
            "acquired_columns": [int(c) for c in m.nonzero()[0]]}


def _load_source(manifest_dir: Path, key: str, sources: dict) -> dict:
    try:
        return C.load_v02_source(manifest_dir, key, sources)
    except C.V05LTError as exc:
        fail(f"V02_{exc.code}", str(exc))


def _ids_sha(ids: list) -> str:
    return sha_bytes(("\n".join(ids) + "\n").encode("utf-8"))


def build_payload(manifest_dir: Path, *, sources: dict = V02_SOURCES,
                  expect: Expect = REGISTERED) -> dict:
    tr = _load_source(manifest_dir, "train", sources)
    ho = _load_source(manifest_dir, "holdout", sources)

    vols: dict = {}
    for e in tr["entries"]:
        f, si, di = e["file"], int(e["slice_index"]), int(e["dataset_index"])
        vid = Path(f).name
        v = vols.setdefault(vid, {"file": f, "slices": {}})
        require(v["file"] == f, "ID_AMBIGUOUS", f"{vid}: {v['file']} vs {f}")
        require(si not in v["slices"], "DUP_SLICE", f"{vid} slice {si}")
        v["slices"][si] = di
    require(len(tr["entries"]) == expect.train_pool_slices, "POOL_SLICES",
            f"{len(tr['entries'])} != {expect.train_pool_slices}")
    require(len(vols) == expect.train_pool_volumes, "POOL_VOLUMES",
            f"{len(vols)} != {expect.train_pool_volumes}")
    for vid, v in vols.items():
        n = len(v["slices"])
        require(sorted(v["slices"]) == list(range(n)),
                "SLICES_NOT_CONTIGUOUS", vid)
        v["n"] = n

    h_entries = ho["entries"]
    h_ids = [Path(e["file"]).name for e in h_entries]
    require(len(h_ids) == len(set(h_ids)) == expect.holdout_volumes,
            "HOLDOUT_POPULATION", f"{len(h_ids)} entries, "
            f"{len(set(h_ids))} unique")
    overlap = sorted(set(h_ids) & set(vols))
    require(not overlap, "POOL_HOLDOUT_OVERLAP", str(overlap[:5]))

    ranked = sorted(vols, key=rank_key)
    require(0 < expect.n_val_target < len(ranked), "N_VAL_INVALID",
            str(expect.n_val_target))
    val_ids = ranked[:expect.n_val_target]
    train_ids = sorted(ranked[expect.n_val_target:])
    require(not set(val_ids) & set(train_ids), "SPLIT_OVERLAP", "val/train")
    require(set(val_ids) | set(train_ids) == set(vols), "SPLIT_COVER", "")

    train_volumes = [{"volume_id": i, "file": vols[i]["file"],
                      "n_slices": vols[i]["n"]} for i in train_ids]
    train_slices = [{"file": vols[i]["file"], "slice_index": s,
                     "v02_dataset_index": vols[i]["slices"][s]}
                    for i in train_ids for s in range(vols[i]["n"])]
    n_train_slices = len(train_slices)

    validation = []
    for rank, vid in enumerate(val_ids):
        v = vols[vid]
        s = lower_middle(v["n"])
        validation.append({"rank": rank, "volume_id": vid,
                           "file": v["file"], "n_slices": v["n"],
                           "slice_index": s,
                           "v02_dataset_index": v["slices"][s],
                           **eval_mask(v["file"], s)})

    test = []
    for e in h_entries:
        vid = Path(e["file"]).name
        test.append({"volume_ordinal": int(e["volume_ordinal"]),
                     "volume_id": vid, "file": e["file"],
                     "slice_index": int(e["slice_index"]),
                     "v02_dataset_index": int(e["dataset_index"]),
                     **eval_mask(e["file"], int(e["slice_index"]))})
    require([t["volume_ordinal"] for t in test] == list(range(len(test))),
            "HOLDOUT_ORDER", "volume_ordinal is not 0..N-1 in entry order")
    test_ranked = sorted((t["volume_id"] for t in test), key=rank_key)

    def first_mid_last(lst: list) -> list:
        n = len(lst)
        return [lst[0], lst[(n - 1) // 2], lst[-1]]

    all_ids = list(vols) + h_ids
    require(len(all_ids) == len(set(all_ids)), "ID_NOT_UNIQUE",
            "volume IDs repeat across pool and holdout")

    payload = {
        "schema": SCHEMA, "study": "SEQREF-MRI-V07XR",
        "spec": "276 §2; 277 §1; 278 M1",
        "code": {"abbr": __abbr__, "version": __version__},
        "sources": {k: {"name": sources[k][0], "file_sha256": sources[k][2],
                        "content_sha256": sources[k][3]}
                    for k in ("train", "holdout")},
        "id_rule": "basename of V02 entries[].file",
        "rank_rule": f"sort by (sha256('{SALT}|<volume_id>' UTF-8) hex, "
                     "volume_id); validation = first n_val_target",
        "subject_grouping": SUBJECT_GROUPING,
        "slice_rule": "validation/test: floor((n-1)/2) per volume; "
                      "train: all slices of training volumes",
        "mask_conventions": {
            "train": "production train-mode stream: canonical_mask_seed("
                     f"TRAIN_BASE_SEED={fdm.TRAIN_BASE_SEED}, relpath, "
                     "slice_index, epoch=e-1); identical across arms",
            "eval": "canonical_mask_seed(EVAL_BASE_SEED="
                    f"{fdm.EVAL_BASE_SEED}, relpath, slice_index) -> "
                    "make_cartesian_mask(96, seed); recorded per row"},
        "counts": {"train_volumes": len(train_ids),
                   "validation_volumes": len(val_ids),
                   "test_volumes": len(test),
                   "train_slices": n_train_slices,
                   "validation_cases": len(validation),
                   "test_cases": len(test),
                   "n_val_target": expect.n_val_target,
                   "batch": BATCH,
                   "updates_per_epoch": math.ceil(n_train_slices / BATCH)},
        "ids_sha256": {"train": _ids_sha(train_ids),
                       "validation": _ids_sha(val_ids),
                       "test": _ids_sha(h_ids)},
        "disjointness": {"train_validation": 0, "pool_test": 0,
                         "level": "volume basename (no subject identity "
                                  "available)"},
        "test_status": "previously used holdout benchmark (V02 line); "
                       "sealed until G7",
        "validation_figure_cases": first_mid_last(val_ids),
        "test_figure_cases": first_mid_last(test_ranked),
        "train_volumes": train_volumes,
        "train_slices": train_slices,
        "validation": validation,
        "test": test,
    }
    require(n_train_slices + sum(vols[i]["n"] for i in val_ids)
            == expect.train_pool_slices, "SLICE_SUM", "")
    logger.info("[%s] payload: train %d vols / %d slices (%d updates/epoch); "
                "validation %d; test %d", __abbr__, len(train_ids),
                n_train_slices, payload["counts"]["updates_per_epoch"],
                len(val_ids), len(test))
    return payload


def write_new(path: Path, data: bytes) -> str:
    require(not path.exists(), "ARTIFACT_EXISTS", str(path))
    side = Path(str(path) + ".sha256")
    require(not side.exists(), "ARTIFACT_EXISTS", str(side))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)
    digest = sha_bytes(data)
    with open(side, "x", encoding="ascii") as fh:
        fh.write(f"{digest}  {path.name}\n")
    return digest


def load_split_manifest(path: Path, expected_sha256: str) -> dict:
    """Verified consumer entry point (M2 onward)."""
    require(path.is_file(), "SPLIT_MISSING", str(path))
    raw = path.read_bytes()
    got = sha_bytes(raw)
    require(got == expected_sha256, "SPLIT_HASH_MISMATCH",
            f"{path}: {got} != {expected_sha256}")
    side = Path(str(path) + ".sha256")
    require(side.is_file() and side.read_text().split()[0] == got,
            "SPLIT_SIDECAR", str(side))
    doc = json.loads(raw)
    require(doc.get("schema") == SCHEMA, "SPLIT_SCHEMA",
            repr(doc.get("schema")))
    require(canon(doc) == raw, "SPLIT_NOT_CANONICAL", str(path))
    return doc


def build(manifest_dir: Path, out_dir: Path, **kw) -> str:
    data = canon(build_payload(manifest_dir, **kw))
    digest = write_new(out_dir / SPLIT_FILE, data)
    run = {"schema": RUN_SCHEMA, "abbr": __abbr__, "version": __version__,
           "split_manifest_sha256": digest, "python": sys.version.split()[0]}
    write_new(out_dir / RUN_FILE, canon(run))
    logger.info("[%s] wrote %s sha256 %s", __abbr__, SPLIT_FILE, digest)
    return digest


def verify(manifest_dir: Path, out_dir: Path, **kw) -> str:
    path = out_dir / SPLIT_FILE
    require(path.is_file(), "SPLIT_MISSING", str(path))
    written = path.read_bytes()
    regen = canon(build_payload(manifest_dir, **kw))
    require(written == regen, "VERIFY_MISMATCH",
            f"{path} differs from the regenerated payload")
    digest = sha_bytes(written)
    side = Path(str(path) + ".sha256")
    require(side.is_file() and side.read_text().split()[0] == digest,
            "SPLIT_SIDECAR", str(side))
    logger.info("[%s] verify PASS sha256 %s", __abbr__, digest)
    return digest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v07xr_manifest")
    ap.add_argument("--mode", choices=("build", "verify"), required=True)
    ap.add_argument("--v02-manifests", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    try:
        fn = build if a.mode == "build" else verify
        print(fn(a.v02_manifests, a.out_dir))
        return 0
    except V07XRMError:
        return 2
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

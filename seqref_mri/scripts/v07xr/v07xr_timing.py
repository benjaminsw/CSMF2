# SEQREF-V07XRTP v0.2 -- scripts.v07xr.v07xr_timing
# LIFETIME: DIAGNOSTIC
# =============================================================================
# Purpose: P of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): one-epoch timing
#   preflight for one arm (277 §2: "record actual runtime and hardware in a
#   one-epoch timing preflight"). Runs the production trainer on the real
#   split and calibration as a FIXTURE run (max_epochs=1) in a scratch
#   directory outside results/v07xr, then reports:
#     total wall time; epoch-1 time through the completed checkpoint
#     commit (train + validation, commit); epoch-0 validation + commit;
#     setup; updates per epoch; peak disk (previous + staged overlap) per
#     commit; peak CUDA memory; hardware and backend identity; a 100-epoch
#     projection (100 x epoch-1 total).
#   The scratch run is never a production run (fixture flag; refused under
#   results/v07xr by M5). DIAGNOSTIC: retained or archived per tree 272 §4
#   before deletion.
#   No fallback, placeholder or dummy return; errors typed and logged.
#
# Changelog
#   v0.2 (2026-12-01): fifth review -- epoch time through the completed
#     checkpoint commit (M5 epoch_timing), split into train+validation
#     and commit; the 100-epoch figure is a projection, not a bound.
#   v0.1 (2026-12-01): initial timing preflight.
# =============================================================================
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import torch

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.scripts.v07xr import v07xr_train as TR

__abbr__ = "SEQREF-V07XRTP"
__version__ = "0.2"
logger = logging.getLogger(__name__)


class V07XRTPError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRTPError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def preflight(cfg: TR.TrainConfig, scratch: Path, out: Path) -> dict:
    out = Path(out)
    require(not out.exists(), "TIMING_OUT_EXISTS", str(out))
    run_dir = Path(scratch) / f"timing_{cfg.arm}_s{cfg.seed}"
    require(not run_dir.exists(), "TIMING_SCRATCH_EXISTS", str(run_dir))
    d = asdict(cfg)
    d.update(run_dir=str(run_dir), max_epochs=1, fixture=True)
    tcfg = TR.TrainConfig(**d)
    cuda = str(tcfg.device).startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        res = TR.Run(tcfg).run()
    except TR.V07XRTError as exc:
        fail("TIMING_RUN_FAILED", str(exc))
    total = time.perf_counter() - t0
    recs = C.Ledger(run_dir / "ledger.jsonl").records()
    commits = [r["body"] for r in recs if r["kind"] == C.COMMIT_KIND]
    require([c["epoch"] for c in commits] == [0, 1], "TIMING_COMMITS",
            str([c["epoch"] for c in commits]))
    e1 = commits[1]["summary"]
    tim = {r["body"]["epoch"]: r["body"] for r in recs
           if r["kind"] == "epoch_timing"}
    require(sorted(tim) == [0, 1], "TIMING_RECORDS", str(sorted(tim)))
    split = M1.load_split_manifest(Path(cfg.split_manifest),
                                   cfg.split_sha256)
    upe = split["counts"]["updates_per_epoch"]
    rep = {"abbr": __abbr__, "version": __version__, "arm": cfg.arm,
           "seed": cfg.seed, "device": TR.resolved_device(tcfg.device),
           "backend": TR.backend_identity(), "result": res,
           "total_wall_s": total,
           "epoch1_total_s": tim[1]["total_s"],
           "epoch1_train_val_s": tim[1]["train_val_s"],
           "epoch1_commit_s": tim[1]["commit_s"],
           "epoch0_total_s": tim[0]["total_s"],
           "setup_s": total - tim[0]["total_s"] - tim[1]["total_s"],
           "updates_per_epoch": upe, "batches_epoch1": e1["batches"],
           "s_per_update_incl_val_and_commit": tim[1]["total_s"] / upe,
           "projection_100_epochs_h": 100 * tim[1]["total_s"] / 3600,
           "disk": [{"epoch": c["epoch"],
                     "peak_bytes": c["summary"]["disk_peak_bytes"]}
                    for c in commits],
           "peak_cuda_bytes": (torch.cuda.max_memory_allocated()
                               if cuda else None),
           "scratch_run_dir": str(run_dir),
           "note": "fixture run; projection = 100 x epoch-1 time through "
                   "the completed checkpoint commit (patience may stop "
                   "earlier; tenth-epoch weights add I/O on those epochs; "
                   "run_end and setup excluded)"}
    try:
        M1.write_new(out, M1.canon(rep))
    except M1.V07XRMError as exc:
        fail("TIMING_WRITE", str(exc))
    logger.info("[%s] %s: epoch %.1f s (commit %.1f s), %d updates, "
                "100-epoch projection %.2f h, peak disk %.2f GB, peak CUDA "
                "%s", __abbr__, cfg.arm, tim[1]["total_s"],
                tim[1]["commit_s"], upe, rep["projection_100_epochs_h"],
                max(x["peak_bytes"] for x in rep["disk"]) / 1e9,
                rep["peak_cuda_bytes"])
    return rep


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    ap = argparse.ArgumentParser(description=__abbr__)
    ap.add_argument("--config", required=True, type=Path,
                    help="TrainConfig JSON of the arm to time")
    ap.add_argument("--scratch", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        cfg = TR.TrainConfig(**json.loads(a.config.read_text()))
        preflight(cfg, a.scratch, a.out)
        return 0
    except (V07XRTPError, TR.V07XRTError, M1.V07XRMError,
            C.V05LTError) as exc:
        logger.error("[%s] refused: %s", __abbr__, exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

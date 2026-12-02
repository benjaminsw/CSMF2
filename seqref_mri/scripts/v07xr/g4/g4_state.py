# SEQREF-V07XRG4S v0.1 -- g4_state.py: G4 run state, config check, progress
# LIFETIME: KEEP
# =============================================================================
# Run: PYTHONPATH=<repo root> python seqref_mri/scripts/v07xr/g4/g4_state.py ...
# Purpose: helper for g4_launch.sh / g4_progress.sh (LudWiki 279, G4).
#   state RUN_DIR CONFIG  -> prints none | open | completed ; exit 0
#       none: no ledger. open: no run_end, or an unterminated final ledger
#       line (left for the trainer's store.recover()). completed: one
#       run_start + one run_end{completed}, run_start config identity equals
#       CONFIG, last epoch commit = run_end epochs.
#       Any other run_end, a corrupt complete record (registered Ledger chain
#       / self-hash / canonical checks) or an identity mismatch -> exit 3.
#   validate CONFIG...    -> TrainConfig + check_config (production) per file
#   progress RUN_DIR      -> committed epochs only (read-only; tolerates an
#       in-flight final line by reading complete records via Ledger._scan)
# No fallback: every failure is logged and exits non-zero.
# Changelog
#   v0.1 (2026-12-02): first version (review fixes to G4 launcher v0.1).
# =============================================================================
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from seqref_mri.scripts import v05lt_common as C

__abbr__, __version__ = "SEQREF-V07XRG4S", "0.1"
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__abbr__)
# identity keys compared with the config file (device is resolved in the
# identity, so it is checked by type only; run_dir is not in the identity)
ID_KEYS = ("arm", "seed", "lam", "data_root", "split_manifest", "split_sha256",
           "calib_facts", "calib_sha256", "lam_record", "lam_record_sha256",
           "parent_run_dir", "probe_parent_run_dir", "max_epochs", "fixture")


def die(code: str, msg: str) -> None:
    log.error("[%s] %s: %s", __abbr__, code, msg)
    sys.exit(3)


def state(run_dir: Path, cfg_path: Path) -> str:
    led = C.Ledger(run_dir / "ledger.jsonl")
    if not led.path.exists():
        return "none"
    try:
        recs, _, tail = led._scan()            # raises LEDGER_CORRUPT
    except C.V05LTError as exc:
        die(exc.code, str(exc))
    if tail:
        log.info("[%s] %s: %d-byte unterminated final line; the trainer "
                 "recovers it on resume", __abbr__, led.path, len(tail))
        return "open"
    starts = [r for r in recs if r["kind"] == "run_start"]
    ends = [r for r in recs if r["kind"] == "run_end"]
    if len(starts) > 1 or len(ends) > 1:
        die("G4_LEDGER_SHAPE", f"{len(starts)} run_start, {len(ends)} run_end")
    if starts:
        cfg = json.loads(cfg_path.read_text())
        got = starts[0]["body"]["identity"]["config"]
        want = {"parent_run_dir": "", "probe_parent_run_dir": "", **cfg}
        bad = [k for k in ID_KEYS if got.get(k) != want.get(k)]
        if got.get("device", {}).get("type") != cfg["device"].split(":")[0]:
            bad.append("device")
        if bad:
            die("G4_IDENTITY_MISMATCH", f"{run_dir}: {bad}")
    if not ends:
        return "open"
    body = ends[0]["body"]
    if body.get("status") != "completed":
        die("G4_RUN_ENDED", f"{run_dir}: run_end status {body.get('status')}")
    commits = [r["body"] for r in recs if r["kind"] == C.COMMIT_KIND
               and r["body"].get("kind") == "epoch"]
    if not starts or not commits or commits[-1]["epoch"] != body.get("epochs"):
        die("G4_COMPLETION_INCONSISTENT",
            f"{run_dir}: last commit epoch vs run_end epochs")
    return "completed"


def validate(paths: list[str]) -> None:
    from seqref_mri.scripts.v07xr import v07xr_train as T   # needs torch
    for p in paths:
        try:
            T.check_config(T.TrainConfig(**json.loads(Path(p).read_text())))
        except Exception as exc:  # noqa: BLE001 -- logged, exit non-zero
            die("G4_CONFIG_INVALID", f"{p}: {type(exc).__name__}: {exc}")
        log.info("[%s] config OK: %s", __abbr__, p)


def progress(run_dir: Path) -> None:
    led = C.Ledger(run_dir / "ledger.jsonl")
    try:
        recs, _, tail = led._scan()
    except C.V05LTError as exc:
        die(exc.code, str(exc))
    tim = {r["body"]["epoch"]: r["body"] for r in recs
           if r["kind"] == "epoch_timing"}
    print(f"{'ep':>3} {'val_psnr':>9} {'train_total':>12} {'nll/dim':>9} "
          f"{'rec':>10} {'stale':>5} {'ref':>9} {'total_s':>8} {'commit_s':>8}"
          f" {'disk_peak_GB':>12}  weights retained")
    for r in recs:
        b = r["body"]
        if r["kind"] != C.COMMIT_KIND or b.get("kind") != "epoch":
            continue
        s, t = b["summary"], tim.get(b["epoch"], {})
        tr = s.get("train") or {}
        pat = b["state"]["patience"]
        w = sorted(k for k in b.get("retained", {}) if k.startswith("weights:"))
        f = lambda v, n: (f"{v:>{n}.4f}" if isinstance(v, (int, float))
                          else f"{'-':>{n}}")
        print(f"{b['epoch']:>3} {f(s['mean_psnr'], 9)} {f(tr.get('total'), 12)}"
              f" {f(tr.get('nll_per_dim'), 9)} {f(tr.get('rec'), 10)}"
              f" {pat['stale']:>5} {f(pat['ref'], 9)}"
              f" {f(t.get('total_s'), 8)} {f(t.get('commit_s'), 8)}"
              f" {f(s.get('disk_peak_bytes', 0) / 1e9, 12)}  {','.join(w)}")
    ends = [r["body"] for r in recs if r["kind"] == "run_end"]
    print("run_end:", ends[0] if ends else "none (running or interrupted)")
    if tail:
        print(f"note: {len(tail)}-byte final line in progress (not shown)")


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "state":
        print(state(Path(argv[1]), Path(argv[2])))
    elif len(argv) >= 2 and argv[0] == "validate":
        validate(argv[1:])
    elif len(argv) == 2 and argv[0] == "progress":
        progress(Path(argv[1]))
    else:
        die("G4_USAGE", "state RUN_DIR CONFIG | validate CONFIG... | "
            "progress RUN_DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

# SEQREF-V07XRDR v0.1 -- scripts.v07xr.v07xr_dryrun
# LIFETIME: KEEP
# =============================================================================
# Purpose: A3 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): synthetic
#   end-to-end dry run through the production code path:
#     split (M1) -> training-only calibration (M2) -> lambda probe records
#     (M5 probe -> M4) -> standalone fits -> select and freeze the parent ->
#     residual child fits -> reload every selected checkpoint and reproduce
#     its committed validation rows and panels -> seal -> single sealed
#     evaluation (M7) -> Table 1, Figures 2-5, end-of-fit panels (M8).
#   The RealNVP-on-NSF child must be a SELECTED LEARNED checkpoint (not the
#   parent-only candidate), so the nonzero-correction path reaches the
#   sealed table and Figure 4; otherwise the dry run fails.
#   Synthetic world from T1 (make_world): fixture support criterion, CPU.
#   NSF arms are epoch-0 fixtures with a fixture lambda: an NSF batch-32
#   training step and the NSF probe exceed the 8 GB sandbox; they are host
#   checks (G3). RealNVP arms use real probe records.
#   Outputs (report + figures) go to --out; the work tree is deleted unless
#   --keep-work. No fallback, placeholder or dummy return; errors logged.
#
# Changelog
#   v0.1 (2026-12-01): initial A3 dry run (learned residual through seal,
#     reload, M7, Table 1 and Figure 4).
# =============================================================================
from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.v07xr import v07xr_eval as EV
from seqref_mri.scripts.v07xr import v07xr_figs as FG
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.scripts.v07xr import v07xr_selftest as ST
from seqref_mri.scripts.v07xr import v07xr_train as TR

__abbr__ = "SEQREF-V07XRDR"
__version__ = "0.1"
logger = logging.getLogger(__name__)

SEED = 101
EPOCHS = {"nsf_alone": 0, "rnvp_alone": 1, "rnvp_on_nsf": 2,
          "nsf_on_nsf": 0}
FIXTURE_LAM = 1e-4                       # NSF arms only (no NSF probe here)


class V07XRDRError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRDRError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _cfg(w, root, arm, **kw) -> TR.TrainConfig:
    base = dict(arm=arm, seed=SEED, lam=FIXTURE_LAM,
                run_dir=str(root / f"{arm}_s{SEED}"), data_root=str(w["data"]),
                split_manifest=str(root / "split" / M1.SPLIT_FILE),
                split_sha256=w["split_sha"],
                calib_facts=str(root / "calib" / ST.M2.FACTS_FILE),
                calib_sha256=w["calib_sha"], max_epochs=EPOCHS[arm],
                fixture=True)
    base.update(kw)
    return TR.TrainConfig(**base)


def _with_probe(w, root, arm, **kw) -> TR.TrainConfig:
    """Probe record for this arm (seed 101), then the training config that
    uses its lambda."""
    rec = root / "probes" / f"{arm}.json"
    sha = TR.run_probe(_cfg(w, root, arm, **kw), rec)
    lam = json.loads(rec.read_bytes())["lambda"]
    extra = {}
    if TR.ARMS[arm][1] == "residual":
        extra["probe_parent_run_dir"] = kw["parent_run_dir"]
    return _cfg(w, root, arm, lam=lam, lam_record=str(rec),
                lam_record_sha256=sha, **extra, **kw)


def reproduce(cfg: TR.TrainConfig) -> dict:
    """Reload the selected checkpoint and recompute its validation rows and
    panels; they must equal the committed ones. Parent-only selections are
    compared with the frozen parent's committed selected-epoch rows."""
    r = TR.load_selected(Path(cfg.run_dir))
    data = TR.Data(cfg)
    rows, pan = TR.eval_cases(
        r["model"], r["stage"], data.val_ds, data.val_pos,
        data.split["validation"], data.cal["location_index"], cfg.device,
        cfg.lam, data.fig_ranks, label="reload")
    sel = r["selected"]
    if sel == TR.PARENT_ONLY:
        prun = FG._run(Path(cfg.parent_run_dir))
        ref, _ = FG._val(prun, prun["end"]["selected"])
        got = {x["rank"]: x["psnr"] for x in rows}
        require(all(got[k] == v["psnr"] for k, v in ref.items()),
                "A3_RELOAD_PARENT_ONLY", cfg.arm)
        return {"arm": cfg.arm, "selected": sel, "compared": "parent psnr"}
    run = FG._run(Path(cfg.run_dir))
    ref, ref_pan = FG._val(run, sel)
    require(M1.canon([ref[k] for k in sorted(ref)]) == M1.canon(rows),
            "A3_RELOAD_ROWS", f"{cfg.arm}: reloaded rows differ")
    for rank, p in pan.items():
        for k, v in p.items():
            require(np.array_equal(ref_pan[f"r{rank}_{k}"], v),
                    "A3_RELOAD_PANELS", f"{cfg.arm} r{rank} {k}")
    return {"arm": cfg.arm, "selected": sel, "compared": "rows+panels"}


def dry_run(out: Path, keep_work: bool = False) -> dict:
    out = Path(out)
    require(not out.exists(), "A3_OUT_EXISTS", str(out))
    root = Path(tempfile.mkdtemp(prefix="v07xr_a3_"))
    try:
        w = ST.make_world(root)
        man = ST.s1_s2_manifest(w, root / "split")
        w["split_sha"] = man["digest"]
        _, w["calib_sha"], _ = ST._calib(w, root / "split", man["digest"],
                                         root / "calib")
        cfgs = {"nsf_alone": _cfg(w, root, "nsf_alone")}
        TR.Run(cfgs["nsf_alone"]).run()
        pdir = cfgs["nsf_alone"].run_dir
        cfgs["rnvp_alone"] = _with_probe(w, root, "rnvp_alone")
        cfgs["rnvp_on_nsf"] = _with_probe(w, root, "rnvp_on_nsf",
                                          parent_run_dir=pdir)
        cfgs["nsf_on_nsf"] = _cfg(w, root, "nsf_on_nsf", parent_run_dir=pdir)
        for arm in ("rnvp_alone", "rnvp_on_nsf", "nsf_on_nsf"):
            TR.Run(cfgs[arm]).run()
        child = TR.load_selected(Path(cfgs["rnvp_on_nsf"].run_dir))
        require(child["selected"] != TR.PARENT_ONLY, "A3_NO_LEARNED_SELECTION",
                "rnvp_on_nsf selected the parent-only candidate")
        del child
        reloads = [reproduce(cfgs[a]) for a in TR.ARMS]
        runs = {a: {str(SEED): c.run_dir} for a, c in cfgs.items()}
        seal_p = root / "seal" / "seal.json"
        sha = EV.seal(runs, Path(cfgs["nsf_alone"].split_manifest),
                      w["split_sha"], seal_p)
        summ = EV.evaluate(seal_p, sha, str(w["data"]), root / "eval",
                           marker_dir=root / "markers")
        res = summ["table1"]["rnvp_on_nsf"]
        prim = summ["contrasts"][EV.PRIMARY]
        require(res["delta_vs_parent_db"] != 0.0
                and res["delta_vs_parent_db"] == prim["mean_db"],
                "A3_TABLE_DELTA", f"{res['delta_vs_parent_db']!r} vs "
                f"{prim['mean_db']!r}")
        rows = json.loads((root / "eval" / "test_rows.json")
                          .read_bytes())["rows"]
        nz = [r["refiner"]["correction_norm"] for r in rows
              if r["arm"] == "rnvp_on_nsf"]
        require(all(v > 0 for v in nz), "A3_ZERO_CORRECTION", str(nz))
        pan = np.load(root / "eval" / "test_panels.npz")
        corr = [k for k in pan.files
                if k.startswith(f"rnvp_on_nsf__s{SEED}__")
                and k.endswith("__correction")]
        require(len(corr) == 3 and all(np.abs(pan[k]).max() > 0
                                       for k in corr),
                "A3_FIG4_CORRECTION", str(corr))
        paper = FG.paper_outputs(seal_p, sha, root / "eval", root / "paper")
        shutil.copytree(root / "paper", out)
        report = {"abbr": __abbr__, "version": __version__,
                  "torch": torch.__version__, "selected": {
                      a: TR.load_selected(Path(c.run_dir))["selected"]
                      for a, c in cfgs.items()},
                  "reload": reloads, "contrasts": summ["contrasts"],
                  "table1_rnvp_on_nsf": res,
                  "fig4_max_abs_correction": {
                      k: float(np.abs(pan[k]).max()) for k in corr},
                  "paper_outputs": paper, "seal_sha256": sha}
        (out / "a3_report.json").write_bytes(M1.canon(report))
        logger.info("[%s] PASS: learned rnvp_on_nsf (selected %s) dPSNR vs "
                    "parent %+.6f dB = primary contrast; reloads reproduce "
                    "rows and panels; outputs in %s", __abbr__,
                    report["selected"]["rnvp_on_nsf"],
                    res["delta_vs_parent_db"], out)
        return report
    finally:
        if keep_work:
            logger.info("[%s] work tree kept: %s", __abbr__, root)
        else:
            shutil.rmtree(root, ignore_errors=True)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    ap = argparse.ArgumentParser(description=__abbr__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    try:
        dry_run(a.out, a.keep_work)
        print(f"PASS {__abbr__} v{__version__}")
        return 0
    except (V07XRDRError, EV.V07XREError, FG.V07XRFError, TR.V07XRTError,
            ST.V07XRSTError, M1.V07XRMError, C.V05LTError) as exc:
        logger.error("[%s] FAIL: %s", __abbr__, exc)
        return 2
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

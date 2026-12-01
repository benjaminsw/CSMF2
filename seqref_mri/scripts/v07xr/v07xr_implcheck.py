# SEQREF-V07XRIC v0.1 -- scripts.v07xr.v07xr_implcheck
# LIFETIME: KEEP
# =============================================================================
# Purpose: G2 completion of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278 §5):
#   rerun the registered IMPL Class-A checks A1-A10 (scripts/impl_selftest.py
#   v0.1, imported, NOT rewritten) against the V07XR training-only
#   calibration.
#   * Calibration binding: the facts file is loaded through M2
#     load_calibration (file sha256 checked, verdict PASS, recorded split
#     sha256 must equal the given split sha256); the location statistics
#     and spline_bound.B come from that file only.
#   * Context: the registered pinned fixtures F-A/F-B/F-C, P3 coordinate
#     map and generator pin (as impl_selftest.build_stage_context), but
#     with the V07XR location index and an NSF built by the V07XR builder
#     (M3 build_flow, init seed ffr.MODEL_INIT_SEED, B on all 6 layers).
#   * Scoped builder swap (reviewer option (a)): A6 and A7 each build one
#     fresh probe through ffr.build_model(); for exactly those two checks
#     ffr.build_model is replaced by a V07XR builder that (i) builds with
#     the calibrated B and ffr.MODEL_INIT_SEED, (ii) verifies B on every
#     layer, (iii) binds the registered FreeFlowModel test-registration
#     group methods (nsf_transform_parameters, conditioning_parameters,
#     mask_branch_parameters) to the probe instance, and (iv) records the
#     call. The original builder is restored in `finally` (also on
#     failure) and the restoration is verified. Each scoped check must
#     have made exactly one builder call.
#   * Thresholds and check logic are the registered ones; the historical
#     tamper-fixture suite is not rerun (it proves the gates fire and does
#     not depend on calibration).
#   * Output: write-once v07xr_implcheck_facts.json (+ .sha256) with the
#     split/calibration hashes, B, builder-call evidence, fixture split
#     membership and A1-A10 evidence. Exit 0 PASS / 2 ERROR.
#   No fallback, placeholder, mock or dummy return. The builder swap is a
#   scoped, verified substitution of the production builder, recorded in
#   the facts file.
#
# Changelog
#   v0.1 (2026-12-01): initial checker (G2 Class-A rerun; option (a) with
#     the A6 parameter-group binding required by the review).
# =============================================================================
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import types
from pathlib import Path

import torch

from seqref_mri.scripts.v07xr import v07xr_calib as M2
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.scripts.v07xr import v07xr_models as MD
from seqref_mri.src import fastmri_data as fdm
from seqref_mri.src import free_flow_runtime as ffr

__abbr__ = "SEQREF-V07XRIC"
__version__ = "0.1"
logger = logging.getLogger(__name__)

FACTS_FILE = "v07xr_implcheck_facts.json"
SCHEMA = "seqref-v07xr-implcheck/1"
SCOPED = ("a6_micro_training", "a7_mask_reachability")
GROUP_METHODS = ("nsf_transform_parameters", "conditioning_parameters",
                 "mask_branch_parameters")


class V07XRICError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRICError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _ist():
    """The registered Class-A module (imported lazily: it inserts its own
    sys.path entries)."""
    from seqref_mri.scripts import impl_selftest as IST
    return IST


# ---------------------------------------------------------------------------
# Model construction and verification
# ---------------------------------------------------------------------------
def check_bound(model, b: float, label: str) -> None:
    layers = list(model.flow.layers)
    require(len(layers) == ffr.NSF_N_LAYERS, "IMPLCHECK_LAYERS",
            f"{label}: {len(layers)} layers != {ffr.NSF_N_LAYERS}")
    bad = [i for i, la in enumerate(layers) if float(la.B) != float(b)]
    require(not bad, "IMPLCHECK_BOUND",
            f"{label}: layers {bad} do not carry B={b!r}")


def build_nsf(b: float, label: str):
    m = MD.build_flow("nsf", "standalone", init_seed=ffr.MODEL_INIT_SEED,
                      spline_b=b)
    check_bound(m, b, label)
    for name in GROUP_METHODS:
        setattr(m, name,
                types.MethodType(getattr(ffr.FreeFlowModel, name), m))
    return m


@contextlib.contextmanager
def scoped_builder(b: float, check_name: str, calls: list):
    """Replace ffr.build_model for one check; restore in finally."""
    original = ffr.build_model

    def v07xr_build_model(*, spline_b=None, init_seed=ffr.MODEL_INIT_SEED):
        require(spline_b is None, "IMPLCHECK_BUILDER_ARGS",
                f"{check_name}: unexpected spline_b={spline_b!r}")
        require(init_seed == ffr.MODEL_INIT_SEED, "IMPLCHECK_SEED",
                f"{check_name}: init_seed {init_seed} != "
                f"{ffr.MODEL_INIT_SEED}")
        m = build_nsf(b, f"{check_name} probe")
        calls.append({"check": check_name, "init_seed": init_seed,
                      "B_all_layers": float(b),
                      "n_layers": len(m.flow.layers),
                      "group_methods_bound": list(GROUP_METHODS)})
        return m

    ffr.build_model = v07xr_build_model
    try:
        yield
    finally:
        ffr.build_model = original
        require(ffr.build_model is original, "IMPLCHECK_RESTORE",
                f"{check_name}: ffr.build_model not restored")
        logger.info("[%s] %s: original builder restored", __abbr__,
                    check_name)


def run_check(name: str, fn, ctx: dict, b: float, calls: list):
    """One registered check; A6/A7 inside the scoped swap with exactly one
    builder call."""
    IST = _ist()
    try:
        if name in SCOPED:
            before = len(calls)
            with scoped_builder(b, name, calls):
                ev = fn(ctx)
            require(len(calls) - before == 1, "IMPLCHECK_BUILDER_CALLS",
                    f"{name}: {len(calls) - before} builder calls, "
                    f"expected 1")
        else:
            ev = fn(ctx)
    except IST.StageError as exc:
        fail(f"CLASS_A_{exc.error_code}", f"{name}: {exc.reason}")
    return ev


# ---------------------------------------------------------------------------
# Context and run
# ---------------------------------------------------------------------------
def fixture_splits(split: dict) -> dict:
    tr = {v["volume_id"] for v in split["train_volumes"]}
    va = {r["volume_id"] for r in split["validation"]}
    te = {r["volume_id"] for r in split["test"]}
    out = {}
    for pin in _ist().PINNED_FIXTURES:
        vid = Path(pin["file"]).name
        out[pin["label"]] = ("train" if vid in tr else "validation"
                             if vid in va else "test" if vid in te
                             else "not_in_split")
    return out


def build_context(data_root: str, cal: dict) -> dict:
    IST = _ist()
    p3 = ffr.load_p3_parent(IST.P3_ART)
    seed_prov = IST.bind_mask_seed_provenance(IST._REPO)
    ffr.enforce_generator_pin(seed_prov)
    ds = fdm.FastMRISliceDataset(data_root, split="train", mode="eval")
    fixtures = [IST._load_fixture_sample(ds, pin, p3["bindings"],
                                         cal["location_index"])
                for pin in IST.PINNED_FIXTURES]
    model = build_nsf(cal["spline_B"], "context model")
    model.eval()
    return {"p3": p3, "seed_prov": seed_prov, "dataset": ds,
            "fixtures": fixtures, "model": model,
            "loc_index": cal["location_index"]}


def run(split_path: Path, split_sha256: str, calib_path: Path,
        calib_sha256: str, data_root: str, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    require(not (out_dir / FACTS_FILE).exists(), "IMPLCHECK_EXISTS",
            str(out_dir / FACTS_FILE))
    try:
        split = M1.load_split_manifest(Path(split_path), split_sha256)
        cal = M2.load_calibration(Path(calib_path), calib_sha256)
    except (M1.V07XRMError, M2.V07XRCError) as exc:
        fail(f"IMPLCHECK_INPUT_{exc.code}", str(exc))
    require(cal["split_manifest_sha256"] == split_sha256,
            "IMPLCHECK_CALIB_SPLIT",
            "calibration was computed on another split")
    b = cal["spline_B"]
    torch.set_num_threads(1)
    IST = _ist()
    try:
        ctx = build_context(data_root, cal)
    except IST.StageError as exc:
        fail(f"CLASS_A_{exc.error_code}", f"context: {exc.reason}")
    check_bound(ctx["model"], b, "context model")
    registered_builder = ffr.build_model
    calls, evidence = [], {}
    for name, fn in IST.A_CHECKS:
        logger.info("[%s] Class-A check %s", __abbr__, name)
        evidence[name] = run_check(name, fn, ctx, b, calls)
        logger.info("[%s] %s PASS", __abbr__, name)
    require(ffr.build_model is registered_builder, "IMPLCHECK_RESTORE",
            "builder not the registered one at end")
    facts = {"schema": SCHEMA, "verdict": "PASS",
             "code": {"abbr": __abbr__, "version": __version__,
                      "class_a_source": f"{IST.SCRIPT_ID} "
                                        f"{IST.SCRIPT_VERSION}"},
             "split_manifest_sha256": split_sha256,
             "calib_facts_sha256": calib_sha256,
             "spline_B": b, "historical_spline_B": ffr.SPLINE_B,
             "model_init_seed": ffr.MODEL_INIT_SEED,
             "n_locations": len(cal["location_index"]),
             "builder_swap": {"scope": list(SCOPED), "calls": calls},
             "fixture_splits": fixture_splits(split),
             "tamper_fixtures_rerun": False,
             "evidence": json.loads(json.dumps(evidence, default=str))}
    try:
        sha = M1.write_new(out_dir / FACTS_FILE, M1.canon(facts))
    except M1.V07XRMError as exc:
        fail("IMPLCHECK_WRITE", str(exc))
    logger.info("[%s] A1-A10 PASS with B=%.17g; facts sha256 %s",
                __abbr__, b, sha)
    return {"verdict": "PASS", "facts_sha256": sha}


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    ap = argparse.ArgumentParser(prog="v07xr_implcheck")
    ap.add_argument("--split-manifest", required=True, type=Path)
    ap.add_argument("--split-sha256", required=True)
    ap.add_argument("--calib-facts", required=True, type=Path)
    ap.add_argument("--calib-sha256", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        print(json.dumps(run(a.split_manifest, a.split_sha256,
                             a.calib_facts, a.calib_sha256, a.data_root,
                             a.out_dir)))
        return 0
    except V07XRICError:
        return 2
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

# SEQREF-V07XRST v0.14 -- scripts.v07xr.v07xr_selftest
# LIFETIME: KEEP
# =============================================================================
# Purpose: T1 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278). Synthetic tests,
#   run per G0 sub-step with --part. Parts implemented: g0a (M1 manifest,
#   M2 calibration, on synthetic fastMRI-format HDF5 files in a temporary
#   directory), g0b (M3 models, M4 loss, on synthetic tensors) and g0c
#   (M5 trainer on the synthetic world). No real MRI data, no network.
#   Later parts (G0d onward, I1/I5/I6) are added by later versions;
#   --part accepts only implemented parts.
# g0a checks:
#   S1 manifest build PASS; counts; rank rule recomputed independently;
#      lower-middle slice; train/validation/test disjoint (I7).
#   S2 every recorded eval mask equals the mask the production eval-mode
#      dataset applies to that slice (independent path: dataset item).
#   S3 refusals: overwrite (ARTIFACT_EXISTS), tampered V02 source pin,
#      verify of an altered manifest (VERIFY_MISMATCH).
#   S4 calibration PASS (fixture criterion n_eff >= 1); facts reload;
#      spline-corpus exclusions equal an independent count of P0S slices in
#      validation volumes; retained-list hash recomputed.
#   S5 independent recomputation (plain numpy over the frame, no Welford,
#      no P4 code) of every location mean and population std (error
#      relative to the location's std, <= 1e-10) and of every column's
#      integer census counts (exact).
#   S6 training-only: corrupting every VALIDATION volume's k-space (x100)
#      leaves the census, statistics and spline bound bit-identical.
#   S7 consumer behaviour: the recalibrated B differs from the historical
#      literal and the pinned build_model rejects it (SPLINE_B_MISMATCH),
#      confirming the G0b builder requirement.
#   S8 support acceptance (v0.2): a frozen criterion of 817 that the
#      synthetic census cannot meet yields BLOCK with the census published
#      and no statistics; the run returns the BLOCK record, not an error.
# g0b checks (synthetic tensors, CPU; NSF models are ~257M parameters, so
#   at most two NSF models are alive at once):
#   B1 builders with the historical bound and 2 channels reproduce
#      ffr.build_model / build_v04_model bit-exactly (state and log_prob).
#   B2 a different bound reaches EVERY NSF layer and changes log_prob on
#      inputs between the two bounds.
#   B3 residual children take 4 channels; builder and stage refusals.
#   B4 (I2) zero correction reproduces the parent bitwise; an untrained
#      RealNVP child (identity at init) also reproduces it bitwise.
#   B5 (I3) translation identity of the residual log-density (exact) and
#      residual subtraction/addition in float32 within 1e-6 * max(1,|u|).
#   B6 (I4) one Adam step of RealNVP-on-NSF changes only the child; the
#      parent hash, requires_grad and eval mode are unchanged.
#   B7 loss: lambda=0 returns the per-dimension NLL; the differentiable
#      stage R0 equals the production decode_to_image within 1e-9; the
#      reconstruction gradient reaches the child.
#   B8 lambda probe: finite positive lambda, parameters unchanged,
#      deterministic on repeat; refusals for a near-zero or non-finite
#      denominator and a wrong batch count.
#   B9 prepare(): channels 0-1 are the zero-filled input, channels 2-3
#      the parent z=0 image, equal to the production CPU decode within
#      1e-6 * max(1,|x|) after the float32 cast; the cached p is the exact
#      object reused and equals a fresh parent prediction bitwise; a
#      different input tensor recomputes.
#   B10 (v0.3) parent-only candidate with a NON-IDENTITY child (after one
#      Adam step) and a NONZERO latent: decode, encode and log-density
#      equal the frozen parent's bitwise and differ from the child path.
#   B11 (v0.3) after that step (nonzero learned correction) the stage R0
#      still equals the production decode within 1e-9.
#   B12 (v0.3) device handling: .to() moves the parent with the stage
#      (dtype round trip as CPU proxy); conditioning, mask, measured data
#      or scale on another device is refused (DEVICE_MISMATCH). The CUDA
#      run itself is a host check (G3).
# g0c checks (M5; RealNVP fits on the synthetic world, CPU, 1 thread):
#   C1 uninterrupted 3-epoch fit: run_start, epochs 0-3 committed, run_end;
#      Option A roles (val rows and panels every epoch, weights epoch0/
#      best/latest, ONE resume file); disk sizes recorded.
#   C2 (I8) interrupted fits -- a crash while staging the epoch-2 resume
#      file and a crash after staging but before the epoch-2 ledger commit:
#      epoch 1 stays committed and recoverable, uncommitted files are
#      quarantined, and the resumed run ends with the SAME weights hash,
#      optimiser hash, patience state, selection and result as C1.
#   C3 patience/selection rules: reset at >= +0.01 dB (exactly), stop at 15
#      stale epochs, earliest epoch on ties, parent-only preferred on ties.
#   C4 residual RealNVP-on-NSF fit (1 epoch): parent identity in run_start,
#      parent-only candidate evaluated at epoch 0 and equal to the untrained
#      (identity) child, checkpoints hold child weights only, parent hash
#      unchanged.
#   C5 refusals: changed config on resume (RESUME_INCOMPATIBLE), a run
#      after run_end (RUN_ENDED), production settings (PRODUCTION_CONFIG).
#   C6 (v0.5) resume refused after a device change (cpu -> cpu:0, the CPU
#      proxy for cpu -> cuda) and after a backend change (CPU threads).
#   C7 (v0.5) lambda probe record: a matching record runs; a wrong lambda
#      (LAMBDA_MISMATCH) and a record for another family/role
#      (LAMBDA_RECORD_MISMATCH) are refused.
#   C8 (v0.5) parent: an nsf_alone parent run of another seed is refused
#      (PARENT_SEED_MISMATCH).
#   C9 (v0.5, I1) every committed validation row carries the M6 metrics;
#      acquired-coefficient discrepancy <= 1e-5 (registered convention).
#      v0.6: rows also carry the loss terms and the density decomposition
#      (nll = -(base density + log-det), residual <= 1e-6); residual rows
#      carry parent_psnr and delta_psnr_vs_parent (== 0 exactly for the
#      untrained identity child at epoch 0).
#   C7 v0.6: the record must hold the recomputed 100-batch manifest
#      (empty manifest refused at write, PROBE_MANIFEST_INVALID; a changed
#      manifest refused at run, LAMBDA_RECORD_MANIFEST); a residual record
#      naming another parent checkpoint hash is refused
#      (LAMBDA_RECORD_PARENT).
#   C10 (v0.7) lambda record ratio: a record whose lambda is not
#      density_norm_mean / rec_norm_mean is refused at write and, written
#      by hand with ONLY one mean changed (valid schema and file hash), at
#      run (PROBE_LAMBDA_RATIO).
#   C11 (v0.7) a validation loss that overflows (lam = 1e308) stops the
#      run with VAL_NON_FINITE and a terminal ledger run_end with status
#      numerical_failure; nothing is committed.
#   C14 (v0.14) apply_cuda_determinism("cuda:0") sets
#      cudnn.deterministic=True and cudnn.benchmark=False and
#      backend_identity reports both; "cpu" leaves the flags unchanged.
#      (Flag logic only; the CUDA reproducibility itself is g3r.)
#   C12 (v0.9) a PRODUCTION-mode (fixture=False) seed-101 probe with no
#      input lambda record runs and publishes its record; production
#      training with the same empty record is refused (PRODUCTION_CONFIG);
#      a probe given an input record is refused (PROBE_INPUT_RECORD); a
#      seed other than 101 is refused (PROBE_SEED).
#   C13 (v0.9) the streamed probe (one batch prepared and scored at a
#      time) reproduces the list-of-batches probe exactly (both gradient
#      means and lambda); a parameter changed between batches is refused
#      (PROBE_UPDATED_PARAMS, per-tensor digest, no on-device copy).
# g0e checks (M7 evaluation, M8 figures; synthetic world, 2 seeds):
#   E1 seal + single sealed evaluation of all four arms; rnvp_on_nsf is an
#      epoch-0 parent-only selection, so its contrast vs nsf_alone is
#      EXACTLY 0 dB per volume, in the mean, CI and Table 1; parent_psnr of
#      residual rows equals the sealed nsf_alone PSNR exactly; zero-fill
#      baseline identical across arms; bootstrap reproducible (seed 707).
#   E2 refusals: second evaluation of the same seal (TEST_ALREADY_
#      EVALUATED), v0.8: and of a byte copy of the seal under another name
#      (one-use marker keyed to benchmark + phase), a fixture without its
#      own marker directory (MARKER_DIR_REQUIRED), runs listed under the
#      wrong seed (SEAL_RUN_LABEL), a
#      residual whose parent is not the sealed same-seed nsf_alone run
#      (SEAL_PARENT_MAPPING), a missing arm (SEAL_ARMS).
#   E3 (I6) a second seal of the same runs (fixture: separate marker
#      directory) gives byte-identical rows and summary files and
#      numerically equal panel arrays (the .npz files are not compared
#      byte for byte); test_cost.json is timing and is not compared.
#   E4 M8: end-of-fit selected/final panels for every run (parent-only
#      labelled), Table 1 and Figures 2-5 written from saved outputs.
#   E6 (v0.8) row grid: a duplicated row (41 of 40), one volume removed
#      from every arm and seed, and an unexpected extra row are refused
#      (TEST_ROWS_DUPLICATE / _MISSING / _UNEXPECTED) before any contrast.
#   E7 (v0.8) cost: test_cost.json has chain latency, prepare/reconstruct
#      time and parameters for every arm/seed (residual chain = child +
#      parent; a parent-only selection's chain = the parent, with a note);
#      training wall time from epoch_wall_s; Table 1 carries the cost
#      columns.
#   E8 (v0.8) P timing preflight on a production-shaped config: forced to
#      a 1-epoch fixture scratch run; epoch time, updates, disk per commit;
#      an existing report is refused. v0.9: epoch time runs through the
#      completed checkpoint commit (total = train+val + commit).
#   E5 a learned 1-epoch RealNVP residual: nonzero corrections, defined
#      cosines, fit panels and Figure 5 rendered. NSF arms are epoch-0
#      fixtures in g0e (an NSF batch-32 step exceeds the 8 GB sandbox).
# g0d checks (M6 metrics, synthetic arrays):
#   D1 NMSE, correction norms, cosine and the error-change identity
#      ||c||^2 - 2Re<c,r> = ||u_hat-u||^2 - ||p-u||^2 against independent
#      numpy (relative error <= 1e-12); undefined cosine with reasons for a
#      zero correction and a zero parent error; zero reference energy ->
#      NMSE undefined; outcomes improved/worsened/unchanged; non-finite
#      NLL refused (METRIC_NON_FINITE); v0.6: finite inputs whose NMSE
#      ratio overflows (tiny reference energy, large error) are refused
#      (METRIC_NON_FINITE), not returned as inf.
#   D3 (v0.13) g3r all_diffs: 60 differing list entries all reported;
#      shared entries compared when lengths differ; signed zero reported.
#   D4 (v0.13) g3r tensor report: +0.0 vs -0.0 -> bytes differ with zero
#      numeric difference; identical tensors -> no report; dtype change
#      reported.
#   D2 (v0.10) M8 Table 1 on a declared fixture summary with mixed seeds
#      (rnvp_on_nsf: s101 parent-only, s202 learned epoch 7): per-seed
#      parameters (256.6* / 289.5), latency and selection, "*" footnote;
#      no first-seed-only value. Formatting fixture only: numbers are set,
#      not measured.
# g2 checks (v07xr_implcheck; registered impl_selftest bodies, CPU):
#   H1 A6 and A7 (registered bodies) pass inside the scoped builder swap
#      with the calibrated-style bound B=5.229143865574003: exactly one
#      builder call each, init seed ffr.MODEL_INIT_SEED, B on all 6 layers,
#      the three FreeFlowModel group methods bound on the probe; the
#      original ffr.build_model is restored after each. A1 and A10 pass
#      on a V07XR-built context model.
#   H2 a model whose layers carry another bound is refused
#      (IMPLCHECK_BOUND).
#   H3 a check failing inside the swap (A6 with the registered NaN
#      injection) surfaces as CLASS_A_A6_NON_FINITE and the original
#      builder is restored.
#   H4 a scoped check that never calls the builder is refused
#      (IMPLCHECK_BUILDER_CALLS).
#   H5 a wrong calibration hash is refused before any check runs.
#   Fixture-bound checks (A2-A5, A8, A9) need the registered P3 parent and
#   real data: host only.
# g3r checks (G3 same-device resume; `--device`, default cpu):
#   R1 an uninterrupted 3-epoch RealNVP fixture fit on the given device is
#      the reference; R2 the two C2 crash points (staging the epoch-2
#      resume file; after staging, before the epoch-2 ledger commit) are
#      run on the SAME device and resumed. The resumed run must equal the
#      reference EXACTLY in result, weights_state_sha256, optimizer_sha256,
#      patience, selection, epoch, step and the saved RNG states (python,
#      numpy, torch CPU, torch CUDA). No tolerance: on divergence the first
#      differing state path is reported and the check fails.
#   v0.13: R0 runs a second uninterrupted reference on the same device and
#      compares it the same way; all differing paths are reported, with a
#      tensor-level comparison of the final resume files; the check fails
#      at the end if R0 or any R2 differs; failures keep the work tree.
# CONVENTION: logger.error + V07XRSTError(code); exit 0 PASS / 2 failure.
#   No fallback, no mock, no placeholder, no silent pass.
# Changelog
#   v0.14 (2026-12-02): C14 -- apply_cuda_determinism sets the cuDNN flags
#     for a CUDA device and leaves them untouched for CPU; the backend
#     identity reports them (M5 v0.7).
#   v0.13 (2026-12-02, DRAFT for review): g3r diagnostics after the first
#     CUDA divergence -- R0 repeats the uninterrupted reference (shows
#     whether variation occurs without resuming); every differing state is
#     reported, not only the first; the final resume files are compared
#     tensor by tensor (model weights and Adam state: dtype, device, shape,
#     original-byte equality, max |diff| and numeric differing count;
#     param_groups) with the complete (untruncated) report
#     written to diag_*.json in the work tree; the working directory is
#     kept on failure (path logged) and removed on success.
#     Review edits: all_diffs is uncapped and compares shared list entries
#     when lengths differ; tensor reports separate byte equality from
#     numeric difference; D3/D4 regression cases in g0d.
#   v0.12 (2026-12-01): part g3r -- same-device exact resume (G3) with
#     `--device` (default cpu; cuda refused if unavailable); exact
#     comparison of result, weights, optimiser, patience, selection,
#     epoch, step and saved RNG states; first differing state reported.
#   v0.11 (2026-12-01): part g2 (H1-H5) for the G2 Class-A checker
#     v07xr_implcheck v0.1 (scoped builder swap, A6 group binding, bound
#     check, restoration after failure, calibration binding).
#   v0.10 (2026-12-01): D2 -- Table 1 with mixed seeds (one parent-only,
#     one learned child) reports per-seed chain parameters, latency and
#     selection, and marks the parent-only seed (M8 v0.4).
#   v0.9 (2026-12-01): fifth review -- C12 production probe validation,
#     C13 streamed probe == list probe and parameter-integrity refusal;
#     E8 checks the epoch time through the checkpoint commit.
#   v0.8 (2026-12-01): fourth review -- E2 seal-copy and marker refusals,
#     E3 wording (panels numerically equal), E6 row-grid refusals, E7 cost.
#   v0.7 (2026-12-01): third review -- C10 lambda ratio refusal, C11
#     numerical_failure terminal entry; part g0e (E1-E4) for M7/M8.
#   v0.6 (2026-12-01): G0c/M6 review -- C7 manifest and parent-hash
#     refusals, C9 loss/density/paired-PSNR fields, D1 NMSE overflow case;
#     probe parent via parent_selection(run_dir, seed, split, calib).
#   v0.5 (2026-12-01): g0c C6-C9 (identity binding, lambda record, parent
#     seed, M6 rows / I1) and part g0d (D1) for M5 v0.2 / M6 v0.1; C4 now
#     trains its parent as an epoch-0-only nsf_alone fixture run.
#   v0.4 (2026-12-01): part g0c (C1-C5) for M5; B12 extended to the mask,
#     measured data and scale (M3 v0.3).
#   v0.3 (2026-12-01): G0b review fixes -- B9 uses prepare() and checks
#     the cache; B10-B12 added; B7 now also repeated after the Adam step.
#   v0.2 (2026-12-01): part g0b (B1-B9) for M3/M4; S8 for the frozen
#     V07XR support criterion (M2 v0.2); world builder keeps ids for S4.
#   v0.1 (2026-12-01): created with part g0a (G0a).
# =============================================================================
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.v07xr import v07xr_calib as M2
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.src import fastmri_data as fdm
from seqref_mri.src import free_flow_runtime as ffr

logger = logging.getLogger("seqref_mri.v07xr_selftest")

__version__ = "0.14"
__abbr__ = "SEQREF-V07XRST"

PARTS = ("g0a", "g0b", "g0c", "g0d", "g0e", "g2", "g3r")
REL_TOL = 1e-10
TRAIN_REL = "knee_singlecoil_train/singlecoil_train"
VAL_REL = "knee_singlecoil_val/singlecoil_val"


class V07XRSTError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRSTError(code, message)


def check(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def expect_error(fn, err_cls, code: str) -> None:
    try:
        fn()
    except err_cls as exc:
        check(exc.code == code, "WRONG_REFUSAL",
              f"expected {code}, got {exc.code}")
        return
    fail("REFUSAL_MISSING", f"expected {code}, call succeeded")


# ---------------------------------------------------------------------------
# Synthetic fastMRI-format world
# ---------------------------------------------------------------------------
def _write_volume(path: Path, n_slices: int, rng) -> None:
    hw = 128
    img = (rng.standard_normal((n_slices, hw, hw))
           + 1j * rng.standard_normal((n_slices, hw, hw))).astype(np.complex64)
    yy, xx = np.mgrid[-1:1:hw * 1j, -1:1:hw * 1j]
    img *= (1.0 + 4.0 * np.exp(-(xx ** 2 + yy ** 2) * 3.0)).astype(np.float32)
    k = fdm.fft2c(torch.from_numpy(img)).numpy().astype(np.complex64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.create_dataset("kspace", data=k)
        h.create_dataset("reconstruction_esc",
                         data=np.abs(img[:, 16:112, 16:112]).astype(
                             np.float32))
        h.attrs["max"] = float(np.abs(img).max())


def _write_v02(path: Path, doc: dict) -> tuple:
    body = dict(doc)
    content = C.sha256_bytes(C.canonical_json(body))
    body["manifest_sha256"] = content
    raw = json.dumps(body, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    fsha = hashlib.sha256(raw).hexdigest()
    Path(str(path) + ".sha256").write_text(f"{fsha}  {path.name}\n")
    return fsha, content


def make_world(root: Path, *, n_pool=14, n_hold=5, n_val=3, seed=7) -> dict:
    rng = np.random.default_rng(seed)
    data = root / "data"
    for i in range(n_pool):
        _write_volume(data / TRAIN_REL / f"file{1000 + i}.h5",
                      int(rng.integers(3, 7)), rng)
    for i in range(n_hold):
        _write_volume(data / VAL_REL / f"file{2000 + i}.h5",
                      int(rng.integers(3, 7)), rng)
    ds_tr = fdm.FastMRISliceDataset(str(data), split="train", mode="eval")
    ds_va = fdm.FastMRISliceDataset(str(data), split="val", mode="eval")
    tr_entries = [{"file": p.relative_to(data).as_posix(),
                   "slice_index": int(s), "dataset_index": k}
                  for k, (p, s) in enumerate(ds_tr.index)]
    order = rng.permutation(len(tr_entries))       # V02 epoch order: shuffled
    by_vol: dict = {}
    for k, (p, s) in enumerate(ds_va.index):
        by_vol.setdefault(p.relative_to(data).as_posix(), []).append(
            {"file": p.relative_to(data).as_posix(), "slice_index": int(s),
             "dataset_index": k})
    hold = []
    for o, (f, sl) in enumerate(by_vol.items()):
        e = dict(sl[(len(sl) - 1) // 2])
        e["volume_ordinal"] = o
        hold.append(e)
    man = root / "v02"
    man.mkdir()
    tr_sha = _write_v02(man / "v02_epoch0_manifest.json", {
        "schema": C.V02_SCHEMA, "kind": "train_epoch", "epoch": 0,
        "entries": [tr_entries[int(i)] for i in order]})
    ho_sha = _write_v02(man / "v02_holdout_manifest.json", {
        "schema": C.V02_SCHEMA, "kind": "holdout", "entries": hold})
    sources = {"train": ("v02_epoch0_manifest.json", "train_epoch", *tr_sha),
               "holdout": ("v02_holdout_manifest.json", "holdout", *ho_sha)}
    expect = M1.Expect(train_pool_volumes=n_pool,
                       train_pool_slices=len(tr_entries),
                       holdout_volumes=n_hold, n_val_target=n_val)
    n_sub = min(20, len(tr_entries) - 1)
    idx = sorted(int(i) for i in rng.choice(len(tr_entries), n_sub,
                                            replace=False))
    s_ref = 15.5
    p0s = {"schema": C.P0S_SCHEMA, "verdict": "PASS",
           "s_ref": {"value": s_ref, "valid_for_downstream": True},
           "dataset": {"population_size": len(tr_entries)},
           "sampling": {"canonical_sorted_indices": idx}}
    p0s_path = root / "p0s.json"
    p0s_path.write_bytes(json.dumps(p0s).encode("utf-8"))
    return {"data": data, "man": man, "sources": sources, "expect": expect,
            "p0s": p0s_path, "p0s_sha": C.sha256_file(p0s_path),
            "s_ref": s_ref, "p0s_idx": idx, "ds_tr": ds_tr}


# ---------------------------------------------------------------------------
# g0a checks
# ---------------------------------------------------------------------------
def s1_s2_manifest(w: dict, out: Path) -> dict:
    kw = {"sources": w["sources"], "expect": w["expect"]}
    digest = M1.build(w["man"], out, **kw)
    doc = M1.load_split_manifest(out / M1.SPLIT_FILE, digest)
    ex = w["expect"]
    pool = {}
    for p, s in w["ds_tr"].index:
        pool.setdefault(p.name, []).append(int(s))
    ranked = sorted(pool, key=lambda v: (hashlib.sha256(
        f"V07XR-v1|{v}".encode()).hexdigest(), v))
    val = [r["volume_id"] for r in doc["validation"]]
    check(val == ranked[:ex.n_val_target], "S1_RANK", f"{val}")
    tr = [r["volume_id"] for r in doc["train_volumes"]]
    te = [r["volume_id"] for r in doc["test"]]
    check(not set(val) & set(tr) and not (set(val) | set(tr)) & set(te),
          "S1_DISJOINT", "I7 split disjointness")
    check(len(tr) + len(val) == ex.train_pool_volumes, "S1_COVER", "")
    n_tr = sum(len(pool[v]) for v in tr)
    check(doc["counts"]["train_slices"] == n_tr == len(doc["train_slices"]),
          "S1_TRAIN_SLICES", f"{doc['counts']['train_slices']} vs {n_tr}")
    check(doc["counts"]["updates_per_epoch"] == -(-n_tr // 32),
          "S1_UPDATES", "")
    for r in doc["validation"]:
        check(r["slice_index"] == (len(pool[r["volume_id"]]) - 1) // 2,
              "S1_LOWER_MIDDLE", r["volume_id"])
    # S2: recorded eval masks == the production eval-mode dataset's masks
    ds_va = fdm.FastMRISliceDataset(str(w["data"]), split="val", mode="eval")
    for rows, ds in ((doc["validation"], w["ds_tr"]), (doc["test"], ds_va)):
        for r in rows:
            item = ds[int(r["v02_dataset_index"])]
            check(item["meta"]["file"] == r["file"] and
                  int(item["meta"]["slice_index"]) == r["slice_index"],
                  "S2_ROW_BINDING", r["file"])
            cols = [int(c) for c in np.flatnonzero(item["mask"].numpy())]
            check(cols == r["acquired_columns"] and
                  int(item["meta"]["mask_seed"]) == r["eval_mask_seed"],
                  "S2_EVAL_MASK", f"{r['file']} slice {r['slice_index']}")
    logger.info("[%s] S1/S2 PASS: %d train vols (%d slices), %d val, %d test",
                __abbr__, len(tr), n_tr, len(val), len(te))
    return {"digest": digest, "doc": doc}


def s3_refusals(w: dict, out: Path) -> None:
    kw = {"sources": w["sources"], "expect": w["expect"]}
    expect_error(lambda: M1.build(w["man"], out, **kw), M1.V07XRMError,
                 "ARTIFACT_EXISTS")
    bad = dict(w["sources"])
    bad["train"] = (*bad["train"][:2], "0" * 64, bad["train"][3])
    expect_error(lambda: M1.build_payload(w["man"], sources=bad,
                                          expect=w["expect"]),
                 M1.V07XRMError, "V02_V02_SOURCE_HASH_MISMATCH")
    alt = out.parent / "altered"
    shutil.copytree(out, alt)
    p = alt / M1.SPLIT_FILE
    doc = json.loads(p.read_bytes())
    doc["validation"][0]["slice_index"] += 1
    p.write_bytes(M1.canon(doc))
    expect_error(lambda: M1.verify(w["man"], alt, **kw), M1.V07XRMError,
                 "VERIFY_MISMATCH")
    logger.info("[%s] S3 PASS: overwrite, source pin, verify refusals",
                __abbr__)


FIXTURE_N_EFF_MIN = 1       # synthetic census of 11 volumes


def _calib(w: dict, split_dir: Path, digest: str, out: Path,
           n_eff_min: int = FIXTURE_N_EFF_MIN) -> tuple:
    res = M2.run(split_dir / M1.SPLIT_FILE, digest, str(w["data"]),
                 w["p0s"], out, p0s_sha256=w["p0s_sha"],
                 p0s_value=w["s_ref"], n_eff_min=n_eff_min)
    return (json.loads((out / M2.FACTS_FILE).read_bytes()),
            res["facts_sha256"], res["verdict"])


def s4_s5_calib(w: dict, man: dict, split_dir: Path, out: Path) -> dict:
    facts, fsha, verdict = _calib(w, split_dir, man["digest"], out)
    check(verdict == facts["verdict"] == "PASS", "S4_VERDICT", verdict)
    cal = M2.load_calibration(out / M2.FACTS_FILE, fsha)
    check(np.isfinite(cal["spline_B"]) and cal["spline_B"] > 0, "S4_B", "")
    val_files = {r["file"] for r in man["doc"]["validation"]}
    n_excl = sum(1 for i in w["p0s_idx"]
                 if w["ds_tr"].index[i][0].relative_to(w["data"]).as_posix()
                 in val_files)
    sb = facts["spline_bound"]
    check(sb["excluded_validation_slices"] == n_excl and
          sb["corpus_slices"] == len(w["p0s_idx"]) - n_excl,
          "S4_SPLINE_CORPUS", f"{sb['excluded_validation_slices']} vs {n_excl}")
    ids = [f"{w['ds_tr'].index[i][0].relative_to(w['data']).as_posix()}|"
           f"{int(w['ds_tr'].index[i][1])}" for i in w["p0s_idx"]
           if w["ds_tr"].index[i][0].relative_to(w["data"]).as_posix()
           not in val_files]
    check(sb["retained"] == ids and sb["retained_sha256"] == hashlib.sha256(
        ("\n".join(ids) + "\n").encode()).hexdigest(), "S4_RETAINED", "")
    # S5: independent recomputation over the frame (plain numpy)
    ds = fdm.FastMRISliceDataset(str(w["data"]), split="train", mode="train")
    ds.set_epoch(0)
    pos = {(p.relative_to(w["data"]).as_posix(), int(s)): k
           for k, (p, s) in enumerate(ds.index)}
    obs: dict = {}
    files_per_col: dict = {}
    for r in man["doc"]["train_slices"]:
        it = ds[pos[(r["file"], r["slice_index"])]]
        m = it["mask"].numpy()
        x = it["x_true"].numpy().astype(np.float64)
        xc = (x[0] + 1j * x[1]) / float(it["meta"]["file_attr_max"])
        k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(xc), norm="ortho"))
        for c in np.flatnonzero(~m):
            files_per_col.setdefault(int(c), {}).setdefault(r["file"], 0)
            files_per_col[int(c)][r["file"]] += 1
            for row in range(96):
                obs.setdefault((row, int(c)), []).append(k[row, c])
    worst = 0.0
    locs = {(L["row"], L["column"]): L for L in
            facts["statistics"]["locations"]}
    check(set(locs) == set(obs), "S5_LOCATION_SET", "")
    for key, v in obs.items():
        a = np.asarray(v)
        for ch, comp in (("re", a.real), ("im", a.imag)):
            L = locs[key]
            sd = comp.std(ddof=0)
            for got, ref in ((L[f"mean_{ch}"], comp.mean()),
                             (L[f"raw_std_{ch}"], sd)):
                worst = max(worst, abs(got - ref) / max(1e-300, sd))
    check(worst <= REL_TOL, "S5_MOMENTS", f"max rel err {worst:.3e}")
    for col in facts["census"]["columns"]:
        w_ = files_per_col.get(col["column"], {})
        n = sum(w_.values())
        s2 = sum(x * x for x in w_.values())
        check(col["n_free_raw"] == n and col["sum_w2"] == s2,
              "S5_CENSUS", f"column {col['column']}")
    logger.info("[%s] S4/S5 PASS: B=%.6f, %d locations, moments max rel err "
                "%.2e, census exact", __abbr__, cal["spline_B"], len(locs),
                worst)
    return {"facts": facts, "cal": cal}


def s6_training_only(w: dict, man: dict, split_dir: Path, ref: dict,
                     root: Path) -> None:
    for r in man["doc"]["validation"]:
        p = w["data"] / r["file"]
        with h5py.File(p, "r+") as h:
            h["kspace"][...] = h["kspace"][...] * np.complex64(100.0)
    facts, _, _ = _calib(w, split_dir, man["digest"], root / "calib_corrupt")
    for k in ("census", "statistics", "spline_bound"):
        check(M1.canon(facts[k]) == M1.canon(ref["facts"][k]),
              "S6_VALIDATION_LEAK", f"section {k} changed")
    logger.info("[%s] S6 PASS: validation corruption leaves calibration "
                "bit-identical", __abbr__)


def s7_builder(ref: dict) -> None:
    b = ref["cal"]["spline_B"]
    check(b != ffr.SPLINE_B, "S7_SAME_B", "synthetic B equals the literal")
    try:
        ffr.build_model(spline_b=b)
    except ffr.FreeFlowError as exc:
        check(getattr(exc, "code", "") == "SPLINE_B_MISMATCH",
              "S7_WRONG_CODE", str(exc))
        logger.info("[%s] S7 PASS: pinned build_model rejects B=%.6f "
                    "(G0b needs the V07XR builder)", __abbr__, b)
        return
    fail("S7_ACCEPTED", "pinned build_model accepted a recalibrated B")


def s8_block(w: dict, man: dict, split_dir: Path, root: Path) -> None:
    out = root / "calib_block"
    facts, fsha, verdict = _calib(w, split_dir, man["digest"], out,
                                  n_eff_min=M2.N_EFF_MIN_V07XR)
    crit = facts["census"]["criterion"]
    check(verdict == facts["verdict"] == "BLOCK" and crit["n_eff_min"] == 817
          and len(crit["failing_columns"]) == 88, "S8_BLOCK", verdict)
    check("statistics" not in facts and "spline_bound" not in facts,
          "S8_BLOCK_CONTENT", "BLOCK facts must not carry statistics")
    expect_error(lambda: M2.load_calibration(out / M2.FACTS_FILE, fsha),
                 M2.V07XRCError, "CALIB_NOT_PASS")
    logger.info("[%s] S8 PASS: criterion 817 -> BLOCK published, not "
                "consumable", __abbr__)


def run_g0a() -> None:
    root = Path(tempfile.mkdtemp(prefix="v07xr_g0a_"))
    try:
        w = make_world(root)
        split_dir = root / "split"
        man = s1_s2_manifest(w, split_dir)
        s3_refusals(w, split_dir)
        ref = s4_s5_calib(w, man, split_dir, root / "calib")
        s6_training_only(w, man, split_dir, ref, root)
        s7_builder(ref)
        s8_block(w, man, split_dir, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# g0b checks (M3 models, M4 loss) on synthetic tensors
# ---------------------------------------------------------------------------
B_ALT = 3.5853751379053849          # a bound different from the literal
ADD_TOL = 1e-6                      # float32 residual sub/add, x max(1,|u|)
DECODE_TOL = 1e-9                   # = registered f03 tolerance


def _synthetic_batch(cond_channels: int, b: int = 2, seed: int = 3) -> dict:
    """Synthetic tensors in the production layout; standardisation vectors
    come from a synthetic location table through the production gate."""
    from seqref_mri.src import residual_decoder as dec
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    centre = ffr.CENTRE_COLUMNS
    locs = [{"row": r, "column": c,
             "applied_mean_re": float(rng.normal(0, 1e-3)),
             "applied_mean_im": float(rng.normal(0, 1e-3)),
             "applied_scale_re": float(rng.uniform(5e-3, 2e-2)),
             "applied_scale_im": float(rng.uniform(5e-3, 2e-2))}
            for r in range(96) for c in range(96) if c not in centre]
    loc_index = ffr.build_location_index(locs)
    maps, masks = [], []
    for i in range(b):
        m = fdm.make_cartesian_mask(96, seed=500 + i)
        cmap = dec.build_coordinate_map([int(c) for c in np.flatnonzero(m)],
                                        96, 96)
        maps.append((cmap, ffr.standardisation_vectors(cmap, loc_index)))
        masks.append(torch.as_tensor(m))
    return {"u_s": torch.randn(b, ffr.FLOW_DIM_REAL, generator=g) * 0.5,
            "cond": torch.randn(b, cond_channels, 96, 96, generator=g) * 0.1,
            "mask": torch.stack(masks),
            "y": torch.complex(torch.randn(b, 96, 96, generator=g),
                               torch.randn(b, 96, 96, generator=g)),
            "amax": torch.rand(b, generator=g) + 0.5,
            "tgt_norm": torch.rand(b, 1, 96, 96, generator=g),
            "maps": maps}


def _free(*objs) -> None:
    import gc
    for o in objs:
        del o
    gc.collect()


def b1_equivalence(MD) -> None:
    from seqref_mri.scripts import v04_model as v04m
    bt = _synthetic_batch(2)
    seed = ffr.MODEL_INIT_SEED
    for fam, ref_fn, kw in (
            ("nsf", lambda: ffr.build_model(init_seed=seed),
             {"spline_b": ffr.SPLINE_B}),
            ("realnvp", lambda: v04m.build_v04_model(init_seed=seed), {})):
        ref = ref_fn()
        new = MD.build_flow(fam, "standalone", init_seed=seed, **kw)
        check(MD.state_sha256(ref) == MD.state_sha256(new), "B1_STATE",
              fam)
        with torch.no_grad():
            a = ref.log_prob_free(bt["u_s"], bt["cond"], bt["mask"])
            c = new.log_prob_free(bt["u_s"], bt["cond"], bt["mask"])
        check(torch.equal(a, c), "B1_LOG_PROB", fam)
        _free(ref, new)
    logger.info("[%s] B1 PASS: NSF and RealNVP builders bit-exact vs the "
                "registered builders", __abbr__)


def b2_bound(MD) -> None:
    lit = MD.build_flow("nsf", "standalone", init_seed=7,
                        spline_b=ffr.SPLINE_B)
    alt = MD.build_flow("nsf", "standalone", init_seed=7, spline_b=B_ALT)
    check(all(float(L.B) == B_ALT for L in alt.flow.layers)
          and len(alt.flow.layers) == ffr.NSF_N_LAYERS, "B2_EVERY_LAYER", "")
    alt.load_state_dict(lit.state_dict())      # same weights, other bound
    bt = _synthetic_batch(2)
    u = torch.full_like(bt["u_s"], 0.5 * (B_ALT + ffr.SPLINE_B))
    with torch.no_grad():
        d = (lit.log_prob_free(u, bt["cond"], bt["mask"])
             - alt.log_prob_free(u, bt["cond"], bt["mask"])).abs().max()
    check(float(d) > 0.0, "B2_NO_EFFECT", "bound did not change log_prob")
    expect_error(lambda: MD.build_flow("nsf", "standalone", init_seed=7),
                 MD.V07XRMDError, "SPLINE_B_REQUIRED")
    expect_error(lambda: MD.build_flow("realnvp", "standalone", init_seed=7,
                                       spline_b=B_ALT),
                 MD.V07XRMDError, "SPLINE_B_NOT_APPLICABLE")
    _free(lit, alt)
    logger.info("[%s] B2 PASS: bound %.6f on all %d layers; log_prob "
                "changes by %.3e", __abbr__, B_ALT, ffr.NSF_N_LAYERS, float(d))


def b3_to_b9(MD, LS) -> None:
    from seqref_mri.src.flows import v03_objective as v03l
    parent = MD.build_flow("nsf", "standalone", init_seed=11,
                           spline_b=B_ALT)
    # B3 residual construction and refusals
    for fam, kw in (("realnvp", {}), ("nsf", {"spline_b": B_ALT})):
        ch = MD.build_flow(fam, "residual", init_seed=12, **kw)
        check(ch.in_channels == 4 and ch.flow.cond.in_channels == 4,
              "B3_CHANNELS", fam)
        if fam == "nsf":
            st_nsf = MD.ResidualStage(ch, parent)      # NSF-on-NSF builds
            check(st_nsf.parent_sha256 == MD.state_sha256(parent),
                  "B3_NSF_STAGE", "")
            _free(st_nsf)
        _free(ch)
    child = MD.build_flow("realnvp", "residual", init_seed=12)
    two_ch = MD.build_flow("realnvp", "standalone", init_seed=12)
    expect_error(lambda: MD.ResidualStage(two_ch, parent), MD.V07XRMDError,
                 "CHILD_NOT_RESIDUAL")
    expect_error(lambda: MD.ResidualStage(child, child), MD.V07XRMDError,
                 "PARENT_NOT_STANDALONE")
    _free(two_ch)
    stage = MD.ResidualStage(child, parent)
    check(not any(n.startswith("_parent") or n.startswith("parent")
                  for n, _ in stage.named_parameters()), "B3_PARENT_PARAMS",
          "parent parameters leak into the stage")
    logger.info("[%s] B3 PASS: 4-channel children; stage refusals; parent "
                "outside the stage's parameters", __abbr__)
    b2 = _synthetic_batch(2)
    # B9 prepare(): conditioning, CPU-reference agreement, cache
    cond4 = stage.prepare(b2["cond"], b2["mask"], b2["y"], b2["amax"],
                          b2["maps"])
    check(torch.equal(cond4[:, :2], b2["cond"]), "B9_ZERO_FILLED", "")
    z0 = torch.zeros(1, ffr.FLOW_DIM_REAL)
    for i in range(2):
        x = ffr.decode_to_image(parent, z0, b2["cond"][i:i + 1],
                                b2["mask"][i:i + 1], b2["y"][i:i + 1],
                                b2["amax"][i:i + 1], *b2["maps"][i])
        ref = torch.stack([x[0].real, x[0].imag]).to(torch.float32)
        d = float((cond4[i, 2:] - ref).abs().max())
        check(d <= ADD_TOL * max(1.0, float(ref.abs().max())),
              "B9_PARENT_IMAGE", f"{i}: {d:.3e}")
    p_cached = stage.parent_scalars(cond4, b2["mask"])
    check(p_cached is stage._cache[2], "B9_CACHE_NOT_USED", "")
    p_fresh = stage.parent_scalars(cond4.clone(), b2["mask"])
    check(p_fresh is not p_cached and torch.equal(p_fresh, p_cached),
          "B9_CACHE_VALUE", "")
    logger.info("[%s] B9 PASS: prepare() = zero-filled + parent image "
                "(CPU reference max diff %.2e); cached p reused and exact",
                __abbr__, d)
    b4 = dict(b2, cond=cond4)
    # B4 (I2) zero correction and identity-at-init child
    zz = torch.zeros(2, ffr.FLOW_DIM_REAL)
    with torch.no_grad():
        p = parent.decode_scalars(zz, b2["cond"], b2["mask"])
        stage.zero_correction = True
        s_zero = stage.decode_scalars(zz, cond4, b2["mask"])
        stage.zero_correction = False
        s_init = stage.decode_scalars(zz, cond4, b2["mask"])
    check(torch.equal(s_zero, p), "B4_ZERO_CORRECTION", "")
    check(torch.equal(s_init, p), "B4_IDENTITY_INIT", "RealNVP child at init")
    logger.info("[%s] B4 PASS (I2): zero correction and untrained child "
                "reproduce the parent bitwise", __abbr__)
    # B5 (I3) translation identity and sub/add tolerance
    with torch.no_grad():
        lp_stage = stage.log_prob_free(b4["u_s"], cond4, b4["mask"])
        lp_child = child.log_prob_free(b4["u_s"] - p, cond4, b4["mask"])
    check(torch.equal(lp_stage, lp_child), "B5_TRANSLATION", "")
    err = float((((b4["u_s"] - p) + p) - b4["u_s"]).abs().max())
    lim = ADD_TOL * max(1.0, float(b4["u_s"].abs().max()))
    check(err <= lim, "B5_SUB_ADD", f"{err:.3e} > {lim:.3e}")
    logger.info("[%s] B5 PASS (I3): translation exact; sub/add err %.2e <= "
                "%.2e", __abbr__, err, lim)
    # B7 loss contract
    out0 = LS.stage_loss(stage, b4, 0.0)
    nll_ref = -stage.log_prob_free(b4["u_s"], cond4, b4["mask"]).mean() \
        / ffr.FLOW_DIM_REAL
    check(out0["rec"] is None and torch.equal(out0["total"],
                                              out0["nll_per_dim"])
          and abs(float(out0["total"]) - float(nll_ref)) == 0.0,
          "B7_LAMBDA0", "")
    x_diff = v03l.r0_reconstruction_differentiable(
        stage, cond4, b4["mask"], b4["y"], b4["amax"], b4["maps"])
    for i in range(2):
        x_prod = ffr.decode_to_image(stage, z0, cond4[i:i + 1],
                                     b4["mask"][i:i + 1], b4["y"][i:i + 1],
                                     b4["amax"][i:i + 1], *b4["maps"][i])
        d = float((x_diff[i] - x_prod[0].to(torch.complex128)).abs().max())
        check(d <= DECODE_TOL, "B7_R0_DECODE", f"{d:.3e}")
    stage.zero_grad(set_to_none=True)
    LS.rec_term(stage, b4).backward()
    check(any(q.grad is not None and float(q.grad.abs().sum()) > 0
              for q in child.parameters()), "B7_REC_GRAD", "")
    check(all(q.grad is None for q in parent.parameters()),
          "B7_PARENT_GRAD", "")
    stage.zero_grad(set_to_none=True)
    logger.info("[%s] B7 PASS: lambda=0 path, stage R0 == production "
                "decode (<= %.0e), gradient reaches child only", __abbr__,
                DECODE_TOL)
    # B6 (I4) one Adam step changes only the child
    h_par, h_child = stage.parent_sha256, MD.state_sha256(child)
    stage.train()
    opt = torch.optim.Adam(stage.parameters(), lr=1e-4)
    loss = LS.stage_loss(stage, b4, 0.5)["total"]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    stage.check_parent()
    check(MD.state_sha256(parent) == h_par and
          MD.state_sha256(child) != h_child, "B6_ONLY_CHILD", "")
    check(not parent.training and child.training, "B6_MODES", "")
    _free(opt)
    logger.info("[%s] B6 PASS (I4): Adam step changed the child only; "
                "parent hash, grad flags and eval mode unchanged", __abbr__)
    # B10 parent-only candidate with a non-identity child, nonzero latent
    stage.eval()
    g = torch.Generator().manual_seed(9)
    z = torch.randn(2, ffr.FLOW_DIM_REAL, generator=g) * 0.7
    with torch.no_grad():
        child_path = stage.decode_scalars(z, cond4, b4["mask"])
        corr = child.decode_scalars(torch.zeros_like(z), cond4, b4["mask"])
        lp_child_path = stage.log_prob_free(b4["u_s"], cond4, b4["mask"])
        stage.zero_correction = True
        d_par = stage.decode_scalars(z, cond4, b4["mask"])
        e_par = stage.encode_free(b4["u_s"], cond4, b4["mask"])
        lp_par = stage.log_prob_free(b4["u_s"], cond4, b4["mask"])
        stage.zero_correction = False
        d_ref = parent.decode_scalars(z, b2["cond"], b4["mask"])
        e_ref = parent.encode_free(b4["u_s"], b2["cond"], b4["mask"])
        lp_ref = parent.log_prob_free(b4["u_s"], b2["cond"], b4["mask"])
    check(float(corr.abs().max()) > 0.0, "B10_CHILD_IDENTITY",
          "child still identity; test would be vacuous")
    check(torch.equal(d_par, d_ref) and torch.equal(e_par[0], e_ref[0])
          and torch.equal(e_par[1], e_ref[1]) and torch.equal(lp_par, lp_ref),
          "B10_DELEGATION", "parent-only outputs differ from the parent")
    check(not torch.equal(d_par, child_path)
          and not torch.equal(lp_par, lp_child_path), "B10_NOT_DISTINCT", "")
    logger.info("[%s] B10 PASS: parent-only decode/encode/log-density == "
                "frozen parent for z != 0 (learned correction max %.3e)",
                __abbr__, float(corr.abs().max()))
    # B11 decoder agreement after a nonzero learned correction
    x_diff = v03l.r0_reconstruction_differentiable(
        stage, cond4, b4["mask"], b4["y"], b4["amax"], b4["maps"])
    worst = 0.0
    for i in range(2):
        x_prod = ffr.decode_to_image(stage, z0, cond4[i:i + 1],
                                     b4["mask"][i:i + 1], b4["y"][i:i + 1],
                                     b4["amax"][i:i + 1], *b4["maps"][i])
        worst = max(worst, float((x_diff[i] - x_prod[0].to(
            torch.complex128)).abs().max()))
    check(worst <= DECODE_TOL, "B11_R0_DECODE", f"{worst:.3e}")
    logger.info("[%s] B11 PASS: after the learned correction, stage R0 == "
                "production decode (max %.2e)", __abbr__, worst)
    # B12 device handling (CPU proxy for the host CUDA check)
    stage.to(torch.float64)
    check(next(parent.parameters()).dtype == torch.float64
          and next(child.parameters()).dtype == torch.float64,
          "B12_PARENT_NOT_MOVED", "")
    stage.to(torch.float32)
    stage.check_parent()
    for k in ("cond", "mask", "y", "amax"):
        moved = {kk: (b2[kk].to("meta") if kk == k else b2[kk])
                 for kk in ("cond", "mask", "y", "amax")}
        expect_error(lambda: stage.prepare(moved["cond"], moved["mask"],
                                           moved["y"], moved["amax"],
                                           b2["maps"]),
                     MD.V07XRMDError, "DEVICE_MISMATCH")
    logger.info("[%s] B12 PASS: .to() moves parent with the stage; foreign-"
                "device input refused", __abbr__)
    stage.train()
    # B8 lambda probe
    batches = [dict(b4), dict(b4, u_s=b4["u_s"] * 0.9)]
    before = MD.state_sha256(child)
    r1 = LS.lambda_probe(stage, batches, n_expected=2)
    r2 = LS.lambda_probe(stage, batches, n_expected=2)
    check(r1["lambda"] == r2["lambda"] and r1["lambda"] > 0
          and np.isfinite(r1["lambda"]), "B8_PROBE", repr(r1["lambda"]))
    check(MD.state_sha256(child) == before, "B8_UPDATED", "")
    expect_error(lambda: LS.lambda_from_norms(1.0, 1e-13), LS.V07XRLError,
                 "PROBE_DENOMINATOR")
    expect_error(lambda: LS.lambda_from_norms(float("nan"), 1.0),
                 LS.V07XRLError, "PROBE_NON_FINITE")
    expect_error(lambda: LS.lambda_probe(stage, batches), LS.V07XRLError,
                 "PROBE_BATCH_COUNT")
    logger.info("[%s] B8 PASS: lambda %.6g deterministic, no update, "
                "refusals", __abbr__, r1["lambda"])
    _free(stage, child, parent)


def run_g0b() -> None:
    from seqref_mri.scripts.v07xr import v07xr_loss as LS
    from seqref_mri.scripts.v07xr import v07xr_models as MD
    b1_equivalence(MD)
    b2_bound(MD)
    b3_to_b9(MD, LS)


# ---------------------------------------------------------------------------
# g0c checks (M5 trainer)
# ---------------------------------------------------------------------------
class _Crash(BaseException):
    """Simulated process death (not an Exception: nothing may catch it)."""


def _crash_hook(stage_name: str, nth: int):
    seen = {"n": 0}

    def hook(stage: str) -> None:
        if stage == stage_name:
            seen["n"] += 1
            if seen["n"] == nth:
                raise _Crash(f"{stage_name} #{nth}")
    return hook


def _cfg(TR, w, root, name, **kw):
    base = dict(arm="rnvp_alone", seed=101, lam=1e-4,
                run_dir=str(root / name), data_root=str(w["data"]),
                split_manifest=str(root / "split" / M1.SPLIT_FILE),
                split_sha256=w["split_sha"],
                calib_facts=str(root / "calib" / M2.FACTS_FILE),
                calib_sha256=w["calib_sha"], max_epochs=3, fixture=True)
    base.update(kw)
    return TR.TrainConfig(**base)


def _last_commit(run_dir: Path) -> dict:
    recs = C.Ledger(run_dir / "ledger.jsonl").records()
    return [r for r in recs if r["kind"] == "commit"][-1]["body"]


def c1_uninterrupted(TR, w, root) -> dict:
    cfg = _cfg(TR, w, root, "runA")
    res = TR.Run(cfg).run()
    recs = C.Ledger(Path(cfg.run_dir) / "ledger.jsonl").records()
    kinds = [r["kind"] for r in recs]
    check(kinds[0] == "run_start" and kinds[-1] == "run_end"
          and kinds.count("commit") == 4, "C1_LEDGER", str(kinds))
    body = _last_commit(Path(cfg.run_dir))
    roles = body["retained"]
    for e in range(4):
        check(f"val_e{e:03d}" in roles and f"panels_e{e:03d}" in roles,
              "C1_PER_EPOCH", str(e))
    check({"weights:epoch0", "weights:best", "weights:latest", "resume"}
          <= set(roles), "C1_ROLES", str(sorted(roles)))
    store = Path(cfg.run_dir) / "store"
    check(len(list(store.glob("resume_*.pt"))) == 1, "C1_ONE_RESUME", "")
    check(roles["weights:latest"]["name"] == "weights_e003.pt"
          and res["epochs"] == 3 and res["stop_reason"] == "epoch_cap",
          "C1_FINAL", str(res))
    pz = np.load(store / roles["panels_e003"]["name"])
    check(len([k for k in pz.files if k.endswith("_reconstruction")]) == 3,
          "C1_PANELS", str(pz.files))
    check(body["summary"]["disk_peak_bytes"] > 0, "C1_DISK", "")
    logger.info("[%s] C1 PASS: 4 epoch commits, Option A roles, 1 resume "
                "file, panels for 3 cases; result %s", __abbr__, res)
    return {"res": res, "body": body}


def c2_interrupted(TR, w, root, ref: dict) -> None:
    for name, point, nth in (("runB", "stage:tmp_fsynced", 0),
                             ("runC", "commit:before_ledger", 3)):
        cfg = _cfg(TR, w, root, name)
        # epoch-2 commit: stage:tmp_fsynced fires per staged file
        # (val, panels, weights, resume) -> the 4th in epoch 2 = 12th
        hook = _crash_hook(point, nth if nth else 12)
        try:
            TR.Run(cfg, hook=hook).run()
            fail("C2_NO_CRASH", name)
        except _Crash:
            pass
        mid = _last_commit(Path(cfg.run_dir))
        check(mid["epoch"] == 1, "C2_LAST_COMMITTED", str(mid["epoch"]))
        res = TR.Run(cfg).run()
        end = _last_commit(Path(cfg.run_dir))
        check(res == ref["res"], "C2_RESULT", f"{res} != {ref['res']}")
        for k in ("weights_state_sha256", "optimizer_sha256"):
            check(end[k] == ref["body"][k], "C2_STATE", k)
        for k in ("patience", "selection", "epoch", "step"):
            check(end["state"][k] == ref["body"]["state"][k], "C2_STATE", k)
        q = list((Path(cfg.run_dir) / "quarantine").rglob("*"))
        recs = C.Ledger(Path(cfg.run_dir) / "ledger.jsonl").records()
        check(any(r["kind"] == "resume" for r in recs) and q,
              "C2_RECOVERY_TRACE", name)
        logger.info("[%s] C2 PASS (%s at %s): epoch 1 recoverable, %d "
                    "quarantined paths, resumed run identical to C1",
                    __abbr__, name, point, len(q))


def c3_rules(TR) -> None:
    p = TR.Patience()
    check(not p.update(0, 30.0) and p.ref == 30.0, "C3_INIT", "")
    p.update(1, 30.0 + 0.01)
    check(p.ref == 30.01 and p.stale == 0, "C3_RESET_EXACT", str(p.to_dict()))
    p.update(2, 30.01 + 0.0099)
    check(p.stale == 1 and p.ref == 30.01, "C3_BELOW_MARGIN", "")
    stops = [p.update(e, 29.0) for e in range(3, 17)]
    check(stops[-1] and not any(stops[:-1]) and p.stale == 15,
          "C3_STOP_15", str(p.to_dict()))
    s = TR.Selection()
    for e, v in ((0, 30.0), (1, 31.0), (2, 31.0), (3, 30.5)):
        s.update(e, v)
    check(s.epoch == 1, "C3_TIE_EARLIEST", str(s.to_dict()))
    check(TR.final_selection(s, 31.0)["selected"] == TR.PARENT_ONLY
          and TR.final_selection(s, 30.99)["selected"] == 1,
          "C3_PARENT_ONLY_TIE", "")
    logger.info("[%s] C3 PASS: patience reset/stop, selection ties, "
                "parent-only preferred on ties", __abbr__)


def _parent_run(TR, w, root, name, seed) -> Path:
    """Epoch-0-only nsf_alone fixture run (NSF forward only on CPU)."""
    cfg = _cfg(TR, w, root, name, arm="nsf_alone", seed=seed, max_epochs=0)
    TR.Run(cfg).run()
    return Path(cfg.run_dir)


def c4_residual(TR, w, root) -> None:
    from seqref_mri.scripts.v07xr import v07xr_models as MD
    pdir = _parent_run(TR, w, root, "parent101", 101)
    sel = TR.parent_selection(pdir, 101, w["split_sha"], w["calib_sha"])
    psha = C.sha256_file(sel["path"])
    cfg = _cfg(TR, w, root, "runR", arm="rnvp_on_nsf", max_epochs=1,
               parent_run_dir=str(pdir))
    res = TR.Run(cfg).run()
    recs = C.Ledger(Path(cfg.run_dir) / "ledger.jsonl").records()
    pid = recs[0]["body"]["identity"]["parent"]
    check(pid["sha256"] == psha and pid["seed"] == 101
          and pid["selected_epoch"] == 0, "C4_PARENT_ID", str(pid))
    e0 = [r["body"] for r in recs if r["kind"] == "commit"][0]
    po = e0["state"]["parent_only_psnr"]
    check(po is not None and po == e0["summary"]["mean_psnr"],
          "C4_PARENT_ONLY_EPOCH0", f"{po} vs {e0['summary']['mean_psnr']}")
    store = Path(cfg.run_dir) / "store"
    sd = torch.load(store / e0["retained"]["weights:epoch0"]["name"],
                    weights_only=True)
    n = sum(v.numel() for v in sd.values())
    check(n == 32816096, "C4_CHILD_ONLY", f"{n} parameters in checkpoint")
    check(C.sha256_file(sel["path"]) == psha, "C4_PARENT_FILE", "")
    rows = json.loads((store / e0["retained"]["val_e000"]["name"])
                      .read_bytes())["rows"]
    check(all(r["delta_psnr_vs_parent"] == 0.0 for r in rows),
          "C4_PAIRED_PSNR", "identity child must equal the parent PSNR")
    check(all(r["refiner"]["cosine"] is None and
              r["refiner"]["cosine_undefined_reason"] == "zero_correction"
              for r in rows), "C4_IDENTITY_CHILD_COSINE",
          "untrained identity child must give a zero correction")
    del MD
    logger.info("[%s] C4 PASS: residual fit on a same-seed parent run; "
                "parent-only %.6f == untrained child at epoch 0; zero "
                "correction -> undefined cosine; result %s", __abbr__, po,
                res)
    return pdir


def c5_refusals(TR, w, root) -> None:
    cfg = _cfg(TR, w, root, "runI")
    try:
        TR.Run(cfg, hook=_crash_hook("commit:before_ledger", 2)).run()
        fail("C5_NO_CRASH", "runI")
    except _Crash:
        pass
    cfg = _cfg(TR, w, root, "runI", lam=2e-4)
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError,
                 "RESUME_INCOMPATIBLE")
    cfg = _cfg(TR, w, root, "runA")
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError, "RUN_ENDED")
    expect_error(lambda: TR.Run(_cfg(TR, w, root, "runP", fixture=False)),
                 TR.V07XRTError, "PRODUCTION_CONFIG")
    logger.info("[%s] C5 PASS: resume incompatibility, ended run and "
                "production settings refused", __abbr__)


def c6_identity(TR, w, root) -> None:
    for name, change in (("runD", {"device": "cpu:0"}), ("runT", None)):
        cfg = _cfg(TR, w, root, name)
        try:
            TR.Run(cfg, hook=_crash_hook("commit:before_ledger", 2)).run()
            fail("C6_NO_CRASH", name)
        except _Crash:
            pass
        if change is None:
            n = torch.get_num_threads()
            torch.set_num_threads(n + 1)
            try:
                expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError,
                             "RESUME_INCOMPATIBLE")
            finally:
                torch.set_num_threads(n)
        else:
            cfg2 = _cfg(TR, w, root, name, **change)
            expect_error(lambda: TR.Run(cfg2).run(), TR.V07XRTError,
                         "RESUME_INCOMPATIBLE")
    logger.info("[%s] C6 PASS: resume refused after a device change and a "
                "backend change", __abbr__)


def c7_lambda(TR, w, root, pdir: Path) -> None:
    from seqref_mri.scripts.v07xr import v07xr_loss as LS
    split = M1.load_split_manifest(root / "split" / M1.SPLIT_FILE,
                                   w["split_sha"])
    man = LS.probe_batch_manifest(split)
    rec = {"lambda": 1e-4, "density_norm_mean": 1.0, "rec_norm_mean": 1e4,
           "n_batches": len(man), "rule": "fixture"}

    def write(name, **kw):
        args = dict(family="realnvp", role="standalone", seed=101,
                    split_sha256=w["split_sha"], calib_sha256=w["calib_sha"],
                    batch_manifest=man, parent=None)
        args.update(kw)
        r = dict(rec, n_batches=len(args["batch_manifest"]))
        return LS.write_probe_record(root / name, r, **args)

    gsha = write("probe_rnvp.json")
    osha = write("probe_nsf.json", family="nsf")
    bad_man = [list(reversed(man[0]))] + man[1:]
    msha = write("probe_badman.json", batch_manifest=bad_man)
    expect_error(lambda: write("probe_empty.json", batch_manifest=[]),
                 LS.V07XRLError, "PROBE_MANIFEST_INVALID")
    sel = TR.parent_selection(pdir, 101, w["split_sha"], w["calib_sha"])
    par_ok = {"seed": 101, "sha256": sel["sha256"],
              "run_end_sha256": sel["run_end_sha256"]}
    rsha = write("probe_res.json", role="residual", parent=par_ok)
    xsha = write("probe_res_bad.json", role="residual",
                 parent=dict(par_ok, sha256="0" * 64))
    ok = dict(max_epochs=0)
    good = str(root / "probe_rnvp.json")
    TR.Run(_cfg(TR, w, root, "runL", lam_record=good,
                lam_record_sha256=gsha, **ok)).run()
    cases = (("runL2", {"lam": 2e-4, "lam_record": "probe_rnvp.json",
                        "lam_record_sha256": gsha}, "LAMBDA_MISMATCH"),
             ("runL3", {"lam_record": "probe_nsf.json",
                        "lam_record_sha256": osha}, "LAMBDA_RECORD_MISMATCH"),
             ("runL4", {"lam_record": "probe_badman.json",
                        "lam_record_sha256": msha}, "LAMBDA_RECORD_MANIFEST"))
    for name, kw, code in cases:
        kw = dict(kw, lam_record=str(root / kw["lam_record"]))
        expect_error(lambda: TR.Run(_cfg(TR, w, root, name, **ok,
                                         **kw)).run(), TR.V07XRTError, code)
    res = dict(arm="rnvp_on_nsf", parent_run_dir=str(pdir),
               probe_parent_run_dir=str(pdir), **ok)
    TR.Run(_cfg(TR, w, root, "runL5", lam_record=str(root / "probe_res.json"),
                lam_record_sha256=rsha, **res)).run()
    expect_error(lambda: TR.Run(_cfg(
        TR, w, root, "runL6", lam_record=str(root / "probe_res_bad.json"),
        lam_record_sha256=xsha, **res)).run(), TR.V07XRTError,
        "LAMBDA_RECORD_PARENT")
    logger.info("[%s] C7 PASS: matching standalone and residual records run; "
                "wrong lambda, wrong family, changed manifest, empty "
                "manifest and wrong parent hash refused", __abbr__)


def c8_parent_seed(TR, w, root, pdir: Path) -> None:
    cfg = _cfg(TR, w, root, "runS", arm="rnvp_on_nsf", seed=202,
               max_epochs=0, parent_run_dir=str(pdir))
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError,
                 "PARENT_SEED_MISMATCH")
    logger.info("[%s] C8 PASS: parent run of another seed refused", __abbr__)


def c9_rows(root) -> None:
    store = root / "runA" / "store"
    for f in sorted(store.glob("val_e*.json")):
        for r in json.loads(f.read_bytes())["rows"]:
            check(all(k in r for k in ("psnr", "ssim", "nmse_u", "acquired",
                                       "nll_per_dim")), "C9_ROW_FIELDS",
                  f.name)
            check(r["acquired"]["abs"] <= 1e-5, "C9_I1_ACQUIRED",
                  f"{f.name} rank {r['rank']}: {r['acquired']['abs']:.3e}")
            check(set(r["loss"]) == {"rec_mse_raw", "rec_scaled",
                                     "rec_weighted", "total"}
                  and r["density"]["decomposition_residual"] <= 1e-6,
                  "C9_LOSS_DENSITY", f"{f.name} rank {r['rank']}")
    logger.info("[%s] C9 PASS (I1): M6 metrics in every row; acquired "
                "coefficients preserved <= 1e-5", __abbr__)


def run_g0c() -> None:
    from seqref_mri.scripts.v07xr import v07xr_train as TR
    root = Path(tempfile.mkdtemp(prefix="v07xr_g0c_"))
    try:
        w = make_world(root)
        man = s1_s2_manifest(w, root / "split")
        w["split_sha"] = man["digest"]
        _, w["calib_sha"], _ = _calib(w, root / "split", man["digest"],
                                      root / "calib")
        c3_rules(TR)
        ref = c1_uninterrupted(TR, w, root)
        c9_rows(root)
        c2_interrupted(TR, w, root, ref)
        c5_refusals(TR, w, root)
        c6_identity(TR, w, root)
        pdir = c4_residual(TR, w, root)
        c7_lambda(TR, w, root, pdir)
        c8_parent_seed(TR, w, root, pdir)
        c10_lambda_ratio(TR, w, root)
        c11_val_non_finite(TR, w, root)
        c12_c13_probe(TR, w, root)
        c14_cuda_determinism(TR)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def c10_lambda_ratio(TR, w, root) -> None:
    from seqref_mri.scripts.v07xr import v07xr_loss as LS
    split = M1.load_split_manifest(root / "split" / M1.SPLIT_FILE,
                                   w["split_sha"])
    man = LS.probe_batch_manifest(split)
    args = dict(family="realnvp", role="standalone", seed=101,
                split_sha256=w["split_sha"], calib_sha256=w["calib_sha"],
                batch_manifest=man, parent=None)
    good = {"lambda": 1e-4, "density_norm_mean": 1.0, "rec_norm_mean": 1e4,
            "n_batches": len(man), "rule": "fixture"}
    expect_error(lambda: LS.write_probe_record(
        root / "probe_ratio_w.json", dict(good, **{
            "lambda": 2e-4}), **args), LS.V07XRLError, "PROBE_LAMBDA_RATIO")
    p = root / "probe_ratio.json"
    LS.write_probe_record(p, good, **args)
    doc = json.loads(p.read_bytes())
    doc["rec_norm_mean"] = 2e4                     # ONLY one mean changed
    bad = root / "probe_ratio_bad.json"
    raw = M1.canon(doc)
    bad.write_bytes(raw)
    sha = M1.sha_bytes(raw)
    expect_error(lambda: LS.load_probe_record(bad, sha), LS.V07XRLError,
                 "PROBE_LAMBDA_RATIO")
    expect_error(lambda: TR.Run(_cfg(TR, w, root, "runQ", max_epochs=0,
                                     lam_record=str(bad),
                                     lam_record_sha256=sha)).run(),
                 TR.V07XRTError, "PROBE_LAMBDA_RATIO")
    logger.info("[%s] C10 PASS: lambda != density/rec ratio refused at write,"
                " at load and at run (one mean changed)", __abbr__)


def c11_val_non_finite(TR, w, root) -> None:
    cfg = _cfg(TR, w, root, "runN", lam=1e308, max_epochs=1)
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError, "VAL_NON_FINITE")
    recs = C.Ledger(Path(cfg.run_dir) / "ledger.jsonl").records()
    kinds = [r["kind"] for r in recs]
    check(kinds == ["run_start", "run_end"], "C11_LEDGER", str(kinds))
    end = recs[-1]["body"]
    check(end == {"status": "numerical_failure", "code": "VAL_NON_FINITE"},
          "C11_TERMINAL", str(end))
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError, "RUN_ENDED")
    logger.info("[%s] C11 PASS: overflowing validation loss -> terminal "
                "run_end numerical_failure; restart refused", __abbr__)


def c14_cuda_determinism(TR) -> None:
    cd = torch.backends.cudnn
    saved = (cd.deterministic, cd.benchmark)
    try:
        cd.deterministic, cd.benchmark = False, True
        TR.apply_cuda_determinism("cpu")
        check((cd.deterministic, cd.benchmark) == (False, True),
              "C14_CPU_UNCHANGED", str((cd.deterministic, cd.benchmark)))
        TR.apply_cuda_determinism("cuda:0")
        b = TR.backend_identity()
        check(cd.deterministic is True and cd.benchmark is False
              and b["cudnn_deterministic"] is True
              and b["cudnn_benchmark"] is False, "C14_CUDA_FLAGS", str(b))
    finally:
        cd.deterministic, cd.benchmark = saved
    logger.info("[%s] C14 PASS: CUDA device sets deterministic cuDNN "
                "without benchmark (recorded in the backend identity); CPU "
                "leaves the flags unchanged", __abbr__)


def c12_c13_probe(TR, w, root) -> None:
    from seqref_mri.scripts.v07xr import v07xr_loss as LS
    from seqref_mri.scripts.v07xr import v07xr_models as MD
    prod = dict(arm="rnvp_alone", seed=101, fixture=False, max_epochs=100)
    cfg = _cfg(TR, w, root, "probe_prod", **prod)
    rec_p = root / "probe_prod.json"
    sha = TR.run_probe(cfg, rec_p)
    rec = LS.load_probe_record(rec_p, sha)
    expect_error(lambda: TR.Run(cfg).run(), TR.V07XRTError,
                 "PRODUCTION_CONFIG")
    expect_error(lambda: TR.run_probe(_cfg(
        TR, w, root, "probe_x", lam_record=str(rec_p),
        lam_record_sha256=sha, **prod), root / "probe_x.json"),
        TR.V07XRTError, "PROBE_INPUT_RECORD")
    expect_error(lambda: TR.run_probe(_cfg(
        TR, w, root, "probe_y", **dict(prod, seed=202)),
        root / "probe_y.json"), TR.V07XRTError, "PROBE_SEED")
    logger.info("[%s] C12 PASS: production probe without an input record "
                "publishes lambda %.6g; production training without one, a "
                "probe with one, and seed 202 refused", __abbr__,
                rec["lambda"])
    # C13: list path (all batches held) vs the streamed record
    data = TR.Data(cfg)
    data.train_ds.set_epoch(0)
    pos = {(p.relative_to(data.train_ds.data_root).as_posix(), int(sl)): k
           for k in data.train_pos for p, sl in [data.train_ds.index[k]]}
    man = LS.probe_batch_manifest(data.split)
    model = MD.build_flow("realnvp", "standalone", init_seed=101)
    batches = [TR.make_batch([data.train_ds[pos[tuple(e)]] for e in b],
                             data.cal["location_index"], "cpu")
               for b in man]
    res = LS.lambda_probe(model, batches, n_expected=len(man))
    for k in ("density_norm_mean", "rec_norm_mean", "lambda"):
        check(res[k] == rec[k], "C13_STREAM_EQUAL",
              f"{k}: list {res[k]!r} vs streamed {rec[k]!r}")

    def tamper():
        yield batches[0]
        with torch.no_grad():
            next(model.parameters()).add_(1e-3)
        yield batches[1]
    expect_error(lambda: LS.lambda_probe(model, tamper(),
                                         n_expected=len(man)),
                 LS.V07XRLError, "PROBE_UPDATED_PARAMS")
    _free(model, batches)
    logger.info("[%s] C13 PASS: streamed probe == list probe (density "
                "%.17g, rec %.17g, lambda %.17g); parameter change "
                "refused", __abbr__, rec["density_norm_mean"],
                rec["rec_norm_mean"], rec["lambda"])


# ---------------------------------------------------------------------------
# g0d checks (M6 metrics)
# ---------------------------------------------------------------------------
def run_g0d() -> None:
    from seqref_mri.scripts.v07xr import v07xr_metrics as MT
    rng = np.random.default_rng(4)
    n = 6912
    u = rng.normal(size=n) + 1j * rng.normal(size=n)
    p = u + 0.3 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    for name, u_hat, want in (
            ("improve", p + 0.5 * (u - p), "improved"),
            ("worsen", p - 0.5 * (u - p), "worsened"),
            ("same", p.copy(), "unchanged")):
        r = MT.refiner(u_hat, p, u)
        c, e = u_hat - p, u - p
        ref_delta = (np.sum(np.abs(u_hat - u) ** 2)
                     - np.sum(np.abs(p - u) ** 2))
        check(abs(r["delta_sq_err"] - ref_delta)
              <= 1e-12 * max(1.0, abs(ref_delta)), "D1_DELTA", name)
        check(r["coef_sq_err_outcome"] == want, "D1_OUTCOME",
              f"{name}: {r['coef_sq_err_outcome']}")
        check(abs(r["correction_norm"] - np.linalg.norm(c)) <= 1e-12
              * max(1.0, np.linalg.norm(c))
              and abs(r["parent_error_norm"] - np.linalg.norm(e)) <= 1e-12
              * np.linalg.norm(e), "D1_NORMS", name)
        if name == "same":
            check(r["cosine"] is None and r["cosine_undefined_reason"]
                  == "zero_correction", "D1_ZERO_CORRECTION", "")
        else:
            ref_cos = np.real(np.vdot(e, c)) / (np.linalg.norm(c)
                                                * np.linalg.norm(e))
            check(abs(r["cosine"] - ref_cos) <= 1e-12, "D1_COSINE", name)
    r = MT.refiner(p + 0.1, u, u)
    check(r["cosine"] is None and r["cosine_undefined_reason"]
          == "zero_parent_error", "D1_ZERO_PARENT_ERROR", "")
    nm = MT.nmse_u(u + 0.1, u)
    ref = np.sum(np.abs(0.1) ** 2 * np.ones(n)) / np.sum(np.abs(u) ** 2)
    check(abs(nm["value"] - ref) <= 1e-12 * ref, "D1_NMSE", "")
    check(MT.nmse_u(u, np.zeros(n))["value"] is None, "D1_NMSE_ZERO", "")
    tiny = np.full(n, 1e-160 + 0j)
    big = np.full(n, 1e150 + 0j)
    check(np.isfinite(np.sum(np.abs(tiny) ** 2))
          and np.sum(np.abs(tiny) ** 2) > 0, "D1_OVERFLOW_SETUP", "")
    expect_error(lambda: MT.nmse_u(big, tiny), MT.V07XRMTError,
                 "METRIC_NON_FINITE")
    expect_error(lambda: MT._finite(float("nan"), "nll_per_dim"),
                 MT.V07XRMTError, "METRIC_NON_FINITE")
    logger.info("[%s] D1 PASS: refiner diagnostics, error-change identity, "
                "undefined cosines, NMSE and non-finite refusal", __abbr__)
    d2_table_mixed_seeds()
    d3_d4_diff_reporting()


def d3_d4_diff_reporting() -> None:
    """v0.13 regression cases for the g3r difference reports."""
    a = {"v": list(range(60))}
    b = {"v": [x + 1 for x in range(60)]}
    d = all_diffs(a, b)
    check(len(d) == 60, "D3_UNCAPPED", str(len(d)))
    d = all_diffs({"v": [1, 2, 3]}, {"v": [9, 2]})
    check(d == ["/v: length 3 != 2", "/v[0]: 1 != 9"], "D3_SHARED", str(d))
    check(all_diffs(0.0, -0.0) == ["/: 0.0 != -0.0"], "D3_SIGNED_ZERO",
          str(all_diffs(0.0, -0.0)))
    logger.info("[%s] D3 PASS: 60 of 60 differences reported; shared "
                "entries compared when lengths differ; 0.0 vs -0.0 "
                "reported", __abbr__)
    z = torch.tensor([0.0, 1.0])
    nz = torch.tensor([-0.0, 1.0])
    r = _tensor_report(z, nz)
    check(r is not None and r["bytes_equal"] is False
          and r["n_elems_bytes_differ"] == 1 and r["max_abs_diff"] == 0.0
          and r["n_differ_numeric"] == 0, "D4_BYTES", str(r))
    check(_tensor_report(z, z.clone()) is None, "D4_EQUAL", "")
    r = _tensor_report(z, z.double())
    check(r is not None and r["dtype"] == ["torch.float32", "torch.float64"]
          and r["max_abs_diff"] == 0.0, "D4_DTYPE", str(r))
    logger.info("[%s] D4 PASS: +0.0 vs -0.0 reported (bytes differ, numeric "
                "0); identical tensors give no report; dtype change "
                "reported", __abbr__)


def d2_table_mixed_seeds() -> None:
    """Declared formatting fixture (values set, not measured)."""
    from seqref_mri.scripts.v07xr import v07xr_figs as FG
    from seqref_mri.scripts.v07xr import v07xr_train as TR
    seeds = [101, 202]
    par, rnvp, nsfc = 256_600_000, 32_900_000, 256_700_000

    def run(sel, chain, ms, child):
        return {"selected": sel, "params_chain": chain, "params_parent":
                par if child else 0, "params_trainable": child or chain,
                "chain_ms_per_case": ms, "epochs": 10, "train_wall_s": 36.0}
    cost = {"nsf_alone": {str(s): run(9, par, 100.0, 0) for s in seeds},
            "rnvp_alone": {str(s): run(8, rnvp, 40.0, 0) for s in seeds},
            "rnvp_on_nsf": {"101": run(TR.PARENT_ONLY, par, 210.0, rnvp),
                            "202": run(7, par + rnvp, 150.0, rnvp)},
            "nsf_on_nsf": {str(s): run(5, par + nsfc, 220.0, nsfc)
                           for s in seeds}}
    row = {"psnr": 30.0, "ssim": 0.8, "per_seed_psnr": {"101": 30.0,
           "202": 30.0}, "nmse_u": {"mean": 0.1, "n_undefined": 0},
           "delta_vs_parent_db": None, "delta_vs_nsf_db": 0.0}
    summ = {"seeds": seeds, "table1": {"zero_fill": {"psnr": 20.0,
                                                     "ssim": 0.5},
                                       **{a: dict(row) for a in TR.ARMS}},
            "cost": {"runs": cost, "device": "fixture", "batch": 32,
                     "cpu_threads": 1, "definition": "fixture"},
            "contrasts": {}}
    out = Path(tempfile.mkdtemp(prefix="v07xr_d2_"))
    try:
        FG.table1(summ, out)
        t = (out / "table1.md").read_text()
        line = [x for x in t.splitlines() if x.startswith("| NSF + RealNVP |")]
        check(len(line) == 1, "D2_ROW", t)
        cells = [c.strip() for c in line[0].strip("|").split("|")]
        check("s101: 256.6* / s202: 289.5" in cells and
              "s101: 210.0* / s202: 150.0" in cells and
              "s101: parent-only* / s202: epoch 7" in cells,
              "D2_PER_SEED", str(cells))
        check(any(x.startswith("* parent-only selection") for x in
                  t.splitlines()), "D2_FOOTNOTE", t)
        nsf = [x for x in t.splitlines() if x.startswith("| NSF |")][0]
        check("*" not in nsf, "D2_NO_FALSE_MARK", nsf)
    finally:
        shutil.rmtree(out, ignore_errors=True)
    logger.info("[%s] D2 PASS: mixed-seed Table 1 row reports per-seed "
                "parameters, latency and selection; parent-only seed "
                "marked", __abbr__)


# ---------------------------------------------------------------------------
# g0e checks (M7 evaluation, M8 figures)
# ---------------------------------------------------------------------------
G0E_SEEDS = (101, 202)
# NSF training steps (batch 32) exceed the 8 GB sandbox: NSF arms are
# epoch-0 fixtures here (nsf_on_nsf -> parent-only); NSF training is a host
# check (G3). A learned RealNVP residual is exercised separately in E5.
G0E_EPOCHS = {"nsf_alone": 0, "rnvp_alone": 1, "rnvp_on_nsf": 0,
              "nsf_on_nsf": 0}


def g0e_runs(TR, w, root) -> dict:
    runs = {a: {} for a in TR.ARMS}
    for s in G0E_SEEDS:
        for arm in ("nsf_alone", "rnvp_alone", "rnvp_on_nsf", "nsf_on_nsf"):
            kw = {}
            if TR.ARMS[arm][1] == "residual":
                kw["parent_run_dir"] = runs["nsf_alone"][str(s)]
            name = f"{arm}_s{s}"
            TR.Run(_cfg(TR, w, root, name, arm=arm, seed=s,
                        max_epochs=G0E_EPOCHS[arm], **kw)).run()
            runs[arm][str(s)] = str(root / name)
    return runs


def e1_e3_eval(TR, EV, w, root, runs) -> tuple:
    sp = root / "split" / M1.SPLIT_FILE
    seal_p = root / "seal" / "seal.json"
    sha = EV.seal(runs, sp, w["split_sha"], seal_p)
    mk = root / "markers"
    expect_error(lambda: EV.evaluate(seal_p, sha, str(w["data"]),
                                     root / "eval_nomarker"),
                 EV.V07XREError, "MARKER_DIR_REQUIRED")
    summ = EV.evaluate(seal_p, sha, str(w["data"]), root / "eval",
                       marker_dir=mk)
    for s, d in runs["rnvp_on_nsf"].items():
        end = [r for r in C.Ledger(Path(d) / "ledger.jsonl").records()
               if r["kind"] == "run_end"][0]["body"]
        check(end["selected"] == TR.PARENT_ONLY, "E1_SETUP",
              f"rnvp_on_nsf/{s} selected {end['selected']}")
    c = summ["contrasts"]["rnvp_on_nsf-nsf_alone"]
    check(all(v == 0.0 for v in c["per_volume_db"].values())
          and c["mean_db"] == 0.0 and c["ci95"] == [0.0, 0.0]
          and all(v == 0.0 for v in c["per_seed_mean_db"].values())
          and summ["table1"]["rnvp_on_nsf"]["delta_vs_nsf_db"] == 0.0
          and summ["table1"]["rnvp_on_nsf"]["delta_vs_parent_db"] == 0.0,
          "E1_PARENT_ONLY_ZERO", str(c))
    check(c["decision"] == "excludes_0.10", "E1_DECISION", c["decision"])
    r = summ["contrasts"]["rnvp_alone-nsf_alone"]
    check(r["mean_db"] != 0.0, "E1_NONTRIVIAL", "rnvp_alone contrast is 0")
    check(c["n_volumes"] == len(summ["volumes"]) == 5, "E1_VOLUMES",
          str(summ["volumes"]))
    o = summ["contrasts"]["nsf_on_nsf-nsf_alone"]
    rb = EV.bootstrap({"a": np.array(list(o["per_volume_db"].values())),
                       "b": np.array(list(c["per_volume_db"].values())),
                       "c": np.array(list(summ["contrasts"][
                           "rnvp_alone-nsf_alone"]["per_volume_db"]
                           .values()))})
    check(rb["a"]["ci95"] == o["ci95"], "E1_BOOT_REPRO",
          f"{rb['a']['ci95']} vs {o['ci95']}")
    rows = json.loads((root / "eval" / "test_rows.json").read_bytes())["rows"]
    check(len(rows) == 4 * len(G0E_SEEDS) * 5, "E1_ROWS", str(len(rows)))
    check(all(r["acquired"]["abs"] <= 1e-5 for r in rows), "E1_I1", "")
    logger.info("[%s] E1 PASS: parent-only selection -> exactly 0 dB per "
                "volume, per seed, mean, CI and Table 1; %s; decision %s",
                __abbr__, {k: round(v["mean_db"], 4) for k, v in
                           summ["contrasts"].items()}, c["decision"])
    # E2 refusals
    expect_error(lambda: EV.evaluate(seal_p, sha, str(w["data"]),
                                     root / "eval_again", marker_dir=mk),
                 EV.V07XREError, "TEST_ALREADY_EVALUATED")
    copy = root / "seal" / "renamed_copy.json"
    shutil.copy2(seal_p, copy)
    expect_error(lambda: EV.evaluate(copy, sha, str(w["data"]),
                                     root / "eval_copy", marker_dir=mk),
                 EV.V07XREError, "TEST_ALREADY_EVALUATED")
    swapped = json.loads(json.dumps(runs))
    swapped["rnvp_on_nsf"] = {"101": runs["rnvp_on_nsf"]["202"],
                              "202": runs["rnvp_on_nsf"]["101"]}
    expect_error(lambda: EV.seal(swapped, sp, w["split_sha"],
                                 root / "seal" / "bad.json"),
                 EV.V07XREError, "SEAL_RUN_LABEL")
    TR.Run(_cfg(TR, w, root, "nsf_alone_s101_b", arm="nsf_alone", seed=101,
                max_epochs=0)).run()
    other = json.loads(json.dumps(runs))
    other["nsf_alone"]["101"] = str(root / "nsf_alone_s101_b")
    expect_error(lambda: EV.seal(other, sp, w["split_sha"],
                                 root / "seal" / "bad1.json"),
                 EV.V07XREError, "SEAL_PARENT_MAPPING")
    expect_error(lambda: EV.seal({k: v for k, v in runs.items()
                                  if k != "nsf_on_nsf"}, sp, w["split_sha"],
                                 root / "seal" / "bad2.json"),
                 EV.V07XREError, "SEAL_ARMS")
    logger.info("[%s] E2 PASS: re-evaluation (same seal and renamed copy), "
                "fixture without marker dir, mislabelled run, residual parent "
                "not the sealed nsf_alone run, missing arm refused", __abbr__)
    # E3 (I6) repeat evaluation identical
    seal2 = root / "seal" / "seal_repeat.json"
    sha2 = EV.seal(runs, sp, w["split_sha"], seal2)
    EV.evaluate(seal2, sha2, str(w["data"]), root / "eval_repeat",
                marker_dir=root / "markers_repeat")
    for n in ("test_rows.json", "test_summary.json"):
        check((root / "eval" / n).read_bytes()
              == (root / "eval_repeat" / n).read_bytes(), "E3_I6", n)
    a = np.load(root / "eval" / "test_panels.npz")
    b = np.load(root / "eval_repeat" / "test_panels.npz")
    check(sorted(a.files) == sorted(b.files) and all(
        np.array_equal(a[k], b[k]) for k in a.files), "E3_I6", "panels")
    logger.info("[%s] E3 PASS (I6): repeat evaluation -- rows and summary "
                "byte-identical, panel arrays numerically equal", __abbr__)
    # E6 row grid
    seeds = list(G0E_SEEDS)
    vols = json.loads(seal_p.read_bytes())["benchmark"]["volumes"]
    check(len(rows) == 40, "E6_SETUP", str(len(rows)))
    expect_error(lambda: EV.summarise(rows + [rows[0]], seeds, vols),
                 EV.V07XREError, "TEST_ROWS_DUPLICATE")
    expect_error(lambda: EV.summarise(
        [r for r in rows if r["volume_id"] != vols[0]], seeds, vols),
        EV.V07XREError, "TEST_ROWS_MISSING")
    expect_error(lambda: EV.summarise(
        rows + [dict(rows[0], volume_id="file9999.h5")], seeds, vols),
        EV.V07XREError, "TEST_ROWS_UNEXPECTED")
    logger.info("[%s] E6 PASS: duplicate (41 rows), missing volume (32 "
                "rows) and unexpected row refused", __abbr__)
    # E7 cost
    cost = json.loads((root / "eval" / "test_cost.json").read_bytes())
    for a in TR.ARMS:
        for s in seeds:
            c = cost["runs"][a][str(s)]
            check(c["n_cases"] == 5 and c["chain_ms_per_case"] > 0
                  and c["prepare_s"] > 0 and c["reconstruct_s"] > 0,
                  "E7_TIMING", f"{a}/{s}: {c}")
            res = TR.ARMS[a][1] == "residual"
            po = c["selected"] == TR.PARENT_ONLY
            want = (c["params_parent"] if po else c["params_trainable"]
                    + c["params_parent"])
            check(c["params_chain"] == want and (c["params_parent"] > 0)
                  == res and (c["parent_only_note"] is not None) == po,
                  "E7_PARAMS", f"{a}/{s}")
    cw = cost["runs"]["rnvp_alone"]["101"]
    check(cw["train_wall_s"] > cw["train_val_s"] > 0
          and cw["checkpoint_commit_s"] > 0, "E7_TRAIN_WALL", str(cw))
    logger.info("[%s] E7 PASS: cost captured for every arm/seed (chain "
                "params include the frozen parent)", __abbr__)
    return seal_p, sha


def e4_figs(TR, w, root, runs, seal_p, sha, keep: Path | None) -> None:
    from seqref_mri.scripts.v07xr import v07xr_figs as FG
    out = root / "paper"
    res = FG.paper_outputs(seal_p, sha, root / "eval", out)
    for k in ("figure2_validation_curves.png", "figure3_paired_dpsnr.png",
              "figure4_test_cases.png", "figure5_correction_behaviour.png",
              "table1.md"):
        check((out / k).is_file() and (out / k).stat().st_size
              > (200 if k.endswith(".md") else 5000), "E4_OUTPUT", k)
    for key, files in res["fit_panels"].items():
        arm, sd = key.split("/")
        end = FG._run(Path(runs[arm][sd]))["end"]
        want = (["final", "selected"] if end["selected"] == TR.PARENT_ONLY
                or end["selected"] != end["epochs"] else ["selected"])
        roles = sorted(v["role"] for v in files.values())
        check(roles == want, "E4_FIT_ROLES", f"{key}: {roles} != {want}")
        po = [v for v in files.values() if v["parent_only"]]
        check(len(po) == (1 if end["selected"] == TR.PARENT_ONLY else 0),
              "E4_PARENT_ONLY_LABEL", key)
    t1 = (out / "table1.md").read_text()
    check("| NSF + RealNVP |" in t1 and "+0.000 | +0.000" in t1
          and "chain ms/case" in t1, "E4_TABLE1_ZERO", "")
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        for f in list(out.glob("*.png")) + [out / "table1.md"] + list(
                (out / "fit_panels").glob("rnvp_on_nsf_s101_*.png")):
            shutil.copy2(f, keep / f.name)
    logger.info("[%s] E4 PASS: %d end-of-fit panel sets, Table 1, Figures "
                "2-5", __abbr__, len(res["fit_panels"]))


def e5_learned_residual(TR, w, root, runs, keep: Path | None) -> None:
    from seqref_mri.scripts.v07xr import v07xr_figs as FG
    cfg = _cfg(TR, w, root, "learned_res", arm="rnvp_on_nsf", seed=101,
               max_epochs=1, parent_run_dir=runs["nsf_alone"]["101"])
    TR.Run(cfg).run()
    split = M1.load_split_manifest(root / "split" / M1.SPLIT_FILE,
                                   w["split_sha"])
    man = FG.fit_panels(Path(cfg.run_dir), split, root / "paper_e5")
    run = FG._run(Path(cfg.run_dir))
    rows, _ = FG._val(run, run["end"]["epochs"])
    rows = [dict(r, arm="rnvp_on_nsf") for r in rows.values()]
    defined = [r for r in rows if r["refiner"]["cosine"] is not None]
    check(len(defined) == len(rows) and all(
        r["refiner"]["correction_norm"] > 0 for r in rows),
        "E5_LEARNED_CORRECTION", "epoch-1 child gives no correction")
    FG.fig5(rows, root / "paper_e5")
    sel = run["end"]["selected"]
    check(sorted(v["role"] for v in man["files"].values())
          == ["final", "selected"] or sel == 1, "E5_ROLES", str(man))
    if keep is not None:
        for f in (root / "paper_e5").glob("*.png"):
            shutil.copy2(f, keep / f"e5_{f.name}")
    logger.info("[%s] E5 PASS: learned residual (selected %s): fit panels "
                "and Figure 5 with %d defined cosines", __abbr__, sel,
                len(defined))


def e8_timing(TR, w, root) -> None:
    from seqref_mri.scripts.v07xr import v07xr_timing as TP
    cfg = _cfg(TR, w, root, "unused_timing", max_epochs=100, fixture=False)
    rep = TP.preflight(cfg, root / "scratch", root / "timing.json")
    check(rep["epoch1_commit_s"] > 0 and rep["epoch1_train_val_s"] > 0
          and abs(rep["epoch1_total_s"] - rep["epoch1_train_val_s"]
                  - rep["epoch1_commit_s"]) < 1e-6
          and rep["updates_per_epoch"] == 2
          and rep["batches_epoch1"] == 2 and len(rep["disk"]) == 2,
          "E8_TIMING", str(rep))
    expect_error(lambda: TP.preflight(cfg, root / "scratch",
                                      root / "timing.json"),
                 TP.V07XRTPError, "TIMING_OUT_EXISTS")
    logger.info("[%s] E8 PASS: timing preflight %.2f s/epoch through the "
                "checkpoint commit (commit %.2f s), 100-epoch projection "
                "%.3f h (fixture scratch run)", __abbr__,
                rep["epoch1_total_s"], rep["epoch1_commit_s"],
                rep["projection_100_epochs_h"])


def run_g0e(keep: Path | None = None) -> None:
    from seqref_mri.scripts.v07xr import v07xr_eval as EV
    from seqref_mri.scripts.v07xr import v07xr_train as TR
    root = Path(tempfile.mkdtemp(prefix="v07xr_g0e_"))
    try:
        w = make_world(root)
        man = s1_s2_manifest(w, root / "split")
        w["split_sha"] = man["digest"]
        _, w["calib_sha"], _ = _calib(w, root / "split", man["digest"],
                                      root / "calib")
        runs = g0e_runs(TR, w, root)
        seal_p, sha = e1_e3_eval(TR, EV, w, root, runs)
        e4_figs(TR, w, root, runs, seal_p, sha, keep)
        e5_learned_residual(TR, w, root, runs, keep)
        e8_timing(TR, w, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# g3r checks (same-device exact resume)
# ---------------------------------------------------------------------------
def all_diffs(a, b, path: str = "", out: list | None = None) -> list:
    """Every differing path between two JSON-like values."""
    out = [] if out is None else out
    if type(a) is not type(b):
        out.append(f"{path or '/'}: type {type(a).__name__} != "
                   f"{type(b).__name__}")
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                all_diffs(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):     # shared entries too
            all_diffs(x, y, f"{path}[{i}]", out)
    elif a != b or repr(a) != repr(b):            # repr: 0.0 vs -0.0
        out.append(f"{path or '/'}: {a!r} != {b!r}")
    return out


def _resume_file(run_dir: Path):
    body = _last_commit(run_dir)
    name = body["retained"]["resume"]["name"]
    return torch.load(run_dir / "store" / name, weights_only=False)


_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _raw_ints(t):
    """Same-width integer view of the original bytes (CPU, contiguous)."""
    t = t.detach().to("cpu").contiguous().reshape(-1)
    return t.view(_INT_VIEW[t.element_size()])


def _tensor_report(a, b) -> dict | None:
    """None only if dtype, device, shape AND original bytes are equal.
    Numeric difference (float64) and byte equality are reported apart
    (e.g. +0.0 vs -0.0: numeric 0, bytes differ)."""
    rep = {"dtype": [str(a.dtype), str(b.dtype)],
           "device": [str(a.device), str(b.device)],
           "shape": [list(a.shape), list(b.shape)]}
    same_meta = (a.dtype == b.dtype and a.device == b.device
                 and a.shape == b.shape)
    if a.dtype == b.dtype and a.shape == b.shape:
        ia, ib = _raw_ints(a), _raw_ints(b)
        rep["bytes_equal"] = bool(torch.equal(ia, ib))
        rep["n_elems_bytes_differ"] = int((ia != ib).sum())
    else:
        rep["bytes_equal"] = False
    if a.shape == b.shape:
        x, y = a.detach().cpu().double(), b.detach().cpu().double()
        d = (x - y).abs()
        rep["max_abs_diff"] = float(d.max()) if d.numel() else 0.0
        rep["n_differ_numeric"] = int((d != 0).sum())
        rep["numel"] = int(d.numel())
    if same_meta and rep["bytes_equal"]:
        return None
    return rep


def compare_resume(ref_dir: Path, got_dir: Path) -> dict:
    """Tensor-level comparison of two runs' final resume files."""
    a, b = _resume_file(ref_dir), _resume_file(got_dir)
    out = {"model": {}, "optimizer_state": {}, "optimizer_param_groups":
           all_diffs(a["optimizer"]["param_groups"],
                     b["optimizer"]["param_groups"])}
    for k in sorted(set(a["model"]) | set(b["model"])):
        r = (_tensor_report(a["model"][k], b["model"][k])
             if k in a["model"] and k in b["model"] else "missing")
        if r:
            out["model"][k] = r
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    for pid in sorted(set(sa) | set(sb)):
        for name in sorted(set(sa.get(pid, {})) | set(sb.get(pid, {}))):
            va, vb = sa.get(pid, {}).get(name), sb.get(pid, {}).get(name)
            key = f"{pid}/{name}"
            if isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor):
                r = _tensor_report(va, vb)
            else:
                r = (None if va == vb and repr(va) == repr(vb)
                     else {"values": [repr(va), repr(vb)]})
            if r:
                out["optimizer_state"][key] = r
    out["n_model_tensors_differ"] = len(out["model"])
    out["n_optimizer_entries_differ"] = len(out["optimizer_state"])
    return out


def first_diff(a, b, path: str = "") -> str | None:
    """Path of the first difference between two JSON-like values."""
    if type(a) is not type(b):
        return f"{path or '/'}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}: missing on one side"
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def _resume_view(res: dict, body: dict) -> dict:
    st = body["state"]
    return {"result": res,
            "weights_state_sha256": body["weights_state_sha256"],
            "optimizer_sha256": body["optimizer_sha256"],
            "patience": st["patience"], "selection": st["selection"],
            "epoch": st["epoch"], "step": st["step"], "rng": st["rng"]}


def run_g3r(device: str) -> None:
    from seqref_mri.scripts.v07xr import v07xr_train as TR
    if str(device).startswith("cuda"):
        check(torch.cuda.is_available(), "CUDA_UNAVAILABLE", device)
    root = Path(tempfile.mkdtemp(prefix="v07xr_g3r_"))
    failures = []

    def compare(label: str, ref_view, ref_dir, got_view, got_dir) -> None:
        diffs = all_diffs(ref_view, got_view)
        if not diffs:
            logger.info("[%s] %s PASS on %s: equal to the reference exactly "
                        "(result, weights, optimiser, patience, selection, "
                        "epoch, step, RNG)", __abbr__, label, device)
            return
        tens = compare_resume(ref_dir, got_dir)
        rpt = root / f"diag_{label.split()[0]}_{got_dir.name}.json"
        rpt.write_text(json.dumps({"label": label, "device": device,
                                   "paths": diffs, "tensors": tens},
                                  indent=1, default=str))
        logger.error("[%s] %s DIVERGED on %s: %d differing paths "
                     "(first 20 shown; all in %s): %s", __abbr__, label,
                     device, len(diffs), rpt.name, diffs[:20])
        logger.error("[%s] %s: %d model tensors and %d optimizer entries "
                     "differ; param_groups diffs %s; optimizer entries %s; "
                     "full report %s", __abbr__, label,
                     tens["n_model_tensors_differ"],
                     tens["n_optimizer_entries_differ"],
                     tens["optimizer_param_groups"],
                     json.dumps(dict(list(tens["optimizer_state"].items())
                                     [:6]), default=str), rpt)
        failures.append(label)

    try:
        w = make_world(root)
        man = s1_s2_manifest(w, root / "split")
        w["split_sha"] = man["digest"]
        _, w["calib_sha"], _ = _calib(w, root / "split", man["digest"],
                                      root / "calib")
        cfg = _cfg(TR, w, root, "ref", device=device)
        ref = _resume_view(TR.Run(cfg).run(),
                           _last_commit(Path(cfg.run_dir)))
        ref_dir = Path(cfg.run_dir)
        logger.info("[%s] R1: reference fit on %s, result %s", __abbr__,
                    device, ref["result"])
        cfg0 = _cfg(TR, w, root, "ref_repeat", device=device)
        rep0 = _resume_view(TR.Run(cfg0).run(),
                            _last_commit(Path(cfg0.run_dir)))
        compare("R0 (repeat uninterrupted)", ref, ref_dir, rep0,
                Path(cfg0.run_dir))
        for name, point, nth in (("crashA", "stage:tmp_fsynced", 12),
                                 ("crashB", "commit:before_ledger", 3)):
            cfg = _cfg(TR, w, root, name, device=device)
            try:
                TR.Run(cfg, hook=_crash_hook(point, nth)).run()
                fail("R2_NO_CRASH", name)
            except _Crash:
                pass
            check(_last_commit(Path(cfg.run_dir))["epoch"] == 1,
                  "R2_LAST_COMMITTED", name)
            got = _resume_view(TR.Run(cfg).run(),
                               _last_commit(Path(cfg.run_dir)))
            compare(f"R2 {name} ({point})", ref, ref_dir, got,
                    Path(cfg.run_dir))
        check(not failures, "G3R_DIVERGED",
              f"{failures} on {device}; see the tensor reports above")
    except BaseException:
        logger.error("[%s] g3r failed or interrupted; work tree kept: %s",
                     __abbr__, root.resolve())
        raise
    else:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# g2 checks (v07xr_implcheck)
# ---------------------------------------------------------------------------
G2_B = 5.229143865574003


def run_g2() -> None:
    from seqref_mri.scripts.v07xr import v07xr_implcheck as IC
    IST = IC._ist()
    original = IC.ffr.build_model
    calls = []
    # H1
    ev6 = IC.run_check("a6_micro_training", IST.a6_micro_training, {}, G2_B,
                       calls)
    check(IC.ffr.build_model is original, "H1_RESTORED_A6", "")
    ctx = {"model": IC.build_nsf(G2_B, "context model")}
    ctx["model"].eval()
    ev7 = IC.run_check("a7_mask_reachability", IST.a7_mask_reachability,
                       ctx, G2_B, calls)
    check(IC.ffr.build_model is original, "H1_RESTORED_A7", "")
    check([c["check"] for c in calls] == ["a6_micro_training",
                                          "a7_mask_reachability"]
          and all(c["init_seed"] == IC.ffr.MODEL_INIT_SEED
                  and c["B_all_layers"] == G2_B and c["n_layers"] == 6
                  for c in calls), "H1_CALLS", str(calls))
    check(ev6["nll_trace"][-1] < ev6["nll_trace"][0]
          and ev6["nsf_max_update"] > 0
          and ev6["conditioning_max_update"] > 0, "H1_A6", str(ev6)[:300])
    check(ev7["mask_grad_norm"] > 0, "H1_A7", str(ev7))
    ev1 = IC.run_check("a1_finiteness", IST.a1_finiteness, ctx, G2_B, calls)
    IC.run_check("a10_packing", IST.a10_packing, ctx, G2_B, calls)
    check(len(calls) == 2, "H1_UNSCOPED_NO_SWAP", str(len(calls)))
    logger.info("[%s] H1 PASS: A6 (NLL %.4g -> %.4g) and A7 (mask grad "
                "%.3g) pass in the scoped swap with B on all layers and "
                "the registered group methods; builder restored; A1, A10 "
                "pass; A1 %s", __abbr__, ev6["nll_trace"][0],
                ev6["nll_trace"][-1], ev7["mask_grad_norm"],
                str(ev1)[:80])
    # H2
    other = MD_build_alt(IC)
    expect_error(lambda: IC.check_bound(other, G2_B, "alt"),
                 IC.V07XRICError, "IMPLCHECK_BOUND")
    _free(other)
    logger.info("[%s] H2 PASS: wrong bound refused", __abbr__)
    # H3
    expect_error(lambda: IC.run_check(
        "a6_micro_training",
        lambda c: IST._a6_run(IST.A6_LR, inject_nan=True), {}, G2_B, []),
        IC.V07XRICError, "CLASS_A_A6_NON_FINITE")
    check(IC.ffr.build_model is original, "H3_RESTORED", "")
    logger.info("[%s] H3 PASS: failure inside the swap surfaces typed; "
                "builder restored", __abbr__)
    # H4
    expect_error(lambda: IC.run_check("a7_mask_reachability",
                                      lambda c: {}, ctx, G2_B, []),
                 IC.V07XRICError, "IMPLCHECK_BUILDER_CALLS")
    check(IC.ffr.build_model is original, "H4_RESTORED", "")
    _free(ctx)
    logger.info("[%s] H4 PASS: scoped check without a builder call "
                "refused", __abbr__)
    # H5
    root = Path(tempfile.mkdtemp(prefix="v07xr_g2_"))
    try:
        w = make_world(root)
        man = s1_s2_manifest(w, root / "split")
        _, csha, _ = _calib(w, root / "split", man["digest"],
                            root / "calib")
        expect_error(lambda: IC.run(
            root / "split" / M1.SPLIT_FILE, man["digest"],
            root / "calib" / M2.FACTS_FILE, "0" * 64, str(w["data"]),
            root / "ic"), IC.V07XRICError,
            "IMPLCHECK_INPUT_CALIB_HASH_MISMATCH")
        check(not (root / "ic").exists(), "H5_NOTHING_WRITTEN", "")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    logger.info("[%s] H5 PASS: wrong calibration hash refused before any "
                "check", __abbr__)


def MD_build_alt(IC):
    from seqref_mri.scripts.v07xr import v07xr_models as MD
    return MD.build_flow("nsf", "standalone",
                         init_seed=IC.ffr.MODEL_INIT_SEED, spline_b=5.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v07xr_selftest")
    ap.add_argument("--part", choices=PARTS, required=True)
    ap.add_argument("--device", default="cpu",
                    help="g3r only: device for the resume check")
    ap.add_argument("--keep-figs", default=None,
                    help="g0e: copy the synthetic figures here")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    torch.set_num_threads(1)
    try:
        if a.device != "cpu" and a.part != "g3r":
            fail("DEVICE_SCOPE", f"--device {a.device} applies to g3r only")
        if a.part == "g0a":
            run_g0a()
        elif a.part == "g0b":
            run_g0b()
        elif a.part == "g0c":
            run_g0c()
        elif a.part == "g0d":
            run_g0d()
        elif a.part == "g3r":
            run_g3r(a.device)
        elif a.part == "g2":
            run_g2()
        elif a.part == "g0e":
            run_g0e(Path(a.keep_figs) if a.keep_figs else None)
        print(f"PASS {__abbr__} v{__version__} part {a.part}")
        return 0
    except (V07XRSTError, M1.V07XRMError, M2.V07XRCError):
        return 2
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

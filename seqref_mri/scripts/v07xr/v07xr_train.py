# SEQREF-V07XRT v0.7 -- scripts.v07xr.v07xr_train
# LIFETIME: KEEP
# =============================================================================
# Purpose: M5 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): one V07XR fit
#   (arm x seed) with validation from epoch 0, patience, selection, Option A
#   retention and exact resume.
# Arms: nsf_alone, rnvp_alone (standalone, 2 channels); rnvp_on_nsf,
#   nsf_on_nsf (residual child, 4 channels, frozen selected NSF parent).
# Rules (276 §4, 277 §2 as amended 2026-12-01):
#   * Adam lr 1e-4 (default betas), batch 32 with the final partial batch,
#     at most 100 epochs; lambda fixed per family/role (from its probe).
#   * Training epoch e (1-based) uses the production train-mode masks
#     set_epoch(e - 1) over the manifest's training slices; the order is
#     one numpy.default_rng(seed) permutation per epoch, drawn at the start
#     of the epoch; the generator state is part of the resume state.
#   * Validation (no gradients) at epoch 0 and after every epoch on the
#     fixed validation cases: per-case R0 magnitude PSNR (registered TINY
#     _psnr, data range 1) and NLL per free real dimension; the mean
#     unrounded PSNR drives patience and selection.
#   * Patience: reference initialised at epoch 0; PSNR >= reference + 0.01
#     dB resets reference and counter, otherwise the counter increments;
#     stop at 15 stale epochs or at the epoch cap. The margin only drives
#     patience.
#   * Selection: highest observed unrounded PSNR, earliest epoch on ties.
#     Children also get the parent-only candidate (evaluated once at epoch
#     0 with zero_correction), preferred on ties.
#   * Retention (Option A): every epoch commits its validation rows and the
#     fixed-case source arrays (validation_figure_cases) plus the weight
#     hash; weights are kept for epoch 0, every 10th epoch, the best
#     learned epoch and the final epoch (one file per epoch, shared by its
#     roles); one rolling full resume state (model, Adam, CPU/CUDA RNG,
#     order generator, epoch/step, patience, selection, config, code and
#     parent identities). Each epoch is ONE commit through the V05LT
#     ArtifactStore/Ledger (tmp -> fsync -> hash -> sidecar -> link ->
#     ledger commit -> delete superseded), so an interrupted write leaves
#     the previous epoch committed and recoverable.
#   * Resume: store recovery, then the latest committed resume state;
#     the run identity must match exactly (refusal otherwise): config
#     INCLUDING the resolved device, backend/determinism settings (torch,
#     CUDA, cuDNN flags, TF32 flags, deterministic-algorithm mode, CPU
#     threads), V07XR code AND the pinned dependency files it executes,
#     lambda record and parent identity. Training continues at the next
#     epoch.
#   * Lambda (v0.2): verified against its probe record (family, role,
#     seed 101, split and calibration identities, parent identity for
#     residual roles, exact lambda value). Production requires the record.
#   * Parent (v0.2): residual arms name the parent RUN directory; the
#     trainer reads its ledger and requires a completed nsf_alone run with
#     the SAME seed, split and calibration, then loads the committed
#     weights of its selected epoch (hash checked against the commit).
#   * Metrics (v0.2): validation rows carry the M6 per-case metrics (PSNR,
#     SSIM, missing-coefficient NMSE, acquired-coefficient discrepancy,
#     finite NLL per dimension, refiner diagnostics for residual arms),
#     computed while the checkpoint is live; epoch training-loss means are
#     weighted by slice count.
#   * Failures: non-finite loss/gradient -> numerical_failure; contract
#     breaches -> failed_validity; both recorded in the ledger (run_end).
# Panels: M5 saves the panel SOURCE ARRAYS each epoch; PNG rendering is
#   M8 (G0d) from those arrays.
# Fixture-only fields (TrainConfig.fixture=True): max_epochs below 100,
#   seeds outside the registered set, a lambda without a probe record, and
#   `hook` fault injection. Fixture runs cannot target results/v07xr.
#   Declared, not a fallback.
# CONVENTION: logger.error + V07XRTError(code, taxonomy). No fallback, no
#   mock, no placeholder, no silent pass.
# Changelog
#   v0.7 (2026-12-02): G3 -- CUDA training runs and lambda probes set
#     cudnn.deterministic=True and cudnn.benchmark=False before anything
#     else (apply_cuda_determinism); the run identity records both. The
#     G3 diagnostic showed cuDNN conv weight-gradient nondeterminism
#     (first conditioner conv; Adam moments differ at 1e-15) breaking exact
#     same-GPU resume; with these flags R0 and both resume cases passed.
#   v0.6 (2026-12-01): fifth review -- probe mode has its own validation
#     (check_probe_config: seed 101, no input lambda record, production
#     allowed); run_probe streams one prepared batch at a time in the
#     registered order; after each epoch commit an `epoch_timing` ledger
#     record gives train+validation, checkpoint-commit and total seconds
#     (the commit summary's epoch_wall_s excludes checkpoint I/O).
#   v0.5 (2026-12-01): fourth review -- eval_cases(timing=) records batch
#     preparation (incl. parent prediction) and z=0 reconstruction time
#     for the cost table (277 §3); epoch summaries add epoch_wall_s;
#     `probe` CLI mode runs the 277 §1.4 lambda probe on the training split
#     (train-mode masks, epoch 0) and publishes the M4 record (host G3/G4b
#     entry point for the launcher).
#   v0.4 (2026-12-01): third review -- non-finite validation loss/density
#     terms are numerical_failure (was failed_validity); per-case row and
#     panel computation moved to module-level eval_cases() so M7 scores
#     the sealed test set through the same code; load_selected() rebuilds
#     a run's selected model (parent-only selection -> zero_correction);
#     rows add the zero-filled baseline PSNR/SSIM (277 §3).
#   v0.3 (2026-12-01): G0c/M6 review -- code identity hashes the whole
#     pinned src/ tree (incl. forward_operator) plus the executed scripts;
#     lambda record must match the recomputed 100-batch manifest and, for
#     residual roles, the selected seed-101 parent run (probe_parent_run_
#     dir); validation rows add the loss terms (raw/scaled/weighted
#     reconstruction, total) and the density decomposition (base-density
#     and signed log-det per dimension), and residual rows add the paired
#     parent image PSNR and delta_psnr_vs_parent.
#   v0.2 (2026-12-01): G0c review -- run identity binds device, backend and
#     pinned dependency files; lambda verified against its probe record;
#     parent verified as the same-seed selected NSF of a completed run; M6
#     metrics in every validation row (non-finite NLL refused before the
#     commit); slice-weighted epoch loss means.
#   v0.1 (2026-12-01): created under G0c (278 M5, 277 §2 Option A).
# =============================================================================
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from seqref_mri.scripts import v05lt_common as C
from seqref_mri.scripts.train_base import _collate, _prepare
from seqref_mri.scripts.train_free_flow import targets_from_prepared
from seqref_mri.scripts.v02_train import derive_cmap_from_mask
from seqref_mri.scripts.v03_probe import global_grad_norm
from seqref_mri.scripts.v05lt_train import optimizer_state_sha256
from seqref_mri.scripts.v07xr import v07xr_calib as M2
from seqref_mri.scripts.v07xr import v07xr_loss as LS
from seqref_mri.scripts.v07xr import v07xr_manifest as M1
from seqref_mri.scripts.v07xr import v07xr_metrics as MT
from seqref_mri.scripts.v07xr import v07xr_models as MD
from seqref_mri.src import fastmri_data as fdm
from seqref_mri.src import free_flow_runtime as ffr
from seqref_mri.src import residual_decoder as dec
from seqref_mri.src.flows import v03_objective as v03l

logger = logging.getLogger("seqref_mri.v07xr_train")

__version__ = "0.7"
__abbr__ = "SEQREF-V07XRT"

ARMS = {"nsf_alone": ("nsf", "standalone"),
        "rnvp_alone": ("realnvp", "standalone"),
        "rnvp_on_nsf": ("realnvp", "residual"),
        "nsf_on_nsf": ("nsf", "residual")}
SEEDS = (101, 202, 303)
LR = 1e-4
BATCH = 32
MAX_EPOCHS = 100
PATIENCE = 15
MARGIN_DB = 0.01
WEIGHT_EVERY = 10
LOG_EVERY = 100
RESUME_SCHEMA = "seqref-v07xr-resume/1"
ROWS_SCHEMA = "seqref-v07xr-val-rows/1"
PARENT_ONLY = "parent_only"
CODE_FILES = ("v07xr_train.py", "v07xr_models.py", "v07xr_loss.py",
              "v07xr_calib.py", "v07xr_manifest.py", "v07xr_metrics.py")
DEP_FILES = ("scripts/train_free_flow.py",
             "scripts/train_base.py", "scripts/v04_model.py",
             "scripts/v05lt_common.py", "scripts/v05lt_train.py",
             "scripts/tiny_gate.py", "scripts/v02_train.py",
             "scripts/v03_probe.py", "scripts/p4_scaling_stats.py",
             "scripts/p4_scaling_stats2.py", "scripts/implb_calibration.py")
TERMINAL = ("numerical_failure", "failed_validity")


class V07XRTError(RuntimeError):
    def __init__(self, code: str, message: str,
                 taxonomy: str = "failed_validity"):
        self.code = code
        self.taxonomy = taxonomy
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str, taxonomy: str = "failed_validity"):
    logger.error("[%s] %s (%s): %s", __abbr__, code, taxonomy, message)
    raise V07XRTError(code, message, taxonomy)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


# ---------------------------------------------------------------------------
# Configuration and identities
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    arm: str
    seed: int
    lam: float
    run_dir: str
    data_root: str
    split_manifest: str
    split_sha256: str
    calib_facts: str
    calib_sha256: str
    lam_record: str = ""              # lambda probe record (required in
    lam_record_sha256: str = ""       # production; verified when given)
    parent_run_dir: str = ""          # residual arms: completed nsf_alone
    probe_parent_run_dir: str = ""    # residual + record: seed-101 parent
    device: str = "cpu"
    max_epochs: int = MAX_EPOCHS
    fixture: bool = False
    extra: dict = field(default_factory=dict)

    def identity(self) -> dict:
        d = asdict(self)
        d.pop("run_dir")
        d["device"] = resolved_device(self.device)
        return d


def resolved_device(device: str) -> dict:
    d = torch.device(device)
    out = {"type": d.type, "index": d.index}
    if d.type == "cuda":
        require(torch.cuda.is_available(), "CUDA_UNAVAILABLE", device)
        i = d.index if d.index is not None else torch.cuda.current_device()
        out.update({"index": i, "name": torch.cuda.get_device_name(i),
                    "capability": list(torch.cuda.get_device_capability(i))})
    return out


def apply_cuda_determinism(device: str) -> None:
    """Exact same-GPU reproducibility (G3): deterministic cuDNN, no
    autotuning. CPU runs are left unchanged."""
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info("[%s] CUDA determinism: cudnn.deterministic=True, "
                    "cudnn.benchmark=False", __abbr__)


def backend_identity() -> dict:
    cudnn = torch.backends.cudnn
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": (cudnn.version() if cudnn.is_available() else None),
            "cudnn_deterministic": bool(cudnn.deterministic),
            "cudnn_benchmark": bool(cudnn.benchmark),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(cudnn.allow_tf32),
            "deterministic_algorithms":
                bool(torch.are_deterministic_algorithms_enabled()),
            "num_threads": int(torch.get_num_threads()),
            "numpy": np.__version__}


def check_config(cfg: TrainConfig) -> None:
    require(cfg.arm in ARMS, "ARM_INVALID", cfg.arm)
    require(isinstance(cfg.seed, int), "SEED_INVALID", repr(cfg.seed))
    require(math.isfinite(cfg.lam) and cfg.lam >= 0.0, "LAMBDA_INVALID",
            repr(cfg.lam))
    residual = ARMS[cfg.arm][1] == "residual"
    require(bool(cfg.parent_run_dir) == residual, "PARENT_SPEC",
            "a parent run is required for residual arms and forbidden "
            "otherwise")
    require(bool(cfg.lam_record) == bool(cfg.lam_record_sha256),
            "LAMBDA_RECORD_SPEC", "record path and sha256 go together")
    require(bool(cfg.probe_parent_run_dir) == (residual
                                               and bool(cfg.lam_record)),
            "PROBE_PARENT_SPEC", "residual arms with a lambda record name "
            "the seed-101 parent run the probe used")
    run = Path(cfg.run_dir).resolve()
    if cfg.fixture:
        require("results/v07xr" not in run.as_posix(),
                "FIXTURE_TARGETS_PRODUCTION", str(run))
        require(0 <= cfg.max_epochs <= MAX_EPOCHS, "FIXTURE_EPOCHS",
                str(cfg.max_epochs))
    else:
        require(cfg.max_epochs == MAX_EPOCHS and cfg.seed in SEEDS
                and bool(cfg.lam_record), "PRODUCTION_CONFIG",
                "production: 100 epochs, seeds 101/202/303, lambda from a "
                "probe record")


def code_identity() -> dict:
    here = Path(__file__).resolve().parent
    pkg = here.parents[1]                      # seqref_mri/
    out = {n: C.sha256_file(here / n) for n in CODE_FILES}
    out.update({d: C.sha256_file(pkg / d) for d in DEP_FILES})
    for f in sorted((pkg / "src").rglob("*.py")):      # whole pinned src/
        if "__pycache__" not in f.parts:
            out[f.relative_to(pkg).as_posix()] = C.sha256_file(f)
    return out


def verify_lambda(cfg: TrainConfig, family: str, role: str,
                  split_doc: dict) -> dict | None:
    if not cfg.lam_record:
        return None
    try:
        doc = LS.load_probe_record(Path(cfg.lam_record),
                                   cfg.lam_record_sha256)
    except LS.V07XRLError as exc:
        fail(exc.code, str(exc))
    want = {"family": family, "role": role, "seed": LS.PROBE_SEED,
            "split_sha256": cfg.split_sha256,
            "calib_sha256": cfg.calib_sha256}
    got = {k: doc.get(k) for k in want}
    require(got == want, "LAMBDA_RECORD_MISMATCH", f"{got} != {want}")
    require(doc.get("batch_manifest") == LS.probe_batch_manifest(split_doc)
            and doc.get("n_batches") == len(doc["batch_manifest"]),
            "LAMBDA_RECORD_MANIFEST", "probe batches are not the fixed "
            "first training batches at seed 101")
    if role == "residual":
        pp = parent_selection(Path(cfg.probe_parent_run_dir),
                              LS.PROBE_SEED, cfg.split_sha256,
                              cfg.calib_sha256)
        rp = doc.get("parent") or {}
        require(rp.get("sha256") == pp["sha256"]
                and rp.get("run_end_sha256") == pp["run_end_sha256"]
                and rp.get("seed") == LS.PROBE_SEED,
                "LAMBDA_RECORD_PARENT", "probe parent is not the selected "
                "seed-101 NSF of the named run")
    else:
        require(doc.get("parent") is None, "LAMBDA_RECORD_PARENT",
                "standalone record carries a parent")
    require(float(doc["lambda"]) == float(cfg.lam), "LAMBDA_MISMATCH",
            f"config {cfg.lam!r} != record {doc['lambda']!r}")
    return {"sha256": cfg.lam_record_sha256, "lambda": doc["lambda"]}


def parent_selection(pdir: Path, seed: int, split_sha256: str,
                     calib_sha256: str) -> dict:
    """Selected-epoch weights of a completed nsf_alone run of `seed`."""
    pdir = Path(pdir)
    led = C.Ledger(pdir / "ledger.jsonl")
    try:
        recs = led.records()
    except C.V05LTError as exc:
        fail(f"PARENT_{exc.code}", str(exc))
    starts = [r for r in recs if r["kind"] == "run_start"]
    ends = [r for r in recs if r["kind"] == "run_end"]
    require(len(starts) == 1 and len(ends) == 1
            and ends[0]["body"].get("status") == "completed",
            "PARENT_RUN_INCOMPLETE", str(pdir))
    pc = starts[0]["body"]["identity"]["config"]
    require(pc["arm"] == "nsf_alone", "PARENT_ARM", pc["arm"])
    require(pc["seed"] == seed, "PARENT_SEED_MISMATCH",
            f"parent seed {pc['seed']} != {seed}")
    require(pc["split_sha256"] == split_sha256
            and pc["calib_sha256"] == calib_sha256,
            "PARENT_DATA_MISMATCH", "split or calibration differs")
    sel = ends[0]["body"]["selected"]
    require(isinstance(sel, int), "PARENT_SELECTION", repr(sel))
    commit = [r for r in recs if r["kind"] == "commit"][-1]["body"]
    best = commit["retained"]["weights:best"]
    require(best["name"] == f"weights_e{sel:03d}.pt", "PARENT_SELECTION",
            f"best weights {best['name']} != selected epoch {sel}")
    path = pdir / "store" / best["name"]
    return {"path": str(path), "sha256": best["sha256"], "selected_epoch":
            sel, "seed": pc["seed"], "split_sha256": pc["split_sha256"],
            "run_end_sha256": C.sha256_bytes(C.canonical_json(ends[0]))}


# ---------------------------------------------------------------------------
# RNG state (CPU and CUDA), JSON-safe
# ---------------------------------------------------------------------------
def rng_state() -> dict:
    py = random.getstate()
    npst = np.random.get_state()
    out = {"python": [py[0], list(py[1]), py[2]],
           "numpy": [npst[0], npst[1].tolist(), int(npst[2]), int(npst[3]),
                     float(npst[4])],
           "torch_cpu": torch.get_rng_state().tolist(), "torch_cuda": None}
    if torch.cuda.is_available():
        out["torch_cuda"] = [s.tolist() for s in torch.cuda.get_rng_state_all()]
    return out


def set_rng_state(s: dict) -> None:
    random.setstate((s["python"][0], tuple(s["python"][1]), s["python"][2]))
    n = s["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3],
                         n[4]))
    torch.set_rng_state(torch.tensor(s["torch_cpu"], dtype=torch.uint8))
    if s["torch_cuda"] is not None:
        require(torch.cuda.is_available(), "RESUME_CUDA_MISSING",
                "state has CUDA RNG but no CUDA device is available")
        torch.cuda.set_rng_state_all([torch.tensor(x, dtype=torch.uint8)
                                      for x in s["torch_cuda"]])
    require(rng_state() == s, "RESUME_RNG_MISMATCH", "RNG not restored")


# ---------------------------------------------------------------------------
# Patience and selection (277 §2)
# ---------------------------------------------------------------------------
class Patience:
    def __init__(self, ref=None, stale=0):
        self.ref, self.stale = ref, int(stale)

    def update(self, epoch: int, psnr: float) -> bool:
        """Returns True when training must stop after this epoch."""
        require(math.isfinite(psnr), "PSNR_NON_FINITE", repr(psnr))
        if epoch == 0:
            self.ref, self.stale = psnr, 0
            return False
        if psnr >= self.ref + MARGIN_DB:
            self.ref, self.stale = psnr, 0
        else:
            self.stale += 1
        return self.stale >= PATIENCE

    def to_dict(self) -> dict:
        return {"ref": self.ref, "stale": self.stale}


class Selection:
    def __init__(self, epoch=None, psnr=None):
        self.epoch, self.psnr = epoch, psnr

    def update(self, epoch: int, psnr: float) -> bool:
        """True when this epoch becomes the best learned checkpoint
        (strictly higher PSNR; earliest epoch wins ties)."""
        if self.psnr is None or psnr > self.psnr:
            self.epoch, self.psnr = epoch, psnr
            return True
        return False

    def to_dict(self) -> dict:
        return {"epoch": self.epoch, "psnr": self.psnr}


def final_selection(sel: Selection, parent_only_psnr) -> dict:
    """Parent-only candidate preferred on ties (276 §4)."""
    if parent_only_psnr is not None and parent_only_psnr >= sel.psnr:
        return {"selected": PARENT_ONLY, "psnr": parent_only_psnr,
                "best_learned_epoch": sel.epoch,
                "best_learned_psnr": sel.psnr}
    return {"selected": sel.epoch, "psnr": sel.psnr,
            "best_learned_epoch": sel.epoch, "best_learned_psnr": sel.psnr}


# ---------------------------------------------------------------------------
# Data and batches
# ---------------------------------------------------------------------------
def load_weights(path: str, sha256: str) -> dict:
    p = Path(path)
    require(p.is_file(), "WEIGHTS_MISSING", str(p))
    got = C.sha256_file(p)
    require(got == sha256, "WEIGHTS_HASH_MISMATCH", f"{got} != {sha256}")
    return torch.load(p, map_location="cpu", weights_only=True)


class Data:
    def __init__(self, cfg: TrainConfig):
        try:
            self.split = M1.load_split_manifest(Path(cfg.split_manifest),
                                                cfg.split_sha256)
            self.cal = M2.load_calibration(Path(cfg.calib_facts),
                                           cfg.calib_sha256)
        except (M1.V07XRMError, M2.V07XRCError) as exc:
            fail(exc.code, str(exc))
        require(self.cal["split_manifest_sha256"] == cfg.split_sha256,
                "CALIB_SPLIT_MISMATCH", "calibration made on another split")
        self.train_ds = fdm.FastMRISliceDataset(cfg.data_root, split="train",
                                                mode="train")
        try:
            self.train_pos = M2.training_positions(self.train_ds, self.split)
        except M2.V07XRCError as exc:
            fail(exc.code, str(exc))
        self.val_ds = fdm.FastMRISliceDataset(cfg.data_root, split="train",
                                              mode="eval")
        self.val_pos = []
        for r in self.split["validation"]:
            k = int(r["v02_dataset_index"])
            path, s = self.val_ds.index[k]
            require(path.relative_to(self.val_ds.data_root).as_posix()
                    == r["file"] and int(s) == r["slice_index"],
                    "VAL_ROW_BINDING", r["file"])
            self.val_pos.append(k)
        fig = set(self.split["validation_figure_cases"])
        self.fig_ranks = [r["rank"] for r in self.split["validation"]
                          if r["volume_id"] in fig]
        require(len(self.fig_ranks) == len(fig), "FIGURE_CASES", str(fig))


def make_batch(items: list, loc_index: dict, device: str, stage=None) -> dict:
    """Production preparation -> the M4 batch contract (+ x_norm, cond2)."""
    b = _collate(items)
    p = _prepare(b, device, test0=False)
    mask = b["mask"].to(device)
    maps, ts = [], []
    for j in range(len(items)):
        cmap = derive_cmap_from_mask(b["mask"][j])
        vecs = ffr.standardisation_vectors(cmap, loc_index)
        one = {"x_norm": p["x_norm"][j:j + 1].cpu(),
               "cond_in": p["cond_in"][j:j + 1].cpu()}
        ts.append(targets_from_prepared(one, cmap, vecs))
        maps.append((cmap, vecs))
    cond2 = p["cond_in"]
    cond = cond2 if stage is None else stage.prepare(
        cond2, mask, p["y"], p["amax"], maps)
    return {"u_s": torch.cat(ts, 0).to(device), "cond": cond, "cond2": cond2,
            "mask": mask, "y": p["y"], "amax": p["amax"],
            "tgt_norm": p["tgt_norm"], "maps": maps, "x_norm": p["x_norm"],
            "meta": b["meta"]}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def eval_cases(model, stage, ds, positions: list, cases: list,
               loc_index: dict, device: str, lam: float, fig_ranks: list,
               *, parent_only: bool = False, label: str = "",
               timing: dict | None = None) -> tuple:
    """Per-case rows (M6 metrics, loss terms, density decomposition,
    paired parent PSNR for residual stages) and figure-case source arrays.
    Shared by M5 validation and M7 sealed test evaluation."""
    model.eval()
    if parent_only:
        model.zero_correction = True
    rows, panels = [], {}
    try:
        with torch.no_grad():
            for s in range(0, len(positions), BATCH):
                ranks = list(range(s, min(s + BATCH, len(positions))))
                items = [ds[positions[r]] for r in ranks]
                t0 = _clock(device)
                bt = make_batch(items, loc_index, device, stage)
                t1 = _clock(device)
                rows += _case_rows(model, stage, bt, ranks, cases, lam,
                                   fig_ranks, panels, timing, t1)
                if timing is not None:
                    timing["prepare_s"] = timing.get("prepare_s", 0.0) \
                        + (t1 - t0)
                    timing["n_cases"] = timing.get("n_cases", 0) \
                        + len(ranks)
    except MT.V07XRMTError as exc:
        fail(exc.code, f"{label}: {exc}",
             "numerical_failure" if exc.code == "METRIC_NON_FINITE"
             else "failed_validity")
    finally:
        if parent_only:
            model.zero_correction = False
    return rows, panels


def _clock(device: str) -> float:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def _case_rows(model, stage, bt, ranks, cases, lam, fig_ranks,
               panels, timing=None, t_start=None) -> list:
    x = v03l.r0_reconstruction_differentiable(
        model, bt["cond"], bt["mask"], bt["y"], bt["amax"], bt["maps"])
    if timing is not None:
        timing["reconstruct_s"] = timing.get("reconstruct_s", 0.0) \
            + (_clock(str(x.device)) - t_start)
    nll = -model.log_prob_free(bt["u_s"], bt["cond"],
                               bt["mask"]) / ffr.FLOW_DIM_REAL
    z, ldj = model.encode_free(bt["u_s"], bt["cond"], bt["mask"])
    prior = ffr._gaussian_logprob(z) / ffr.FLOW_DIM_REAL
    ldj = ldj / ffr.FLOW_DIM_REAL
    z0 = torch.zeros(len(ranks), ffr.FLOW_DIM_REAL,
                     device=bt["cond"].device)
    us = model.decode_scalars(z0, bt["cond"], bt["mask"]).cpu()
    ps, xp = None, None
    if stage is not None:
        psd = stage.parent_scalars(bt["cond"], bt["mask"])
        xp = v03l.r0_reconstruction_differentiable(
            MD._FixedScalars(psd), bt["cond2"], bt["mask"], bt["y"],
            bt["amax"], bt["maps"])            # parent image, complex128
        ps = psd.cpu()
    out = []
    for j, r in enumerate(ranks):
        cmap, vecs = bt["maps"][j]
        u_hat = ffr.unstandardise_free(
            *ffr.unpack_scalars(us[j].to(torch.float64).numpy()), cmap, vecs)
        xn, c2 = bt["x_norm"][j].cpu(), bt["cond2"][j].cpu()
        dx = torch.complex(xn[0], xn[1]) - torch.complex(c2[0], c2[1])
        u_true = dec.gather_unmeasured(fdm.fft2c(dx), cmap).to(
            torch.complex128).numpy()
        p = (None if ps is None else ffr.unstandardise_free(
            *ffr.unpack_scalars(ps[j].to(torch.float64).numpy()), cmap, vecs))
        tgt = bt["tgt_norm"][j, 0].to(torch.float64).cpu()
        m = MT.case_metrics(
            x_hat=x[j].cpu(), tgt_mag=tgt, u_hat=u_hat, u_true=u_true,
            y_raw=bt["y"][j].cpu(), amax=bt["amax"][j].cpu(), cmap=cmap,
            nll_per_dim=float(nll[j]), p=p)
        raw = float(((x[j].abs().cpu() - tgt) ** 2).mean())
        scaled = LS.L_REC_SCALE * raw
        dens = {"base_density_per_dim": float(prior[j]),
                "log_det_per_dim": float(ldj[j]),
                "decomposition_residual":
                    abs(float(nll[j]) + float(prior[j]) + float(ldj[j]))}
        loss = {"rec_mse_raw": raw, "rec_scaled": scaled,
                "rec_weighted": lam * scaled,
                "total": float(nll[j]) + lam * scaled}
        for k, v in {**dens, **loss}.items():
            if not math.isfinite(v):
                fail("VAL_NON_FINITE", f"case {r}: {k}={v!r}",
                     "numerical_failure")
        zf = torch.complex(c2[0], c2[1]).abs().to(torch.float64)
        row = {"rank": r, "volume_id": cases[r]["volume_id"], **m,
               "zero_filled": {"psnr": MT.psnr(zf, tgt),
                               "ssim": MT.ssim(zf, tgt)},
               "density": dens, "loss": loss}
        if stage is not None:
            ppsnr = MT.psnr(xp[j].abs().cpu(), tgt)
            row["parent_psnr"] = ppsnr
            row["delta_psnr_vs_parent"] = m["psnr"] - ppsnr
        out.append(row)
        if r in fig_ranks:
            pan = {"reference": torch.complex(xn[0], xn[1]),
                   "zero_filled": torch.complex(c2[0], c2[1]),
                   "reconstruction": x[j].cpu()}
            if stage is not None:
                pan["parent"] = xp[j].cpu()
                pan["correction"] = x[j].cpu() - xp[j].cpu()
            panels[r] = {k: v.numpy() for k, v in pan.items()}
    return out


def load_selected(run_dir: Path, device: str = "cpu") -> dict:
    """Rebuild a completed run's SELECTED model from its ledger and store
    (weights hash checked against the commit). Parent-only selection ->
    ResidualStage with zero_correction=True."""
    run_dir = Path(run_dir)
    recs = C.Ledger(run_dir / "ledger.jsonl").records()
    starts = [r for r in recs if r["kind"] == "run_start"]
    ends = [r for r in recs if r["kind"] == "run_end"]
    require(len(starts) == 1 and len(ends) == 1
            and ends[0]["body"].get("status") == "completed",
            "RUN_INCOMPLETE", str(run_dir))
    ident = starts[0]["body"]["identity"]
    cfgd = ident["config"]
    family, role = ARMS[cfgd["arm"]]
    try:
        cal = M2.load_calibration(Path(cfgd["calib_facts"]),
                                  cfgd["calib_sha256"])
    except M2.V07XRCError as exc:
        fail(exc.code, str(exc))
    commit = [r for r in recs if r["kind"] == C.COMMIT_KIND][-1]["body"]
    best = commit["retained"]["weights:best"]
    sel = ends[0]["body"]["selected"]
    kw = {"spline_b": cal["spline_B"]} if family == "nsf" else {}
    model = MD.build_flow(family, role, init_seed=cfgd["seed"], **kw)
    model.load_state_dict(load_weights(str(run_dir / "store" / best["name"]),
                                       best["sha256"]))
    parent_sel = None
    if role == "residual":
        parent_sel = parent_selection(Path(cfgd["parent_run_dir"]),
                                      cfgd["seed"], cfgd["split_sha256"],
                                      cfgd["calib_sha256"])
        require(parent_sel["sha256"] == ident["parent"]["sha256"],
                "PARENT_CHANGED_SINCE_RUN", str(run_dir))
        parent = MD.build_flow("nsf", "standalone", init_seed=0,
                               spline_b=cal["spline_B"])
        parent.load_state_dict(load_weights(parent_sel["path"],
                                            parent_sel["sha256"]))
        model = MD.ResidualStage(model, parent)
        model.zero_correction = (sel == PARENT_ONLY)
    else:
        require(isinstance(sel, int) and best["name"]
                == f"weights_e{sel:03d}.pt", "SELECTION_WEIGHTS",
                f"{best['name']} vs selected {sel}")
    model.to(device)
    model.eval()
    return {"model": model, "stage": model if role == "residual" else None,
            "arm": cfgd["arm"], "seed": cfgd["seed"], "selected": sel,
            "weights_sha256": best["sha256"], "lam": cfgd["lam"],
            "config": cfgd, "calib": cal,
            "run_end_sha256": C.sha256_bytes(C.canonical_json(ends[0])),
            "parent": parent_sel}


class Run:
    def __init__(self, cfg: TrainConfig, hook=None):
        check_config(cfg)
        apply_cuda_determinism(cfg.device)
        self.cfg, self.hook = cfg, hook
        self.dir = Path(cfg.run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ledger = C.Ledger(self.dir / "ledger.jsonl")
        self.store = C.ArtifactStore(self.dir / "store", self.ledger,
                                     self.dir / "quarantine")
        self.log_path = self.dir / "train_log.jsonl"
        self.family, self.role = ARMS[cfg.arm]

    # -- logging ----------------------------------------------------------
    def _log(self, rec: dict) -> None:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def _seam(self, code, fn, *a, **k):
        try:
            return fn(*a, **k)
        except (V07XRTError, C.V05LTError):
            raise
        except Exception as exc:  # noqa: BLE001 -- typed, logged, re-raised
            txt = f"{type(exc).__name__}: {exc}"
            tax = ("numerical_failure" if "non-finite" in txt.lower()
                   or "NON_FINITE" in txt.upper() else "failed_validity")
            fail(code, txt, tax)

    # -- model ------------------------------------------------------------
    def _build(self, data: Data):
        b = data.cal["spline_B"]
        kw = {"spline_b": b} if self.family == "nsf" else {}
        model = MD.build_flow(self.family, self.role,
                              init_seed=self.cfg.seed, **kw)
        parent_id = None
        if self.role == "residual":
            sel = parent_selection(Path(self.cfg.parent_run_dir),
                                   self.cfg.seed, self.cfg.split_sha256,
                                   self.cfg.calib_sha256)
            parent = MD.build_flow("nsf", "standalone", init_seed=0,
                                   spline_b=b)
            parent.load_state_dict(load_weights(sel["path"], sel["sha256"]))
            model = MD.ResidualStage(model, parent)
            parent_id = {k: sel[k] for k in ("sha256", "selected_epoch",
                                             "seed", "split_sha256",
                                             "run_end_sha256")}
            parent_id["state_sha256"] = model.parent_sha256
        model.to(self.cfg.device)
        return model, parent_id

    def _trainable(self, model):
        return model.child if self.role == "residual" else model

    # -- validation -------------------------------------------------------
    def _validate(self, model, data: Data, epoch: int,
                  parent_only: bool = False) -> dict:
        stage = model if self.role == "residual" else None
        rows, panels = eval_cases(
            model, stage, data.val_ds, data.val_pos, data.split["validation"],
            data.cal["location_index"], self.cfg.device, self.cfg.lam,
            data.fig_ranks, parent_only=parent_only, label=f"epoch {epoch}")
        mean = {k: float(np.mean([r[k] for r in rows]))
                for k in ("psnr", "ssim", "nll_per_dim")}
        return {"epoch": epoch, "rows": rows, "panels": panels,
                "mean_psnr": mean["psnr"], "mean_ssim": mean["ssim"],
                "mean_nll_per_dim": mean["nll_per_dim"]}

    # -- one training epoch -----------------------------------------------
    def _train_epoch(self, model, opt, data: Data, order: list, epoch: int,
                     step: int) -> tuple:
        model.train()
        data.train_ds.set_epoch(epoch - 1)
        stage = model if self.role == "residual" else None
        sums = {"total": 0.0, "nll_per_dim": 0.0, "rec": 0.0,
                "grad_norm_max": 0.0}
        nb, nslices = 0, 0
        for s in range(0, len(order), BATCH):
            items = [data.train_ds[data.train_pos[i]]
                     for i in order[s:s + BATCH]]
            bt = self._seam("TRAIN_PREPARE", make_batch, items,
                            data.cal["location_index"], self.cfg.device,
                            stage)
            step += 1
            if self.hook is not None:
                self.hook(f"train:before_step:{step}")
            opt.zero_grad(set_to_none=True)
            out = self._seam("OBJECTIVE", LS.stage_loss, model, bt,
                             self.cfg.lam)
            if not torch.isfinite(out["total"]):
                fail("NUMERICAL_FAILURE", f"step {step}: loss non-finite",
                     "numerical_failure")
            self._seam("BACKWARD", out["total"].backward)
            g = global_grad_norm(self._trainable(model))
            if not math.isfinite(g):
                fail("NUMERICAL_FAILURE", f"step {step}: grad non-finite",
                     "numerical_failure")
            self._seam("OPT_STEP", opt.step)
            rec = 0.0 if out["rec"] is None else float(out["rec"])
            nsl = len(items)                       # slice weight
            sums["total"] += float(out["total"]) * nsl
            sums["nll_per_dim"] += float(out["nll_per_dim"]) * nsl
            sums["rec"] += rec * nsl
            nslices += nsl
            sums["grad_norm_max"] = max(sums["grad_norm_max"], g)
            nb += 1
            if step % LOG_EVERY == 0:
                self._log({"kind": "step", "epoch": epoch, "step": step,
                           "total": float(out["total"]),
                           "nll_per_dim": float(out["nll_per_dim"]),
                           "rec": rec, "grad_norm": g})
        require(nslices == len(order), "EPOCH_SLICE_COUNT",
                f"{nslices} != {len(order)}")
        for k in ("total", "nll_per_dim", "rec"):
            sums[k] /= nslices                     # slice-weighted means
        if stage is not None:
            stage.check_parent()
        return step, nb, sums

    # -- persistence ------------------------------------------------------
    @staticmethod
    def _bytes_writer(data: bytes):
        return lambda fh: fh.write(data)

    @staticmethod
    def _torch_bytes(obj) -> bytes:
        buf = io.BytesIO()
        torch.save(obj, buf)
        return buf.getvalue()

    def _dir_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.store.dir.iterdir()
                   if f.is_file())

    def _commit_epoch(self, epoch, val, model, opt, state, roles_prev,
                      best, summary) -> dict:
        """One atomic epoch commit (Option A). roles_prev: {role: name} of
        the previous commit ({} at epoch 0)."""
        tag = f"e{epoch:03d}"
        tm = self._trainable(model)
        w_hash = MD.state_sha256(tm)
        retained = {k: v for k, v in roles_prev.items()
                    if k not in ("resume", "weights:latest")}
        rows_doc = {"schema": ROWS_SCHEMA, "epoch": epoch,
                    "rows": val["rows"], "mean_psnr": val["mean_psnr"],
                    "mean_nll_per_dim": val["mean_nll_per_dim"],
                    "weights_state_sha256": w_hash}
        name = f"val_{tag}.json"
        self.store.stage(name, self._bytes_writer(M1.canon(rows_doc)),
                         self.hook)
        retained[f"val_{tag}"] = name
        if val["panels"]:
            buf = io.BytesIO()
            np.savez(buf, **{f"r{r}_{k}": v for r, pan in
                             sorted(val["panels"].items())
                             for k, v in pan.items()})
            name = f"panels_{tag}.npz"
            self.store.stage(name, self._bytes_writer(buf.getvalue()),
                             self.hook)
            retained[f"panels_{tag}"] = name
        wname = f"weights_{tag}.pt"
        sd = {k: v.detach().cpu() for k, v in tm.state_dict().items()}
        self.store.stage(wname, self._bytes_writer(self._torch_bytes(sd)),
                         self.hook)
        retained["weights:latest"] = wname          # final = last latest
        if epoch == 0:
            retained["weights:epoch0"] = wname
        if best:
            retained["weights:best"] = wname
        if epoch > 0 and epoch % WEIGHT_EVERY == 0:
            retained[f"weights:{tag}"] = wname
        resume = {"schema": RESUME_SCHEMA, "state": state,
                  "model": sd, "optimizer": opt.state_dict()}
        name = f"resume_{tag}.pt"
        self.store.stage(name, self._bytes_writer(self._torch_bytes(resume)),
                         self.hook)
        retained["resume"] = name
        peak = self._dir_bytes()                    # prev + staged overlap
        body = {"epoch": epoch, "weights_state_sha256": w_hash,
                "optimizer_sha256": optimizer_state_sha256(opt.state_dict()),
                "state": state,
                "summary": dict(summary, disk_peak_bytes=peak)}
        self.store.commit(retained, {"kind": "epoch", **body}, self.hook)
        logger.info("[%s] epoch %d committed: psnr %.6f, store %.1f MB "
                    "(peak %.1f MB)", __abbr__, epoch, val["mean_psnr"],
                    self._dir_bytes() / 1e6, peak / 1e6)
        return retained

    def _load_resume(self, model, opt, committed: dict) -> dict:
        r = self.store.committed()
        name = r["resume"]["name"]
        obj = torch.load(self.store.dir / name, map_location="cpu",
                         weights_only=False)
        require(obj.get("schema") == RESUME_SCHEMA, "RESUME_SCHEMA", name)
        self._trainable(model).load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
        require(MD.state_sha256(self._trainable(model))
                == committed["weights_state_sha256"]
                and optimizer_state_sha256(opt.state_dict())
                == committed["optimizer_sha256"], "RESUME_STATE_MISMATCH",
                "resume file disagrees with its commit")
        return obj["state"]

    # -- main loop --------------------------------------------------------
    def run(self) -> dict:
        t0 = time.time()
        body = self.store.recover()
        recs = self.ledger.records()
        ends = [r for r in recs if r["kind"] == "run_end"]
        require(not ends, "RUN_ENDED", "run already ended; not resumable")
        ident = {"config": self.cfg.identity(), "code": code_identity(),
                 "backend": backend_identity()}
        starts = [r for r in recs if r["kind"] == "run_start"]
        data = Data(self.cfg)
        model, parent_id = self._build(data)
        ident["parent"] = parent_id
        ident["lambda_record"] = verify_lambda(self.cfg, self.family,
                                               self.role, data.split)
        if starts:
            require(starts[0]["body"]["identity"] == ident,
                    "RESUME_INCOMPATIBLE", "config, device, backend, code, "
                    "lambda record or parent changed")
        else:
            self.ledger.append("run_start", {
                "identity": ident, "abbr": __abbr__, "version": __version__,
                "torch": torch.__version__, "device": self.cfg.device})
        opt = torch.optim.Adam(self._trainable(model).parameters(), lr=LR)
        try:
            return self._loop(model, opt, data, body, t0)
        except V07XRTError as exc:
            if exc.taxonomy in TERMINAL:
                self.ledger.append("run_end", {"status": exc.taxonomy,
                                               "code": exc.code})
            raise

    def _loop(self, model, opt, data, body, t0) -> dict:
        cfg = self.cfg
        if body.get("kind") == "epoch":
            st = self._load_resume(model, opt, body)
            set_rng_state(st["rng"])
            order_rng = np.random.default_rng()
            order_rng.bit_generator.state = st["order_rng"]
            pat = Patience(**st["patience"])
            sel = Selection(**st["selection"])
            epoch, step = st["epoch"], st["step"]
            parent_only_psnr = st["parent_only_psnr"]
            roles = {k: v["name"] for k, v in self.store.committed().items()}
            stop = st["stop"]
            self.ledger.append("resume", {"from_epoch": epoch})
        else:
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            order_rng = np.random.default_rng(cfg.seed)
            pat, sel = Patience(), Selection()
            epoch, step, stop = 0, 0, False
            parent_only_psnr = None
            t_e0 = time.perf_counter()
            if self.role == "residual":
                po = self._validate(model, data, 0, parent_only=True)
                parent_only_psnr = po["mean_psnr"]
            val = self._validate(model, data, 0)
            pat.update(0, val["mean_psnr"])
            sel.update(0, val["mean_psnr"])
            state = self._state(order_rng, pat, sel, 0, 0, parent_only_psnr,
                                False)
            t_c = time.perf_counter()
            roles = self._commit_epoch(0, val, model, opt, state, {}, True,
                                       {"mean_psnr": val["mean_psnr"],
                                        "mean_nll_per_dim":
                                            val["mean_nll_per_dim"]})
            self._timing(0, t_e0, t_c)
            self._log({"kind": "epoch", "epoch": 0, "val": val["mean_psnr"]})
        n = len(data.train_pos)
        while not stop and epoch < cfg.max_epochs:
            epoch += 1
            t_ep = time.perf_counter()
            order = [int(i) for i in order_rng.permutation(n)]
            step, nb, sums = self._train_epoch(model, opt, data, order,
                                               epoch, step)
            val = self._validate(model, data, epoch)
            stop = pat.update(epoch, val["mean_psnr"])
            best = sel.update(epoch, val["mean_psnr"])
            final = stop or epoch == cfg.max_epochs
            state = self._state(order_rng, pat, sel, epoch, step,
                                parent_only_psnr, stop)
            summary = {"mean_psnr": val["mean_psnr"],
                       "mean_ssim": val["mean_ssim"],
                       "mean_nll_per_dim": val["mean_nll_per_dim"],
                       "train": sums, "batches": nb, "final": final,
                       "epoch_wall_s": time.perf_counter() - t_ep}
            t_c = time.perf_counter()
            roles = self._commit_epoch(epoch, val, model, opt, state, roles,
                                       best, summary)
            self._timing(epoch, t_ep, t_c)
            self._log({"kind": "epoch", "epoch": epoch, "step": step,
                       "val": val["mean_psnr"], "train": sums,
                       "patience": pat.to_dict()})
        result = final_selection(sel, parent_only_psnr)
        result.update({"epochs": epoch, "steps": step,
                       "stop_reason": ("patience" if stop else "epoch_cap"),
                       "patience": pat.to_dict()})
        self.ledger.append("run_end", {"status": "completed", **result})
        logger.info("[%s] run completed: %s (%.1f s this session)", __abbr__,
                    result, time.time() - t0)
        return result

    def _timing(self, epoch: int, t_start: float, t_commit: float) -> None:
        """Ledger record AFTER the durable commit: wall time through the
        completed checkpoint commit (a crash between the commit and this
        record leaves that epoch without timing; M7 then reports none)."""
        t = time.perf_counter()
        self.ledger.append("epoch_timing", {
            "epoch": epoch, "train_val_s": t_commit - t_start,
            "commit_s": t - t_commit, "total_s": t - t_start})

    @staticmethod
    def _state(order_rng, pat, sel, epoch, step, po, stop) -> dict:
        return {"rng": rng_state(), "order_rng": order_rng.bit_generator.state,
                "patience": pat.to_dict(), "selection": sel.to_dict(),
                "epoch": epoch, "step": step, "parent_only_psnr": po,
                "stop": stop}


def check_probe_config(cfg: TrainConfig) -> None:
    """Probe-mode validation (the record does not exist yet): seed 101, no
    input lambda record, a parent run exactly for residual arms; fixture
    runs may not target results/v07xr. Production probes are allowed."""
    require(cfg.arm in ARMS, "ARM_INVALID", cfg.arm)
    require(cfg.seed == LS.PROBE_SEED, "PROBE_SEED", str(cfg.seed))
    require(not cfg.lam_record and not cfg.lam_record_sha256
            and not cfg.probe_parent_run_dir, "PROBE_INPUT_RECORD",
            "probe mode creates the lambda record; none may be given")
    residual = ARMS[cfg.arm][1] == "residual"
    require(bool(cfg.parent_run_dir) == residual, "PARENT_SPEC",
            "a parent run is required for residual arms and forbidden "
            "otherwise")
    if cfg.fixture:
        require("results/v07xr" not in Path(cfg.run_dir).resolve()
                .as_posix(), "FIXTURE_TARGETS_PRODUCTION", cfg.run_dir)


def run_probe(cfg: TrainConfig, out: Path) -> str:
    """277 §1.4 lambda probe for cfg.arm on the training split (seed 101,
    train-mode masks of epoch 0, no updates); residual arms probe on the
    selected seed-101 nsf_alone parent (cfg.parent_run_dir). Publishes the
    M4 record (write-once) and returns its sha256."""
    check_probe_config(cfg)
    apply_cuda_determinism(cfg.device)
    family, role = ARMS[cfg.arm]
    data = Data(cfg)
    data.train_ds.set_epoch(0)
    pos = {}
    for k in data.train_pos:
        path, sl = data.train_ds.index[k]
        pos[(path.relative_to(data.train_ds.data_root).as_posix(),
             int(sl))] = k
    try:
        man = LS.probe_batch_manifest(data.split)
    except LS.V07XRLError as exc:
        fail(exc.code, str(exc))
    kw = {"spline_b": data.cal["spline_B"]} if family == "nsf" else {}
    model = MD.build_flow(family, role, init_seed=cfg.seed, **kw)
    parent = None
    if role == "residual":
        sel = parent_selection(Path(cfg.parent_run_dir), cfg.seed,
                               cfg.split_sha256, cfg.calib_sha256)
        pm = MD.build_flow("nsf", "standalone", init_seed=0,
                           spline_b=data.cal["spline_B"])
        pm.load_state_dict(load_weights(sel["path"], sel["sha256"]))
        model = MD.ResidualStage(model, pm)
        parent = {"seed": sel["seed"], "sha256": sel["sha256"],
                  "run_end_sha256": sel["run_end_sha256"]}
    model.to(cfg.device)
    stage = model if role == "residual" else None
    for b in man:
        require(all(tuple(e) in pos for e in b), "PROBE_SLICE_UNKNOWN",
                str(b[:2]))

    def stream():
        """One prepared batch at a time, in the registered order."""
        for b in man:
            items = [data.train_ds[pos[tuple(e)]] for e in b]
            yield make_batch(items, data.cal["location_index"], cfg.device,
                             stage)
    try:
        res = LS.lambda_probe(model, stream(), n_expected=len(man))
        return LS.write_probe_record(
            Path(out), res, family=family, role=role, seed=cfg.seed,
            split_sha256=cfg.split_sha256, calib_sha256=cfg.calib_sha256,
            batch_manifest=man, parent=parent)
    except LS.V07XRLError as exc:
        fail(exc.code, str(exc),
             "numerical_failure" if "NON_FINITE" in exc.code
             else "failed_validity")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="v07xr_train")
    ap.add_argument("--config", required=True, type=Path,
                    help="JSON file with TrainConfig fields")
    ap.add_argument("--mode", choices=("train", "probe"), default="train")
    ap.add_argument("--probe-out", type=Path, default=None,
                    help="probe mode: lambda record path (write-once)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s")
    try:
        cfg = TrainConfig(**json.loads(a.config.read_text()))
        if a.mode == "probe":
            require(a.probe_out is not None, "PROBE_OUT", "--probe-out")
            print(run_probe(cfg, a.probe_out))
            return 0
        res = Run(cfg).run()
        print(json.dumps(res, sort_keys=True))
        return 0
    except (V07XRTError, C.V05LTError):
        return 2
    except Exception:  # noqa: BLE001 -- registered boundary, logged
        logger.exception("[%s] unexpected failure", __abbr__)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

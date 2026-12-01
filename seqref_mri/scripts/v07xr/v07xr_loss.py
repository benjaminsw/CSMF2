# SEQREF-V07XRL v0.5 -- scripts.v07xr.v07xr_loss
# LIFETIME: KEEP
# =============================================================================
# Purpose: M4 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): the V07XR stage
#   objective and the lambda probe.
#   * Objective (276 §4): L = NLL per free real dimension of the ACTIVE
#     stage + lambda * 1e7 * MSE(|R0 of the complete current stage|,
#     normalised target magnitude). Both terms are the registered V03
#     functions CONSUMED unchanged (train_free_flow.nll_objective,
#     v03_objective.l_rec with the pinned scale s = 1e7); a ResidualStage
#     supplies the same model interface, so its R0 is p + child(0).
#     NOTE on units: nll_objective returns the batch-mean NLL in nats per
#     SAMPLE (sum over 13,824 free real dims); the objective therefore uses
#     nll / FLOW_DIM_REAL so the density term is per free real dimension
#     as 276 §4 specifies. lambda is defined against this normalisation.
#   * lambda probe (277 §1.4): first 100 fixed training batches at
#     initialisation, seed 101, no optimiser updates; for each batch the
#     full trainable-parameter L2 gradient norm of the density term and of
#     the scaled reconstruction term, computed separately (gradients reset
#     between terms); lambda = mean density norm / mean reconstruction
#     norm; reject non-finite values or a denominator < 1e-12. One lambda
#     per family and role, frozen across seeds. Residual probes run at
#     G4b on the selected seed-101 parent (reviewer 2026-12-01).
# Batch contract (dict): u_s (B,13824) f32 targets in standardised
#   coordinates; cond (B,C,H,W) with C = 2 (standalone) or 4 (residual);
#   mask (B,96) bool; y (B,H,W) complex; amax (B,); tgt_norm (B,1,H,W);
#   maps list of (cmap, vecs).
# CONVENTION: logger.error + V07XRLError(code). No fallback, no mock,
#   no placeholder, no silent pass.
#   * Probe record (v0.2): write_probe_record() publishes the probe result
#     with its family, role, seed, split/calibration identities, batch
#     manifest and (residual roles) parent identity; the trainer verifies
#     lambda against it (load_probe_record).
#   * Batch manifest (v0.3): probe_batch_manifest() defines the "first 100
#     fixed training batches at seed 101" exactly -- the first
#     min(100, ceil(N/32)) batches of numpy.default_rng(101).permutation(N)
#     over the split manifest's training slices, as [file, slice] pairs.
#     The trainer recomputes it and requires equality; a residual record
#     must carry the selected seed-101 parent's weights hash and run_end
#     hash.
# Changelog
#   v0.5 (2026-12-01): fifth review -- lambda_probe streams batches (any
#     iterable, consumed one at a time; count checked after the pass) and
#     checks parameter integrity with a per-tensor sha256 digest instead of
#     a second on-device copy of the parameters.
#   v0.4 (2026-12-01): the record's lambda must equal lambda_from_norms of
#     its own two recorded means, checked at write and at load (third
#     review).
#   v0.3 (2026-12-01): batch-manifest rule and residual parent identity in
#     the probe record (G0c review).
#   v0.2 (2026-12-01): probe record writer/loader (G0c review: lambda must
#     be verified against the probe record for the right family and role).
#   v0.1 (2026-12-01): created under G0b (278 M4).
# =============================================================================
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import torch

from seqref_mri.scripts import train_free_flow as tff
from seqref_mri.scripts.v03_probe import global_grad_norm
from seqref_mri.src import free_flow_runtime as ffr
from seqref_mri.src.flows import v03_objective as v03l

logger = logging.getLogger("seqref_mri.v07xr_loss")

__version__ = "0.5"
__abbr__ = "SEQREF-V07XRL"

L_REC_SCALE = v03l.L_REC_SCALE        # 1e7, registered (A6)
PROBE_BATCHES = 100
PROBE_SEED = 101
DENOM_MIN = 1e-12
BATCH_KEYS = ("u_s", "cond", "mask", "y", "amax", "tgt_norm", "maps")
PROBE_SCHEMA = "seqref-v07xr-lambda-probe/1"


class V07XRLError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRLError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _check_batch(b: dict) -> None:
    missing = [k for k in BATCH_KEYS if k not in b]
    require(not missing, "BATCH_KEYS_MISSING", str(missing))


def density_term(model, b: dict) -> torch.Tensor:
    """Batch-mean NLL per free real dimension (registered NLL / 13,824)."""
    _check_batch(b)
    return tff.nll_objective(model, b["u_s"], b["cond"], b["mask"]) \
        / float(ffr.FLOW_DIM_REAL)


def rec_term(model, b: dict) -> torch.Tensor:
    """1e7 * MSE(|R0|, tgt) on the complete current stage (registered)."""
    _check_batch(b)
    return v03l.l_rec(model, b["cond"], b["mask"], b["y"], b["amax"],
                      b["tgt_norm"], b["maps"])


def stage_loss(model, b: dict, lam: float) -> dict:
    lam = float(lam)
    require(math.isfinite(lam) and lam >= 0.0, "LAMBDA_INVALID", repr(lam))
    nll = density_term(model, b)
    if lam == 0.0:
        return {"total": nll, "nll_per_dim": nll, "rec": None}
    rec = rec_term(model, b)
    total = nll + lam * rec
    require(bool(torch.isfinite(total)), "LOSS_NON_FINITE",
            f"nll={float(nll)!r} rec={float(rec)!r} lam={lam!r}")
    return {"total": total, "nll_per_dim": nll, "rec": rec}


def lambda_from_norms(density_mean: float, rec_mean: float) -> float:
    d, r = float(density_mean), float(rec_mean)
    require(math.isfinite(d) and math.isfinite(r), "PROBE_NON_FINITE",
            f"density={d!r} rec={r!r}")
    require(r >= DENOM_MIN, "PROBE_DENOMINATOR",
            f"mean reconstruction gradient norm {r!r} < {DENOM_MIN}")
    lam = d / r
    require(math.isfinite(lam) and lam > 0.0, "PROBE_LAMBDA_INVALID",
            repr(lam))
    return lam


def _norm(model, term) -> float:
    model.zero_grad(set_to_none=True)
    term.backward()
    g = global_grad_norm(model)
    model.zero_grad(set_to_none=True)
    require(math.isfinite(g), "PROBE_NON_FINITE", f"grad norm {g!r}")
    return g


def _param_digest(model) -> str:
    """sha256 over (name, dtype, shape, bytes) of every parameter, one
    tensor at a time on the CPU: no second on-device parameter copy."""
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        t = p.detach().to("cpu").contiguous()
        h.update(f"{n}|{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes()
                 if t.numel() else b"")
    return h.hexdigest()


def lambda_probe(model, batches, *, n_expected: int = PROBE_BATCHES) -> dict:
    """No optimiser exists here: parameters are never updated. `batches`
    is any iterable (a generator streams one prepared batch at a time, in
    the registered order); the count is checked after the pass."""
    before = _param_digest(model)
    model.train()
    d_norms, r_norms = [], []
    for b in batches:
        require(len(d_norms) < n_expected, "PROBE_BATCH_COUNT",
                f"more than {n_expected} batches")
        d_norms.append(_norm(model, density_term(model, b)))
        r_norms.append(_norm(model, rec_term(model, b)))
        del b
    require(len(d_norms) == n_expected, "PROBE_BATCH_COUNT",
            f"{len(d_norms)} != {n_expected}")
    require(_param_digest(model) == before, "PROBE_UPDATED_PARAMS",
            "parameter digest changed during the probe")
    d_mean = sum(d_norms) / len(d_norms)
    r_mean = sum(r_norms) / len(r_norms)
    lam = lambda_from_norms(d_mean, r_mean)
    logger.info("[%s] lambda probe: density %.6e / rec %.6e -> lambda "
                "%.17g over %d batches", __abbr__, d_mean, r_mean, lam,
                len(d_norms))
    return {"lambda": lam, "density_norm_mean": d_mean,
            "rec_norm_mean": r_mean, "n_batches": len(d_norms),
            "density_norms": d_norms, "rec_norms": r_norms,
            "rule": "lambda = mean ||grad NLL/dim|| / mean ||grad 1e7*MSE||"}


def probe_batch_manifest(split_doc: dict, seed: int = PROBE_SEED,
                         batch: int = 32) -> list:
    import numpy as np
    rows = split_doc["train_slices"]
    n = len(rows)
    require(n > 0, "PROBE_NO_TRAINING_SLICES", "")
    order = np.random.default_rng(seed).permutation(n)
    nb = min(PROBE_BATCHES, -(-n // batch))
    return [[[rows[int(i)]["file"], int(rows[int(i)]["slice_index"])]
             for i in order[b * batch:(b + 1) * batch]] for b in range(nb)]


def write_probe_record(path: Path, result: dict, *, family: str, role: str,
                       seed: int, split_sha256: str, calib_sha256: str,
                       batch_manifest: list, parent: dict | None) -> str:
    """Publish the probe record once (no overwrite). Returns its sha256."""
    from seqref_mri.scripts.v07xr import v07xr_manifest as M1
    require(role in ("standalone", "residual"), "PROBE_ROLE", role)
    require((parent is not None) == (role == "residual"), "PROBE_PARENT",
            "parent identity required exactly for residual roles")
    require(int(seed) == PROBE_SEED, "PROBE_SEED", str(seed))
    require(float(result["lambda"]) == lambda_from_norms(
        result["density_norm_mean"], result["rec_norm_mean"]),
        "PROBE_LAMBDA_RATIO", "lambda is not the ratio of its means")
    require(isinstance(batch_manifest, list) and batch_manifest
            and all(isinstance(b, list) and b for b in batch_manifest)
            and len(batch_manifest) == int(result["n_batches"]),
            "PROBE_MANIFEST_INVALID", "non-empty batch manifest with one "
            "entry per probe batch required")
    if parent is not None:
        require(parent.get("seed") == PROBE_SEED
                and len(str(parent.get("sha256", ""))) == 64
                and len(str(parent.get("run_end_sha256", ""))) == 64,
                "PROBE_PARENT", "residual probe needs the selected seed-101 "
                "parent's weights and run_end hashes")
    doc = {"schema": PROBE_SCHEMA, "abbr": __abbr__, "version": __version__,
           "family": family, "role": role, "seed": int(seed),
           "split_sha256": split_sha256, "calib_sha256": calib_sha256,
           "parent": parent, "batch_manifest": batch_manifest,
           "lambda": result["lambda"],
           "density_norm_mean": result["density_norm_mean"],
           "rec_norm_mean": result["rec_norm_mean"],
           "n_batches": result["n_batches"], "rule": result["rule"]}
    try:
        return M1.write_new(Path(path), M1.canon(doc))
    except M1.V07XRMError as exc:
        fail(exc.code, str(exc))


def load_probe_record(path: Path, sha256: str) -> dict:
    from seqref_mri.scripts.v07xr import v07xr_manifest as M1
    p = Path(path)
    require(p.is_file(), "PROBE_RECORD_MISSING", str(p))
    raw = p.read_bytes()
    require(M1.sha_bytes(raw) == sha256, "PROBE_RECORD_HASH",
            f"{M1.sha_bytes(raw)} != {sha256}")
    doc = json.loads(raw)
    require(doc.get("schema") == PROBE_SCHEMA, "PROBE_RECORD_SCHEMA",
            repr(doc.get("schema")))
    lam = float(doc["lambda"])
    require(math.isfinite(lam) and lam > 0.0, "PROBE_LAMBDA_INVALID",
            repr(lam))
    require(lam == lambda_from_norms(doc["density_norm_mean"],
                                     doc["rec_norm_mean"]),
            "PROBE_LAMBDA_RATIO", f"lambda {lam!r} != density/rec ratio")
    return doc

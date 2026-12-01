# SEQREF-V07XRMT v0.2 -- scripts.v07xr.v07xr_metrics
# LIFETIME: KEEP
# =============================================================================
# Purpose: M6 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): per-case metrics
#   for one reconstruction, computed while the checkpoint is live (277 §3).
#   * psnr        magnitude PSNR, data range 1 (registered TINY _psnr)
#   * ssim        magnitude SSIM, data range 1 (registered src.metrics
#                 ssim_per_sample, float64 -- as V05LT ssim_value)
#   * nmse_u      sum |u_hat - u_true|^2 / sum |u_true|^2 over the missing
#                 support, physical (unstandardised) coefficients; a zero
#                 reference energy is recorded as undefined with a reason
#   * acquired    max |M F x_hat - y/amax| and its relative form
#                 (registered residual_decoder.measured_fixity)
#   * nll_per_dim must be finite (checked here, before any commit)
#   Refiner diagnostics (residual arms), in the same physical coefficient
#   space, c = u_hat - p (applied correction), r = u_true - p (parent
#   residual):
#   * correction_norm ||c||, parent_error_norm ||r||
#   * cosine = Re<c, r> / (||c|| ||r||); UNDEFINED (value None + reason)
#     when ||c|| = 0 ("zero_correction") or ||r|| = 0 ("zero_parent_error")
#   * delta_sq_err = ||c||^2 - 2 Re<c, r>  (= ||u_hat - u||^2 - ||p - u||^2,
#     the change in squared error caused by the correction); the identity
#     residual against the direct difference is recorded
#   * coef_sq_err_outcome: improved (delta < 0), worsened (> 0),
#     unchanged (== 0) -- change in MISSING-COEFFICIENT squared error. The
#     paper's improvement measure is the paired IMAGE PSNR difference
#     (child - parent, same volume and seed), recorded separately by the
#     trainer as delta_psnr_vs_parent.
#   Every derived value (after any division) is checked finite; a non-
#   finite value raises METRIC_NON_FINITE.
# CONVENTION: logger.error + V07XRMTError(code). No fallback, no mock, no
#   placeholder, no silent pass.
# Changelog
#   v0.2 (2026-12-01): finiteness checked after division (NMSE overflow
#     case), cosine finiteness; `outcome` renamed coef_sq_err_outcome to
#     separate it from the paired image-PSNR improvement (G0c review).
#   v0.1 (2026-12-01): created under G0d (278 M6).
# =============================================================================
from __future__ import annotations

import logging
import math

import numpy as np
import torch

from seqref_mri.scripts import tiny_gate as tg
from seqref_mri.src import metrics as mt
from seqref_mri.src import residual_decoder as dec

logger = logging.getLogger("seqref_mri.v07xr_metrics")

__version__ = "0.2"
__abbr__ = "SEQREF-V07XRMT"

DATA_RANGE = 1.0


class V07XRMTError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRMTError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _finite(x: float, what: str) -> float:
    x = float(x)
    require(math.isfinite(x), "METRIC_NON_FINITE", f"{what}={x!r}")
    return x


def psnr(mag_hat: torch.Tensor, mag_true: torch.Tensor) -> float:
    try:
        return _finite(tg._psnr(mag_hat, mag_true), "psnr")
    except V07XRMTError:
        raise
    except Exception as exc:  # noqa: BLE001 -- registered error, re-typed
        fail("METRIC_PSNR_INVALID", f"{type(exc).__name__}: {exc}")


def ssim(mag_hat: torch.Tensor, mag_true: torch.Tensor) -> float:
    shp = (1, 1, *mag_hat.shape)
    try:
        v = mt.ssim_per_sample(mag_hat.to(torch.float64).reshape(shp),
                               mag_true.to(torch.float64).reshape(shp),
                               data_range=DATA_RANGE)[0]
    except ValueError as exc:
        fail("METRIC_SSIM_INVALID", str(exc))
    return _finite(v, "ssim")


def nmse_u(u_hat: np.ndarray, u_true: np.ndarray) -> dict:
    den = float(np.sum(np.abs(u_true) ** 2))
    num = float(np.sum(np.abs(u_hat - u_true) ** 2))
    _finite(num, "nmse numerator")
    _finite(den, "nmse denominator")
    if den == 0.0:
        return {"value": None, "reason": "zero_reference_energy"}
    return {"value": _finite(num / den, "nmse_u"), "reason": None}


def acquired(x_hat: torch.Tensor, y_raw: torch.Tensor, amax: torch.Tensor,
             cmap) -> dict:
    try:
        a, r = dec.measured_fixity(x_hat.unsqueeze(0), y_raw.unsqueeze(0),
                                   amax.reshape(1), cmap)
    except ValueError as exc:
        fail("METRIC_FIXITY_INVALID", str(exc))
    return {"abs": _finite(a, "fixity abs"), "rel": _finite(r, "fixity rel")}


def refiner(u_hat: np.ndarray, p: np.ndarray, u_true: np.ndarray) -> dict:
    """Correction diagnostics in one physical coefficient space."""
    c = u_hat - p
    r = u_true - p
    cn = float(np.sqrt(np.sum(np.abs(c) ** 2)))
    rn = float(np.sqrt(np.sum(np.abs(r) ** 2)))
    inner = float(np.sum((c * np.conj(r)).real))
    delta = cn * cn - 2.0 * inner
    direct = float(np.sum(np.abs(u_hat - u_true) ** 2)
                   - np.sum(np.abs(p - u_true) ** 2))
    for k, v in (("correction_norm", cn), ("parent_error_norm", rn),
                 ("inner", inner), ("delta", delta), ("direct", direct)):
        _finite(v, k)
    if cn == 0.0:
        cos, why = None, "zero_correction"
    elif rn == 0.0:
        cos, why = None, "zero_parent_error"
    else:
        cos, why = _finite(inner / (cn * rn), "cosine"), None
    scale = max(1.0, abs(direct), cn * cn)
    resid = _finite(abs(delta - direct) / scale, "delta identity residual")
    outcome = ("improved" if delta < 0 else
               "worsened" if delta > 0 else "unchanged")
    return {"correction_norm": cn, "parent_error_norm": rn,
            "cosine": cos, "cosine_undefined_reason": why,
            "delta_sq_err": delta, "delta_identity_residual": resid,
            "coef_sq_err_outcome": outcome}


def case_metrics(*, x_hat: torch.Tensor, tgt_mag: torch.Tensor,
                 u_hat: np.ndarray, u_true: np.ndarray,
                 y_raw: torch.Tensor, amax: torch.Tensor, cmap,
                 nll_per_dim: float, p: np.ndarray | None = None) -> dict:
    """All per-case metrics; tensors on CPU, x_hat complex (H,W)."""
    row = {"psnr": psnr(x_hat.abs(), tgt_mag),
           "ssim": ssim(x_hat.abs(), tgt_mag),
           "nmse_u": nmse_u(u_hat, u_true),
           "acquired": acquired(x_hat, y_raw, amax, cmap),
           "nll_per_dim": _finite(nll_per_dim, "nll_per_dim")}
    if p is not None:
        row["refiner"] = refiner(u_hat, p, u_true)
    return row

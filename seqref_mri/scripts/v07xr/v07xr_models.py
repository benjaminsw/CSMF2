# SEQREF-V07XRMD v0.3 -- scripts.v07xr.v07xr_models
# LIFETIME: KEEP
# =============================================================================
# Purpose: M3 of SEQREF-MRI-V07XR-IMPL v0.2 (LudWiki 278): V07XR model
#   builders and the residual stage.
#   * build_flow(family, role, spline_b, init_seed):
#       family "nsf"     -- CondNSF(K=8, hidden=256, 6 layers, FiLM) with
#                           the spline bound GIVEN (training-only M2 value),
#                           applied to every layer and verified per layer;
#       family "realnvp" -- CondRealNVP with the frozen V04M pins
#                           (6 layers, hidden 256, s_max 2.0, zero post-init).
#     role "standalone" -> conditioner in_channels = 2 (zero-filled re/im);
#     role "residual"   -> in_channels = 4 (zero-filled re/im + frozen-
#                          parent z=0 reconstruction re/im, same normalised
#                          units); the sampling mask enters separately
#                          through the unchanged MaskBranch.
#     Construction order, layers, conditioner, FiLM and mask branch are the
#     registered ones (free_flow_runtime / v04_model); the forward methods
#     ARE the registered methods (bound from FreeFlowModel / V04MFlowModel,
#     not reimplemented). With the historical bound and 2 channels the
#     builders reproduce ffr.build_model / build_v04_model bit-exactly
#     (selftest part g0b).
#   * ResidualStage(child, parent): parent frozen (no grad, eval mode,
#     state hash checked), NOT a registered submodule (never in the child's
#     optimiser or checkpoint). Exposes the free-flow model interface over
#     the 4-channel conditioning input:
#       parent scalars p   = parent.decode_scalars(0, cond[:, :2], mask)
#       log_prob_free(u)   = child.log_prob_free(u - p)  (translation,
#                            unit Jacobian; residual scored by the child)
#       decode_scalars(z)  = p + child.decode_scalars(z)  (one inverse
#                            standardisation of the total, downstream)
#       zero_correction    = True -> the registered parent-only selection
#                            candidate (276 §4, 277): reconstruction,
#                            sampling AND likelihood all delegate to the
#                            frozen parent (decode, encode, log-density
#                            on the 2-channel input), so the candidate
#                            inherits the parent's scores.
#     prepare(cond2, mask, y, amax, maps) computes ONE batched frozen-parent
#     prediction p on the input's device, builds the parent z=0 image from
#     that p through the registered differentiable R0 path (device
#     consistent; f03-equivalent to the production decode), and returns
#     the 4-channel input. p is cached against those exact input and mask
#     tensors (identity, weak references), so log_prob/decode reuse it
#     instead of re-running the parent; any other input recomputes p.
#     Contract: prepared inputs are never modified in place (the cache is
#     keyed on tensor identity, not content).
#     Device: the parent is moved together with the stage (_apply override:
#     .to()/.cuda() move both); prepare() checks that parent, child and
#     every input tensor (conditioning, mask, measured data, normalisation
#     scale) share one device.
#     Parents are standalone models in this version; a residual parent
#     (three-stage NICE chain) needs its own conditioning step and is out
#     of scope until the NICE activation.
# CONVENTION: logger.error + V07XRMDError(code); registered runtime errors
#   (FreeFlowError, V04MError) propagate with their own codes.
#   No fallback, no mock, no placeholder, no silent pass.
# Changelog
#   v0.3 (2026-12-01): device check extended to mask, measured data and
#     normalisation scale (G0b v0.2 review); in-place contract stated.
#   v0.2 (2026-12-01): G0b review fixes -- (1) device: parent moves with
#     the stage; prepare() builds the parent image on the input device
#     from one batched parent prediction (reused via identity cache)
#     instead of the CPU numpy decode; (2) zero_correction delegates
#     decode/encode/log-density to the frozen parent for any latent.
#   v0.1 (2026-12-01): created under G0b (278 M3).
# =============================================================================
from __future__ import annotations

import logging
import weakref

import numpy as np
import torch
import torch.nn as nn

from seqref_mri.scripts import v04_model as v04m
from seqref_mri.scripts import v05lt_common as C
from seqref_mri.src import free_flow_runtime as ffr
from seqref_mri.src.base_experts import CondNSF, CondRealNVP
from seqref_mri.src.conditioner import Conditioner
from seqref_mri.src.flows.nsf_layer import NSFCoupling
from seqref_mri.src.flows import v03_objective as v03l
from seqref_mri.src.flows.realnvp_layer import RealNVPCoupling

logger = logging.getLogger("seqref_mri.v07xr_models")

__version__ = "0.3"
__abbr__ = "SEQREF-V07XRMD"

FAMILIES = ("nsf", "realnvp")
ROLES = {"standalone": 2, "residual": 4}


class V07XRMDError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def fail(code: str, message: str) -> None:
    logger.error("[%s] %s: %s", __abbr__, code, message)
    raise V07XRMDError(code, message)


def require(cond, code: str, message: str) -> None:
    if not cond:
        fail(code, message)


def _conditioner(in_channels: int) -> Conditioner:
    return Conditioner(in_channels=in_channels, width=ffr.COND_WIDTH,
                       h_dim=ffr.H_DIM, use_v2=ffr.COND_USE_V2,
                       y_residual_alpha_init=ffr.Y_RESIDUAL_ALPHA_INIT)


class _FlowBase(nn.Module):
    """Shared fixity checks for the conditioner and the mask branch."""

    family = ""

    def _check_common(self, in_channels: int, layer_cls) -> None:
        require(self.flow.dim == ffr.FLOW_DIM_REAL, "CONSTRUCTION_DIM",
                str(self.flow.dim))
        require(len(self.flow.layers) == ffr.NSF_N_LAYERS
                == v04m.V04M_N_LAYERS, "CONSTRUCTION_LAYERS",
                str(len(self.flow.layers)))
        for i, layer in enumerate(self.flow.layers):
            require(isinstance(layer, layer_cls), "CONSTRUCTION_LAYER_TYPE",
                    f"layer {i}: {type(layer).__name__}")
            require(layer.flip == bool(i % 2), "CONSTRUCTION_FLIP", str(i))
            require(getattr(layer, "film", None) is not None,
                    "CONSTRUCTION_FILM_MISSING", str(i))
        c = self.flow.cond
        require(c.in_channels == in_channels and c.width == ffr.COND_WIDTH
                and c.h_dim == ffr.H_DIM and c.use_v2 == ffr.COND_USE_V2
                and not c.y_residual_enabled, "CONSTRUCTION_CONDITIONER",
                f"in_channels={c.in_channels} (expected {in_channels})")
        mb = self.mask_branch.proj
        require(mb.in_features == ffr.MASK_BITS
                and mb.out_features == ffr.MASK_EMBED_DIM
                and bool((mb.bias == ffr.MASK_BIAS_INIT).all()),
                "CONSTRUCTION_MASK_BRANCH", "mask branch differs")

    @property
    def in_channels(self) -> int:
        return int(self.flow.cond.in_channels)


class NSFFlow(_FlowBase):
    """Registered NSF architecture with a GIVEN spline bound."""

    family = "nsf"
    condition = ffr.FreeFlowModel.condition
    log_prob_free = ffr.FreeFlowModel.log_prob_free
    decode_scalars = ffr.FreeFlowModel.decode_scalars
    encode_free = v04m.V04MFlowModel.encode_free

    def __init__(self, *, spline_b: float, in_channels: int):
        super().__init__()
        b = float(spline_b)
        require(np.isfinite(b) and b > 0.0, "SPLINE_B_INVALID", repr(b))
        self.flow = CondNSF(dim=ffr.FLOW_DIM_REAL, h_dim=ffr.H_DIM,
                            conditioner=_conditioner(in_channels),
                            hidden=ffr.NSF_HIDDEN, n_layers=ffr.NSF_N_LAYERS,
                            K=ffr.NSF_K, B=b, use_film=ffr.USE_FILM)
        self.mask_branch = ffr.MaskBranch()
        self.spline_b = b
        self._check_common(in_channels, NSFCoupling)
        for i, layer in enumerate(self.flow.layers):
            require(layer.K == ffr.NSF_K and float(layer.B) == b,
                    "CONSTRUCTION_SPLINE_MISMATCH",
                    f"layer {i}: K={layer.K} B={float(layer.B)!r}, "
                    f"expected B={b!r}")


class RealNVPFlow(_FlowBase):
    """Registered V04M RealNVP architecture with a given channel count."""

    family = "realnvp"
    condition = v04m.V04MFlowModel.condition
    log_prob_free = v04m.V04MFlowModel.log_prob_free
    decode_scalars = v04m.V04MFlowModel.decode_scalars
    encode_free = v04m.V04MFlowModel.encode_free

    def __init__(self, *, in_channels: int):
        super().__init__()
        self.flow = CondRealNVP(
            dim=ffr.FLOW_DIM_REAL, h_dim=ffr.H_DIM,
            conditioner=_conditioner(in_channels),
            hidden=v04m.V04M_HIDDEN, n_layers=v04m.V04M_N_LAYERS,
            use_film=True, s_max=v04m.V04M_S_MAX,
            post_init_std=v04m.V04M_POST_INIT_STD,
            film_hidden=v04m.V04M_FILM_HIDDEN,
            film_depth=v04m.V04M_FILM_DEPTH,
            film_use_gelu=v04m.V04M_FILM_USE_GELU)
        self.mask_branch = ffr.MaskBranch()
        self._check_common(in_channels, RealNVPCoupling)
        for i, layer in enumerate(self.flow.layers):
            require(float(layer.s_max) == v04m.V04M_S_MAX
                    and bool((layer.post.weight == 0.0).all())
                    and bool((layer.post.bias == 0.0).all()),
                    "CONSTRUCTION_REALNVP_PIN", f"layer {i}")


def build_flow(family: str, role: str, *, init_seed: int,
               spline_b: float | None = None) -> nn.Module:
    """Seeded construction (seed governs module init only)."""
    require(family in FAMILIES, "FAMILY_INVALID", repr(family))
    require(role in ROLES, "ROLE_INVALID", repr(role))
    require(isinstance(init_seed, int), "INIT_SEED_INVALID", repr(init_seed))
    torch.manual_seed(int(init_seed))
    if family == "nsf":
        require(spline_b is not None, "SPLINE_B_REQUIRED",
                "the NSF family needs the calibrated bound")
        m = NSFFlow(spline_b=spline_b, in_channels=ROLES[role])
    else:
        require(spline_b is None, "SPLINE_B_NOT_APPLICABLE",
                "RealNVP has no spline bound")
        m = RealNVPFlow(in_channels=ROLES[role])
    n = sum(p.numel() for p in m.parameters())
    logger.info("[%s] built %s/%s: in_channels=%d B=%r params=%d seed=%d",
                __abbr__, family, role, m.in_channels,
                getattr(m, "spline_b", None), n, init_seed)
    return m


def state_sha256(module: nn.Module) -> str:
    """Serialisation-independent model-state hash (V05LT AM3-G1 encoding)."""
    try:
        return C.model_state_sha256(module)
    except C.V05LTError as exc:
        fail(f"STATE_{exc.code}", str(exc))


class _FixedScalars:
    """Adapter: lets the registered R0 path decode a GIVEN scalar state."""

    def __init__(self, scalars: torch.Tensor):
        self._s = scalars

    def decode_scalars(self, z, cond_in, mask):
        return self._s


class ResidualStage(nn.Module):
    """Frozen parent + trainable child over the 4-channel conditioning."""

    def __init__(self, child: nn.Module, parent: nn.Module):
        super().__init__()
        require(getattr(child, "in_channels", None) == ROLES["residual"],
                "CHILD_NOT_RESIDUAL", "child conditioner must take 4 channels")
        require(getattr(parent, "in_channels", None) == ROLES["standalone"],
                "PARENT_NOT_STANDALONE", "parent must be a standalone flow")
        self.child = child
        parent.eval()
        parent.requires_grad_(False)
        object.__setattr__(self, "_parent", parent)   # not a submodule
        object.__setattr__(self, "_cache", None)  # (ref(cond4), ref(mask), p)
        self.parent_sha256 = state_sha256(parent)
        self.zero_correction = False

    @property
    def parent(self) -> nn.Module:
        return self._parent

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self._parent._apply(fn, *args, **kwargs)        # move parent too
        object.__setattr__(self, "_cache", None)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self._parent.eval()                            # parent stays eval
        return self

    def check_parent(self) -> None:
        got = state_sha256(self._parent)
        require(got == self.parent_sha256, "PARENT_CHANGED",
                f"{got} != {self.parent_sha256}")
        require(not any(p.requires_grad for p in self._parent.parameters()),
                "PARENT_TRAINABLE", "a parent parameter requires grad")
        require(not self._parent.training, "PARENT_TRAIN_MODE", "")

    def _check_device(self, *tensors: torch.Tensor) -> None:
        devs = {q.device for q in self._parent.parameters()} \
            | {q.device for q in self.child.parameters()} \
            | {t.device for t in tensors}
        require(len(devs) == 1, "DEVICE_MISMATCH",
                f"parent/child/input devices {sorted(map(str, devs))}")

    # -- parent prediction ------------------------------------------------
    def _parent_scalars_fresh(self, cond2: torch.Tensor,
                              mask: torch.Tensor) -> torch.Tensor:
        require(cond2.dim() == 4 and int(cond2.shape[1]) == 2,
                "COND_LAYOUT", f"parent input {tuple(cond2.shape)}")
        with torch.no_grad():
            z0 = torch.zeros(cond2.shape[0], ffr.FLOW_DIM_REAL,
                             dtype=torch.float32, device=cond2.device)
            return self._parent.decode_scalars(z0, cond2, mask).detach()

    def parent_scalars(self, cond: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """p for a 4-channel stage input; reused when `cond` is the exact
        tensor returned by prepare(), recomputed otherwise."""
        c = self._cache
        if c is not None and c[0]() is cond and c[1]() is mask:
            return c[2]
        return self._parent_scalars_fresh(self._split(cond), mask)

    def prepare(self, cond2: torch.Tensor, mask: torch.Tensor,
                y_raw: torch.Tensor, amax: torch.Tensor,
                maps: list) -> torch.Tensor:
        """(B,4,H,W) = cat(zero-filled re/im, parent z=0 image re/im), both
        normalised, from ONE batched parent prediction on cond2's device."""
        self._check_device(cond2, mask, y_raw, amax)
        b = int(cond2.shape[0])
        require(len(maps) == b, "MAP_BATCH_MISMATCH", f"{len(maps)} vs {b}")
        p = self._parent_scalars_fresh(cond2, mask)
        with torch.no_grad():
            x = v03l.r0_reconstruction_differentiable(
                _FixedScalars(p), cond2, mask, y_raw, amax, maps)
        par = torch.stack([x.real, x.imag], dim=1).to(cond2.dtype)
        require(bool(torch.isfinite(par).all()), "PARENT_IMAGE_NON_FINITE", "")
        cond4 = torch.cat([cond2, par], dim=1)
        object.__setattr__(self, "_cache",
                           (weakref.ref(cond4), weakref.ref(mask), p))
        return cond4

    def _split(self, cond: torch.Tensor) -> torch.Tensor:
        require(cond.dim() == 4 and int(cond.shape[1]) == 4, "COND_LAYOUT",
                f"stage input must be (B,4,H,W), got {tuple(cond.shape)}")
        return cond[:, :2]

    # -- free-flow model interface (consumed by v03_objective) ------------
    def condition(self, cond: torch.Tensor, mask: torch.Tensor):
        if self.zero_correction:
            return self._parent.condition(self._split(cond), mask)
        return self.child.condition(cond, mask)

    def encode_free(self, u_scaled, cond, mask):
        if self.zero_correction:
            return self._parent.encode_free(u_scaled, self._split(cond), mask)
        p = self.parent_scalars(cond, mask)
        return self.child.encode_free(u_scaled - p, cond, mask)

    def log_prob_free(self, u_scaled, cond, mask):
        if self.zero_correction:
            return self._parent.log_prob_free(u_scaled, self._split(cond),
                                              mask)
        p = self.parent_scalars(cond, mask)
        return self.child.log_prob_free(u_scaled - p, cond, mask)

    def decode_scalars(self, z, cond, mask):
        if self.zero_correction:
            return self._parent.decode_scalars(z, self._split(cond), mask)
        p = self.parent_scalars(cond, mask)
        return p + self.child.decode_scalars(z, cond, mask)

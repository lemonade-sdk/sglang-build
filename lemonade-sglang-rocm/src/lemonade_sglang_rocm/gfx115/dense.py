"""Unquantized (BF16) projections at decode sizes on gfx115x: a GEMV that reads the
unpadded weight once, faster than hipBLASLt for a few rows. Batch-invariant mode keeps
upstream's GEMMs, whose result does not depend on the row count.

Besides SGLang's linear layers this covers the plain ``nn.Linear`` input projections of
the Qwen4 MTP drafter, which run once per draft step.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

_TARGET = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply"
_MTP = "sglang.srt.models.qwen4_exp_mtp.Qwen4ExpForCausalLMMTP"


def _gemv(x, weight):
    """The decode GEMV for ``x @ weight.T`` on 2D rows, or None."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    from .kernels.bf16_gemv import bf16_gemv_gfx115, bf16_gemv_gfx115_applies

    if type(weight.data) is torch.Tensor and not is_batch_invariant_mode_enabled():
        if bf16_gemv_gfx115_applies(x, weight):
            return bf16_gemv_gfx115(x, weight)
    return None


def apply(orig, self, layer, x, bias=None):
    if bias is None:
        out = _gemv(x, layer.weight)
        if out is not None:
            return out
    return orig(self, layer, x, bias)


def _linear_forward(layer: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        out = _gemv(x.reshape(-1, x.shape[-1]), layer.weight)
        if out is not None:
            return out.view(*x.shape[:-1], layer.weight.shape[0])
    return F.linear(x, layer.weight)


def mtp_init(result, self, *args, **kwargs):
    for name in ("fc_embedding", "fc_hidden"):
        layer = getattr(self, name, None)
        if isinstance(layer, torch.nn.Linear) and layer.bias is None:
            layer.forward = functools.partial(_linear_forward, layer)


def hooks():
    from .._registry import Hook

    return (Hook(_TARGET, apply), Hook(f"{_MTP}.__init__", mtp_init, "after"))

"""Hyper-connection mix and combine on gfx115x.

The mix is a low-rank down/up GEMV pair over the 4 x 2048 residual streams; at decode
sizes it reads 8 MB of BF16 weights per site. ``hc_mix_gfx115`` streams them once (int8
copies with ``hc_int8``, half the bytes) and also returns the combine's inject logits,
so the combine needs no GEMV of its own. Prefill sizes keep upstream's path.
"""

from __future__ import annotations

import torch

from .. import _platform

_HC = "sglang.srt.layers.hyperconnection.GatedResidual"
_QWEN4 = "sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration"


def q8_weights(self):
    """int8 copies of the mix weights, or None (``hc_int8`` disabled, or first asked
    for during graph capture)."""
    if not _platform.feature_enabled("hc_int8"):
        return None
    q8 = getattr(self, "_lemonade_hc_q8", None)
    if q8 is None and not torch.cuda.is_current_stream_capturing():
        from .kernels.hc_mix import hc_q8_weights_gfx115

        with torch.no_grad():
            q8 = self._lemonade_hc_q8 = hc_q8_weights_gfx115(
                self.input_mix_weight_down.weight, self.input_mix_weight_up.weight
            )
    return q8


def _upstream_path_first(self, rows: int) -> bool:
    return (
        self._fused_hc_ok
        or self._gate_stream is not None
        or (getattr(self, "_jit_mix_ok", False) and rows <= 24)
    )


def mix(orig, self, hyper_input, prepared_norm=None):
    from .kernels.hc_mix import (
        HC_MIX_GFX115_MAX_ROWS,
        HC_UP_FMA_MAX_ROWS,
        hc_inject_gfx115_supported,
        hc_mix_gfx115,
        hc_mix_gfx115_supported,
    )

    rows = hyper_input.shape[0]
    if (
        not 0 < rows <= HC_MIX_GFX115_MAX_ROWS
        or not hyper_input.is_cuda
        or _upstream_path_first(self, rows)
    ):
        return orig(self, hyper_input, prepared_norm)
    hc, hs = self.hc_count, self.hidden_size
    if prepared_norm is not None:
        if not self.config.hc_per_branch_norm or prepared_norm.shape != hyper_input.shape:
            return orig(self, hyper_input, prepared_norm)
        normed = prepared_norm
    elif self.config.hc_per_branch_norm:
        normed = self.hc_norm(hyper_input)
    else:
        normed = self.hc_norm(hyper_input.unflatten(-1, (hc, hs))).flatten(-2)
    down = self.input_mix_weight_down.weight
    up = self.input_mix_weight_up.weight
    from sglang.srt.layers.hyperconnection import flydsl_hc_mix_supported

    if flydsl_hc_mix_supported(normed, self._flydsl_mix_ok()) or not hc_mix_gfx115_supported(
        normed, down, up, hc, hs
    ):
        return orig(self, hyper_input, prepared_norm)
    inject = getattr(self, "block_inject_weight", None)
    inject = None if inject is None else inject.weight
    q8 = q8_weights(self) if rows <= HC_UP_FMA_MAX_ROWS else None
    if hc_inject_gfx115_supported(normed, inject, hc):
        mixed, logits = hc_mix_gfx115(normed, down, up, hc, hs, inject, q8=q8)
    else:
        mixed, logits = hc_mix_gfx115(normed, down, up, hc, hs, q8=q8), None
    return mixed.to(self.params_dtype), (hyper_input, normed, logits)


def _ours(self, partials) -> bool:
    # Inject logits only come from ``mix`` above when neither the gfx950 fused mix nor
    # the SM100 gate stream is active; those are upstream's only other partials.
    return partials is not None and not self._fused_hc_ok and self._gate_stream is None


def combine_and_normalize(orig, self, block_output, residuals, next_norm):
    hyper_input, _, partials = residuals
    if not _ours(self, partials):
        return orig(self, block_output, residuals, next_norm)
    from .kernels.hc_mix import hc_combine_gfx115

    norm = (
        next_norm
        if next_norm is not None
        and next_norm.group_size == self.hidden_size
        and next_norm.weight.dtype == block_output.dtype
        and next_norm.weight.numel() == hyper_input.shape[-1]
        and next_norm.weight.is_contiguous()
        else None
    )
    return hc_combine_gfx115(
        block_output,
        hyper_input,
        partials,
        self.hc_count,
        self.hidden_size,
        None if norm is None else norm.weight,
        0.0 if norm is None else norm.variance_epsilon,
    )


def combine(orig, self, block_output, residuals):
    hyper_input, _, partials = residuals
    if not _ours(self, partials):
        return orig(self, block_output, residuals)
    from .kernels.hc_mix import hc_combine_gfx115

    return hc_combine_gfx115(block_output, hyper_input, partials, self.hc_count, self.hidden_size)[
        0
    ]


def precompile_kernels_after_loading(result, self, *args, **kwargs):
    # The int8 copies exist before the KV pool is sized, not from the first decode.
    from sglang.srt.layers.hyperconnection import GatedResidual

    for module in self.modules():
        if isinstance(module, GatedResidual):
            q8_weights(module)


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_HC}.mix", mix),
        Hook(f"{_HC}.combine_and_normalize", combine_and_normalize),
        Hook(f"{_HC}.combine", combine),
        Hook(
            f"{_QWEN4}.precompile_kernels_after_loading", precompile_kernels_after_loading, "after"
        ),
    )

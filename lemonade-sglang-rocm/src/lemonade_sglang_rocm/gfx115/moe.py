"""int4 W4A16 MoE decode on gfx115x.

Up to ``MOE_GEMV_GFX115_MAX_TOKENS`` tokens, each (token, expert) pair streams its
int4 expert rows through a GEMV instead of upstream's 16-row padded Triton GEMM tiles,
with silu(gate) * up in the gate/up epilogue and the routing weight in the down GEMV.
The expert sum is upstream's ``moe_combine_topk``. Every other call runs upstream.
"""

from __future__ import annotations

import functools

import torch

from .._args import ArgView

_FM = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"

_views: dict = {}


def _view(orig) -> ArgView:
    view = _views.get(orig)
    if view is None:
        view = _views[orig] = ArgView(orig)
    return view


def _fast_path(orig, args, kwargs):
    """The GEMV MoE for this call, or None to run upstream."""
    a = functools.partial(_view(orig), args, kwargs)
    if not (
        a("use_int4_w4a16")
        and not (a("use_fp8_w8a8") or a("use_int8_w8a8") or a("use_int8_w8a16"))
        and a("b1") is None
        and a("b2") is None
        and a("w1_zp") is None
        and a("w2_zp") is None
        and a("a1_scale") is None
        and a("a2_scale") is None
        and a("a1_q") is None
        and a("w2_block_shape") is None
        and not a("fuse_swiglu_interleaved")
        and not a("filter_expert")
        and not a("no_combine")
        and not a("defer_sum")
        and not a("apply_router_weight_on_input")
        and a("activation") == "silu"
        and a("is_gated")
        and a("gemm1_alpha") is None
        and a("gemm1_limit") is None
        and a("swiglu_limit") is None
    ):
        return None
    if "hooks" in _view(orig)._index and a("hooks") is not None:
        return None
    block_shape = a("block_shape")
    if block_shape is None or block_shape[0] != 0:
        return None
    hidden_states, w1, w2 = a("hidden_states"), a("w1"), a("w2")
    topk_weights, topk_ids = a("topk_weights"), a("topk_ids")
    w1_scale, w2_scale = a("w1_scale"), a("w2_scale")
    if not (
        hidden_states.is_contiguous() and topk_ids.is_contiguous() and topk_weights.is_contiguous()
    ):
        return None
    from .kernels.moe_wna16_gemv import (
        invoke_moe_wna16_gemv_gfx115 as gemv,
        moe_wna16_gemv_gfx115_supported,
    )

    num_tokens = hidden_states.shape[0]
    if not moe_wna16_gemv_gfx115_supported(num_tokens, w1, w2, w1_scale, w2_scale, block_shape[1]):
        return None
    inplace = a("inplace")
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm

    topk = topk_ids.shape[1]
    n = w1.shape[1]
    device, dtype = hidden_states.device, hidden_states.dtype
    act = torch.empty((num_tokens * topk, n // 2), device=device, dtype=dtype)
    gemv(
        hidden_states,
        w1,
        None,
        act,
        None,
        w1_scale,
        None,
        topk_weights,
        topk_ids,
        None,
        None,
        None,
        False,
        topk,
        {},
        block_shape=block_shape,
        gfx115_silu_mul=True,
        use_int4_w4a16=True,
    )
    routed_scaling_factor = a("routed_scaling_factor")
    use_intermediate = topk != 1 or routed_scaling_factor not in (None, 1.0)
    if inplace:
        out = hidden_states
    else:
        # Allocated as upstream does, so a following symmetric all-reduce still applies.
        with fm.use_symmetric_memory(
            fm.get_parallel().tp_group, disabled=not fm.is_allocation_symmetric()
        ):
            out = torch.empty_like(hidden_states)
    expert_out = torch.empty((num_tokens, topk, w2.shape[1]), device=device, dtype=dtype)
    gemv(
        act,
        w2,
        None,
        expert_out if use_intermediate else out.unsqueeze(0),
        None,
        w2_scale,
        None,
        topk_weights,
        topk_ids,
        None,
        None,
        None,
        True,
        1,
        {},
        block_shape=block_shape,
        use_int4_w4a16=True,
    )
    return fm.moe_combine_topk(
        intermediate_cache3=expert_out,
        out_hidden_states=out,
        routed_scaling_factor=routed_scaling_factor,
        no_combine=False,
        use_fused_moe_sum_all_reduce=False,
        out_slice=None,
        _use_intermediate=use_intermediate,
    )


def fused_experts_impl(orig, *args, **kwargs):
    out = _fast_path(orig, args, kwargs)
    return orig(*args, **kwargs) if out is None else out


def fused_moe_kernel_sequence(orig, *args, **kwargs):
    out = _fast_path(orig, args, kwargs)
    return orig(*args, **kwargs) if out is None else out


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_FM}.fused_experts_impl", fused_experts_impl),
        Hook(f"{_FM}._fused_moe_kernel_sequence", fused_moe_kernel_sequence),
    )

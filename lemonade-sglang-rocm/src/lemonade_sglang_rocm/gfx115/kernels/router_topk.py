"""Decode-size MoE routing for Qwen-style fused shared experts on gfx115x (RDNA3.5).

Softmax top-k with renormalization and the fused shared-expert slot (its
sigmoid gate GEMV included) in one launch after the router GEMV, in place of
topk_softmax followed by fused_append_shared_experts_with_weights. Writes the
same [M, top_k + 1] int32 ids / fp32 weights; ties take the lower expert like
topk_softmax.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import use_gfx115_kernels

ROUTER_TOPK_GFX115_MAX_ROWS = 64


@triton.jit
def _router_topk_kernel(
    logits_ptr,
    x_ptr,
    ws_ptr,
    ids_ptr,
    wts_ptr,
    stride_l,
    stride_x,
    scale,
    shared_id,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    SLOTS: tl.constexpr,
    RENORM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E)
    p = tl.load(logits_ptr + row * stride_l + e).to(tl.float32)
    p = tl.exp(p - tl.max(p, axis=0))
    p = p * (1.0 / tl.sum(p, axis=0))
    s = tl.arange(0, SLOTS)
    wts = tl.zeros((SLOTS,), dtype=tl.float32)
    ids = tl.zeros((SLOTS,), dtype=tl.int32)
    total = 0.0
    for i in tl.static_range(TOPK):
        v = tl.max(p, axis=0)
        idx = tl.min(tl.where(p == v, e, E), axis=0)
        wts = tl.where(s == i, v, wts)
        ids = tl.where(s == i, idx, ids)
        total += v
        p = tl.where(e == idx, -10000.0, p)
    if RENORM:
        wts = wts * (1.0 / total)
    h = tl.arange(0, HIDDEN)
    xv = tl.load(x_ptr + row * stride_x + h).to(tl.float32)
    wv = tl.load(ws_ptr + h).to(tl.float32)
    shared = tl.sigmoid(tl.sum(xv * wv, axis=0)) * scale
    wts = tl.where(s == TOPK, shared, wts)
    ids = tl.where(s == TOPK, shared_id, ids)
    mask = s <= TOPK
    tl.store(ids_ptr + row * (TOPK + 1) + s, ids, mask=mask)
    tl.store(wts_ptr + row * (TOPK + 1) + s, wts, mask=mask)


def router_topk_gfx115_supported(
    router_logits: torch.Tensor, hidden_states: torch.Tensor, shared_gate_weight: torch.Tensor
) -> bool:
    if not (router_logits.is_cuda and router_logits.dim() == 2 and hidden_states.dim() == 2):
        return False
    m, e = router_logits.shape
    hidden = hidden_states.shape[1]
    return (
        0 < m <= ROUTER_TOPK_GFX115_MAX_ROWS
        and hidden_states.shape[0] == m
        and e & (e - 1) == 0
        and hidden & (hidden - 1) == 0
        and router_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and router_logits.stride(1) == 1
        and hidden_states.stride(1) == 1
        and shared_gate_weight.numel() == hidden
        and shared_gate_weight.is_contiguous()
        and use_gfx115_kernels()
    )


def router_topk_gfx115(
    router_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    shared_gate_weight: torch.Tensor,
    top_k: int,
    renormalize: bool,
    scale: float,
    shared_id: int,
):
    """(topk_weights, topk_ids): ``top_k`` softmax experts, then ``shared_id``
    weighted ``sigmoid(hidden_states @ shared_gate_weight) * scale``."""
    m, e = router_logits.shape
    ids = torch.empty((m, top_k + 1), dtype=torch.int32, device=router_logits.device)
    wts = torch.empty((m, top_k + 1), dtype=torch.float32, device=router_logits.device)
    _router_topk_kernel[(m,)](
        router_logits,
        hidden_states,
        shared_gate_weight,
        ids,
        wts,
        router_logits.stride(0),
        hidden_states.stride(0),
        scale,
        shared_id,
        E=e,
        TOPK=top_k,
        HIDDEN=hidden_states.shape[1],
        SLOTS=triton.next_power_of_2(top_k + 1),
        RENORM=renormalize,
        num_warps=8,
    )
    return wts, ids

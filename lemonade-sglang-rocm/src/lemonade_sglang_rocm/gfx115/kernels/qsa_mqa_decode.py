"""Paged QSA decode scoring in Triton for gfx115x, where TileLang is unavailable.

Upstream's fallback, ``torch_qsa_mqa_decode``, gathers and upcasts keys for the whole
page-table width of every row (the CUDA-graph width, whatever the context); this kernel
reads keys only up to each row's length, in fp32 like the reference.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.qsa.mqa import _validate_decode_inputs


@triton.jit
def _triton_qsa_mqa_decode_kernel(
    q_ptr,
    k_ptr,
    page_table_ptr,
    lengths_ptr,
    logits_ptr,
    n_cols,
    q_stride,
    page_table_stride,
    k_page_stride,
    k_token_stride,
    inv_scale,
    MIN_SCORED: tl.constexpr,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    length = tl.load(lengths_ptr + row)
    if (n0 >= length) | (length <= MIN_SCORED):
        return
    n = n0 + tl.arange(0, BLOCK_N)
    mask = (n < length) & (n < n_cols)
    page = tl.load(page_table_ptr + row * page_table_stride + n // PAGE, mask=mask, other=0)
    dims = tl.arange(0, DIM)
    keys = tl.load(
        k_ptr
        + page.to(tl.int64)[:, None] * k_page_stride
        + (n % PAGE)[:, None] * k_token_stride
        + dims[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h in tl.static_range(HEADS):
        qh = tl.load(q_ptr + row * q_stride + h * DIM + dims).to(tl.float32)
        acc += tl.maximum(tl.sum(keys * qh[None, :], axis=1), 0.0)
    tl.store(logits_ptr + row * n_cols + n, acc * inv_scale, mask=mask)


def triton_qsa_mqa_decode_applies(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    from sglang.srt.utils import use_gfx115_kernels

    return (
        q.is_cuda
        and use_gfx115_kernels()
        and q.ndim == 3
        and k_cache.ndim == 4
        and k_cache.shape[2] == 1
        and q.stride(2) == 1
        and q.stride(1) == q.shape[2]
        and k_cache.stride(3) == 1
        and q.shape[2] == k_cache.shape[3]
        and q.shape[2] & (q.shape[2] - 1) == 0
    )


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """``torch_qsa_mqa_decode`` reading keys only up to each row's length. With
    ``min_scored_len`` > 0 it keeps the TileLang kernel's contract: rows of at most that
    length are not scored and logits past a row's length are left unset."""
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    rows, heads, dim = q.shape
    page_size = int(k_cache.shape[1])
    n_cols = min(int(max_model_len), page_table.shape[1] * page_size)
    if min_scored_len > 0:
        logits = torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    else:
        logits = torch.full(
            (rows, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
        )
    if rows == 0 or n_cols == 0:
        return logits
    block_n = 64
    _triton_qsa_mqa_decode_kernel[(rows, triton.cdiv(n_cols, block_n))](
        q,
        k_cache,
        page_table,
        context_lens,
        logits,
        n_cols,
        q.stride(0),
        page_table.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        1.0 / (score_scale or math.sqrt(dim)),
        MIN_SCORED=int(min_scored_len),
        PAGE=page_size,
        HEADS=heads,
        DIM=dim,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return logits

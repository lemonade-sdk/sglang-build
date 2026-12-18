"""Decode-size BF16/FP16 GEMV for unquantized projections on gfx115x (RDNA3.5).

At 1-4 rows hipBLASLt runs these GEMMs as 16x16 tiles. Two output rows per
program, each streaming up to 2048 of K in one step, keep more loads in flight.
At 3 rows, weights rotated past the 32 MB MALL and row-padded like the model's,
for K = 2048: 3.1 / 8.8 / 16.4 / 41.9 / 151 us at N = 64 / 256 / 640 / 2048 / 8192
against 7.8 / 10.9 / 17.9 / 48.3 / 164 us for hipBLASLt (unpadded N = 2048: 53 us).
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import use_gfx115_kernels

BF16_GEMV_GFX115_MAX_ROWS = 4
_BLOCK_N, _MAX_BLOCK_K, _MIN_BLOCK_K, _NUM_WARPS = 2, 2048, 256, 4


def _block_k(k: int) -> int:
    """The widest power-of-two step up to 2048 that divides K, or 0."""
    block = _MAX_BLOCK_K
    while block >= _MIN_BLOCK_K:
        if k % block == 0:
            return block
        block //= 2
    return 0


@triton.jit
def _bf16_gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    stride_xm,
    stride_wn,
    stride_ym,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < M
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + k[None, :]).to(tl.float32)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k[None, :], mask=mask_m[:, None], other=0.0
        ).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    # Triton on AMD truncates fp32 -> bf16 unless asked to round to nearest even.
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=mask_m[:, None],
    )


def bf16_gemv_gfx115_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not (x.is_cuda and x.dim() == 2 and weight.dim() == 2):
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        0 < m <= BF16_GEMV_GFX115_MAX_ROWS
        and n % _BLOCK_N == 0
        and _block_k(k) > 0
        and weight.shape[1] == k
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == x.dtype
        and x.stride(1) == 1
        and weight.stride(1) == 1
        and use_gfx115_kernels()
    )


def bf16_gemv_gfx115(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _bf16_gemv_kernel[(n // _BLOCK_N,)](
        x,
        weight,
        y,
        m,
        x.stride(0),
        weight.stride(0),
        y.stride(0),
        K=k,
        ROWS=triton.next_power_of_2(m),
        BLOCK_N=_BLOCK_N,
        BLOCK_K=_block_k(k),
        num_warps=_NUM_WARPS,
    )
    return y

"""Decode-size int4 W4A16 MoE expert GEMMs on gfx115x (RDNA3.5).

Reads the CompressedTensorsWNA16TritonMoE weight layout [E, N, K // 2] uint8 (two
int4 codes per byte along K, low nibble first, zero point 8) and [E, N, K // group]
scales. Viewed as int32 that is [E, N, K // 8] with code i of a word at bits
[4 i, 4 i + 4), so every (token, expert) pair streams its expert rows like a dense
GEMV. No moe_align sorting is read, and no row is padded to a WMMA tile.

On gfx1151 the fused_moe_kernel_gptq_awq Triton GEMM stays near 75 GB/s for
decode batches even with tuned configs (16-row padded tl.dot tiles); this reaches
180-250 GB/s on the Qwen4-35B-A3B expert shapes.

Past a few verify tokens the pairs outnumber the distinct experts and the int4
unpacking, redone for every pair, bounds the kernel. Two codes of a word become an
exact FP16 pair with one mask, one OR and one v_pk_add_f16, and v_dot2_f32_f16
multiplies that pair with two FP16 activations (BF16 converts exactly up to the
FP16 range; the clamp only touches values past it) and accumulates in FP32. With
4 streams x 3 verify tokens (108 pairs, ~58 experts) gate/up + down took 324 + 166
us against 425 + 192 us from FP32 FMAs, and 95 + 48 against 117 + 50 at 3 tokens.

At decode sizes every extra launch costs about 2 us on gfx1151, as much as the
small kernel it runs, so the gate/up GEMV can apply silu(gate) * up itself. It
rounds where silu_and_mul rounds (BF16 gate and up, BF16 silu, BF16 product).
Summing a token's expert rows inside the down GEMV was slower: one program per
token walking its experts keeps too few loads in flight.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import use_gfx115_kernels

MOE_GEMV_GFX115_MAX_TOKENS = 16


_FP16_MAX = tl.constexpr(65504.0)
# -1032 twice as FP16: 1024 + code - 1032 is the signed code (zero point 8).
_NEG_1032_F16X2 = tl.constexpr(0xE408E408 - 2**32)


@triton.jit
def _f16x2(lo, hi):
    lo = tl.minimum(tl.maximum(lo.to(tl.float32), -_FP16_MAX), _FP16_MAX).to(tl.float16)
    hi = tl.minimum(tl.maximum(hi.to(tl.float32), -_FP16_MAX), _FP16_MAX).to(tl.float16)
    lo = lo.to(tl.uint16, bitcast=True).to(tl.uint32)
    hi = hi.to(tl.uint16, bitcast=True).to(tl.uint32)
    return (lo | (hi << 16)).to(tl.int32, bitcast=True)


@triton.jit
def _pk_add_f16(a, b):
    return tl.inline_asm_elementwise(
        "v_pk_add_f16 $0, $1, $2", "=v,v,v", [a, b], dtype=tl.int32, is_pure=True, pack=1
    )


@triton.jit
def _dot2_f32_f16(a, b, c):
    return tl.inline_asm_elementwise(
        "v_dot2_f32_f16 $0, $1, $2, $3",
        "=v,v,v,v",
        [a, b, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _int4_rows_dot(
    a_base,
    w_base,
    s_base,
    offs_n,
    mask_n,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    PACK: tl.constexpr = 8
    WORDS: tl.constexpr = K // PACK
    GROUPS: tl.constexpr = K // GROUP
    BW: tl.constexpr = BLOCK_K // PACK
    WPG: tl.constexpr = GROUP // PACK
    offs_w = tl.arange(0, BW)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    neg = tl.full((BLOCK_N, BW), _NEG_1032_F16X2, tl.int32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        wcol = k0 // PACK + offs_w
        w = tl.load(w_base + offs_n[:, None] * WORDS + wcol[None, :], mask=mask_n[:, None], other=0)
        s = tl.load(
            s_base + offs_n[:, None] * GROUPS + (wcol // WPG)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        part = tl.zeros((BLOCK_N, BW), dtype=tl.float32)
        for i in tl.static_range(PACK // 2):
            # Codes i and i + 4 of each word as the FP16 pair (1024 + code).
            q = _pk_add_f16(((w >> (i * 4)) & 0x000F000F) | 0x64006400, neg)
            x = _f16x2(
                tl.load(a_base + k0 + offs_w * PACK + i),
                tl.load(a_base + k0 + offs_w * PACK + i + PACK // 2),
            )
            part = _dot2_f32_f16(q, tl.broadcast_to(x[None, :], (BLOCK_N, BW)), part)
        acc += tl.sum(part * s, axis=1)
    return acc


@triton.jit
def _round(x, dtype: tl.constexpr):
    # Triton on AMD truncates fp32 -> bf16 unless asked to round to nearest even.
    return x.to(dtype, fp_downcast_rounding="rtne")


@triton.jit
def _moe_wna16_gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    N,
    stride_am,
    stride_we,
    stride_se,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    SILU_MUL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pair ``p`` writes row ``p`` of ``c``: its expert's N rows, or with SILU_MUL
    silu(rows [0, N)) * rows [N, 2 N) of the [2 N, K] gate/up weight."""
    pair = tl.program_id(0)
    expert = tl.load(topk_ids_ptr + pair).to(tl.int64)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    w_base = w_ptr + expert * stride_we
    s_base = s_ptr + expert * stride_se
    a_base = a_ptr + (pair // TOP_K) * stride_am
    acc = _int4_rows_dot(a_base, w_base, s_base, offs_n, mask_n, K, GROUP, BLOCK_N, BLOCK_K)
    if SILU_MUL:
        up = _int4_rows_dot(a_base, w_base, s_base, offs_n + N, mask_n, K, GROUP, BLOCK_N, BLOCK_K)
        # silu_and_mul rounds silu(gate) to the activation dtype before the product.
        gate = _round(acc, c_ptr.dtype.element_ty).to(tl.float32)
        up = _round(up, c_ptr.dtype.element_ty).to(tl.float32)
        silu = _round(gate / (1.0 + tl.exp(-gate)), c_ptr.dtype.element_ty).to(tl.float32)
        acc = silu * up
    if MUL_ROUTED_WEIGHT:
        acc = acc * tl.load(topk_weights_ptr + pair).to(tl.float32)
    tl.store(c_ptr + pair * N + offs_n, _round(acc, c_ptr.dtype.element_ty), mask=mask_n)


def _launch_config(k: int):
    # (BLOCK_N, BLOCK_K, num_warps), measured on gfx1151 under decode load with expert
    # weights rotated past the 32 MB MALL: gate_up K=2048 N=1024, down K=512 N=2048.
    if k >= 1024:
        return (4, 1024 if k % 1024 == 0 else 512, 2)
    return (16, 256, 2)


def _silu_mul_launch_config(k: int):
    # BLOCK_N gate rows plus BLOCK_N up rows per program. With 3 / 4 verify tokens
    # sharing half their experts, gate/up + silu + down + moe_sum took 205 / 243 us
    # against 210-220 / 280 us with a separate silu_and_mul (expert weights past the
    # MALL).
    return (4, 1024 if k % 1024 == 0 else 512, 2)


def moe_wna16_gemv_gfx115_supported(
    num_tokens: int,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    group_size: int,
) -> bool:
    if not (use_gfx115_kernels() and 0 < num_tokens <= MOE_GEMV_GFX115_MAX_TOKENS):
        return False
    if w1_scale is None or w2_scale is None or group_size not in (32, 64, 128):
        return False
    gate_up = (_launch_config, _silu_mul_launch_config)
    for w, s, configs in ((w1, w1_scale, gate_up), (w2, w2_scale, (_launch_config,))):
        if w.dtype != torch.uint8 or w.dim() != 3 or not w.is_contiguous():
            return False
        e, n, half_k = w.shape
        k = half_k * 2
        for block_k in {cfg(k)[1] for cfg in configs}:
            if k % block_k or block_k % group_size:
                return False
        if half_k % 4:
            return False
        if s.shape != (e, n, k // group_size) or not s.is_contiguous():
            return False
    return True


def invoke_moe_wna16_gemv_gfx115(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: Optional[torch.Tensor],
    C: torch.Tensor,
    A_scale: Optional[torch.Tensor],
    B_scale: torch.Tensor,
    B_zp: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict,
    *,
    block_shape: Optional[list] = None,
    gfx115_silu_mul: bool = False,
    **kwargs,
) -> None:
    """Drop-in for ``invoke_fused_moe_kernel`` on the calls that
    ``moe_wna16_gemv_gfx115_supported`` admits: pair ``p`` of ``topk_ids`` reads
    activation row ``p // top_k`` and writes row ``p`` of ``C``, unsorted, as the
    Triton GEMM does without TMA. The alignment tensors are not needed.

    ``gfx115_silu_mul``: ``B`` is the [E, 2 N, K] gate/up weight and row ``p`` of the
    [pairs, N] ``C`` gets silu(gate) * up, as silu_and_mul would.
    """
    assert bias is None and A_scale is None and B_zp is None
    assert kwargs.get("use_int4_w4a16") and block_shape is not None and block_shape[0] == 0
    for flag in (
        "c_sorted",
        "a_use_tma",
        "b_use_tma",
        "filter_expert",
        "fuse_sum_all_reduce",
        "fuse_swiglu",
        "fuse_add_to_output",
        "mask_output",
        "lora_preserve_base",
    ):
        assert not kwargs.get(flag), flag
    _, n, half_k = B.shape
    k = half_k * 2
    w32 = B.view(torch.int32)
    if gfx115_silu_mul:
        assert n % 2 == 0 and not mul_routed_weight
        n //= 2
        block_n, block_k, num_warps = _silu_mul_launch_config(k)
    else:
        block_n, block_k, num_warps = _launch_config(k)
    _moe_wna16_gemv_kernel[(topk_ids.numel(), triton.cdiv(n, block_n))](
        A,
        w32,
        B_scale,
        C,
        topk_ids,
        topk_weights,
        n,
        A.stride(0),
        w32.stride(0),
        B_scale.stride(0),
        K=k,
        GROUP=block_shape[1],
        TOP_K=top_k,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        SILU_MUL=gfx115_silu_mul,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )

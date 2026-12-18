# SPDX-License-Identifier: Apache-2.0
"""W4A16 GEMM for a few activation rows (``M <= 16``: decode and speculative verify) on
gfx115x (RDNA3.5) WMMA, in Gluon.

Weights use the HIP skinny int4 layout of ``w4a16_skinny_gemm``: ``w[n, k // 8]``
int32 with eight codes per word, zero point 8, lane ``j`` at bit ``(j // 2) * 4 +
(j % 2) * 16``; ``s[n, k // g]`` bf16 scales, groups of ``g`` in (32, 64, 128) along K, symmetric.

The product is computed transposed, ``out.T[N, 16] = W[N, K] @ x.T[K, 16]``, with the
weights as the WMMA A operand. An RDNA3 A operand gives lane ``l`` the 16 consecutive K
values of row ``l % 16``, i.e. two consecutive words of one weight row, so each lane loads
its operand straight from global memory. ``((word >> 4 i) & 0x000F000F) | 0x43004300`` is
two exact bf16 ``128 + q`` already packed as the operand register wants them; per group
``acc += s[n] * (x . (128 + q) - 136 * sum(x))`` in fp32. The kernel walks K in blocks of
128; a smaller quantization group splits a block's eight K slices into independent WMMA
chains, one per group, each scaled on its own. Activations are staged in LDS,
weights and scales are prefetched ``DEPTH`` groups ahead, no load is masked (rows past M
repeat row M - 1), and the grid is persistent over (row block, K split) items.

On gfx1151 this reads the weights at about 165-190 GB/s for the Qwen3.5/3.8 projections at
M = 8, against 40-70 GB/s for the skinny Triton GEMM.
"""

import functools

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDWMMALayout, rdna3

from sglang.srt.utils import use_gfx115_kernels

GROUP = gl.constexpr(128)
CG = gl.constexpr(4)


@gluon.jit
def _pair(w, I: gl.constexpr):
    """bf16 ``128 + q`` of K ``2 I`` and ``2 I + 1`` of every word, joined on a new axis."""
    p = ((w >> (4 * I)) & 0x000F000F) | 0x43004300
    lo = p.to(gl.int16).to(gl.bfloat16, bitcast=True)
    hi = (p >> 16).to(gl.int16).to(gl.bfloat16, bitcast=True)
    return gl.join(lo, hi)


@gluon.jit
def _a_tile(w, BN: gl.constexpr, A_L: gl.constexpr):
    """A operand ``[BN, 16]`` (bf16 ``128 + q``) from ``[BN, 2]`` consecutive words."""
    v = gl.join(gl.join(_pair(w, 0), _pair(w, 1)), gl.join(_pair(w, 2), _pair(w, 3)))
    # [BN, j, h, i0, i1] -> k = 8 j + 4 i1 + 2 i0 + h
    v = gl.reshape(gl.permute(v, [0, 1, 4, 3, 2]), [BN, 16])
    return gl.convert_layout(v, A_L, assert_trivial=True)


@gluon.jit
def _step(
    w,
    x_g,
    T: gl.constexpr,
    part,
    BN: gl.constexpr,
    A_L: gl.constexpr,
    B_L: gl.constexpr,
):
    """K slice ``T`` of a group: ``part += (128 + q) . x``."""
    b = x_g.slice(16 * T, 16, dim=1).permute([1, 0]).load(B_L)
    return rdna3.wmma(_a_tile(w, BN, A_L), b, part)


@gluon.jit
def _group(
    words,
    sc,
    x_g,
    xs,
    acc,
    BN: gl.constexpr,
    NCH: gl.constexpr,
    W: gl.constexpr,
    A_L: gl.constexpr,
    B_L: gl.constexpr,
):
    """``acc += s * (W_group @ x_group.T)`` for one 128-wide group; ``xs`` is
    ``136 * sum(x_group)`` per activation row. The eight K slices rotate over ``NCH``
    accumulators: dependent WMMAs issue about four times slower than independent ones,
    and other waves do not fill the gap."""
    # [BN, 16] -> eight [BN, 2] K slices (t = 4 t2 + 2 t1 + t0), all in registers
    w4 = gl.permute(gl.reshape(words, [BN, 2, 2, 2, 2]), [0, 4, 3, 2, 1])
    h0, h1 = gl.split(w4)
    q0, q1 = gl.split(h0)
    q2, q3 = gl.split(h1)
    s0, s1 = gl.split(q0)
    s2, s3 = gl.split(q1)
    s4, s5 = gl.split(q2)
    s6, s7 = gl.split(q3)
    p0 = gl.zeros([BN, 16], gl.float32, layout=W)
    p1 = gl.zeros([BN, 16], gl.float32, layout=W)
    p0 = _step(s0, x_g, 0, p0, BN, A_L, B_L)
    p1 = _step(s1, x_g, 1, p1, BN, A_L, B_L)
    if NCH == 4:
        p2 = gl.zeros([BN, 16], gl.float32, layout=W)
        p3 = gl.zeros([BN, 16], gl.float32, layout=W)
        p2 = _step(s2, x_g, 2, p2, BN, A_L, B_L)
        p3 = _step(s3, x_g, 3, p3, BN, A_L, B_L)
        p0 = _step(s4, x_g, 4, p0, BN, A_L, B_L)
        p1 = _step(s5, x_g, 5, p1, BN, A_L, B_L)
        p2 = _step(s6, x_g, 6, p2, BN, A_L, B_L)
        p3 = _step(s7, x_g, 7, p3, BN, A_L, B_L)
        part = (p0 + p1) + (p2 + p3)
    else:
        p0 = _step(s2, x_g, 2, p0, BN, A_L, B_L)
        p1 = _step(s3, x_g, 3, p1, BN, A_L, B_L)
        p0 = _step(s4, x_g, 4, p0, BN, A_L, B_L)
        p1 = _step(s5, x_g, 5, p1, BN, A_L, B_L)
        p0 = _step(s6, x_g, 6, p0, BN, A_L, B_L)
        p1 = _step(s7, x_g, 7, p1, BN, A_L, B_L)
        part = p0 + p1
    return acc + sc[:, None] * (part - xs[None, :])


@gluon.jit
def _group_sub(
    words,
    s,
    x_g,
    xs_g,
    J: gl.constexpr,
    acc,
    BN: gl.constexpr,
    QG: gl.constexpr,
    W: gl.constexpr,
    A_L: gl.constexpr,
    B_L: gl.constexpr,
):
    """``_group`` for quantization groups of ``QG`` < 128 inside 128-wide block ``J`` of
    the chunk: one WMMA chain per group (two slices each for 32, four for 64), so the
    chains stay independent without extra accumulators. ``s`` holds the block's bf16
    scales, group ``i`` in bits ``[16 i, 16 i + 16)`` (int64 for 32, int32 for 64)."""
    w4 = gl.permute(gl.reshape(words, [BN, 2, 2, 2, 2]), [0, 4, 3, 2, 1])
    h0, h1 = gl.split(w4)
    q0, q1 = gl.split(h0)
    q2, q3 = gl.split(h1)
    t0, t1 = gl.split(q0)
    t2, t3 = gl.split(q1)
    t4, t5 = gl.split(q2)
    t6, t7 = gl.split(q3)
    zero = gl.zeros([BN, 16], gl.float32, layout=W)
    XSL: gl.constexpr = gl.SliceLayout(0, W)
    if QG == 32:
        p0 = _step(t0, x_g, 0, zero, BN, A_L, B_L)
        p1 = _step(t2, x_g, 2, zero, BN, A_L, B_L)
        p2 = _step(t4, x_g, 4, zero, BN, A_L, B_L)
        p3 = _step(t6, x_g, 6, zero, BN, A_L, B_L)
        p0 = _step(t1, x_g, 1, p0, BN, A_L, B_L)
        p1 = _step(t3, x_g, 3, p1, BN, A_L, B_L)
        p2 = _step(t5, x_g, 5, p2, BN, A_L, B_L)
        p3 = _step(t7, x_g, 7, p3, BN, A_L, B_L)
        lo = s.to(gl.int32)
        hi = (s >> 32).to(gl.int32)
        c0 = (lo << 16).to(gl.float32, bitcast=True)
        c1 = (lo & -65536).to(gl.float32, bitcast=True)
        c2 = (hi << 16).to(gl.float32, bitcast=True)
        c3 = (hi & -65536).to(gl.float32, bitcast=True)
        x0 = xs_g.slice(16 * J, 16).load(XSL)
        x1 = xs_g.slice(16 * (CG + J), 16).load(XSL)
        x2 = xs_g.slice(16 * (2 * CG + J), 16).load(XSL)
        x3 = xs_g.slice(16 * (3 * CG + J), 16).load(XSL)
        acc = acc + c0[:, None] * (p0 - x0[None, :])
        acc = acc + c1[:, None] * (p1 - x1[None, :])
        acc = acc + c2[:, None] * (p2 - x2[None, :])
        acc = acc + c3[:, None] * (p3 - x3[None, :])
    else:
        p0 = _step(t0, x_g, 0, zero, BN, A_L, B_L)
        p1 = _step(t4, x_g, 4, zero, BN, A_L, B_L)
        p0 = _step(t1, x_g, 1, p0, BN, A_L, B_L)
        p1 = _step(t5, x_g, 5, p1, BN, A_L, B_L)
        p0 = _step(t2, x_g, 2, p0, BN, A_L, B_L)
        p1 = _step(t6, x_g, 6, p1, BN, A_L, B_L)
        p0 = _step(t3, x_g, 3, p0, BN, A_L, B_L)
        p1 = _step(t7, x_g, 7, p1, BN, A_L, B_L)
        c0 = (s << 16).to(gl.float32, bitcast=True)
        c1 = (s & -65536).to(gl.float32, bitcast=True)
        x0 = xs_g.slice(16 * J, 16).load(XSL)
        x1 = xs_g.slice(16 * (CG + J), 16).load(XSL)
        acc = acc + c0[:, None] * (p0 - x0[None, :])
        acc = acc + c1[:, None] * (p1 - x1[None, :])
    return acc


@gluon.jit
def _fence(v):
    """``v`` through an empty side-effecting asm: memory operations cannot move across it,
    and whatever consumes the result cannot move above it."""
    return gl.inline_asm_elementwise("", "=v,0", [v], dtype=v.dtype, is_pure=False, pack=1)


@gluon.jit
def _one(
    w,
    s,
    x_g,
    xs_g,
    J: gl.constexpr,
    gn,
    w_ptrs,
    s_ptrs,
    acc,
    BN: gl.constexpr,
    NCH: gl.constexpr,
    QG: gl.constexpr,
    W: gl.constexpr,
    A_L: gl.constexpr,
    B_L: gl.constexpr,
):
    """Group ``J`` of the chunk from registers, then the load of group ``gn`` into the
    registers it just freed. ``s`` is the int32 word holding the bf16 scales of groups
    ``2 i`` (low half) and ``2 i + 1``: 16-bit loads get packed into register halves, and
    the packing move waits for the load (and so for the whole prefetch)."""
    w = _fence(w)
    s = _fence(s)
    if QG == 128:
        if J % 2 == 0:
            sc = (s << 16).to(gl.float32, bitcast=True)
        else:
            sc = (s & -65536).to(gl.float32, bitcast=True)
        xs = xs_g.slice(16 * J, 16).load(gl.SliceLayout(0, W))
        acc = _group(w, sc, x_g.slice(16 * J, 16, dim=0), xs, acc, BN, NCH, W, A_L, B_L)
        si = gn // 2
    else:
        acc = _group_sub(w, s, x_g.slice(16 * J, 16, dim=0), xs_g, J, acc, BN, QG, W, A_L, B_L)
        si = gn
    return gl.load(w_ptrs + gn * 16), gl.load(s_ptrs + si), acc


@gluon.jit
def _quad(
    w0,
    w1,
    w2,
    w3,
    s0,
    s1,
    s2,
    s3,
    x_g,
    xs_g,
    c,
    g1,
    w_ptrs,
    s_ptrs,
    acc,
    BN: gl.constexpr,
    NCH: gl.constexpr,
    DEPTH: gl.constexpr,
    QG: gl.constexpr,
    W: gl.constexpr,
    A_L: gl.constexpr,
    B_L: gl.constexpr,
):
    """Groups ``c .. c + 3``, each followed by the load of the group ``DEPTH`` ahead into
    the registers it freed (the tail reloads the last group). ``DEPTH == 2`` uses only
    ``w0, w1`` (and ``s0, s1``)."""
    if DEPTH == 4:
        w0, s0, acc = _one(
            w0,
            s0,
            x_g,
            xs_g,
            0,
            gl.minimum(c + 4, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w1, s1, acc = _one(
            w1,
            s1,
            x_g,
            xs_g,
            1,
            gl.minimum(c + 5, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w2, s2, acc = _one(
            w2,
            s2,
            x_g,
            xs_g,
            2,
            gl.minimum(c + 6, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w3, s3, acc = _one(
            w3,
            s3,
            x_g,
            xs_g,
            3,
            gl.minimum(c + 7, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
    else:
        w0, s0, acc = _one(
            w0,
            s0,
            x_g,
            xs_g,
            0,
            gl.minimum(c + 2, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w1, s1, acc = _one(
            w1,
            s1,
            x_g,
            xs_g,
            1,
            gl.minimum(c + 3, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w0, s0, acc = _one(
            w0,
            s0,
            x_g,
            xs_g,
            2,
            gl.minimum(c + 4, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
        w1, s1, acc = _one(
            w1,
            s1,
            x_g,
            xs_g,
            3,
            gl.minimum(c + 5, g1 - 1),
            w_ptrs,
            s_ptrs,
            acc,
            BN,
            NCH,
            QG,
            W,
            A_L,
            B_L,
        )
    return w0, w1, w2, w3, s0, s1, s2, s3, acc


@gluon.jit
def _stage(x, x_sm, xs_sm, QG: gl.constexpr, XL: gl.constexpr, XS: gl.constexpr):
    """Store an activation chunk and ``136 * sum`` of each of its group rows; for
    ``QG < 128`` the sums of quantization group ``i`` of every block follow at
    ``i * CG * 16``."""
    x_sm.store(x)
    if QG == 128:
        xs_sm.store(gl.sum(x.to(gl.float32), axis=1) * XS)
    else:
        xf = x.to(gl.float32)
        sub = (gl.arange(0, GROUP, layout=gl.SliceLayout(0, XL)) // QG)[None, :]
        for i in gl.static_range(GROUP // QG):
            xs_sm.slice(i * CG * 16, CG * 16).store(
                gl.sum(gl.where(sub == i, xf, 0.0), axis=1) * XS
            )


@gluon.jit
def _gl_w4a16_small_m_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K: gl.constexpr,
    WS: gl.constexpr,
    BN: gl.constexpr,
    SPLIT: gl.constexpr,
    NCH: gl.constexpr,
    DEPTH: gl.constexpr,
    QG: gl.constexpr,
    XS: gl.constexpr,
    W: gl.constexpr,
    WL: gl.constexpr,
    XL: gl.constexpr,
    SMEM: gl.constexpr,
):
    A_L: gl.constexpr = gl.DotOperandLayout(0, W, 16)
    B_L: gl.constexpr = gl.DotOperandLayout(1, W, 16)
    G: gl.constexpr = K // GROUP
    # scale words: bf16 pairs of two blocks (QG 128), or all scales of one block
    if QG == 32:
        s32_ptr = s_ptr.to(gl.pointer_type(gl.int64), bitcast=True)
    else:
        s32_ptr = s_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
    rn = gl.arange(0, BN, layout=gl.SliceLayout(1, WL))
    wk = gl.arange(0, 16, layout=gl.SliceLayout(0, WL))
    sr = gl.arange(0, BN, layout=gl.SliceLayout(1, W))
    om = gl.arange(0, 16, layout=gl.SliceLayout(0, W))
    # activation chunk: CG groups x 16 rows, [CG * 16, 128]. No masks anywhere: a masked
    # load is a branch, and the wait pass then cannot count the loads in flight and
    # drains them all (weight prefetch included); rows past M repeat row M - 1
    xr = gl.arange(0, CG * 16, layout=gl.SliceLayout(1, XL))
    xk = gl.arange(0, GROUP, layout=gl.SliceLayout(0, XL))
    x_ptrs = (
        x_ptr + gl.minimum(xr % 16, M - 1)[:, None] * K + (xr // 16 * GROUP)[:, None] + xk[None, :]
    )
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [2, CG * 16, GROUP], SMEM)
    xs_sm = gl.allocate_shared_memory(
        gl.float32,
        [2, (GROUP // QG) * CG * 16],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )

    # persistent over (row block, K split) items; consecutive items share rows
    for item in range(gl.program_id(0), (N // BN) * SPLIT, gl.num_programs(0)):
        pn = item // SPLIT
        g0 = (item % SPLIT) * (G // SPLIT)
        g1 = g0 + G // SPLIT
        w_ptrs = w_ptr + (pn * BN + rn)[:, None] * WS + wk[None, :]
        sn = pn * BN + sr
        if QG == 128:
            s_ptrs = s32_ptr + sn * (G // 2)
        else:
            s_ptrs = s32_ptr + sn * G

        # LDS hazards (this item's first chunk vs the previous item's reads, each chunk's
        # store vs the other buffer's reads) get their barriers from Triton's membar pass;
        # those wait for LDS only, unlike gl.barrier(), which also drains global loads
        _stage(gl.load(x_ptrs + g0 * GROUP), x_sm.index(0), xs_sm.index(0), QG, XL, XS)
        w0 = gl.load(w_ptrs + g0 * 16)
        w1 = gl.load(w_ptrs + (g0 + 1) * 16)
        if QG == 128:
            s0 = gl.load(s_ptrs + g0 // 2)
            s1 = gl.load(s_ptrs + g0 // 2)
        else:
            s0 = gl.load(s_ptrs + g0)
            s1 = gl.load(s_ptrs + g0 + 1)
        if DEPTH == 4:
            w2 = gl.load(w_ptrs + (g0 + 2) * 16)
            w3 = gl.load(w_ptrs + (g0 + 3) * 16)
            if QG == 128:
                s2 = gl.load(s_ptrs + g0 // 2 + 1)
                s3 = gl.load(s_ptrs + g0 // 2 + 1)
            else:
                s2 = gl.load(s_ptrs + g0 + 2)
                s3 = gl.load(s_ptrs + g0 + 3)
        else:
            w2 = w0
            s2 = s0
            w3 = w1
            s3 = s1
        acc = gl.zeros([BN, 16], gl.float32, layout=W)
        for c in range(g0, g1, CG):
            bi = ((c - g0) // CG) % 2
            # the next chunk's activations go to registers first and to the other LDS
            # buffer after this chunk's math (the last chunk reloads itself)
            x_n = gl.load(x_ptrs + gl.minimum(c + CG, g1 - CG) * GROUP)
            w0, w1, w2, w3, s0, s1, s2, s3, acc = _quad(
                w0,
                w1,
                w2,
                w3,
                s0,
                s1,
                s2,
                s3,
                x_sm.index(bi),
                xs_sm.index(bi),
                c,
                g1,
                w_ptrs,
                s_ptrs,
                acc,
                BN,
                NCH,
                DEPTH,
                QG,
                W,
                A_L,
                B_L,
            )
            _stage(x_n, x_sm.index(1 - bi), xs_sm.index(1 - bi), QG, XL, XS)

        o_ptrs = out_ptr + om[None, :] * N + sn[:, None]
        o_mask = (om < M)[None, :]
        if SPLIT == 1:
            gl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)
        else:
            gl.atomic_add(o_ptrs, acc, mask=o_mask, sem="relaxed")


def _bases(n: int, unit: int):
    out, b = [], unit
    while b < n * unit:
        out.append(b)
        b *= 2
    return out


@functools.lru_cache(maxsize=None)
def layouts(tn: int, num_warps: int):
    """``(W, WL, XL, SMEM)``: accumulator ``[16 * num_warps * tn, 16]`` (warps split the
    weight rows in 16-row tiles, each warp repeats ``tn`` tiles in registers), the word
    tile (lane ``l`` holds all 16 words of a group of row ``l % 16`` per tile), the
    ``[64, 128]`` activation chunk (16 bytes per thread) and its LDS layout: rows padded
    by 16 bytes, so the 16 rows a B-operand load touches land in different banks while
    the addresses stay affine (an XOR swizzle makes every K slice's address a separate
    loop-invariant register, about 70 VGPRs)."""
    bn = 16 * num_warps * tn
    W = AMDWMMALayout(
        1,
        True,
        [[b, 0] for b in _bases(num_warps, 1)],
        [[b, 0] for b in _bases(tn, num_warps)],
        [16, 16, 16],
    )
    WL = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8]] + [[b, 0] for b in _bases(tn, 16 * num_warps)],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 0]],
        warp_bases=[[b, 0] for b in _bases(num_warps, 16)],
        block_bases=[],
        shape=[bn, 16],
    )
    XL = gl.BlockedLayout([1, 8], [2, 16], [num_warps, 1], [1, 0])
    SMEM = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [64, 128], [1, 0])
    return W, WL, XL, SMEM


def _pick_config_subgroup(n: int, k: int):
    """``pick_config`` for quantization groups below 128 (one WMMA chain per group, so
    ``nch`` is unused), graph-timed on gfx1151 at M = 1, 3, 4 and 12 with padded rows
    (``pad_rows``) on the Qwen4-35B-A3B group-32 projections. Split-K 1 throughout: at
    these sizes it was never slower than 2, and it keeps the output deterministic."""
    if k <= 512:  # shared expert down
        return 1, 8, 1, 2, 2, 2
    if n <= 1024:  # shared expert gate_up
        return 1, 4, 1, 1, 2, 2
    if n <= 4096:  # out_proj, o_proj
        return 1, 4, 1, 4, 2, 2
    return 1, 4, 1, 2, 2, 2  # in_proj_qkvz, qkv_proj


def pick_config(n: int, k: int, group: int = 128):
    """``(tn, num_warps, split, programs per CU, accumulator chains, prefetch depth)`` by
    shape, from graph-timed sweeps on gfx1151 at M = 8 (distinct weights per call). Split-K 1
    where it wins: it saves the zero-fill and cast launches around the fp32 atomics, which
    matter between the ~300 dependent GEMMs of a verify step. Shapes where split 1 measured
    slower (the 6144 x 5120 drafter qkv, the 248320 x 5120 candidate head) keep split 2.
    ``tn = 2`` and ``nch = 4`` spill; three 8-warp programs (35 KB LDS each) fill a WGP's
    128 KB. Split-K stays at most 2: two fp32 atomic adds onto zero give the same sum in
    either order, so results stay deterministic."""
    if group < 128:
        return _pick_config_subgroup(n, k)
    splits_k_by_4 = (k // 128) % 4 == 0
    if k >= 16384:  # down
        return 1, 8, 1, 2, 2, 4
    if 32768 <= n < 65536 and n % 256 == 0 and splits_k_by_4:  # gate_up
        return 1, 16, 1, 1, 1, 4
    if 14336 <= n < 32768 and splits_k_by_4:  # in_proj_qkvz, qkv_proj
        return 1, 8, 1, 4, 1, 4
    if n <= 8192 and k >= 6144 and n % 256 == 0 and splits_k_by_4:  # out_proj, o_proj
        return 1, 16, 1, 2, 1, 2
    if n >= 14336 and (k // 128) % 8 == 0:
        return 1, 8, 2, 2, 2, 4
    if n <= 8192 and (k // 128) % 8 == 0:
        return 1, 8, 2, 3, 2, 4
    return 1, 8, 1, 2, 2, 4


def supports(n: int, k: int, group: int = 128) -> bool:
    """Whether ``w4a16_gemm_small_m`` takes an ``[n, k]`` weight with its default config."""
    tn, num_warps, split, _, _, _ = pick_config(n, k, group)
    return k % 128 == 0 and n % (16 * num_warps * tn) == 0 and (k // 128) % (4 * split) == 0


@functools.cache
def _cu_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


GROUP_SIZE = 128
GROUP_SIZES = (32, 64, 128)


def covered(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> bool:
    """Whether ``w4a16_small_m_gemm`` takes these operands (gfx115x, 2D bf16 ``x`` with at
    most 16 rows, contiguous, a shape its config table supports)."""
    if not (use_gfx115_kernels() and x.dim() == 2 and 0 < x.shape[0] <= 16):
        return False
    n, k8 = w.shape
    k = x.shape[1]
    return (
        x.dtype == torch.bfloat16
        and w.dtype == torch.int32
        and s.dtype == torch.bfloat16
        and k8 * 8 == k
        and s.dim() == 2
        and s.shape[0] == n
        and s.shape[1] > 0
        and k % s.shape[1] == 0
        and k // s.shape[1] in GROUP_SIZES
        and x.is_contiguous()
        and w.stride(1) == 1
        and s.is_contiguous()
        and s.data_ptr() % 8 == 0
        and supports(n, k, k // s.shape[1])
    )


def w4a16_small_m_gemm(
    x,
    w,
    s,
    tn=None,
    num_warps=None,
    split=None,
    per_cu=None,
    nch=None,
    depth=None,
    xs=136.0,
):
    """``x @ dequant(w).T`` (bf16) for ``M <= 16`` rows; see ``covered``. The keyword
    arguments override the tuned config (for benchmarking)."""
    m, k = x.shape
    n = w.shape[0]
    qg = k // s.shape[1]
    d_tn, d_nw, d_split, d_per_cu, d_nch, d_depth = pick_config(n, k, qg)
    tn, num_warps = tn or d_tn, num_warps or d_nw
    split, per_cu, nch, depth = (
        split or d_split,
        per_cu or d_per_cu,
        nch or d_nch,
        depth or d_depth,
    )
    bn = 16 * num_warps * tn
    assert m <= 16 and n % bn == 0 and (k // GROUP_SIZE) % (4 * split) == 0, (
        m,
        n,
        k,
        bn,
        split,
    )
    W, WL, XL, SMEM = layouts(tn, num_warps)
    if split == 1:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    else:
        out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    programs = min(n // bn * split, per_cu * _cu_count(x.device.index or 0))
    _gl_w4a16_small_m_kernel[(programs,)](
        x,
        w,
        s,
        out,
        m,
        n,
        k,
        w.stride(0),
        BN=bn,
        SPLIT=split,
        NCH=nch,
        DEPTH=depth,
        QG=qg,
        XS=xs,
        W=W,
        WL=WL,
        XL=XL,
        SMEM=SMEM,
        num_warps=num_warps,
    )
    return out if split == 1 else out.to(x.dtype)


_CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


def quantize_w4a16(w: torch.Tensor, rows_per_chunk: int = 8192):
    """``[N, K]`` float weight -> ``(w, s)`` in this kernel's layout: symmetric int4, group
    128, per-group clipping chosen by the reconstruction error. For load-time int4 copies of
    bf16 weights whose rounding cannot change the model's output (speculative drafters)."""
    n, k = w.shape
    assert k % GROUP_SIZE == 0
    words = torch.empty((n, k // 8), dtype=torch.int32, device=w.device)
    scales = torch.empty((n, k // GROUP_SIZE), dtype=torch.bfloat16, device=w.device)
    shifts = torch.tensor(
        [(j // 2) * 4 + (j % 2) * 16 for j in range(8)],
        dtype=torch.int64,
        device=w.device,
    )
    for r0 in range(0, n, rows_per_chunk):
        g = w[r0 : r0 + rows_per_chunk].float().view(-1, k // GROUP_SIZE, GROUP_SIZE)
        amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-10)
        best_err = best_s = None
        for ratio in _CLIP_RATIOS:
            sc = (amax * ratio / 7.0).bfloat16().float()
            err = ((torch.clamp(torch.round(g / sc), -8, 7) * sc - g) ** 2).sum(-1, keepdim=True)
            if best_err is None:
                best_err, best_s = err, sc
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_s = torch.where(better, sc, best_s)
        q = (torch.clamp(torch.round(g / best_s), -8, 7) + 8).to(torch.int64)
        packed = (q.view(q.shape[0], k // 8, 8) << shifts).sum(-1)
        packed = packed - (packed >= 2**31).to(torch.int64) * 2**32
        words[r0 : r0 + rows_per_chunk] = packed.to(torch.int32)
        scales[r0 : r0 + rows_per_chunk] = best_s.view(-1, k // GROUP_SIZE).bfloat16()
    return words, scales


# int8 weights as int4 pairs: ``q - 128 = 16 (hi - 8) + (lo - 8) + 8`` for the nibbles of
# an unsigned zero-point-128 code. Lane ``2 i`` / ``2 i + 1`` of skinny word ``w`` hold
# ``hi`` / ``lo`` of byte ``i`` of int8 word ``w``, so the int4 GEMM over K' = 2 K with
# activations ``(16 x, x)`` per K and each scale repeated for its two 128-wide K' blocks
# reads the int8 bytes once. The block term becomes ``x' . (128 + q') - XS * sum(x')``
# with ``XS = 2304 / 17``: ``sum(x') = 17 sum(x)`` and ``136 * 17 - 8 = 2304``.
W8_XS = 2304.0 / 17.0


def repack_w8_to_w4_pairs(packed: torch.Tensor, scales: torch.Tensor):
    """compressed-tensors int8 ``[n, k // 4]`` int32 words (byte ``i`` at bit ``8 i``,
    zero point 128) and ``[n, k // 128]`` scales -> ``(w, s)`` for ``w8a16_small_m_gemm``:
    ``w[n, k // 4]`` int32 in the skinny int4 order over K' = 2 K, ``s[n, k // 64]``."""
    out = torch.zeros_like(packed)
    for i in range(4):
        byte = (packed >> (8 * i)) & 0xFF
        out |= (byte >> 4) << (i * 4)  # lane 2 i
        out |= (byte & 0xF) << (i * 4 + 16)  # lane 2 i + 1
    return out, scales.repeat_interleave(2, dim=1).contiguous()


def w8a16_covered(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> bool:
    """``covered`` for ``repack_w8_to_w4_pairs`` operands (group 128 int8)."""
    if not (use_gfx115_kernels() and x.dim() == 2 and 0 < x.shape[0] <= 16):
        return False
    n, k4 = w.shape
    k = x.shape[1]
    return (
        x.dtype == torch.bfloat16
        and w.dtype == torch.int32
        and s.dtype == torch.bfloat16
        and k4 * 4 == k
        and s.shape == (n, k // 64)
        and w.stride(1) == 1
        and s.is_contiguous()
        and n % (16 * W8_CONFIG["num_warps"] * W8_CONFIG["tn"]) == 0
        and (2 * k // 128) % (4 * W8_CONFIG["split"]) == 0
    )


# Graph-timed on gfx1151 for the int8 Qwen4 lm_head (248320 x 2048) at M = 1, 3, 12:
# 2.29 / 2.30 / 2.37 ms, against 2.31 / 2.36 / 2.65 ms with the group-128 table's config.
W8_CONFIG = dict(tn=1, num_warps=4, split=1, per_cu=2, nch=1, depth=4)


def w8a16_small_m_gemm(x, w, s, **kw):
    """``x @ dequant(w8).T`` for ``M <= 16`` rows from ``repack_w8_to_w4_pairs`` operands."""
    m, k = x.shape
    xp = torch.stack((x * 16, x), dim=-1).view(m, 2 * k)
    return w4a16_small_m_gemm(xp, w, s, xs=W8_XS, **{**W8_CONFIG, **kw})


def w8_pairs_to_w4a16(w: torch.Tensor, s: torch.Tensor, rows_per_chunk: int = 8192):
    """Group-128 int4 copy (``quantize_w4a16``) of a ``repack_w8_to_w4_pairs`` weight, for
    a speculative drafter sharing an int8 head: the copy reads half the bytes, and its
    rounding only moves draft tokens, which the target's verify pass then checks."""
    n, k4 = w.shape
    k = k4 * 4
    words = torch.empty((n, k // 8), dtype=torch.int32, device=w.device)
    scales = torch.empty((n, k // GROUP_SIZE), dtype=torch.bfloat16, device=w.device)
    for r0 in range(0, n, rows_per_chunk):
        chunk = w[r0 : r0 + rows_per_chunk]
        codes = torch.stack(
            [((chunk >> (4 * i)) & 0xF) * 16 + ((chunk >> (4 * i + 16)) & 0xF) for i in range(4)],
            dim=-1,
        ).view(chunk.shape[0], k)
        group_scales = s[r0 : r0 + rows_per_chunk, ::2].float()
        weight = (codes - 128).float().view(chunk.shape[0], -1, 128) * group_scales[:, :, None]
        q, sc = quantize_w4a16(weight.view(chunk.shape[0], k))
        words[r0 : r0 + rows_per_chunk] = q
        scales[r0 : r0 + rows_per_chunk] = sc
    return words, scales

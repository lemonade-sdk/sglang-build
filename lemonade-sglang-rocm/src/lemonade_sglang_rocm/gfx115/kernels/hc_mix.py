"""Decode-size HC low-rank mix on gfx115x (RDNA3.5): a down GEMV and an up GEMV.

On gfx1151 the persistent fused_hc_mix's grid barrier leaves the 8 MB of mix
weights far from the memory roofline. Plain broadcast-multiply GEMVs over many
small programs reach about 200 GB/s up to 4 rows; past that the up kernel's
ROWS x BLOCK_J x LOWRANK products no longer fit in registers, and a 16-row
padded tl.dot over 64-wide lowrank slices takes over.

Up to HC_UP_FMA_MAX_ROWS rows the GEMVs can read symmetric int8 copies of the mix
weights instead (hc_q8_weights_gfx115: group-128 scales along the down rows, one
scale per up row; the inject rows stay BF16). With the GPU at its decode power
limit, down + up took 14 + 15 us at 3 rows against 24 + 22 us from BF16.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils import use_gfx115_kernels

# Measured on gfx1151 (hc 4, hs 2048, lowrank 256, mix weights rotated past the MALL),
# down + up: 39 / 44 / 53 / 101 us at 1 / 3 / 8 / 12-16 rows against 128-130 us for the
# persistent fused_hc_mix at every row count. The tl.dot up kernel takes 29-30 us at
# 5-16 rows against 31 / 31 / 63 us for the FMA one at 5 / 8 / 12.
HC_MIX_GFX115_MAX_ROWS = 16


HC_UP_FMA_MAX_ROWS = 4
HC_Q8_DOWN_GROUP = 128
_Q8_DOWN_BLOCK_K, _Q8_DOWN_WARPS = 4096, 4
_Q8_UP_BLOCK_J, _Q8_UP_WARPS = 4, 1
_UP_DOT_BLOCK_J, _UP_DOT_BLOCK_R, _UP_DOT_WARPS = 16, 64, 2


def _launch_config(rows: int):
    """(BLOCK_K, down warps, BLOCK_J, up warps); the up entries apply to the FMA up
    kernel only. The down kernel holds ROWS x BLOCK_K activations, so it narrows its
    block as rows grow."""
    if rows <= 4:
        return 2048, 8, 8, 2
    if rows <= 8:
        return 2048, 16, 4, 1
    return 1024, 8, 2, 2


@triton.jit
def _bf16_row_dot(
    x_ptr, w_row, offs_m, mask_m, K: tl.constexpr, ROWS: tl.constexpr, BLOCK_K: tl.constexpr
):
    acc = tl.zeros((ROWS, BLOCK_K), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_row + k).to(tl.float32)
        x = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        acc += x.to(tl.float32) * w[None, :]
    return tl.sum(acc, axis=1)


@triton.jit
def _q8_row_dot(
    x_ptr, w_row, s_row, offs_m, mask_m, K: tl.constexpr, BLOCK_K: tl.constexpr, QG: tl.constexpr
):
    acc = tl.zeros((offs_m.shape[0],), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_row + k).to(tl.float32) * tl.load(s_row + k // QG)
        x = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        acc += tl.sum(x.to(tl.float32) * w[None, :], axis=1)
    return acc


@triton.jit
def _hc_down_kernel(
    x_ptr,
    w_ptr,
    inj_ptr,
    ws_ptr,
    t_ptr,
    logit_ptr,
    M,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HC_INJ: tl.constexpr,
    Q8: tl.constexpr,
    QG: tl.constexpr,
    INJ_BLOCK_K: tl.constexpr = 2048,
):
    # HC_INJ extra programs take the combine's inject rows: the same normed input,
    # so the combine no longer reads it back for its HC gate logits.
    r = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < M
    if Q8:
        # The inject rows stay BF16 (their logits gate the whole block output) and
        # go first: at twice the bytes of an int8 row they would trail the grid.
        if r < HC_INJ:
            dst = logit_ptr + offs_m * HC_INJ + r
            val = _bf16_row_dot(x_ptr, inj_ptr + r * K, offs_m, mask_m, K, ROWS, INJ_BLOCK_K)
        else:
            rq = r - HC_INJ
            dst = t_ptr + offs_m * LOWRANK + rq
            val = _q8_row_dot(
                x_ptr, w_ptr + rq * K, ws_ptr + rq * (K // QG), offs_m, mask_m, K, BLOCK_K, QG
            )
    else:
        if HC_INJ > 0:
            inj = r >= LOWRANK
            dst = tl.where(
                inj, logit_ptr + offs_m * HC_INJ + (r - LOWRANK), t_ptr + offs_m * LOWRANK + r
            )
            w_row = tl.where(inj, inj_ptr + (r - LOWRANK) * K, w_ptr + r * K)
        else:
            dst = t_ptr + offs_m * LOWRANK + r
            w_row = w_ptr + r * K
        val = _bf16_row_dot(x_ptr, w_row, offs_m, mask_m, K, ROWS, BLOCK_K)
    tl.store(dst, val, mask=mask_m)


@triton.jit
def _hc_combine_kernel(
    y_ptr,
    r_ptr,
    logit_ptr,
    nw_ptr,
    out_ptr,
    normed_ptr,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    NORM: tl.constexpr,
):
    # One program per (row, stream): the next norm's groups are the HC streams, so
    # each program owns whole groups.
    pid = tl.program_id(0)
    m = pid // HC
    c = pid % HC
    i = tl.arange(0, HS)
    a = 2.0 / (1.0 + tl.exp(-tl.load(logit_ptr + pid) / HC))
    base = m.to(tl.int64) * (HC * HS) + c * HS
    r = tl.load(r_ptr + base + i).to(tl.float32)
    y = tl.load(y_ptr + m.to(tl.int64) * HS + i).to(tl.float32)
    out = (r + a * y).to(out_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(out_ptr + base + i, out)
    if NORM:
        # The unfused norm reads the stored BF16 combine.
        v = out.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(v * v, axis=0) / HS + eps)
        w = tl.load(nw_ptr + c * HS + i).to(tl.float32)
        tl.store(
            normed_ptr + base + i,
            (v * inv_rms * (1.0 + w)).to(normed_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        )


@triton.jit
def _hc_up_mix_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    t_ptr,
    out_ptr,
    M,
    inv_hc,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    Q8: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    offs_r = tl.arange(0, LOWRANK)
    mask_m = offs_m < M
    t = tl.load(
        t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :], mask=mask_m[:, None], other=0.0
    )
    t = t * inv_hc
    # Round like the reference, which feeds a bf16 activation to the up GEMM.
    t = (t * tl.sigmoid(t)).to(x_ptr.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    out = tl.zeros((ROWS, BLOCK_J), dtype=tl.float32)
    for g in tl.static_range(HC):
        w = tl.load(w_ptr + (g * HS + j)[:, None] * LOWRANK + offs_r[None, :]).to(tl.float32)
        logit = tl.sum(t[:, None, :] * w[None, :, :], axis=2)
        if Q8:
            logit = logit * tl.load(ws_ptr + g * HS + j)[None, :]
        xg = tl.load(
            x_ptr + offs_m[:, None] * (HC * HS) + g * HS + j[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        out += tl.sigmoid(logit) * xg
    tl.store(
        out_ptr + offs_m[:, None] * HS + j[None, :],
        (out * inv_hc).to(out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_up_mix_dot_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    t_ptr,
    out_ptr,
    M,
    inv_hc,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    Q8: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    out = tl.zeros((16, BLOCK_J), dtype=tl.float32)
    for g in tl.static_range(HC):
        logit = tl.zeros((16, BLOCK_J), dtype=tl.float32)
        for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            t = tl.load(
                t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :], mask=mask_m[:, None], other=0.0
            )
            t = t * inv_hc
            # Round like the reference, which feeds a bf16 activation to the up GEMM.
            t = (t * tl.sigmoid(t)).to(x_ptr.dtype.element_ty, fp_downcast_rounding="rtne")
            w = tl.load(w_ptr + (g * HS + j)[None, :] * LOWRANK + offs_r[:, None])
            # int8 codes are exact in bf16; the per-row scale applies after the dot.
            logit = tl.dot(t, w.to(t.dtype), logit)
        if Q8:
            logit = logit * tl.load(ws_ptr + g * HS + j)[None, :]
        xg = tl.load(
            x_ptr + offs_m[:, None] * (HC * HS) + g * HS + j[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        out += tl.sigmoid(logit) * xg
    tl.store(
        out_ptr + offs_m[:, None] * HS + j[None, :],
        (out * inv_hc).to(out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=mask_m[:, None],
    )


def hc_mix_gfx115_supported(x, w_down, w_up, hc, hs):
    if not (x.is_cuda and x.dim() == 2 and w_down.dim() == 2 and w_up.dim() == 2):
        return False
    rows, k = x.shape
    lowrank = w_down.shape[0]
    return (
        use_gfx115_kernels()
        and 0 < rows <= HC_MIX_GFX115_MAX_ROWS
        and x.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == x.dtype
        and w_up.dtype == x.dtype
        and k == hc * hs
        and tuple(w_down.shape) == (lowrank, k)
        and tuple(w_up.shape) == (k, lowrank)
        and lowrank in (64, 128, 256)
        and lowrank % _UP_DOT_BLOCK_R == 0
        and k % 2048 == 0
        and hs % _UP_DOT_BLOCK_J == 0
        and x.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_inject_gfx115_supported(x, inject_weight, hc):
    """Whether ``hc_mix_gfx115`` can also return the combine's inject logits."""
    hs = x.shape[1] // hc
    return (
        inject_weight is not None
        and hs & (hs - 1) == 0
        and inject_weight.dtype == x.dtype
        and tuple(inject_weight.shape) == (hc, x.shape[1])
        and inject_weight.is_contiguous()
    )


def hc_q8_weights_gfx115(w_down, w_up, group=HC_Q8_DOWN_GROUP):
    """Symmetric int8 copies of the mix weights: the down rows with an FP32 scale
    per ``group`` along K, the up rows with one FP32 scale per row (LOWRANK wide).
    Returns (down_q, down_s, up_q, up_s)."""

    def q8(w, g):
        wf = w.float().unflatten(1, (w.shape[1] // g, g))
        s = wf.abs().amax(-1, keepdim=True) / 127.0
        s = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.round(wf / s).clamp_(-127, 127).to(torch.int8)
        return q.flatten(1).contiguous(), s.squeeze(-1).contiguous()

    down_q, down_s = q8(w_down, group)
    up_q, up_s = q8(w_up, w_up.shape[1])
    return down_q, down_s, up_q, up_s.view(-1)


def hc_mix_gfx115(x, w_down, w_up, hc, hs, inject_weight=None, q8=None):
    """The mixed input; with ``inject_weight``, also the [rows, hc] FP32 inject
    logits ``x @ inject_weight.T`` that ``hc_combine_gfx115`` takes. ``q8``: the
    ``hc_q8_weights_gfx115`` copies of these weights, read instead of them."""
    rows, k = x.shape
    block_k, warps_down, block_j, warps_up = _launch_config(rows)
    lowrank = w_down.shape[0]
    rows_pad = triton.next_power_of_2(rows)
    t = torch.empty((rows, lowrank), dtype=torch.float32, device=x.device)
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    hc_inj = 0 if inject_weight is None else hc
    logits = (
        None
        if inject_weight is None
        else torch.empty((rows, hc), dtype=torch.float32, device=x.device)
    )
    if q8 is None:
        wd, wds, wu, wus = w_down, w_down, w_up, w_up
        qg = HC_Q8_DOWN_GROUP
    else:
        wd, wds, wu, wus = q8
        qg = k // wds.shape[1]
        block_k, warps_down = _Q8_DOWN_BLOCK_K, _Q8_DOWN_WARPS
        if rows <= HC_UP_FMA_MAX_ROWS:
            block_j, warps_up = _Q8_UP_BLOCK_J, _Q8_UP_WARPS
    _hc_down_kernel[(lowrank + hc_inj,)](
        x,
        wd,
        wd if inject_weight is None else inject_weight,
        wds,
        t,
        t if logits is None else logits,
        rows,
        K=k,
        LOWRANK=lowrank,
        ROWS=rows_pad,
        BLOCK_K=block_k,
        HC_INJ=hc_inj,
        Q8=q8 is not None,
        QG=qg,
        num_warps=warps_down,
    )
    if rows <= HC_UP_FMA_MAX_ROWS:
        _hc_up_mix_kernel[(hs // block_j,)](
            x,
            wu,
            wus,
            t,
            out,
            rows,
            1.0 / hc,
            HS=hs,
            LOWRANK=lowrank,
            ROWS=rows_pad,
            HC=hc,
            BLOCK_J=block_j,
            Q8=q8 is not None,
            num_warps=warps_up,
        )
    else:
        _hc_up_mix_dot_kernel[(hs // _UP_DOT_BLOCK_J,)](
            x,
            wu,
            wus,
            t,
            out,
            rows,
            1.0 / hc,
            HS=hs,
            LOWRANK=lowrank,
            HC=hc,
            BLOCK_J=_UP_DOT_BLOCK_J,
            BLOCK_R=_UP_DOT_BLOCK_R,
            Q8=q8 is not None,
            num_warps=_UP_DOT_WARPS,
        )
    return out if logits is None else (out, logits)


def hc_combine_gfx115(block_output, residual, logits, hc, hs, norm_weight=None, eps=0.0):
    """``GatedResidual`` combine from ``hc_mix_gfx115``'s inject logits:
    ``residual + 2 * sigmoid(logits / hc) * block_output`` per stream, rounded once.
    With ``norm_weight``, also the next per-stream Gemma RMSNorm of that BF16
    result (group size ``hs``); returns (combined, normed or None)."""
    rows = residual.shape[0]
    y = block_output.contiguous()
    r = residual.contiguous()
    out = torch.empty_like(r)
    normed = None if norm_weight is None else torch.empty_like(r)
    _hc_combine_kernel[(rows * hc,)](
        y,
        r,
        logits,
        r if norm_weight is None else norm_weight,
        out,
        out if normed is None else normed,
        eps,
        HS=hs,
        HC=hc,
        NORM=norm_weight is not None,
        num_warps=4,
    )
    return out, normed

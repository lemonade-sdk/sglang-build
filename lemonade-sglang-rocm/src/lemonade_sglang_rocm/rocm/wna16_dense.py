"""Dense compressed-tensors WNA16 layers on ROCm.

Upstream repacks dense WNA16 weights for Marlin, which exists only for CUDA, so a W4A16
checkpoint fails to load on ROCm. Here the weights are decoded once to BF16, or, on
gfx115x with symmetric int4 group 32/64/128 or int8 group 128, kept packed for the
plugin's WMMA GEMMs (feature ``dense_wmma``).
"""

from __future__ import annotations

import functools
import logging

import torch

from .. import _platform

logger = logging.getLogger("lemonade_sglang_rocm")

_SCHEME = (
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_wNa16.CompressedTensorsWNA16"
)
_logged_layouts: set = set()


def ct_w4_to_skinny(packed: torch.Tensor) -> torch.Tensor:
    """compressed-tensors int4 words (code ``j`` at bit ``4 j``) in the HIP skinny order
    of ``w4a16_skinny_gemm`` and the gfx115x WMMA GEMMs (code ``j`` at bit
    ``(j // 2) * 4 + (j % 2) * 16``); both keep zero point 8."""
    out = torch.zeros_like(packed)
    for j in range(8):
        out |= ((packed >> (4 * j)) & 0xF) << ((j // 2) * 4 + (j % 2) * 16)
    return out


@functools.lru_cache(maxsize=1)
def gluon_small_m_available() -> bool:
    """The Gluon small-M GEMM needs a Triton whose ``AMDWMMALayout`` takes register and
    warp bases (Triton >= 3.7)."""
    import inspect

    try:
        from triton.experimental.gluon.language.amd import AMDWMMALayout

        if "reg_bases" not in inspect.signature(AMDWMMALayout).parameters:
            raise ImportError("AMDWMMALayout takes no reg_bases (Triton < 3.7)")
        from ..gfx115.kernels import w4a16_small_m  # noqa: F401
    except (ImportError, AttributeError, TypeError, ValueError) as e:
        logger.warning("gfx115x Gluon W4A16 GEMM unavailable, using Triton GEMMs: %s", e)
        return False
    return True


def _wmma_kernel(packed, scales, bits, group, symmetric, has_g_idx):
    """The gfx115x WMMA path for a symmetric dense WNA16 weight, or None."""
    from sglang.srt.utils import use_gfx115_kernels

    if not (_platform.feature_enabled("dense_wmma") and use_gfx115_kernels()):
        return None
    if not symmetric or has_g_idx:
        return None
    if packed.dim() != 2 or packed.dtype != torch.int32 or scales.dtype != torch.bfloat16:
        return None
    n, words = packed.shape
    k = words * (32 // bits)
    if k % 128 or scales.shape != (n, k // group):
        return None
    if bits == 4 and group in (32, 64, 128):
        return "w4a16-wmma"
    if bits == 8 and group == 128 and gluon_small_m_available():
        from ..gfx115.kernels.w4a16_small_m import W8_CONFIG

        if n % (16 * W8_CONFIG["num_warps"] * W8_CONFIG["tn"]) == 0:
            return "w8a16-wmma"
    return None


def _decode_to_bf16(self, layer, packed, scales, bits, layout):
    n, words = packed.shape
    k = words * self.pack_factor
    shifts = torch.arange(0, 32, bits, dtype=torch.int32, device=packed.device)
    mask = (1 << bits) - 1
    if self.has_g_idx:
        groups = layer.weight_g_idx.data.long()
        if (
            groups.shape != (k,)
            or groups.min().item() < 0
            or groups.max().item() >= scales.shape[1]
        ):
            raise ValueError(f"Invalid WNA16 group indices for {layout}, scales={scales.shape}")
    else:
        size = k if self.group_size == -1 else self.group_size
        if size * scales.shape[1] != k:
            raise ValueError(f"WNA16 scale mismatch: {layout}, K={k}, scales={scales.shape}")
        groups = torch.arange(k, device=packed.device) // size
    if not self.symmetric:
        # The zero points pack output channels, the weights pack inputs.
        zp = layer.weight_zero_point.data.t()
        zeros = ((zp.unsqueeze(-1) >> shifts) & mask).reshape(zp.shape[0], -1).t()
        if zeros.shape != scales.shape:
            raise ValueError(f"WNA16 zeros={zeros.shape}, scales={scales.shape}")
    weight = scales.new_empty((n, k))
    # Bound temporary storage even for large projections.
    for start in range(0, n, 512):
        rows = slice(start, start + 512)
        q = ((packed[rows].unsqueeze(-1) >> shifts) & mask).reshape(-1, k)
        offset = (1 << (bits - 1)) if self.symmetric else zeros[rows].index_select(1, groups)
        weight[rows] = (q - offset).to(scales.dtype) * scales[rows].index_select(1, groups)
    layer.register_parameter(
        "_lemonade_wna_weight", torch.nn.Parameter(weight, requires_grad=False)
    )
    del layer.weight_packed, layer.weight_scale
    if self.has_g_idx:
        del layer.weight_g_idx
    if not self.symmetric:
        del layer.weight_zero_point


def process_weights_after_loading(orig, self, layer):
    if not torch.version.hip:
        return orig(self, layer)
    if hasattr(layer, "_lemonade_wna_weight") or getattr(layer, "gfx115_wmma", None):
        return None
    bits = 32 // self.pack_factor
    layout = (bits, self.symmetric, self.has_g_idx, self.group_size)
    packed = layer.weight_packed.data
    scales = layer.weight_scale.data
    kernel = _wmma_kernel(packed, scales, bits, self.group_size, self.symmetric, self.has_g_idx)
    if layout + (kernel,) not in _logged_layouts:
        logger.info(
            "ROCm dense WNA16 bits=%s symmetric=%s g_idx=%s group=%s kernel=%s",
            *layout,
            kernel or "bf16",
        )
        _logged_layouts.add(layout + (kernel,))
    if kernel is None:
        _decode_to_bf16(self, layer, packed, scales, bits, layout)
    else:
        from sglang.kernels.ops.quantization.w4a16_skinny_triton import pad_rows

        packed = packed.contiguous()
        if kernel == "w4a16-wmma":
            weight, scales = ct_w4_to_skinny(packed), scales.contiguous()
        else:
            from ..gfx115.kernels.w4a16_small_m import repack_w8_to_w4_pairs

            weight, scales = repack_w8_to_w4_pairs(packed, scales)
        del layer.weight_packed, layer.weight_scale
        # Padded rows keep the gfx115x GEMMs off the 2 KiB channel aliasing, as on
        # upstream's Quark W4A16 path.
        layer.weight_packed = torch.nn.Parameter(pad_rows(weight), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
        layer.gfx115_wmma = (kernel, self.group_size)
    layer.wna16_repacked = True
    return None


def w4a16_gemm(x2, weight, scales, group):
    from ..gfx115.kernels import w4a16_prefill, w4a16_small_m

    if gluon_small_m_available() and w4a16_small_m.covered(x2, weight, scales):
        return w4a16_small_m.w4a16_small_m_gemm(x2, weight, scales)
    if w4a16_prefill.covered(x2, weight, scales):
        return w4a16_prefill.w4a16_prefill_gemm(x2, weight, scales)
    from sglang.kernels.ops.quantization.w4a16_skinny_triton import w4a16_skinny_gemm

    return w4a16_skinny_gemm(x2, weight, scales, group_size=group)


def w8a16_gemm(x2, weight, scales):
    from ..gfx115.kernels.w4a16_small_m import w8a16_small_m_gemm

    if x2.shape[0] <= 16:
        return w8a16_small_m_gemm(x2, weight, scales)
    # Decode and verify heads take at most 16 rows; full-prompt logits (input
    # logprobs) go through in 16-row slices.
    return torch.cat(
        [w8a16_small_m_gemm(x2[i : i + 16], weight, scales) for i in range(0, x2.shape[0], 16)]
    )


def apply_weights(orig, self, layer, x, bias):
    if not torch.version.hip:
        return orig(self, layer, x, bias)
    wmma = getattr(layer, "gfx115_wmma", None)
    if wmma is None:
        return torch.nn.functional.linear(x, layer._lemonade_wna_weight, bias)
    kernel, group = wmma
    weight, scales = layer.weight_packed, layer.weight_scale
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    if x2.shape[0] == 0:
        out = x2.new_empty((0, weight.shape[0]))
    elif kernel == "w4a16-wmma":
        out = w4a16_gemm(x2, weight, scales, group)
    else:
        out = w8a16_gemm(x2, weight, scales)
    if bias is not None:
        out = out + bias
    return out.reshape(*x.shape[:-1], weight.shape[0])


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_SCHEME}.process_weights_after_loading", process_weights_after_loading),
        Hook(f"{_SCHEME}.apply_weights", apply_weights),
    )

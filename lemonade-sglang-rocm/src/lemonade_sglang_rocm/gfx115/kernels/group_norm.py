"""Grouped Gemma RMSNorm (``x * rsqrt(mean(x^2) + eps) * (1 + w)`` per group) in
Triton, for the group sizes whose upstream JIT kernel does not run on gfx115x."""

import torch
import triton
import triton.language as tl


@triton.jit
def _group_norm_kernel(X, W, Y, eps, GROUP: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * GROUP
    i = tl.arange(0, BLOCK)
    mask = i < GROUP
    x = tl.load(X + base + i, mask, other=0.0).to(tl.float32)
    w = tl.load(W + (base % WIDTH) + i, mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / GROUP
    tl.store(Y + base + i, (x * tl.rsqrt(var + eps)) * (1.0 + w), mask)


def group_norm_supported(x: torch.Tensor, weight: torch.Tensor, group) -> bool:
    return (
        x.is_cuda
        and group is not None
        and 0 < group <= 8192
        and x.numel() > 0
        and x.shape[-1] == weight.numel()
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
    )


def group_norm(x: torch.Tensor, weight: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    y = torch.empty_like(x)
    _group_norm_kernel[(x.numel() // group,)](
        x,
        weight,
        y,
        eps,
        group,
        x.shape[-1],
        triton.next_power_of_2(group),
        num_warps=4 if group <= 2048 else 8,
    )
    return y

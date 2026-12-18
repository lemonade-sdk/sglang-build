"""Gated DeltaNet speculative-verify tiles for gfx115x (RDNA3.5).

Upstream's single-warp programs leave the fp32 state reads latency-bound on gfx115x:
- recurrent verify: four warps on 64-wide V tiles, 18.6 / 31.6 / 56.4 us per layer at
  1 / 2 / 4 requests against 22.4 / 39.6 / 76 (not bit-identical to BV=32, one warp);
- ReplaySSM spec verify (``--enable-linear-replayssm-spec``): 16-wide V tiles with K split
  four ways, 29.8 / 92.5 against 65 / 216 us per layer at 1 / 4 requests, same outputs.
"""

from __future__ import annotations

import torch

from .._args import ArgView

_LINEAR = "sglang.kernels.ops.attention.linear"
_views: dict = {}


def select_recurrent_launch_config(
    orig, n, h, hv, k, v, is_kda, target_verify=False, *, cache_steps=0
):
    if torch.version.hip and target_verify and not is_kda and k == 128 and v == 128 and 0 < n <= 4:
        from sglang.srt.utils import use_gfx115_kernels

        if use_gfx115_kernels():
            return 64, 4
    return orig(n, h, hv, k, v, is_kda, target_verify, cache_steps=cache_steps)


def gdn_replayssm_spec_decode(orig, *args, **kwargs):
    view = _views.get(orig)
    if view is None:
        view = _views[orig] = ArgView(orig)
    if (view(args, kwargs, "block_v"), view(args, kwargs, "nk")) == (64, 2):
        from sglang.srt.utils import use_gfx115_kernels

        if use_gfx115_kernels():
            args = list(args)
            for name, value in (("block_v", 16), ("nk", 4)):
                i = view._index[name]
                if i < len(args):
                    args[i] = value
                else:
                    kwargs[name] = value
    return orig(*args, **kwargs)


def hooks():
    from .._registry import Hook

    return (
        Hook(
            f"{_LINEAR}.fused_sigmoid_gating_recurrent._select_recurrent_launch_config",
            select_recurrent_launch_config,
        ),
        Hook(
            f"{_LINEAR}.gdn_replayssm_spec_decode.gdn_replayssm_spec_decode",
            gdn_replayssm_spec_decode,
        ),
    )

"""Grouped RMSNorm and the hyper-connection combine on gfx115x.

Upstream's JIT grouped Gemma RMSNorm and JIT HC combine are built for the shapes of
the CUDA and gfx95 targets; on gfx115x only group 2048 and the (4 x 2048) combine run.
For other norm groups the JIT kernel is turned off at construction and a Triton kernel
takes its place where it applies, else upstream's torch path. Other combine shapes keep
upstream's non-JIT combine.
"""

from __future__ import annotations

import torch

_HC = "sglang.srt.layers.hyperconnection"
_PLE_NORM = "sglang.srt.models.qwen4_exp.Qwen4ExpPLEGroupedNorm"
_JIT_GROUP = 2048


def norm_init(result, self, *args, **kwargs):
    if torch.version.hip and self._jit_group_size not in (None, _JIT_GROUP):
        self._lemonade_group = self._jit_group_size
        self._jit_group_size = None


def _norm_forward(eps_attr):
    def forward(orig, self, x):
        group = getattr(self, "_lemonade_group", None)
        if group is not None:
            from .kernels.group_norm import group_norm, group_norm_supported

            if group_norm_supported(x, self.weight, group):
                return group_norm(x, self.weight, group, getattr(self, eps_attr))
        return orig(self, x)

    return forward


def gated_residual_init(result, self, *args, **kwargs):
    if (
        torch.version.hip
        and getattr(self, "_jit_combine_ok", False)
        and (self.hc_count, self.hidden_size) != (4, 2048)
    ):
        self._jit_combine_ok = False
        self._split_combine_ok = False


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_HC}.GroupedGemmaRMSNorm.__init__", norm_init, "after"),
        Hook(f"{_HC}.GroupedGemmaRMSNorm.forward", _norm_forward("variance_epsilon")),
        Hook(f"{_PLE_NORM}.__init__", norm_init, "after"),
        Hook(f"{_PLE_NORM}.forward", _norm_forward("eps")),
        Hook(f"{_HC}.GatedResidual.__init__", gated_residual_init, "after"),
    )

"""Qwen MoE routing on gfx115x without AITER.

Upstream fuses the shared expert into the routed MoE (one more expert slot) only with
AITER or on CUDA. On gfx115x the plugin turns that fusion on, computes the shared
expert's gate inside upstream's Triton append kernel, and for decode replaces softmax
top-k, renormalization and the shared slot with one launch after the router GEMV.
"""

from __future__ import annotations

import torch

_QM = "sglang.srt.models.qwen2_moe"
_BLOCK = f"{_QM}.Qwen2MoeSparseMoeBlock"


def _fuses() -> bool:
    from sglang.srt.models import qwen2_moe as qm
    from sglang.srt.utils import use_gfx115_kernels

    return bool(torch.version.hip) and not qm._use_aiter and use_gfx115_kernels()


def qwen_fuses_on_this_platform(orig, fuses_on_cuda):
    return orig(fuses_on_cuda) or _fuses()


def append_shared_to_topk_output(orig, self, topk_output, hidden_states):
    if not (self.enable_shared_expert_fusion and self.shared_expert_gate is not None and _fuses()):
        return orig(self, topk_output, hidden_states)
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        fused_append_shared_experts_with_weights,
    )
    from sglang.srt.models.qwen2_moe import StandardTopKOutput

    ids, weights = fused_append_shared_experts_with_weights(
        topk_output.topk_ids,
        topk_output.topk_weights,
        None,
        self.num_fused_shared_experts,
        N=self.num_experts,
        fuse_gate=True,
        hidden_states=hidden_states,
        gate_weight=self.shared_expert_gate.weight,
        scale=self._shared_expert_scale(),
    )
    return StandardTopKOutput(
        topk_weights=weights, topk_ids=ids, router_logits=topk_output.router_logits
    )


def _block_ok(block, hidden_states) -> bool:
    ok = getattr(block, "_lemonade_router_ok", None)
    if ok is None:
        from sglang.srt.models import qwen2_moe as qm

        cfg = block.topk.topk_config
        sw = block.shared_expert_gate.weight
        ok = block._lemonade_router_ok = (
            block.num_fused_shared_experts == 1
            and qm.get_parallel().moe_ep_size == 1
            and cfg.scoring_func == "softmax"
            and not cfg.use_grouped_topk
            and cfg.custom_routing_function is None
            and cfg.correction_bias is None
            and not cfg.torch_native
            and cfg.num_shared_topk_slots == 0
            and not (
                cfg.apply_routed_scaling_factor_on_output
                and cfg.routed_scaling_factor not in (None, 1.0)
            )
            and type(sw.data) is torch.Tensor
            and sw.dtype == hidden_states.dtype
            and not qm.envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
            and not qm.envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
            and not qm.is_expert_remapping_enabled()
        )
    return ok


def forward_router_experts(orig, self, hidden_states, *, defer_finalize=False):
    from .kernels.router_topk import (
        ROUTER_TOPK_GFX115_MAX_ROWS,
        router_topk_gfx115,
        router_topk_gfx115_supported,
    )

    if not (
        self.enable_shared_expert_fusion
        and not defer_finalize
        and self.shared_expert_gate is not None
        and 0 < hidden_states.shape[0] <= ROUTER_TOPK_GFX115_MAX_ROWS
        and _fuses()
        and _block_ok(self, hidden_states)
    ):
        return orig(self, hidden_states, defer_finalize=defer_finalize)
    from sglang.srt.models import qwen2_moe as qm

    router_logits, _ = self.gate(hidden_states)
    sw = self.shared_expert_gate.weight
    if not router_topk_gfx115_supported(router_logits, hidden_states, sw):
        # Upstream's steps after the router GEMV, without computing the GEMV twice.
        topk_output = self.topk(hidden_states, router_logits)
        if qm.TopKOutputChecker.format_is_standard(topk_output):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        return self.experts(hidden_states, topk_output)
    cfg = self.topk.topk_config
    weights, ids = router_topk_gfx115(
        router_logits,
        hidden_states,
        sw,
        cfg.top_k,
        cfg.renormalize,
        self._shared_expert_scale(),
        self.num_experts,
    )
    routed = ids[:, : cfg.top_k]
    qm.capture_routed_experts_if_allowed(cfg, self.layer_id, routed)
    qm.get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed)
    return self.experts(hidden_states, qm.StandardTopKOutput(weights, ids, router_logits))


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_QM}._qwen_fuses_on_this_platform", qwen_fuses_on_this_platform),
        Hook(f"{_BLOCK}._append_shared_to_topk_output", append_shared_to_topk_output),
        Hook(f"{_BLOCK}._forward_router_experts", forward_router_experts),
    )

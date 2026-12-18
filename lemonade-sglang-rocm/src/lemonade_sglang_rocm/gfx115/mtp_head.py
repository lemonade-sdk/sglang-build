"""MTP (NEXTN) drafting with a quantized target lm_head.

Upstream shares the target's dense ``lm_head.weight`` with the drafter; a quantized head
has no such weight, so ``get_embed_and_head`` fails, and with
``--speculative-token-map`` upstream can only narrow a dense weight. Here the drafter
takes the target's head module itself: on gfx115x an int8 head becomes a group-128 int4
copy (half the bytes per draft step) narrowed to the hot tokens of the map. Draft tokens
are verified by the target's own head, so this moves only the acceptance rate, never
the output.
"""

from __future__ import annotations

import copy
import logging

import torch

logger = logging.getLogger("lemonade_sglang_rocm")

_QWEN4 = "sglang.srt.models.qwen4_exp.Qwen4ExpForConditionalGeneration"
_MTP = "sglang.srt.models.qwen3_5_mtp.Qwen3_5ForCausalLMMTP"
_EAGLE = "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker"


def _shallow_copy(head: torch.nn.Module) -> torch.nn.Module:
    draft = copy.copy(head)
    draft._parameters = dict(head._parameters)
    draft._buffers = dict(head._buffers)
    draft._modules = dict(head._modules)
    return draft


def draft_lm_head(head: torch.nn.Module, hot_token_id=None) -> torch.nn.Module:
    wmma = getattr(head, "gfx115_wmma", None)
    if wmma is not None and wmma[0] == "w8a16-wmma":
        from sglang.kernels.ops.quantization.w4a16_skinny_triton import pad_rows

        from .kernels.w4a16_small_m import w8_pairs_to_w4a16

        packed, scale = head.weight_packed.data, head.weight_scale.data
        if hot_token_id is not None:
            rows = hot_token_id.to(device=packed.device, dtype=torch.long)
            packed, scale = packed[rows], scale[rows]
        weight, scales = w8_pairs_to_w4a16(packed, scale)
        draft = _shallow_copy(head)
        draft.weight_packed = torch.nn.Parameter(pad_rows(weight), requires_grad=False)
        draft.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
        draft.gfx115_wmma = ("w4a16-wmma", 128)
        logger.info("gfx115x int4 draft copy of the int8 lm_head %s", tuple(weight.shape))
        return draft
    if hot_token_id is None:
        return head
    dense = getattr(head, "_lemonade_wna_weight", None)
    if dense is None:
        raise ValueError(
            "--speculative-token-map needs a dense target lm_head or a gfx115x int8 head; "
            "this quantized head cannot be narrowed"
        )
    draft = _shallow_copy(head)
    rows = hot_token_id.to(device=dense.device, dtype=torch.long)
    draft._lemonade_wna_weight = torch.nn.Parameter(dense.data[rows], requires_grad=False)
    return draft


def get_embed_and_head(orig, self):
    if hasattr(self.lm_head, "weight"):
        return orig(self)
    embed = self.model.embed_tokens.weight if self.pp_group.is_first_rank else None
    return embed, None


def set_lm_head_from_target(orig, self, target_lm_head, hot_token_id=None):
    if self.config.tie_word_embeddings:
        return
    self.lm_head = draft_lm_head(target_lm_head, hot_token_id)


def init_lm_head(result, self, *args, **kwargs):
    """Upstream skips sharing when a token map is set, because it narrows the dense
    head weight instead; a quantized head has none, so share and narrow the module."""
    if self.speculative_algorithm.is_eagle3() or self.hot_token_id is None:
        return
    from sglang.srt.lora.layers import unwrap_lora_layer

    target_lm_head = unwrap_lora_layer(
        getattr(self.target_worker.model_runner.model, "lm_head", None)
    )
    draft = self.draft_runner.model
    if (
        target_lm_head is None
        or hasattr(target_lm_head, "weight")
        or getattr(draft, "hot_token_id", None) is not None
        or not hasattr(draft, "set_lm_head_from_target")
    ):
        return
    device = next(target_lm_head.parameters()).device
    self.hot_token_id = self.hot_token_id.to(device)
    draft.set_lm_head_from_target(target_lm_head, hot_token_id=self.hot_token_id)


def hooks():
    from .._registry import Hook

    return (
        Hook(f"{_QWEN4}.get_embed_and_head", get_embed_and_head),
        Hook(f"{_MTP}.set_lm_head_from_target", set_lm_head_from_target),
        Hook(f"{_EAGLE}.init_lm_head", init_lm_head, "after"),
    )

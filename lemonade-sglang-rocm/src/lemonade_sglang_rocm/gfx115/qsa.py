"""QSA (sparse attention indexer) on gfx115x.

``qsa_hip`` (required): top-k selection and indexer preparation that run on gfx115x;
upstream's HIP path calls sgl_kernel top-k entry points and fused prep kernels built
only for other targets.

``qsa_decode``: the Triton paged decode scorer in place of the torch reference.
"""

from __future__ import annotations

import torch

_KERNEL = "sglang.srt.layers.attention.qsa.kernel"
_INDEXER = "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer"
_MQA = "sglang.srt.layers.attention.qsa.mqa"


def qsa_fast_topk(orig, logits, row_starts, row_ends, topk):
    if not (logits.is_cuda and torch.version.hip):
        return orig(logits, row_starts, row_ends, topk)
    lengths = (row_ends - row_starts).to(device=logits.device, dtype=torch.int32)
    starts = row_starts.to(device=logits.device, dtype=torch.int32)
    if topk in (512, 2048):
        from sglang.kernels.ops.attention.fast_topk import fast_topk

        return fast_topk(logits, lengths, topk=topk, row_starts=starts)
    # Keep bounds on device during graph capture. Scores inside each interval are
    # finite. Short rows return every local index in order.
    cols = logits.shape[1]
    ranks = torch.arange(topk, device=logits.device, dtype=torch.int32)
    lengths = lengths.reshape(-1, 1)
    starts = starts.reshape(-1, 1)
    short = torch.where(ranks < lengths, ranks, -1)
    if cols <= topk:
        return short.contiguous()
    col = torch.arange(cols, device=logits.device, dtype=torch.int32)
    valid = (col >= starts) & (col < starts + lengths)
    scores = logits.masked_fill(~valid, -float("inf"))
    selected = torch.topk(scores, topk, dim=-1).indices.to(torch.int32)
    return torch.where(lengths <= topk, short, selected - starts).contiguous()


def use_fused_prep(orig, self, tensor):
    if torch.version.hip and not (
        self.index_head_dim == 128
        and self.compress_ratio <= 16
        and self.rotary_emb.is_neox_style
        and tensor.dtype == torch.bfloat16
    ):
        return False
    return orig(self, tensor)


def select_decode_tokens(
    orig,
    self,
    q,
    compressed_cache,
    compressed_page_table,
    compressed_lengths,
    max_model_len,
    query_positions,
    sequence_lengths,
    defer_expansion=False,
    rows_per_request=1,
):
    # When the whole compressed page table fits the top-k, scores cannot change the
    # selection. The condition is static across graph capture and replay.
    if torch.version.hip and q.is_cuda and max_model_len <= self.block_topk:
        from sglang.srt.layers.attention.qsa.qsa_indexer import expand_qsa_block_indices

        rank = torch.arange(self.block_topk, device=q.device, dtype=torch.int32)
        block_indices = torch.where(rank < compressed_lengths.reshape(-1, 1), rank, -1)
        if defer_expansion:
            return block_indices
        return expand_qsa_block_indices(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
        )
    return orig(
        self,
        q,
        compressed_cache,
        compressed_page_table,
        compressed_lengths,
        max_model_len,
        query_positions,
        sequence_lengths,
        defer_expansion=defer_expansion,
        rows_per_request=rows_per_request,
    )


def qsa_mqa_decode(
    orig,
    q,
    k_cache,
    page_table,
    context_lens,
    max_model_len,
    score_scale=None,
    *,
    min_scored_len=0,
    rows_per_request=1,
    num_query_heads=None,
):
    from sglang.srt.layers.attention.qsa import mqa

    from .kernels.qsa_mqa_decode import triton_qsa_mqa_decode, triton_qsa_mqa_decode_applies

    if (
        not mqa._is_npu
        and not (q.is_cuda and mqa.HAS_TILELANG)
        and triton_qsa_mqa_decode_applies(q, k_cache)
    ):
        return triton_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            min_scored_len=min_scored_len,
        )
    return orig(
        q,
        k_cache,
        page_table,
        context_lens,
        max_model_len,
        score_scale,
        min_scored_len=min_scored_len,
        rows_per_request=rows_per_request,
        num_query_heads=num_query_heads,
    )


def hip_hooks():
    from .._registry import Hook

    return (
        Hook(f"{_KERNEL}.qsa_fast_topk", qsa_fast_topk),
        Hook(f"{_INDEXER}._use_fused_prep", use_fused_prep),
        Hook(f"{_INDEXER}.select_decode_tokens", select_decode_tokens),
    )


def decode_hooks():
    from .._registry import Hook

    return (Hook(f"{_MQA}.qsa_mqa_decode", qsa_mqa_decode),)

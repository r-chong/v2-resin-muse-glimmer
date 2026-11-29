"""Paged-attention plan for Muse Glimmer's two cache groups.

Muse's cache geometry is the shape Resin's Gemma 4 plan builder already covers:
group 0 is full-attention history and group 1 is a sliding window, both with
the same KV head count and head dimension and a 64-token page. Those helpers
are part of the pinned Resin dependency, so the runner reuses them instead of
duplicating the CSR arithmetic.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from resin.models.gemma4.plan import (
    PAGE_SIZE,
    Gemma4BatchPlan as PagedBatchPlan,
    PagedAttentionPlan,
    build_gemma4_batch_plan as build_paged_batch_plan,
    expand_gemma4_decode_batch as expand_decode_batch,
    gemma4_assistant_context as drafter_context,
)

# Muse's own window, and the scheduler's prefill units.
SLIDING_WINDOW = 2048
# A 1024-token per-request chunk reaches 94% of the engine's peak prefill rate
# while keeping a long prompt from holding the prefill phase for ~360 ms at a
# time; the wider batch budget keeps the projections in their efficient regime.
PREFILL_CHUNK_SIZE = 1024
DEFAULT_MAX_BATCH_TOKENS = 2048


def trim_window(
    source: PagedAttentionPlan, window_tokens: int
) -> PagedAttentionPlan:
    """Drop whole sliding pages that fall entirely before the read window.

    Decode reads at most `window_tokens` keys, while the Engine's lease retains
    the wider physical window a prefill chunk needs. Dropping leading pages
    shrinks the attention plan and its CUDA-graph page table without changing
    which keys the relative window mask selects: absolute query positions and
    the append destinations already computed for this plan are untouched.
    """

    if window_tokens <= 0:
        raise ValueError("window_tokens must be positive")
    rows: list[np.ndarray] = []
    first_positions: list[int] = []
    kv_lengths: list[int] = []
    for row, length in enumerate(source.kv_lengths):
        start, end = map(int, source.kv_indptr[row : row + 2])
        skipped = max(0, (length - window_tokens) // PAGE_SIZE)
        rows.append(source.page_indices[start + skipped : end])
        first_positions.append(source.first_token_positions[row] + skipped * PAGE_SIZE)
        kv_lengths.append(length - skipped * PAGE_SIZE)
    indptr = np.zeros(len(rows) + 1, dtype=np.int32)
    indptr[1:] = np.cumsum([len(row) for row in rows], dtype=np.int32)
    return replace(
        source,
        kv_indptr=indptr,
        page_indices=np.concatenate(rows).astype(np.int32, copy=False)
        if rows
        else np.zeros(0, dtype=np.int32),
        first_token_positions=tuple(first_positions),
        kv_lengths=tuple(kv_lengths),
    )


def window_retention_tokens(prefill_chunk_size: int, sliding_window: int) -> int:
    """Physical window a step needs to write a chunk and still read the window."""

    return prefill_chunk_size + sliding_window - 1


__all__ = [
    "DEFAULT_MAX_BATCH_TOKENS",
    "PAGE_SIZE",
    "PREFILL_CHUNK_SIZE",
    "SLIDING_WINDOW",
    "PagedAttentionPlan",
    "PagedBatchPlan",
    "build_paged_batch_plan",
    "drafter_context",
    "expand_decode_batch",
    "trim_window",
    "window_retention_tokens",
]

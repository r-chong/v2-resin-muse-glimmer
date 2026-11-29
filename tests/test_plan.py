"""Tests for the Muse sliding-window plan trimming."""

from __future__ import annotations

import numpy as np
import pytest

# The plan reuses Resin's paged-attention types, which live in its Rust
# extension; skip where the engine stack is not installed.
plan = pytest.importorskip("muse.plan")

PAGE_SIZE = plan.PAGE_SIZE
PagedAttentionPlan = plan.PagedAttentionPlan
trim_window = plan.trim_window
window_retention_tokens = plan.window_retention_tokens


def make_plan(rows):
    """Build a one-token-per-row decode plan from (first_page, pages, length)."""

    page_rows, first_positions, kv_lengths, indptr = [], [], [], [0]
    for first_page, pages, length in rows:
        page_rows.append(np.arange(first_page, first_page + pages, dtype=np.int32))
        first_positions.append(first_page * PAGE_SIZE)
        kv_lengths.append(length)
        indptr.append(indptr[-1] + pages)
    return PagedAttentionPlan(
        qo_indptr=np.arange(len(rows) + 1, dtype=np.int32),
        kv_indptr=np.asarray(indptr, dtype=np.int32),
        page_indices=np.concatenate(page_rows).astype(np.int32),
        last_page_lengths=np.asarray(
            [(length - 1) % PAGE_SIZE + 1 for _, _, length in rows], dtype=np.int32
        ),
        append_slots=np.asarray([7, 11][: len(rows)], dtype=np.int64),
        first_token_positions=tuple(first_positions),
        kv_lengths=tuple(kv_lengths),
    )


def test_trim_keeps_the_read_window():
    window = 2048
    # One row with a 10239-token physical window, one short row.
    plan = make_plan([(0, 160, 10239), (0, 3, 150)])
    trimmed = trim_window(plan, window)
    for row, length in enumerate(trimmed.kv_lengths):
        pages = trimmed.kv_indptr[row + 1] - trimmed.kv_indptr[row]
        assert length <= window + PAGE_SIZE - 1
        assert length >= min(window, plan.kv_lengths[row])
        assert pages == (length + PAGE_SIZE - 1) // PAGE_SIZE
    # The newest keys and the append destinations are untouched.
    assert trimmed.last_page_lengths.tolist() == plan.last_page_lengths.tolist()
    assert trimmed.append_slots.tolist() == plan.append_slots.tolist()
    ends = [
        first + length
        for first, length in zip(trimmed.first_token_positions, trimmed.kv_lengths)
    ]
    assert ends == [
        first + length
        for first, length in zip(plan.first_token_positions, plan.kv_lengths)
    ]


def test_trim_never_drops_a_short_row():
    plan = make_plan([(0, 2, 100)])
    trimmed = trim_window(plan, 2048)
    assert trimmed.kv_lengths == plan.kv_lengths
    assert trimmed.page_indices.tolist() == plan.page_indices.tolist()


def test_window_retention_covers_a_chunk_and_the_window():
    assert window_retention_tokens(2048, 2048) == 4095
    assert window_retention_tokens(512, 2048) == 2559

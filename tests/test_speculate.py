"""Tests for the drafter's context bookkeeping.

`muse.speculate` and `muse.drafter` import torch, so these skip where the
serving stack is absent and run inside the serving image.
"""

from __future__ import annotations

import numpy as np
import pytest

speculate = pytest.importorskip("muse.speculate")
drafter = pytest.importorskip("muse.drafter")

SlotTable = speculate.SlotTable
DrafterConfig = drafter.DrafterConfig

RAW_CONFIG = {
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "sliding_window": 2048,
    "rms_norm_eps": 1e-05,
    "block_size": 16,
    "mask_token_id": 201818,
    "target_layer_ids": [1, 13, 25, 37, 49],
    "layer_types": ["sliding_attention"] * 5,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
}


def test_config_matches_the_pinned_drafter():
    config = DrafterConfig.from_dict(RAW_CONFIG)
    # The block holds the accepted anchor plus the slots the drafter fills.
    assert config.draft_tokens == 15
    assert config.target_layer_ids == (1, 13, 25, 37, 49)
    assert config.rope_theta == 500000.0


def test_config_rejects_a_non_sliding_drafter():
    raw = dict(RAW_CONFIG, layer_types=["full_attention"] * 5)
    with pytest.raises(ValueError, match="slide"):
        DrafterConfig.from_dict(raw)


def test_slots_are_stable_across_steps():
    table = SlotTable(4)
    first, fresh = table.assign(np.array([7, 9], dtype=np.uint64))
    assert sorted(fresh) == sorted(first.tolist())
    again, reused = table.assign(np.array([7, 9], dtype=np.uint64))
    # A live sequence keeps its row, and nothing needs clearing.
    assert again.tolist() == first.tolist()
    assert reused == []


def test_a_recycled_row_is_reported_for_clearing():
    table = SlotTable(2)
    table.assign(np.array([1, 2], dtype=np.uint64))
    rows, fresh = table.assign(np.array([3], dtype=np.uint64))
    # Capacity is full, so the least recently used row is evicted and the
    # caller is told to clear it: stale context must never be readable.
    assert fresh == rows.tolist()
    assert len(fresh) == 1


def test_eviction_takes_the_least_recently_used_row():
    table = SlotTable(2)
    both, _ = table.assign(np.array([1, 2], dtype=np.uint64))
    # Touch sequence 2 so sequence 1 becomes the eviction candidate.
    table.assign(np.array([2], dtype=np.uint64))
    rows, fresh = table.assign(np.array([3], dtype=np.uint64))
    assert rows.tolist() == [both[0]]
    assert fresh == [both[0]]
    # Sequence 2 still holds its own row.
    assert table.assign(np.array([2], dtype=np.uint64))[0].tolist() == [both[1]]


def test_release_returns_rows_to_the_free_list():
    table = SlotTable(2)
    rows, _ = table.assign(np.array([1, 2], dtype=np.uint64))
    assert sorted(table.release(np.array([1], dtype=np.uint64))) == [rows[0]]
    # The freed row is handed out again, and reported fresh so it is cleared.
    reused, fresh = table.assign(np.array([5], dtype=np.uint64))
    assert reused.tolist() == [rows[0]]
    assert fresh == [rows[0]]


def test_releasing_an_unknown_sequence_is_a_no_op():
    table = SlotTable(1)
    assert table.release(np.array([42], dtype=np.uint64)) == []


def test_capacity_must_be_positive():
    with pytest.raises(ValueError, match="capacity"):
        SlotTable(0)


def test_planned_bytes_match_the_ring_geometry():
    config = DrafterConfig.from_dict(RAW_CONFIG)
    planned = speculate.DFlashContext.plan_bytes(
        config, slots=16, context_tokens=1024
    )
    entries = 5 * 16 * 1024 * 8 * 128
    assert planned == 2 * entries * 2 + 16 * 1024 * 4


def test_the_ring_cannot_exceed_the_drafters_window():
    config = DrafterConfig.from_dict(RAW_CONFIG)
    # A ring longer than the sliding window could never be read.
    wide = speculate.DFlashContext.plan_bytes(
        config, slots=2, context_tokens=1 << 20
    )
    exact = speculate.DFlashContext.plan_bytes(
        config, slots=2, context_tokens=config.sliding_window
    )
    assert wide == exact


def test_the_speculative_launch_command_parses():
    """Guard the exact flags `SUBMISSION.md` and `deploy/serve.py` use."""

    launch = pytest.importorskip("muse.launch")
    options = launch.build_parser().parse_args(
        [
            "--checkpoint",
            "/ckpt/Muse-Glimmer-30B/" + "c" * 40,
            "--drafter",
            "/ckpt/Muse-Glimmer-30B-assistant/" + "d" * 40,
            "--speculative-draft-tokens",
            "15",
            "--port",
            "8000",
            "--no-prefix-cache",
        ]
    )
    assert options.speculative_draft_tokens == 15
    assert options.drafter.endswith("d" * 40)
    assert options.prefix_cache is False
    assert options.drafter_context_tokens > 0


def test_the_speculation_off_launch_command_parses():
    launch = pytest.importorskip("muse.launch")
    options = launch.build_parser().parse_args(
        [
            "--checkpoint",
            "/ckpt/Muse-Glimmer-30B/" + "c" * 40,
            "--port",
            "8000",
            "--no-prefix-cache",
        ]
    )
    # Speculation off must not imply a drafter, and reuse stays off by default.
    assert options.speculative_draft_tokens == 0
    assert options.prefix_cache is False


def test_reuse_enabled_launch_command_parses():
    launch = pytest.importorskip("muse.launch")
    options = launch.build_parser().parse_args(
        [
            "--checkpoint",
            "/ckpt/Muse-Glimmer-30B/" + "c" * 40,
            "--port",
            "8000",
            "--prefix-cache",
        ]
    )
    assert options.prefix_cache is True

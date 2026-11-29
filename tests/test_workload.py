"""Tests for the development workload builder."""

from __future__ import annotations

import numpy as np

from muse.workload import MIX, build_workload, gamma_gaps, render, summarize


class TemplateTokenizer:
    """Tokenizes a conversation the way a chat template would: prefix-stable."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        ids = [200000]
        for message in messages:
            ids.append(200022)
            ids.extend(len(message["content"]) % 97 + index for index in range(8))
            ids.append(200008)
        if add_generation_prompt:
            ids.append(200022)
        return {"input_ids": [ids]}

    def decode(self, ids, **options):
        return " ".join(str(value) for value in ids)


def test_render_normalizes_nested_output():
    ids = render(TemplateTokenizer(), [{"role": "user", "content": "hi"}])
    assert ids and all(isinstance(value, int) for value in ids)


def test_gamma_gaps_match_the_requested_mean_and_variation():
    generator = np.random.default_rng(7)
    gaps = gamma_gaps(200000, 4.5, 1.5, generator)
    assert abs(gaps.mean() / 1000.0 - 1 / 4.5) < 0.01
    assert abs(gaps.std() / gaps.mean() - 1.5) < 0.05


def test_workload_is_sorted_and_covers_every_category():
    workload = build_workload(
        TemplateTokenizer(),
        count=200,
        rate=4.5,
        seed=11,
        checkpoint_revision="a" * 40,
    )
    rows = workload["requests"]
    assert rows
    arrivals = [row["arrival_ms"] for row in rows]
    assert arrivals == sorted(arrivals)
    assert all(row["max_tokens"] > 0 for row in rows)
    assert len({row["id"] for row in rows}) == len(rows)
    categories = summarize(workload)["categories"]
    assert set(categories) == {name for name, _ in MIX}


def test_multi_turn_sessions_share_a_prompt_prefix():
    workload = build_workload(
        TemplateTokenizer(),
        count=200,
        rate=4.5,
        seed=3,
        checkpoint_revision="b" * 40,
    )
    rows = {row["id"]: row for row in workload["requests"]}
    pairs = 0
    for identifier, row in rows.items():
        if "-t1-" not in identifier:
            continue
        first = rows.get(identifier.replace("-t1-", "-t0-"))
        if first is None:
            continue
        pairs += 1
        shared = first["prompt_token_ids"]
        assert row["prompt_token_ids"][: len(shared) - 1] == shared[:-1]
        assert row["arrival_ms"] > first["arrival_ms"]
    assert pairs > 0

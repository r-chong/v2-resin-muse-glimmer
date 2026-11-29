"""Build development workloads in the grader's replay format.

The scored workload is held out on the host. These are development prompts
rendered with the checkpoint's own `chat_template.jinja`, sized to exercise the
same shapes: short function calls, open-ended chat, math reasoning and long
multi-turn context. Arrival gaps use HLS's gamma model with the coefficients of
variation named in the protocol.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Protocol latency targets, in milliseconds.
TARGETS = {
    "function_call": (300.0, 50.0),
    "chat": (500.0, 50.0),
    "math": (300.0, 50.0),
    "long_multi_turn": (1000.0, 50.0),
}
# Protocol coefficients of variation for session-start gaps.
VARIATION = {"function_call": 1.5, "chat": 1.0, "math": 1.0, "long_multi_turn": 1.0}
# Protocol request mix.
MIX = (
    ("function_call", 0.60),
    ("chat", 0.18),
    ("math", 0.12),
    ("long_multi_turn", 0.10),
)
STOP_TOKEN_IDS = (200001, 200008)

FUNCTION_SYSTEM = (
    "You are a tool-calling assistant. Reply with exactly one JSON object "
    "containing the fields 'name' and 'arguments'."
)
TOOLS = (
    ("get_weather", "city", "London", "fetch the current weather for a city"),
    ("convert_currency", "amount", "250", "convert an amount between currencies"),
    ("search_flights", "destination", "Lisbon", "find flights to a destination"),
    ("create_event", "title", "Design review", "create a calendar event"),
    ("send_email", "recipient", "ops@example.com", "send an email"),
    ("lookup_order", "order_id", "A-10493", "look up an order by identifier"),
    ("set_timer", "minutes", "15", "start a countdown timer"),
    ("translate_text", "target_language", "Japanese", "translate a sentence"),
)
MATH_PROBLEMS = (
    "A robe takes 2 bolts of blue fiber and half that much white fiber. "
    "How many bolts in total does it take?",
    "Josh buys a house for $80,000 and puts in $50,000 of repairs. "
    "This increased the value of the house by 150%. How much profit did he make?",
    "James writes a 3-page letter to 2 different friends twice a week. "
    "How many pages does he write a year?",
    "Every day, Wendi feeds each of her chickens three cups of mixed feed. "
    "If she has 20 chickens, how many cups does she need each week?",
    "A trader buys 40 crates of eggs at $5 each and sells them at $8 each, "
    "but 6 crates break. What is the trader's profit?",
    "Mark has 3 tanks with 4 pregnant fish each. Each fish gives birth to 20 "
    "young. How many young fish does Mark have at the end?",
)
CHAT_PROMPTS = (
    "Explain why distributed inference engines batch requests, in a few "
    "paragraphs a backend engineer would find useful.",
    "I am designing a small key-value store for a side project. Walk me "
    "through the trade-offs between a log-structured merge tree and a B-tree.",
    "Write a short, friendly changelog entry announcing that our API now "
    "streams partial responses.",
    "What are the practical differences between sliding-window attention and "
    "full attention when serving long prompts?",
)
LONG_FILLER = (
    "Record {index}: the operator noted that batch {index} completed with "
    "{tokens} tokens and no retries, and that the scheduler kept the cache "
    "occupancy near {percent} percent throughout the window. "
)


@dataclass(frozen=True, slots=True)
class WorkloadRequest:
    id: str
    category: str
    arrival_ms: float
    prompt_token_ids: list[int]
    max_tokens: int

    def to_json(self) -> dict[str, Any]:
        ttft, tpot = TARGETS[self.category]
        return {
            "id": self.id,
            "arrival_ms": round(self.arrival_ms, 3),
            "prompt_token_ids": self.prompt_token_ids,
            "max_tokens": self.max_tokens,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
        }


def gamma_gaps(
    count: int, rate: float, variation: float, generator: np.random.Generator
) -> np.ndarray:
    """HLS's gamma arrival gaps for one category at a mean `rate` per second."""

    if rate <= 0 or variation <= 0:
        raise ValueError("rate and variation must be positive")
    shape = 1.0 / variation**2
    scale = 1.0 / (rate * shape)
    return generator.gamma(shape, scale, size=count) * 1000.0


def _long_conversation(turns: int, filler_records: int) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a careful assistant that answers from the transcript.",
        }
    ]
    for turn in range(turns):
        body = "".join(
            LONG_FILLER.format(
                index=turn * filler_records + index,
                tokens=512 + 7 * index,
                percent=40 + (index % 50),
            )
            for index in range(filler_records)
        )
        messages.append({"role": "user", "content": f"{body}\nSummarize record {turn}."})
        messages.append(
            {
                "role": "assistant",
                "content": f"Record {turn} completed without retries.",
            }
        )
    messages.append(
        {
            "role": "user",
            "content": "Which records mentioned retries? Answer in one sentence.",
        }
    )
    return messages


def _messages(category: str, index: int) -> list[dict[str, str]]:
    if category == "function_call":
        name, field, value, purpose = TOOLS[index % len(TOOLS)]
        return [
            {"role": "system", "content": FUNCTION_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Available function: {name}({field}) — {purpose}. "
                    f"Please {purpose} where {field} is {value}."
                ),
            },
        ]
    if category == "math":
        return [
            {
                "role": "user",
                "content": MATH_PROBLEMS[index % len(MATH_PROBLEMS)]
                + " Think step by step and end with the numeric answer.",
            }
        ]
    if category == "chat":
        return [{"role": "user", "content": CHAT_PROMPTS[index % len(CHAT_PROMPTS)]}]
    return _long_conversation(turns=2 + index % 3, filler_records=40 + 10 * (index % 4))


MAX_TOKENS = {
    "function_call": 48,
    "chat": 192,
    "math": 160,
    "long_multi_turn": 64,
}
# Later turns of these categories arrive after a gamma think time.
MULTI_TURN = {"chat": (1, 2), "long_multi_turn": (1, 2)}
THINK_SECONDS = 4.0
FOLLOW_UPS = (
    "Can you expand on the second point?",
    "Summarize that in two sentences.",
)
ASSISTANT_REPLY = "Here is a brief answer that continues the conversation."


def render(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Tokenize one conversation with the checkpoint's own chat template.

    `apply_chat_template` returns a mapping, a nested list or a tensor
    depending on the installed defaults; normalize all of them to flat IDs.
    """

    rendered = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    if hasattr(rendered, "keys") and "input_ids" in rendered:
        rendered = rendered["input_ids"]
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    while (
        isinstance(rendered, (list, tuple))
        and rendered
        and isinstance(rendered[0], (list, tuple))
    ):
        rendered = rendered[0]
    if not isinstance(rendered, (list, tuple)) or not rendered:
        raise RuntimeError(f"chat template produced {type(rendered)!r}")
    return [int(value) for value in rendered]


def build_workload(
    tokenizer: Any,
    *,
    count: int,
    rate: float,
    seed: int,
    model: str = "muse-grading",
    checkpoint_revision: str,
    timeout_s: float = 600.0,
    dispatch_slack_ms: float = 250.0,
    max_tokens_scale: float = 1.0,
) -> dict[str, Any]:
    """Render about `count` development requests on a gamma arrival schedule.

    Chat and long multi-turn sessions contribute several requests: a later turn
    extends the previous turn's prompt with a synthetic assistant reply, so the
    schedule contains the shared prefixes the reuse diagnostic needs. Turns are
    delayed by gamma think times and dropped past the arrival window, as HLS
    does.
    """

    generator = np.random.default_rng(seed)
    window_ms = 1000.0 * count / rate
    categories: list[str] = []
    for category, share in MIX:
        turns = 1
        if category in MULTI_TURN:
            low, high = MULTI_TURN[category]
            turns = 1 + (low + high) / 2
        sessions = max(1, round(count * share / turns))
        categories.extend([category] * sessions)
    generator.shuffle(categories)

    counters: dict[str, int] = {}
    arrival = 0.0
    requests: list[WorkloadRequest] = []
    for index, category in enumerate(categories):
        position = counters.get(category, 0)
        counters[category] = position + 1
        arrival += float(gamma_gaps(1, rate, VARIATION[category], generator)[0])
        if arrival > window_ms:
            break
        messages = _messages(category, position)
        follow_ups = 0
        if category in MULTI_TURN:
            low, high = MULTI_TURN[category]
            follow_ups = int(generator.integers(low, high + 1))
        turn_time = arrival
        for turn in range(follow_ups + 1):
            if turn:
                messages = [
                    *messages,
                    {"role": "assistant", "content": ASSISTANT_REPLY},
                    {"role": "user", "content": FOLLOW_UPS[(turn - 1) % len(FOLLOW_UPS)]},
                ]
                think = float(
                    gamma_gaps(1, 1.0 / THINK_SECONDS, 1.0, generator)[0]
                )
                turn_time += think
                # HLS drops turns that would arrive after the window.
                if turn_time > window_ms:
                    break
            requests.append(
                WorkloadRequest(
                    id=f"dev-{index:04d}-t{turn}-{category}",
                    category=category,
                    arrival_ms=turn_time,
                    prompt_token_ids=render(tokenizer, messages),
                    max_tokens=max(1, round(MAX_TOKENS[category] * max_tokens_scale)),
                )
            )
    requests.sort(key=lambda request: request.arrival_ms)
    return {
        "version": 1,
        "model": model,
        "checkpoint_revision": checkpoint_revision,
        "stop_token_ids": list(STOP_TOKEN_IDS),
        "timeout_s": timeout_s,
        "dispatch_slack_ms": dispatch_slack_ms,
        "requests": [request.to_json() for request in requests],
    }


def write_workload(path: str | Path, workload: dict[str, Any]) -> str:
    raw = json.dumps(workload, indent=2).encode() + b"\n"
    Path(path).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def summarize(workload: dict[str, Any]) -> dict[str, Any]:
    lengths = [len(row["prompt_token_ids"]) for row in workload["requests"]]
    categories: dict[str, int] = {}
    for row in workload["requests"]:
        categories[row["id"].rsplit("-", 1)[-1]] = (
            categories.get(row["id"].rsplit("-", 1)[-1], 0) + 1
        )
    window = workload["requests"][-1]["arrival_ms"] / 1000.0 if lengths else 0.0
    return {
        "requests": len(lengths),
        "categories": categories,
        "window_s": round(window, 2),
        "offered_rate": round(len(lengths) / window, 3) if window else None,
        "prompt_tokens_total": sum(lengths),
        "prompt_tokens_min": min(lengths, default=0),
        "prompt_tokens_median": int(np.median(lengths)) if lengths else 0,
        "prompt_tokens_max": max(lengths, default=0),
        "max_tokens_total": sum(row["max_tokens"] for row in workload["requests"]),
    }


__all__ = [
    "MIX",
    "STOP_TOKEN_IDS",
    "TARGETS",
    "VARIATION",
    "WorkloadRequest",
    "build_workload",
    "gamma_gaps",
    "render",
    "summarize",
    "write_workload",
]

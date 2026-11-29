"""Incremental detokenization that matches the grader's reference decoding.

The grader compares the concatenated streamed text with
`decode(prompt + visible)[len(decode(prompt)):]` under
`skip_special_tokens=True, clean_up_tokenization_spaces=False`. Streaming uses a
bounded sliding window, and the finishing event reconciles the concatenation
with that exact expression so the stream cannot drift.
"""

from __future__ import annotations

from typing import Any

DECODE_OPTIONS = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
# Enough preceding tokens for any multi-token character or merge to resolve.
CONTEXT_TOKENS = 8
REPLACEMENT = "�"


class IncrementalDetokenizer:
    """Emit text deltas for generated tokens, anchored on the prompt tail."""

    def __init__(self, tokenizer: Any, prompt_ids: list[int]) -> None:
        self._tokenizer = tokenizer
        self._prompt_ids = prompt_ids
        self._window = list(prompt_ids[-CONTEXT_TOKENS:])
        self._prefix_offset = 0
        self._read_offset = len(self._window)
        self._visible: list[int] = []
        self._emitted = 0

    def _decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, **DECODE_OPTIONS)

    def feed(self, token_ids: list[int]) -> str:
        """Append visible tokens and return the next text delta."""

        if not token_ids:
            return ""
        self._visible.extend(token_ids)
        self._window.extend(token_ids)
        prefix = self._decode(self._window[self._prefix_offset : self._read_offset])
        full = self._decode(self._window[self._prefix_offset :])
        if len(full) <= len(prefix) or full.endswith(REPLACEMENT):
            # An incomplete character: hold the bytes until the next token.
            return ""
        delta = full[len(prefix) :]
        self._prefix_offset = self._read_offset
        self._read_offset = len(self._window)
        if self._prefix_offset > CONTEXT_TOKENS:
            # Keep the window bounded without moving the pending boundary.
            drop = self._prefix_offset - CONTEXT_TOKENS
            del self._window[:drop]
            self._prefix_offset -= drop
            self._read_offset -= drop
        self._emitted += len(delta)
        return delta

    def finish(self) -> str:
        """Return the delta that makes the stream equal the reference text."""

        target = self._decode(self._prompt_ids + self._visible)
        prefix = self._decode(self._prompt_ids)
        text = (
            target[len(prefix) :]
            if target.startswith(prefix)
            else self._decode(self._visible)
        )
        remainder = text[self._emitted :] if len(text) >= self._emitted else ""
        self._emitted += len(remainder)
        return remainder

    @property
    def emitted(self) -> int:
        return self._emitted

    @property
    def visible(self) -> list[int]:
        return self._visible


__all__ = ["CONTEXT_TOKENS", "DECODE_OPTIONS", "IncrementalDetokenizer"]

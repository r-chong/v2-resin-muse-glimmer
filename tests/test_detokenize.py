"""Tests for incremental detokenization against a full reference decode."""

from __future__ import annotations

import random

from muse.detokenize import DECODE_OPTIONS, IncrementalDetokenizer


class ByteLevelTokenizer:
    """A byte-level decoder with special tokens, like the Muse tokenizer.

    IDs below 256 decode to one byte, so multi-byte characters span several
    tokens; IDs at or above 1000 are special and are skipped when requested.
    """

    SPECIAL = 1000

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        payload = bytes(
            value for value in ids if not (skip_special_tokens and value >= self.SPECIAL)
        )
        return payload.decode("utf-8", errors="replace")


def reference_delta(tokenizer, prompt, visible):
    whole = tokenizer.decode(prompt + visible, **DECODE_OPTIONS)
    prefix = tokenizer.decode(prompt, **DECODE_OPTIONS)
    assert whole.startswith(prefix)
    return whole[len(prefix) :]


def run_stream(tokenizer, prompt, generated):
    detokenizer = IncrementalDetokenizer(tokenizer, list(prompt))
    pieces = [detokenizer.feed([token]) for token in generated]
    pieces.append(detokenizer.finish())
    return "".join(pieces)


def test_ascii_stream_matches_reference():
    tokenizer = ByteLevelTokenizer()
    prompt = [72, 101, 108, 108, 111, 1001]
    generated = list(b" world and then some more text")
    assert run_stream(tokenizer, prompt, generated) == reference_delta(
        tokenizer, prompt, generated
    )


def test_multibyte_characters_are_held_until_complete():
    tokenizer = ByteLevelTokenizer()
    prompt = [65, 1002]
    # "é€🙂" split across tokens, one byte per token.
    generated = list("é€🙂 ok".encode())
    streamed = run_stream(tokenizer, prompt, generated)
    assert streamed == reference_delta(tokenizer, prompt, generated)
    assert "�" not in streamed


def test_random_byte_streams_match_reference():
    tokenizer = ByteLevelTokenizer()
    generator = random.Random(20261127)
    alphabet = "aé€🙂 \n z"
    for _ in range(200):
        prompt = [generator.randrange(32, 127) for _ in range(generator.randrange(1, 9))]
        if generator.random() < 0.5:
            prompt.append(1000 + generator.randrange(8))
        text = "".join(generator.choice(alphabet) for _ in range(generator.randrange(1, 24)))
        generated = list(text.encode())
        assert run_stream(tokenizer, prompt, generated) == reference_delta(
            tokenizer, prompt, generated
        )


def test_special_tokens_contribute_no_text():
    tokenizer = ByteLevelTokenizer()
    prompt = [97]
    generated = [98, 1005, 99]
    assert run_stream(tokenizer, prompt, generated) == "bc"

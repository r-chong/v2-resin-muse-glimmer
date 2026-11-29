"""Backend-neutral geometry for the pinned Muse Glimmer 30B checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from resin.models.hf_config import PositiveInt, invalid_dimensions, require_options

SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"

CHECKPOINT_REVISION = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER_REVISION = "c676cce91658f9568aaf264a416211e2782735b7"


@dataclass(frozen=True, slots=True)
class MuseConfig:
    """The text-model geometry the serving runner executes.

    The grader submits token IDs only, so the runner loads the language model
    and skips the checkpoint's vision tower. `layer_types` interleaves three
    sliding layers with one full-attention layer, and the full layers are NoPE
    (`layer_rope_theta == 0`).
    """

    vocab_size: PositiveInt
    hidden_size: PositiveInt
    intermediate_size: PositiveInt
    num_hidden_layers: PositiveInt
    num_attention_heads: PositiveInt
    num_key_value_heads: PositiveInt
    head_dim: PositiveInt
    sliding_window: PositiveInt
    max_position_embeddings: PositiveInt
    rms_norm_eps: float
    post_norm_eps: float
    final_logit_softcapping: float
    qk_scale_factor: float
    output_multiplier: float
    rope_theta: float
    layer_types: tuple[str, ...]
    layer_rope_theta: tuple[float, ...]
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    image_token_id: int
    video_token_id: int

    def __post_init__(self) -> None:
        if invalid := list(invalid_dimensions(self)):
            raise ValueError(f"Muse Glimmer dimensions must be positive: {invalid}")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must contain one item per hidden layer")
        if len(self.layer_rope_theta) != self.num_hidden_layers:
            raise ValueError("layer_rope_theta must contain one item per hidden layer")
        if unsupported := set(self.layer_types) - {SLIDING_ATTENTION, FULL_ATTENTION}:
            raise ValueError(f"unsupported Muse layer types: {sorted(unsupported)}")
        for kind, theta in zip(self.layer_types, self.layer_rope_theta, strict=True):
            # The released checkpoint pairs sliding layers with RoPE and full
            # layers with NoPE. The runner's kernels assume exactly that pairing.
            if (kind == SLIDING_ATTENTION) != (theta != 0):
                raise ValueError("sliding layers must use RoPE and full layers NoPE")
            if theta and theta != self.rope_theta:
                raise ValueError("per-layer RoPE theta must match the global theta")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be divisible by KV heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")
        if min(self.rms_norm_eps, self.post_norm_eps) <= 0:
            raise ValueError("norm epsilons must be positive")
        if self.final_logit_softcapping <= 0 or self.qk_scale_factor <= 0:
            raise ValueError("softcapping and the QK scale factor must be positive")
        if not self.eos_token_ids:
            raise ValueError("eos_token_ids must not be empty")

    @property
    def local_layer_count(self) -> int:
        return self.layer_types.count(SLIDING_ATTENTION)

    @property
    def global_layer_count(self) -> int:
        return self.layer_types.count(FULL_ATTENTION)

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def attention_scale(self) -> float:
        """FlashInfer `sm_scale`; the 3.87 QK factor is folded into Q itself."""

        return self.head_dim**-0.5

    @property
    def history_blocks_per_parent(self) -> int:
        """Pack full-attention pages into a slab sized for one sliding page."""

        local, full = self.local_layer_count, self.global_layer_count
        if not full or local % full:
            raise ValueError("sliding/full layer counts do not share a slab")
        return local // full

    @property
    def layer_slots(self) -> tuple[int, ...]:
        """Per-layer index inside its own (sliding or full) cache tensor."""

        local = full = 0
        slots = []
        for kind in self.layer_types:
            if kind == SLIDING_ATTENTION:
                slots.append(local)
                local += 1
            else:
                slots.append(full)
                full += 1
        return tuple(slots)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> MuseConfig:
        if config.get("model_type") != "muse_glimmer":
            raise ValueError(
                f"expected a Muse Glimmer checkpoint, got {config.get('model_type')!r}"
            )
        text = config.get("text_config") or {}
        if text.get("model_type") != "muse_glimmer_text":
            raise ValueError("checkpoint is missing a Muse Glimmer text configuration")
        require_options(
            text,
            {
                "attention_bias": False,
                "attention_dropout": 0.0,
                "hidden_activation": "silu",
                "tie_word_embeddings": False,
            },
            "Muse Glimmer text",
        )
        rope = text.get("rope_parameters") or {}
        if rope.get("rope_type") != "default":
            raise ValueError("Muse Glimmer requires default RoPE")
        eos = text.get("eos_token_id")
        eos_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())
        return cls(
            vocab_size=text["vocab_size"],
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            num_hidden_layers=text["num_hidden_layers"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            sliding_window=text["sliding_window"],
            max_position_embeddings=text["max_position_embeddings"],
            rms_norm_eps=text.get("rms_norm_eps", 1e-5),
            post_norm_eps=text.get("post_norm_eps", 1e-8),
            final_logit_softcapping=text.get("final_logit_softcapping", 20.0),
            qk_scale_factor=text.get("qk_scale_factor", 3.87),
            output_multiplier=text.get("output_multiplier", 0.19611613513818404),
            rope_theta=rope["rope_theta"],
            layer_types=tuple(text["layer_types"]),
            layer_rope_theta=tuple(float(value) for value in text["layer_rope_theta"]),
            eos_token_ids=eos_ids or (200001, 200008),
            # Generation pads with 200018; embedding rows for media placeholders
            # are never read because the serving path is token-only.
            pad_token_id=text.get("pad_token_id") or 200018,
            image_token_id=config.get("image_token_id", 200092),
            video_token_id=config.get("video_token_id", 200091),
        )


__all__ = [
    "CHECKPOINT_REVISION",
    "DRAFTER_REVISION",
    "FULL_ATTENTION",
    "MuseConfig",
    "SLIDING_ATTENTION",
]

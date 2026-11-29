"""Checkpoint-shaped BF16 modules for the Muse Glimmer text model.

Only the language model is built: the grader submits token IDs, so the
checkpoint's vision tower, adapter and projection are never loaded and their
weights never occupy device memory.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from muse.config import SLIDING_ATTENTION, MuseConfig
from muse.kernels import rms_norm, softcap_, swiglu


class MuseNorm(nn.Module):
    """RMS norm whose FP32 multiplier is `offset + weight`.

    Muse's centered norms apply `1 + weight` and its final norm applies
    `weight`; both multiply in FP32 before one rounding to BF16, so the
    prepared scale stays in FP32 instead of a rounded `1 + weight` in BF16.
    """

    scale: Tensor | None

    def __init__(self, width: int, eps: float, *, offset: float = 1.0) -> None:
        super().__init__()
        self.width = width
        self.eps = eps
        self.offset = offset
        self.weight = nn.Parameter(torch.zeros(width, dtype=torch.bfloat16))
        self.register_buffer("scale", None, persistent=False)

    def materialize(self) -> None:
        weight = cast(Tensor, self.weight)
        self.scale = (self.offset + weight.float()).contiguous()
        self.register_parameter("weight", None)

    def forward(self, hidden: Tensor, residual: Tensor | None = None) -> Tensor:
        if self.scale is None:
            raise RuntimeError("norm scale must be materialized before inference")
        return rms_norm(hidden, self.scale, self.eps, residual=residual)


class MuseScalelessNorm(nn.Module):
    """Weightless RMS norm used on the embedding output."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, hidden: Tensor) -> Tensor:
        return rms_norm(hidden, None, self.eps)


class MuseAttention(nn.Module):
    """Gated GQA with QK norm; packs Q/K/V and the output gate into one GEMM."""

    def __init__(self, config: MuseConfig, layer_index: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_index]
        self.is_local = self.layer_type == SLIDING_ATTENTION
        self.cache_slot = config.layer_slots[layer_index]
        heads = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        kwargs = {"bias": False, "dtype": torch.bfloat16}
        self.q_proj = nn.Linear(config.hidden_size, heads, **kwargs)
        self.k_proj = nn.Linear(config.hidden_size, kv, **kwargs)
        self.v_proj = nn.Linear(config.hidden_size, kv, **kwargs)
        self.gate_proj = nn.Linear(config.hidden_size, heads, **kwargs)
        self.o_proj = nn.Linear(heads, config.hidden_size, **kwargs)
        self.packed_proj: nn.Linear | None = None
        self.gate_offset = heads + 2 * kv

    def pack_projections(self) -> None:
        if self.packed_proj is not None:
            raise RuntimeError("attention projections were already packed")
        parts = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        weight = torch.cat([part.weight for part in parts])
        packed = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        packed.weight = nn.Parameter(weight, requires_grad=False)
        self.packed_proj = packed
        del self.q_proj, self.k_proj, self.v_proj, self.gate_proj

    def project(self, hidden: Tensor) -> Tensor:
        if self.packed_proj is None:
            raise RuntimeError("attention projections must be packed before inference")
        return self.packed_proj(hidden)


class MuseMLP(nn.Module):
    """SwiGLU feed-forward; packs the gate and up projections into one GEMM."""

    def __init__(self, config: MuseConfig) -> None:
        super().__init__()
        kwargs = {"bias": False, "dtype": torch.bfloat16}
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, **kwargs
        )
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, **kwargs)
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, **kwargs
        )
        self.packed_proj: nn.Linear | None = None

    def pack_projections(self) -> None:
        if self.packed_proj is not None:
            raise RuntimeError("feed-forward projections were already packed")
        weight = torch.cat([self.gate_proj.weight, self.up_proj.weight])
        packed = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        packed.weight = nn.Parameter(weight, requires_grad=False)
        self.packed_proj = packed
        del self.gate_proj, self.up_proj

    def forward(self, hidden: Tensor) -> Tensor:
        if self.packed_proj is None:
            raise RuntimeError("feed-forward must be packed before inference")
        packed = self.packed_proj(hidden)
        activated = swiglu(
            packed,
            torch.empty(
                (packed.shape[0], self.intermediate_size),
                dtype=packed.dtype,
                device=packed.device,
            ),
        )
        return self.down_proj(activated)


class MuseDecoderLayer(nn.Module):
    NORMS = (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    )

    def __init__(self, config: MuseConfig, layer_index: int) -> None:
        super().__init__()
        self.self_attn = MuseAttention(config, layer_index)
        self.mlp = MuseMLP(config)
        self.input_layernorm = MuseNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MuseNorm(
            config.hidden_size, config.post_norm_eps
        )
        self.pre_feedforward_layernorm = MuseNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_feedforward_layernorm = MuseNorm(
            config.hidden_size, config.post_norm_eps
        )

    def prepare(self) -> None:
        """Pack this layer's projections and lower its norm scales to FP32.

        Called per layer during loading so the packed copies never coexist with
        more than one layer's unpacked weights.
        """

        self.self_attn.pack_projections()
        self.mlp.pack_projections()
        for name in self.NORMS:
            cast(MuseNorm, getattr(self, name)).materialize()


class MuseNormedEmbedding(nn.Module):
    """Embedding lookup followed by Muse's weightless embedding norm."""

    def __init__(self, config: MuseConfig) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(config.vocab_size, config.hidden_size, dtype=torch.bfloat16)
        )
        self.embed_norm = MuseScalelessNorm(config.rms_norm_eps)

    def raw(self, token_ids: Tensor) -> Tensor:
        """Unnormalized rows, as the DFlash drafter consumes them."""

        return F.embedding(token_ids, self.weight)

    def forward(self, token_ids: Tensor) -> Tensor:
        return self.embed_norm(self.raw(token_ids))


class MuseTextModel(nn.Module):
    def __init__(self, config: MuseConfig) -> None:
        super().__init__()
        self.embed_tokens = MuseNormedEmbedding(config)
        self.layers = cast(
            Sequence[MuseDecoderLayer],
            nn.ModuleList(
                MuseDecoderLayer(config, index)
                for index in range(config.num_hidden_layers)
            ),
        )
        self.norm = MuseNorm(config.hidden_size, config.rms_norm_eps, offset=0.0)


class _ModelContainer(nn.Module):
    def __init__(self, config: MuseConfig) -> None:
        super().__init__()
        self.language_model = MuseTextModel(config)


class MuseGlimmerForServing(nn.Module):
    """The language-model subset of `MuseGlimmerForConditionalGeneration`."""

    def __init__(self, config: MuseConfig) -> None:
        super().__init__()
        self.config = config
        self.model = _ModelContainer(config)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16
        )

    @property
    def language_model(self) -> MuseTextModel:
        return self.model.language_model

    def prepare_shared(self) -> None:
        """Lower the parameters that do not belong to a decoder layer."""

        language = self.language_model
        language.embed_tokens.weight.requires_grad_(False)
        language.norm.materialize()

    def prepare(self) -> None:
        """Pack projections and lower every norm scale to FP32."""

        self.prepare_shared()
        for layer in self.language_model.layers:
            layer.prepare()

    def embed_tokens(self, token_ids: Tensor) -> Tensor:
        return self.language_model.embed_tokens(token_ids)

    def logits(self, hidden: Tensor) -> Tensor:
        logits = F.linear(hidden, self.lm_head.weight)
        return softcap_(
            logits, self.config.output_multiplier, self.config.final_logit_softcapping
        )


__all__ = [
    "MuseAttention",
    "MuseDecoderLayer",
    "MuseGlimmerForServing",
    "MuseMLP",
    "MuseNorm",
    "MuseTextModel",
]

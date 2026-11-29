"""DFlash block-diffusion drafter for Muse Glimmer's speculative track.

The pinned drafter (`meta-models/Muse-Glimmer-30B-assistant`) denoises a block
of `block_size` slots in one forward pass. Slot 0 carries the last accepted
("anchor") token and the remaining slots start as the mask token, so one pass
proposes `block_size - 1` tokens. Every layer attends bidirectionally over
`[context; window]`, where the context is a projection of the target model's
hidden states at `target_layer_ids`, identical for every layer.

The drafter owns no embedding and no output head: `noise_embeds` come from the
target's input embedding and draft logits come from the target's `lm_head`,
which is why this module takes both from the serving model.

Correctness never depends on draft quality. The runner accepts a draft only
where it equals the target's own greedy token, so a cold, truncated or
mis-conditioned context costs acceptance rate and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from resin.backend.safetensors import SafetensorReader, indexed_tensor_files
from resin.backend.torch import use_default_dtype
from resin.models.hf_config import PositiveInt, invalid_dimensions


@dataclass(frozen=True, slots=True)
class DrafterConfig:
    """Geometry of the pinned DFlash drafter."""

    hidden_size: PositiveInt
    intermediate_size: PositiveInt
    num_hidden_layers: PositiveInt
    num_attention_heads: PositiveInt
    num_key_value_heads: PositiveInt
    head_dim: PositiveInt
    sliding_window: PositiveInt
    rope_theta: float
    rms_norm_eps: float
    block_size: PositiveInt
    mask_token_id: int
    target_layer_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if invalid := list(invalid_dimensions(self)):
            raise ValueError(f"drafter dimensions must be positive: {invalid}")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be a multiple of key/value heads")
        if self.block_size < 2:
            raise ValueError("block_size must leave at least one draft slot")
        if self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a valid token ID")

    @property
    def draft_tokens(self) -> int:
        """Slots the drafter fills: the block minus its anchor."""

        return self.block_size - 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DrafterConfig":
        rope = raw.get("rope_parameters") or {}
        layer_types = raw.get("layer_types") or ()
        if set(layer_types) != {"sliding_attention"}:
            raise ValueError(
                "this drafter build expects every layer to slide; "
                f"got {sorted(set(layer_types))}"
            )
        return cls(
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw["head_dim"],
            sliding_window=raw["sliding_window"],
            rope_theta=float(rope.get("rope_theta", 500000.0)),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            block_size=raw["block_size"],
            mask_token_id=int(raw["mask_token_id"]),
            target_layer_ids=tuple(int(index) for index in raw["target_layer_ids"]),
        )


def rms_norm(hidden: Tensor, weight: Tensor, eps: float) -> Tensor:
    """The drafter's plain weighted RMS norm, accumulated in FP32.

    This is the reference's `Exaone4RMSNorm`: no centering offset, one
    rounding back to BF16 after the FP32 multiply.
    """

    promoted = hidden.float()
    scaled = promoted * torch.rsqrt(
        promoted.pow(2).mean(-1, keepdim=True) + eps
    )
    return (weight.float() * scaled).to(hidden.dtype)


class DrafterNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))

    def forward(self, hidden: Tensor) -> Tensor:
        return rms_norm(hidden, cast(Tensor, self.weight), self.eps)


class DrafterAttention(nn.Module):
    """Bidirectional GQA with QK norm over `[context; window]`."""

    def __init__(self, config: DrafterConfig) -> None:
        super().__init__()
        kwargs = {"bias": False, "dtype": torch.bfloat16}
        heads = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, heads, **kwargs)
        self.k_proj = nn.Linear(config.hidden_size, kv, **kwargs)
        self.v_proj = nn.Linear(config.hidden_size, kv, **kwargs)
        self.o_proj = nn.Linear(heads, config.hidden_size, **kwargs)
        self.q_norm = DrafterNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = DrafterNorm(config.head_dim, config.rms_norm_eps)


class DrafterMLP(nn.Module):
    def __init__(self, config: DrafterConfig) -> None:
        super().__init__()
        kwargs = {"bias": False, "dtype": torch.bfloat16}
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, **kwargs
        )
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, **kwargs)
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, **kwargs
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden)) * self.up_proj(hidden)
        )


class DrafterLayer(nn.Module):
    def __init__(self, config: DrafterConfig) -> None:
        super().__init__()
        self.self_attn = DrafterAttention(config)
        self.mlp = DrafterMLP(config)
        self.input_layernorm = DrafterNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DrafterNorm(
            config.hidden_size, config.rms_norm_eps
        )


class DrafterContextProjection(nn.Module):
    """Projects the target's concatenated hidden states to the drafter width."""

    def __init__(self, config: DrafterConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(
            len(config.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.output_norm_enc = DrafterNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, context: Tensor) -> Tensor:
        return self.output_norm_enc(self.fc(context))


class MuseDFlashDrafter(nn.Module):
    """The pinned drafter's module tree, shaped like its checkpoint."""

    def __init__(self, config: DrafterConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = DrafterContextProjection(config)
        self.layers = cast(
            "list[DrafterLayer]",
            nn.ModuleList(
                DrafterLayer(config) for _ in range(config.num_hidden_layers)
            ),
        )
        self.norm = DrafterNorm(config.hidden_size, config.rms_norm_eps)
        self.context_proj: nn.Linear | None = None

    def pack_context_projections(self) -> None:
        """Fuse every layer's K/V projection into one GEMM over the context.

        Context K/V is a per-position function of the projected context, so a
        committed token's entries are computed once, for all five layers, and
        then cached.
        """

        if self.context_proj is not None:
            raise RuntimeError("context projections were already packed")
        parts: list[Tensor] = []
        for layer in self.layers:
            attention = layer.self_attn
            parts.append(cast(Tensor, attention.k_proj.weight))
            parts.append(cast(Tensor, attention.v_proj.weight))
        weight = torch.cat(parts)
        packed = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        packed.weight = nn.Parameter(weight, requires_grad=False)
        self.context_proj = packed


def load_drafter(
    checkpoint: str | Path,
    *,
    device: str | torch.device,
    revision: str | None = None,
) -> tuple[MuseDFlashDrafter, DrafterConfig, dict[str, Any]]:
    """Build the drafter and stream its weights straight to `device`."""

    from muse.checkpoint import read_config, resolve_checkpoint

    root = resolve_checkpoint(checkpoint, revision)
    raw_config = read_config(root)
    config = DrafterConfig.from_dict(raw_config)
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("the DFlash drafter requires a CUDA device")

    with use_default_dtype(torch.bfloat16), torch.device("meta"):
        model = MuseDFlashDrafter(config)

    tensor_files = indexed_tensor_files(root, require_index=False)
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    if missing := sorted(set(expected) - set(tensor_files)):
        raise ValueError(f"drafter checkpoint is missing tensors: {missing[:8]}")
    if unexpected := sorted(set(tensor_files) - set(expected)):
        raise ValueError(
            f"drafter checkpoint has unexpected tensors: {unexpected[:8]}"
        )

    model.to_empty(device=target)
    with torch.inference_mode(), SafetensorReader() as reader:
        parameters = dict(model.named_parameters())
        for key, shape in expected.items():
            source = reader.read(tensor_files[key], key)
            if tuple(source.shape) != shape:
                raise ValueError(f"{key}: expected {shape}, got {tuple(source.shape)}")
            if source.dtype != torch.bfloat16:
                raise ValueError(f"{key}: expected bfloat16, got {source.dtype}")
            parameters[key].copy_(source)
        parameters.clear()
        model.pack_context_projections()
        torch.cuda.synchronize(target)
    model.eval()
    torch.cuda.empty_cache()
    return model, config, raw_config


__all__ = [
    "DrafterConfig",
    "DrafterContextProjection",
    "DrafterLayer",
    "MuseDFlashDrafter",
    "load_drafter",
    "rms_norm",
]

"""Load the pinned Muse Glimmer checkpoint's language model onto one GPU."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import torch

from muse.config import MuseConfig
from muse.model import MuseGlimmerForServing, MuseNorm
from resin.backend.safetensors import SafetensorReader, indexed_tensor_files
from resin.backend.torch import use_default_dtype

# Vision weights the token-only serving path never reads.
VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)


def read_config(root: Path) -> dict[str, Any]:
    return json.loads((root / "config.json").read_text())


def resolve_checkpoint(path: str | Path, revision: str | None = None) -> Path:
    """Resolve a local checkpoint directory, optionally under its revision."""

    root = Path(path).expanduser()
    if revision and root.name != revision and (root / revision).is_dir():
        root = root / revision
    if not root.is_dir():
        raise FileNotFoundError(f"checkpoint directory does not exist: {root}")
    return root.resolve()


def load_model(
    checkpoint: str | Path,
    *,
    device: str | torch.device,
    revision: str | None = None,
) -> tuple[MuseGlimmerForServing, MuseConfig, dict[str, Any]]:
    """Build the BF16 language model and stream its weights to `device`.

    Weights land directly in device memory: the meta-built module tree is
    allocated empty on the GPU, each checkpoint tensor is copied into its
    parameter, and the projections are packed afterwards. Transient packing
    buffers are returned to the driver before the cache is sized.
    """

    root = resolve_checkpoint(checkpoint, revision)
    raw_config = read_config(root)
    config = MuseConfig.from_dict(raw_config)
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("the Muse Glimmer runner requires a CUDA device")

    with use_default_dtype(torch.bfloat16), torch.device("meta"):
        model = MuseGlimmerForServing(config)

    tensor_files = indexed_tensor_files(root, require_index=True)
    expected = {
        key: tuple(value.shape) for key, value in model.state_dict().items()
    }
    if missing := sorted(set(expected) - set(tensor_files)):
        raise ValueError(f"checkpoint is missing tensors: {missing[:8]}")
    unexpected = [
        key
        for key in tensor_files
        if key not in expected and not key.startswith(VISION_PREFIXES)
    ]
    if unexpected:
        raise ValueError(f"checkpoint has unexpected tensors: {sorted(unexpected)[:8]}")

    model.to_empty(device=target)
    layer_keys: dict[int, list[str]] = {}
    shared: list[str] = []
    for key in expected:
        parts = key.split(".")
        if "layers" in parts:
            layer_keys.setdefault(int(parts[parts.index("layers") + 1]), []).append(key)
        else:
            shared.append(key)

    with torch.inference_mode(), SafetensorReader() as reader:

        def fill(keys: list[str], module: torch.nn.Module, prefix: str) -> None:
            parameters = dict(module.named_parameters())
            for key in keys:
                destination = parameters[key[len(prefix) :]]
                source = reader.read(tensor_files[key], key)
                if tuple(source.shape) != expected[key]:
                    raise ValueError(
                        f"{key}: expected {expected[key]}, got {tuple(source.shape)}"
                    )
                if source.dtype != torch.bfloat16:
                    raise ValueError(f"{key}: expected bfloat16, got {source.dtype}")
                destination.copy_(source)
            parameters.clear()

        fill(shared, model, "")
        model.prepare_shared()
        layers = model.language_model.layers
        for index in sorted(layer_keys):
            prefix = f"model.language_model.layers.{index}."
            fill(layer_keys[index], layers[index], prefix)
            # Pack immediately so only one layer's unpacked weights are live.
            layers[index].prepare()
        torch.cuda.synchronize(target)
    model.eval()
    # Packing allocated temporary copies; hand that memory back so the cache
    # budget sees the real post-load free space.
    torch.cuda.empty_cache()
    for module in model.modules():
        if isinstance(module, MuseNorm) and cast(MuseNorm, module).scale is None:
            raise RuntimeError("a Muse norm scale was not materialized")
    return model, config, raw_config


def model_memory_bytes(model: torch.nn.Module) -> int:
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


__all__ = [
    "VISION_PREFIXES",
    "load_model",
    "model_memory_bytes",
    "read_config",
    "resolve_checkpoint",
]

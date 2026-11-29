"""Persistent compiler caches for Modal runs of the Muse engine.

FlashInfer, Triton, CuTe and QuACK all compile on first use. Repeated runs
reuse the artifacts through one Modal volume. FlashInfer's Ninja build stays on
local scratch and only a completed build tree is archived, so the mounted
filesystem never hosts an in-progress build.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

CACHE_VOLUME = "muse-kernel-cache"
CACHE_MOUNT = "/cache"
# Bump when any compiler, dtype or kernel-shape decision changes.
ABI = "v1-h100-sm90a-py312-cuda13.3.1-torch2.15.0cu132-fi0.7.1-triton3.9.0"
ROOT = f"{CACHE_MOUNT}/{ABI}"
FLASHINFER_BUILD = "/tmp/muse-flashinfer-build"
FLASHINFER_ARCHIVE = f"{ROOT}/flashinfer"

ENV = {
    "CUDA_CACHE_PATH": f"{ROOT}/cuda-driver",
    "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
    "TORCH_CUDA_ARCH_LIST": "9.0a",
    "TRITON_CACHE_DIR": f"{ROOT}/triton",
    "PYTORCH_KERNEL_CACHE_PATH": f"{ROOT}/pytorch-jiterator",
    "TORCH_EXTENSIONS_DIR": f"{ROOT}/torch-extensions",
    "FLASHINFER_WORKSPACE_BASE": FLASHINFER_BUILD,
    "FLASHINFER_CUDA_ARCH_LIST": "9.0a",
    "CUTE_DSL_CACHE_DIR": f"{ROOT}/cute-dsl",
    "CUTE_DSL_ARCH": "sm_90a",
    "QUACK_CACHE_ENABLED": "1",
    "QUACK_CACHE_DIR": f"{ROOT}/quack",
}
_VOLUME_DIRS = (
    "CUDA_CACHE_PATH",
    "TRITON_CACHE_DIR",
    "PYTORCH_KERNEL_CACHE_PATH",
    "TORCH_EXTENSIONS_DIR",
    "CUTE_DSL_CACHE_DIR",
    "QUACK_CACHE_DIR",
)


def prepare(restore: bool = True) -> dict[str, str]:
    """Create cache namespaces and restore FlashInfer's build tree."""

    os.environ.update({key: str(value) for key, value in ENV.items()})
    for key in _VOLUME_DIRS:
        Path(ENV[key]).mkdir(parents=True, exist_ok=True)
    build = Path(FLASHINFER_BUILD)
    build.mkdir(parents=True, exist_ok=True)
    archive = Path(FLASHINFER_ARCHIVE)
    restored = 0
    if restore and archive.is_dir():
        shutil.copytree(archive, build, dirs_exist_ok=True)
        restored = sum(1 for _ in build.rglob("*.so"))
    return {"abi": ABI, "flashinfer_modules_restored": str(restored)}


def publish() -> dict[str, str]:
    """Archive the completed FlashInfer build tree for later runs."""

    build = Path(FLASHINFER_BUILD)
    archive = Path(FLASHINFER_ARCHIVE)
    if not build.is_dir():
        return {"flashinfer_modules_published": "0"}
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(build, archive, dirs_exist_ok=True)
    return {
        "flashinfer_modules_published": str(sum(1 for _ in archive.rglob("*.so")))
    }


__all__ = [
    "ABI",
    "CACHE_MOUNT",
    "CACHE_VOLUME",
    "ENV",
    "FLASHINFER_ARCHIVE",
    "FLASHINFER_BUILD",
    "prepare",
    "publish",
]

"""Lean Modal image for the Muse Glimmer engine built on Resin.

The serving stack comes from `deploy/common-stack.lock` (hash-locked), plus
`blake3` and `maturin`/Rust for building the pinned Resin commit from its
upstream repository.
"""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
# Keep in step with pyproject.toml and scripts/build_env.sh.
RESIN = (
    "resin @ git+https://github.com/ekzhang/resin"
    "@157eb81dbfe39b7b31948c0a2dcc65dcaa65d1a0"
)
SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
RUST_VERSION = "1.100.0"
PYTHON_IGNORE = ("**/__pycache__", "**/*.py[co]")

# The hash-locked serving stack.
STACK_LOCK = ROOT / "deploy" / "common-stack.lock"


def build_image() -> modal.Image:
    return (
        modal.Image.from_registry(
            "nvidia/cuda:13.3.1-devel-ubuntu22.04", add_python="3.12"
        )
        .apt_install("build-essential", "curl", "git", "ninja-build", "pciutils")
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            f"sh -s -- -y --profile minimal --default-toolchain {RUST_VERSION}",
        )
        .env(
            {
                "PATH": f"/root/.cargo/bin:{SYSTEM_PATH}",
                "CUDA_HOME": "/usr/local/cuda",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "MAX_JOBS": "16",
            }
        )
        .pip_install("uv==0.12.5")
        .add_local_file(STACK_LOCK, "/opt/stack/common-stack.lock", copy=True)
        # The serving stack, installed exactly as locked.
        .run_commands(
            "uv pip install --system --no-cache "
            "-r /opt/stack/common-stack.lock --require-hashes"
        )
        # Build requirements for the pinned Resin package.
        .run_commands(
            "uv pip install --system --no-cache blake3==1.0.9 maturin==1.14.1"
        )
        # FlashInfer's prebuilt cubins and JIT cache for the pinned 0.7.1 release;
        # they remove first-request kernel compilation.
        .run_commands(
            "uv pip install --system --no-cache --no-deps "
            "--extra-index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.1",
            "uv pip install --system --no-cache --no-deps "
            "--extra-index-url https://flashinfer.ai/whl/cu130 "
            "flashinfer-jit-cache==0.7.1+cu130",
        )
        # Pinned Resin: Rust scheduler, KV cache pool and metrics, built from
        # the upstream repository. `--no-deps` keeps the locked stack above.
        .run_commands(
            f'uv pip install --system --no-cache --no-build-isolation --no-deps "{RESIN}"'
        )
    )


# Engine source stays out of the image layers so edits do not trigger rebuilds.
def serving_image() -> modal.Image:
    return build_image().add_local_python_source("muse", "deploy")

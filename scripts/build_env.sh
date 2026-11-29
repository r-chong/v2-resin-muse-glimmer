#!/usr/bin/env bash
# Install the hash-locked serving stack, the pinned Resin commit and this package.
#
# Mirrors deploy/image.py. Requires CUDA 13.x, Python 3.12 and network access to
# PyPI and flashinfer.ai. Run from the repository root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUST_VERSION="${RUST_VERSION:-1.100.0}"
PY="${PYTHON:-python3}"
RESIN="resin @ git+https://github.com/ekzhang/resin@157eb81dbfe39b7b31948c0a2dcc65dcaa65d1a0"

command -v uv >/dev/null 2>&1 || "$PY" -m pip install --no-cache-dir uv==0.12.5

# The serving stack, installed exactly as locked.
uv pip install --system --no-cache -r "$ROOT/deploy/common-stack.lock" --require-hashes

# Build requirements for the pinned Resin package.
uv pip install --system --no-cache blake3==1.0.9 maturin==1.14.1

# Prebuilt kernel artifacts for the pinned flashinfer-python 0.7.1 release.
uv pip install --system --no-cache --no-deps \
  --extra-index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.1
uv pip install --system --no-cache --no-deps \
  --extra-index-url https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.1+cu130

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION"
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi

# Build the pinned Resin commit from upstream; --no-deps keeps the locked stack.
# Keep in step with pyproject.toml and deploy/image.py.
uv pip install --system --no-cache --no-build-isolation --no-deps "$RESIN"

# This package, without re-resolving dependencies.
uv pip install --system --no-cache --no-deps -e "$ROOT"

"$PY" - <<'CHECK'
import resin
import muse.runner  # noqa: F401  (imports resin's CUDA backend)
print("resin", resin.__version__)
CHECK

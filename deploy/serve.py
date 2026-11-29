"""Serve the Muse Glimmer engine behind a Modal HTTP endpoint.

    MUSE_PREFIX_CACHE=0 modal deploy deploy/serve.py

The container runs `python -m muse.launch`, the same entry point as the local
submission, so the deployed endpoint and a local launch share one code path.
"""

from __future__ import annotations

import os

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER = "/ckpt/Muse-Glimmer-30B-assistant/c676cce91658f9568aaf264a416211e2782735b7"
PORT = 8000

PREFIX_CACHE = os.environ.get("MUSE_PREFIX_CACHE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DRAFT_TOKENS = int(os.environ.get("MUSE_DRAFT_TOKENS", "0"))
LABEL = "muse-glimmer" + ("-reuse" if PREFIX_CACHE else "")

image = build_image().env(KERNEL_ENV).add_local_python_source("muse", "deploy")
checkpoints = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
app = modal.App(f"muse-serve{'-reuse' if PREFIX_CACHE else ''}", image=image)


@app.function(
    gpu="H100",
    volumes={"/ckpt": checkpoints, CACHE_MOUNT: kernels},
    cpu=16,
    memory=96 * 1024,
    timeout=6 * 60 * 60,
    startup_timeout=30 * 60,
    scaledown_window=5 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=512, target_inputs=256)
@modal.web_server(PORT, startup_timeout=30 * 60, label=LABEL)
def serve() -> None:
    import subprocess
    import sys
    import threading

    from deploy import kernels as kernel_cache

    print(kernel_cache.prepare(), flush=True)
    command = [
        sys.executable,
        "-m",
        "muse.launch",
        "--checkpoint",
        CHECKPOINT,
        "--port",
        str(PORT),
        "--prefix-cache" if PREFIX_CACHE else "--no-prefix-cache",
    ]
    if DRAFT_TOKENS:
        command += [
            "--speculative-draft-tokens",
            str(DRAFT_TOKENS),
            "--drafter",
            DRAFTER,
        ]
    print(f"[serve] {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, env=os.environ.copy())

    def monitor() -> None:
        code = process.wait()
        print(f"[serve] launcher exited with {code}", flush=True)
        os._exit(code or 1)

    threading.Thread(target=monitor, name="muse-launcher-monitor", daemon=True).start()


@app.local_entrypoint()
def main() -> None:
    print(
        f"prefix_cache={PREFIX_CACHE} draft_tokens={DRAFT_TOKENS}\n"
        f"deploy with: modal deploy deploy/serve.py"
    )

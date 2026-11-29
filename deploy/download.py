"""Populate the pinned Muse Glimmer checkpoint and DFlash drafter on a Modal volume.

CPU-only, so it costs no GPU time. Run before any GPU job:
    modal run deploy/download.py
"""

import modal

VOLUME = "muse-checkpoints"
TARGET = "meta-models/Muse-Glimmer-30B"
TARGET_REV = "cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER = "meta-models/Muse-Glimmer-30B-assistant"
DRAFTER_REV = "c676cce91658f9568aaf264a416211e2782735b7"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub[hf_xet]==1.33.0", "hf-xet==1.8.0"
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("muse-download", image=image)


@app.function(volumes={"/ckpt": volume}, timeout=60 * 60, cpu=8.0, memory=16384)
def fetch(repo_id: str, revision: str) -> dict:
    import os
    from pathlib import Path

    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    # The grader's HFReference requires a directory named for the revision.
    root = Path("/ckpt") / repo_id.split("/")[-1] / revision
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(root),
        max_workers=16,
        ignore_patterns=["*.gguf", "*.pth", "original/*"],
    )
    volume.commit()
    files = {p.name: p.stat().st_size for p in sorted(root.iterdir()) if p.is_file()}
    return {"repo_id": repo_id, "revision": revision, "root": str(root), "files": files}


@app.local_entrypoint()
def main():
    for result in fetch.starmap([(TARGET, TARGET_REV), (DRAFTER, DRAFTER_REV)]):
        print(result["root"])
        for name, size in result["files"].items():
            print(f"  {size:>14,}  {name}")

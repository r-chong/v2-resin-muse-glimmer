"""Read the pinned DFlash drafter's structure, as a test reference.

CPU-only. Prints the drafter checkpoint's tensor names, shapes and dtypes and
dumps the pinned `transformers` reference implementation of the assistant
model. The reference source is read here and never imported by the serving
path; `muse/` reimplements the architecture against Resin.
"""

from __future__ import annotations

from pathlib import Path

import modal

from deploy.image import build_image

ROOT = Path(__file__).resolve().parent.parent

image = (
    build_image()
    .pip_install("pytest==9.0.1")
    .add_local_dir(ROOT / "tests", "/opt/tests", copy=True)
    .add_local_python_source("muse", "deploy")
)
ROOT = Path(__file__).resolve().parent.parent
app = modal.App("muse-drafter-probe", image=image)
volume = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)

DRAFTER = "/ckpt/Muse-Glimmer-30B-assistant/c676cce91658f9568aaf264a416211e2782735b7"


@app.function(volumes={"/ckpt": volume}, cpu=4.0, timeout=900)
def tensors() -> str:
    import json

    from safetensors import safe_open

    lines = []
    with safe_open(f"{DRAFTER}/model.safetensors", framework="pt") as handle:
        keys = sorted(handle.keys())
        for key in keys:
            slice_ = handle.get_slice(key)
            lines.append(f"{key}\t{tuple(slice_.get_shape())}\t{slice_.get_dtype()}")
    report = json.dumps({"count": len(keys), "tensors": lines}, indent=1)
    print(report, flush=True)
    return report


@app.function(cpu=2.0, timeout=900)
def reference_source(name: str = "modeling") -> str:
    """Return one pinned transformers source file for the assistant model."""

    from pathlib import Path

    import transformers

    root = Path(transformers.__file__).parent / "models" / "muse_glimmer_assistant"
    if not root.is_dir():
        candidates = sorted(
            p.name for p in (Path(transformers.__file__).parent / "models").iterdir()
            if "muse" in p.name
        )
        return f"NOT FOUND: {root}\ncandidates: {candidates}"
    if name == "list":
        return "\n".join(sorted(p.name for p in root.iterdir()))
    matches = sorted(p for p in root.iterdir() if name in p.name and p.suffix == ".py")
    if not matches:
        return f"no match for {name!r} in {sorted(p.name for p in root.iterdir())}"
    return "\n\n".join(f"### {p.name}\n{p.read_text()}" for p in matches)


@app.local_entrypoint()
def main(what: str = "tensors"):
    print(tensors.remote() if what == "tensors" else reference_source.remote(what))


@app.function(cpu=4.0, timeout=900)
def tests() -> str:
    """Run the repository's test suite inside the serving image."""

    import subprocess

    result = subprocess.run(
        ["python", "-m", "pytest", "-q", "/opt/tests"],
        capture_output=True,
        text=True,
        cwd="/root",
    )
    output = f"exit={result.returncode}\n{result.stdout}\n{result.stderr}"
    print(output, flush=True)
    return output

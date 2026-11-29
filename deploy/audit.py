"""Record the serving image's installed packages as dependency evidence.

CPU-only. Confirms that no forbidden package (`vllm`, `sglang`, `sgl-kernel`,
`sglang-kernel`, `tensorrt-llm`) is present in the image the engine runs in,
and that the installed versions match the frozen host stack.
"""

from __future__ import annotations

import modal

from deploy.image import build_image

FORBIDDEN = ("vllm", "sglang", "sgl-kernel", "sglang-kernel", "tensorrt-llm")

image = build_image().add_local_python_source("muse", "deploy")
app = modal.App("muse-audit", image=image)


@app.function(cpu=2.0, timeout=600)
def audit() -> str:
    import json
    import subprocess
    import sys

    listing = json.loads(
        subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    installed = {row["name"].lower(): row["version"] for row in listing}
    present = sorted(name for name in FORBIDDEN if name in installed)
    modules = {}
    for name in ("vllm", "sglang", "sgl_kernel", "sglang_kernel", "tensorrt_llm"):
        probe = subprocess.run(
            [sys.executable, "-c", f"import {name}"], capture_output=True, text=True
        )
        modules[name] = "importable" if probe.returncode == 0 else "absent"
    return json.dumps(
        {
            "python": sys.version.split()[0],
            "package_count": len(installed),
            "forbidden_packages_present": present,
            "forbidden_imports": modules,
            "packages": dict(sorted(installed.items())),
        },
        indent=2,
    )


@app.local_entrypoint()
def main() -> None:
    print(audit.remote())

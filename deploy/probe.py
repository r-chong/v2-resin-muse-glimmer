"""Build the image and check the pinned stack on one H100."""

from __future__ import annotations

import modal

from deploy.image import serving_image

app = modal.App("muse-probe", image=serving_image())
volume = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)


@app.function(gpu="H100", volumes={"/ckpt": volume}, timeout=1800)
def probe() -> str:
    import json
    import subprocess

    import torch

    import resin

    out: dict = {"resin": resin.__version__, "torch": torch.__version__}
    out["gpu"] = torch.cuda.get_device_name(0)
    out["capability"] = torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info(0)
    out["free_gib"] = round(free / 2**30, 2)
    out["total_gib"] = round(total / 2**30, 2)
    try:
        import flashinfer

        out["flashinfer"] = flashinfer.__version__
    except Exception as error:  # noqa: BLE001
        out["flashinfer_error"] = repr(error)
    for module in ("triton", "transformers", "safetensors", "flash_attn", "cutlass", "quack"):
        try:
            out[module] = __import__(module).__version__
        except Exception as error:  # noqa: BLE001
            out[module] = f"ERR {error!r}"
    out["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,clocks.max.sm,clocks.max.mem,power.limit",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    root = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"
    index = json.load(open(f"{root}/model.safetensors.index.json"))
    names = sorted(index["weight_map"])
    out["tensor_count"] = len(names)
    out["top_level_prefixes"] = sorted({n.split(".")[0] for n in names})
    out["layer0_names"] = sorted(n for n in names if ".layers.0." in n)
    return json.dumps({k: str(v) for k, v in out.items()}, indent=2)


@app.local_entrypoint()
def main():
    import json

    print(probe.remote())

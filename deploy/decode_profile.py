"""Break the decode step into GEMM and non-GEMM time on one H100.

Decode is weight-bandwidth bound, so the useful question is how close a graphed
step gets to the time the projections alone take. This measures the graphed
step, the same batch's projection GEMMs in isolation, and the weight-traffic
floor implied by the GPU's measured bandwidth.
"""

from __future__ import annotations

from pathlib import Path

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

image = build_image().env(KERNEL_ENV).add_local_python_source("muse", "deploy")
checkpoints = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
results = modal.Volume.from_name("muse-results", create_if_missing=True)
app = modal.App("muse-decode-profile", image=image)

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"


@app.function(
    gpu="H100",
    volumes={"/ckpt": checkpoints, CACHE_MOUNT: kernels, "/out": results},
    cpu=16,
    memory=96 * 1024,
    timeout=60 * 60,
)
def profile(
    batch_sizes: str = "1,4,8,16,32,64",
    prompt_tokens: int = 512,
    steps: int = 40,
    prefill_tokens: str = "512,1024,2048,4096",
) -> str:
    import asyncio
    import json
    import time

    import torch

    from deploy import kernels as kernel_cache

    kernel_cache.prepare()

    from muse.runner import MuseGlimmerCudaRunner
    from muse.service import EngineService
    from resin import SamplingParams, SchedulerConfig

    report: dict = {}

    def bandwidth() -> float:
        """Measured achievable HBM read bandwidth, in bytes per second."""

        source = torch.empty(2**30, dtype=torch.uint8, device="cuda")
        destination = torch.empty_like(source)
        for _ in range(3):
            destination.copy_(source)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(20):
            destination.copy_(source)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        del source, destination
        torch.cuda.empty_cache()
        # copy_ reads and writes once each.
        return 2 * 20 * 2**30 / elapsed

    async def run() -> dict:
        report["copy_bandwidth_gbs"] = round(bandwidth() / 1e9, 1)
        started = time.monotonic()
        runner = MuseGlimmerCudaRunner(CHECKPOINT, device="cuda:0", max_num_seqs=64)
        report["load_seconds"] = round(time.monotonic() - started, 2)
        runner.capture_cuda_graphs()
        kernel_cache.publish()
        kernels.commit()

        config = runner.config
        layers = runner.model.language_model.layers
        projection_bytes = sum(
            tensor.numel() * tensor.element_size()
            for layer in layers
            for tensor in (
                layer.self_attn.packed_proj.weight,
                layer.self_attn.o_proj.weight,
                layer.mlp.packed_proj.weight,
                layer.mlp.down_proj.weight,
            )
        ) + runner.model.lm_head.weight.numel() * 2
        report["projection_weight_gib"] = round(projection_bytes / 2**30, 2)
        report["model_gib"] = round(runner.model_memory_bytes / 2**30, 2)

        def time_projections(rows: int) -> float:
            hidden = torch.randn(
                (rows, config.hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            attention = torch.randn(
                (rows, config.num_attention_heads * config.head_dim),
                dtype=torch.bfloat16,
                device="cuda",
            )

            def once() -> None:
                for layer in layers:
                    layer.self_attn.packed_proj(hidden)
                    layer.self_attn.o_proj(attention)
                    layer.mlp(hidden)
                runner.model.logits(hidden)

            with torch.inference_mode():
                for _ in range(3):
                    once()
                torch.cuda.synchronize()
                best = float("inf")
                for _ in range(5):
                    start = time.perf_counter()
                    once()
                    torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - start)
            return best

        service = EngineService(
            runner,
            context_length=runner.context_length,
            max_running_requests=64,
            prefix_cache=False,
            scheduler_config=SchedulerConfig(
                max_batch_tokens=runner.max_batch_tokens,
                prefill_chunk_size=runner.prefill_chunk_size,
            ),
        )
        service.start()

        async def decode_rate(rows: int) -> dict:
            prompts = [
                [200000, 200022, 1556, 200023]
                + [(index * 7919 + step * 104729) % 100000 + 16 for step in range(prompt_tokens)]
                for index in range(rows)
            ]
            streams = []
            for tokens in prompts:
                request_id, state = await service.submit(
                    tokens,
                    SamplingParams(
                        max_output_tokens=steps, stop_token_ids=(), temperature=0.0
                    ),
                )
                streams.append((request_id, state))
            # Drain the first token of every row so the timed window is decode.
            first = time.perf_counter()
            for _request_id, state in streams:
                await state.queue.get()
            prefill_done = time.perf_counter()
            counts = 0
            for _request_id, state in streams:
                while True:
                    _token, finished, _reason = await state.queue.get()
                    counts += 1
                    if finished:
                        break
            finished_at = time.perf_counter()
            for request_id, state in streams:
                try:
                    state.lease.take_result()
                except Exception:  # noqa: BLE001
                    pass
                service.release(request_id)
            decode_seconds = finished_at - prefill_done
            per_row = steps - 1
            return {
                "rows": rows,
                "prefill_seconds": round(prefill_done - first, 4),
                "decode_seconds": round(decode_seconds, 4),
                "step_ms": round(1000 * decode_seconds / per_row, 3),
                "output_tokens_per_second": round(counts / decode_seconds, 1),
            }

        measurements = []
        for rows in (int(value) for value in batch_sizes.split(",")):
            decode = await decode_rate(rows)
            decode["projection_ms"] = round(1000 * time_projections(rows), 3)
            decode["projection_share"] = round(
                decode["projection_ms"] / decode["step_ms"], 3
            )
            measurements.append(decode)
            report["decode"] = measurements

        prefills = []
        for tokens in (int(value) for value in prefill_tokens.split(",")):
            prompt = [200000, 200022, 1556, 200023] + [
                (step * 104729) % 100000 + 16 for step in range(tokens - 4)
            ]
            start = time.perf_counter()
            request_id, state = await service.submit(
                prompt,
                SamplingParams(max_output_tokens=1, stop_token_ids=(), temperature=0.0),
            )
            while True:
                _token, finished, _reason = await state.queue.get()
                if finished:
                    break
            elapsed = time.perf_counter() - start
            try:
                state.lease.take_result()
            except Exception:  # noqa: BLE001
                pass
            service.release(request_id)
            prefills.append(
                {
                    "prompt_tokens": tokens,
                    "ttft_ms": round(1000 * elapsed, 2),
                    "input_tokens_per_second": round(tokens / elapsed, 1),
                }
            )
            report["prefill"] = prefills

        report["bandwidth_floor_ms"] = round(
            1000 * projection_bytes / (report["copy_bandwidth_gbs"] * 1e9 / 2), 3
        )
        kernel_cache.publish()
        kernels.commit()
        await service.close()
        Path("/out/profiles").mkdir(parents=True, exist_ok=True)
        Path("/out/profiles/decode.json").write_text(json.dumps(report, indent=2) + "\n")
        results.commit()
        return report

    try:
        return json.dumps(asyncio.run(run()), indent=2, default=str)
    except Exception:  # noqa: BLE001
        import traceback

        return json.dumps(
            {"report": report, "traceback": traceback.format_exc()}, indent=2, default=str
        )


@app.local_entrypoint()
def main(batch_sizes: str = "1,4,8,16,32,64", steps: int = 40) -> None:
    print(profile.remote(batch_sizes=batch_sizes, steps=steps))

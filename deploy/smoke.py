"""Correctness smoke test for the Muse Glimmer engine on one H100.

Loads the pinned checkpoint, replays the development fixture (`MUSE_SMOKE_FIXTURE`)
through the grader's streaming client (`MUSE_GRADER_DIR`), and checks the
served tokens, text, finish reason and usage against the fixture's verified
reference. Also covers EOS, concurrency and cached-versus-fresh parity.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

ROOT = Path(__file__).resolve().parent.parent
GRADER = Path(os.environ.get("MUSE_GRADER_DIR", "/shared/bench/muse_grader"))
FIXTURE = Path(
    os.environ.get("MUSE_SMOKE_FIXTURE", "/shared/fixtures/development-smoke.json")
)

image = (
    build_image()
    .add_local_dir(GRADER, "/opt/grader", copy=True)
    .add_local_file(FIXTURE, "/opt/fixtures/development-smoke.json", copy=True)
    .env(KERNEL_ENV)
    .add_local_python_source("muse", "deploy")
)
volume = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
app = modal.App("muse-smoke", image=image)

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"


@app.function(
    gpu="H100",
    volumes={"/ckpt": volume, CACHE_MOUNT: kernels},
    cpu=16,
    memory=64 * 1024,
    timeout=60 * 60,
)
def smoke(
    prefix_cache: bool = False,
    prefill_chunk_size: int = 4096,
    max_num_seqs: int = 64,
    long_tokens: int = 96,
) -> str:
    import asyncio
    import json
    import sys
    import time

    import torch

    sys.path.insert(0, "/opt/grader")

    from deploy import kernels as kernel_cache

    report_kernels = kernel_cache.prepare()

    from muse.detokenize import DECODE_OPTIONS
    from muse.server import CompletionServer, load_tokenizer, serve
    from muse.service import EngineService
    from resin import SamplingParams, SchedulerConfig

    report: dict = {"kernels": report_kernels}

    async def run() -> dict:
        from muse.runner import MuseGlimmerCudaRunner

        started = time.monotonic()
        runner = MuseGlimmerCudaRunner(
            CHECKPOINT,
            device="cuda:0",
            prefill_chunk_size=prefill_chunk_size,
            max_num_seqs=max_num_seqs,
        )
        report["load_seconds"] = round(time.monotonic() - started, 2)
        report["model_gib"] = round(runner.model_memory_bytes / 2**30, 2)
        report["cache_slabs"] = runner.cache_parent_capacity
        report["cache_gib"] = round(
            runner.cache_capacity_plan.allocation_bytes / 2**30, 2
        )
        report["sliding_page_capacity"] = runner.local_graph_page_capacity

        graph_started = time.monotonic()
        stats = runner.capture_cuda_graphs()
        report["graph_seconds"] = round(time.monotonic() - graph_started, 2)
        report["graph_shapes"] = {
            mode: value.get("captured_shapes") for mode, value in stats.items()
        }

        service = EngineService(
            runner,
            context_length=runner.context_length,
            max_running_requests=max_num_seqs,
            prefix_cache=prefix_cache,
            scheduler_config=SchedulerConfig(
                max_batch_tokens=runner.max_batch_tokens,
                prefill_chunk_size=runner.prefill_chunk_size,
            ),
        )
        service.start()

        fixture = json.loads(Path("/opt/fixtures/development-smoke.json").read_text())
        case = fixture["requests"][0]
        prompt = case["prompt_token_ids"]
        expected = case["expected_completion"]

        async def generate(tokens, limit, stops=(200001, 200008)):
            request_id, state = await service.submit(
                tokens,
                SamplingParams(
                    max_output_tokens=limit, stop_token_ids=stops, temperature=0.0
                ),
            )
            ids, reason = [], None
            while True:
                token, finished, finish_reason = await state.queue.get()
                ids.append(token)
                if finished:
                    reason = finish_reason
                    break
            try:
                committed = list(state.lease.take_result())
            except Exception as error:  # noqa: BLE001
                committed = f"ERR {error!r}"
            service.release(request_id)
            return ids, reason, committed

        # 1. Direct Engine greedy decode against the fixture's reference tokens.
        ids, reason, committed = await generate(prompt, case["max_tokens"])
        report["engine"] = {
            "token_ids": ids,
            "expected_token_ids": expected["token_ids"],
            "match": ids == expected["token_ids"],
            "finish_reason": reason,
            "committed_equals_events": committed == ids,
            "committed": committed if committed != ids else "same",
        }

        # 2. A longer greedy continuation, to exercise many decode steps.
        long_ids, long_reason, _ = await generate(prompt, long_tokens)
        tokenizer = load_tokenizer(CHECKPOINT)
        report["long"] = {
            "count": len(long_ids),
            "finish_reason": long_reason,
            "prefix_matches": long_ids[: len(expected["token_ids"])]
            == expected["token_ids"],
            "text": tokenizer.decode(long_ids, **DECODE_OPTIONS),
        }

        # 3. Concurrency: the same prompt in a batch must give the same tokens.
        batch = await asyncio.gather(
            *(generate(prompt, case["max_tokens"]) for _ in range(8))
        )
        report["concurrent"] = {
            "all_match": all(row[0] == expected["token_ids"] for row in batch)
        }

        # 4. EOS behaviour with a deliberately small stop set.
        stop_ids, stop_reason, _ = await generate(prompt, 512, stops=(200001, 200008))
        report["eos"] = {
            "count": len(stop_ids),
            "finish_reason": stop_reason,
            "last_token": stop_ids[-1] if stop_ids else None,
        }

        # 5. The real streaming client and SSE parser from the grader.
        import grader

        server = CompletionServer(
            service,
            tokenizer,
            max_prompt_tokens=min(16384, runner.context_length),
            max_output_tokens=min(16384, runner.context_length),
        )
        http = await serve(server, host="127.0.0.1", port=8111)
        workload = grader.Workload.load("/opt/fixtures/development-smoke.json")
        rows = await grader.replay(
            workload, "http://127.0.0.1:8111/v1/completions"
        )
        row = rows[0]
        checked = {}
        try:
            output = grader.token_ids(row.get("token_ids"), "output", nonempty=True)
            grader.check_completion(
                workload.requests[0],
                workload,
                output,
                row.get("finish_reason"),
                row.get("usage"),
            )
            checked["contract"] = "ok"
        except Exception as error:  # noqa: BLE001
            checked["contract"] = f"ERR {error!r}"
        checked.update(
            token_ids=list(row.get("token_ids") or []),
            text=row.get("text"),
            expected_text=expected["text"],
            text_match=row.get("text") == expected["text"],
            token_match=list(row.get("token_ids") or []) == expected["token_ids"],
            finish_reason=row.get("finish_reason"),
            usage=row.get("usage"),
            usage_match=row.get("usage") == expected["usage"],
            error=row.get("error"),
            ttft_ms=round(row["first_ms"] - row["sent_ms"], 2)
            if "first_ms" in row
            else None,
        )
        report["replay"] = checked

        # 6. Decode-rate probe: 32 concurrent 128-token generations.
        probe_started = time.monotonic()
        probe = await asyncio.gather(
            *(
                generate(prompt + [(index * 977) % 100000 + 16], 128, stops=())
                for index in range(32)
            )
        )
        elapsed = time.monotonic() - probe_started
        produced = sum(len(row[0]) for row in probe)
        report["decode_probe"] = {
            "requests": len(probe),
            "tokens": produced,
            "seconds": round(elapsed, 3),
            "tokens_per_second": round(produced / elapsed, 1),
        }
        report["engine_metrics"] = str(service.engine.metrics_snapshot())[:600]
        report["kernels"] |= kernel_cache.publish()
        kernels.commit()

        await http.cleanup()
        await service.close()
        torch.cuda.synchronize()
        return report

    try:
        return json.dumps(asyncio.run(run()), indent=2, default=str)
    except Exception:  # noqa: BLE001
        import traceback

        return json.dumps(
            {"report": report, "traceback": traceback.format_exc()},
            indent=2,
            default=str,
        )


@app.local_entrypoint()
def main(prefix_cache: bool = False, prefill_chunk_size: int = 4096):
    print(smoke.remote(prefix_cache=prefix_cache, prefill_chunk_size=prefill_chunk_size))

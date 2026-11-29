"""Verify the DFlash speculative path against target-only decode on one H100.

The decisive check runs both modes in one process against one loaded
checkpoint: generate with the drafter detached, then generate the same prompts
with it attached. Exact verification makes the emitted tokens target-greedy, so
the two token sequences must agree; the first divergence localizes a bug in
drafting, verification, acceptance, commit or cache addressing.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(
    os.environ.get("MUSE_SMOKE_FIXTURE", "/shared/fixtures/development-smoke.json")
)

image = (
    build_image()
    .add_local_file(FIXTURE, "/opt/fixtures/development-smoke.json", copy=True)
    .env(KERNEL_ENV)
    .add_local_python_source("muse", "deploy")
)
checkpoints = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
results = modal.Volume.from_name("muse-results", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
app = modal.App("muse-speculate-check", image=image)

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER = "/ckpt/Muse-Glimmer-30B-assistant/c676cce91658f9568aaf264a416211e2782735b7"
VOLUMES = {"/ckpt": checkpoints, "/out": results, CACHE_MOUNT: kernels}


@app.function(gpu="H100", volumes=VOLUMES, cpu=16, memory=96 * 1024, timeout=60 * 60)
def check(
    tokens: int = 128,
    concurrency: int = 4,
    draft_tokens: int = 15,
    context_tokens: int = 1024,
    max_num_seqs: int = 16,
    sweep: int = 0,
) -> str:
    import asyncio
    import json
    import time

    import torch

    from deploy import kernels as kernel_cache

    report: dict = {"kernels": kernel_cache.prepare()}

    from muse.service import EngineService
    from resin import SamplingParams, SchedulerConfig

    async def run() -> dict:
        from muse.runner import MuseGlimmerCudaRunner

        started = time.monotonic()
        runner = MuseGlimmerCudaRunner(
            CHECKPOINT,
            device="cuda:0",
            max_num_seqs=max_num_seqs,
            speculative_draft_tokens=draft_tokens,
            drafter=DRAFTER,
            drafter_context_tokens=context_tokens,
        )
        report["load_seconds"] = round(time.monotonic() - started, 2)
        report["model_gib"] = round(runner.model_memory_bytes / 2**30, 2)
        report["drafter_context_gib"] = round(
            runner.drafter_context_bytes / 2**30, 3
        )
        report["cache_gib"] = round(
            runner.cache_capacity_plan.allocation_bytes / 2**30, 2
        )
        report["cache_slabs"] = runner.cache_parent_capacity
        report["draft_tokens"] = runner.speculative_draft_tokens

        service = EngineService(
            runner,
            context_length=runner.context_length,
            max_running_requests=max_num_seqs,
            prefix_cache=False,
            scheduler_config=SchedulerConfig(
                max_batch_tokens=runner.max_batch_tokens,
                prefill_chunk_size=runner.prefill_chunk_size,
            ),
        )
        service.start()

        fixture = json.loads(Path("/opt/fixtures/development-smoke.json").read_text())
        case = fixture["requests"][0]
        prompt = list(case["prompt_token_ids"])
        expected = case["expected_completion"]

        async def generate(
            ids: list[int], limit: int, stops: tuple[int, ...] = (200001, 200008)
        ) -> tuple[list[int], str | None]:
            request_id, state = await service.submit(
                ids,
                SamplingParams(
                    max_output_tokens=limit,
                    stop_token_ids=stops,
                    temperature=0.0,
                ),
            )
            out: list[int] = []
            reason = None
            while True:
                token, finished, finish_reason = await state.queue.get()
                out.append(token)
                if finished:
                    reason = finish_reason
                    break
            service.release(request_id)
            return out, reason

        async def timed(label: str, limit: int) -> dict:
            torch.cuda.synchronize(runner.device)
            start = time.monotonic()
            ids, reason = await generate(prompt, limit)
            torch.cuda.synchronize(runner.device)
            elapsed = time.monotonic() - start
            return {
                "label": label,
                "token_ids": ids,
                "finish_reason": reason,
                "seconds": round(elapsed, 3),
                "tokens_per_second": round(len(ids) / elapsed, 1),
            }

        drafter = runner._block_drafter
        if drafter is None:
            raise RuntimeError("the speculative runner did not build a drafter")

        # Warm both paths so neither measurement pays first-call compilation.
        runner._block_drafter = None
        await generate(prompt, 8)
        runner._block_drafter = drafter
        await generate(prompt, 8)

        # 1. Target-only reference from the very same weights and cache.
        runner._block_drafter = None
        baseline = await timed("target-only", tokens)

        # 2. The speculative path.
        runner._block_drafter = drafter
        before = dict(runner.speculative_stats)
        speculative = await timed("speculative", tokens)
        after = dict(runner.speculative_stats)

        report["baseline"] = baseline
        report["speculative"] = speculative
        report["acceptance"] = {
            key: after[key] - before[key]
            for key in ("blocks", "drafts", "accepted", "emitted")
            if isinstance(after.get(key), int)
        }
        drafts = report["acceptance"].get("drafts", 0)
        report["acceptance"]["acceptance_rate"] = (
            round(report["acceptance"]["accepted"] / drafts, 4) if drafts else 0.0
        )
        report["acceptance"]["tokens_per_block"] = (
            round(report["acceptance"]["emitted"] / report["acceptance"]["blocks"], 3)
            if report["acceptance"].get("blocks")
            else 0.0
        )
        report["speedup_vs_target_only"] = (
            round(baseline["seconds"] / speculative["seconds"], 3)
            if speculative["seconds"]
            else None
        )

        left, right = baseline["token_ids"], speculative["token_ids"]
        divergence = next(
            (
                index
                for index, (a, b) in enumerate(zip(left, right))
                if a != b
            ),
            None,
        )
        report["parity"] = {
            "identical": left == right,
            "first_divergence": divergence if left != right else None,
            "baseline_length": len(left),
            "speculative_length": len(right),
            "context": {
                "baseline": left[max(0, (divergence or 0) - 4) : (divergence or 0) + 4],
                "speculative": right[
                    max(0, (divergence or 0) - 4) : (divergence or 0) + 4
                ],
            }
            if left != right
            else None,
        }
        report["fixture"] = {
            "expected_token_ids": expected["token_ids"],
            "baseline_prefix_match": left[: len(expected["token_ids"])]
            == expected["token_ids"],
            "speculative_prefix_match": right[: len(expected["token_ids"])]
            == expected["token_ids"],
        }

        # 3. A stop token that lands inside a verified block. Every timed
        # replay finishes by length, so this path needs its own test: the
        # engine must truncate the committed prefix at the stop token and
        # report the same tokens the target-only path does.
        stop_index = min(37, max(1, len(baseline["token_ids"]) // 3))
        stop_token = baseline["token_ids"][stop_index]
        stops = (stop_token,)
        runner._block_drafter = None
        stop_reference = await generate(prompt, tokens, stops)
        runner._block_drafter = drafter
        stop_speculative = await generate(prompt, tokens, stops)
        report["stop_inside_block"] = {
            "stop_token": stop_token,
            "stop_position": stop_index,
            "target_only": {
                "token_ids": stop_reference[0],
                "finish_reason": stop_reference[1],
            },
            "speculative": {
                "token_ids": stop_speculative[0],
                "finish_reason": stop_speculative[1],
            },
            "identical": stop_reference == stop_speculative,
            "stops_at_the_stop_token": (
                bool(stop_speculative[0]) and stop_speculative[0][-1] == stop_token
            ),
            "emitted_nothing_after_the_stop": stop_token
            not in stop_speculative[0][:-1],
        }

        # 4. Concurrency: several speculative rows share one verified batch.
        batch = await asyncio.gather(
            *(generate(prompt, tokens) for _ in range(concurrency))
        )
        report["concurrency"] = {
            "rows": concurrency,
            "identical_to_baseline": all(ids == left for ids, _ in batch),
            "lengths": [len(ids) for ids, _ in batch],
        }

        report["speculative_stats"] = dict(runner.speculative_stats)

        if sweep:
            # Two readings of the drafter's contract are plausible from the
            # checkpoint alone, and both only affect draft quality:
            #   * `target_layer_ids` as hidden-state tuple indices (entry k is
            #     the output of layer k-1) or as 0-based layer indices;
            #   * `noise_embeds` as the target's normed input embedding
            #     (`get_input_embeddings()`) or its raw rows.
            # Measure all four against acceptance rate on one loaded model.
            language = runner._model.language_model
            variants = []
            for shift, layer_label in ((1, "tuple-index"), (0, "layer-index")):
                exported = tuple(
                    index - shift for index in runner.drafter_config.target_layer_ids
                )
                if any(
                    index < 0 or index >= runner.config.num_hidden_layers
                    for index in exported
                ):
                    continue
                for embed, embed_label in (
                    (runner._model.embed_tokens, "normed"),
                    (language.embed_tokens.raw, "raw"),
                ):
                    variants.append((layer_label, embed_label, exported, embed))
            measurements = []
            for layer_label, embed_label, exported, embed in variants:
                runner._export_layers = exported
                drafter._embed = embed
                drafter._mask_block = None
                runner._context.clear()
                before_sweep = dict(runner.speculative_stats)
                run = await timed(f"{layer_label}/{embed_label}", sweep)
                after_sweep = dict(runner.speculative_stats)
                drafted = after_sweep["drafts"] - before_sweep["drafts"]
                taken = after_sweep["accepted"] - before_sweep["accepted"]
                emitted = after_sweep["emitted"] - before_sweep["emitted"]
                blocks = after_sweep["blocks"] - before_sweep["blocks"]
                measurements.append(
                    {
                        "layers": layer_label,
                        "exported_layers": list(exported),
                        "embedding": embed_label,
                        "acceptance_rate": round(taken / drafted, 4) if drafted else 0.0,
                        "tokens_per_block": round(emitted / blocks, 3) if blocks else 0.0,
                        "tokens_per_second": run["tokens_per_second"],
                        "matches_baseline": run["token_ids"]
                        == baseline["token_ids"][: len(run["token_ids"])],
                    }
                )
            report["sweep"] = sorted(
                measurements, key=lambda row: -row["acceptance_rate"]
            )
        await service.close()
        Path("/out/speculation").mkdir(parents=True, exist_ok=True)
        Path("/out/speculation/parity.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n"
        )
        results.commit()
        return report

    try:
        out = json.dumps(asyncio.run(run()), indent=2, default=str)
    except Exception:  # noqa: BLE001
        import traceback

        out = json.dumps(
            {"report": report, "traceback": traceback.format_exc()},
            indent=2,
            default=str,
        )
    print(out, flush=True)
    return out


@app.local_entrypoint()
def main(
    tokens: int = 128, concurrency: int = 4, draft_tokens: int = 15, sweep: int = 0
):
    print(
        check.remote(
            tokens=tokens,
            concurrency=concurrency,
            draft_tokens=draft_tokens,
            sweep=sweep,
        )
    )

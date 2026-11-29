"""Launch the Muse Glimmer streaming server.

    python -m muse.launch --checkpoint /path/to/<revision> --port 8000

Speculation and cross-request prefix reuse are selected by flags so the same
build serves every scored configuration; see SUBMISSION.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

from muse.config import CHECKPOINT_REVISION, DRAFTER_REVISION
from muse.plan import DEFAULT_MAX_BATCH_TOKENS, PREFILL_CHUNK_SIZE
from muse.runner import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_NUM_SEQS,
    DRAFTER_CONTEXT_TOKENS,
)
from muse.server import MODEL_ALIAS, CompletionServer, load_tokenizer, serve

WARMUP_PROMPT_TOKENS = 512


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="muse.launch", description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("MUSE_CHECKPOINT"),
        help="local Muse Glimmer checkpoint directory (named for its revision)",
    )
    parser.add_argument("--revision", default=CHECKPOINT_REVISION)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default=MODEL_ALIAS)
    parser.add_argument("--context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    parser.add_argument("--prefill-chunk-size", type=int, default=PREFILL_CHUNK_SIZE)
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=DEFAULT_MAX_BATCH_TOKENS,
        help="tokens per prefill batch, across requests",
    )
    parser.add_argument("--static-memory-fraction", type=float, default=0.93)
    parser.add_argument("--cache-parent-capacity", type=int, default=None)
    parser.add_argument(
        "--cuda-graph-decode", choices=("full", "disabled"), default="full"
    )
    parser.add_argument(
        "--cuda-graph-prefill", choices=("breakable", "disabled"), default="disabled"
    )
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument(
        "--prefix-cache",
        dest="prefix_cache",
        action="store_true",
        help="reuse aligned prompt prefixes across requests",
    )
    reuse.add_argument(
        "--no-prefix-cache",
        dest="prefix_cache",
        action="store_false",
        help="per-request caching only (the headline engine-only configuration)",
    )
    parser.set_defaults(prefix_cache=False)
    parser.add_argument(
        "--speculative-draft-tokens",
        type=int,
        default=0,
        help="DFlash draft tokens per step; 0 serves target-only decoding",
    )
    parser.add_argument("--drafter", default=os.environ.get("MUSE_DRAFTER"))
    parser.add_argument("--drafter-revision", default=DRAFTER_REVISION)
    parser.add_argument(
        "--drafter-context-tokens",
        type=int,
        default=DRAFTER_CONTEXT_TOKENS,
        help="per-sequence target hidden states the drafter may read",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=4,
        help="untimed requests issued before the port opens",
    )
    parser.add_argument("--no-overlap", dest="overlap", action="store_false")
    parser.set_defaults(overlap=True)
    return parser


def build_runner(options: argparse.Namespace):
    from muse.runner import MuseGlimmerCudaRunner

    return MuseGlimmerCudaRunner(
        options.checkpoint,
        device=options.device,
        revision=options.revision,
        prefill_chunk_size=options.prefill_chunk_size,
        max_batch_tokens=options.max_batch_tokens,
        max_num_seqs=options.max_num_seqs,
        context_length=options.context_length,
        cache_parent_capacity=options.cache_parent_capacity,
        static_memory_fraction=options.static_memory_fraction,
        cuda_graph_prefill=options.cuda_graph_prefill,
        cuda_graph_decode=options.cuda_graph_decode,
        speculative_draft_tokens=options.speculative_draft_tokens,
        drafter=options.drafter,
        drafter_revision=options.drafter_revision,
        drafter_context_tokens=options.drafter_context_tokens,
    )


async def warm_up(service, count: int, vocab_size: int) -> None:
    """Exercise prefill, decode and the graph buckets before serving traffic."""

    from resin import SamplingParams

    if count <= 0:
        return
    base = [200000, 200022, 1556, 200023]
    streams = []
    for index in range(count):
        tokens = base + [
            (index * 7919 + step * 104729) % (vocab_size - 1024) + 16
            for step in range(WARMUP_PROMPT_TOKENS)
        ]
        request_id, state = await service.submit(
            tokens,
            SamplingParams(max_output_tokens=24, stop_token_ids=(), temperature=0.0),
        )
        streams.append((request_id, state))
    for request_id, state in streams:
        while True:
            _token, finished, _reason = await state.queue.get()
            if finished:
                break
        try:
            state.lease.take_result()
        except Exception:  # noqa: BLE001
            pass
        service.release(request_id)


async def main_async(options: argparse.Namespace) -> int:
    import torch

    from muse.service import EngineService
    from resin import SchedulerConfig

    started = time.monotonic()
    runner = build_runner(options)
    report = {
        "event": "loaded",
        "seconds": round(time.monotonic() - started, 2),
        "model_gib": round(runner.model_memory_bytes / 2**30, 2),
        "cache_slabs": runner.cache_parent_capacity,
        "cache_gib": round(runner.cache_capacity_plan.allocation_bytes / 2**30, 2),
        "context_length": runner.context_length,
        "prefill_chunk_size": runner.prefill_chunk_size,
        "max_batch_tokens": runner.max_batch_tokens,
        "sliding_page_capacity": runner.local_graph_page_capacity,
    }
    print(json.dumps(report), flush=True)

    graphs = runner.capture_cuda_graphs()
    print(
        json.dumps(
            {
                "event": "graphs",
                "seconds": round(time.monotonic() - started, 2),
                "modes": {
                    mode: stats.get("captured_shapes") for mode, stats in graphs.items()
                },
            },
            default=str,
        ),
        flush=True,
    )

    service = EngineService(
        runner,
        context_length=runner.context_length,
        max_running_requests=options.max_num_seqs,
        prefix_cache=options.prefix_cache,
        enable_overlap=options.overlap,
        scheduler_config=SchedulerConfig(
            max_batch_tokens=runner.max_batch_tokens,
            prefill_chunk_size=runner.prefill_chunk_size,
        ),
    )
    service.start()
    await warm_up(service, options.warmup_requests, runner.config.vocab_size)
    if options.prefix_cache:
        await service.clear_prefix_cache()
    torch.cuda.synchronize(runner.device)

    server = CompletionServer(
        service,
        load_tokenizer(str(runner.checkpoint_path)),
        model=options.model,
        max_prompt_tokens=min(16384, runner.context_length),
        max_output_tokens=min(16384, runner.context_length),
        served_names=(str(runner.checkpoint_path), "muse-glimmer-30b"),
    )
    http = await serve(server, host=options.host, port=options.port)
    print(
        json.dumps(
            {
                "event": "ready",
                "seconds": round(time.monotonic() - started, 2),
                "url": f"http://{options.host}:{options.port}/v1/completions",
                "prefix_cache": options.prefix_cache,
                "speculative_draft_tokens": options.speculative_draft_tokens,
            }
        ),
        flush=True,
    )

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signal_name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signal_name, stop.set)
        except NotImplementedError:  # pragma: no cover - non-POSIX
            pass
    await stop.wait()
    await http.cleanup()
    await service.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    if not options.checkpoint:
        print("--checkpoint or MUSE_CHECKPOINT is required", file=sys.stderr)
        return 2
    if not Path(options.checkpoint).exists():
        print(f"checkpoint not found: {options.checkpoint}", file=sys.stderr)
        return 2
    return asyncio.run(main_async(options))


if __name__ == "__main__":
    raise SystemExit(main())

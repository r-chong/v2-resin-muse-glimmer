"""Development benchmarks and the teacher-forced reference check on Modal.

`bench` starts the engine, replays a generated development workload with the
grader's own streaming client, and stores the trace. `reference` loads the
pinned HF BF16 checkpoint in a separate container and reports the mismatch rate
of a stored trace, which is the gate the scored run applies.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

ROOT = Path(__file__).resolve().parent.parent
GRADER = Path(os.environ.get("MUSE_GRADER_DIR", "/shared/bench/muse_grader"))

def _evaluation_image(*extra: str) -> modal.Image:
    """Serving stack plus the grader sources.

    Every build step has to precede the non-copying `add_local_python_source`
    mount, so extra packages are installed before the engine source is added
    rather than layered onto a finished image.
    """

    stack = build_image().add_local_dir(GRADER, "/opt/grader", copy=True).env(KERNEL_ENV)
    if extra:
        stack = stack.pip_install(*extra)
    return stack.add_local_python_source("muse", "deploy")


image = _evaluation_image()
# `grader.reference.HFReference` loads the checkpoint with `device_map`, which
# transformers routes through `accelerate`. It is a host-side diagnostic, so it
# is added to this evaluation image only and never to the serving stack.
reference_image = _evaluation_image("accelerate==1.13.0")
checkpoints = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
results = modal.Volume.from_name("muse-results", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
app = modal.App("muse-evaluate", image=image)

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER = (
    "/ckpt/Muse-Glimmer-30B-assistant/c676cce91658f9568aaf264a416211e2782735b7"
)
REFERENCE_REVISION = "c4c4605f961877852b89b97478536bb3a26b6fd1"
VOLUMES = {"/ckpt": checkpoints, "/out": results, CACHE_MOUNT: kernels}


@app.function(
    gpu="H100", volumes=VOLUMES, cpu=16, memory=96 * 1024, timeout=90 * 60
)
def bench(
    label: str,
    *,
    rate: float = 1.15,
    count: int = 120,
    seed: int = 42,
    prefix_cache: bool = False,
    prefill_chunk_size: int = 4096,
    max_num_seqs: int = 64,
    max_batch_tokens: int = 0,
    max_tokens_scale: float = 1.0,
    workload_label: str | None = None,
    publish_kernels: bool = True,
    draft_tokens: int = 0,
) -> str:
    import asyncio
    import hashlib
    import sys
    import time

    import torch

    sys.path.insert(0, "/opt/grader")
    from deploy import kernels as kernel_cache

    restore = kernel_cache.prepare()

    from muse.runner import MuseGlimmerCudaRunner
    from muse.server import CompletionServer, load_tokenizer, serve
    from muse.service import EngineService
    from muse.workload import build_workload, summarize, write_workload
    from resin import SchedulerConfig

    report: dict = {"label": label, "kernels": restore}

    async def run() -> dict:
        started = time.monotonic()
        runner = MuseGlimmerCudaRunner(
            CHECKPOINT,
            device="cuda:0",
            prefill_chunk_size=prefill_chunk_size,
            max_num_seqs=max_num_seqs,
            max_batch_tokens=max_batch_tokens or None,
            speculative_draft_tokens=draft_tokens,
            drafter=DRAFTER if draft_tokens else None,
        )
        report["load_seconds"] = round(time.monotonic() - started, 2)
        report["model_gib"] = round(runner.model_memory_bytes / 2**30, 2)
        report["cache_slabs"] = runner.cache_parent_capacity
        report["cache_gib"] = round(
            runner.cache_capacity_plan.allocation_bytes / 2**30, 2
        )
        graph_started = time.monotonic()
        runner.capture_cuda_graphs()
        report["graph_seconds"] = round(time.monotonic() - graph_started, 2)
        if publish_kernels:
            report["kernels"] |= kernel_cache.publish()
            kernels.commit()

        tokenizer = load_tokenizer(CHECKPOINT)
        Path("/out/workloads").mkdir(parents=True, exist_ok=True)
        source = Path(f"/out/workloads/{workload_label or label}.json")
        if workload_label and source.is_file():
            # Reuse an existing schedule so paired runs replay identical input.
            workload = json.loads(source.read_text())
            report["workload_reused_from"] = str(source)
        else:
            workload = build_workload(
                tokenizer,
                count=count,
                rate=rate,
                seed=seed,
                checkpoint_revision=Path(CHECKPOINT).name,
                max_tokens_scale=max_tokens_scale,
            )
        workload_path = f"/out/workloads/{label}.json"
        report["workload_sha256"] = write_workload(workload_path, workload)
        report["workload"] = summarize(workload)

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
        server = CompletionServer(
            service,
            tokenizer,
            max_prompt_tokens=min(16384, runner.context_length),
            max_output_tokens=min(16384, runner.context_length),
        )
        http = await serve(server, host="127.0.0.1", port=8111)

        import grader

        from muse.launch import warm_up

        # Untimed warmup outside the measured window, then a clean cache.
        await warm_up(service, 50, runner.config.vocab_size)
        await service.clear_prefix_cache()
        torch.cuda.synchronize(runner.device)

        loaded = grader.Workload.load(workload_path)
        replay_started = time.monotonic()
        rows = await grader.replay(loaded, "http://127.0.0.1:8111/v1/completions")
        report["replay_seconds"] = round(time.monotonic() - replay_started, 3)
        # `grader.trace_rows` requires a speculation-on trace to declare a
        # drafter digest and a speculation-off trace not to.
        drafter_digest = (
            hashlib.sha256(Path(f"{DRAFTER}/model.safetensors").read_bytes()).hexdigest()
            if draft_tokens
            else None
        )
        trace = grader.make_trace(
            loaded,
            f"muse-resin-{label}",
            "0" * 64,
            "0" * 64,
            "on" if draft_tokens else "off",
            drafter_digest,
            rows,
        )
        Path("/out/traces").mkdir(parents=True, exist_ok=True)
        trace_path = f"/out/traces/{label}.json"
        Path(trace_path).write_text(json.dumps(trace, indent=2) + "\n")
        report["trace_path"] = trace_path
        report["summary"] = _summarize_rows(loaded, rows)
        report["engine_metrics"] = str(service.engine.metrics_snapshot())[:1200]
        report["mode"] = "on" if draft_tokens else "off"
        report["speculation"] = (
            dict(runner.speculative_stats) if draft_tokens else None
        )
        report["prefix_cache_stats"] = service.engine.prefix_cache_stats
        if publish_kernels:
            # Prefill wrappers compile during warmup, after graph capture.
            report["kernels"] |= kernel_cache.publish()
            kernels.commit()
        await http.cleanup()
        await service.close()
        # Persist the report next to the trace: `modal run` can lose a return
        # value to a log timeout, and these numbers are the measurement.
        Path("/out/reports").mkdir(parents=True, exist_ok=True)
        Path(f"/out/reports/{label}.json").write_text(
            json.dumps(report, indent=2, default=str) + "\n"
        )
        results.commit()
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


def _summarize_rows(workload, rows) -> dict:
    import math
    import statistics

    index = {row["id"]: row for row in rows}
    errors = [row["id"] for row in rows if "error" in row]
    measured = []
    for request in workload.requests:
        row = index[request.id]
        if "error" in row:
            continue
        ttft = row["first_ms"] - row["sent_ms"]
        count = len(row["token_ids"])
        tpot = (row["last_ms"] - row["first_ms"]) / (count - 1) if count > 1 else 0.0
        measured.append(
            {
                "id": request.id,
                "ttft_ms": ttft,
                "tpot_ms": tpot,
                "tokens": count,
                "r": max(ttft / request.ttft_ms, tpot / request.tpot_ms),
                "met": ttft <= request.ttft_ms and tpot <= request.tpot_ms,
            }
        )
    if not measured:
        return {"errors": errors, "measured": 0}

    def percentile(values, fraction):
        ordered = sorted(values)
        position = min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))
        return round(ordered[position], 2)

    ttfts = [row["ttft_ms"] for row in measured]
    tpots = [row["tpot_ms"] for row in measured]
    return {
        "errors": errors,
        "measured": len(measured),
        "output_tokens": sum(row["tokens"] for row in measured),
        "ttft_ms": {
            "mean": round(statistics.fmean(ttfts), 2),
            "p50": percentile(ttfts, 0.5),
            "p90": percentile(ttfts, 0.9),
            "p99": percentile(ttfts, 0.99),
        },
        "tpot_ms": {
            "mean": round(statistics.fmean(tpots), 2),
            "p50": percentile(tpots, 0.5),
            "p90": percentile(tpots, 0.9),
            "p99": percentile(tpots, 0.99),
        },
        "normalized_latency_geomean": round(
            math.exp(statistics.fmean(math.log(row["r"]) for row in measured)), 4
        ),
        "share_meeting_targets": round(
            sum(row["met"] for row in measured) / len(measured), 4
        ),
    }


@app.function(
    gpu="H100",
    image=reference_image,
    volumes=VOLUMES,
    cpu=16,
    memory=96 * 1024,
    timeout=90 * 60,
)
def reference(label: str, traces: str = "", workload: str = "") -> str:
    """Teacher-force stored traces against the pinned HF BF16 checkpoint.

    Loading the 30B reference dominates this job, so `traces` takes a
    comma-separated list of labels that share one workload and calibrates them
    all in a single container.
    """

    import sys

    sys.path.insert(0, "/opt/grader")
    import grader

    import accelerate

    labels = [name for name in traces.split(",") if name] or [label]
    # `grader.write_json` writes a temporary file and renames it into place.
    # A rename inside a Modal volume raises `Operation not permitted`, which
    # discarded a completed 46-minute calibration, so the grader writes to
    # container-local disk and the result is copied onto the volume after.
    local = Path(f"/tmp/calibration/{label}.json")
    local.parent.mkdir(parents=True, exist_ok=True)
    local.unlink(missing_ok=True)
    output = str(local)
    arguments = ["calibrate", "--trace"]
    arguments += [f"/out/traces/{name}.json" for name in labels]
    code = grader.main(
        arguments
        + [
            "--workload",
            f"/out/workloads/{workload or label}.json",
            "--checkpoint",
            CHECKPOINT,
            "--reference-revision",
            REFERENCE_REVISION,
            "--output",
            output,
        ]
    )
    if code:
        results.commit()
        return json.dumps({"exit_code": code, "label": label})
    body = local.read_text()
    published = Path(f"/out/calibration/{label}.json")
    published.parent.mkdir(parents=True, exist_ok=True)
    published.write_text(body)
    results.commit()
    report = json.loads(body)
    report["accelerate"] = accelerate.__version__
    report["traces_calibrated"] = labels
    return json.dumps(report, indent=2)


@app.function(volumes={"/out": results}, cpu=2.0, timeout=600)
def compare(left: str, right: str) -> str:
    """Compare two traces token by token, for cached-versus-fresh parity."""

    def rows(label: str) -> dict:
        trace = json.loads(Path(f"/out/traces/{label}.json").read_text())
        return {row["id"]: row for row in trace["requests"]}

    first, second = rows(left), rows(right)
    shared = sorted(set(first) & set(second))
    differing = [
        key
        for key in shared
        if first[key].get("token_ids") != second[key].get("token_ids")
        or first[key].get("finish_reason") != second[key].get("finish_reason")
    ]
    errors = [
        key for key in shared if "error" in first[key] or "error" in second[key]
    ]
    return json.dumps(
        {
            "left": left,
            "right": right,
            "compared": len(shared),
            "only_in_left": sorted(set(first) - set(second)),
            "only_in_right": sorted(set(second) - set(first)),
            "errors": errors,
            "token_mismatched_requests": differing,
            "identical": not differing and not errors,
            "examples": {
                key: {
                    "left": first[key].get("token_ids"),
                    "right": second[key].get("token_ids"),
                }
                for key in differing[:3]
            },
        },
        indent=2,
    )


@app.local_entrypoint()
def main(
    label: str = "low-rate",
    rate: float = 1.15,
    count: int = 120,
    seed: int = 42,
    prefix_cache: bool = False,
    prefill_chunk_size: int = 4096,
    max_num_seqs: int = 64,
    max_batch_tokens: int = 0,
    workload_label: str = "",
    check_reference: bool = True,
    draft_tokens: int = 0,
):
    print(
        bench.remote(
            label,
            rate=rate,
            count=count,
            seed=seed,
            prefix_cache=prefix_cache,
            prefill_chunk_size=prefill_chunk_size,
            max_num_seqs=max_num_seqs,
            max_batch_tokens=max_batch_tokens,
            workload_label=workload_label or None,
            draft_tokens=draft_tokens,
        )
    )
    if check_reference:
        print(reference.remote(label))


@app.local_entrypoint()
def calibrate(label: str, traces: str = "", workload: str = ""):
    """Calibrate one or more same-workload traces in a single container."""

    print(reference.remote(label, traces=traces, workload=workload))


@app.function(volumes={"/out": results}, cpu=2.0, timeout=600)
def parity(off: str, on: str) -> str:
    """Reproduce the grader's speculation parity check, with token detail.

    `grader.parity` voids the speculation-on score unless every request's
    token IDs and finish reason match the engine's own speculation-off trace
    exactly. This reports that verdict and, where it fails, how far into each
    reply the first divergence sits, which separates a systematic commit fault
    from the BF16 near-ties `protocol.md` describes.
    """

    def rows(label: str) -> dict:
        trace = json.loads(Path(f"/out/traces/{label}.json").read_text())
        return {row["id"]: row for row in trace["requests"]}, trace

    left, off_trace = rows(off)
    right, on_trace = rows(on)
    shared = sorted(set(left) & set(right))

    detail: list[dict] = []
    for key in shared:
        a, b = left[key], right[key]
        if "error" in a or "error" in b:
            detail.append({"id": key, "error": a.get("error") or b.get("error")})
            continue
        first, second = a.get("token_ids") or [], b.get("token_ids") or []
        common = min(len(first), len(second))
        index = next(
            (i for i in range(common) if first[i] != second[i]),
            common if len(first) != len(second) else None,
        )
        row = {
            "id": key,
            "off_tokens": len(first),
            "on_tokens": len(second),
            "finish_reason_match": a.get("finish_reason") == b.get("finish_reason"),
            "first_divergence": index,
        }
        if index is not None:
            # A reply that diverges at index i shares a prefix of length i.
            row["shared_prefix_fraction"] = round(index / max(len(first), 1), 4)
        detail.append(row)

    diverged = [row for row in detail if row.get("first_divergence") is not None]
    errors = [row["id"] for row in detail if "error" in row]
    off_tokens = sum(row.get("off_tokens", 0) for row in detail)
    shared_prefix = sum(
        row["first_divergence"] if row.get("first_divergence") is not None
        else row.get("off_tokens", 0)
        for row in detail
        if "error" not in row
    )
    report = {
        "off": off,
        "on": on,
        "off_mode": off_trace.get("mode"),
        "on_mode": on_trace.get("mode"),
        "compared": len(shared),
        "only_in_off": sorted(set(left) - set(right)),
        "only_in_on": sorted(set(right) - set(left)),
        "errors": errors,
        # This list is exactly what `grader.parity` returns: it flags a
        # differing finish reason even when every token matches.
        "grader_parity_mismatches": sorted(
            {row["id"] for row in diverged}
            | {row["id"] for row in detail if row.get("finish_reason_match") is False}
            | set(errors)
        ),
        "parity_passes": not diverged
        and not errors
        and all(row.get("finish_reason_match") is not False for row in detail),
        "diverging_requests": len(diverged),
        "off_output_tokens": off_tokens,
        "on_output_tokens": sum(row.get("on_tokens", 0) for row in detail),
        "identical_prefix_tokens": shared_prefix,
        "identical_prefix_fraction": round(shared_prefix / off_tokens, 6)
        if off_tokens
        else None,
        "finish_reason_mismatches": [
            row["id"] for row in detail if row.get("finish_reason_match") is False
        ],
        "requests": detail,
    }
    Path("/out/reports").mkdir(parents=True, exist_ok=True)
    Path(f"/out/reports/parity-{off}-vs-{on}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    results.commit()
    return json.dumps({k: v for k, v in report.items() if k != "requests"}, indent=2)


@app.local_entrypoint()
def spec_parity(off: str, on: str):
    """Print the grader's speculation parity verdict for a trace pair."""

    print(parity.remote(off, on))

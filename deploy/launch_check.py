"""Verify the submitted launch commands actually start and serve.

Every other GPU job in this repository builds the runner and the HTTP server
in-process. `SUBMISSION.md` instead tells the host to run `python -m
muse.launch`, so that path — argument wiring, startup ordering, warmup, the
port opening and teardown — was never exercised end to end. This runs each
scored configuration's documented command verbatim as a subprocess, waits on
`/health`, replays the development fixture through the grader's own streaming
client and checks the served tokens against the fixture's verified reference.

    modal run deploy/launch_check.py                 # both configurations
    modal run deploy/launch_check.py --draft-tokens 0
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

from deploy.image import build_image
from deploy.kernels import CACHE_MOUNT, CACHE_VOLUME, ENV as KERNEL_ENV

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
checkpoints = modal.Volume.from_name("muse-checkpoints", create_if_missing=True)
results = modal.Volume.from_name("muse-results", create_if_missing=True)
kernels = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True)
app = modal.App("muse-launch-check", image=image)

CHECKPOINT = "/ckpt/Muse-Glimmer-30B/cec94fcfd6512f2cfe708138c32533b346ea4f69"
DRAFTER = (
    "/ckpt/Muse-Glimmer-30B-assistant/c676cce91658f9568aaf264a416211e2782735b7"
)
PORT = 8000


@app.function(
    gpu="H100",
    volumes={"/ckpt": checkpoints, "/out": results, CACHE_MOUNT: kernels},
    cpu=16,
    memory=96 * 1024,
    timeout=75 * 60,
)
def check(draft_tokens: int = 0, prefix_cache: bool = False) -> str:
    """Run one documented launch command and exercise the served endpoint."""

    import asyncio
    import json
    import os
    import subprocess
    import sys
    import time
    import urllib.error
    import urllib.request

    sys.path.insert(0, "/opt/grader")

    from deploy import kernels as kernel_cache

    report: dict = {
        "draft_tokens": draft_tokens,
        "prefix_cache": prefix_cache,
        "kernels": kernel_cache.prepare(),
    }

    # Exactly the command SUBMISSION.md gives, with the container's paths.
    command = [
        sys.executable,
        "-m",
        "muse.launch",
        "--checkpoint",
        CHECKPOINT,
        "--port",
        str(PORT),
        "--prefix-cache" if prefix_cache else "--no-prefix-cache",
    ]
    if draft_tokens:
        command += [
            "--drafter",
            DRAFTER,
            "--speculative-draft-tokens",
            str(draft_tokens),
        ]
    report["command"] = " ".join(command)

    log = Path(f"/tmp/launch-{draft_tokens}.log").open("w")
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy()
    )

    def get(path: str, timeout: float = 10.0, as_json: bool = True):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}{path}", timeout=timeout
        ) as response:
            body = response.read().decode()
            # `/metrics` serves Prometheus text, not JSON.
            return response.status, json.loads(body) if as_json else body

    def post(path: str, payload: dict | None = None, timeout: float = 30.0):
        body = json.dumps(payload or {}).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{PORT}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode())

    try:
        # The launcher loads 60 GB of weights and captures graphs before the
        # port opens, so readiness is the measurement, not an implementation
        # detail: the host's startup timeout has to cover it.
        deadline = started + 45 * 60
        health = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                report["status"] = "launcher exited before serving"
                report["exit_code"] = process.returncode
                report["log_tail"] = Path(
                    f"/tmp/launch-{draft_tokens}.log"
                ).read_text()[-4000:]
                return json.dumps(report, indent=2)
            try:
                _, health = get("/health", timeout=5.0)
                break
            except (urllib.error.URLError, OSError, TimeoutError):
                time.sleep(2.0)
        if health is None:
            report["status"] = "server never became healthy"
            process.terminate()
            return json.dumps(report, indent=2)

        report["startup_seconds"] = round(time.monotonic() - started, 1)
        report["health"] = health
        report["models"] = get("/v1/models")[1]
        status, metrics = get("/metrics", as_json=False)
        report["metrics"] = {"status": status, "head": metrics[:400]}
        # The protocol clears cached prefixes between replays, so the endpoint
        # has to answer in both reuse modes.
        report["reset_prefix_cache"] = post("/reset_prefix_cache")[1]

        import grader

        workload = grader.Workload.load("/opt/fixtures/development-smoke.json")
        request = workload.requests[0]
        fixture = json.loads(
            Path("/opt/fixtures/development-smoke.json").read_text()
        )
        expected = fixture["requests"][0]["expected_completion"]

        rows = asyncio.run(
            grader.replay(workload, f"http://127.0.0.1:{PORT}/v1/completions")
        )
        row = rows[0]
        checked: dict = {}
        try:
            output = grader.token_ids(row.get("token_ids"), "output", nonempty=True)
            grader.check_completion(
                request, workload, output, row.get("finish_reason"), row.get("usage")
            )
            checked["contract"] = "ok"
        except Exception as error:  # noqa: BLE001
            checked["contract"] = f"ERR {error!r}"
        checked.update(
            token_ids=list(row.get("token_ids") or []),
            token_match=list(row.get("token_ids") or []) == expected["token_ids"],
            text_match=row.get("text") == expected["text"],
            finish_reason=row.get("finish_reason"),
            usage_match=row.get("usage") == expected["usage"],
            error=row.get("error"),
        )
        report["fixture_replay"] = checked
        report["status"] = (
            "ok"
            if checked["contract"] == "ok"
            and checked["token_match"]
            and checked["text_match"]
            and checked["usage_match"]
            and not checked["error"]
            else "fixture mismatch"
        )
        return json.dumps(report, indent=2, default=str)
    except Exception:  # noqa: BLE001
        import traceback

        report["status"] = "error"
        report["traceback"] = traceback.format_exc()
        report["log_tail"] = Path(f"/tmp/launch-{draft_tokens}.log").read_text()[-4000:]
        return json.dumps(report, indent=2, default=str)
    finally:
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


@app.local_entrypoint()
def main(draft_tokens: int = -1, prefix_cache: bool = False):
    """Check both scored launch commands, or one when `draft_tokens` is given."""

    import json

    modes = [0, 15] if draft_tokens < 0 else [draft_tokens]
    reports = []
    for tokens in modes:
        body = check.remote(tokens, prefix_cache)
        print(body)
        reports.append(json.loads(body))
    print(
        "SUMMARY "
        + json.dumps(
            {
                f"draft_tokens={r['draft_tokens']}": r.get("status")
                for r in reports
            }
        )
    )

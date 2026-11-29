"""Build a reduced workload/trace set for a faster teacher-forced check.

The grader's `calibrate` teacher-forces every request in a workload, which on
one H100 costs far more than a replay. This writes a same-shaped subset so the
BF16 gate can be measured on every mode within a session, including
speculation on. Each subset trace carries the subset workload's digest,
because `grader.trace_rows` requires the two to agree.

Usage:
    python scripts/make_calibration_subset.py OUT_DIR WORKLOAD TRACE [TRACE ...]
                                              [--stride N] [--suffix S]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("workload", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--suffix", default="-subset")
    parser.add_argument(
        "--min-output-tokens",
        type=int,
        default=50,
        help="keep at least one reply at or above the per-reply gate's length",
    )
    options = parser.parse_args()

    workload = json.loads(options.workload.read_text())
    requests = workload["requests"]
    kept = [row["id"] for row in requests[:: options.stride]]
    traces = [json.loads(path.read_text()) for path in options.traces]

    # The per-reply rule only applies at 50 or more generated tokens, so make
    # sure the subset exercises it.
    longest = max(
        traces[0]["requests"], key=lambda row: len(row.get("token_ids") or ())
    )
    if len(longest.get("token_ids") or ()) >= options.min_output_tokens:
        if longest["id"] not in kept:
            kept.append(longest["id"])
    order = {row["id"]: index for index, row in enumerate(requests)}
    keep = sorted(set(kept), key=lambda name: order[name])

    # Mirror the results volume's layout: a workload and a trace can share a
    # label, so they must not share a path.
    workloads = options.out / "workloads"
    output_traces = options.out / "traces"
    for directory in (workloads, output_traces):
        directory.mkdir(parents=True, exist_ok=True)
    reduced = dict(workload, requests=[row for row in requests if row["id"] in keep])
    name = options.workload.stem + options.suffix
    body = json.dumps(reduced, indent=2) + "\n"
    (workloads / f"{name}.json").write_text(body)
    digest = hashlib.sha256(body.encode()).hexdigest()

    written = []
    for path, trace in zip(options.traces, traces, strict=True):
        rows = [row for row in trace["requests"] if row["id"] in keep]
        if len(rows) != len(keep):
            raise SystemExit(f"{path} does not cover every kept request")
        subset = dict(trace, workload_sha256=digest, requests=rows)
        label = path.stem + options.suffix
        (output_traces / f"{label}.json").write_text(
            json.dumps(subset, indent=2) + "\n"
        )
        written.append(label)

    print(
        json.dumps(
            {
                "workload": name,
                "workload_sha256": digest,
                "requests": len(keep),
                "traces": written,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

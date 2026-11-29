"""Turn a grader calibration report into committed evidence with a verdict.

`grader.calibrate` emits a `trusted_traces` list of per-trace mismatch rates.
`protocol.md` sets the limits those rates are held to: at most 0.5 % overall,
and at most 10 % for any single reply of 50 or more generated tokens. This
applies both limits and writes the result under `results/`.

Usage:
    python scripts/publish_calibration.py REPORT_JSON OUT_JSON [--run ID]
                                          [--schedule TEXT]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# protocol.md: "The overall mismatch rate must be at most 0.5%." and "For each
# reply of 50 or more generated tokens, the mismatch rate must be at most 10%."
MAX_MISMATCH_RATE = 0.005
MAX_REQUEST_MISMATCH_RATE = 0.10


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", default="")
    parser.add_argument("--schedule", default="")
    options = parser.parse_args()

    report = json.loads(options.report.read_text())
    traces = report.get("trusted_traces") or []

    rows = []
    for trace in traces:
        overall = trace.get("mismatch_rate")
        worst = trace.get("worst_request_mismatch_rate")
        passed = (
            overall is not None
            and worst is not None
            and overall <= MAX_MISMATCH_RATE
            and worst <= MAX_REQUEST_MISMATCH_RATE
        )
        rows.append(
            {
                "engine": trace.get("engine"),
                "mode": trace.get("mode"),
                "trace_sha256": trace.get("trace_sha256"),
                "mismatch_rate": overall,
                "worst_request_mismatch_rate": worst,
                "overall_limit": MAX_MISMATCH_RATE,
                "per_request_limit": MAX_REQUEST_MISMATCH_RATE,
                "headroom_vs_overall_limit": (
                    round(MAX_MISMATCH_RATE - overall, 6)
                    if overall is not None
                    else None
                ),
                "passes_bf16_gate": passed,
            }
        )

    out = {
        "gate": "teacher-forced BF16 token gate",
        "source": (
            "grader.calibrate against the pinned HF BF16 reference "
            f"({report.get('reference_revision') or 'see reference_runtime'})"
        ),
        "run": options.run or None,
        "schedule": options.schedule or None,
        "limits": {
            "max_mismatch_rate": MAX_MISMATCH_RATE,
            "max_request_mismatch_rate": MAX_REQUEST_MISMATCH_RATE,
            "protocol_note": (
                "protocol.md: overall mismatch rate at most 0.5%; for each reply "
                "of 50 or more generated tokens, at most 10%. Trusted vLLM and "
                "SGLang replays measured 0.30% to 0.42% overall."
            ),
        },
        "all_traces_pass": bool(rows) and all(r["passes_bf16_gate"] for r in rows),
        "traces": rows,
        "reference_runtime": report.get("reference_runtime"),
        "accelerate": report.get("accelerate"),
        "traces_calibrated": report.get("traces_calibrated"),
        "workload_sha256": report.get("workload_sha256"),
    }
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "traces"}, indent=2))
    for row in rows:
        print(
            f"  {row['engine']} mode={row['mode']} "
            f"overall={row['mismatch_rate']} worst={row['worst_request_mismatch_rate']} "
            f"pass={row['passes_bf16_gate']}"
        )
    return 0 if out["all_traces_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Measurements

All numbers come from one H100 80 GB in the Modal environment
`muse-glimmer-resin`, with the engine's own `/v1/completions` server driven by
the shared grader client (`grader.replay` from `/shared/bench/muse_grader`).
The scored workload is held out on the host, so these replays use development
prompts rendered with the checkpoint's own `chat_template.jinja` and the
protocol's arrival model: gamma session gaps with CV 1.5 for short function
calls and 1.0 elsewhere, gamma think times for later chat and long multi-turn
turns, and HLS's latency targets per category.

| File | Contents |
| --- | --- |
| `smoke-development.json` | Fixture replay: tokens, text, finish reason, usage, concurrency, grader contract |
| `decode-profile.json` | Decode step time against the projection-GEMM time and the measured bandwidth floor; prefill rate by prompt length |
| `dependency-audit.json` | Installed packages in the serving image; no forbidden package present or importable |
| `bench-*.json` | Timed development replays. `normalized_latency_geomean` is the HLS per-request `max(ttft/target, tpot/target)`, geometric mean |
| `bench-high-rate-batch8192.json` | A rejected tuning round: a wider batch token budget lengthens the decode gap and costs 0.15 on the high-rate aggregate |
| `bench-high-rate-chunk512.json` | The other rejected tuning round: a finer prefill chunk makes TPOT worse, because the high-rate schedule is prefill-volume-limited |
| `launch-check.json` | Both submitted launch commands run verbatim as subprocesses: startup to healthy, every endpoint, and the fixture replayed through the grader's client |
| `parity-low-rate.json`, `parity-high-rate.json` | `grader.parity` reproduced: does the speculation-on reply match the engine's own speculation-off reply token for token, and if not, how far in does it diverge |
| `calibration-*.json` | Teacher-forced mismatch rate of a replay against the pinned HF BF16 reference |
| `prefix-reuse-*.json` | Reuse-enabled versus reuse-disabled replays of one schedule, and their token-level parity |
| `speculation-conditioning.json` | Acceptance rate for all four readings of the DFlash drafter's ambiguous contract details, measured on one loaded model |
| `speculation-parity.json` | Speculative versus target-only decode in one process: speedup, acceptance, and the fixture's verified tokens |

`normalized_latency_geomean` is not a score: the HLS score divides a matched
baseline's value by the arm's. Lower is better here.

Scored conditions measured so far, all with cross-request prefix reuse off:

| Condition | Normalized latency (lower better) | Share meeting targets | TPOT mean ms | Errors |
| --- | --- | --- | --- | --- |
| Low rate, speculation off | 0.5267 | 0.975 | 25.41 | 0 |
| Low rate, speculation on | **0.2611** | 0.958 | 9.96 | 0 |
| High rate, speculation off | 0.8884 | 0.632 | 45.11 | 0 |
| High rate, speculation on | **0.4444** | 0.909 | 18.86 | 0 |

Speculation is worth about **2.0x** on the normalized-latency aggregate at both
rates (2.02x low, 2.00x high), and at high rate it lifts the share of requests
meeting both HLS targets from 0.63 to 0.91. Every replay of a given schedule
returned the same output-token total with speculation on and off (10 688 at low
rate, 21 344 at high), and none produced an error.

## Two results that qualify the table above

**Cross-request prefix reuse is the big lever at high rate**, not speculation's
equal. `prefix-reuse-high-rate.json`: 0.8884 reuse-off against 0.7055 and
0.6707 in two replicates, so 1.26x and 1.33x, and the share of requests meeting
both HLS targets rises from 0.632 to 0.97-0.98. At low rate the same diagnostic
is worth 1.04x. The high-rate schedule carries roughly 218 k prompt tokens
against 21 344 generated ones, so prefill dominates and removing it beats
rescheduling it. Reuse stays off in the headline engine-only configuration, as
`protocol.md` prescribes. The two replicates also set the run-to-run spread on
this aggregate at about 5 %, which is the right noise floor for every
single-run comparison in this directory.

**The pinned grader will not score speculation on** for any engine whose
verification rounds differently from its decode path — which `protocol.md`
says includes the vLLM baseline.
`grader.grade` returns `speculation_parity_unverified` with a `None` score
unless the speculation-on reply matches the engine's own speculation-off reply
exactly, while `protocol.md` says "Exact token equality with the engine's own
speculation-off output is not required". `parity-*.json` measures this arm at
0.21-0.40 % divergence per token, with no reply differing in length or finish
reason; exact equality over a 10 688-token schedule at that rate has
probability about 1e-18. See the 16:30 entry in `DECISIONS.md`.

`protocol.md` expects speculation to help most when few requests share the GPU.
It helps just as much here at 4.5 req/s, because one verified block is a single
ragged target pass over `(draft tokens + 1)` rows per sequence: its cost is
amortized across the whole batch, while it still commits several tokens per
sequence per step. Acceptance falls from 34.6 % on the fixture prompt to 18-24 %
on the mixed development workload, and the high-rate replay still commits 4.58
tokens per block.

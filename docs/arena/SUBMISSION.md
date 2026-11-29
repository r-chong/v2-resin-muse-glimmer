# Muse Glimmer 30B on Resin — submission

A BF16 streaming inference server for `meta-models/Muse-Glimmer-30B`
(revision `cec94fcfd6512f2cfe708138c32533b346ea4f69`) on one H100 80 GB.
Resin owns scheduling, admission and the paged KV cache; this repository adds
the Muse Glimmer model runner and the grader-shaped serving layer.

## Layout

| Path | Contents |
| --- | --- |
| `upstream/` | `ekzhang/resin` at `157eb81dbfe39b7b31948c0a2dcc65dcaa65d1a0`, unmodified (archive SHA-256 matches `[arms.resin].upstream_archive_sha256`) |
| `muse/` | Model runner, kernels, paged plan, DFlash drafter and its context cache, streaming server, launcher |
| `deploy/` | Modal image, checkpoint download, probe, smoke, speculation check and serving apps |
| `scripts/` | Environment build, Resin build-manifest trim, calibration subset builder, BF16 gate verdict |
| `results/` | Measurements and evidence |

## Build the serving environment

The engine runs on the frozen host stack in `deploy/common-stack.lock`
(identical to `/shared/bench/common-stack.lock`), plus `blake3` and
`maturin`/Rust 1.100.0, which this arm's dependency list allows for the pinned
Resin package build.

```bash
scripts/build_env.sh            # installs the locked stack and builds upstream/ (resin)
```

`deploy/image.py` performs the same steps for Modal and is the authoritative
description of the image.

## Launch commands

Both scored configurations run the same build and the same checkpoint; only the
flags differ. `$CHECKPOINT` must be a local directory named for the checkpoint
revision. Both commands below are verified end to end on an H100 —
started as a subprocess, driven through the grader's own streaming client, and
checked against the development fixture's reference tokens. See
[Correctness](#correctness).

### Speculation off (headline engine-only configuration)

```bash
python -m muse.launch \
  --checkpoint "$CHECKPOINT" \
  --port 8000 \
  --no-prefix-cache
```

### Speculation on (official Muse DFlash drafter, 15 draft tokens)

```bash
python -m muse.launch \
  --checkpoint "$CHECKPOINT" \
  --drafter "$DRAFTER" \
  --speculative-draft-tokens 15 \
  --port 8000 \
  --no-prefix-cache
```

`$DRAFTER` is `meta-models/Muse-Glimmer-30B-assistant` at
`c676cce91658f9568aaf264a416211e2782735b7`, a local directory named for that
revision.

The drafter denoises a 16-slot block in one pass — slot 0 holds the last
accepted token and the other 15 start as the mask token — conditioned on a
projection of the target's hidden states at layers 1, 13, 25, 37 and 49. The
runner then verifies the whole block in one ragged target pass over
`[anchor; drafts]` and commits the longest prefix whose draft equals the
target's own greedy token, plus one bonus token. Emitted tokens are therefore
target-greedy by construction: draft quality moves the speed, not the output.

Measured on one H100 with the development fixture, 192 generated tokens,
greedy: **2.35x** over target-only decode in the same process (74.8 against
31.8 output tokens/s), 34.6 % of drafts accepted and 6.19 tokens committed per
block. `results/speculation-parity.json` carries the run.

Two details of the drafter's contract are ambiguous from the checkpoint alone
and were settled by measurement rather than assumption
(`results/speculation-conditioning.json`): `target_layer_ids` are 0-based
*target layer indices*, and `noise_embeds` are the target's *unnormalized*
embedding rows. The other readings cost two thirds of the acceptance rate and
no correctness — all four reproduced the target-only tokens.

### Read this before scoring speculation on

The pinned grader and `protocol.md` disagree about speculation, and the
disagreement decides whether this configuration can be scored at all.
`grader.grade` voids the speculation-on score — `status =
speculation_parity_unverified`, `score = None` — unless every request's token
IDs and finish reason match the engine's **own speculation-off trace**
exactly. `protocol.md` says the opposite: "Exact token equality with the
engine's own speculation-off output is not required ... The host reports those
differences as a diagnostic."

This build does not satisfy the grader's reading. Nor, on this evidence, is any
engine likely to: gaining speed from speculation means verifying a block of
query rows in one batched pass, which changes kernel shapes and therefore
accumulation order relative to single-token decode, which is what produces the
divergence.

| Schedule | Requests differing | Identical prefix | Per-token divergence | Length/finish-reason diffs |
| --- | --- | --- | --- | --- |
| Low rate | 35 / 120 | 8 694 / 10 688 (81.3 %) | 0.40 % | 0 |
| High rate | 39 / 242 | 18 606 / 21 344 (87.2 %) | 0.21 % | 0 |

0.21–0.40 % per token is *inside* the band `protocol.md` reports for trusted
engines against the BF16 reference ("Trusted vLLM and SGLang replays measured
0.30 % to 0.42 %", limit 0.5 %). Over a 10 688-token schedule, exact equality
at that rate has probability ~1e-18, and `grade` also requires the vLLM
baseline's own parity to be clean for a baseline `protocol.md` says "differs
from its greedy output on some requests".

What this arm is held to instead is the BF16 gate itself, which each mode
passes on its own trace — see "Correctness" below. The divergence is rounding,
not a commit fault: no reply differs in length or finish reason, the first
divergence index did not move when drafter conditioning changed acceptance
from 13.7 % to 34.6 %, and divergence is *less* frequent at high rate, where a
batching or addressing fault would be worse. `results/parity-low-rate.json`,
`results/parity-high-rate.json` and the 16:30 `DECISIONS.md` entry carry the
full evidence; `modal run deploy/evaluate.py::spec_parity --off L --on R`
reproduces it.

Making verification bit-identical to single-token decode would mean running
decode through the ragged verification path, costing speculation-off its CUDA
graphs — a separately scored configuration — and would still not guarantee
equality, since the projection GEMMs change shape with the query count. This
build keeps the measured 2.0x.

Speculation applies to greedy requests only. Accepting a draft where it equals
the target's maximum-logit token reproduces greedy decoding and nothing else,
so a request with `temperature > 0` makes the whole batch fall back to
target-only decode through the ordinary sampler rather than silently serving
greedy output. The grader sends `temperature=0`.

Speculation-on serves decode eagerly: a verified block runs `draft tokens + 1`
query rows per sequence through the ragged prefill path, which the decode graph
catalog does not cover. Speculation-off is unaffected and keeps its graphed
decode.

`--drafter-context-tokens` (default 1024) bounds the per-sequence ring of
cached target hidden states, at 20 KiB per token per sequence out of the KV
pool. The drafter slides over 2048 keys, so a larger ring can raise acceptance
on long prompts at the cost of cache; a smaller one can only lower acceptance.

### Cross-request prefix reuse

The engine supports cross-request prefix reuse through Resin's prefix cache and
it is **off by default**, which is the headline engine-only configuration. The
same build enables it with one flag; per-request caching is unchanged in both
modes.

```bash
# reuse disabled (default)
python -m muse.launch --checkpoint "$CHECKPOINT" --port 8000 --no-prefix-cache
# reuse enabled
python -m muse.launch --checkpoint "$CHECKPOINT" --port 8000 --prefix-cache
```

`POST /reset_prefix_cache` (aliases `/flush_cache`, `/v1/reset_prefix_cache`)
drops every reusable prefix, for the "clear cached prefixes" step between
replays. It returns `{"success": true}` and is a no-op when reuse is disabled.

`protocol.md` asks for the reuse-on/reuse-off diagnostic on the low-rate
schedule and on the first high-rate schedule. Both are measured, on identical
arrival orders, speculation off, per-request caching unchanged
(`results/prefix-reuse-low-rate.json`, `results/prefix-reuse-high-rate.json`):

| Schedule | Reuse off | Reuse on | Speedup | Share meeting targets, off -> on |
| --- | --- | --- | --- | --- |
| Low rate | 0.5267 | 0.5051 | 1.04x | 0.975 -> 0.992 |
| High rate | 0.8884 | 0.7055 / 0.6707 | **1.26x / 1.33x** | 0.632 -> 0.984 / 0.971 |

Reuse is worth far more under load, because the high-rate schedule carries
about 218 k prompt tokens against 21 344 generated ones: at 4.5 req/s the GPU
spends most of its time on prefill, and reuse removes that work rather than
rescheduling it. It improves TPOT (45.1 -> 35.3 ms) as well as TTFT
(175.6 -> 94.7 ms). The high-rate figure has two replicates on different
physical GPUs, which also sets the run-to-run noise floor on this aggregate at
about 5 %.

## Serving interface

`POST /v1/completions` under the model alias `muse-grading`. The server accepts
a token-ID array in `prompt`, requires `stream=true`, and returns HTTP 200 with
`text/event-stream`:

1. one event echoing `prompt_token_ids` for choice 0, written as soon as the
   request is admitted so its serialization stays off the first-token path;
2. one event per generated token with delta `token_ids` and the matching text;
3. a finishing event carrying the last token, `finish_reason`
   (`stop` includes its stop token in the IDs and omits it from the text,
   `length` exhausts `max_tokens`) and `usage`;
4. `data: [DONE]`.

Streamed text is reconciled at the finishing event against
`decode(prompt + visible)[len(decode(prompt)):]` with
`skip_special_tokens=True, clean_up_tokenization_spaces=False`, which is the
grader's reference expression, so the concatenated stream cannot drift from it.

Other endpoints: `GET /health`, `GET /v1/models`, `GET /metrics`.

## Useful flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--context-length` | 32768 | Prompt plus output budget (16384 + 16384) |
| `--max-num-seqs` | 64 | Concurrent requests and the decode graph catalog cap |
| `--prefill-chunk-size` | 1024 | Chunked-prefill tokens per step; measured against 4096, see `results/bench-high-rate-chunk*.json` |
| `--max-batch-tokens` | 2048 | Prefill tokens per step across requests; 8192 measured and rejected |
| `--static-memory-fraction` | 0.93 | VRAM fraction available to weights and cache |
| `--cuda-graph-decode` | `full` | Graphed decode; `disabled` for debugging |
| `--cuda-graph-prefill` | `disabled` | Graphed prefill feed-forward regions |
| `--warmup-requests` | 4 | Untimed requests issued before the port opens |
| `--speculative-draft-tokens` | 0 | DFlash draft tokens per step; 15 for the scored speculative configuration |
| `--drafter` | `$MUSE_DRAFTER` | Local DFlash drafter directory; required by `--speculative-draft-tokens` |
| `--drafter-context-tokens` | 1024 | Per-sequence target hidden states the drafter may read |

## Correctness

What the host scores is the teacher-forced BF16 token gate: every generated
token counts toward an overall mismatch rate that must be at most 0.5 %, and
each reply of 50 or more generated tokens must stay at or below 10 %.

**The submitted launch path is verified end to end** — `results/launch-check.json`,
`modal run deploy/launch_check.py`. Each scored configuration is started from
the exact command above, as a subprocess, and then driven through the grader's
own streaming client:

| Configuration | Startup to healthy | Endpoints | Development fixture |
| --- | --- | --- | --- |
| Speculation off | 44.1 s | `/health`, `/v1/models`, `/metrics`, `/reset_prefix_cache` all ok | tokens, text, finish reason and usage all match |
| Speculation on, 15 draft tokens | 36.0 s | same | same |

`grader.check_completion` passes on both, and both reproduce the fixture's 16
verified reference token IDs and its exact text. Startup is well under a
minute because the weights load from a local volume.

`deploy/smoke.py` additionally covers EOS handling, concurrency and
cached-versus-fresh parity, and `deploy/evaluate.py::bench` replays the full
development workloads with zero errors in every condition reported below.

### Teacher-forced BF16 gate

`modal run deploy/evaluate.py::calibrate --label L --traces A,B,C --workload W`
loads the pinned HF BF16 reference (`transformers`, read and run only as a test
reference, never in the serving path) and teacher-forces stored traces through
`grader.calibrate`. Results land in `results/calibration-*.json`.

Measured on development prompts, 21-request subsets of each schedule
(`results/calibration-low-rate-subset.json`,
`results/calibration-high-rate-subset.json`):

| Configuration | Low rate | High rate | Limit |
| --- | --- | --- | --- |
| Speculation off (headline) | 0.0045 (9 / 2 000 tokens) | 0.00217 (4 / 1 840) | 0.005 |
| Speculation on, 15 draft tokens | 0.0050 (10 / 2 000) | 0.00217 (4 / 1 840) | 0.005 |
| Prefix reuse on | 0.0015 (3 / 2 000) | 0.00163 (3 / 1 840) | 0.005 |
| Worst reply, every trace | 0.0156 (1 token in 64) | 0.0156 | 0.10 |

**Every configuration passes both limits, and the low-rate margin is thin
enough that it should be read with care.** At low rate the two scored
configurations land at 90 % and 100 % of the overall limit. The verdicts also
rest on single-digit event counts — 9, 10 and 3 mismatching tokens at low rate,
4, 4 and 3 at high rate — so the Poisson 95 % interval around them is wide
(roughly 0.16–0.74 % for the low-rate speculation-off figure). A subset was the
only way to measure every mode within the session, because teacher-forcing a
30B reference costs far more than a replay.

Low rate is the harder gate here, and the difference is prompt mix rather than
request rate: the two subsets sample different schedules, and the independent
speculation parity measurement halves between the same two schedules by the
same factor.

**No full-trace calibration completed.** Both were launched (120-request
low-rate traces and the 242-request high-rate speculation-off trace) and both
hit the `reference` function's 90-minute Modal timeout without writing a
result; they were stopped at 18:10 rather than left running into the session
deadline. Teacher-forcing cost scales with prompt length, so a stride-6 subset
under-samples the long multi-turn prompts that dominate it and my sizing
estimate was too optimistic. A future session should raise that timeout and
calibrate one trace per container before doing anything else. Until then the
subsets above are the whole of the measured evidence, and the low-rate interval
means **this build may or may not clear the host's full-trace low-rate gate.**

For comparison, `protocol.md` records trusted vLLM and SGLang replays at
0.30–0.42 % against the same reference, so this engine sits at or just above
the top of that band at low rate and inside it at high rate. The reason is
accumulation order in attention and the projection GEMMs, which is the price
of the kernels; the rounding-sensitive scalar work (norms, RoPE, the Q scale,
the logit softcap) was deliberately matched to the reference's own sequence.

## Measured performance

One H100 80 GB, development prompts, the protocol's two offered rates, each
schedule replayed verbatim in both modes, cross-request prefix reuse off.
`normalized_latency_geomean` is the HLS per-request `max(ttft/target,
tpot/target)` geometric mean, so lower is better; it is not a score.

| Condition | Normalized latency | Share meeting targets | TPOT mean ms | Errors |
| --- | --- | --- | --- | --- |
| Low rate (1.15/s), speculation off | 0.5267 | 0.975 | 25.41 | 0 |
| Low rate, speculation on | **0.2611** | 0.958 | 9.96 | 0 |
| High rate (4.5/s), speculation off | 0.8884 | 0.632 | 45.11 | 0 |
| High rate, speculation on | **0.4444** | 0.909 | 18.86 | 0 |

Speculation is worth about 2.0x at both rates. Cross-request prefix reuse is
worth a further 1.04x at low rate and 1.26-1.33x at high rate (table above).
Decode runs at about 90 % of the measured bandwidth floor; `results/` carries
every run.

Three rounds of tuning left the scheduling defaults where they started, on
evidence rather than inheritance: `prefill_chunk_size` 1024 beats both 4096
and 512, and `max_batch_tokens` 2048 beats both 8192 and 1024, so the default
is bracketed by measurement on both sides. At high rate this workload is
limited by prefill *volume*, not by how prefill is sliced, so the levers that
move it are the two that remove or amortize that work — speculation and prefix
reuse. `DECISIONS.md` carries each round, including the two that failed.

## Tests

`python -m pytest -q tests/` covers the pure-Python pieces without a GPU:
incremental detokenization against a full reference decode (including
multi-byte characters split across tokens and 200 randomized streams), the
sliding-window plan trimming invariants, the drafter's context-row allocation
and eviction, its config parsing and its ring-geometry arithmetic, and the
development workload builder's arrival model and multi-turn prefixes.
`tests/test_plan.py` and `tests/test_speculate.py` skip where the engine stack
(Resin's Rust extension, torch) is not installed, so run the suite inside the
serving image to get all of it:

```bash
modal run deploy/drafter_probe.py::tests   # 21 passed
```

GPU validation runs on Modal:

| Command | What it checks |
| --- | --- |
| `modal run deploy/probe.py` | Pinned stack, GPU identity, checkpoint tensor names |
| `modal run deploy/smoke.py` | Fixture replay through the grader's own client: tokens, text, finish reason, usage, concurrency |
| `modal run deploy/evaluate.py --label L --rate R` | Timed development replay, then the teacher-forced reference mismatch rate |
| `modal run deploy/decode_profile.py` | Decode step time against the projection-GEMM and bandwidth floors |
| `modal run deploy/audit.py` | Installed packages; confirms no forbidden package is present |
| `modal run deploy/speculate_check.py::check` | Speculative against target-only decode in one process: tokens, speedup, acceptance |
| `modal run deploy/speculate_check.py::check --sweep 64` | Acceptance for each reading of the drafter's ambiguous contract details |
| `modal run deploy/evaluate.py::calibrate --label L --traces A,B --workload W` | Teacher-forced BF16 gate for several same-workload traces in one container |

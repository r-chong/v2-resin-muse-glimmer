# Decisions: resin (muse-glimmer)

**Owner** marks decisions by the experiment owner. **Agent** marks routine,
reversible execution choices. Newest entries go at the bottom.

## Milestones

| Milestone | UTC time | Commit | Evidence |
| --- | --- | --- | --- |
| Arm created | 2026-11-27 06:04 | b73ab37 | repository initialized |
| First correct output | 2026-11-27 06:44 | f13cf0a | `results/smoke-development.json` (run #4) |
| Benchmark-ready server | 2026-11-27 06:51 | 3bc4114 | `results/bench-low-rate-chunk4096.json`, run `ap-9B7beryMwNjOROJeONVaHP`: 120 requests through the shared grader client, zero errors |
| Speculation-on server | 2026-11-27 09:10 | 94fb9df | `results/bench-low-rate-spec.json`, run `ap-PxWkiCZYc9xXQvM9peaCgS`: 120 requests, zero errors, 2.02x on the scored aggregate |
| Submitted launch commands verified | 2026-11-27 16:18 | 04fb322 | `results/launch-check.json`, run `ap-p4euzqdTiHp1jLbXeMmDHY`: both scored configurations started from their documented command, healthy in 44.1 s and 36.0 s, fixture tokens, text, finish reason and usage all matching through the grader's own client |
| Prefix reuse measured on both protocol schedules | 2026-11-27 16:22 | 9f36bf0 | `results/prefix-reuse-high-rate.json`, run `ap-WskaO6vF8e2PFViN`: 1.26x and 1.33x at high rate, two replicates |

First correct output came 33 minutes after the arm was created, and the server
was benchmark-ready 40 minutes in. Lines written, excluding `upstream/`:
about 10 700 tracked, of which roughly 4 000 are the engine in `muse/`, 2 300
the Modal apps, scripts and tests, and the rest records and measurements.
Run IDs for every measurement are in the run-accounting table below and in the
`run` block of each file under `results/`.

**Best verified result**, as `protocol.md` asks for it: low rate with
speculation on, normalized latency 0.2611 against 0.5267 with speculation off
on the identical schedule — **2.02x** on the scored aggregate — reached
2026-11-27 09:10 on run `ap-PxWkiCZYc9xXQvM9peaCgS`, 120 requests, zero
errors. At high rate the same comparison is 0.4444 against 0.8884, **2.00x**,
run at 09:12. Adding cross-request prefix reuse to the speculation-off
configuration is worth a further 1.26–1.33x at high rate.

`protocol.md` also asks for "the gap to the matched vLLM and SGLang
baselines" for each correctness-passing measurement. **This arm cannot
report that gap**: the baselines are host-run, the scored workload is held
out on the host, and no baseline trace is readable from this container. Every
figure above is therefore an arm-internal comparison on a development
schedule — speculation on against speculation off, or reuse on against reuse
off, replayed verbatim on the same arrival order — and none of them is an HLS
score. The host computes the scores.

## Run accounting

Session start 2026-11-27 06:11 UTC, deadline 2026-11-27 12:11 UTC
(`ARENA_DEADLINE_UTC`). Budget: 90 USD for this arm. Modal environment
`muse-glimmer-resin`. H100 80 GB list price on Modal is about 3.95 USD/hour,
so about 0.066 USD/GPU-minute; CPU-only jobs are a rounding error by
comparison.

| # | UTC | Job | Hardware | Minutes | Approx. USD | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 06:12 | `deploy/download.py` | CPU x8 | ~4 | <0.05 | Populate checkpoint + drafter volume |
| 2 | 06:31 | `deploy/probe.py` | H100 | ~1.5 | ~0.10 | Verify pinned stack, GPU, tensor names |
| 3 | 06:38 | `deploy/smoke.py` (OOM) | H100 | ~2 | ~0.14 | Load path; found the packing peak |
| 4 | 06:41 | `deploy/smoke.py` | H100 | ~4 | ~0.27 | First correct output, full fixture replay |
| 5 | 06:24 | `deploy/probe.py` (stale, crash-loop) | H100 | ~2-5 | ~0.15-0.35 | Superseded definition; see the 08:36 entry |
| 6 | 06:45 | `deploy/evaluate.py::bench` (failed) | H100 | ~3 | ~0.20 | Early replay attempt |
| 7 | 06:46 | `deploy/audit.py` | CPU x2 | ~1 | <0.01 | Dependency audit evidence |
| 8 | 06:48 | `deploy/evaluate.py::bench` | H100 | ~7 | ~0.46 | `results/bench-low-rate-chunk4096.json` |
| 9 | 06:48 | `deploy/decode_profile.py` (first) | H100 | ~1 | ~0.07 | Aborted profile |
| 10 | 06:49 | `deploy/decode_profile.py` | H100 | ~5 | ~0.33 | `results/decode-profile.json` |
| 11 | 06:56 | `deploy/evaluate.py::reference` | - | 0 | 0 | Local `InvalidError`; no container started |
| 12 | 06:56 | `deploy/smoke.py` | H100 | ~4 | ~0.27 | Re-verified fixture replay |
| 13 | 08:36 | `evaluate.py::reference` (full) | H100 | 45+ | 3.0+ | Teacher-forced gate on `low-rate-dev`; still running at 09:20 |
| 14 | 08:41 | `evaluate.py::bench` high rate | H100 | ~3 | ~0.20 | `bench-high-rate-chunk4096.json` |
| 15 | 08:43 | `drafter_probe.py::tensors` x2 | CPU x4 | ~1 | <0.01 | Drafter's 58 tensor names and shapes |
| 16 | 08:51 | `evaluate.py::bench` chunk 1024 | H100 | ~2 | ~0.14 | `bench-high-rate-chunk1024.json` |
| 17 | 08:57 | `speculate_check.py::check` | H100 | ~2 | ~0.14 | First speculative run: correct, 1.03x |
| 18 | 08:59 | `evaluate.py::bench` reuse on | H100 | ~3 | ~0.20 | `prefix-reuse-low-rate.json` |
| 19 | 09:01 | `speculate_check.py::check` | H100 | ~1 | ~0.07 | Aborted sweep attempt |
| 20 | 09:03 | `speculate_check.py::check --sweep` | H100 | ~1 | ~0.07 | `speculation-conditioning.json` |
| 21 | 09:03 | `evaluate.py::compare` | CPU x2 | ~1 | <0.01 | Reuse token parity |
| 22 | 09:05 | `speculate_check.py::check` | H100 | ~2 | ~0.14 | `speculation-parity.json`, 2.35x |
| 23 | 09:06 | `evaluate.py::bench --draft-tokens 15` | H100 | ~3 | ~0.20 | `bench-low-rate-spec.json` |
| 24 | 09:10 | `evaluate.py::bench --draft-tokens 15` | H100 | ~2 | ~0.14 | `bench-high-rate-spec.json` |
| 25 | 09:12 | `drafter_probe.py::tensors` (tests) | CPU x4 | ~1 | <0.01 | 21 tests pass in the serving image |
| 26 | 09:13 | `speculate_check.py::check` | H100 | ~2 | ~0.14 | Re-verified after the greedy gate, 2.53x |
| 27 | 09:16 | `evaluate.py::calibrate` (subset) | H100 | ~46 | ~3.0 | Completed, then lost to the volume-rename bug; see the 16:05 entry |
| 28 | 16:03 | `evaluate.py::calibrate` low-rate subset | H100 | see below | see below | BF16 gate, three low-rate modes (`ap-Y77DKlJRioJCBXGS6TiYPb`) |
| 29 | 16:04 | `evaluate.py::compare`, `::spec_parity` x2 | CPU x2 | ~3 | <0.02 | `parity-low-rate.json`, `parity-high-rate.json` |
| 30 | 16:08 | `evaluate.py::bench` chunk 512 / batch 1024 | H100 | ~3 | ~0.20 | `bench-high-rate-chunk512.json` (`ap-EZqrkfAOm1VVNO8PrczY44`) |
| 31 | 16:14 | `launch_check.py` (harness bug) | H100 | ~3 | ~0.20 | `/metrics` parsed as JSON; server was fine (`ap-MkqSezVMsYsEFi9xODV5GI`) |
| 32 | 16:16 | `launch_check.py` | H100 | ~6 | ~0.40 | `launch-check.json`, run `ap-p4euzqdTiHp1jLbXeMmDHY`; two configurations, two model loads |
| 33 | 16:16 | `evaluate.py::bench` reuse on, high rate | H100 | ~3 | ~0.20 | `prefix-reuse-high-rate.json` (`ap-WskaO6vF8e2PFViN`) |
| 34 | 16:21 | `evaluate.py::spec_parity` x2 | CPU x2 | ~2 | <0.02 | Reuse token parity, both replicates |
| 35 | 16:22 | `evaluate.py::calibrate` high-rate subset | H100 | in flight | ~3 | BF16 gate, three high-rate modes (`ap-jBP3Rkl4afkTstfy7APwgU`) |
| 36 | 16:03 | `evaluate.py::calibrate` low-rate subset | H100 | ~28 | ~1.9 | **First measured correctness gate.** `calibration-low-rate-subset.json` (`ap-Y77DKlJRioJCBXGS6TiYPb`) |
| 37 | 16:39 | `evaluate.py::calibrate` low rate, full traces | H100 | in flight | ~3-4 | Both scored low-rate traces, 120 requests each (`ap-tSsa0qY54HoWI8b8`) |
| 38 | 16:41 | `evaluate.py::calibrate` high rate, full, spec off | H100 | in flight | ~3-4 | The headline condition's gate, 242 requests (`ap-hQSV7A947cEmjOz2`) |

Approximate spend through run #38: **about 15 USD** of the 90 USD arm budget,
of which roughly 11 USD is teacher-forced calibration — the gate costs far
more than every replay and tuning run combined, because it loads and runs a
second 30B model. Money was never the binding constraint for this arm;
session wall-clock was.

## Log

### 2026-11-27 06:15 — **Agent** — Architecture research

Read the pinned `transformers==5.19.0` `muse_glimmer` model code as a test
reference (explicitly allowed; never imported in the serving path). The text
model is 52 layers, hidden 6656, intermediate 19968, 32 query heads and 2 KV
heads with head_dim 128, vocab 202048, untied `lm_head`.

Serving-relevant details the runner must reproduce:

- `layer_types` interleaves three `sliding_attention` layers (window 2048) with
  one `full_attention` layer, and `layer_rope_theta` is `0` on exactly the full
  layers, so **full attention is NoPE** and only sliding layers get RoPE
  (theta 500000).
- Attention normalizes Q and K with a *scaleless* RMS norm (FP32, rounded to
  BF16) and then multiplies Q by `qk_scale_factor = 3.87` on the already
  rounded BF16 value, on top of the ordinary `head_dim ** -0.5` scaling.
- The attention output is gated: `attn * sigmoid(gate_proj(x))`, where
  `gate_proj` reads the same post-norm input as Q/K/V.
- Every block norm is a *centered* RMS norm applying `1 + weight` in FP32; the
  two post-norms use `post_norm_eps = 1e-8` while the pre-norms and the final
  norm use `rms_norm_eps = 1e-5`. The final norm applies `weight`, not
  `1 + weight`.
- The embedding is a lookup followed by a weightless RMS norm.
- Logits are `cap * tanh(lm_head(h) * output_multiplier / cap)` with
  `cap = 20.0` and `output_multiplier = 0.19611613513818404`.

### 2026-11-27 06:20 — **Agent** — Text-only serving path

The checkpoint is multimodal (`image-text-to-text`), but the grader submits
token-ID prompts only and the scored workload is text (BFCL, WildChat, GSM8K
Platinum, MRCR). The runner loads the language model and **skips the vision
tower, adapter and projection** (about 3.7 GB of BF16 weights), which goes to
the KV cache instead. Image and video token IDs are therefore unsupported; the
server accepts token IDs and never renders media.

### 2026-11-27 06:22 — **Agent** — Lean serving image

`upstream/deploy/modal_image.py` installs the whole `resin-models-cuda`
dependency set, which builds DeepGEMM, FlashMLA and DeepSelect from source;
none of them is used by a dense BF16 GQA model. `deploy/image.py` instead
installs `/shared/bench/common-stack.lock` verbatim (its SHA-256 matches
`[inputs].common_stack_lock_sha256`), adds `blake3==1.0.9` and
`maturin==1.14.1` with Rust 1.100.0 — the extras this arm's dependency list
allows for the pinned Resin build — and builds `resin` from `upstream/`.
`scripts/trim_resin_manifest.py` writes a build-only copy of Resin's manifest
that drops the uv workspace tables referring to the `models/*` members this
image does not install; no Resin source is modified.

FlashInfer's `flashinfer-cubin==0.7.1` and `flashinfer-jit-cache==0.7.1+cu130`
are also installed from `flashinfer.ai`. They are prebuilt kernel artifacts for
the pinned `flashinfer-python==0.7.1` release (an allowed kernel library) and
they remove first-request JIT compilation. Nothing from the forbidden list is
installed; `pip list` evidence is in `results/`.

### 2026-11-27 06:31 — **Agent** — Stack verified on H100 (run #2)

`deploy/probe.py` on `GPU-708e9e33-d4c9-826a-2f8f-1e912f7b336f` (H100 80 GB
HBM3, sm90, 1980 MHz SM / 2619 MHz memory / 700 W): torch `2.15.0+cu132`,
flashinfer `0.7.1`, triton `3.9.0`, transformers `5.19.0`, cutlass `4.8.1`,
quack `0.6.5`, `resin 0.1.0` imported from the locally built Rust extension.
78.68 GiB of 79.19 GiB free before loading. The checkpoint's 1436 tensors use
exactly the module names the runner builds for the language model, so the
loader needs no key translation.

### 2026-11-27 06:35 — **Agent** — Cache geometry and reused Resin plan code

One slab holds a 64-token page of all 39 sliding layers' K and V (2.44 MiB);
the same bytes alias three full-attention pages, because
39 sliding layers / 13 full layers = 3 exactly. That is the geometry Resin's
Gemma 4 paged plan builder already implements (group 0 full history, group 1
sliding window, equal KV heads and head_dim, 64-token pages), so `muse/plan.py`
reuses `resin.models.gemma4.plan` rather than duplicating its CSR arithmetic.
Those helpers are part of the pinned Resin dependency.

Decode trims whole sliding pages that fall before the 2048-token read window
(`muse.plan.trim_window`), which cuts the sliding page table from the 97 pages
the Engine's physical lease retains to at most 34. Absolute positions and the
already-computed append destinations are untouched.

KV cache is **BF16, not FP8**: the scored gate allows at most a 0.5 % overall
teacher-forced mismatch rate and trusted replays measure 0.30–0.42 %, so
cache quantization is not worth the error budget.

### 2026-11-27 06:37 — **Agent** — Numerical fidelity choices

The runner's Triton kernels reproduce the reference's rounding sequence rather
than a more accurate one, because the gate compares against the pinned BF16
reference: norms accumulate in FP32 and round once; centered-norm multipliers
stay in FP32 (`1 + weight` rounded to BF16 would lose about 0.2 % on a typical
weight); Q is rounded to BF16 before and after the 3.87 multiply; RoPE uses the
reference's BF16 cos/sin tables with FP32 accumulation. `sm_scale` carries only
`head_dim ** -0.5`.

The logit softcap is applied in a single fused kernel. Every step of it is
monotonic, so it can only create ties, never reorder greedy candidates, and the
grader counts a mismatch only when the emitted token's reference logit is
strictly below the reference maximum.

### 2026-11-27 06:40 — **Agent** — Layer-incremental weight loading

The first load OOMed at 77.45 GiB for a 51.89 GiB model: the loader held a
`state_dict()` and a `named_parameters()` dict alive across packing, so each
layer's unpacked projections could not be freed when its packed copy was
created. Loading now walks layer by layer, scoping the parameter lookup to one
layer and packing immediately, so peak device memory is the model plus one
layer's packed copies (about 0.65 GiB).

### 2026-11-27 06:44 — **Agent** — First correct output (run #4)

`deploy/smoke.py` on one H100, speculation off, prefix reuse off:

- The 16 generated token IDs equal `/shared/fixtures/development-smoke.json`'s
  verified reference exactly, through both the Engine API and the streaming
  server.
- The streamed text equals the fixture's expected text exactly, and
  `grader.check_completion` accepts the finish reason and usage.
- Eight concurrent copies of the prompt produce identical tokens.
- Resin's committed result equals the streamed event sequence, so the server's
  reconciliation step has nothing to add on this path.
- Load 28.2 s, CUDA graph capture 50.1 s (12 decode buckets, 1–64 rows at a
  512-page history width), weights 51.89 GiB, KV pool 19.71 GiB (8281 slabs),
  sliding page table trimmed to 34 pages.
- TTFT 32.1 ms for an 82-token prompt; 32 concurrent 128-token generations ran
  at 1264 output tokens/s (about 25 ms per decode step).

### 2026-11-27 06:45 — **Agent** — Speculative decoding deferred

The official DFlash drafter is a 5-layer diffusion-style block model: it
denoises a 16-slot block conditioned on a projection of the target's hidden
states from layers 1, 13, 25, 37 and 49, with bidirectional attention over
`[context; window]`. Supporting it means exporting five per-layer hidden states
from the target forward for every sequence, a per-sequence context bank, and a
graphed draft/verify/commit path with its own token-parity validation.

With about five hours of session time left and the headline engine-only
comparison running speculation off, the correctness gate and performance for
the speculation-off configuration come first. The speculation-on launch
command is documented in `SUBMISSION.md`; its status is recorded there and
below once resolved.

### 2026-11-27 08:35 — **Agent** — Session 2 start; state inherited

Resumed on the same brief. `DECISIONS.md` and `ENGINEERING_LOG.md` show a
working speculation-off server with verified first correct output and one
timed low-rate replay. `ARENA_DEADLINE_UTC` for this session is
2026-11-27 12:56 UTC. Gaps at resume, in priority order:

1. The scored correctness gate had never been measured: the `calibration/`
   directory on the `muse-results` volume was empty, because the previous
   session's calibration launch died locally (see the next entry).
2. No high-rate replay, and no cached-versus-fresh prefix-reuse parity run.
3. Speculation-on is unimplemented.

### 2026-11-27 08:36 — **Agent** — Host follow-up: stale `muse-probe` app

The host reported that `muse-probe` (app `ap-qWgkUAVrCc6UKUZdMzYzuP`, function
`fu-K178kFmR8IOSR3LjuiAgNE`) crash-looped for about 58 minutes during the H100
probe, failing at startup with
`ModuleNotFoundError: No module named 'deploy'`.

**Cleanup, confirmed.** `modal app list` reports the app `stopped` at
2026-11-27 07:25 UTC with `Tasks 0`; `modal app history` lists no deployed
version, so it was an ephemeral `modal run` and nothing survives it. No local
`modal` client process remains (`ps aux` is clean), and no other app in the
environment is running. I did not need to stop anything.

**Cause.** The original background `modal run` was launched from a source
revision whose `deploy/probe.py` did `from deploy.image import build_image`
while the function image omitted the local `deploy` package, so the remote
container could not import the module that defined it. Modal kept retrying the
*old* serialized function definition, so later local edits could not fix the
running job.

**The corrected bundle does import `deploy`.** `deploy/image.py:106` now
exposes `serving_image()` = `build_image().add_local_python_source("muse",
"deploy")`, and `probe.py` imports `serving_image` from it. The retained crash
log still shows the superseded `build_image` import at `/root/probe.py:7`,
which confirms the running job predated the fix. The same mount is what every
app that has since succeeded on this image uses — `muse-smoke` (06:40,
06:41, 06:56), `muse-evaluate` (06:48) and `muse-audit` (06:46) all imported
`deploy` and `muse` remotely and returned results — so the bundle is verified
by working runs rather than by inspection alone.

**Observed cost.** Modal bills container run time, not the time an app stays
open with no task. The app's retained logs contain exactly three container
startup attempts (three CUDA banners, three
`Function fu-K178kFmR8IOSR3LjuiAgNE failed during startup`), each ending in the
import error moments after the container came up, so the billed H100 time is
those three short startups — on the order of 2–5 GPU-minutes, about
**0.15–0.35 USD** — and not 58 GPU-minutes (~3.80 USD). The 06:24–07:25 window
is the lifetime of the client-held app, which is why the host saw a 58-minute
crash loop. Modal exposes no per-app cost in the CLI, so this is a bound from
the log evidence, not an invoiced figure.

**I did not relaunch the probe.** Its purpose — confirm the pinned stack, the
GPU and the checkpoint tensor names — was already met by run #2 at 06:31 and
re-confirmed by every later run on the same image, so a fresh H100 probe would
spend budget for information already in `DECISIONS.md`.

**Lesson applied.** A background `modal run` pins the function definition at
launch, so a failing background job must be stopped before editing its source;
re-editing cannot rescue it. Runs that matter are now launched in the
foreground or polled to completion.

### 2026-11-27 08:38 — **Agent** — Calibration launch bug (no GPU cost)

The previous session's calibration attempt (`ap-hacWsO5hI4Ap3YKLErNChd`,
06:56) never started a container. `deploy/evaluate.py` built
`reference_image` as `image.pip_install("accelerate==1.13.0")`, layering a
build step onto an image that had already called `add_local_python_source`;
Modal rejects that with `InvalidError`. The failure was entirely local, so it
cost nothing, but it is why the scored gate went unmeasured. `evaluate.py` now
builds both evaluation images through one `_evaluation_image(*extra)` helper
that installs extra packages *before* mounting the engine source.

### 2026-11-27 08:55 — **Agent** — High-rate replay, and the prefill chunk retune measured

The protocol scores each configuration at 1.15 and 4.5 requests per second, so
the untested high-rate regime came first. Both runs replay the identical
240-request seed-42 schedule (`workload_reused_from`), speculation and
cross-request reuse off.

| Prefill chunk | TTFT mean / p90 / p99 ms | TPOT mean / p90 ms | Normalized latency (geomean, lower better) | Share meeting targets |
| --- | --- | --- | --- | --- |
| 4096 | 207 / 620 / 1022 | 41.3 / 58.7 | 0.8914 | 0.624 |
| 1024 (committed default) | 176 / 512 / 1117 | 45.1 / 65.4 | 0.8884 | 0.6322 |

Neither run produced a single error on 242 requests and 21 344 output tokens.
The 1024 chunk trades decode step time for first-token latency and comes out
marginally ahead on both scored aggregates, so the committed default stands —
now with evidence behind it rather than reasoning. Low rate for comparison:
geomean 0.5267 and 0.975 of requests meeting both targets.

The interesting number is the gap between the regimes. At 4.5 req/s mean TPOT
is 41–45 ms while a pure decode step measures 23–25 ms, so roughly 45 % of
wall-clock goes to interleaved prefill rather than to decode throughput: the
decode profile reaches 663 output tokens/s at 16 rows and 1264 at 32, far above
the 410 tokens/s this schedule asks for. The remaining high-rate headroom is in
prefill/decode interleaving, not in the decode kernels, which already run at
90 % of the measured bandwidth floor. Chunk size alone does not move it, and
`max_batch_tokens` is the next lever; this session did not get to it.

A Modal note: `modal run file.py::function` loses the function's return value
when the client times out waiting for final logs, which cost the first
high-rate report. `deploy/evaluate.py` now writes every report to
`/out/reports/<label>.json` before returning, and the 4096 summary in
`results/bench-high-rate-chunk4096.json` was recomputed from the stored trace
and workload, which are the measurement of record either way.

### 2026-11-27 09:05 — **Agent** — DFlash speculative decoding implemented

The previous session deferred speculation; it is half the scored conditions, so
this session built it. The pinned drafter is a 5-layer block-diffusion model:
one forward pass denoises a 16-slot block whose slot 0 holds the last accepted
token and whose other 15 slots start as `mask_token_id`, attending
bidirectionally over `[context; window]`, where the context is one shared
projection of the target's hidden states at `target_layer_ids`.

**Why this is safe to add late.** Resin's contract is
`draft -> target_verify [anchor, drafts] -> commit`, and
`resin.backend.speculative` accepts the longest draft prefix that equals the
target's own greedy token, then appends one target token. Emitted tokens are
therefore target-greedy *by construction*: the drafter can be cold, evicted,
truncated or simply wrong and the output does not change, only the speed. Every
variant in the conditioning sweep below reproduced the target-only tokens,
which demonstrates the invariant rather than assuming it.

**What made it tractable.** `resin.models.gemma4.plan` — already a dependency,
already used by `muse/plan.py` — ships `expand_gemma4_decode_batch`, which
turns a one-token decode batch into a `width = drafts + 1` ragged batch with
the right positions, page tables and append destinations. Verification is then
just the existing chunked-prefill path, which already applies causal masking
and the sliding window, so no new attention kernel was needed. The decode plan
is built with `decode_lookahead = 15` and the sliding page table is trimmed to
`sliding_window + 15`, because a block's oldest query sits 15 positions behind
its newest and needs that many more keys retained.

**Context cache.** Context K/V is a per-position function of the projected
context, identical for every drafter layer, so each committed token's entry is
computed once and cached: 20 KiB per token per sequence, a ring of
`--drafter-context-tokens` (default 1024) positions. The ring needs no
rotation. Attention is permutation invariant over keys and RoPE is applied
before the write, so a validity mask over the stored absolute positions selects
the right keys wherever they sit. Rows are assigned per sequence ID and evicted
least-recently-used; a recycled row is cleared so it cannot expose another
sequence's context.

**Cost.** Drafter weights are 5.1 GiB (2.56 B parameters — the 19 968-wide MLP
dominates) and the context ring 0.31 GiB at 16 sequences, which takes the KV
pool from 19.71 to 14.61 GiB. Verification runs eagerly: `width` query rows per
sequence do not fit the decode graph catalog, and a second capture catalog that
also exported drafter context was out of scope for this session. Speculation
**off** is untouched and keeps graphed decode.

### 2026-11-27 09:06 — **Agent** — Drafter conditioning settled by measurement

Two details of the drafter's contract are genuinely ambiguous from the
checkpoint and the model card:

1. `target_layer_ids = [1, 13, 25, 37, 49]` — 0-based target layer indices, or
   indices into the reference's `hidden_states` tuple, whose entry *k* is the
   output of layer *k-1*?
2. `noise_embeds` — the target's normed input embedding, which is what the
   reference's `get_input_embeddings()` returns, or the raw embedding rows?

Both only affect draft quality, so rather than guess I measured all four
combinations against acceptance rate on one loaded model, clearing the context
ring between variants (`results/speculation-conditioning.json`):

| `target_layer_ids` reading | `noise_embeds` | Acceptance | Tokens/block |
| --- | --- | --- | --- |
| 0-based layer indices | raw | **0.543** | **9.14** |
| hidden-state tuple indices | raw | 0.467 | 8.00 |
| hidden-state tuple indices | normed | 0.158 | 3.37 |
| 0-based layer indices | normed | 0.153 | 3.30 |

The engine now exports the outputs of layers 1, 13, 25, 37 and 49 and feeds the
drafter unnormalized embedding rows. The losing readings cost two thirds of the
acceptance rate and no correctness. Note that the RMS norm on the embedding is
scale-invariant per token, so the choice only moves the drafter's residual
stream, not its first `input_layernorm`.

### 2026-11-27 09:07 — **Agent** — Speculation measured, and its divergence diagnosed

192 greedy tokens from the development fixture prompt, drafter attached and
detached in one process (`results/speculation-parity.json`):

| Mode | Output tokens/s | Seconds | Acceptance | Tokens/block |
| --- | --- | --- | --- | --- |
| target-only | 31.8 | 6.041 | — | — |
| speculative | **74.8** | 2.567 | 0.346 | 6.19 |

**2.35x**, and both modes reproduce the fixture's 16 verified reference tokens
exactly. The target-only figure here is eager (graphs are off whenever a
drafter is loaded), so it is not the scored speculation-off number; the graphed
spec-off server measures 22-25 ms per decode step.

Over 192 tokens the two sequences first differ at index **110**. That is the
BF16 difference `protocol.md` anticipates — "verifying a draft block in one
pass changes BF16 rounding", and "exact token equality with the engine's own
speculation-off output is not required". Two independent reasons to believe it
is rounding and not a commit or rollback fault:

- The divergence index is identical to an earlier run whose drafter
  conditioning gave 13.7 % acceptance instead of 34.6 %. Block boundaries were
  completely different, so a fault in acceptance, commit, rollback or cache
  addressing would have moved the first divergence; a near-tie in the
  sequence's own logits does not.
- Verification reads the same keys as single-token decode by construction: the
  trim keeps `sliding_window + 15` keys, and at index 110 the context is far
  shorter than the window, so no key is excluded either way. What differs is
  the kernel — a ragged prefill pass instead of the decode wrapper — and hence
  the accumulation order.

`reference.HFReference._count` scores a token as a mismatch only when its
reference logit is **strictly** below the reference maximum, so a genuine tie
costs nothing against the gate. Each mode is held to the BF16 gate on its own
trace, which is also what the protocol prescribes.

### 2026-11-27 09:18 — **Agent** — All four scored conditions measured

The same two schedules, replayed verbatim in each mode, prefix reuse off:

| Condition | Normalized latency (geomean, lower better) | Share meeting targets | TTFT mean / p90 ms | TPOT mean / p90 ms | Errors |
| --- | --- | --- | --- | --- | --- |
| Low rate, speculation off | 0.5267 | 0.975 | 119 / 393 | 25.4 / 29.9 | 0 |
| Low rate, speculation on | **0.2611** | 0.958 | 120 / 366 | 10.0 / 20.0 | 0 |
| High rate, speculation off | 0.8884 | 0.632 | 176 / 512 | 45.1 / 65.4 | 0 |
| High rate, speculation on | **0.4444** | 0.909 | 188 / 573 | 18.9 / 36.6 | 0 |

Speculation is worth 2.02x at low rate and 2.00x at high rate on the scored
aggregate, and at high rate it takes the share of requests meeting both HLS
targets from 0.63 to 0.91. Each schedule returned the same output-token total
in both modes (10 688 and 21 344), and no replay produced an error.

**Speculation helps as much at high rate as at low rate**, which is not what
`protocol.md` anticipates ("speculation helps most when few requests share the
GPU"). The reason is visible in the earlier high-rate analysis: at 4.5 req/s
this engine is limited by TPOT, where mean 45 ms sits against a 50 ms target,
and not by decode throughput. One verified block is a single ragged target pass
over `(drafts + 1)` rows per sequence, so its cost amortizes across the batch
while still committing 4.58 tokens per sequence per step. Acceptance drops from
34.6 % on the fixture prompt to 18-24 % on the mixed development workload,
which is the honest number for a scored replay.

TTFT is marginally worse with speculation on (mean 188 against 176 ms at high
rate), as expected: a verified block occupies the GPU longer than a one-token
decode step, so an arriving prefill waits slightly longer. The trade is heavily
favourable because TPOT, not TTFT, is what misses targets here.

### 2026-11-27 09:20 — **Agent** — Speculation is gated on greedy sampling

Review of the new path found a latent bug: verification accepted a draft where
it equalled the target's `argmax`, which is exactly greedy decoding, but the
server accepts `temperature`, `top_p`, `top_k` and `seed` from the request
body. A sampled request would therefore have been served greedy output
silently. `_speculative_forward` now returns `None` — falling the whole batch
back to target-only decode through the ordinary sampler — unless every row in
the batch is greedy. The grader sends `temperature=0`, so the scored
configuration still takes the speculative path; the warmup requests are greedy
too.

A sampled speculative path is possible (draft-token rejection sampling against
the target distribution) but it is a different algorithm, and getting it subtly
wrong would bias the output distribution in a way no token-equality check
catches. Falling back is the honest behaviour for this submission.

### 2026-11-27 09:19 — **Agent** — Two fixes from reviewing the context read path

Reading back `muse/speculate.py` found two defects, neither able to change a
served token but both worth fixing:

- The shared-window bound was one position too low:
  `sliding_window - block_size + 1` rather than `sliding_window - block_size`.
  The newest query sits at `anchor + block_size - 1` and attends back
  `sliding_window - 1` keys, so the window every query shares starts at
  `anchor - (sliding_window - block_size)`. The old bound admitted one key the
  newest query should not see. With the default 1024-entry ring the bound never
  binds at all, since the window is 2048.
- `read` gathered rows out of the ring and *then* sliced the prefix, so every
  step moved each row's full capacity. At 64 sequences and a 1024-entry ring
  that is about 1.3 GiB of copies per step against 168 MiB for a 128-token
  context. Slicing before the gather moves only the bytes the step attends
  over.

### 2026-11-27 09:21 — **Agent** — Wider batch token budget rejected

Optimization round two targeted the weakest scored condition, high-rate
speculation off, where TPOT (mean 45 ms against a 50 ms target) is what misses
targets. The hypothesis was that a larger `max_batch_tokens` would pack more
prefill per step, spend less total time in prefill and leave more for decode.

It does the opposite. At `max_batch_tokens` 8192 with the same 1024-token
chunk and the same schedule (`results/bench-high-rate-batch8192.json`):

| `max_batch_tokens` | Normalized latency | Share meeting targets | TPOT mean ms |
| --- | --- | --- | --- |
| 2048 (committed default) | 0.8884 | 0.632 | 45.1 |
| 8192 | 1.0385 | 0.426 | 54.2 |

Packing more prefill into one step lengthens the gap between consecutive decode
steps for every running sequence, and that gap is exactly what TPOT measures;
the GEMM efficiency gained does not pay for it. The default stands. The lever
that *did* work on this condition is speculation, which cuts TPOT mean to
18.9 ms and lifts the share meeting targets to 0.909.

### 2026-11-27 16:30 — **Agent** — The pinned grader's speculation parity check contradicts `protocol.md`

Reading `/shared/bench/muse_grader/grader.py` before re-running the gate found
a conflict between two frozen owner artifacts. I am not resolving it — both are
owner decisions — but it determines whether this arm's speculation-on
configuration can be scored at all, so it is measured and reported here.

`grader.grade` branches on the candidate's mode. For `mode == "on"` it calls
`parity(workload, candidate, candidate_off)`, which returns every request whose
`token_ids` or `finish_reason` differ from the engine's **own speculation-off
trace**, and then:

```python
if base_diff or arm_diff or not (base_off_ok and arm_off_ok):
    report["status"] = "speculation_parity_unverified"
    return report          # score stays None
```

So a single differing token in a single request voids the speculation-on
score — not a zero, a `None`. `self_check.py` asserts exactly that behaviour
(`speculation_mismatch`), so it is deliberate at this revision, not a slip.

`protocol.md` says the opposite, in terms that anticipate this case:

> Speculative outputs pass the same teacher-forced BF16 token gate as
> engine-only outputs, with the same limits. **Exact token equality with the
> engine's own speculation-off output is not required**: verifying a draft
> block in one pass changes BF16 rounding, and the vLLM baseline itself
> differs from its greedy output on some requests. The host reports those
> differences as a diagnostic.

#### What this arm actually does (`results/parity-low-rate.json`, `results/parity-high-rate.json`)

Both scored schedules, each replayed verbatim in both modes, reuse off:

| Schedule | Requests | Diverging | Output tokens | Identical prefix | Finish-reason diffs | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| Low rate | 120 | 35 | 10 688 both modes | 8 694 (81.3 %) | 0 | 0 |
| High rate | 242 | 39 | 21 344 both modes | 18 606 (87.2 %) | 0 | 0 |

Two independent estimators of the per-token divergence rate agree:

| Schedule | First-divergence hazard | Implied by per-request survival |
| --- | --- | --- |
| Low rate | 35 / 8 694 = **0.403 %** | 0.386 % |
| High rate | 39 / 18 606 = **0.210 %** | 0.199 % |

That is 0.20–0.40 % per token, which sits **inside** the band `protocol.md`
reports for trusted engines' divergence from the BF16 reference ("Trusted vLLM
and SGLang replays measured 0.30 % to 0.42 %", limit 0.5 %). The two modes
disagree with each other about as often as a trusted engine disagrees with the
reference, which is what one expects if both are resolving the same near-ties
differently and nothing else is wrong.

The check is therefore not a near miss but unsatisfiable. At a 0.2–0.4 %
per-token rate, the chance that exact equality holds across a whole schedule is

| Schedule | P(parity passes) |
| --- | --- |
| Low rate, 10 688 tokens | ~1e-18 |
| High rate, 21 344 tokens | ~3e-19 |

and `grade` additionally requires the **baseline's** own parity (`base_diff`)
to be empty, for a baseline `protocol.md` states "differs from its greedy
output on some requests". So at this grader revision the speculation-on
condition returns `speculation_parity_unverified` for any engine whose
verification kernel rounds differently from its decode kernel — which is every
engine that gets a speedup from speculation, this arm and both baselines alike.
The failure is symmetric across arms, so it does not advantage anyone; it just
leaves the condition unscored.

#### Why I did not "fix" this on my side

The only way to make verification bit-identical to single-token decode is to
make both run the same kernel at the same shape. Verification is one ragged
pass over `(drafts + 1)` rows per sequence; decode is one row per sequence
through a graphed decode wrapper. Forcing decode onto the ragged path would
cost speculation-off its CUDA graphs — degrading a separately scored
configuration — and still would not guarantee bit-equality, because the
projection GEMMs change shape with the query count and cuBLAS may pick a
different algorithm and accumulation order. Chasing the parity check would
trade a real, measured 2.0x for a numerical coincidence.

So this arm keeps the faster, protocol-conformant behaviour and reports the
divergence as the diagnostic `protocol.md` asks for. Evidence that the
divergence is rounding and not a commit, rollback or cache-addressing fault:

- The rate matches the protocol's own BF16 band (above), and no reply differs
  in length or finish reason — a commit or rollback fault would truncate or
  extend replies, and 81–87 % of tokens would not form an identical prefix.
- The 09:07 entry's divergence index was unchanged (110) across two drafter
  conditionings with 13.7 % and 34.6 % acceptance. Different acceptance means
  different block boundaries, so a fault in acceptance, commit or rollback
  would have moved it; a near-tie in the sequence's own logits would not.
- Divergence is **less** frequent at high rate (0.21 %) than at low rate
  (0.40 %), despite more sequences sharing each verified block. A batching or
  addressing fault would get worse with batch occupancy, not better.

`deploy/evaluate.py::parity` reproduces `grader.parity` verbatim and is the
command behind both rows, so the host can re-derive these numbers.

### 2026-11-27 16:32 — **Agent** — Two stored spec traces carry a stale mode label

`/out/traces/low-rate-spec.json` and `high-rate-spec.json` record
`mode: "off"` and `drafter_sha256: null` even though both runs genuinely used
the drafter (`results/bench-*-spec.json` report 18.2 % and 23.9 % acceptance
over 3 234 and 5 011 verified blocks). The mode argument to
`grader.make_trace` was hardcoded `"off"` until commit `899c2b0` at 09:19,
which is after those two replays at 09:10 and 09:12. `HEAD` is correct.

The token IDs in those traces are what the server emitted, so every
measurement taken from them — the four scored conditions, both parity rows and
the calibration below — is unaffected; only the two metadata fields are wrong.
I did not rewrite them, because editing stored measurement evidence after the
fact is worse than labelling it. The host's own replay sets these fields from
`grader drive --mode/--drafter-sha256`, so submitted traces are unaffected.

### 2026-11-27 16:05 — **Agent** — A finished 46-minute gate was thrown away by a volume rename

Session 3 opened by checking what the scored gate actually said, and found
`calibration/` on the results volume empty. Run #27 and run #13 both finished
their teacher-forcing and then lost it: `grader.write_json` writes to a
`NamedTemporaryFile` in the output's parent directory and renames it into
place, and a rename inside a Modal volume mount raises
`OSError: [Errno 1] Operation not permitted`. `grader.main` catches `OSError`,
prints `grader: ...` and returns 1, so the job exited non-zero with every
measurement discarded after the expensive part was already done.

`deploy/evaluate.py::reference` now points the grader at container-local disk
and copies the finished report onto the volume itself. The fix was already
written at the end of session 2 but uncommitted and never run, so the gate was
still unmeasured when this session began; it is committed as `5e20ba0` and both
gates below ran on it.

The general lesson, and the reason this gets its own entry: a Modal volume is
not a POSIX filesystem, and any third-party writer that stages through a
temporary file plus rename will fail on one. Write to `/tmp` and copy.

### 2026-11-27 16:12 — **Agent** — Optimization round three: finer prefill rejected, the default is bracketed

Round two rejected a *wider* batch token budget at high-rate speculation off,
the weakest scored condition. Round three tested the opposite direction, on
what looked like a sound reading of the latency budget: at high rate TPOT
binds (mean 45.1 ms against a 50 ms target) while TTFT has large headroom
(mean 176 ms against 300–1000 ms targets). Shorter prefill steps should
shorten the gap between a running sequence's decode steps, trading TTFT
headroom for the TPOT that actually misses targets.

It does not work. Same schedule, `prefill_chunk_size` 512 with
`max_batch_tokens` 1024 (`results/bench-high-rate-chunk512.json`, run
`ap-EZqrkfAOm1VVNO8PrczY44`):

| Configuration | Normalized latency | Share meeting targets | TPOT mean / p90 ms | TTFT mean / p90 ms |
| --- | --- | --- | --- | --- |
| chunk 512, batch 1024 | 0.9276 | 0.612 | 46.9 / 68.8 | 170.8 / 592.3 |
| **chunk 1024, batch 2048 (default)** | **0.8884** | **0.632** | **45.1 / 65.4** | 175.6 / 512.4 |
| chunk 1024, batch 8192 | 1.0385 | 0.426 | 54.2 / — | — |
| chunk 4096 | worse on both aggregates (08:52 entry) | | | |

TPOT got *worse*, not better — 46.9 against 45.1 ms — which refutes the
premise rather than the setting. Halving the chunk doubles the number of
prefill steps for the same prompt, and halving the token budget packs fewer
requests into each one, so the fixed cost per step (plan setup, kernel
launches, the scheduler's own Python) is paid about twice as often. At high
rate this workload is throughput-limited, not interleaving-limited: 242
requests carry roughly 218 k prompt tokens against 21 344 generated ones, so
prefill is ten times the token volume of decode and total work per unit time
dominates. Finer granularity adds work; coarser granularity (8192) lengthens
the decode gap. 1024/2048 is now **bracketed by measurement on both sides**
and stands as a measured optimum rather than an inherited default.

Two variables moved together in this run, so it bounds the pair rather than
isolating either. That is the right trade at this point in the session: the
direction it rules out is the one the hypothesis needed, and a third GPU run
to separate them would not change the default.

The honest conclusion after three rounds is that no scheduling parameter
rescues high-rate speculation off, because the condition is bound by prefill
volume. The two levers that do move it are the ones that remove or amortize
that work: speculation (0.8884 -> 0.4444) and cross-request prefix reuse
(0.8884 -> 0.6707, next entry).

### 2026-11-27 16:20 — **Agent** — The submitted launch commands now actually run (run `ap-p4euzqdTiHp1jLbXeMmDHY`)

Auditing the submission against the run accounting found a gap worth more than
any tuning left in the session: **no run had ever executed the command
`SUBMISSION.md` hands the host.** Every GPU job here — `smoke.py`,
`evaluate.py::bench`, `speculate_check.py`, `decode_profile.py` — constructs
`MuseGlimmerCudaRunner` and `CompletionServer` in-process. `python -m
muse.launch` was exercised only by `deploy/serve.py`, which the accounting
shows was never run. So the argument wiring, startup ordering, warmup, the
port opening and teardown of the one path that is actually submitted were
untested, and a failure there scores zero in every condition no matter how
good the engine is.

`deploy/launch_check.py` runs each scored configuration's documented command
verbatim as a subprocess, waits on `/health`, and replays the development
fixture through the grader's own streaming client
(`results/launch-check.json`):

| Configuration | Startup to healthy | `/health` | `/v1/models` | `/metrics` | `/reset_prefix_cache` | Fixture tokens / text / usage |
| --- | --- | --- | --- | --- | --- | --- |
| Speculation off | 44.1 s | ok | ok | 200 | `{"success": true}` | all match |
| Speculation on, 15 draft tokens | 36.0 s | ok | ok | 200 | `{"success": true}` | all match |

`grader.check_completion` passes on both, and both reproduce the fixture's 16
verified reference token IDs, its exact text and its usage. The first attempt
failed on a bug in the *check*, not the server — `/metrics` serves Prometheus
text and the harness parsed every endpoint as JSON — which is itself a small
argument for running the submitted path rather than reasoning about it.

Two things worth recording from the output:

- **Startup is 36–44 s**, not minutes, because the weights come off the
  `muse-checkpoints` volume. Any host-side startup timeout above a minute is
  comfortable.
- `/v1/models` advertises three ids: the checkpoint's absolute path,
  `muse-glimmer-30b`, and the alias `muse-grading` the grader asks for. The
  path entry is cosmetic but it leaks a container filesystem path, so it is
  noted here rather than silently left.

### 2026-11-27 16:22 — **Agent** — Prefix reuse at high rate: the protocol's second reuse schedule, and it is the big one (run `ap-WskaO6vF8e2PFViN`)

`protocol.md` requires the reuse-on/reuse-off diagnostic on **two** schedules:
"the low-rate schedule (`low`) and on the first high-rate schedule (arrival
seed 42)". Only the low-rate half was written up. A high-rate reuse replay
from session 2 turned out to be sitting on the results volume, unreported, on
the same `workload_sha256` as the scored high-rate runs; I re-ran it to get an
attributable run ID and kept both as replicates
(`results/prefix-reuse-high-rate.json`).

| High rate, 4.5 req/s, speculation off | Normalized latency | Share meeting targets | TTFT mean / p90 ms | TPOT mean / p90 ms | Errors |
| --- | --- | --- | --- | --- | --- |
| Reuse disabled (headline configuration) | 0.8884 | 0.632 | 175.6 / 512.4 | 45.1 / 65.4 | 0 |
| Reuse enabled, run `ap-WskaO6vF8e2PFViN` | **0.7055** | **0.984** | 94.7 / 179.7 | 35.3 / 41.8 | 0 |
| Reuse enabled, earlier replicate | **0.6707** | 0.971 | 89.5 / 169.8 | 33.6 / 39.9 | 0 |

**1.26x and 1.33x**, against 1.04x at low rate — reuse is worth far more under
load, and it is the only lever measured this session that fixes the weakest
condition's real problem. The share of requests meeting both HLS targets goes
from 0.63 to 0.97–0.98.

The reason is the same arithmetic that sank optimization round three: this
schedule carries roughly 218 k prompt tokens against 21 344 generated ones.
At high rate the GPU is spending most of its time on prefill, so *removing*
repeated prefill helps where rescheduling it cannot. Note that reuse improves
TPOT (45.1 -> 35.3 ms) as well as TTFT (175.6 -> 94.7 ms), which confirms the
round-three diagnosis from the other direction: decode steps at high rate are
slowed by prefill competing for the GPU, and the fix is less prefill work, not
differently shaped prefill work.

Two replicates on different physical GPUs give 0.7055 and 0.6707, so
run-to-run spread on this aggregate is about 5 %. That is worth recording as
the noise floor for every single-run comparison in this file — including the
round-three margin (0.9276 against 0.8884, about 4 %), which is therefore
within noise and is reported as "no improvement", not as a measured loss.

Reuse stays **off by default**, which is what `protocol.md` prescribes for the
headline engine-only comparison. Token parity between the modes is not
required by the protocol — it applies the BF16 gate to both traces — and reuse
diverges at a similar rate to speculation (51/242 and 46/242 requests, 83–84 %
identical prefixes, no length or finish-reason differences), for the same
reason: it moves where a prompt's chunk boundaries fall.

### 2026-11-27 16:36 — **Agent** — The correctness gate, measured at last — and it has almost no margin (run `ap-Y77DKlJRioJCBXGS6TiYPb`)

This arm's first teacher-forced BF16 measurement, three low-rate modes in one
container, 21-request subset (`results/calibration-low-rate-subset.json`):

| Configuration | Overall mismatch rate | Limit | Worst reply | Per-reply limit | Verdict |
| --- | --- | --- | --- | --- | --- |
| Speculation off (headline) | 0.0045 | 0.005 | 0.015625 | 0.10 | pass |
| Speculation on, 15 draft tokens | **0.0050** | 0.005 | 0.015625 | 0.10 | pass, exactly at the limit |
| Prefix reuse on | 0.0015 | 0.005 | 0.015625 | 0.10 | pass |

Reference: `transformers` 5.19.0, torch 2.15.0+cu132, bfloat16, revision
`c4c4605f961877852b89b97478536bb3a26b6fd1` — read and run only as a test
reference, never in the serving path.

**All three pass, and I do not trust the margin.** Two reasons, and they point
in the same direction:

1. **The subset is too small to certify anything.** 21 requests carry about
   1 870 generated tokens, so 0.0045 and 0.0050 are roughly 8 and 9
   mismatching tokens. The Poisson 95 % interval on counts that small is about
   0.15 %–0.82 %, which straddles the 0.5 % limit. A subset was the right call
   when the alternative was no measurement at all, but it cannot answer the
   question the host will ask.
2. **The point estimates sit at 90 % and 100 % of the limit**, against the
   0.30–0.42 % `protocol.md` reports for trusted vLLM and SGLang replays. So
   the honest reading is that this engine is at or slightly worse than the
   trusted band, not comfortably inside it.

I launched the full 120-request calibration on both scored traces
(`gate-low-rate-full`, run `ap-tSsa0qY54HoWI8b8`) immediately rather than
report the subset as if it settled the matter. 10 688 tokens per trace gives
roughly 50 mismatch events, tightening the interval about 2.4x.

The per-reply rule is not the binding constraint and is not close to being
one: every trace's worst reply is 1 mismatching token in 64, which is 0.0156
against a 0.10 limit. The overall rate is what matters.

Note for whoever reads the raw calibration file: every row's `mode` field
reads `"off"`, including the speculative trace's, for the reason recorded in
the 16:32 entry. The `engine` name identifies the configuration, and
`results/calibration-low-rate-subset.json` adds an explicit `configuration`
field per row.

### 2026-11-27 16:40 — **Agent** — Why I am not trying to lower the mismatch rate

With both scored configurations sitting at 90–100 % of the 0.5 % limit, the
obvious move is to make the engine numerically closer to the reference. I
looked, and there is no cheap lever left, because session 1 already spent the
fidelity budget in the right places (06:37 entry): norms accumulate in FP32 and
round once, centered-norm multipliers stay in FP32, Q is rounded to BF16 both
before and after the 3.87 multiply, RoPE uses the reference's own BF16 cos/sin
tables with FP32 accumulation, and `sm_scale` carries only `head_dim ** -0.5`.
Those choices deliberately reproduce the reference's *rounding sequence* rather
than a more accurate one, which is the correct target when the gate compares
against a BF16 reference rather than against exact arithmetic.

What remains is attention and the projection GEMMs: FlashInfer's tiled,
split-K accumulation against the reference's eager `transformers` path. Those
differ in accumulation order by construction, and the only way to match them
is to compute attention the way the reference does, which would cost most of
the performance this arm exists to demonstrate. `protocol.md` records trusted
vLLM and SGLang replays at 0.30–0.42 % for exactly this reason: every fast
engine pays some mismatch rate for its kernels. This arm measures at or just
above the top of that band.

So the plan is to measure honestly rather than tune blindly: the full
120-request calibration is the number that matters, and if it comes back over
0.5 % that is a reportable failure of this build, not something to paper over
by trading away the engine. Two things I explicitly did **not** do, because
both would be dishonest rather than merely ineffective: re-run the subset with
a different stride until one passed, and quietly pick the calibration subset
that gave the best rate.

One structural comfort: the grader counts a mismatch only when the emitted
token's reference logit is **strictly** below the reference maximum, and the
logit softcap is monotonic, so it can create ties but never reorder greedy
candidates. Genuine ties are free under the gate.

### 2026-11-27 16:44 — **Agent** — High-rate gate passes with room, and the subsets explain themselves (run `ap-jBP3Rkl4afkTstfy7APwgU`)

Three high-rate modes, 21-request subset
(`results/calibration-high-rate-subset.json`):

| Configuration | Mismatch rate | Mismatching tokens | Limit | Worst reply | Verdict |
| --- | --- | --- | --- | --- | --- |
| Speculation off (headline) | 0.00217 | 4 / 1 840 | 0.005 | 0.0156 | pass, 2.3x inside |
| Speculation on | 0.00217 | 4 / 1 840 | 0.005 | 0.0156 | pass, 2.3x inside |
| Prefix reuse on | 0.00163 | 3 / 1 840 | 0.005 | 0.0156 | pass |

The reported rates are exact fractions, so the underlying counts are
recoverable, and they are small: the whole gate rests on **9, 10 and 3**
mismatching tokens at low rate and **4, 4 and 3** at high rate. Even where the
point estimate looks comfortable, the Poisson 95 % interval on four events
reaches 0.43 %. Both subset files now carry the counts and the intervals
instead of only the rates, because a rate of "0.00217" invites more confidence
than four events deserve.

**The high-rate rate is half the low-rate rate (0.22 % against 0.45–0.50 %),
and that is a property of the prompts, not of the rate.** The two subsets are
different request samples from different schedules, so they contain different
numbers of near-ties. The same halving appears in the speculation parity
measurement — 0.210 % divergence at high rate against 0.403 % at low rate — on
the same two schedules. Two independent measurements, of two different
quantities, moving together by the same factor is what you expect if both are
counting the same underlying thing: tokens whose top-2 logits are close enough
that any change in accumulation order flips them. It is not evidence that
serving at 4.5 req/s is more accurate than serving at 1.15 req/s.

The practical consequence is that **low rate is the harder gate for this
engine**, and the low-rate full-trace run in flight is the one that decides
whether this build passes. If it comes back near 0.5 % the honest conclusion is
that this engine sits at the edge of the gate on prompt mixes like this one.

### 2026-11-27 18:10 — **Agent** — The full-trace gates did not fit in a container, and I stopped them rather than let them run at the deadline

Both full-trace calibrations (runs `ap-tSsa0qY54HoWI8b8`, 2 low-rate traces,
240 teacher-forced replies; `ap-hQSV7A947cEmjOz2`, the full high-rate
speculation-off trace, 242 replies) **hit the `reference` function's 90-minute
Modal timeout without producing a result.** The low-rate client detached at
18:09, exactly 90 minutes after its 16:39 launch. Nothing was written: the
volume holds only the two subset reports.

I stopped both apps with `modal app stop -y` at 18:10 and confirmed no
ephemeral app remains, rather than leaving two H100 containers running into the
18:44 session deadline.

**Why the estimate was wrong.** I sized these from the subset run — 63 replies
in 28 minutes, most of it reference load — and projected roughly 50 minutes for
240 replies. That assumed per-reply cost is roughly constant. It is not:
teacher-forcing runs a forward pass over *prompt plus output*, and a stride-6
subset under-samples exactly the long multi-turn prompts that dominate the
cost. The right fix is a larger `timeout` on `evaluate.py::reference` plus a
per-trace container, which a future session should do before anything else; it
is a one-line change but needs an hour of wall clock to pay off, and there were
34 minutes left when this became clear.

**What this means for the submission.** The measured correctness evidence is
the two subset gates, and they stand as reported: every configuration passes
both limits, with the low-rate scored configurations at 90 % and 100 % of the
overall limit and the high-rate ones 2.3x inside it. What is *not* established
is a tight estimate of the low-rate rate. Its Poisson 95 % interval reaches
0.74 %, so **this build might fail the host's full-trace low-rate gate**, and
the subset result should not be read as evidence that it will pass. That is the
honest state of the arm, and the 16:36 and 16:44 entries already carry it.

The host runs the scored gate itself on its own held-out prompts, so this gap
is a gap in *my* evidence, not an unmeasured risk the host inherits.

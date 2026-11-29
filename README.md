# Muse Glimmer 30B on Resin

A BF16 streaming inference server for
[`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B)
(revision `cec94fcfd6512f2cfe708138c32533b346ea4f69`) on one H100 80 GB, built
as an out-of-tree runner on [Resin](https://github.com/ekzhang/resin).

Resin owns scheduling, admission and the paged KV cache. This package adds the
Muse Glimmer model runner (paged BF16 forward pass, Triton kernels, graphed
decode), an optional DFlash speculative decoder, and an OpenAI-style streaming
`/v1/completions` server. Resin is a normal dependency, pinned to
[`157eb81`](https://github.com/ekzhang/resin/commit/157eb81dbfe39b7b31948c0a2dcc65dcaa65d1a0),
and used unmodified.

## Results

Held-out replay of 1,000 requests on one H100, at 1.15 and 4.5 requests/s.
Each timed group ran vLLM, then this engine, then vLLM again on the same GPU
with identical arrivals. The score is the geometric mean of per-request speedups
against the two vLLM replays, so 1.0 means vLLM parity. Cross-request prefix
reuse was off throughout. Every condition passed the teacher-forced BF16
token gate (overall mismatch at most 0.5 %).

| Speculation | 1.15 req/s | 4.5 req/s |
| --- | --- | --- |
| Off | 0.889x | 0.040x |
| DFlash, 15 draft tokens (both engines) | **1.170x** | 0.521x |

At light load the engine's time to first token beats vLLM's. Its time per
output token is about 25 % higher without speculation.

The 4.5 req/s collapse is mostly a configuration limit, not a Resin limit.
`--max-num-seqs` defaults to 64, which caps decode throughput at roughly 1.4k
tokens/s on this model. That is about half of what the held-out schedule
demands, so the waiting queue grows for the whole replay. The default was tuned
on a development workload with about 7.5x shorter outputs. Raise it, within KV
memory, before serving heavy traffic.

## Install

Linux, CUDA 13.x, Python 3.12, and Rust 1.95 or newer (Resin's core crate needs
it). To get the exact stack the results used:

```bash
scripts/build_env.sh
```

That script installs `deploy/common-stack.lock` with hashes, the FlashInfer
prebuilt kernels, Resin from git, and then this package with `--no-deps`.
`deploy/image.py` builds the same stack as a Modal image.

For development, a plain install resolves loose versions instead:

```bash
pip install -e ".[test]"
```

## Serve

`$CHECKPOINT` must be a local directory named for the checkpoint revision.

```bash
# speculation off
muse-serve --checkpoint "$CHECKPOINT" --port 8000 --no-prefix-cache
```

```bash
# DFlash speculation, 15 draft tokens
muse-serve --checkpoint "$CHECKPOINT" --drafter "$DRAFTER" \
  --speculative-draft-tokens 15 --port 8000 --no-prefix-cache
```

`$DRAFTER` is `meta-models/Muse-Glimmer-30B-assistant` at
`c676cce91658f9568aaf264a416211e2782735b7`, also in a directory named for its
revision. `python -m muse.launch` works too.

| Flag | Default | Purpose |
| --- | --- | --- |
| `--context-length` | 32768 | Prompt plus output budget |
| `--max-num-seqs` | 64 | Concurrent requests and the decode graph catalog cap (see Results) |
| `--prefill-chunk-size` | 1024 | Chunked-prefill tokens per step |
| `--max-batch-tokens` | 2048 | Prefill tokens per step across requests |
| `--static-memory-fraction` | 0.93 | VRAM fraction for weights and cache |
| `--cuda-graph-decode` | `full` | Graphed decode; `disabled` for debugging |
| `--speculative-draft-tokens` | 0 | DFlash draft tokens per step |
| `--drafter` | `$MUSE_DRAFTER` | Local DFlash drafter directory |
| `--drafter-context-tokens` | 1024 | Per-sequence target hidden states the drafter may read |
| `--prefix-cache` / `--no-prefix-cache` | off | Cross-request prefix reuse through Resin's prefix cache |

### Interface

- **`POST /v1/completions`** with model `muse-grading`, a token-ID array in
  `prompt`, and `stream=true`. It returns `text/event-stream` in this order:
  1. a `prompt_token_ids` echo;
  2. one event per generated token, with `token_ids` and text;
  3. a finishing event with `finish_reason` and `usage`;
  4. `data: [DONE]`.
- **`POST /reset_prefix_cache`** drops reusable prefixes.
- **Other endpoints:** `GET /health`, `GET /v1/models` and `GET /metrics`.

## Known limits

- **Speculation is greedy only.** A request with `temperature > 0` makes its
  batch fall back to target-only decode.
- **Speculative verification runs eagerly.** It goes through Resin's ragged
  prefill path, so speculation-on decode has no CUDA graphs. Speculation-off
  keeps graphed decode.
- **Speculative output is not bit-identical to target-only output.** Greedy
  speculative and target-only tokens diverge on about 0.2–0.4 % of tokens.
  Verification uses different kernel shapes, which changes BF16 accumulation
  order. Each mode passes the BF16 reference gate on its own.
- **No media input.** The vision tower is not loaded; prompts are token IDs
  only.

## Tests

```bash
python -m pytest -q
```

The GPU-dependent tests skip when Resin's extension or torch is missing.

The Modal apps in `deploy/` need a Modal account and the checkpoint on a
volume:
- `probe`, `serve`, `decode_profile`, `drafter_probe` and `audit` stand alone.
- `smoke`, `launch_check`, `evaluate` and `speculate_check` replay through the
  Muse grader's streaming client and its development fixture, which are not
  part of this repository. Point `MUSE_GRADER_DIR` and `MUSE_SMOKE_FIXTURE` at
  local copies.

## Provenance

Claude Opus 5.5 wrote this engine in a six-hour isolated session on Resin,
working only from Resin itself, the allowed kernel libraries, papers and the
model card. `docs/arena/` keeps that session's decision log, engineering log
and original submission notes unchanged. `results/` holds the development
measurements they cite.

## License

Apache-2.0. Resin is a separate Apache-2.0 project by Eric Zhang.

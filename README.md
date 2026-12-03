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


| | |
|---|---|
| <img width="450" alt="ttft" src="https://github.com/user-attachments/assets/7dc9a277-4301-4230-99cc-27add5015f55" /> | <img width="450" alt="decode-step-time-vs-load" src="https://github.com/user-attachments/assets/52ed980f-f21b-4ca1-bb09-c3468eeb688c" /> |

At light load the engine's time to first token beats vLLM's. Its time per
output token is about 25 % higher without speculation.

The 4.5 req/s collapse is mostly a configuration limit, not a Resin limit.
`--max-num-seqs` defaults to 64, which caps decode throughput at roughly 1.4k
tokens/s on this model. This was a choice of the model, and I did not intervene. I am investigating why it imposed that constraint upon itself

## Known limits

- **Speculation is greedy only.** A request with `temperature > 0` makes its
  batch fall back to target-only decode.
- **Speculative verification runs eagerly.** We default to Resin's ragged
  prefill path, so speculation-on decode has no CUDA graphs.
- **Speculative output is not bit-identical to target-only output.** Greedy
  speculative and target-only tokens diverge on about 0.2–0.4 % of tokens.
- **No media input.** Solely tested on text-only.

## Provenance

Claude Opus 5.5 wrote this engine in a six-hour isolated session on Resin,
working only from Resin itself, the allowed kernel libraries, papers and the
model card. `docs/arena/` keeps that session's decision log, engineering log
and original submission notes unchanged. `results/` holds the development
measurements they cite.


Hours per arm: 6

Upstream Resin does NOT currently contain an example for Muse Glimmer. PR open for review!

SGLang didn't have a H100 launch command and no H100 numbers, while every other GPU has a benchmark table

Model information:
Muse is a 30B dense model, about 60 GB in BF16, on an 80 GB H100. I did not test multi-GPU parallelism for lack of control to tell whether a gap came from the framework or from the parallelism code.

agent's training cutoffs:
Opus 5.5's cutoff (June 2026) is before Resin's public repo appeared (Aug 2026)

Cannot use vLLM, SGLang and TensorRT-LLM via pip imports, nor their model files, schedulers, kernels, nor reading their Muse model code or configs (i.e., SGLang's Muse PR), nor running them as a backend behind your own API

I allowed FlashInfer and FlashAttention (kernel libraries), PyTorch, Triton, CUDA, plain Python packages, Hugging Face Transformers' Muse code, only as a test reference & never in the serving path, arxiv papers, blog posts, and the model card

This was enforced by:
The rule is written into each arm's brief and AGENTS.md. This only works if the agent follows it.
None of the three engines is in the arm's container image. An agent would have to install one deliberately.

Is it fair to use speculative decoding? IMO yes, HLS's best engine needed speculative decoding, and stock vLLM doesn't turn it on by default, so it's the most obvious way to beat vLLM. Muse Glimmer has a published drafter, and Resin supports MTP heads, DSpark, and separate draft checkpoints.

Funding:
- two claude $20 accounts
- modal self-funded ($300). NOTE: I am actively seeking compute grants.

HLS method, results, 0.92× engine-only / 1.91× total, agent failure patterns	HLS launch post: Introducing Humanity's Last System (Nov 20, 2026). Add hlsbench.com/traces if you quote individual runs
Related work on agent-built serving	VibeServe (arXiv 2605.06068): linked from the HLS post; I haven't read it, so read it before citing
SGLang Muse support, DFlash, "runs on a single H100"	LMSYS blog, Aug 10, 2026. For the support itself, the merged PR sgl-project/sglang#34262
Resin	github.com/ekzhang/resin and the pinned commit 1fe19de
Model	Muse Glimmer 30B paper (arXiv 2610.24628) and the checkpoint at revision cec94fc
vLLM baseline	vLLM 0.34.0, and your own measurement in this repo

For more information about HLS, please see their original post

## License

Apache-2.0. Resin is a separate Apache-2.0 project by Eric Zhang.

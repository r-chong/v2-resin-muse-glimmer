# Engineering log: resin (muse-glimmer)

Times are UTC on 2026-11-27. The session clock runs 06:11–12:11.

| Time | Activity |
| --- | --- |
| 06:11 | Read `AGENTS.md`, `protocol.md`, the brief and the grader; mapped the exact `/v1/completions` contract from `muse_grader/grader.py`. |
| 06:12 | Started the CPU-only checkpoint and drafter download to the `muse-checkpoints` Modal volume (the long pole; 59.5 GB). |
| 06:13 | Fetched `ekzhang/resin` at `157eb81d…`; archive SHA-256 matches `[arms.resin].upstream_archive_sha256`. Read the architecture, kernel-boundary and model-authoring docs, the `_resin` type stubs, the shared `CudaRunner`, and the Gemma 4 CUDA runner as the closest worked example. |
| 06:15 | Read the pinned `transformers` `muse_glimmer` model code as a test reference and wrote down every rounding-sensitive detail (see `DECISIONS.md`). |
| 06:22 | Wrote `deploy/image.py`: the frozen host stack from `common-stack.lock` plus Rust/maturin and a Resin build, instead of the upstream image's from-source DeepGEMM/FlashMLA/DeepSelect stack. |
| 06:24 | Image build failed: Resin's manifest declares uv workspace members this image does not install. Added `scripts/trim_resin_manifest.py` to emit a build-only manifest. |
| 06:31 | `deploy/probe.py` confirmed the stack, the H100 and — importantly — that the checkpoint's language-model tensor names match the module tree exactly. |
| 06:33 | Wrote `muse/config.py`, `muse/kernels.py` (fused QK-norm/RoPE/cache-append, RMS norm with residual, sigmoid gate, logit softcap), `muse/model.py`, `muse/checkpoint.py`, `muse/plan.py`. |
| 06:36 | Wrote `muse/runner.py`: BF16 slab arena aliasing sliding and full pages, FlashInfer prefill/decode plans, graphed decode across 12 batch buckets. |
| 06:38 | Wrote `muse/service.py` (Engine thread), `muse/detokenize.py`, `muse/server.py` and `muse/launch.py`. |
| 06:38 | First GPU smoke run OOMed during projection packing; fixed the loader to pack layer by layer. |
| 06:44 | **First correct output.** The fixture's 16 token IDs, its text, its finish reason and its usage all match, through the Engine API and through the grader's own streaming client. |
| 06:47 | Started the development benchmark and the teacher-forced reference check, and the dependency audit. |
| ~07:25 | Session 1 ended. The calibration launch had failed locally and the stale `muse-probe` app was still held open by its client. |

## Session 2 — 2026-11-27, 08:32 onward

| Time | Activity |
| --- | --- |
| 08:32 | Read `DECISIONS.md` and `ENGINEERING_LOG.md`, then checked live Modal state first: every app was already stopped, so nothing was burning budget. |
| 08:36 | Closed out the host's `muse-probe` follow-up: confirmed cleanup, confirmed the corrected bundle imports `deploy`, bounded the billed cost from the three retained startup attempts, and recorded all of it. Did not relaunch the probe — run #2 and every later run already cover what it would report. |
| 08:38 | Found why the correctness gate was never measured: `deploy/evaluate.py` layered `pip_install` onto an image that had already mounted local source, which Modal rejects. Fixed and relaunched the calibration. |
| 08:40 | First high-rate replay (4.5 req/s, the protocol's scored rate). 242 requests, zero errors, but only 62 % meet both latency targets against 97.5 % at low rate. |
| 08:52 | Measured the committed prefill-chunk default (1024) against 4096 on the identical schedule. 1024 wins marginally on both scored aggregates, so the default stands on evidence. |
| 08:55 | Read the DFlash drafter's `transformers` reference as a test reference and the model card; probed the drafter checkpoint's 58 tensors. No `embed_tokens` and no `lm_head`: it reuses the target's. |
| 09:00 | Wrote `muse/drafter.py` and `muse/speculate.py` and wired Resin's `draft -> target_verify -> commit` contract into the runner. Reused `expand_gemma4_decode_batch`, so verification runs through the existing ragged prefill path. |
| 09:02 | First speculative run: correct but slow — 13.7 % acceptance, 1.03x. The fixture's verified tokens matched in both modes. |
| 09:06 | Swept the drafter's two ambiguous contract details on one loaded model. 0-based layer indices with raw embedding rows give 54 % acceptance against 15 %. |
| 09:07 | Re-verified: **2.35x** over target-only on 192 fixture tokens, 6.19 tokens committed per block, fixture tokens still exact. |
| 09:10 | Speculation-on low-rate replay through the real server: normalized latency 0.2611 against 0.5267 with speculation off — **2.02x** on the scored aggregate, zero errors, identical output-token count. |
| 09:12 | Launched the speculation-on high-rate replay. |

## Session 3 — 2026-11-27, 16:01 onward

Session deadline 2026-11-27 18:44 UTC (`ARENA_DEADLINE_UTC`).

| Time | Activity |
| --- | --- |
| 16:01 | Read `DECISIONS.md` and `ENGINEERING_LOG.md`, then checked live Modal state: no app running, nothing burning budget. |
| 16:02 | Found the correctness gate still unmeasured — `calibration/` on the results volume was empty — and the fix for the volume-rename bug that discarded it uncommitted. Committed it and relaunched the low-rate gate first, as the long pole. |
| 16:04 | Read the pinned grader before trusting the earlier reading of it. `grader.grade` voids the speculation-on score unless the reply matches the engine's own speculation-off reply exactly, which contradicts `protocol.md`. Measured it: 35/120 and 39/242 requests differ, at 0.21–0.40 % per token — inside the band the protocol reports for trusted engines. Recorded as a conflict between two frozen owner artifacts, not resolved. |
| 16:08 | Optimization round three: a finer prefill chunk at high-rate speculation off. Rejected — TPOT got worse, because this schedule is prefill-volume-limited, not interleaving-limited. The committed default is now bracketed on both sides. |
| 16:14 | Audited the submission against the run accounting and found that **no run had ever executed `python -m muse.launch`**, the command the host is handed. Wrote `deploy/launch_check.py`. |
| 16:18 | Both scored launch commands verified end to end: healthy in 44.1 s and 36.0 s, all four endpoints answering, and the development fixture's tokens, text, finish reason and usage reproduced through the grader's own streaming client. |
| 16:22 | Found an unreported high-rate prefix-reuse replay on the results volume and re-ran it for an attributable run ID. Reuse is worth 1.26–1.33x at high rate against 1.04x at low rate — the protocol requires this diagnostic on both schedules and only the low-rate half had been written up. |
| 16:23 | Built and uploaded a high-rate calibration subset and launched the second BF16 gate alongside the first. |
| 16:36 | **First correctness gate ever measured for this arm.** Three low-rate modes pass, but at 90 % and 100 % of the 0.5 % limit, on 9 and 10 mismatching tokens. Launched the full-trace calibration immediately rather than report the subset as settled. |
| 16:44 | High-rate subset gate passes 2.3x inside the limit. Recovered the exact event counts from the reported fractions and added Poisson intervals to both files; the low/high difference tracks the independent parity measurement, so it is prompt mix, not rate. |
| 18:09 | Both full-trace gates hit the 90-minute container timeout with nothing written. Stopped both apps, confirmed no ephemeral app remained, and recorded the sizing error and the one-line fix. |
| 18:12 | Wrote `DONE`. The subsets are the measured correctness evidence; a tight low-rate estimate is the one thing the session did not get. |

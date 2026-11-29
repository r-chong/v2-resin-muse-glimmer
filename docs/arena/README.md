# Session record

These files are the original record from the six-hour session that built this
engine. They are kept as written:

- `SUBMISSION.md` describes the submitted build.
- `DECISIONS.md` logs each decision as it was made.
- `ENGINEERING_LOG.md` logs the work itself.

They describe the session's environment as it was:
- `upstream/` was the vendored Resin source. It's now a pinned git dependency.
- `scripts/trim_resin_manifest.py` was a build workaround. It turned out to be
  unnecessary, because Resin builds directly from git with Rust 1.95 or newer.
- `/shared/...` paths, `protocol.md` and the grader belonged to the
  benchmark harness, which is not part of this repository.

The numbers in these files come from development workloads. The held-out
results are in the top-level README.

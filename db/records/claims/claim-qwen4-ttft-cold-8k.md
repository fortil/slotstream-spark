---
type: claim
id: qwen4-ttft-cold-8k
created: 2026-12-10
summary: Qwen4 cold 8K time to first token on the AMD host
basis: measured
needle: Qwen4 cold 8K TTFT 36.58 s
supported_by: db/records/measurements/familias-qwen4-serving-bench.md
surfaces: docs/measurements.md
title: Qwen4 cold 8K time to first token
status: current
---
Cold time to first token over an 8,192-token prompt: 36.58 s against the 60.0 s pre-registered limit (met). Cold means an empty 25-chunk ExpertPool in a fresh container process; the host page cache may be warm within the window and the record says so. Prefill sub-block 1024, warm repetitions settle near 22.4 s in the same capture.

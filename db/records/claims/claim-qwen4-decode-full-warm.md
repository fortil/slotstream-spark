---
type: claim
id: qwen4-decode-full-warm
created: 2026-12-10
summary: Qwen4 warm full-pool decode throughput on the AMD host
basis: measured
needle: Qwen4 25-chunk warm decode 8.44 tok/s
supported_by: db/records/measurements/familias-qwen4-serving-bench.md
surfaces: docs/measurements.md
title: Qwen4 warm full-pool decode throughput
status: current
---
First measured decode throughput of Qwen4-35B-A3B on the AMD host (gfx1151, image sha256:473c1cef): 8.44 tok/s, the median of 15 warm repetitions across 3 fixed prompts (prose-512, code-512, tool-high at effort high), 128 new tokens each, 32K window, batch 1, QSA_BLOCK_M 8, the 10,240-slot expert pool configured with zero evictions and zero warm re-reads. The 10.0 pre-registered target was not met; the figure is the baseline the throughput levers start from. Decode numerics match the tool-calling gate's certified engine generation on the frozen 40-token tool-high control prefix (the certified_numerics bar); any broader numerics statement would exceed the control's scope.

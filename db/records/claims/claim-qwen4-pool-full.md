---
type: claim
id: qwen4-pool-full
created: 2026-12-10
summary: Qwen4 full expert pool residency and streaming behavior on the AMD host
basis: measured
needle: Qwen4 pool 10,240 records across 25 chunks, 0 evictions, 0 warm re-reads
supported_by: db/records/measurements/familias-qwen4-serving-bench.md
surfaces: docs/measurements.md
title: Qwen4 full expert pool residency
status: current
---
The full serving profile holds all 10,240 expert records (25 chunks of experts.bin, 24.38 GiB) resident next to the resident neighbor under the guard, with zero evictions and zero warm re-reads in decode-full, ttft-2048-full and ttft-8192-full. The streamed 14-chunk profile runs the LRU with exact capacity conservation (105,276 evictions equal 111,156 misses minus the 5,880 capacity) and stays token-identical to the full profile. Frozen-prompt routing activates 9,726 of 10,240 records (maximum layer residency 253 of 256), reported as informational routing coverage; per-layer saturation is owned by the routing-dispersion calibration (familias-qwen4-serving-bar-reanchor).

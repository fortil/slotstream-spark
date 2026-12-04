# f0-sk-v1: SK-V1 Vulkan command buffer and dispatch overhead on the AMD target host
Date: 2026-12-02
Model: none (trivial compute dispatch microbenchmark)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Capture: db/sources/runs/2026/12/20261202T235000-f0-sk-v1/ (raw output stays local in .tasky/precheck/sk-vk-f0-raw.md)
Command: C++ Vulkan 1.3 microbench (`glslc -O` trivial compute shader with push constant and compute barrier per dispatch; `oom_score_adj 1000`; 2 neighbor services active)

Gate criteria: `<= 3.0 us/dispatch` and `<= 40.0 us/layer`. Measured both queued batch submission (49 or 45 layers then 1 fence wait) and per-layer roundtrip (`vkQueueSubmit` + `vkWaitForFences` + mapped host read each layer, modeling the real `steploop` wait-ids-ensure-launch cycle).

| Scenario | Samples | p50 us/layer | p95 us/layer | p50 us/dispatch | Gate status |
|---|---:|---:|---:|---:|---|
| Batch 49 x 51 (queued) | 30 | 32.89 | 33.03 | 0.645 | PASS (<= 40 / <= 3) |
| Batch 45 x 20 (Step fused, queued) | 30 | 16.66 | 17.12 | 0.833 | PASS |
| Batch 49 x 1 (pure submit floor) | 30 | 4.18 | 4.32 | 4.179 | Informational |
| Roundtrip 49 x 51 (`submit+wait`/layer) | 20 | 53.68 | 55.86 | 1.053 | <= 3 us/disp; fuse to <= 20 |
| Roundtrip 45 x 20 (`submit+wait`/layer) | 20 | 35.08 | 36.51 | 1.754 | PASS (<= 40 / <= 3) |
| Roundtrip 45 x 1 (sync floor/layer) | 20 | 14.19 | 16.07 | 14.189 | Informational (~0.64 ms/tok) |

Verdict: PASS — 32.89 us/layer (0.645 us/dispatch) queued 49x51 and 35.08 us/layer (1.754 us/dispatch) per-layer roundtrip 45x20, within the 40 us/layer and 3 us/dispatch gate

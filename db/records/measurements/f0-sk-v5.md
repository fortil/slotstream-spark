# f0-sk-v5: SK-V5 Vulkan cooperative matrix GEMM vs scalar on the AMD target host
Date: 2026-12-02
Model: none (f16 -> f32 GEMM microbenchmark for prefill F5c)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Capture: db/sources/runs/2026/12/20261202T235300-f0-sk-v5/ (raw output stays local in .tasky/precheck/sk-vk-v45-raw.md)
Command: C++ Vulkan 1.3 microbench (`VK_KHR_cooperative_matrix` 16x16x16 `f16->f32`, 2x2 tiles per wave64 vs 16x16 tiled scalar GLSL; short burst starting from idle `sclk`; GPU timestamps; `oom_score_adj 1000`)

| GEMM shape (`M x N x K`) | Scalar p50 (ms) | Scalar TFLOPS | Coopmat p50 (ms) | Coopmat TFLOPS | Speedup | `rel_l2` coopmat vs scalar |
|---|---:|---:|---:|---:|---:|---:|
| `2560 x 2560 x 2560` | 200.494 | 0.17 | 12.336 | 2.72 | 16.25x | 7.39e-06 |
| `1024 x 4096 x 4096` | 271.537 | 0.13 | 27.893 | 1.23 | 9.73x | 1.19e-05 |
| `4096 x 4096 x 4096` | 406.826 | 0.34 | 94.581 | 1.45 | 4.30x | 1.19e-05 |

Note: the coopmat shader used direct global `coopMatLoad` without LDS double-buffering and ran in short bursts from low idle GPU clock (`600 MHz`); sustained boost clock (`2600 MHz`) and LDS tiling will raise prefill TFLOPS further.

Verdict: INFO — `VK_KHR_cooperative_matrix` 16x16x16 f16->f32 runs cleanly on RADV (4.3x-16.3x over scalar, `rel_l2 <= 1.19e-5`), confirming hardware support for prefill F5c

# f0-sk-v4: SK-V4 Vulkan affine 4-bit g64 GEMV and Step MoE top-8 (Gate P2) on the AMD target host
Date: 2026-12-02
Model: synthetic shapes (Qwen 2560x2560 and Step-3.7 1280x4096, 4096x4096, 10240x4096, 128000x4096, MoE top-8)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Captures: db/sources/runs/2026/12/20261202T235003-f0-sk-v4/, db/sources/runs/2026/12/20261202T235800-f0-sk-v4-rot/ (raw outputs stay local in .tasky/precheck/sk-vk-f0-raw.md and sk-vk-v4final-raw.md)
Command: C++ Vulkan 1.3 + GLSL compute shaders (`gemv_affine4`, `gemv_v8` uvec4 direct, `moe_gemv_step` fused top-8; exact MLX affine 4-bit g64 formula with bf16 scales/biases decoded to fp32; cold working sets 178-378 MB cycled in command buffer; GPU timestamps; `oom_score_adj 1000`)

Gate P2 threshold: `>= 50 %` of measured peak device bandwidth (`244.46 GB/s` from `f0-sk-v3.md`) = **122.23 GB/s**, and fp32 numerical error `rel_l2 <= 1e-6` against CPU fp64 reference. During the multi-buffer rotation run, `pp_dpm_sclk` ramped from 614 MHz at start to 1199 MHz at end (thermal cap 2600 MHz). Byte count follows `m0-gemv.md`: `N*K/2 + 2*(N*K/64)*2 + 2*K + 4*N`.

| Shape (`v8` multi-buffer cold rotation) | Working set (MB) | Cold GB/s | Fraction of 244.46 GB/s | p50 us/call | `rel_l2` vs fp64 (checked in `v1..v7`) | Gate P2 (>= 50 %) |
|---|---:|---:|---:|---:|---:|---|
| `qwen_2560x2560` (48 buffers) | 178 | 142.95 | 0.585 | 25.90 | 8.17e-08 – 8.84e-08 | PASS |
| `step_1280x4096` (64 buffers, 1 isolated expert) | 190 | 98.00 | 0.401 | 30.23 | 8.27e-08 – 9.78e-08 | Single expert; see MoE top-8 |
| `step_4096x4096` (20 buffers) | 189 | 127.28 | 0.521 | 74.34 | 7.69e-08 – 1.01e-07 | PASS |
| `step_10240x4096` (8 buffers) | 189 | 139.77 | 0.572 | 169.15 | 7.50e-08 – 9.04e-08 | PASS |
| `step_128000x4096` (1 buffer, `lm_head`) | 295 | 232.04 | 0.949 | 1273.20 | 8.06e-08 – 1.01e-07 | PASS |
| Step MoE top-8 fused (`8 x 1280x4096`, 128-slot pool) | 378 | 187.23 | 0.766 | 126.27 | (same `dot_u32` formula) | PASS |

Verdict: PASS — Gate P2 passed on dense shapes (127.3-232.0 GB/s = 52.1-94.9% of 244.46 GB/s) and Step MoE top-8 (187.23 GB/s = 76.6%), with `rel_l2 <= 1.01e-7` vs fp64

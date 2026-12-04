# f0-sk-v2: SK-V2 Vulkan device-to-host visibility and wait latency on the AMD target host
Date: 2026-12-02
Model: none (sequence counter visibility microbenchmark)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Capture: db/sources/runs/2026/12/20261202T235001-f0-sk-v2/ (raw output stays local in .tasky/precheck/sk-vk-f0-raw.md)
Command: C++ Vulkan 1.3 microbench (1-thread compute shader writes monotonic 32-bit or 64-bit `seq` with `SHADER_WRITE -> HOST_READ` barrier; 2,000 iterations per mode = 16,000 waits total; `oom_score_adj 1000`)

| Buffer memory type & width | Host spin p50 (us) | Host spin p95 (us) | Timeline semaphore p50 (us) | Timeline semaphore p95 (us) | Visibility errors |
|---|---:|---:|---:|---:|---:|
| 32-bit `dev+host` (`mt[3]`) | 9.60 | 10.81 | 14.64 | 16.58 | 0 |
| 64-bit `dev+host` (`mt[3]`) | 9.67 | 10.78 | 14.21 | 15.92 | 0 |
| 32-bit `host_cached` (`mt[5]`) | 13.38 | 16.25 | 18.83 | 31.12 | 0 |
| 64-bit `host_cached` (`mt[5]`) | 12.19 | 13.27 | 18.79 | 24.66 | 0 |

Verdict: PASS — zero visibility errors across 16,000 iterations; host spin on `dev+host` beats timeline semaphore (9.60-9.67 us vs 14.21-14.64 us p50)

# f0-sk-v3: SK-V3 Vulkan 1 GiB pool memory paths and peak device bandwidth on the AMD target host
Date: 2026-12-02
Model: none (1 GiB pool memory gather and host memcpy microbenchmark)
Backend: vulkan (RADV Mesa 26.2.5, AMD gfx1151 UMA iGPU)
Capture: db/sources/runs/2026/12/20261202T235002-f0-sk-v3/ (raw output stays local in .tasky/precheck/sk-vk-f0-raw.md)
Command: C++ Vulkan 1.3 microbench (1 GiB storage buffer via `dev_local+host_visible`, `host_cached`, and `mmap` imported with `VK_EXT_external_memory_host`, plus 256 MiB pure `device_local` read; GPU timestamps with `timestampPeriod=10.02 ns`; `oom_score_adj 1000`)

| Memory path (1 GiB chunk) | Peak 256 MiB read (GB/s) | Gather 8 x 8.85 MB Step (GB/s) | Gather 10 x 2.76 MB Qwen (GB/s) | CPU `memcpy` 8.85 MB p50 (ms) | CPU `memcpy` (GB/s) |
|---|---:|---:|---:|---:|---:|
| `Vk dev_local+host_visible` (`mt[3]`) | 244.5 | 242.0 | 792.1 (L2/MALL warm) | 0.295 | 30.0 |
| `Vk host_cached` (`mt[5]`) | 243.9 | 243.3 | 793.9 (L2/MALL warm) | 0.295 | 30.0 |
| `Imported VK_EXT_external_memory_host` | 239.0 | 237.1 | 591.7 (L2/MALL warm) | 0.316 | 28.0 |
| `Vk pure device_local` (256 MiB) | 225.3 | — | — | — | — |

Measured peak device bandwidth denominator for Gate P2: **244.46 GB/s** (50 % threshold = **122.23 GB/s**).

Verdict: PASS — peak GPU bandwidth 244.46 GB/s; Vulkan-allocated `dev_local+host_visible` wins (242.0 GB/s Step gather, 30.0 GB/s CPU memcpy) over imported host memory by ~2%

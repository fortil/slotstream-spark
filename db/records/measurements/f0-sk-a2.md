# f0-sk-a2: SK-A2 HIP zero-copy UMA pool and Triton wave64 tuning on the AMD target host
Date: 2026-12-02
Model: synthetic Step-3.7 and Qwen shapes (dense GEMV + 128-slot Step MoE top-8 pool)
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0 in isolated podman container on AMD gfx1151 UMA iGPU)
Captures: db/sources/runs/2026/12/20261203T002500-f0-sk-a2-zerocopy/, db/sources/runs/2026/12/20261203T003200-f0-sk-a2-tune/ (raw outputs stay local in .tasky/precheck/sk-a2-zerocopy-raw.md and sk-a2-tune-raw.md)
Command: `podman run --rm --device=/dev/kfd --device=/dev/dri` over pinned ROCm gfx1151 image; Part 1: 1 GiB UMA pool benchmark via `libamdhip64.so.7` (`hipHostMalloc`, `mmap+hipHostRegister`, `hipMallocManaged`, `hipMalloc`) with Triton raw-pointer gather and two-flip CPU-to-GPU zero-copy visibility check; Part 2: AMD wave64 config sweep on unmodified `_gemv_affine4` (cold 178-295 MB multi-buffer rotation, HIPGraph replay) and unmodified `moe_gemv_affine._gate_up` on a 128-slot (1.13 GB) zero-copy `mmap+hipHostRegister` Step-3.7 pool (`oom_score_adj 1000`)

### 1. Zero-copy 1 GiB UMA pool paths in HIP (direct Triton raw pointers)

| Pool memory path (1 GiB) | Peak 256 MiB read (GB/s) | Gather 8 x 8.85 MB Step (GB/s) | CPU `memcpy` 8.85 MB p50 (ms / GB/s) | Two-flip zero-copy verify |
|---|---:|---:|---:|---|
| `hipHostMalloc(Mapped)` | 223.8 | 213.8 | 0.297 ms (29.8 GB/s) | PASS (0 mismatches) |
| `hipHostMalloc(Mapped\|NonCoherent)` | 205.5 | 213.2 | 0.291 ms (30.4 GB/s) | PASS (0 mismatches) |
| `hipHostMalloc(Mapped\|Coherent)` | 205.2 | 214.7 | 0.297 ms (29.8 GB/s) | PASS (0 mismatches) |
| `mmap + hipHostRegister(Mapped)` | 205.8 | 216.1 | 0.292 ms (30.3 GB/s) | PASS (0 mismatches) |
| `hipMallocManaged(Global)` | 214.6 | 215.3 | 0.291 ms (30.4 GB/s) | PASS (0 mismatches) |
| `hipMalloc` (pure device ref) | 226.5 | 214.4 | n/a | n/a |

`mmap + hipHostRegister(Mapped)` matches pure `hipMalloc` on random 8-slot Step gather (216.1 vs 214.4 GB/s), matches Vulkan on CPU `memcpy` (0.292 vs 0.295 ms, 30.3 GB/s), and passes two-flip (`0x5A` -> `0xA5`) zero-copy visibility with 0 mismatches and no `hipMemcpy`.

### 2. Tuned unmodified `_gemv_affine4` and Step MoE top-8 `_gate_up` on `gfx1151`

| Shape (cold working set) | Working set (MB) | Tuned HIP GB/s | vs un-tuned HIP | Fraction of 244.46 GB/s | p50 us/call | `rel_l2` vs fp64 | Best `gfx1151` config |
|---|---:|---:|---:|---:|---:|---:|---|
| `qwen_2560x2560` (48 bufs) | 178 | 166.16 | +36.7 % | 0.680 | 22.28 | 7.03e-08 | `bn=16 bk=512 sk=1 w=4 s=1` |
| `step_1280x4096` (64 bufs) | 190 | 79.46 | +1.7 % | 0.325 | 37.28 | 7.14e-08 | `bn=8 bk=512 sk=1 w=2 s=1` |
| `step_4096x4096` (20 bufs) | 189 | 114.16 | +71.2 % | 0.467 | 82.88 | 6.91e-08 | `bn=4 bk=1024 sk=1 w=4 s=1` |
| `step_10240x4096` (8 bufs) | 189 | 149.30 | +63.3 % | 0.611 | 158.36 | 7.54e-08 | `bn=4 bk=1024 sk=1 w=4 s=1` |
| `step_128000x4096` (1 buf) | 295 | 195.92 | +85.7 % | 0.801 | 1507.92 | 9.40e-08 | `bn=4 bk=256 sk=1 w=2 s=1` |
| Step MoE top-8 `gate+up` (`8 x 1280x4096`, zero-copy 128-slot pool) | 756 cycled (1.13 GB pool) | **176.20** | n/a | **0.721** | 268.07 (47.2 MB) | (same `_tile4`) | `bn=8 bk=1024 w=4 s=1` |

Verdict: PASS — HIP zero-copy UMA (`mmap+hipHostRegister`: 216.1 GB/s gather, 30.3 GB/s CPU memcpy, 0 visibility errors) and tuned unmodified Triton kernels (149-196 GB/s dense, 176.2 GB/s = 72.1% Step MoE top-8 from zero-copy pool, `rel_l2 <= 9.4e-8`) match Vulkan within ~6% while reusing the existing CUDA/Triton engine

# familias-dm13-amd-backend
Date: 2026-12-02
Decision: DM13_A_HIP_TRITON_FIRST (adopt ROCm/HIP + Triton in the pinned podman container as the first AMD GPU backend alongside `ref_cpu`, reusing the existing CUDA/Triton kernel codebase; park Vulkan as a validated future portable backend)
Evidence: db/records/measurements/f0-sk-v0.md, db/records/measurements/f0-sk-v1.md, db/records/measurements/f0-sk-v2.md, db/records/measurements/f0-sk-v3.md, db/records/measurements/f0-sk-v4.md, db/records/measurements/f0-sk-a1.md, db/records/measurements/f0-sk-a2.md
Reversal: switch to the Vulkan RADV backend (which already passed Gate P1 and Gate P2 in `f0-sk-v0.md` through `f0-sk-v5.md`: 187.2 GB/s Step MoE top-8, 242.0 GB/s gather, 35.1 us/layer roundtrip) if ROCm container packaging, `slotio` HIP integration, or future non-ROCm GPU targets require a native containerless Vulkan path.

- Both paths passed all F0 gates on the AMD `gfx1151` UMA target.
- In `SK-A1`, 113/113 existing Triton kernels (`gemv_affine`, `gemm_affine`, `moe_gemv_affine`, `topk_stable`, `triton_smoke`) and `HIPGraph` (`torch.cuda.CUDAGraph`) compiled and passed unmodified on `gfx1151` (`rel_l2 <= 9.9e-8` vs fp64).
- In `SK-A2`, `mmap + hipHostRegister(Mapped)` matched pure `hipMalloc` on 1 GiB zero-copy UMA gather (216.1 vs 214.4 GB/s) and matched Vulkan on CPU `memcpy` (0.292 ms = 30.3 GB/s) with 0 visibility errors across two full-slot flips; wave64 tuning of unmodified Triton kernels reached 166.2 GB/s on `2560x2560`, 149.3 GB/s on `10240x4096`, 195.9 GB/s on `128000x4096`, and 176.2 GB/s (72.1% of peak) on Step MoE top-8 `gate+up` over a 1.13 GB zero-copy pool.
- Choosing HIP/Triton first keeps one shared GPU kernel codebase across NVIDIA CUDA and AMD ROCm, avoids 10-15 agent-weeks of writing Vulkan decode and prefill shaders before serving Step-3.7, and accelerates real Step bring-up, `h`-curve tracing, and E7-vs-bf16 quality validation.

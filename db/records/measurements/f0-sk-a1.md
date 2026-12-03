# f0-sk-a1: SK-A1 ROCm/HIP and Triton kernel test suite and GEMV benchmark on the AMD target host
Date: 2026-12-02
Model: synthetic tests (`tests/t0` kernels and Qwen/Step GEMV shapes)
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0 in isolated podman container on AMD gfx1151 UMA iGPU)
Captures: db/sources/runs/2026/12/20261203T000500-f0-sk-a1-tests/, db/sources/runs/2026/12/20261203T001500-f0-sk-a1-bench/ (raw outputs stay local in .tasky/precheck/sk-a1-*-raw.md)
Command: `podman run --rm --device=/dev/kfd --device=/dev/dri` over pinned ROCm gfx1151 base image (`Python 3.13.14`, `hipcc` present) mounting clean repo read-only; pytest on `tests/t0` kernel suites + cold multi-buffer GEMV rotation + `HIPGraph` and `pin_memory` probes (`oom_score_adj 1000`)

### 1. Existing `tests/t0` suite on `gfx1151` with zero code edits

| Test file | Result | Runtime | Notes |
|---|---|---:|---|
| `tests/t0/test_triton_smoke.py` | 1 / 1 PASS | 2.05 s | |
| `tests/t0/test_affine_kernels.py` | 51 / 51 PASS | 29.52 s | `gemv_affine`, `embed_rows`, `ple_gather`, `r3` bit-exact, shared memory |
| `tests/t0/test_gemm_affine.py` | 21 / 21 PASS | 7.99 s | all 11 shapes, `gs32`, row invariance, dense, overrides |
| `tests/t0/test_moe_gemv_affine.py` | 6 / 6 PASS | 15.01 s | fp64 ref, placement bitwise 13/64, duplicates, shared memory |
| `tests/t0/test_topk_stable.py` | 34 / 34 PASS | 24.37 s | up to 65,536, ties, special values, row invariance |
| `tests/t0/test_model_plumbing.py` | 9 / 9 PASS | 1.20 s | CPU/ref plumbing intact |
| `tests/t0/test_rows_cache.py` | 1 skipped | 0.92 s | requires compiled `slotio` |
| `tests/t0/test_vendored_ops.py` | 18 / 19 PASS | 77.41 s | GDN, HC, QSA decode, QSA prefill sparse pass; 1 failure: `test_qsa_prefill_t300_vs_reference` (`OutOfResources: shared memory Required 65792 > 65536`) |

Own Triton kernels summary: **113 / 113 PASS (100 %)**. `HIPGraph` (`torch.cuda.CUDAGraph`) capture + replay: **OK (`max_err = 0.00e+00`)**. Default `torch.empty(..., pin_memory=True).to("cuda")` H2D copy measured only **1.2 GB/s** (zero-copy UMA pool via `hipHostMalloc`/`hipHostRegister` in `slotio` remains unverified).

### 2. Cold multi-buffer `gemv_affine` benchmark (un-tuned NVIDIA table, HIPGraph replay)

| Shape (same working set as `f0-sk-v4.md`) | Working set (MB) | Cold GB/s (HIP un-tuned) | Fraction of 244.46 GB/s | p50 us/call | `rel_l2` vs fp64 |
|---|---:|---:|---:|---:|---:|
| `qwen_2560x2560` (48 buffers) | 178 | 121.54 | 0.497 | 30.46 | 6.46e-08 |
| `step_1280x4096` (64 buffers) | 190 | 78.10 | 0.319 | 37.93 | 6.82e-08 |
| `step_4096x4096` (20 buffers) | 189 | 66.70 | 0.273 | 141.86 | 8.08e-08 |
| `step_10240x4096` (8 buffers) | 189 | 91.41 | 0.374 | 258.64 | 9.35e-08 |
| `step_128000x4096` (1 buffer) | 295 | 105.50 | 0.432 | 2800.24 | 9.90e-08 |

Note: `gemv_affine` ran with tuning parameters chosen for NVIDIA warp-32 on GB10 (and fallback defaults for Step `K=4096` shapes). Re-tuning for AMD wave64 and validating zero-copy `slotio` UMA memory are required before committing to HIP over Vulkan.

Verdict: PASS — 113/113 own Triton kernels and HIPGraph pass unmodified on gfx1151 (`rel_l2 <= 9.9e-8`), triggering DM13-(A) review; un-tuned GEMV trails Vulkan (66.7-121.5 vs 127.3-232.0 GB/s) and UMA zero-copy in `slotio` needs verification

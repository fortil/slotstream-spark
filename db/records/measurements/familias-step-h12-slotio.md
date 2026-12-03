# familias-step-h12-slotio: H1.2 portable slotio allocator on the AMD target host (cu* shim, hip backend, VMM window over the real Mix B artifact)
Date: 2026-12-03
Model: real Step-3.7 Mix B artifact (`experts.bin`, 154,581,073,920 B, 12,096 records of 12,779,520 B; sha256 verified at pack time) for the gather smoke; synthetic fixtures for the ctest suite
Backend: slotio hip backend (dlopen of the pip ROCm wheel library `libamdhip64.so.7`, torch 2.14.0a0+rocm7.15 image, HIP 7.15.0, isolated podman container on AMD gfx1151 UMA iGPU) and slotio cpu backend on the Linux host without any GPU toolkit; ctest suite plus `slotio/bench/gather_smoke.cpp` (the smoke links `libamdhip64.so.7` through hipcc; the slotio library itself dlopens it). The cuda backend is code-reviewed forwarding to the real driver but has no GPU validation in this record - the Spark migration (H4-era) owns that check.
Captures: db/sources/runs/2026/12/20261204T162000-familias-step-h12-smoke-r2/ (post-review smoke and suite logs), db/sources/runs/2026/12/20261203T134500-familias-step-h12-smoke/ (first gate run and first-hip-attempt suite log; earlier plumbing logs stay local in .tasky/precheck/20261203-h12-smoke/)
Command: `ctest`/`slotio_tests` with `SLOTIO_BACKEND=cpu` on the host and `SLOTIO_BACKEND=hip SLOTIO_HIP_LIB=<wheel libamdhip64.so.7>` inside the container; `gather_smoke <experts.bin>` with `SLOTIO_BACKEND=hip`, pool of 10 chunks x 1 GiB, 84 records of 12,779,520 B per chunk (840 slots)

### 1. What H1.2 changed

`slotio` no longer needs the CUDA toolkit at build time. A small driver-API shim (`slotio/include/slotio/gpualloc.hpp`, `slotio/src/gpualloc.cpp`) provides the `cu*` names the pool and sweep already call and resolves a backend at runtime via `SLOTIO_BACKEND`: `cuda` forwards to the real driver (`libcuda.so.1`), `hip` reserves an mmap `PROT_NONE` window, lands each 1 GiB chunk with `MAP_FIXED` and registers it with `hipHostRegister(Mapped)` (the SK-A2 mechanism), and `cpu` is plain host memory so the whole suite runs on any machine. CMake dropped `find_package(CUDAToolkit REQUIRED)` and made the Python/nanobind module optional (`SLOTIO_PYTHON`, default on).

### 2. Test suite before and after the fixes

| Suite | Result |
|---|---|
| ctest, cpu backend, host without CUDA (56 cases / 438 assertions) | 55/55 -> 56/56 PASS, then 20/20 stress runs clean |
| ctest, hip backend, in container (same suite) | 9/55 -> 56/56 PASS (3 stress runs clean) |

The 9/55 hip run was environment plumbing, not code: the smoke did not pass the pip wheel's `SLOTIO_HIP_LIB` path (bare dlopen finds nothing), the tests wrote their fixtures on the container's tmpfs where `O_DIRECT` fails, and the compiled-in build/source dirs did not match the mounts. With identical paths and the library path set, every case passed.

Two real defects surfaced and were fixed in this step:

| Defect | Symptom | Fix |
|---|---|---|
| `va_reserve_mmap` divided by the caller's alignment; pool.cpp passes alignment 0 (the driver's "default" value) | SIGFPE at pool construction, before any output; never caught because no unit test used `MemType::VmmHostNuma` (all fixtures are `HostMallocForTests`) | treat 0 as the 2 MiB default, same as the real driver; new test "the VMM window maps real chunks, keeps addresses stable, and takes a zero alignment" closes the coverage gap on the cpu backend |
| "Demand submitted after 100 Sweep jobs finishes first" read `stats().jobs` after `join()` returned | deterministic failure on a fast host (jobs 3-11 at read time), while a dispatch trace proved the demand job is picked first and completes as job 1; the counter keeps moving during the observer's wake window | `BatchResult` now carries `jobs_done_total`, frozen under the batch mutex at the instant `remaining` hits 0; the test asserts exactly 1 (stronger than the old `<= 2` and race-free on every machine) |

### 3. H1.2 acceptance gate on the real artifact (plan v2 step 2)

| Gate (plan) | Result |
|---|---|
| CPU/HIP build without CUDA in the core | PASS: host build needs no CUDA toolkit; the slotio library dlopens `libamdhip64.so.7` at runtime (only `gather_smoke` links it, through hipcc) |
| Two flips with zero errors | PASS: a 840-slot warm-up fill then two complete turnovers (2,520 fresh 12,779,520 B records through 840 slots), sampled records byte-identical to the artifact, evicted map entries back at -1 |
| 1,000 ensures with injected faults publish no partial records | PASS: 800 clean + 200 faulted-and-retried ensures (one-shot `ReadFault` every fifth call, fault depth rotating through the batch); each faulted call threw `IoError`, published nothing (unmapped ids stayed unmapped); every fault ran with the previous generation's pins held live through the call and restored bit-identical (count and generations); a dedicated mixed batch proved four resident hits untouched plus four fresh ids unpublished, with the retried bytes re-verified; 320 records byte-verified along the way |
| HIP gather at least 200 GB/s (proposed gate) | PASS: 8-expert group gather over `hipHostRegister(Mapped)` pool slots, measured with sustained sweeps (5 sweeps per timed block, rotating groups, gigabytes of working set per block - short bursts never raise the iGPU clock and inflate the number); gate+up shape (68.2 MB/call) median 222.0 GB/s (min 221.0); full record (102.2 MB/call) median 212.3 GB/s (min 208.3) |
| CPU->GPU visibility | PASS: two coherence flips (CPU writes A, GPU reads A, CPU writes B, GPU reads B) over 256 words each with a checked-words counter, 0 mismatches |

An earlier version of this record reported 231-241 GB/s with a burst measurement (3 warmup + 12 timed repetitions on the same 8 slots, best-of-16 gate). The independent review rejected that methodology and it was replaced by the sustained-sweep gate above; the honest number sits at the SK-A2 precedent (216.1 GB/s, same register mechanism). The first review also found four blockers, all fixed and re-verified before this gate run: the cuda backend was a stub (now full driver forwarding with the exact cuda.h ABI and `_v2` symbol resolution), `hipHostGetDevicePointer` was called through a two-argument function pointer (now the real three-argument signature), chunk unmap munmapped holes into the reserved window (now re-guards PROT_NONE), and the CMake `option()` made the baked backend a boolean (now a validated string cache entry feeding `SLOTIO_DEFAULT_BACKEND`).

Verdict: PASS — H1.2 closes on the AMD target with the corrected smoke and the review blockers fixed; the cuda forwarding is verified by code review only and stays a Spark-migration check. Next: H1.3 (AMD test suite, Containerfile, locks, `tuning_gfx1151.json`).

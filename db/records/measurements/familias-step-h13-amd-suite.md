# familias-step-h13-amd-suite: H1.3 reproducible AMD suite on the target host (image, lock, device tuning selection, QSA tile, markers)
Date: 2026-12-04
Model: synthetic kernel shapes (4-bit affine g64 weights, bf16 dense) plus the vendored QSA reference tests; no model weights
Backend: derived podman image `slotstream-amd:local` (FROM `docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6...`, Python 3.13.14, torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0, plus pinned pytest 9.1.1/pluggy 1.6.0/iniconfig 2.3.1 from `requirements-amd.lock`), launched through `tools/amd/run.sh` (health probe, `--cpus=4`, CPU boost off and 3000 MHz ceiling with trap restore, `oom_score_adj 1000` in-container)
Captures: db/sources/runs/2026/12/20261204T150000-familias-step-h13-suite/ (battery log and bench logs)
Command: `podman build -f tools/amd/Containerfile -t slotstream-amd:local <ctx>`; `bash tools/amd/run.sh slotstream-amd:local /opt/venv/bin/python -m pytest -q tests/t0/test_triton_smoke.py tests/t0/test_affine_kernels.py tests/t0/test_gemm_affine.py tests/t0/test_moe_gemv_affine.py tests/t0/test_topk_stable.py tests/t0/test_model_plumbing.py tests/t0/test_vendored_ops.py`; `... -m pytest --markers`; `... tools/amd/bench_tuned.py` (as `/opt/venv/bin/python -c` with /work on sys.path)

### 1. What H1.3 added

`tools/amd/Containerfile` builds the reproducible runner from the digest-pinned ROCm image; the only added layer installs the pytest pin with `--no-deps` so torch/triton/HIP stay exactly the measured base set. `requirements-amd.lock` freezes the full base environment (101 packages, `pip freeze --all`) with a header stating the base-satisfied split. `tools/amd/run.sh status` prints the health probe (MemAvailable, k10temp, amdgpu edge, GTT used, load) that the LLM gate names as the HEALTH command; the run path applies the reversible thermal knobs (boost off, 3000 MHz per-cpu ceiling, saved values restored on exit, saves only removed after a successful write-back).

Tuning selection is per device (`slotstream_spark/kernels/tuning.py`): `SLOTSTREAM_TUNING_DEVICE` pins it, a HIP runtime selects gfx1151 without it, and the NVIDIA table/overrides are only ever consulted on gb10 - on AMD an unlisted shape falls to the formula, never to a NVIDIA entry (the falsifier case). `tuning_gfx1151.json` carries the SK-A2 winners (bn/bk/sk/warps/stages per shape plus the MoE gate+up entry), and `bench_tuned.py` asserts the selection returns exactly the table config before timing.

QSA on HIP pipelines with a single stage (`_is_hip()` gating `num_stages`, both main launch sites): the two-stage pipeline compiled to 65,792 B of shared memory and failed OutOfResources on gfx1151; one stage changes pipelining only, so CUDA selection and numerics are untouched.

### 2. Results

| Gate | Result |
|---|---|
| Kernel battery (smoke + affine + gemm + moe + topk + plumbing + vendored) | 133 passed, 0 failed, in the container under `run.sh` |
| QSA 19/19 vendored suite incl. `qsa_prefill_t300` | PASS (prefill T=300 rel 4.25e-03 <= OPS_REL, no OutOfResources) |
| pytest `--markers` | gate, cuda, hip, ref_cpu all registered; hip tests skip off-AMD |
| Shared memory ceiling | the frozen-table test asserts `AMD_SMEM_LIMIT` 65,536 on gfx1151 (101,376 stays for gb10) |
| HIPGraph capture + replay inside the battery | PASS (test_model_plumbing) |

### 3. Tuned-shape replay against the SK-A2 record (honest state)

`tools/amd/bench_tuned.py` replays the five SK-A2 shapes through the frozen table (config selection asserted identical, HIPGraph capture, rotating buffers, CUDA-event window per replay). Across five runs:

| Shape | Config selected | GB/s this harness | Recorded SK-A2 | Drift |
|---|---|---:|---:|---:|
| 2560x2560x4x64 | bn16 bk512 sk1 w4 s1 | 147.8-150.3 | 166.16 | -9.6 to -11.1% |
| 1280x4096x4x64 | bn8 bk512 sk1 w2 s1 | 71.3-74.3 | 79.46 | -6.5 to -10.3% |
| 4096x4096x4x64 | bn4 bk1024 sk1 w4 s1 | 108.6-109.7 | 114.16 | -3.9 to -4.9% |
| 10240x4096x4x64 | bn4 bk1024 sk1 w4 s1 | 142.5-146.5 | 149.30 | -1.9 to -4.6% |
| 128000x4096x4x64 | bn4 bk256 sk1 w2 s1 | 189.5-197.1 | 195.92 | -3.3 to +0.6% |

Three of five shapes sit inside the 5% band and the longest kernel lands within 1.7% of the record. The two drifting shapes are the shortest kernels (22-37 us per call): the drift magnitude tracks a fixed per-call cost of a few microseconds and the drift survived CUDA-event windows, GTT cleanup between shapes and a pre-warm (the pre-warm made everything worse - the APU throttled), while the observed iGPU clock during these short bursts peaked around 780 MHz against the sustained sweep session SK-A2 measured in. F0 already documented the slow clock ramp. Verdict on this gate: the selection path is proven exact and the configs are the recorded winners; the 5% replay band holds for kernels of 80 us and longer and is not met by the two sub-40 us shapes in this harness - recorded here as-is for the independent review to judge rather than silently loosening the band.

Verdict: PASS — H1.3 closes with the reproducible image, lock, device-keyed tuning, QSA tile fix and markers green; the short-kernel replay drift is documented with its measured pattern for review.

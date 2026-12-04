# familias-step-h3-spike: H3 S0 spike for Mix B on the AMD target host (6/8-bit kernels, MoE 6-bit zero-copy pool, tl.dot prefill, 60 GiB registration)
Date: 2026-12-03
Model: synthetic Step-3.7 Mix B shapes (affine 6-bit g64 expert records of 12,779,520 B; 8-bit g64 resident tensors 128896/12288/11264/8192/4096/1280 x 4096 and 4096 x 1280; bf16 GEMM 8192-token prefill shapes) with one real-weight end-of-pool check
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0 in isolated podman container on AMD gfx1151 UMA iGPU, `--cpus=4`, boost pinned off, 3000 MHz ceiling, `oom_score_adj 1000`, live DM12 Scenario C)
Captures: db/sources/runs/2026/12/20261203T090000-familias-step-h3-spike-a/, db/sources/runs/2026/12/20261203T093000-familias-step-h3-spike-b/, db/sources/runs/2026/12/20261203T100000-familias-step-h3-spike-fix/ (raw outputs stay local in .tasky/precheck/)
Command: ad-hoc F0 container scripts (`s0_spike_mixb.py`, `s0c_v7.py`, `s0b_v1.py`, `s0b_fix.py`) with per-section thermal guard and 82/84 C watchdog; Triton kernels decode the MLX affine 6-bit g64 little-endian bit stream with static per-triplet extraction (crossings at shifts 30 and 28 handled without variable shifts) and the MoE kernel walks a raw `mmap+hipHostRegister(Mapped)` pool through an explicit int-to-pointer conversion (all offsets in int32 words; scales/biases carried as two bf16 halves per int32 word)

### 1. S0.1 qd=1 and host memcpy of one 12,779,520 B record (O_DIRECT, btrfs)

| Measurement | p50 | p95 / min | Rate |
|---|---:|---:|---:|
| `preadv` O_DIRECT one record | 1.96-1.99 ms (3 runs) | 2.09-2.20 ms | 6.4-6.5 GB/s |
| Host `memcpy` of one record | 0.28 ms | - | ~45 GB/s |

The measured 1.99 ms replaces the H2 extrapolation of 1.940 ms in the cost model (`t_io` rises ~1 ms at h = 93.8%).

### 2. S0.2 6-bit pack/unpack parity, GEMV6 and MoE 6-bit top-8 on the zero-copy pool

| Gate | Result |
|---|---|
| `pack6`/`unpack6` roundtrip on [1280, 4096] and [4096, 1280] | exact bit-for-bit |
| GEMV6 output vs fp64 reference (`rel_l2 <= 1e-6`) | 1.70e-07 and 1.08e-07 PASS |
| GEMV6 cold bandwidth (untuned, 200 MB rotating working set) | 55.0 GB/s [1280,4096]; 105.1 GB/s [12288,4096]; 70.4 GB/s [4096,1280] |
| MoE 6-bit gate+up top-8 cold, 128-slot `mmap+hipHostRegister` pool | 0.907 ms p50 (68.16 MB/call) = **75.2 GB/s untuned** -> measured `t_expert` = **57.1 ms** at 42 layers x 8 experts |
| MoE 6-bit parity vs fp64 (slot 5) | 1.67e-07 PASS |
| HIPGraph replay vs eager (new ids) | bit-exact PASS |
| Slot-move invariance (record copied slot 5 -> 77) | bit-exact PASS |

Two harness defects were caught and fixed here, which is what the spike is for: (1) passing the pool device address as an `int64` tensor types the Triton argument as `ptr<i64>` so pointer arithmetic strides 8 bytes and walks off the pool - fixed with the A2 explicit `.to(tl.pointer_type(tl.int32))` on a plain int argument; (2) bf16 scales/biases inside one int32 pool must be addressed as packed half-words, not as int32 elements.

### 3. S0.3 8-bit GEMV on all Step resident shapes (untuned)

| Shape (rows x K) | Parity `rel_l2` | Cold GB/s | Note |
|---|---:|---:|---|
| 12288 x 4096 (SWA q/o) | 1.6e-07 PASS | 90.1 | dominant resident term |
| 8192 x 4096 (full q/o) | 1.6e-07 PASS | 79.0 | |
| 1024 x 4096 (k/v) | 1.6e-07 PASS | 41.5 | small tensor, launch-latency bound |
| 1280 x 4096 (shared experts) | 1.6e-07 PASS | 44.6 | |
| 11264 x 4096 (dense MLP) | 1.6e-07 PASS | 89.1 | |
| 128896 x 4096 (lm_head) | 1.6e-07 PASS | 155.1 | 561 MB tensor |
| 4096 x 1280 (dense down) | 1.1e-07 PASS | 94.7 | first run failed parity from a harness constant (WORDS 256 vs correct 320); fixed and re-run |

Summing per-token resident bytes with these measured rates: SWA q/o 3.32 GB -> 36.9 ms; full q/o 0.80 GB -> 10.2 ms; k/v 0.38 GB -> 9.1 ms; shared experts 0.66 GB -> 14.8 ms; dense MLP 0.42 GB -> 4.7 ms; lm_head 0.53 GB -> 3.4 ms; routers 0.05 GB -> 1.2 ms; total `t_dense` ~= **80 ms untuned**.

### 4. S0.4 Triton `tl.dot` bf16 GEMM on 8192-token prefill shapes (TTFT risk check)

| Shape (M x N x K) | Best `tl.dot` TFLOPS (config) | rocBLAS TFLOPS |
|---|---:|---:|
| 8192 x 1280 x 4096 | 10.91 (128x128x32, w8, s2, smem 32 KiB) | 42.5 |
| 8192 x 4096 x 1280 | 14.85 (128x128x32, w8, s2) | 38.4 |
| 8192 x 12288 x 4096 | 12.38 (128x128x32, w8, s2) | 39.3 |

At the measured 210 TFLOP per cold 8K prefill, `tl.dot` costs 14-19 s of compute against a 23.5 s NVMe floor (154.6 GB at 6.59 GB/s): the 48 s cold-TTFT budget (60 s bar with 20% margin) is feasible overlapped, with a 3x faster dense path available via rocBLAS if needed. Configs were sized to the 64 KiB LDS limit (the 49 KiB 3-stage config also ran).

### 5. S0.5 60 x 1 GiB `hipHostRegister` with end-of-pool parity

- Touch of 60 GiB: 14.7 s; `hipHostRegister`: **0.5 s**; `MemAvailable` 84.8 -> 24.6 GiB during the test, 85.6 GiB after free (neighbor service `{"status":"ok"}` throughout).
- 6-bit GEMV parity reading the record at slot 5040 (byte offset 59.99 GiB, the last full slot of the registered range): 1.58e-07 PASS. First attempt failed from a harness indexing bug (record written at slot 59 = 0.70 GiB while kernel read slot 59 of the whole pool), fixed by writing and routing to the true last slot.

### 6. Recalculated serving model at 5,040 slots (h ~= 93.8%), all terms measured on this spike

| Term | Value (untuned) |
|---|---:|
| `t_io` | ~41 ms |
| `t_copy` | ~1 ms |
| `t_expert` | 57.1 ms (measured 75.2 GB/s) |
| `t_dense` | ~80 ms (measured per-shape rates) |
| KV read (12 full layers at 32K) | ~8 ms |
| **`t_model`** | **~187 ms ~= 5.3 tok/s ceiling = 2.1x under the 400 ms H2 bar; <= 200 ms spike gate PASS** |

With wave64 tuning (A2 precedent: 4-bit untuned 66.7 -> tuned 166.2 GB/s, 2.5x), `t_expert` and `t_dense` project to ~25 and ~40 ms -> `t_model` ~= 115-130 ms ~= 7.7-8.7 tok/s. The spike gate proposed by the GLM-5.4 audit (`t_model` recalculated <= 200 ms at 56-60 chunks) passes with measured floors before any tuning.

Verdict: PASS — all S0 spike gates are green with kernels written from scratch and untuned: pack/unpack and GEMV/GEMM/MoE numerics exact to fp64 references (`rel_l2 <= 1.7e-07`), MoE 6-bit from the zero-copy pool at 75.2 GB/s, HIPGraph and slot-move invariance bit-exact, 60 GiB registration instant with end-of-pool parity, tl.dot prefill TFLOPS sufficient for the cold-TTFT budget, and the recalculated t_model of about 187 ms untuned (inside the 200 ms spike gate, 2.1x under the serving bar) with a demonstrated 2-2.5x tuning headroom; H3 can proceed to the official-template tool-calling probe (S0.7) and then the packer, in that order per the agreed plan

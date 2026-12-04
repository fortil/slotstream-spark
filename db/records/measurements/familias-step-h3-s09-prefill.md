# familias-step-h3-s09-prefill: STEP37 chunked prefill attention kernel and chunk composition verified on the AMD host
Date: 2026-12-04
Note (2026-12-05 review round): this record was captured BEFORE the cache_ring split of attn_prefill (commit d25b56c). The sliding-ring parity rows below remain valid as KERNEL-level addressing semantics over a static pre-populated cache; the chunk-serving prefill path in the final tree is the LINEAR cache (cache_ring=False), and the end-to-end evidence on the final tree lives in familias-step-h3-quality.md. The composition case labelled "ring wrap onto rows 0..8" exercised ring addressing, not the linear serving layout.
Model: synthetic geometry (STEP37 spec shapes: 64/96 query heads, 8 KV groups, head_dim 128, window 512) with random bf16 weights against a NumPy fp64 reference; no model weights
Backend: podman image `slotstream-amd:local` (Python 3.13.14, torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0) launched through `tools/amd/run.sh` on AMD gfx1151 UMA iGPU (thermal knobs as in familias-step-h13-amd-suite.md)
Captures: db/sources/runs/2026/12/20261204T2340-familias-step-h3-s09-prefill/ (prefill battery, chunk composition, smem probe, full t0 suite log)
Command: `bash tools/amd/run.sh slotstream-amd:local python -m pytest -q tests/t0/families/test_step37_prefill.py` (9 tests); `... -m pytest -q tests/t0/families/test_step37_prefillloop.py` (1 test, 154 s); `... -m pytest -q tests/t0` with the four starlette server modules excluded (the AMD image does not carry the serving stack)

### 1. What the slice added

`attn_prefill` in `slotstream_spark/kernels/attn_step37.py`: chunked prefill attention with tl.dot tiles (BM = BN = 64, head_dim 128), fp32 online softmax, the per-head sigmoid gate applied after the softmax as in attn_decode. Full attention reads the contiguous rows 0..pos0+T-1; the sliding window reads ring row `(absolute position) % 512` directly - the persistent cache serves the chunk without a KV copy. The key scan starts at a per-TILE `lo` (the tile's own window start on sliding layers): the first scanned block then always holds a visible key for every live row (BM <= BN), which is what keeps the online softmax free of the -inf-minus--inf NaN. Masked scores are exactly -inf and a fully masked block leaves the running max and sum untouched, so a row's value depends only on its own q, gate and cache rows. Warps/stages come from the new `attn_prefill` tuning-table entry (default 4 warps, 2 stages).

`backend_ops.router_top8_batch` batches the official router math over a [T, H] chunk (the GEMV kernel is row-independent, so each row equals its 1-row call). `tools/amd/quality_step37.py` is the steps-9/10 quality harness: residents preloaded once (~7 GiB), each 6-bit pool layer streamed once in a layer-major loop over all windows, packed lm_head scoring (teacher-forced NLL), JSON output with the frozen H2 reference figures.

### 2. Results

| Gate | Result |
|---|---|
| Prefill battery vs fp64 reference | 9/9 PASS, each case <= attn_oracle_rel_l2_max (5e-3): full causal T=33/T=64/T=1 at pos0 0, history causal pos0=97 T=64, sliding ring pos0=600 T=100 and pos0=3 T=10 (both heads counts 64/96) |
| Rolled-V negative control | the fp64 reference under a one-row V roll moves above control_min_ratio x limit (0.05, asserted by test) |
| Ring == contiguous | sliding ring parity holds with the folded cache (keys >= 512 wrap onto chunk rows) |
| Bit invariance, repeated launch | torch.equal PASS (the HIPGraph requirement) |
| Bit invariance, chunk length | NOT bit-exact across T: measured drift 5.96e-08 max (~2.5 fp32 ulps, 354 of 270,336 elements, the affected row sits at a tile boundary). Cause: masked lanes enter the MMA tree as exact zeros whose SIGN (+0 padded vs -0 when p=0 meets a negative real v) leaks through exact-cancellation lanes; loop trip count and pipeline stages isolated as non-causes (T=33 vs T=64 differ inside a single-block launch). Test gate set at 1e-6, three orders under the contract gate |
| Shared memory | attn_prefill 32,768 B, under the 65,536 B gfx1151 ceiling (asserted by the smem test) |
| Chunk composition (prefillloop) | one 16-row chunk through dense, MoE full (pos0=11) and MoE sliding (pos0=505, ring wrap onto rows 0..8) layers vs the fp64 reference: rel_l2 within the 2e-2 layer tolerance - the whole serving order (norms, 8-bit GEMMs, per-head norms, rope tables, cache write, attn_prefill, o_proj, residual, router, fused 6-bit MoE rank-order sum, shared expert) |
| Full t0 suite on the AMD host | 1752 passed, 17 failed, 12 skipped in 31:52; the 17 failures are environmental (slotio bindings need the built library, repo-hygiene subprocess checks, trunk numpy dtype) and pre-date this slice - the families and kernels suites are fully green |

Verdict: PASS - the prefill half of the attention path (the TTFT piece) now carries the same reference-backed verification as the decode half, and the chunk composition proves the kernels compose into a decoder layer end to end. The MMA zero-sign drift is documented in the kernel docstring and bounded by test.

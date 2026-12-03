# familias-step-h3-pack: Mix B artifact packed and verified on the AMD target host (experts.bin + residents.safetensors + manifest)
Date: 2026-12-03
Model: Step-3.7-Flash official bf16 rev 5f6244077ac62e04eec3f320501ff8c2b293373a packed into DM7_3 Mix B (residents 8-bit g64, 12,096 routed experts 6-bit g64) per familias-dm7-step-weights-v3.md
Backend: quantization on AMD gfx1151 iGPU (torch 2.14.0a0+rocm7.15 in isolated podman containers, `--cpus=4`, boost pinned off, 3000 MHz ceiling, `oom_score_adj 1000`, live DM12 Scenario C)
Captures: db/sources/runs/2026/12/20261203T120000-familias-step-h3-pack/ (raw outputs stay local in .tasky/precheck/)
Command: streaming packer (`pack_mixb.py`) reading bf16 shards layer by layer with GPU RTN affine quantization identical to the H2 sweeps (bf16 scale/bias per 64-value group), expert records of 12,779,520 B assembled in the S0-spike layout (nine word-aligned pieces per projection triple), residents packed to `residents.safetensors` (qwords int32 + qscales/qbiases bf16; norms bf16 raw, router_bias fp32 raw), manifest with layout version, source revision, layer map (pool 0-41 = model 3-44), per-layer sha256 and 681 excluded vision/MTP tensors; final verification sampling 8 experts per pool layer x 3 projections (1,008 exact-equality checks of q codes, scales and biases against fresh GPU quantization)

### 1. Artifact contents (final state)

| File | Size | Content |
|---|---:|---|
| `experts.bin` | 154,581,073,920 B (143.96 GiB) | 42 pool layers x 288 experts x 12,779,520 B, 6-bit g64 weights + bf16 scales/biases packed as two bf16 per int32 word, all record offsets 4096-aligned |
| `residents.safetensors` | 7,121,969,632 B (6.63 GiB) | 627 keys: embed_tokens, lm_head, all 45 attention projections (64/96 heads per layer type + g_proj), 3 dense MLPs, 42 shared experts, 42 router gates (8-bit g64), norms bf16 raw, router biases fp32 raw |
| `manifest.json` | - | layout `step37-mixb-v1`, source revision, record layout table, layer map, per-layer sha256, RMSNorm `official_plus_one` convention, `verify_failures: 0` |

Disk footprint ~161.7 GB total on 1.4 TB free (bf16 and E7 checkpoints remain on disk until H4 acceptance).

### 2. Pack defect incident (found, root-caused at the layout level, and corrected)

- The first full pack failed the sampled verification 252/252 (exact q+scale+bias equality). Forensic comparison proved the expert weight q codes were bit-exact against fresh quantization while the scale/bias int32 words followed a row-pair layout: `word[t*G + g] = (sc[2t, g], sc[2t+1, g])` instead of the canonical `word[r*(G/2) + j] = (sc[r, 2j], sc[r, 2j+1])` — confirmed by exact per-value permutation recovery (every file value maps to the fresh matrix; even positions carry the correct row-major scales, odd positions carry the next row's same-group scale).
- Two correction attempts failed operationally: a `np.memmap r+` rewriter and a bulk single-fd `os.pwrite` rewriter both reported in-process read-back success (72,576 words each) while host-level reads showed unchanged bytes; inode aliasing and offset overflow were ruled out. Short-lived single-purpose containers proved to persist writes reliably (8-byte magic write test at pool 41 expert 13 offset verified from the host).
- The applied fix (`fix_scales4.py`, one short-lived container per pool layer) inverts the observed row-pair permutation directly on the file words (pure uint16 rearrangement, q codes untouched), with geometry per projection (gate/up 1280x64, down 4096x20), and verifies each layer integrally before writing: all 288 experts x 3 projections checked for exact q + scale + bias equality against fresh GPU quantization, plus `pread` read-back per expert. Result: 42/42 layers `bad=0`.
- Operational incident: two intermediate verify runs triggered an accidental full re-pack (progress file restoration failures from nested quoting in the launcher) that overwrote prior corrections; the final runner aborts per layer on any `bad != 0`, restores the verify-stage progress with host-side stdlib python, and only then runs the verification.
- Final verification: 1,008/1,008 exact checks passed, `verify_failures = 0` in the manifest, neighbor service healthy (`{"status":"ok"}`) throughout, peak temperatures during packing/fixing <= 57 C CPU / 53 C GPU.

### 3. What the verified artifact implies for H3

The engine work (H3 steps 6-8 of plan v2) can consume `experts.bin` through the exact record layout the S0 spike kernels already validated (75.2 GB/s MoE 6-bit gather, HIPGraph and slot-move invariance bit-exact), and `residents.safetensors` through the 8-bit GEMV/GEMM path measured in S0.3. The q-code exactness against the H2 in-flight quantization ties the artifact to the measured PPL (-0.50%/+0.261%) and routing (97.32% top-8) numbers.

### 4. Root cause of the pack defect (identified by the K3.1 audit, post-hoc)

`pack_bf16_pairs` was written for a 2D `[R, G]` input but receives the 3D `[E, R, G]` scale/bias tensors: its `u[:, 0::2]` / `u[:, 1::2]` slices select even/odd rows of axis 1 while keeping the group axis intact, producing shape `[E, R/2, G]` whose per-expert flattening is exactly the observed row-pair layout `word[t*G + g] = (sc[2t, g], sc[2t+1, g])` — for both geometries (1280x64 and 4096x20). Correction attempts 1-3 passed the same 3D tensors through the same function and therefore re-serialized the same defective layout, which is why their in-process read-backs succeeded without fixing anything; the working manual patch used a 2D slice. Audit report: `.tasky/plans/model-families/audit/verificacion-pack-mixb-k31.md` (local, K3.1).

### 5. Exhaustive external verification (K3.1 acceptance conditions)

The K3.1 audit conditioned unconditional approval on four results, all delivered by a single fresh read-only process (`verify_exhaustive.py`, run after every writer had exited; `experts.bin` opened O_RDONLY and never written):

| Condition | Result |
|---|---|
| All 12,096 experts x 3 projections verified (q + scales + biases, exact, per-projection geometry) vs fresh GPU quantization | **36,288 expert-projection checks, 0 mismatches; all 42 layers EXACT** |
| Fresh per-layer hashes + whole-file hash | 42 layer sha256 recomputed over corrected bytes; whole-file sha256 `1fd4349111fc43d3cae2ffab...` (139 s pass), stable |
| Residents verified tensor-by-tensor and reconciled | 1,435 keys checked/declared, 404 quantized keys exact (qwords/qscales/qbiases vs fresh 8-bit g64), raw norms and router biases exact, **6.702B resident parameters reconciled** |
| Fail-closed acceptance | the exhaustive verifier never wrote `experts.bin`, wrote the new manifest atomically only after zero mismatches, and an earlier false-fail run (shape bug in the verifier itself) correctly refused to update the manifest |

An earlier exhaustive run reported 864 false mismatches from a shape bug in its own comparison (flat vs 2-D arrays) and correctly refused to update the manifest, demonstrating the fail-closed path.

Verdict: PASS — the Mix B artifact is complete (154.58 GB experts + 6.63 GiB residents + manifest), every one of the 12,096 experts is verified bit-exact (q codes, scales, biases) against the H2-identical fresh quantization in an external read-only process, fresh per-layer hashes and the whole-file sha256 are recorded in the manifest, residents are verified and reconciled at 6.702B parameters, and the pack defect root cause (2D/3D pack_bf16_pairs mismatch) is identified; the packer defects noted for H3 hardening (fail-closed verify-only gate, transactional resume, per-projection geometry in the verifier, known-answer vectors for the consumer unpack) are engineering notes recorded in the K3.1 audit, and H4 free-run functional gates remain the acceptance bar per familias-dm7-step-weights-v3.md

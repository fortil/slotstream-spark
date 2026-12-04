# familias-step-h3-quality: Mix B artifact quality through the real engine kernels on the AMD host (plan-hip step 9)
Date: 2026-12-04
Model: Step-3.7-Flash packed Mix B artifact (8-bit g64 residents, 6-bit g64 routed experts, step37-mixb-v1) vs the official bf16 checkpoint reference figures from familias-step-h2.md
Backend: podman image `slotstream-amd:local` (torch 2.14.0a0+rocm7.15, HIP 7.15.0, Triton 3.8.0) under `tools/amd/run.sh` on AMD gfx1151 UMA iGPU; harness `tools/amd/quality_step37.py` (layer-major loop, pool streamed once per layer, packed lm_head scoring)
Captures: db/sources/runs/2026/12/20261204T2350-familias-step-h3-quality/
Command: `PYTHONPATH=/work python tools/amd/quality_step37.py --artifact /models/step-3.7-flash-mixb --wikitext-dir data/wikitext --tokenizer /models/step-3.7-flash-bf16/tokenizer.json --windows 32` (32 x 2048 pinned WikiText-2 windows, teacher-forced NLL over tokens 1..2047, the H2 protocol)

### 1. Three semantics errors found by differential debugging and fixed (commit d25b56c)

The layer-major kernel path first measured PPL 6.66 on one window where the official path on identical weights measured 1.2092. A layer-by-layer hidden-state comparison (tools/amd/dump_layers_official.py runs the official modules with the H2 quantization simulation and dumps every layer; quality_step37.py --dump-hidden dumps the engine path) isolated three errors:

1. Router: the frozen spec had the wrong branch of the official modeling. Step-3.7 config activates `use_moe_router_bias=True`, so routing runs through `router_bias_func`: fp32 sigmoid of the gate logits, SELECTION by (probability + bias) - the bias never touches the logits - then the selected raw probabilities renormalised over the top-8 only (no normalisation over all experts), x 3.0. With real-scale logits that saturate the sigmoid, the bias over the probability is what separates the top-8. Measured impact: one-window PPL 6.66 -> 2.687.
2. Sliding-layer rope carries the same llama3 scaling as the full layers: the official inv_freq for a sliding layer equals the llama3-smoothed theta-10000 table (mid-band ratio 0.736, reproduced to 9.8e-8); the plain theta table the spec froze is wrong. 33 of 45 layers were affected.
3. A prefill chunk cannot write its KV into the 512 ring before attending itself: the chunk's writes collide with the old keys its early queries still need (slot (p) % 512 == (p-512) % 512). Only sliding layers diverged per-layer (0.13-0.35 rel with identical input; full layers 1.9e-4). Fix: `attn_prefill` gained `cache_ring=False` (linear cache rows 0..pos0+T-1, window rides on the mask); the ring stays decode-only, which writes one position at a time.

After the fixes: one-window PPL 1.2087 vs 1.2092 official-on-same-weights; trajectory rel_l2 3.3e-3 (layer 0) to 8.3e-2 (layer 44), inside the calibrated per-layer envelope (limit 0.26 at layer 44). The artifact weights were proven BIT-EXACT against the H2 quantization simulation (q_proj/router/expert tensors, after casting both sides to the same dtype - the first "1.6e-3 delta" was an fp32-vs-bf16 comparison artifact). Per-op agreement on identical inputs: attention 1.9e-4, MoE FFN 5.5e-3, top-8 routing overlap 99.64% (the H2 bf16-vs-fp32 reference was 97.32%).

### 2. Results (the step-9 gate)

| Metric | Value |
|---|---|
| PPL, engine kernels on the packed artifact, 32 windows | **1.8483** (65,504 tokens) |
| PPL, official bf16 (H2, familias-step-h2.md) | 1.8388 |
| Gate: abs(PPL/PPL_bf16 - 1) <= 2% | **+0.517% PASS** |
| PPL, H2 Mix B layer harness (official modules, simulated quantization) | 1.8480 |
| Engine vs H2 Mix B harness | +0.016% overall; worst per-window delta **0.55%** across all 32 windows (every window inside 2%) |
| Runtime | 2,139 s layer pass + 9 s lm-head scoring (35.8 min total, chunk 256) |

The packed artifact served through the engine kernels reproduces the H2 Mix B quality figure to 0.016%: the remaining distance to bf16 (+0.517%) is quantization cost already accepted by DM7_3, not engine error.

Verdict: PASS - the plan-hip step-9 gate closes (PPL packed/bf16 within 2%, every window within 2% of the H2 mix reference); the tool-calling free-run functional gate stays the hard H4 acceptance per DM7_3.

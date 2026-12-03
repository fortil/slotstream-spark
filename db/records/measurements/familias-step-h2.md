# familias-step-h2: Step-3.7-Flash H2 quality gate (E7 vs official bf16) and real CLOCK routing h-curve on the AMD target host
Date: 2026-12-02
Model: Step-3.7-Flash (196B MoE, 45 layers = 3 dense + 42 MoE x 288 experts top-8; E7 community MLX affine 4-bit g64 with 8-bit router gate vs official bf16 rev 5f6244077ac62e04eec3f320501ff8c2b293373a)
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, transformers 5.15.0 in isolated podman container on AMD gfx1151 UMA iGPU, layer-by-layer exact modeling_step3p7.py)
Captures: db/sources/runs/2026/12/20261203T040000-familias-step-h2-e7/, db/sources/runs/2026/12/20261203T042500-familias-step-h2-causality/, db/sources/runs/2026/12/20261203T051000-familias-step-h2-bf16/ (raw outputs stay local in .tasky/precheck/h2-step37-e7-raw.md)
Command: layer-by-layer HIP evaluation over 32 pinned wikitext-2-raw-v1 test windows (2048 tokens each, 65504 scored tokens, rows sha256 `5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c`, `oom_score_adj 1000`, live DM12 Scenario C coexistence with remaining neighbor service healthy throughout); strict causality and 512-token sliding-window boundary verification on Layers 0-1; global CLOCK expert cache simulation across all 42 MoE layers (65536 tokens, 20% warmup) using F0 measured AMD hardware model (`bw_sost 7.10 GB/s`, `qd=1 1.343 ms`, HIP MoE `176.20 GB/s`)

### 1. Causality and loader forensic audit

- Strict causality check (600-token sequence > 512 sliding window, mutating positions 100..599): Layer 0 (`full_attention`) `max|diff[0..99]| = 0.00000000` (`diff[100..599] = 6.50`); Layer 1 (`sliding_attention`) `max|diff[0..99]| = 0.00000000` (`diff[100..599] = 9.91`). Sliding-window boundary check (mutating position 0 only on Layer 1): `diff@pos10 = 22.00`, `diff@pos550 = 0.00000000`.
- RMSNorm folding verification across all 9 norm families (`L0`/`L3` `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, and final `model.norm`): E7 pre-folded `+1.0` into every norm weight (`max|(e7 - 1.0) - bf16| = 0.00195..0.00781`, exact bf16 rounding); subtracting `1.0` for E7 reproduces exact `Step3p7RMSNorm` (`weight + 1`) weights.
- Weight-by-weight comparison (E7 dequantized vs official bf16): `L3.router_bias` `max|diff| = 0.000000`; `L3.gate` (8-bit g64, the only 8-bit override in E7 across 42 MoE layers) `rel_l2 = 0.00710`; all other linear and embedding weights in E7 (`embed_tokens`, `lm_head`, `q/k/v/o/g_proj`, 3 dense MLPs, 42 `share_expert`, and all 42x288 routed experts) are naive RTN 4-bit affine g64 with `rel_l2 = 0.08978..0.09523`.

### 2. Quality gate DM7: E7 4-bit vs official bf16 (32 pinned WikiText-2 windows, 65,504 tokens)

| Metric | Official `bf16` | Community E7 (`4-bit g64`) | Delta / ratio | Gate | Result |
|---|---:|---:|---:|---|---|
| WikiText-2 PPL (32 windows, 65,504 tokens) | **1.8388** | **2.0932** | **+13.84%** (`+0.1296` nats/tok) | `<= +2.00%` | **FAIL (E7)** |
| Per-window `PPL_E7 / PPL_bf16 - 1` (min / median / max) | — | — | `+5.33%` / `+14.74%` / `+21.33%` | — | all 32 windows > +5% |
| Top-8 routing set overlap (42 MoE layers x 65,536 tokens) | ref | **91.13%** mean | min `83.73%` (L42), max `94.54%` (L9) | info | degrades in deep layers |
| Top-1 exact expert match | ref | **91.53%** mean | min `85.39%` (L44), max `95.39%` (L8) | info | degrades in deep layers |
| Wall time / peak RSS / peak CPU-GPU temp | 552 s / 10.93 GiB / 76.6 C - 78.0 C | 487 s / flat / 98.1 C - 76.0 C (pre-guardian) | — | `< 80 C` (after CPU cap) | **PASS (thermal & coexistence)** |

### 3. Real measured CLOCK expert hit-rate curve `h` (42 MoE layers x 65,536 tokens, 20% warmup)

| Pool slots | Fraction of 12,096 experts | `h` (`bf16`) | `h` (E7) | NVMe MB/tok (`bf16`) | `t_io` (ms) | `t_model(h)` (ms) | Theoretical ceiling (tok/s) | vs H2 400 ms bar |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 484 | 4.0% | 0.4627 | 0.4608 | 1597.23 | 229.02 | 273.48 | 3.66 | PASS |
| 3,025 | 25.0% | 0.8440 | 0.8434 | 463.78 | 68.34 | 109.67 | 9.12 | PASS |
| 4,961 | 41.0% | 0.9357 | 0.9355 | 191.11 | 28.59 | 65.87 | 15.18 | PASS |
| 5,324 | 44.0% | 0.9465 | 0.9463 | 159.02 | 23.85 | 60.43 | 16.55 | PASS |
| **6,655 (Scenario C live)** | **55.0%** | **0.9750** | **0.9750** | **74.20** | **11.20** | **45.66** | **21.90** | **PASS (8.7x headroom)** |
| 8,591 | 71.0% | 0.9942 | 0.9942 | 17.36 | 2.63 | 35.42 | 28.24 | PASS |

The `bf16` and E7 CLOCK curves match to 4 decimals at Scenario C capacity (`h = 0.9750`, `t_model = 45.66 ms`, `21.90 tok/s` ceiling). Caveat: traces come from continuous WikiText-2 teacher-forcing (strong local topic locality); H3/H4 must still verify decode traces on heterogeneous code/agent prompts, though 8.7x headroom over the 400 ms bar leaves wide safety margin.

Verdict: FAIL — DM7 community E7 4-bit quality gate FAIL (`PPL_E7 / PPL_bf16 - 1 = +13.84%` vs `<= +2.00%` gate) because E7 quantized every sensitive non-routed weight (`embed_tokens`, `lm_head`, attention, 3 dense MLPs, 42 `share_expert`) to naive 4-bit g64; H2 routing/IO performance, causality, coexistence and thermals all PASS (`h = 0.9750`, `t_model = 45.66 ms` at Scenario C 6,655 slots = 8.7x headroom, causality exact 0.0, peak 76.6 C CPU / 78.0 C GPU); official bf16 is already on disk for own mixed-precision quantization testing before committing to H3

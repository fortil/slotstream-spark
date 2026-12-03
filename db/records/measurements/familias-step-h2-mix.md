# familias-step-h2-mix: Step-3.7-Flash H2 own mixed-precision quantization sweep (Mix A 4-bit vs Mix B 8-bit/6-bit against official bf16)
Date: 2026-12-03
Model: Step-3.7-Flash (196B MoE, official bf16 rev 5f6244077ac62e04eec3f320501ff8c2b293373a with exact on-the-fly MLX affine g64 quantization/dequantization and bf16 scale/bias)
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, transformers 5.15.0 in isolated podman container on AMD gfx1151 UMA iGPU, `--cpus=4`, `oom_score_adj 1000`, live DM12 Scenario C coexistence)
Captures: db/sources/runs/2026/12/20261203T061000-familias-step-h2-mix-a/, db/sources/runs/2026/12/20261203T063000-familias-step-h2-mix-b/ (raw outputs stay local in .tasky/precheck/h2-step37-e7-raw.md)
Command: exact layer-by-layer HIP evaluation over the same 32 pinned wikitext-2-raw-v1 test windows (2048 tokens each, 65504 scored tokens, rows sha256 `5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c`) as `familias-step-h2.md`; Mix A = `bf16` residents + `4-bit g64` routed experts; Mix B = `8-bit g64` residents (~4.2B params: `embed_tokens`, `lm_head`, all 45 attention projections, 3 dense MLPs, 42 `share_expert`, 42 router gates) + `6-bit g64` routed experts (12,096 experts = 190.2B params, 12.78 MB/slot)

### 1. Quality comparison vs official `bf16` (32 pinned WikiText-2 windows, 65,504 tokens)

| Variant | PPL | `PPL / PPL_bf16 - 1` | `dNLL` (nats/tok) | Per-window min / med / max | Top-8 routing overlap (mean / min) | Top-1 exact match (mean / min) | DM7 gate (`<= +2.00%`) |
|---|---:|---:|---:|---|---:|---:|---|
| Official `bf16` (reference) | **1.8388** | `0.00%` | `0.00000` | — | ref | ref | ref |
| Community E7 (all 4-bit g64, 8-bit gate) | 2.0932 | `+13.84%` | `+0.12960` | `+5.33%` / `+14.74%` / `+21.33%` | `91.13%` / `83.73%` (L42) | `91.53%` / `85.39%` (L44) | FAIL |
| Mix A (`bf16` residents + `4-bit g64` experts) | 1.9833 | `+7.86%` | `+0.07569` | `+2.75%` / `+7.99%` / `+13.27%` | `94.11%` / `87.32%` (L42) | `94.50%` / `89.22%` (L44) | FAIL |
| **Mix B (`8-bit g64` residents + `6-bit g64` experts)** | **1.8480** | **`+0.50%`** | **`+0.00499`** | **`-0.27%` / `+0.51%` / `+1.04%`** | **`97.32%` / `94.65%` (L42)** | **`97.60%` / `95.67%` (L44)** | **PASS (4x margin)** |

Protecting the `~4.2B` resident weights cut E7's PPL error by 43% (`+13.84%` -> `+7.86%`), proving that naive 4-bit g64 RTN on the 12,096 routed experts alone still loses `+7.86%`. Moving routed experts to MLX affine `6-bit g64` (`rel_l2 = 0.0217` vs `0.0898` at 4-bit) with `8-bit g64` residents (`~4.5 GiB`) drops the PPL delta to **`+0.5000%`** (every single one of the 32 windows is `<= +1.04%`) and raises top-8 routing overlap to **`97.32%`** mean (`>= 94.65%` in every layer).

### 2. Scenario C deployment sizing and real CLOCK `h`-curve for Mix B (`6-bit g64` slots = `12.78 MB/expert`)

Total checkpoint footprint on disk: `~159.1 GB` (`154.6 GB` for 12,096 routed experts + `~4.5 GB` for `8-bit g64` resident weights), well within the `1.4 TB` free NVMe. Under Scenario C live coexistence (`86.4 GiB` `MemAvailable`, `12 GiB` OS cushion, `~4.5 GiB` 8-bit residents, `~3 GiB` 32K KV cache, `~6 GiB` runtime/activations), the expert pool holds **`~5,100` slots (`60.7 GiB`, `42.2%` of all experts)**.

| Pool slots (`6-bit g64`) | Pool RAM (GiB) | Fraction of 12,096 | `h` (Mix B traces) | NVMe MB/tok | `t_io` (ms) | `t_model(h)` (ms) | Theoretical ceiling (tok/s) | vs H2 400 ms bar |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3,600 | 42.8 | 29.8% | 87.83% | 522.7 | 79.3 | 122.9 | 8.14 | PASS |
| 4,500 | 53.6 | 37.2% | 91.94% | 346.2 | 52.5 | 95.2 | 10.50 | PASS |
| 4,800 | 57.1 | 39.7% | 93.02% | 299.7 | 45.5 | 88.0 | 11.37 | PASS |
| **5,100 (Scenario C live)** | **60.7** | **42.2%** | **94.00%** | **257.7** | **39.1** | **81.4** | **12.29** | **PASS (4.9x headroom)** |
| 6,000 | 71.4 | 49.6% | 96.30% | 158.7 | 24.1 | 65.9 | 15.18 | PASS |

Host telemetry during both runs: Mix A `597 s`, flat `10.94 GiB` RSS, peak `77.5 C` CPU / `78.0 C` GPU; Mix B `652 s`, flat `10.95 GiB` RSS, peak `80.4 C` CPU / `79.0 C` GPU; remaining neighbor service stayed `{"status":"ok"}` throughout with `86.4 GiB` `MemAvailable` after exit.

Verdict: PASS — Mix B (`8-bit g64` residents + `6-bit g64` routed experts) passes the DM7 quality gate by 4x (`PPL 1.8480` vs `1.8388` = `+0.50%` vs `<= +2.00%`, max single window `+1.04%`, `97.32%` top-8 routing overlap) and passes the H2 performance bar by 4.9x under live Scenario C coexistence (`5,100` slots = `60.7 GiB`, `h = 94.00%`, `t_model = 81.4 ms`, `12.29 tok/s` ceiling); H2 Step-3.7 quality and routing feasibility gates are satisfied pending owner approval to lock Mix B and pack the checkpoint

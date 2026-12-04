# familias-step-h3-s07-tools: S0.7 tool-calling probe (official template, bf16 vs Mix B) plus code/JSON PPL on the AMD target host
Date: 2026-12-03
Model: Step-3.7-Flash official bf16 rev 5f6244077ac62e04eec3f320501ff8c2b293373a vs own Mix B quantized in flight (8-bit g64 residents, 6-bit g64 routed experts), per familias-dm7-step-weights-v2.md
Backend: rocm-hip (torch 2.14.0a0+rocm7.15, HIP 7.15.0, transformers 5.15.0 in isolated podman container on AMD gfx1151 UMA iGPU, `--cpus=4`, boost pinned off, 3000 MHz ceiling, `oom_score_adj 1000`, live DM12 Scenario C)
Captures: db/sources/runs/2026/12/20261203T104500-familias-step-h3-s07-tools/, db/sources/runs/2026/12/20261203T113000-familias-step-h3-s07b-diag/ (raw outputs stay local in .tasky/precheck/)
Command: 21 tool prompts across 7 domains rendered with the official chat template (`chat_template.jinja` via `apply_chat_template`, tools as JSONSchema, `<|im_start|>assistant\n<think>\n` generation prompt) and completed with the official `<tool_call>\n<function=...>\n<parameter=...>\nvalue\n</parameter>\n</function>\n</tool_call>` block syntax; greedy per-position agreement between variants inside the block region (804 positions, teacher-forced prefill on the validated H2 layer-by-layer harness); divergence classification re-run dumping tokens and surrounding tag context; plus 32 x 2048 NLL over real Python/JSON sources from site-packages (104,899 tokens)

### 1. Greedy agreement in the tool_call block region (teacher-forced)

| Metric | Value |
|---|---:|
| Mean per-position agreement (804 block tokens, 21 prompts) | **98.60%** |
| Prompts with byte-identical block | 14/21 (66.7%) |
| Divergence positions | 2-61 within blocks; spread over 7 of 21 prompts |

### 2. Divergence classification (S0.7b diagnostic)

- All 7 divergent prompts diverge only at tokenizer merge boundaries around structural tags (`<` vs merged `parameter`, `><` vs `>newline<`): the rendered difference is newline placement between `</parameter>` and the next `<parameter=...>` tag. Function names and every argument value are identical in all 21 prompts; no structural tag is ever replaced by different text.
- Run-to-run noise: comparing this diagnostic with the original S0.7 run, the divergent prompt set changed (4 prompts flipped to identical, 2 flipped to divergent) under identical seeds, because GPU matmul nondeterminism puts some argmax decisions on knife-edge ties. The 66.7% exact-block rate is therefore a noisy lower bound on semantic stability, not a stable population estimate.

### 3. Code/JSON PPL (32 x 2048 real site-packages Python/JSON, 65,504 scored tokens)

| Variant | PPL | Delta vs bf16 |
|---|---:|---:|
| Official bf16 | 2.3387 | reference |
| Mix B (8-bit residents + 6-bit experts) | 2.3449 | **+0.261%** (WikiText-2 was +0.50%) |

Thermal and coexistence: one automatic thermal pause of 2.0 s at layer 28 of the bf16-tool pass (CPU 77.0 C, cooled to 67 C), peak 77.1 C CPU / 79.0 C GPU, neighbor service `{"status":"ok"}` throughout, both passes ~2,987 s total.

Verdict: FAIL — the strict pre-agreed gate failed (byte-identical blocks measured on 66.7% of prompts vs the required 95%, noisy 47-86% CI): mean position agreement is 98.60% with every divergence being tokenizer merge/whitespace placement between tags, function names and argument values byte-identical in 21/21 prompts, and code/JSON PPL +0.261%; per the agreed plan DM7 reopening is due before the full pack and the free-run functional tool-calling test on the real engine becomes a hard H4 acceptance gate

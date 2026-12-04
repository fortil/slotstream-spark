# familias-step-h3-workloads: heterogeneous regime traces, CLOCK projection and TTFT on the AMD host (plan-hip step 10)
Date: 2026-12-04
Model: Step-3.7-Flash packed Mix B artifact (step37-mixb-v1), engine kernels end to end
Backend: podman image `slotstream-amd:local` under `tools/amd/run.sh` on AMD gfx1151 UMA iGPU; capture `tools/trace_family.py` (three regimes through `tools/amd/quality_step37.py --save-traces`), CLOCK simulation per trace, decode model of the H2 harness (plan-hip-primero-k31 v1 section 2.1) with the MIX B record size S = 12,779,520 B (the E7 4-bit record 8,847,360 B of the original formula would understate every IO and expert term), gather 176.2 GB/s, NVMe 7.10 GB/s, copy 0.292 ms/record, dense at 244.5 GB/s
Captures: db/sources/runs/2026/12/20261205T0040-familias-step-h3-workloads/ (raw trace npz stay on the target host in the trace output directory)
Command: `PYTHONPATH=/work python tools/trace_family.py --artifact /models/step-3.7-flash-mixb --wikitext-dir data/wikitext --tokenizer /models/step-3.7-flash-bf16/tokenizer.json --windows 16 --out-dir <trace dir>`; `tools/h_curve.py <trace dir> --out ...`; the TTFT projection per familias-step-h3-spike.md rates

### 1. Regimes are separated by type (routing through the real kernels; windows capped by each corpus)

| Regime | Tokens (windows) | CLOCK h @ 4800 rec | @ 5100 | @ 5400 |
|---|---:|---:|---:|---:|
| WikiText-2 (pinned quality corpus, sha checked by trace_family) | 32,768 (16) | 0.9374 | 0.9461 | 0.9539 |
| Code (real site-packages Python/JSON, seed 5) | 24,576 (12) | 0.8730 | 0.8862 | 0.8981 |
| Agents (the 21 S0.7 official-template tool prompts + blocks) | 6,144 (3) | 0.8430 | 0.8587 | 0.8741 |

The three regimes separate as expected at every pool size: WikiText-2 holds the highest hit rate, agents the lowest - no regime is interpolated from another.

### 2. Decode t_model projection (the H2 AMD F0 model on these traces, Mix B record bytes)

| Regime | t_model @ 4800 | @ 5100 | @ 5400 |
|---|---:|---:|---:|
| WikiText-2 | 74.8 ms | 69.8 ms | 65.5 ms |
| Code | 111.9 ms | 104.2 ms | 97.4 ms |
| Agents (worst) | **129.5 ms** | 120.3 ms | 111.3 ms |

Worst scenario 129.5 ms against the 400 ms bar: PASS at 3.1x margin (ceiling >= 7.7 tok/s decode even in the agent regime at the smallest pool). A first version of this table used the E7 4-bit record size and reported 110.1 ms; corrected per review.

### 3. TTFT 8K projection (plan-hip step-10 criterion: 20% under 60 s = 48 s)

8,192 tokens = 252.5 TFLOP of layer compute (30.8 GFLOP/token; full layers 64 heads, sliding 96, 42 MoE layers with top-8 + shared expert, causal average window T/2). At the S0 spike's measured tl.dot prefill band (10.9-14.9 TFLOPS) plus the pool streaming as a fully SERIAL 21.8 s upper bound (42 x 288 records at 7.10 GB/s, no IO/compute overlap):

| Assumption | TTFT 8K |
|---|---:|
| 10.9 TFLOPS + serial IO (worst case) | **44.9 s** |
| 14.9 TFLOPS + serial IO | 38.7 s |

Both under the 48 s bar: PASS on the projection, with the measured untuned harness baseline as context (the quality pass ran 2048 tokens in ~66.8 s per window at chunk 256 with unfused glue - the projection assumes the tuned serving path the spike measured).

### 4. Coverage and what remains

Prefill regime traces are captured from the real engine kernels. Decode-regime traces (the steady-state h of a decode loop) need the decode serving loop, which is H4 scope; the decode projection above uses the prefill-captured routing distributions as its input, recorded as-is. The logits acceptance gates on window 0 post-fix: top-1 agreement 0.9922 (floor 0.8898), KL(official||engine) 0.0032 nats (ceiling 0.0372).

Verdict: PASS - step 10 closes with regimes separated by type, every scenario projected t_model <= 400 ms, and the TTFT 8K projection inside the 48 s bar; the decode-regime trace capture and the tuned-prefill measurement are H4 items recorded for the review.

# familias-qwen4-ablation-toolcall: where the displacement of the two decisive tool-call divergences comes from
Date: 2026-12-09
Capture: db/sources/runs/2026/12/20261209T095500-familias-qwen4-ablation-toolcall/
Command: ablation_toolcall_qwen4.py ref, gpu and quant8 in the container pattern of tools/amd/ABLATION-WINDOW.md on the host window, then ablation_toolcall_qwen4.py judge over the nine variant files and the fp64 reference against the probe of the v2 capture (files only, run outside the window)
Tool: tools/amd/ablation_toolcall_qwen4.py, which records and compares and sets no threshold and gives no verdict
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image localhost/slotstream-amd@sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3; manifest sha256 e400654b10b868f6b8398e567613420fd975b68c407cc78aeade5558545d29ca in out/gpu/env.json and out/quant8/env.json
Sequences: the two decisive rows of the v2 verdict, tf-p07-off (logits row 692) and free-p20-off (logits row 703), both from the same qwen4-mixb-v1 artifact as the gate capture
Variants: ref-fp64 (numpy fp64 over the real artifact), gpu-prefill and gpu-decode (the fused 6-bit kernels, chunked prefill and token by token), gpu-prefill-bf16w and gpu-decode-bf16w (the same with the routing weights rounded through bf16), quant8-prefill and quant8-decode (the routed experts unpacked from the 6-bit record and re-quantized to 8-bit g64 in memory, dense compute), dense-prefill and dense-decode (the same dense compute with no re-quantization, the control that separates the path from the weights)

## free-p20-off (logits row 703), oracle top1 2932, margin 1.000, threshold 0.440

The probe scored prompt plus the oracle continuation (743 ids) and every variant scored prompt plus the engine tokens (745 ids); the shared-context guard of the judge counts per-row agreement only within the run both constructions share, which the walk places exactly at the decisive row 703 (26 continuation tokens match, the 27th is the engine flip to token 2738), with 40 rows excluded per variant.

| variant | top1 at row 703 | margin | argmax equals oracle | rows argmax equal |
|---|---|---|---|---|
| ref-fp64 | 2932 | 0.6067 | yes | 27 of 27 |
| gpu-prefill | 2932 | 0.8594 | yes | 27 of 27 |
| gpu-decode | 2738 | 0.2486 | no | 26 of 27 |
| gpu-prefill-bf16w | 2932 | 1.1841 | yes | 27 of 27 |
| gpu-decode-bf16w | 2738 | 0.0219 | no | 26 of 27 |
| quant8-prefill | 2932 | 0.6272 | yes | 26 of 27 |
| quant8-decode | 2932 | 0.7138 | yes | 27 of 27 |
| dense-prefill | 2932 | 0.0460 | yes | 27 of 27 |
| dense-decode | 2932 | 0.1208 | yes | 27 of 27 |

## tf-p07-off (logits row 692), oracle top1 26026, margin 0.500, threshold 0.451

Identical sequences (712 ids, teacher forced), full comparison on all 33 scored rows.

| variant | top1 at row 692 | margin | argmax equals oracle | rows argmax equal |
|---|---|---|---|---|
| ref-fp64 | 26026 | 0.4670 | yes | 33 of 33 |
| gpu-prefill | 23 | 0.2143 | no | 32 of 33 |
| gpu-decode | 26026 | 0.0037 | yes | 33 of 33 |
| gpu-prefill-bf16w | 23 | 0.7057 | no | 32 of 33 |
| gpu-decode-bf16w | 26026 | 0.2318 | yes | 33 of 33 |
| quant8-prefill | 26026 | 0.4124 | yes | 33 of 33 |
| quant8-decode | 26026 | 1.0172 | yes | 33 of 33 |
| dense-prefill | 23 | 0.4563 | no | 32 of 33 |
| dense-decode | 23 | 0.6485 | no | 32 of 33 |

The window steps ran battery-gpu, prompts (both payload shas matching the probe inputs), ref, gpu, quant8 and judge; every step closed rc 0 except the first judge, which the pre-patch tool refused with exit 2 on the length guard because the tool scored a different continuation than the probe. The judge guard was corrected to the shared-context walk and rerun outside the window over the same files, rc 0, no rerun of any scoring step.

Findings. The fp64 reference over the same 6-bit artifact agrees with the bf16 oracle on every scored row of both sequences, so the weight values are not the cause of either decisive flip. The flips are compute-path specific and the two paths fail in opposite directions: tf-p07-off flips under every prefill variant (fused, fused with bf16 weights and dense fp32) and under dense decode while fused decode holds with a margin of 0.0037, and free-p20-off flips only under fused decode, the path production exercises, with and without bf16 weights. The in-flight 8-bit re-quantization over the dense path is the only variant family with no decisive flip anywhere on either sequence, so the 8-bit weight lever moves both decisive rows the right way when the compute is dense; the dense control flipping on its own in tf-p07-off shows the compute path displaces independently of the weights, so an 8-bit artifact on fused kernels that do not exist yet is not certified by this measurement. Review of the judge guard by ghydrogen returned REABRIR on one finding, the missing test at the acceptance boundary where the decisive row equals the walk limit, which is exactly the configuration of the recorded data; the test landed afterwards and an in-memory mutation check shows it fails when the acceptance comparison is flipped to reject at equality; round two of the review returned APROBAR with all three findings closed. INFO nothing was timed and no constant of the v2 rule was touched.

Verdict: INFO — the displacement is compute-path specific, not weight-value driven; the 8-bit lever over the dense compute removes both decisive flips; the fused path production exercises remains the failing one

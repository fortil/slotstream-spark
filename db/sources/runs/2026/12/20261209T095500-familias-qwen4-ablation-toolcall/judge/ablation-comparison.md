# familias-qwen4-ablation-toolcall: comparison at the decisive positions

Records only: no verdict and no new threshold. The bf16 threshold is the v2 rule's, shown for reading.

## free-p20-off (logits row 703)

bf16 oracle: top1 2932, top2 2738, margin 1.0000, threshold 0.4400

| variant | top1 | top2 | margin | argmax equals oracle | rows argmax equal |
|---|---|---|---|---|---|
| ref-fp64 | 2932 | 2738 | 0.6067 | yes | 27 of 27 |
| gpu-prefill | 2932 | 2738 | 0.8594 | yes | 27 of 27 |
| gpu-decode | 2738 | 4754 | 0.2486 | no | 26 of 27 |
| gpu-prefill-bf16w | 2932 | 2738 | 1.1841 | yes | 27 of 27 |
| gpu-decode-bf16w | 2738 | 2932 | 0.0219 | no | 26 of 27 |
| quant8-prefill | 2932 | 2738 | 0.6272 | yes | 26 of 27 |
| quant8-decode | 2932 | 2738 | 0.7138 | yes | 27 of 27 |
| dense-prefill | 2932 | 2738 | 0.0460 | yes | 27 of 27 |
| dense-decode | 2932 | 2738 | 0.1208 | yes | 27 of 27 |

ref-fp64 scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
gpu-prefill scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
gpu-decode scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
gpu-prefill-bf16w scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
gpu-decode-bf16w scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
quant8-prefill scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
quant8-decode scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
dense-prefill scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.
dense-decode scored a different continuation than the probe (the engine tokens after the prompt versus the oracle): per-row agreement was counted only within the shared context up to row 703, excluding 40 rows beyond it.

## tf-p07-off (logits row 692)

bf16 oracle: top1 26026, top2 23, margin 0.5000, threshold 0.4510

| variant | top1 | top2 | margin | argmax equals oracle | rows argmax equal |
|---|---|---|---|---|---|
| ref-fp64 | 26026 | 23 | 0.4670 | yes | 33 of 33 |
| gpu-prefill | 23 | 26026 | 0.2143 | no | 32 of 33 |
| gpu-decode | 26026 | 23 | 0.0037 | yes | 33 of 33 |
| gpu-prefill-bf16w | 23 | 26026 | 0.7057 | no | 32 of 33 |
| gpu-decode-bf16w | 26026 | 23 | 0.2318 | yes | 33 of 33 |
| quant8-prefill | 26026 | 23 | 0.4124 | yes | 33 of 33 |
| quant8-decode | 26026 | 23 | 1.0172 | yes | 33 of 33 |
| dense-prefill | 23 | 26026 | 0.4563 | no | 32 of 33 |
| dense-decode | 23 | 26026 | 0.6485 | no | 32 of 33 |


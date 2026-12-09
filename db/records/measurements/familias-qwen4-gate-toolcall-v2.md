# familias-qwen4-gate-toolcall-v2: the tool-call gate recomputed under the v2 two-channel rule with probe margins
Date: 2026-12-09
Capture: db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/
Command: oracle_bf16_qwen4.py probe over the 3 teacher-forced sequences with name/value divergences and the 2 diverging oracle generations, then gate_toolcall_qwen4.py judge --rule v2 --probe, both in the container pattern of tools/amd/GATES-WINDOW.md on the same capture stamp
Decision: db/records/decisions/familias-qwen4-toolcall-gate-v2.md, archived before any margin was read
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image localhost/slotstream-amd@sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3; the probe oracle is transformers 5.26.0 layer-streamed with float64 logit records
Probe: rc 0, 5 sequences, top1, top2, z1, z2, margin, max_abs_z and z_engine per position in float64; manifest sha256 per file in probe/probe.json

| effort | TF agreement | name/value divergences | decisive | out of band | strength pins |
|---|---|---|---|---|---|
| high | 0.9956 | 1 | 0 | 0 | tf-p19-high 8 of 9 decisive |
| off | 0.9947 | 2 | 1 | 1 | tf-p06-off 10 of 11, tf-p07-off 8 of 8 |

| row | judge position | margin | threshold 2 x 0.0088 x max abs z | decisive | in band | outcome |
|---|---|---|---|---|---|---|
| tf-p19-high | 705 | 0.250 | 0.352 | no | yes | passes, bound by the graded band |
| tf-p06-off | 697 | 0.375 | 0.462 | no | yes | passes, bound by the graded band |
| tf-p07-off | 693 | 0.500 | 0.451 | yes | no | FAIL, decisive divergence |
| free-p19-high fork | first divergence | 0.250 | 0.409 | no | yes | channel two granted, oracle empty and engine matches the fixture in full |
| free-p20-off fork | first divergence | 1.000 | 0.440 | yes | no | FAIL, cause precision |

Free-run under the two closed channels: high passes 21 of 21 (19 by identity, free-p20-high byte identical, free-p19-high by fixture authority), off passes 20 of 21 with the single FAIL at free-p20-off. Every divergence of the engine sat on the oracle's second-ranked token, so the gap equals the margin in all five rows. The failures under the archived rule are tf_decisive:off (1 decisive divergence) and free_run:off:free-p20-off with cause precision; the undecidable-reformulation class did not occur, because the p20-off fork is decisive at 1.0 nats and is attributed to engine precision, which per the archived outcomes opens the spec lever of routing the experts at 8-bit. The three in-band divergences confirm the near-tie class at 0.25 to 0.375 nats, the strength pins hold on every divergent sequence, and free-run high reaching 21 of 21 is a strict improvement over the v1 verdict. Review of the v2 judge by ghydrogen returned APROBAR with all rule clauses verified against the committed recompute. INFO nothing was timed and no constant of the rule was adjusted after reading the probe.

Verdict: FAIL — one decisive teacher-forced divergence and one precision-attributable free-run fork under the archived v2 rule; nothing was timed

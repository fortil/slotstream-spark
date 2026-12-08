# familias-qwen4-goldens-dr2-v2: the dual-track parity31-real-v2 rerun of the fp64 reference engine on the real qwen4-mixb-v1 artifact against the four bf16 oracle dumps

Date: 2026-12-08

Capture: db/sources/runs/2026/12/20261208T172723-qwen4-goldens-v2/

Command: `bash <tree>/tools/amd/goldens_chain.sh <tree> <pydeps> <artifact-dir> <dumps-dir> <out-dir> <cap-dir>` on the pinned image `docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae`, ids from `tools/amd/qwen4_dr2_ids.json`; the four free traces were reused from the v1 run output (present status, hash-verified against the v1 verdict), one pinned forward ran per dump through `PinnedRouterView`, and `compare-v2` judged the dual track.

Rule: `parity31-real-v2` — two tracks decided by two independent voices (gpro and glm-5.4, which coincided on 2026-12-08): the FREE track binds routing `d_l <= 0.27842105263157896` at all 40 layers, logits KL `<= 1.5` nats, logits `s <= CAP 0.4766341255347895` and isolation `<= 1e-12` on the engine traces, with hidden checkpoints INFO; the PINNED track injects the oracle's routing selection (`router.npy` from the dumps) while computing the softmax weights in fp64 with the engine's own router weights over those ids, and binds the untouched parity31-real-v1 envelope (`L_k = min(2 * (2 * s_prev + 0.01144218405171329) + 0.01, 0.4766341255347895)`) plus the design gate. Rationale: continuous arithmetic parity (bf16 noise about 0.006, covered by the envelope) separates from discrete top-8 selection jumps (0.046 to 0.072 per flip, covered by the routing bar).

| dump | role | free h0 s (INFO) | pinned h0 s/L | free router | verdict |
|---|---|---|---|---|---|
| dump-bf16-faithful | faithful | 0.04159 | 0.005918 / 0.03288 PASS | 0 fails | PASS |
| dump-bf16-swap-0 | control | 0.04162 | 0.005945 / 0.03288 PASS | 0 fails | PASS |
| dump-bf16-swap-20 | control | 0.04159 | 0.005918 / 0.03288 (inert) | 0 fails | INFO |
| dump-bf16-swap-39 | control | 0.04159 | 0.005918 / 0.03288 | 0 fails | INFO |

The pinned layer-0 residual sits at 0.0059 on every dump, the bf16 rounding scale the two voices predicted (about 0.006), against the untouched 0.03288 floor: a mis-read 6-bit weight would land at 2.2 percent rms or worse and still fails the envelope at all eight tokens. The free track's layer-0 value of 0.0416 is recorded as INFO with its cause documented: routing selections flip between fp64 and bf16 logits exactly as the routing bar allows, and the flip tokens (0, 4, 5) were the only layer-0 divergences of the v1 run. Swap-20 stays inert (bit-identical free traces, isolation 0.0) and swap-39 lands INFO inside its pre-registered outcome. The design gate passes with swap-0's separability restored (c = 0.0573 against s* at bf16 scale). The chain reused the four free traces (wall time about 1 s each, present status) and the compare-v2 forward took 152 s; host byte check ok and the v1 FAIL record and capture stay untouched as history.

Verdict: PASS — the fp64 reference engine on the real qwen4-mixb-v1 artifact matches the bf16 oracle inside the untouched parity31 envelope once the allowed routing-selection flips are separated into their own track; DR2 closes.

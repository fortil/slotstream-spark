# familias-qwen4-goldens-dr2: the fp64 reference engine on the real qwen4-mixb-v1 artifact against the four bf16 oracle dumps (DR2)

Date: 2026-12-08

Capture: db/sources/runs/2026/12/20261208T160916-qwen4-goldens/

Command: `bash <tree>/tools/amd/goldens_chain.sh <tree> <pydeps> <artifact-dir> <dumps-dir> <out-dir> <cap-dir>` on the pinned image `docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae`, ids from `tools/amd/qwen4_dr2_ids.json`, four trace containers and one compare container, each `--network=none --read-only --memory=6g`, verify hashes once at the first trace.

Rule: `parity31-real-v1` — envelope `L_k = min(2 * (ALPHA * s_prev + SIGMA1) + MARGIN, CAP)` with ALPHA 2, SIGMA1 0.01144218405171329 (largest one-layer oracle bf16-vs-fp32 spread, `numeric_contract.toml` `[layer].spread[0]`), MARGIN 0.01 (`qwen4_parity.MARGIN`), CAP 0.4766341255347895 (largest calibrated layer limit, `numeric_contract.toml`), router bar 0.27842105263157896 (`numeric_contract.toml` `[routing].limits` max), KL ceiling 1.5 nats, separability `c >= 4*s*` and `c >= 2*L*` per token, engine isolation at 1e-12.

| dump | role | worst hidden s/L (layer) | mixer s/L | logits s/L | worst router d (layer) | separable | verdict |
|---|---|---|---|---|---|---|---|
| dump-bf16-faithful | faithful | 0.04159 / 0.03288 (0) FAIL | 0.2914 / 0.4766 | 0.2171 / 0.4766 | 0.25 (20) | 0 | FAIL |
| dump-bf16-swap-0 | control | 0.04162 / 0.03288 (0) FAIL | 0.2502 / 0.4766 | 0.1975 / 0.4766 | 0.203 (31) | 0 | FAIL |
| dump-bf16-swap-20 | control | 0.04159 / 0.03288 (0) FAIL | 0.2914 / 0.4766 | 0.2171 / 0.4766 | 0.25 (20) | 0 | FAIL |
| dump-bf16-swap-39 | control | 0.04159 / 0.03288 (0) FAIL | 0.2912 / 0.4766 | 0.2169 / 0.4766 | 0.25 (20) | 0 | FAIL |

Per-token layer-0 rel: tokens 1, 2, 3, 6, 7 sit at 0.0055 to 0.0072 (bf16 rounding scale); tokens 0, 4 and 5 sit at 0.046 to 0.072. Layer 0 router disagreement d = 0.0469 (three flipped expert selections of 64), inside the allowed routing bar; deeper layers, the mixer and the logits all pass their bars, and the four isolation checks hold at 0.0 with router equality, so the engine replay is deterministic and the gap is the engine-versus-oracle layer-0 composition on exactly the tokens whose top-8 selection flips between fp64 and bf16 logits. The diagnosis: the envelope floor at layer 0 absorbs bf16 rounding only; it does not absorb the output effect of a routing flip that the rule's own routing bar allows, which is the failure mode R1 of the plan anticipated. The design gate reports no separable checkpoint because the faithful envelope fails at the first checkpoint. Chain wall time 279 s; per-trace peak RSS 2985 to 3005 MiB under the 4096 MiB bar; host byte check ok (SHA256SUMS clean, verdict sha256 matches); the pre-registered expectation (faithful PASS, swap-0 PASS, swap-20 INFO inert, swap-39 PASS or INFO) did not hold.

Verdict: FAIL — dump-bf16-faithful:hidden.0 envelope 0.04159 over the 0.03288 bar, caused by routing-selection flips the routing bar allows and the layer-0 envelope floor does not absorb; engine deterministic, logits and every later checkpoint inside their bars; rule amendment goes to a two-voice decision before any rerun.

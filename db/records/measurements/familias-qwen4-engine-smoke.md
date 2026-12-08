# familias-qwen4-engine-smoke: the Qwen4 serving loop generates 8 greedy tokens and the fp64 reference agrees
Date: 2026-12-08
Capture: db/sources/runs/2026/12/20261208162207-familias-qwen4-engine-smoke/
Command: python tools/amd/smoke_qwen4_engine.py engine, reference and judge, in the order of tools/amd/ENGINE-SMOKE-WINDOW.md
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae
Prompt: 19 ids, sha256 d3e9cdba8311fceb084c53abf9ddd7f88343344754922f10639396232f379e71

| tile | status | g0 | tf_top1 | greedy_top1 | tf_gen_top1 | kl_gen max | record reads | misses |
|---|---|---|---|---|---|---|---|---|
| 8 | ok | True | 0.895 | 0.750 |  | 0.096 | 7230 | 7230 |
| 16 | ok | True | 0.895 | 0.750 | 0.625 | 0.096 | 10117 | 10117 |

INFO per-layer relative L2 of tile 8 against the reference (not a bar):

| layer | rel_l2 | routing agreement |
|---|---|---|
| 0 | 0.0177 | 0.737 |
| 1 | 0.0174 | 0.947 |
| 2 | 0.0219 | 0.842 |
| 3 | 0.0260 | 0.789 |
| 4 | 0.0252 | 0.947 |
| 5 | 0.0288 | 0.684 |
| 6 | 0.0284 | 0.842 |
| 7 | 0.0298 | 0.737 |
| 8 | 0.0343 | 0.632 |
| 9 | 0.0505 | 0.526 |
| 10 | 0.0549 | 0.684 |
| 11 | 0.0494 | 0.526 |
| 12 | 0.0555 | 0.684 |
| 13 | 0.0721 | 0.526 |
| 14 | 0.0718 | 0.789 |
| 15 | 0.0733 | 0.474 |
| 16 | 0.0860 | 0.316 |
| 17 | 0.1152 | 0.316 |
| 18 | 0.1184 | 0.526 |
| 19 | 0.1209 | 0.316 |
| 20 | 0.1293 | 0.316 |
| 21 | 0.1577 | 0.316 |
| 22 | 0.1678 | 0.526 |
| 23 | 0.1985 | 0.368 |
| 24 | 0.2027 | 0.211 |
| 25 | 0.1785 | 0.421 |
| 26 | 0.1764 | 0.526 |
| 27 | 0.1782 | 0.368 |
| 28 | 0.1764 | 0.474 |
| 29 | 0.1621 | 0.421 |
| 30 | 0.1637 | 0.421 |
| 31 | 0.1671 | 0.526 |
| 32 | 0.1709 | 0.368 |
| 33 | 0.1416 | 0.368 |
| 34 | 0.1428 | 0.421 |
| 35 | 0.1454 | 0.368 |
| 36 | 0.1629 | 0.368 |
| 37 | 0.1621 | 0.368 |
| 38 | 0.1620 | 0.263 |
| 39 | 0.1509 | 0.368 |
| mixer | 0.1388 | |
| logits | 0.1356 | |

Verdict: PASS — every ok tile passes the binomial-tail argmax rule against the fp64 reference (top1_min 0.890, tail at least 0.01) and the KL ceiling of 1.5 nats over 8 positions, and the ledger and pool invariants hold; nothing was timed

# familias-qwen4-q7-qsa-tile: the Q7 gate compiles and times the QSA attention tile at BLOCK_M 8 and 16 on the real GPU

Date: 2026-12-08

Capture: db/sources/runs/2026/12/20261208181041-familias-qwen4-q7/

Model: synthetic QSA inputs at the Qwen4 geometry — 16 query heads over 2 kv heads of dim 256, 4096 cache positions per rotation of 16 cold caches (67108864 B each), selection width 2051 per query, served-window positions 32768.

Backend: image docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae, torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0 (importlib metadata matches the lock pin 3.8.0+git4774139f.rocm7.15.0a20260721), HIP 7.15.0, device AMD Radeon 8060S Graphics, gcnArchName gfx1151, cold Triton cache with 81 files after compile.

Command: `python tools/amd/q7_qsa_tile.py --out /cache/triton/out/q7-decision` through `tools/amd/run.sh` with HOME and TRITON_CACHE_DIR on the cache volume, per `tools/amd/Q7-WINDOW.md`.

| tile | compiled (1/256/512/2048) | shared max B | parity rel (worst) | deterministic |
|---|---|---|---|---|
| BLOCK_M 8 | yes / yes / yes / yes | 32768 | 0.0029 | yes |
| BLOCK_M 16 | yes / yes / yes / yes | 32768 | 0.0029 | yes |

Median microseconds per replay block by row shape (paired ABBA quartets, 10 replays each, HIP events; 4 quartets at rows 2048):

| rows | M8 | M16 | paired ratio median (IQR) |
|---|---|---|---|
| 1 (decode) | 55.9 to 56.8 | 56.5 to 57.3 | 1.0094 (1.0090 to 1.0127) |
| 256 | — | — | 1.0178 (1.0178 to 1.0179) |
| 512 | — | — | 1.0201 (1.0196 to 1.0208) |
| 2048 (prefill) | — | — | 0.9895 (0.9888 to 0.9901) |

The parity of both tiles against the fp64 reference stayed at or below 0.0029 at every row shape, both tiles were deterministic across two launches, and BLOCK_M 8 was bitwise equal to the vendored launcher. The paired median ratio at decode was 1.0094 and at prefill rows 2048 was 0.9895, both inside the pre-registered 2 percent band, so the frozen rule keeps the upstream tile. Rows 256 and 512 measured M16 about 1.8 to 2.1 percent faster; the frozen rule uses only decode and rows 2048 as decision inputs, and those middle rows are recorded as information. `tools/amd/smoke_qwen4_engine.py` reported zero timing figures by its own gate, and this record carries only the Q7 tool's own medians.

Verdict: PASS — both tiles eligible, the frozen tie rule keeps QSA_BLOCK_M 8; recorded per `tools/amd/Q7-WINDOW.md` with the decision record `db/records/decisions/familias-qwen4-q7-tile.md`.


# familias-qwen4-gate-memory: declared budget, preflight thresholds, peak and leak of the engine next to the resident neighbor
Date: 2026-12-08
Capture: db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-memory/
Command: the memory steps of tools/amd/gates_chain_qwen4.sh, as written in tools/amd/GATES-WINDOW.md
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image localhost/slotstream-amd@sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3

| case | value | unit | expected | observed | ok |
|---|---|---|---|---|---|
| preflight_mem_accept | 51375096 | kB | pass | pass | True |
| preflight_mem_refuse | 51375095 | kB | refuse(75) | refuse(75) | True |
| neighbor_accept | 39612 | MiB | pass | pass | True |
| neighbor_refuse | 39613 | MiB | refuse(75) | refuse(75) | True |
| guard_preflight_over_neighbor_limit | 39613 | MiB | pass | pass | True |
| checkpoint_gtt_pass | 63256 | MiB | pass | pass | True |
| checkpoint_gtt_cut | 63257 | MiB | cut(76) | cut(76) | True |
| checkpoint_floor_pass | 12582912 | kB | pass | pass | True |
| checkpoint_floor_cut | 12582911 | kB | cut(76) | cut(76) | True |

| process | declared peak | host drop | load host mark | load device peak | serve device peak | floor min free | GTT max (MiB) | GTT limit (MiB) |
|---|---|---|---|---|---|---|---|---|
| engine-quality | 37.00 GiB | 19.97 GiB | 16.32 GiB | 19.20 GiB | 21.65 GiB | 53.56 GiB | 59009 | 63256 |
| engine-tf | 37.00 GiB | 23.20 GiB | 16.32 GiB | 19.20 GiB | 21.13 GiB | 61.63 GiB | 57453 | 63256 |
| engine-free | 37.00 GiB | 23.20 GiB | 16.32 GiB | 19.20 GiB | 20.91 GiB | 61.46 GiB | 58015 | 63256 |

Leak over 177 samples of engine-quality: own growth 11 MiB (RSS 11, device 0), host MemAvailable drop 1421 MiB, host GTT growth 604 MiB, neighbor drift 1410 MiB of memory and 604 MiB of GTT, bound 2048 MiB.
INFO the 8 h soak stays a production requirement: this window covers the single quality engine process only.

Verdict: PASS — the preflight accepts and refuses at the byte, every process stays inside its declared phases, the floor and the running GTT limit, the neighbor stayed at baseline and the leak bound holds; nothing was timed

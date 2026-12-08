# Engine smoke host-window runbook

GPU-only procedure for the owner-opened window on the AMD host: the engine battery, the first real-artifact smoke of the Qwen4 serving loop at both Q7 tiles, the fp64 reference, the judge, and the records. Nothing here runs on the Mac. An operator holding only this file can run the five window steps and write the record and its log line.

## Preconditions

The owner has opened the window: no serving or H4 process of this project is running, and only one model process runs at a time.

`bash tools/amd/run.sh status` prints the health line.

The repository tree at the commit that closes this point is on the host, copied as a tar of the worktree as in the first window.

The real `qwen4-mixb-v1` artifact sits under `<models-dir>/<artifact-name>`, read-only.

MemAvailable is at least 52,608,098,304 B and the neighbor GTT used is at or under 39,612 MiB (35,074 baseline plus 4,538 slack). Below either limit the guard refuses with exit 75, and a cut during a run exits 76. `python tools/amd/smoke_qwen4_engine.py plan` prints these numbers and the declared budget (peak 39,723,196,416 B) without torch or the artifact.

## Image

`podman build -f tools/amd/Containerfile -t slotstream-amd:local .` builds the project image on the base pinned in `tools/amd/Q7-WINDOW.md`. The engine refuses with exit 2 unless torch and triton inside the container equal the pins of `requirements-amd.lock`, the runtime is HIP and the device is gfx1151.

## Volumes, HOME and the Triton cache

On the host:

`mkdir -p <window-dir>/smoke/home <window-dir>/smoke/triton-cache <window-dir>/smoke/out <window-dir>/smoke/arrays`

`tools/amd/run.sh` mounts `SLOTSTREAM_TRITON_CACHE` at `/cache/triton`. Every command below therefore runs as `env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 ...`, which puts both HOME and TRITON_CACHE_DIR on the volume. The engine refuses with exit 2 when either is not an existing writable directory. `<cap-id>` is `<YYYYMMDDTHHMMSS>-familias-qwen4-engine-smoke`, and the outputs of the five steps go under `/cache/triton/out/<cap-id>` with the arrays in `/cache/triton/arrays`.

## Step 1, kernel battery

Run `tests/t0/families/test_qwen4_kernels_gpu.py` the way `tools/amd/Q7-WINDOW.md` does, without `SLOTSTREAM_QWEN4_ARTIFACT`: its real-artifact test reads attributes that `ResidentAffine` does not define, and this point's own smoke is what exercises the real artifact. Skip this step when a passing Q7 battery record exists. When it is skipped there is no `battery.log`.

## Step 2, engine battery

Run, with pipefail, capturing the output on the host:

`set -o pipefail; SLOTSTREAM_TRITON_CACHE=<window-dir>/smoke SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python -m pytest -q -rA tests/t0/families/test_qwen4_engine_gpu.py 2>&1 | tee <window-dir>/smoke/engine-battery.log`

Any failure stops the window with a FAIL record, with exactly one exemption. It covers only the end-to-end tiny-fixture tests named `test_engine_tiny_*`, and only when the failing frame of the traceback is inside `third_party/vendor/`: a compile or shape error of a vendored kernel at the tiny geometry (head dim 128, two indexer heads of 64). That failure is recorded as INFO and the real smoke proceeds, because the real geometry passed step 1.

The exemption never covers `test_causal_conv_silu_qwen4`, `test_gdn_gates_qwen4`, `test_ple_gated_qwen4` or `test_engine_reads_q7_constant`: the three real-size unit tests and the refusal with `QSA_BLOCK_M` unset always bind. If `test_engine_consumes_qwen4_ops` falls under the vendored-frame rule it is recorded as INFO, and the binding backup is the `--spy-ops` count of step 3: `judge` requires every consumed `qwen4_ops` name to have a count of at least 1.

## Step 3, engine smoke

Tile 8 runs first and carries the one hash verification of the window:

`SLOTSTREAM_TRITON_CACHE=<window-dir>/smoke SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python tools/amd/smoke_qwen4_engine.py engine --artifact /models/<artifact-name> --out /cache/triton/out/<cap-id> --arrays /cache/triton/arrays --backend torch --block-m 8 --spy-ops`

Then tile 16, which skips the hash check and teaches its third phase from the tile 8 result:

`SLOTSTREAM_TRITON_CACHE=<window-dir>/smoke SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python tools/amd/smoke_qwen4_engine.py engine --artifact /models/<artifact-name> --out /cache/triton/out/<cap-id> --arrays /cache/triton/arrays --backend torch --block-m 16 --no-verify --teacher-from /cache/triton/out/<cap-id>/engine-m8.json`

If tile 8 ended with exit 3 there is no ok file to teach from: run tile 16 without `--teacher-from`. Exit 3 is recorded and the other tile still runs. Each call writes `<cap-id>/env.json` and refuses with exit 2 if its own `engine-m<N>.json` already exists, or if a `<cap-id>/env.json` with different content is already in the output directory, so a capture never mixes two environments. The explicit tiles decide nothing: `QSA_BLOCK_M` stays None.

## Step 4, reference

The fp64 reference runs on the CPU with torch blocked, in its own container run, and does not verify the hashes again:

`SLOTSTREAM_TRITON_CACHE=<window-dir>/smoke SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python tools/amd/smoke_qwen4_engine.py reference --artifact /models/<artifact-name> --out /cache/triton/out/<cap-id> --arrays /cache/triton/arrays --no-verify`

It finds the tiles by their `engine-m<N>.json` names and refuses with exit 2 when either Q7 tile has no file. It runs one teacher-forced forward over the prompt plus the first ok tile's greedy tokens, and a second forward only when another ok tile's greedy sequence differs.

## Step 5, judge

`SLOTSTREAM_TRITON_CACHE=<window-dir>/smoke SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python tools/amd/smoke_qwen4_engine.py judge --out /cache/triton/out/<cap-id> --arrays /cache/triton/arrays`

The judge reads the tile files and arrays and writes `<cap-id>/smoke-summary.json` and `<cap-id>/verdict.json`. Every tile is judged over the same full denominator of 8 positions, so one legitimate bf16 tie costs 7 of 8 and still passes. The binding bars are finite outputs, the first greedy token equal to the teacher-forced argmax, teacher-forced and greedy top-1 agreement with the fp64 reference of at least 0.85, the same bar for tile 16 teacher-forced over the first tile's sequence, the ledger and pool invariants, and the `--spy-ops` counts. Per-layer relative error, routing agreement and the greedy text are INFO only.

## Exit codes

- 0: ok, or PASS for the judge.
- 1: FAIL, or an unexpected error (the tile file names the exception class only).
- 2: an input or environment refusal.
- 3: a tile compile or launch failure, recorded as `tile_error`. A `tile_error` tile does not fail the verdict by itself; the verdict is PASS when at least one tile is ok and every ok tile passes.
- 75: the memory or neighbor GTT guard refused. Wait and retry.
- 76: the guard cut a run in flight. A `<cap-id>/verdict.json` with that code is written.

## Retries

Empty `<window-dir>/smoke/out/<cap-id>` and `<window-dir>/smoke/arrays`, never the directories themselves, then run the failed step again. A retry that skips the hash check keeps `--no-verify` only if the first call of the window already verified.

## Capture

Copy `<cap-id>/env.json`, `<cap-id>/engine-m8.json`, `<cap-id>/engine-m16.json`, `<cap-id>/reference.json`, `<cap-id>/smoke-summary.json` and `<cap-id>/verdict.json` from the output directory to `db/sources/runs/2026/12/<cap-id>/` on the Mac. Also copy `engine-battery.log`, and copy `battery.log` only when step 1 ran. Arrays are never copied.

`.gitignore` ignores every capture directory with `db/sources/runs/*/*/*/`, so the capture stays untracked until a line is added. In the commit after the window, add the line `!db/sources/runs/2026/12/<cap-id>/` next to the other exceptions, and check that `git status` lists the capture as untracked and that `git check-ignore db/sources/runs/2026/12/<cap-id>/` prints nothing.

Run `python tools/evidence_scrub.py --check` and `python tools/private_terms_check.py --paths db/sources/runs/2026/12/<cap-id>` on the capture. None of the files carries a host name, a user name or an absolute path.

## Records produced

The measurement record comes from the tool, in the template of `db/DB.md`:

`python tools/amd/smoke_qwen4_engine.py record --capture db/sources/runs/2026/12/<cap-id> --cap-rel db/sources/runs/2026/12/<cap-id> --date <YYYY-MM-DD> --image-digest <digest> > db/records/measurements/familias-qwen4-engine-smoke.md`

The log line comes from the same tool and is appended to `db/log.md`:

`python tools/amd/smoke_qwen4_engine.py record --capture db/sources/runs/2026/12/<cap-id> --cap-rel db/sources/runs/2026/12/<cap-id> --date <YYYY-MM-DD> --log-line`

Then `python tools/db_check.py db/records/measurements/familias-qwen4-engine-smoke.md` must exit 0.

## Gate

No throughput, latency, first-token or GB/s figure may be taken or recorded by this window. `QSA_BLOCK_M` stays None, and the two explicit tiles decide nothing about Q7: that decision stays with `tools/amd/Q7-WINDOW.md`.

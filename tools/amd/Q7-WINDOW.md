# Q7 host-window runbook

GPU-only procedure for the owner-opened window on the AMD host: the parity battery
first, then the QSA tile timing, then the records. Nothing here runs on the Mac.
An operator holding only this file can run the battery and the timing tool,
decide the tile and write both records.

## Preconditions

- The owner has opened the window: no serving or H4 process of this project is
  running, and only one model process runs at a time.
- `bash tools/amd/run.sh status` prints the health line.
- The repository tree at the commit that closes this point is on the host, copied
  as a tar of the worktree as in the first window.
- The real `qwen4-mixb-v1` artifact sits under `<models-dir>/<artifact-name>`,
  read-only.

## Image

`podman build -f tools/amd/Containerfile -t slotstream-amd:local .` builds the
project image on the base pinned by digest
`sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae`.
The tool refuses (exit 2) unless torch and triton inside the container equal the
pins of `requirements-amd.lock` and the device key is gfx1151.

## Volumes, HOME and the Triton cache

On the host:

`mkdir -p <window-dir>/q7-battery/home <window-dir>/q7-battery/triton-cache <window-dir>/q7/home <window-dir>/q7/triton-cache <window-dir>/q7/out`

`tools/amd/run.sh` mounts `SLOTSTREAM_TRITON_CACHE` at `/cache/triton`. Every command below
therefore runs as
`env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 ...`,
which puts both HOME and TRITON_CACHE_DIR on the volume instead of the tmpfs
`/cache`. Without this, Triton compiles into the tmpfs and the mounted cache stays
unused. The Q7 cache must start empty, so that the first compile of each tile is a
real compile.

## Retries

The Q7 tool refuses a warm cache and a non-empty `--out`, and it needs the cache
directory itself to exist and stay writable. If a step aborts mid-window, delete the
contents of the cache, not the directory:
`rm -rf <window-dir>/q7/triton-cache/* <window-dir>/q7/out/<cap-id>`, so the compile
phase starts cold and the outputs start empty while
`<window-dir>/q7/triton-cache` is still there for the tool to find; the battery cache
only needs clearing when a kernel under test changed.

## Battery first

Run:

`SLOTSTREAM_TRITON_CACHE=<window-dir>/q7-battery SLOTSTREAM_MODELS=<models-dir> bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 SLOTSTREAM_QWEN4_ARTIFACT=/models/<artifact-name> /opt/venv/bin/python -m pytest -q -rA tests/t0/families/test_qwen4_kernels_gpu.py > <window-dir>/q7-battery/battery.log 2>&1`

The operator's shell captures the battery output into `battery.log` on the host,
which the capture step then copies.

Optionally add `SLOTSTREAM_Q4_BIG_TABLE=1` when MemAvailable leaves 8.6 GB of room
above the 12 GiB floor.

The pass rule is 0 failed. A failure is classified before anything else runs:

- a test defect (the test is wrong, the kernel is right) is fixed on the Mac and
  re-run in the same window;
- a kernel failure stops the window with a FAIL measurement, and no Q7 timing runs.

A tile that fails to compile in the battery does not stop Q7: the tool records it
and the other tile can still be chosen.

If the battery stops on a kernel failure, write
`<window-dir>/q7/out/<cap-id>/verdict.json` with
`{"rc": 1, "decision": "BATTERY_FAIL"}` so the capture keeps the anchor
`db_check` requires, and stop without timing.

## Q7 timing

Run:

`SLOTSTREAM_TRITON_CACHE=<window-dir>/q7 bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python tools/amd/q7_qsa_tile.py --out /cache/triton/out/<cap-id>`

It uses the defaults: row shapes 1, 256, 512 and 2048 at the 32,768-position
serving window; a rotation of 16 cold KV caches (67,108,864 B each, 1 GiB total,
so each replay reads cache lines last touched 15 calls earlier); 8 paired ABBA
quartets of 10 graph replays per row shape (4 quartets at rows 2048); HIP events
through `torch.cuda.Event` around every replay; and 3 brief stabilization replays
per variant before the first timed rep, with no sustained pre-warm, because the
H1.3 record measured that a long pre-warm throttles the APU and makes timing
worse.

The tool compiles and times BLOCK_M 8 (the vendored rule,
`next_power_of_2(16 // 2)`) and BLOCK_M 16 (the record's `max(16, ...)` fallback),
both through `qsa_tile.qsa_attention`. It also checks that M = 8 equals the
vendored launcher bit for bit.

## Exit codes

- 0: a tile was decided.
- 1: no tile was eligible (`Q7_REOPEN`).
- 2: environment or tool refusal: not HIP or not gfx1151, versions off the lock, a
  cache that is not cold or not set, `--out` not empty, or launcher drift.
- 75: the neighbor guard refused. Wait and retry.

## Capture

Copy `<window-dir>/q7/out/<cap-id>/` (`<cap-id>/env.json`,
`<cap-id>/q7-summary.json`, `<cap-id>/verdict.json`) and
`<window-dir>/q7-battery/battery.log` to the Mac at
`db/sources/runs/2026/12/<cap-id>/`, with `<cap-id>` =
`<YYYYMMDDTHHMMSS>-familias-qwen4-q7`. `<cap-id>/verdict.json` holds `rc`, so
`tools/db_check.py` accepts the capture. None of these files carries a host name,
a user name or an absolute path.

## Records produced

- Measurement `db/records/measurements/familias-qwen4-q7-qsa-tile.md`, in the
  template of `db/DB.md`: Date; Model (synthetic QSA inputs at the Qwen4 geometry,
  16 query heads over 2 KV heads of 256); Backend (image digest, torch, triton,
  HIP, `gcnArchName`); a `Capture:` line naming the capture directory; Command; one
  table of compile result, shared bytes, parity and median microseconds per call by
  tile and row shape, plus the paired-ratio medians with their interquartile range;
  exactly one `Verdict:` line.
- Decision `db/records/decisions/familias-qwen4-q7-tile.md`:
  - `Decision: QSA_BLOCK_M_8`, `QSA_BLOCK_M_16` or `Q7_REOPEN`.
  - Evidence: the measurement record, `tools/amd/q7_qsa_tile.py`,
    `slotstream_spark/kernels/qsa_tile.py` and
    `db/records/decisions/familias-qwen4-spec.md`.
  - Reversal: re-run the tool after any change of the image digest, the torch,
    triton or HIP version, `slotstream_spark/kernels/qsa_tile.py`, or the vendored
    config selection. A ratio that crosses the 2% band reverses the decision.
- Both files must pass `python tools/db_check.py <file>`.
- In the same commit, `QSA_BLOCK_M` in `slotstream_spark/kernels/qwen4_ops.py` is
  set to the decided value, and the pin of
  `tests/t0/families/test_qwen4_kernel_pins.py` flips from None to that value.

## Decision rule

1. A tile is eligible only when, for all four row shapes, it compiled, its shared
   memory is at most 65,536 B, its parity against the fp64 reference is at most
   2e-2, and it is deterministic.
2. No eligible tile: `Q7_REOPEN`, and no Qwen4 throughput figure may be taken.
3. One eligible tile: that tile.
4. Two eligible tiles: let r1 be the median paired ratio t(M16) / t(M8) at decode
   (rows 1). If r1 >= 1.02, keep 8. If r1 <= 0.98, keep 16. Otherwise apply the
   same test at rows 2048. If that is also inside the band, keep 8 (no padded
   rows, the upstream tile).

## Gate

No Qwen4 throughput figure may be taken or recorded before the battery passes and
the decision commit exists: no decode `t_model`, no TTFT, no GB/s of any Qwen4
kernel.

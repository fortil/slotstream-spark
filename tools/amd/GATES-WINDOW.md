# Qwen4 gates host-window runbook

GPU and CPU procedure for the owner-opened window on the AMD host: the three gates that the Qwen4 spec requires before production, run on the real `qwen4-mixb-v1` artifact next to the resident neighbor. Nothing here runs on the Mac. An operator holding only this file can run both windows and write the three records and their log lines.

## Scope

The decision `db/records/decisions/familias-qwen4-gates-scope.md` says what this window proves: the packed engine, served by `slotstream_spark/runtime/qwen4_engine.py` with the torch backend at the decided `QSA_BLOCK_M` 8, passes three gates under DM12. It is not production. Routing, the table ladder, decode with every expert resident, the streamed regime, TTFT and the 8 h duration of the soak stay outside this point.

The three pre-registered criteria are module constants with no command-line override:

- Quality, `tools/amd/gate_quality_qwen4.py`: the engine perplexity divided by the bf16 oracle perplexity is within 0.02 of 1 on the 145 WikiText-2 windows of 2048 tokens, every one of those windows is within 0.02, and the ratio is within 0.01 on the 32 code windows (Python and JSON). The source is `slotstream_spark/config/numeric_contract.toml` `[perplexity]` and the spec rows of `db/records/decisions/familias-qwen4-spec.md`. The +0.01 target on WikiText-2 is reported as INFO.
- Tool-calling, `tools/amd/gate_toolcall_qwen4.py`: at efforts `high` and `off`, the teacher-forced argmax agreement with the oracle over the call-block positions is at least 0.95 with no function-name or argument-value divergence, and the free-run calls of the engine equal the oracle's on all 21 prompts under the comparator of `tools/amd/toolcall_step37.py`. Generation is capped at 1024 tokens.
- Memory and coexistence, `tools/amd/gate_memory_qwen4.py`: the preflight accepts and refuses at the byte, every process stays inside its declared phases, the floor and the running GTT limit, the neighbor stays at baseline, and the own growth over the quality run stays within 2,048 MiB.

No figure written here or in the records is a claim. Nothing in this window is timed.

## Preconditions

The owner has opened the window: no serving process of this project is running, and only one model process runs at a time.

`bash tools/amd/run.sh status` prints the health line.

The repository tree at the commit that closes this point is on the host, copied as a tar of the worktree.

The real `qwen4-mixb-v1` artifact sits under `<models-dir>/<artifact-name>` and the pinned bf16 checkpoint under `<models-dir>/<checkpoint-name>`, both read-only.

The WikiText-2 test rows sit under `<window-dir>/wikitext`: test_rows.json and test_rows.sha256, pinned at sha256 `5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c`. `tools/amd/gate_quality_qwen4.py corpus` refuses any other file.

The neighbor GTT used is at or under 39,612 MiB (35,074 baseline plus 4,538 slack). The tools check this themselves before any weight is read and refuse with exit 75. The shipped engine guard alone would accept a neighbor up to its own, larger limit, so this check is not delegated to it.

## Image

`podman build -f tools/amd/Containerfile -t slotstream-amd:local .` builds the project image. The engine refuses with exit 2 unless torch and triton inside the container equal the pins of `requirements-amd.lock`, the runtime is HIP and the device is gfx1151. The image ships transformers 5.15.0; the oracle needs 5.26.0, which the chain installs as a separate directory (step `oracle-deps`).

## Volumes

On the host:

`mkdir -p <window-dir>/home <window-dir>/triton-cache <window-dir>/gates <cap-root>`

The chain does this too. `tools/amd/run.sh` mounts the window directory at `/cache/triton` and the models directory at `/models`, so every tool writes under `/cache/triton/gates`. `<cap-root>` stays on the host and receives the logs, rc.txt and END under `<cap-root>/chain` and the three captures.

## Steps

`tools/amd/gates_chain_qwen4.sh` runs the fourteen steps in a fixed order, one `tools/amd/run.sh` container each, as `env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work ... /opt/venv/bin/python`. `bash tools/amd/gates_chain_qwen4.sh --dry-run <tree> <models-dir> <artifact-name> <checkpoint-name> <window-dir> <cap-root>` prints the plan and creates nothing.

Before any engine step, `python tools/amd/gate_memory_qwen4.py plan` prints the numbers below without torch or the artifact. Every engine step runs at a pool of 255 records and sub-blocks of 1024 tokens. The declared peak is 39,723,196,416 B (the load phase). The guard needs MemAvailable of at least 52,608,098,304 B (the 12 GiB floor plus the peak). The neighbor GTT must be at most 39,612 MiB at preflight. The running GTT limit is 63,256 MiB: the 39,612 ceiling plus the gate's own device footprint of 23,644 MiB at sub-blocks of 1024 tokens. The shipped `engine_guard` limit of 60,220 MiB is not the gate's and is never used by it. A cut during a run exits 76.

### battery-gpu

Purpose: the torch path of the three engine subcommands on the tiny fixture, the phase peaks above zero, and the `UMA-PROBE` line, which shows how the driver accounts a 1 GiB device allocation. Command: `/opt/venv/bin/python -m pytest -q -rA tests/t0/families/test_qwen4_gates_gpu.py`. Budget: the tiny artifact, a 4 GiB guard. The `UMA-PROBE` line must be in `<cap-root>/memory/battery-gpu.stdout.txt`.

### oracle-deps

Purpose: install the oracle's extra package as a directory, with the image's own pip: `/opt/venv/bin/python -m pip install --target /cache/triton/oracle-pydeps transformers==5.26.0`, with its full dependency closure (the image's huggingface_hub import chain needs httpx, which no no-deps or downgrade variant provides). The step needs network. When `<window-dir>/oracle-pydeps` is not empty the chain records `oracle-deps rc=0 present` and starts no container. Nothing enters the Mac or the serving locks.

### battery-oracle

Purpose: the container tests of the oracle tool, run with `QWEN4_ORACLE_E2E=1`, `PYTHONPATH=/work:/cache/triton/oracle-pydeps` and the two offline variables `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Command: `/opt/venv/bin/python -m pytest -q -rA tests/t0/families/test_qwen4_oracle_bf16.py`. They prove the layer-streamed scorer equal to a full forward on the tiny checkpoint and the generator equal to the full-forward argmax. It fails loudly first, so the chain aborts before any heavy step.

### corpus

Purpose: build the quality sequences. Command: `python tools/amd/gate_quality_qwen4.py corpus --wikitext-dir /cache/triton/wikitext --code-root /opt/venv/lib/python3.13/site-packages --out /cache/triton/gates/seq/quality.json`. It writes 145 WikiText-2 windows and 32 code windows of 2048 tokens, and corpus-meta.json beside the file with both corpora's hashes and the Python and JSON file, character and token counts. It refuses with exit 2 when a kind has no file or supplies under a quarter of the code tokens. No model runs.

### prompts

Purpose: render the 21 official-template calls at both efforts. Command: `python tools/amd/gate_toolcall_qwen4.py prompts --out-tf /cache/triton/gates/seq/tf.json --out-free /cache/triton/gates/seq/free.json`. It writes 42 teacher-forced sequences with their block ranges and 42 free-run prompts with the stop ids, and refuses if the rebuilt call body differs from the encoder's. No model runs.

### oracle-score

Purpose: the bf16 oracle's per-position NLL and argmax over both sequences files in one layer sweep. Command: `python tools/amd/oracle_bf16_qwen4.py score --checkpoint /models/<checkpoint-name> --sequences /cache/triton/gates/seq/quality.json /cache/triton/gates/seq/tf.json --out /cache/triton/gates/oracle --device cuda`. `python tools/amd/oracle_bf16_qwen4.py plan --checkpoint /models/<checkpoint-name> --sequences /cache/triton/gates/seq/quality.json /cache/triton/gates/seq/tf.json` prints the declared `need_bytes` of this step, with the host hidden store and the device bytes apart, and the guard minimum. The guard is the same neighbor guard. It exits 2 when a `score-*` directory of either file already exists.

### engine-quality

Purpose: the engine's NLL over the 177 windows, scored in sub-blocks. Command: `python tools/amd/gate_quality_qwen4.py engine --artifact /models/<artifact-name> --out /cache/triton/gates/quality --backend torch --sequences /cache/triton/gates/seq/quality.json`. It verifies the artifact hashes, takes the load-phase mark, one host sample per sequence and the serve-phase device peak, and writes engine-quality.json and env.json. This one process is also the leak run of the memory gate.

### engine-tf

Purpose: the engine's argmax over each call block, teacher-forced. Command: `python tools/amd/gate_toolcall_qwen4.py engine-tf --artifact /models/<artifact-name> --out /cache/triton/gates/tf --backend torch --no-verify --sequences /cache/triton/gates/seq/tf.json`. Same budget and guard as the other engine steps.

### engine-free

Purpose: the engine's free-run greedy generation, capped at 1024 new tokens. Command: `python tools/amd/gate_toolcall_qwen4.py engine-free --artifact /models/<artifact-name> --out /cache/triton/gates/free --backend torch --no-verify --prompts /cache/triton/gates/seq/free.json`. Same budget and guard as the other engine steps.

### oracle-generate

Purpose: the oracle's free-run generation on the CPU, from the read-only mapped checkpoint, with per-prompt resume. Command: `python tools/amd/oracle_bf16_qwen4.py generate --checkpoint /models/<checkpoint-name> --prompts /cache/triton/gates/seq/free.json --out /cache/triton/gates/oracle-gen --threads 4`. The anonymous budget is 6 GiB and the guard needs MemAvailable of at least 19,327,352,832 B (the floor plus 6 GiB). The mapped bytes that `plan` prints are reclaimable page cache and an advisory only. This is the slow step of window B. A second run skips the prompts already done.

### judge-quality

Purpose: judge the engine against the oracle. Command: `python tools/amd/gate_quality_qwen4.py judge --sequences /cache/triton/gates/seq/quality.json --engine /cache/triton/gates/quality/engine-quality.json --oracle /cache/triton/gates/oracle --out /cache/triton/gates/judge-quality`. No model runs. Exit 0 PASS or 1 FAIL, with the failing check named in `first_failure`.

### judge-toolcall

Purpose: judge both halves at both efforts. Command: `python tools/amd/gate_toolcall_qwen4.py judge --tf /cache/triton/gates/seq/tf.json --free /cache/triton/gates/seq/free.json --engine-tf /cache/triton/gates/tf/engine-tf.json --engine-free /cache/triton/gates/free/engine-free.json --oracle-score /cache/triton/gates/oracle --oracle-gen /cache/triton/gates/oracle-gen --out /cache/triton/gates/judge-toolcall`. No model runs. It refuses with exit 2 when a sequence, an effort or a generation is missing.

### threshold

Purpose: the nine accept and refuse cases of the guards at the byte, on real guard objects over fake meminfo and drm files. Command: `python tools/amd/gate_memory_qwen4.py threshold --out /cache/triton/gates/threshold`. The accept value is 51,375,096 kB and the refuse value 51,375,095 kB, the neighbor accepts 39,612 MiB and refuses 39,613 MiB, and the checkpoint passes at 63,256 MiB and cuts at 63,257 MiB. No model runs, and the chain only accepts exit 0 here.

### judge-memory

Purpose: the memory and coexistence verdict over the three engine processes, by phase and by simultaneous host readings, with the leak bound of 2,048 MiB over the quality run. Command: `python tools/amd/gate_memory_qwen4.py judge --threshold /cache/triton/gates/threshold/threshold.json --engine /cache/triton/gates/quality/engine-quality.json --engine /cache/triton/gates/tf/engine-tf.json --engine /cache/triton/gates/free/engine-free.json --leak-from /cache/triton/gates/quality/engine-quality.json --out /cache/triton/gates/judge-memory`. No model runs. It refuses with exit 2 when a process started over a neighbor above 39,612 MiB, or when the neighbor moved more than 2,048 MiB during the leak run: neither is a verdict on the engine.

## Two-window split

Window A is the GPU-heavy half: `bash tools/amd/gates_chain_qwen4.sh --until engine-free <tree> <models-dir> <artifact-name> <checkpoint-name> <window-dir> <cap-root>`. It ends with `status=partial until=engine-free` in `<cap-root>/chain/END`.

Window B is the CPU generation and the judges: `bash tools/amd/gates_chain_qwen4.sh --from oracle-generate <tree> <models-dir> <artifact-name> <checkpoint-name> <window-dir> <cap-root>`. It resumes in the same window and capture directories. One long window may run all fourteen steps with no flag.

## Exit codes

The tools use 0 ok or PASS, 1 FAIL or an unexpected error, 2 an input, stack or environment refusal, 75 the memory guard refused, and 76 the guard cut a run in flight (a verdict.json with that code is written). The chain itself exits 3 only when the capture assembly finds a file missing, and the runbook's Exit codes section must stay in sync with that behavior.

The chain exits 2 when it refuses before any container. Otherwise it exits 0 when the three verdicts are PASS, 1 when any is FAIL, or the code of the step that aborted. The judges may end with 0 or 1; every other step must end with 0. `<cap-root>/chain/rc.txt` holds one line `<step> rc=<n>` per executed step. `<cap-root>/chain/END` reads `status=complete quality=<V> toolcall=<V> memory=<V>`, `status=partial until=<step>` or `status=aborted step=<step> rc=<n>`.

## Retries

On exit 75, wait for the neighbor and run again with `--from <step>`. On 76 or any other abort, empty only the failed step's output directory under `<window-dir>/gates`, then run again with `--from <step>`. Never empty the directories themselves. A judge-memory exit 2 names a window phase problem (non-baseline or non-stationary host): do not empty and repeat inside the same phase. Wait until the host returns to the baseline window the plan declares, verify with a `plan` call, and only then run `--from judge-memory` again.

## Capture

When `<cap-root>/chain/END` reads `status=complete`, `<cap-root>` holds three capture directories named `<stamp>-familias-qwen4-gate-quality`, `<stamp>-familias-qwen4-gate-toolcall` and `<stamp>-familias-qwen4-gate-memory`. Each holds a verdict.json, the chain's rc.txt and END, and its own result files and step logs. Sequences files and score arrays are never copied.

Copy the three directories to `db/sources/runs/<YYYY>/<MM>/` on the Mac. `.gitignore` ignores every capture directory with `db/sources/runs/*/*/*/`, so in the commit after the window add three lines `!db/sources/runs/<YYYY>/<MM>/<cap-id>/` next to the other exceptions.

Run `python tools/evidence_scrub.py --check <capture-dir>` and `python tools/private_terms_check.py --paths <capture-dir>` on each capture. None of the files carries a host name, a user name or an absolute path.

## Records produced

Each record comes from its tool, in the template of `db/DB.md`, rendered only from the capture:

`python tools/amd/gate_quality_qwen4.py record --capture db/sources/runs/<YYYY>/<MM>/<cap-id> --cap-rel db/sources/runs/<YYYY>/<MM>/<cap-id> --date <YYYY-MM-DD> --image-digest <digest> > db/records/measurements/familias-qwen4-gate-quality.md`

`python tools/amd/gate_toolcall_qwen4.py record --capture db/sources/runs/<YYYY>/<MM>/<cap-id> --cap-rel db/sources/runs/<YYYY>/<MM>/<cap-id> --date <YYYY-MM-DD> --image-digest <digest> > db/records/measurements/familias-qwen4-gate-toolcall.md`

`python tools/amd/gate_memory_qwen4.py record --capture db/sources/runs/<YYYY>/<MM>/<cap-id> --cap-rel db/sources/runs/<YYYY>/<MM>/<cap-id> --date <YYYY-MM-DD> --image-digest <digest> > db/records/measurements/familias-qwen4-gate-memory.md`

The log lines come from the same tools with `--log-line` and are appended to `db/log.md`, one per gate. Then `python tools/db_check.py` over the three records must exit 0. The verdicts are written as measured: a FAIL keeps the point open and goes to the owner under the spec's reversal clause.

## Timing rule

No throughput, latency, first-token or GB/s figure may be taken or recorded by this window. The chain writes no time field, and the tools write none.

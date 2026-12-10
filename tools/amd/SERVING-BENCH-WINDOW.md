# Qwen4 serving bench host-window runbook

GPU procedure for the owner-opened window on the AMD host: the first throughput and latency measurement of the real `qwen4-mixb-v1` artifact, with the expert pool unlocked to all 10,240 records (25 chunks) in the full profile and to 14 chunks (5,880 records) in the streamed profile, next to the resident neighbor. The tool is `tools/amd/bench_qwen4.py`; the chain is `tools/amd/bench_chain_qwen4.sh`. An operator holding only this file can run the window and write the measurement record.

## Scope

What this window proves: the unlocked pool serves the real artifact under the guard, decode throughput and TTFT are measured with frozen prompts and repetitions, the full and streamed profiles generate identical greedy tokens, and the decode numerics at the certified tool-calling configuration still match the tool-calling gate's recorded generation. The three numbers that become claims are the warm decode median of the full profile, the cold 8K TTFT, and the zero-eviction full-pool residency.

Nothing here tunes anything: every bar, prompt, repetition count and decode length is a module constant of `tools/amd/bench_qwen4.py` with no command-line override.

## Preconditions

The owner has opened the window: no serving or other heavy process of this project runs, one model process runs at a time, and no HTTP server runs in this window.

`bash tools/amd/run.sh status` prints the health line with `gtt_used_mib <= 39612` and `mem_avail_mib >= 64421` (for the full 25-chunk steps; `>= 53794` for streamed-only).

The repository tree at the commit that closes this point is on the host, copied as a tar of the worktree, and the image is the one of `tools/amd/GATES-WINDOW.md`. The real `qwen4-mixb-v1` artifact sits under `<models-dir>/<artifact-name>` read-only. The WikiText-2 test rows sit under `<window-dir>/wikitext` (test_rows.json and test_rows.sha256, pinned at sha256 `5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c`).

The budgets, computed before any host run by `python tools/amd/bench_qwen4.py plan`: the streamed profile declares a peak of 43,521,227,288 B (40.53 GiB, the serve phase) and needs MemAvailable of at least 56,406,129,176 B; the full profile declares 54,664,968,728 B (50.91 GiB) and needs 67,549,870,616 B. The neighbor GTT must be at most 39,612 MiB (35,074 baseline plus 4,538 slack) at preflight; the tools check this themselves before any weight is read and refuse with exit 75. The running GTT limits are 76,967 MiB streamed and 87,594 MiB full, each the neighbor ceiling plus the profile's own device footprint plus slack. The physical GTT bank is the whole UMA RAM (130,479,112 kB, 124.45 GiB, read from the host on 2026-12-09); the 79,300 MiB figure of the Step-era coexistence notes was a policy ceiling for a different engine and is retired here; the gates' 63,256 MiB was a working limit for the gate footprint and is not a rule for this window.

## Volumes

On the host:

`mkdir -p <window-dir>/home <window-dir>/triton-cache <window-dir>/bench <cap-root>`

The chain does this too. `tools/amd/run.sh` mounts `<window-dir>` at `/cache/triton` and `<models-dir>` at `/models:ro`, and sets `echo 1000 > /proc/self/oom_score_adj` before every container command. `<cap-root>` stays on the host and receives the logs, `rc.txt`, `END` and the capture.

## Steps

`tools/amd/bench_chain_qwen4.sh` runs the eight steps in a fixed order, one `tools/amd/run.sh` container each, as `env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python`. `bash tools/amd/bench_chain_qwen4.sh --dry-run <tree> <models-dir> <artifact-name> <window-dir> <cap-root>` prints the plan and creates nothing.

### battery-gpu

Purpose: the torch path of the bench on the tiny artifact, before any real-artifact run: full, streamed and bounded pools match bit-for-bit, `decode` and `ttft` run on `--backend torch`, and the device phase peaks and timing fields populate. Command: `/opt/venv/bin/python -m pytest -q -rA tests/t0/families/test_qwen4_serving_gpu.py`. Aborts the chain on failure.

### prompts

Purpose: build and hash the frozen prompt payloads. Command: `python tools/amd/bench_qwen4.py prompts --wikitext-dir /cache/triton/wikitext --code-file /work/slotstream_spark/model/families/qwen4.py --out-decode /cache/triton/bench/seq/decode.json --out-ttft /cache/triton/bench/seq/ttft.json`. It writes prompts-meta.json beside decode.json with the hashes, token counts, the prompt labels and the effort pin (`tool-high` carries `toolcall_effort == "high"`, validated through the serving config). No model runs.

### threshold

Purpose: the 18 guard cases (9 per profile) at the byte and the MiB, on real guard objects over temporary `meminfo` and `drm` trees. Command: `python tools/amd/bench_qwen4.py threshold --out /cache/triton/bench/threshold`. The chain only accepts exit 0. No model runs.

### decode-streamed

Purpose: the streamed profile, first among the real-artifact steps so its 5,880-record misses are served from NVMe and not from a page cache warmed by earlier steps. Command: `python tools/amd/bench_qwen4.py decode --profile streamed --artifact /models/<artifact-name> --prompts /cache/triton/bench/seq/decode.json --out /cache/triton/bench/decode-streamed --backend torch --no-verify`. The `--no-verify` flag keeps the artifact hash check from reading the 24.38 GiB `experts.bin` (and the other payloads) through the page cache before decoding. It exercises LRU eviction from NVMe on `prose-512`, `code-512` and `tool-high` for 128 new tokens each (1 cold + 5 warm). It is one half of the cross-profile pool-invariance pair. The single artifact hash verification of the window runs in decode-full, right after.

### decode-full

Purpose: the full 25-chunk pool. Command: `python tools/amd/bench_qwen4.py decode --profile full --artifact /models/<artifact-name> --prompts /cache/triton/bench/seq/decode.json --out /cache/triton/bench/decode-full --backend torch`. Fresh container, empty 10,240-record pool; unlocks every record of `experts.bin`; measures cold and 5 warm repetitions of the three decode prompts. It carries the single artifact hash verification of the window (decode-streamed ran with `--no-verify` so its misses came from NVMe), so a retried or tampered artifact fails here, before the remaining steps. `preflight_gtt_mib` over 39,612 MiB refuses with exit 75 before any weight is read.

### ttft-2048-full

Purpose: 2,048-token TTFT of the full profile. Command: `python tools/amd/bench_qwen4.py ttft --profile full --prompt-id ttft-2048 --artifact /models/<artifact-name> --prompts /cache/triton/bench/seq/ttft.json --out /cache/triton/bench/ttft-2048-full --backend torch --no-verify`. Fresh container, empty pool, cold rep 0 and 5 warm reps, prefill-to-first-token only.

### ttft-8192-full

Purpose: 8,192-token TTFT of the full profile, the cold number the spec targets at 60.0 s. Command: `python tools/amd/bench_qwen4.py ttft --profile full --prompt-id ttft-8192 --artifact /models/<artifact-name> --prompts /cache/triton/bench/seq/ttft.json --out /cache/triton/bench/ttft-8192-full --backend torch --no-verify`.

### judge

Purpose: the binding bars over the five captures. Command: `python tools/amd/bench_qwen4.py judge --threshold /cache/triton/bench/threshold/threshold.json --decode-full /cache/triton/bench/decode-full/decode-full.json --decode-streamed /cache/triton/bench/decode-streamed/decode-streamed.json --ttft-2048 /cache/triton/bench/ttft-2048-full/ttft-ttft-2048-full.json --ttft-8192 /cache/triton/bench/ttft-8192-full/ttft-ttft-8192-full.json --control /work/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/engine-free.json --control-prompt /work/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/free-p00-high.json --out /cache/triton/bench/judge`. No model runs. The `--control` file is the tool-calling gate's v2 engine capture of the certified decode generations at pool 255 and group 255: the bench `tool-high` greedy prefix must match the `free-p00-high` row it records, or the judge fails the `certified_numerics` bar and the acceptance record's reversal clause of `db/records/decisions/familias-qwen4-toolcall-acceptance.md` is triggered. The `--control-prompt` file is the sibling bf16 oracle generation: it pins the prompt identity only, its `prompt_sha256` must equal the bench `tool-high` prompt hash. Exit 0 PASS or 1 FAIL, with the failing check named; exit 2 on malformed, non-baseline, or control-mismatched input.

## Exit codes

The tools use 0 ok or PASS, 1 FAIL or an unexpected error, 2 an input, stack, non-baseline or control refusal, 75 the memory guard refused, and 76 the guard cut a run in flight (a verdict.json with that code is written). The chain itself exits 3 only when the capture assembly finds a file missing, 2 when it refuses before any container, 0 when the judge ends PASS, 1 when it ends FAIL, or the code of the step that aborted. `<cap-root>/chain/rc.txt` holds one line `<step> rc=<n>` per executed step. `<cap-root>/chain/END` reads `status=complete bench=<V>`, `status=partial until=<step>`, or `status=aborted step=<step> rc=<n>`.

## Retries

On exit 75, wait for the neighbor to return to baseline (run.sh status showing `gtt_used_mib <= 39612` and `mem_avail_mib >= 64421`) and resume with `--from <step>`. On exit 76 or another abort, empty only the failed step's output directory under `<window-dir>/bench/`, never a parent directory (and keep the hash verification when `decode-full` is retried), then resume with `--from <step>`. Existing result JSONs are never overwritten (exit 2).

On rc 137, the kernel OOM killer killed the step's process (`oom_score_adj 1000` makes this project's process the first victim): free the failed step's output directory, retry the step once with `--from <step>`, and on a second kill stop the window. The chain END already reads `status=aborted step=<step> rc=137`, which is the recorded refusal; the streamed profile results (`decode-streamed`, `prompts`, `threshold`) stay as the window's product, and the measurement record states the full profile was killed twice by the kernel OOM killer, so the three full-profile claim records are not created. On the second kill there is no judge capture, so the measurement record is rendered directly from the chain END (`status=aborted step=<step> rc=137`) and the streamed-step captures, stating the refusal and that the three full-profile claim records are not created.

A `judge` exit 2 names non-baseline or malformed evidence (a capture over 39,612 MiB at preflight, a control mismatch, or a tampered field): do not empty and repeat it inside the same window phase. Wait until the host returns to the declared baseline, verify with a `plan` call, and only then resume with `--from judge`.

## Capture

When `<cap-root>/chain/END` reads `status=complete`, `<cap-root>` holds `<stamp>-familias-qwen4-serving-bench/` with env.json, prompts-meta.json, threshold.json, decode-full.json, decode-streamed.json, ttft-ttft-2048-full.json, ttft-ttft-8192-full.json, bench-summary.json, bench-summary.md, verdict.json, control-engine-free.json (the certified-numerics control evidence: the engine generation at pool 255 group 255), control-prompt.json (the bf16 oracle generation, prompt identity only), health-before.txt, health-after.txt, command.txt, rc.txt, END and the step logs. Raw prompt token payloads are never copied.

Copy the directory to `db/sources/runs/<YYYY>/<MM>/` on the Mac. `.gitignore` ignores every capture directory with `db/sources/runs/*/*/*/`, so in the commit after the window add one line `!db/sources/runs/<YYYY>/<MM>/<cap-id>/` next to the other exceptions. Run `python tools/evidence_scrub.py --check <capture-dir>` and `python tools/private_terms_check.py --paths <capture-dir>`. None of the files carries a host name, a user name or an absolute path.

## Records produced

The measurement record comes from the tool, in the template of `db/DB.md`, rendered only from the capture:

`python tools/amd/bench_qwen4.py record --capture db/sources/runs/<YYYY>/<MM>/<cap-id> --cap-rel db/sources/runs/<YYYY>/<MM>/<cap-id> --date <YYYY-MM-DD> --image-digest <digest> > db/records/measurements/familias-qwen4-serving-bench.md`

The digest is the one of the image the window ran, as the `tools/amd/GATES-WINDOW.md` records section pins it. The log line comes from the same tool with `--log-line` and is appended to `db/log.md`. Then `python tools/db_check.py` over the record must exit 0. If the verdict is FAIL the record still renders with the failing check named, the point stays open and goes to the owner.

On PASS, create the three claim records in `db/records/claims/` (`claim-qwen4-decode-full-warm.md`, `claim-qwen4-ttft-cold-8k.md`, `claim-qwen4-pool-full.md`) with `basis: measured` and the exact needle strings of the record, add their rows to a new Qwen4 subsection of `docs/measurements.md`, and run `tools/claims_gate.py`. The `docs/measurements.md` condition column must carry the pool-state caveat (cold means an empty pool in a fresh container; the host page cache may be warm within the window) for the cold 8K TTFT row, and the median-of-15-warm-repetitions condition for the warm decode row.

## Timing rule

This window is the one place the project times the engine, and the exception to the no-timing rule of the gates and ablation runbooks (tools/amd/GATES-WINDOW.md, tools/amd/ABLATION-WINDOW.md) is deliberate and narrow. Measuring decode throughput and TTFT is the stated purpose of the window, authorized after Q7 decided `QSA_BLOCK_M = 8`, the quality and memory gates passed, and the owner accepted tool-calling at effort `high`. Timing is confined strictly to the `decode` and `ttft` subcommands of `tools/amd/bench_qwen4.py` (the Mac battery enforces this by AST), uses pre-registered frozen prompts, lengths and repetitions with `torch.cuda.synchronize()` around `time.perf_counter()`, forbids any post-measurement tuning inside the window, and routes every published figure through `db/records/claims/` and `tools/claims_gate.py`. Inside an unprivileged container the host page cache is never dropped, so cold means an empty `ExpertPool` in a fresh container process and the record says the page cache may be warm across runs within the same window.

# Qwen4 tool-calling ablation window runbook

GPU and CPU procedure for one owner-opened window on the AMD host. It measures where the displacement of the two decisive divergences of the v2 tool-calling gate comes from, before the owner's acceptance record closes the reversal clause of `db/records/decisions/familias-qwen4-toolcall-gate-v2.md`. The two advisories that ask for it are `audit/RECOMENDACION-gcarbon-punto7.md` and `audit/RECOMENDACION-k31-punto7.md`.

The tool is `tools/amd/ablation_toolcall_qwen4.py`. It records and compares. It sets no threshold, gives no verdict and changes neither the v2 rule nor the gates. Nothing here runs on the Mac except `plan`, `judge` and the Mac battery.

## Scope

Two sequences, scored under different numerics:

- `tf-p07-off`, logits row 692: the bf16 oracle margin is 0.500 over a threshold of 0.451.
- `free-p20-off`, logits row 703: the margin is 1.000 over 0.440. This sequence is the prompt followed by the tokens the engine generated.

Variants, each one a file `<variant>.json`:

| subcommand | variants | what changes |
|---|---|---|
| `ref` | `ref-fp64` | the numpy fp64 reference engine over the real artifact |
| `gpu` | `gpu-prefill`, `gpu-decode`, `gpu-prefill-bf16w`, `gpu-decode-bf16w` | prefill as `engine-tf` does, decode token by token as `engine-free` does, and both with the routing weights rounded through bf16 (`weights_bf16`) |
| `quant8` | `quant8-prefill`, `quant8-decode` | the routed experts unpacked from the 6-bit record and re-quantized to 8-bit g64 in memory, no new artifact |
| `quant8 --with-control` | `dense-prefill`, `dense-decode` | the same dense expert compute as `quant8` with no re-quantization, to separate the dense path from the 8-bit effect |

Every row holds top1, top2, z1, z2, margin, max_abs_z, the argmax id and, where an engine path emitted a token at that row over the same context, the logit of that token (`engine_tf`, `engine_free`). Rows run from the last prompt row to the second to last row of the sequence. The `quant8` experts are computed densely in fp32 (decode) or with a bf16 hidden state (prefill), not with the fused 6-bit kernels: the control variants say how much of any change is that path.

## Preconditions

The owner has opened the window: no serving process of this project runs and only one model process runs at a time. `bash tools/amd/run.sh status` prints the health line. The tree at the commit that adds the tool is on the host, the real `qwen4-mixb-v1` artifact sits under `<models-dir>/<artifact-name>` read-only, and the image is the one of `tools/amd/GATES-WINDOW.md`. The neighbor GTT is at or under 39,612 MiB; the tool checks it before reading any weight and refuses with exit 75.

Inputs on the host, under `<window-dir>/ablation/in/`: `engine-tf.json` and `engine-free.json` from the v2 capture `db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/`, and its `probe/` directory.

## Budgets

`python tools/amd/ablation_toolcall_qwen4.py plan` prints them without torch or the artifact.

- `gpu`: the gate's own configuration, a pool of 255 records and sub-blocks of 1024 tokens. Declared peak 39,723,196,416 B (the load phase), guard minimum MemAvailable 52,608,098,304 B, running GTT limit 63,256 MiB.
- `quant8`: a pool of 64 records, whose fp32 dense copy is 768 MiB. Same declared peak and guard minimum, running GTT limit 63,558 MiB (the 768 MiB are declared on top of the gate's own footprint).
- `ref`: an expert cache of 288 fp64 records and one block of 1024 tokens. Declared budget 15,611,199,488 B, guard minimum MemAvailable 28,496,101,376 B. No device memory.

A cut during a run exits 76 and writes `verdict.json`. Each variant file is written when its variant ends, and an existing file is never overwritten.

## Steps

Set the variables once (placeholders in capitals): `CAP=<cap-root>/<STAMP>-familias-qwen4-ablation-toolcall`, `W=/cache/triton/ablation`, and the helper below, which keeps one stdout, one stderr and one `rc.txt` line per step:

`step() { n=$1; shift; "$@" > $CAP/$n.stdout.txt 2> $CAP/$n.stderr.txt; echo "$n rc=$?" >> $CAP/rc.txt; }`

Every container command is `bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home TRITON_CACHE_DIR=/cache/triton/triton-cache PYTHONPATH=/work /opt/venv/bin/python ...` (called `RUN` below).

### battery-mac

Purpose: the Mac battery, before anything else. Command: `.venv/bin/python -m pytest tests/t0/families/test_qwen4_ablation_toolcall.py -q`. It must end green.

### battery-gpu

Purpose: prove on the device that `weights_bf16` is the identity when off, that the in-memory re-quantization follows its numpy twin, and that `gpu` and `quant8` write their files on the tiny artifact. Command: `RUN -m pytest -q -rA tests/t0/families/test_qwen4_ablation_gpu.py`. Budget: the tiny artifact, a 4 GiB guard. One window, three tests. It stops the window on any failure, before a heavy step.

### prompts

Purpose: rebuild the two payloads the capture used. Command: `RUN tools/amd/gate_toolcall_qwen4.py prompts --out-tf $W/seq/tf.json --out-free $W/seq/free.json`. It prints `sha256_tf` and `sha256_free`; they must equal `inputs.tf` and `inputs.gen_prompts` in `probe/probe.json` of the capture (`6608e312...` and `d4407c6f...`). If they differ, stop: the sequences are not the ones of the verdict. No model runs.

### ref

Purpose: the fp64 reference over both sequences. Command: `RUN tools/amd/ablation_toolcall_qwen4.py ref --artifact /models/<artifact-name> --out $W/out/ref --tf $W/seq/tf.json --free $W/seq/free.json --engine-tf $W/in/engine-tf.json --engine-free $W/in/engine-free.json --no-verify`. Expected time: minutes to some tens of minutes on 4 CPUs, the slowest step; it is not recorded. Exit 0, 2, 75 or 76.

### gpu

Purpose: the four torch variants over one engine load. Command: `RUN tools/amd/ablation_toolcall_qwen4.py gpu --artifact /models/<artifact-name> --out $W/out/gpu --backend torch --no-verify --tf $W/seq/tf.json --free $W/seq/free.json --engine-tf $W/in/engine-tf.json --engine-free $W/in/engine-free.json`. Expected time: minutes per variant, decode longer than prefill; not recorded.

### quant8

Purpose: the 8-bit g64 variants, with the control. Command: the `gpu` command with `quant8` in place of `gpu`, `--out $W/out/quant8` and `--with-control` added. Expected time: minutes per variant.

### judge

Purpose: the comparison table. It reads files only and runs on the Mac or in the container. Command: `.venv/bin/python tools/amd/ablation_toolcall_qwen4.py judge <W>/out/ref/ref-fp64.json <W>/out/gpu/gpu-*.json <W>/out/quant8/*.json --probe db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/probe --out $CAP/judge`. It prints the table and writes `ablation-comparison.json` and `.md`. Per decisive position it lists the bf16 oracle margin and the v2 threshold of that row, then for the fp64 reference and each variant the top1, top2, margin, whether the argmax equals the oracle's, and how many compared rows agree. Exit 0, or 2 when a file is not an `ablation-qwen4-v1` variant, covers another sequence than the probe, or lacks the decisive row.

## Exit codes and rc per step

The tool uses 0 ok, 1 an unexpected error, 2 an input or environment refusal, 75 the memory guard refused, 76 the memory guard cut. Every step must end with 0. `<CAP>/rc.txt` holds one line `<step> rc=<n>` per executed step.

## Retries

On 75, wait for the neighbor to return to baseline and run the step again. On 76 or any other abort, delete only that step's output directory under `$W/out` and run it again. Never delete the directories above it. A variant file already written stays and its step refuses with exit 2: delete the file of the variant you want to redo, no other.

## Capture

Copy `rc.txt`, the step logs, `$W/out/*/*.json` and `$CAP/judge` into `<cap-root>/<STAMP>-familias-qwen4-ablation-toolcall`. Then write `verdict.json` from the captured evidence, never by hand: a small script reads the capture, checks that `END` holds `window complete`, that the last `rc` of every step in `rc.txt` is 0, that the judge outputs exist and parse, and only then writes `{"rc": 0, "cut": null}`; any failed check writes `{"rc": <step rc>, "cut": <reason>}` or nothing at all. The file records window completion for `tools/db_check.py` and carries no claim the captured files do not back. To keep it in the repo, copy it to `db/sources/runs/<YYYY>/<MM>/<cap-id>/`, add the line `!db/sources/runs/<YYYY>/<MM>/<cap-id>/` next to the other exceptions in `.gitignore`, and run `python tools/evidence_scrub.py --check <capture-dir>` and `python tools/private_terms_check.py --paths <capture-dir>`. No file carries a host name, a user name or an absolute path.

## Timing rule

No throughput, latency or first-token figure may be taken or recorded by this window. The tool writes no time field.

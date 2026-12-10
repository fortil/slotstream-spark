#!/usr/bin/env bash
# Window chain of the Qwen4 serving bench: the GPU battery, the frozen prompts, the guard
# thresholds, the streamed decode (first, so its misses come from NVMe), the full-pool decode,
# the two ttft measurements and the judge with the certified-numerics control. Every step is
# one `tools/amd/run.sh` container run. The tool, the budgets and the bars are written in
# tools/amd/SERVING-BENCH-WINDOW.md. Runs on the AMD host and, with --dry-run, anywhere with
# bash 3.2: the dry run prints the planned commands and creates nothing.
#
#   tools/amd/bench_chain_qwen4.sh [--dry-run] [--from STEP] [--until STEP] \
#       TREE MODELS ARTIFACT_NAME WINDOW CAP_ROOT
#
#   TREE          the repository tree copy, the current directory of every run.sh call
#   MODELS        the models directory, mounted read-only at /models
#   ARTIFACT_NAME the qwen4-mixb-v1 artifact directory name under MODELS
#   WINDOW        the window directory, mounted read-write at /cache/triton: HOME, the Triton
#                 cache, the WikiText rows and every tool output
#   CAP_ROOT      a new directory for the logs, rc.txt, END and the capture
#
# Steps, in this fixed order: battery-gpu prompts threshold decode-streamed decode-full
# ttft-2048-full ttft-8192-full judge.
#
# Exit codes: 2 refused before any container started; otherwise 0 when the judge ends PASS,
# 1 when it ends FAIL, or the code of the step that aborted the chain. The judge may end
# with 0 or 1, every other step with 0.
set -euo pipefail

IMAGE="${BENCH_IMAGE:-slotstream-amd:local}"
VOL="/cache/triton"
PY="/opt/venv/bin/python"
STEPS="battery-gpu prompts threshold decode-streamed decode-full ttft-2048-full ttft-8192-full judge"
N_STEPS=8
GATE_CAP_DIR="/work/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall"
CONTROL="$GATE_CAP_DIR/engine-free.json"
CONTROL_PROMPT="$GATE_CAP_DIR/free-p00-high.json"

die() { echo "bench_chain: $*" >&2; exit 2; }

DRY=0
FROM=""
UNTIL=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --from) [ "$#" -ge 2 ] || die "--from needs a step"; FROM="$2"; shift 2 ;;
    --until) [ "$#" -ge 2 ] || die "--until needs a step"; UNTIL="$2"; shift 2 ;;
    --*) die "unknown option $1" ;;
    *) break ;;
  esac
done
[ "$#" -eq 5 ] || die "usage: bench_chain_qwen4.sh [--dry-run] [--from STEP] [--until STEP] TREE MODELS ARTIFACT_NAME WINDOW CAP_ROOT"

step_index() {  # step_index NAME -> its 1-based position, or refuse
  local i=0 s
  for s in $STEPS; do
    i=$((i + 1))
    if [ "$s" = "$1" ]; then echo "$i"; return 0; fi
  done
  die "unknown step $1"
}
FROM_I=1
UNTIL_I="$N_STEPS"
if [ -n "$FROM" ]; then FROM_I="$(step_index "$FROM")"; fi
if [ -n "$UNTIL" ]; then UNTIL_I="$(step_index "$UNTIL")"; fi
[ "$FROM_I" -le "$UNTIL_I" ] || die "--from $FROM comes after --until $UNTIL"

# canon PATH: absolute path with symlinks resolved up to the first existing ancestor, nothing
# created (bash 3.2 has no realpath -m)
canon() {
  local p="$1" rest="" top
  case "$p" in /*) ;; *) p="$PWD/$p" ;; esac
  while [ ! -e "$p" ]; do
    rest="/$(basename "$p")$rest"
    p="$(dirname "$p")"
  done
  if [ -d "$p" ]; then
    top="$(cd "$p" && pwd -P)"
  else
    top="$(cd "$(dirname "$p")" && pwd -P)/$(basename "$p")"
  fi
  [ "$top" = "/" ] && top=""
  echo "$top$rest"
}

overlaps() {  # true when A and B are the same path or one contains the other
  case "$1/" in "$2/"*) return 0 ;; esac
  case "$2/" in "$1/"*) return 0 ;; esac
  return 1
}

TREE="$(canon "$1")"
MODELS="$(canon "$2")"
ARTIFACT_NAME="$3"
WINDOW="$(canon "$4")"
CAP_ROOT="$(canon "$5")"

for p in "$TREE" "$MODELS" "$WINDOW" "$CAP_ROOT" "$ARTIFACT_NAME"; do
  case "$p" in *:*|*" "*) die "a path or name with a colon or a space cannot be used: $p" ;; esac
done
case "$ARTIFACT_NAME" in ""|*/*) die "a model name must be a plain directory name: $ARTIFACT_NAME" ;; esac
for w in "$WINDOW" "$CAP_ROOT"; do
  for r in "$TREE" "$MODELS"; do
    if overlaps "$w" "$r"; then die "$w overlaps $r"; fi
  done
done
if overlaps "$WINDOW" "$CAP_ROOT"; then die "WINDOW and CAP_ROOT overlap"; fi
[ -d "$TREE" ] || die "TREE is missing"
[ -f "$TREE/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/engine-free.json" ] \
  || die "the control capture is missing from the tree"
[ -f "$TREE/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/free-p00-high.json" ] \
  || die "the control prompt capture is missing from the tree"
if [ -z "$FROM" ]; then
  if [ -d "$CAP_ROOT" ] && [ -n "$(ls -A "$CAP_ROOT")" ]; then die "CAP_ROOT exists and is not empty: use --from to resume"; fi
else
  [ -f "$CAP_ROOT/chain/rc.txt" ] || die "--from needs $CAP_ROOT/chain/rc.txt of an earlier run"
fi
if [ "$DRY" -eq 0 ]; then
  for t in podman jq; do command -v "$t" >/dev/null 2>&1 || die "$t is missing"; done
fi

# set_step NAME: PYARGV (the container command after the interpreter)
PYARGV=()
set_step() {
  local b="$VOL/bench"
  case "$1" in
    battery-gpu)
      PYARGV=(-m pytest -q -rA tests/t0/families/test_qwen4_serving_gpu.py) ;;
    prompts)
      PYARGV=(tools/amd/bench_qwen4.py prompts --wikitext-dir "$VOL/wikitext"
              --code-file /work/slotstream_spark/model/families/qwen4.py
              --out-decode "$b/seq/decode.json" --out-ttft "$b/seq/ttft.json") ;;
    threshold)
      PYARGV=(tools/amd/bench_qwen4.py threshold --out "$b/threshold") ;;
    decode-streamed)
      PYARGV=(tools/amd/bench_qwen4.py decode --profile streamed --artifact "/models/$ARTIFACT_NAME"
              --prompts "$b/seq/decode.json" --out "$b/decode-streamed" --backend torch
              --no-verify) ;;
    decode-full)
      PYARGV=(tools/amd/bench_qwen4.py decode --profile full --artifact "/models/$ARTIFACT_NAME"
              --prompts "$b/seq/decode.json" --out "$b/decode-full" --backend torch) ;;
    ttft-2048-full)
      PYARGV=(tools/amd/bench_qwen4.py ttft --profile full --prompt-id ttft-2048
              --artifact "/models/$ARTIFACT_NAME" --prompts "$b/seq/ttft.json"
              --out "$b/ttft-2048-full" --backend torch --no-verify) ;;
    ttft-8192-full)
      PYARGV=(tools/amd/bench_qwen4.py ttft --profile full --prompt-id ttft-8192
              --artifact "/models/$ARTIFACT_NAME" --prompts "$b/seq/ttft.json"
              --out "$b/ttft-8192-full" --backend torch --no-verify) ;;
    judge)
      PYARGV=(tools/amd/bench_qwen4.py judge --threshold "$b/threshold/threshold.json"
              --decode-full "$b/decode-full/decode-full.json"
              --decode-streamed "$b/decode-streamed/decode-streamed.json"
              --ttft-2048 "$b/ttft-2048-full/ttft-ttft-2048-full.json"
              --ttft-8192 "$b/ttft-8192-full/ttft-ttft-8192-full.json"
              --control "$CONTROL" --control-prompt "$CONTROL_PROMPT" --out "$b/judge") ;;
    *) die "unknown step $1" ;;
  esac
}

# build_cmd: the run.sh command of the current step in CMD
build_cmd() {
  CMD=(bash tools/amd/run.sh "$IMAGE" env HOME="$VOL/home" TRITON_CACHE_DIR="$VOL/triton-cache"
       PYTHONPATH=/work PYTHONDONTWRITEBYTECODE=1 "$PY" "${PYARGV[@]}")
}

if [ "$DRY" -eq 1 ]; then
  echo "# dry run: nothing is created; steps $FROM_I to $UNTIL_I of $N_STEPS"
  i=0
  for s in $STEPS; do
    i=$((i + 1))
    if [ "$i" -lt "$FROM_I" ] || [ "$i" -gt "$UNTIL_I" ]; then continue; fi
    set_step "$s"
    build_cmd
    printf '%s: cd %q && SLOTSTREAM_TRITON_CACHE=%q SLOTSTREAM_MODELS=%q ' "$s" "$TREE" "$WINDOW" "$MODELS"
    printf '%q ' "${CMD[@]}"
    echo
  done
  exit 0
fi

CHAIN="$CAP_ROOT/chain"
mkdir -p "$CHAIN" "$CAP_ROOT/bench" "$WINDOW/home" "$WINDOW/triton-cache" "$WINDOW/bench"
if [ -z "$FROM" ]; then
  date -u +%Y%m%dT%H%M%S > "$CHAIN/stamp"
  {
    echo "stamp=$(cat "$CHAIN/stamp")"
    echo "image=$IMAGE"
    echo "chain=bash tools/amd/bench_chain_qwen4.sh <tree> <models-dir> <artifact-name> <window-dir> <cap-root>"
  } > "$CHAIN/command.txt"
  (cd "$TREE" && bash tools/amd/run.sh status) > "$CHAIN/health-before.txt" 2>&1 || echo "health probe failed" >> "$CHAIN/health-before.txt"
fi
STAMP="$(cat "$CHAIN/stamp")"

abort() {  # abort STEP RC
  echo "status=aborted step=$1 rc=$2" > "$CHAIN/END"
  exit "$2"
}

LAST_RC=0
run_step() {
  local name="$1"
  set_step "$name"
  build_cmd
  set +e
  (cd "$TREE" && SLOTSTREAM_TRITON_CACHE="$WINDOW" SLOTSTREAM_MODELS="$MODELS" "${CMD[@]}") \
    > "$CAP_ROOT/bench/$name.stdout.txt" 2> "$CAP_ROOT/bench/$name.stderr.txt"
  LAST_RC=$?
  set -e
  echo "$name rc=$LAST_RC" >> "$CHAIN/rc.txt"
}

i=0
for s in $STEPS; do
  i=$((i + 1))
  if [ "$i" -lt "$FROM_I" ] || [ "$i" -gt "$UNTIL_I" ]; then continue; fi
  run_step "$s"
  case "$s" in
    judge)
      if [ "$LAST_RC" -ne 0 ] && [ "$LAST_RC" -ne 1 ]; then abort "$s" "$LAST_RC"; fi ;;
    *)
      if [ "$LAST_RC" -ne 0 ]; then abort "$s" "$LAST_RC"; fi ;;
  esac
done

if [ "$UNTIL_I" -lt "$N_STEPS" ]; then
  echo "status=partial until=$UNTIL" > "$CHAIN/END"
  exit 0
fi

# --- the capture ---------------------------------------------------------------------------------
B="$WINDOW/bench"
fail_assembly() { echo "bench_chain: assembly lacks $1" >&2; abort assemble 3; }
put() {  # put SRC DEST_DIR [NAME]: copy one file into the capture, refuse when it is missing
  [ -f "$1" ] || fail_assembly "$1"
  cp "$1" "$2/${3:-$(basename "$1")}"
}

BD="$CAP_ROOT/$STAMP-familias-qwen4-serving-bench"
mkdir -p "$BD"
(cd "$TREE" && bash tools/amd/run.sh status) > "$CHAIN/health-after.txt" 2>&1 || echo "health probe failed" >> "$CHAIN/health-after.txt"

put "$B/decode-full/env.json" "$BD"
put "$B/seq/prompts-meta.json" "$BD"
put "$B/threshold/threshold.json" "$BD"
put "$B/decode-streamed/decode-streamed.json" "$BD"
put "$B/decode-full/decode-full.json" "$BD"
put "$B/ttft-2048-full/ttft-ttft-2048-full.json" "$BD"
put "$B/ttft-8192-full/ttft-ttft-8192-full.json" "$BD"
put "$B/judge/bench-summary.json" "$BD"
put "$B/judge/bench-summary.md" "$BD"
put "$B/judge/verdict.json" "$BD"
put "$TREE/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/engine-free.json" "$BD" control-engine-free.json
put "$TREE/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/free-p00-high.json" "$BD" control-prompt.json
put "$CHAIN/health-before.txt" "$BD"
put "$CHAIN/health-after.txt" "$BD"
put "$CHAIN/command.txt" "$BD"
cp "$CAP_ROOT"/bench/*.txt "$BD/"

BV="$(jq -r .verdict "$B/judge/verdict.json")"
echo "status=complete bench=$BV" > "$CHAIN/END"
cp "$CHAIN/rc.txt" "$BD/rc.txt"
cp "$CHAIN/END" "$BD/END"
if [ "$BV" = "PASS" ]; then exit 0; fi
exit 1

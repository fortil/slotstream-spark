#!/usr/bin/env bash
# Window chain of the three Qwen4 gates (quality, tool-calling, memory and coexistence): the GPU
# battery, the oracle dependency, the oracle battery, the corpus and the prompts, the oracle
# scores, the three engine runs, the oracle generations, the three judges and the threshold.
# Every step is one `tools/amd/run.sh` container run. The tools and the budgets are written in
# tools/amd/GATES-WINDOW.md. Runs on the AMD host and, with --dry-run, anywhere with bash 3.2: the
# dry run prints the planned commands and creates nothing.
#
#   tools/amd/gates_chain_qwen4.sh [--dry-run] [--from STEP] [--until STEP] \
#       TREE MODELS ARTIFACT_NAME CHECKPOINT_NAME WINDOW CAP_ROOT
#
#   TREE             the repository tree copy, the current directory of every run.sh call
#   MODELS           the models directory, mounted read-only at /models
#   ARTIFACT_NAME    the qwen4-mixb-v1 artifact directory name under MODELS
#   CHECKPOINT_NAME  the pinned bf16 checkpoint directory name under MODELS
#   WINDOW           the window directory, mounted read-write at /cache/triton: HOME, the Triton
#                    cache, the oracle dependency, the WikiText rows and every tool output
#   CAP_ROOT         a new directory for the logs, rc.txt, END and the three captures
#
# Steps, in this fixed order: battery-gpu oracle-deps battery-oracle corpus prompts oracle-score
# engine-quality engine-tf engine-free oracle-generate judge-quality judge-toolcall threshold
# judge-memory. Window A is `--until engine-free`, window B is `--from oracle-generate`.
#
# Exit codes: 2 refused before any container started; otherwise 0 when the three verdicts are
# PASS, 1 when any is FAIL, or the code of the step that aborted the chain. The judges may end
# with 0 or 1, every other step with 0.
set -euo pipefail

IMAGE="${GATES_IMAGE:-slotstream-amd:local}"
VOL="/cache/triton"
PY="/opt/venv/bin/python"
CODE_ROOT="/opt/venv/lib/python3.13/site-packages"
STEPS="battery-gpu oracle-deps battery-oracle corpus prompts oracle-score engine-quality engine-tf engine-free oracle-generate judge-quality judge-toolcall threshold judge-memory"
N_STEPS=14

die() { echo "gates_chain: $*" >&2; exit 2; }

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
[ "$#" -eq 6 ] || die "usage: gates_chain_qwen4.sh [--dry-run] [--from STEP] [--until STEP] TREE MODELS ARTIFACT_NAME CHECKPOINT_NAME WINDOW CAP_ROOT"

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
CHECKPOINT_NAME="$4"
WINDOW="$(canon "$5")"
CAP_ROOT="$(canon "$6")"

for p in "$TREE" "$MODELS" "$WINDOW" "$CAP_ROOT" "$ARTIFACT_NAME" "$CHECKPOINT_NAME"; do
  case "$p" in *:*|*" "*) die "a path or name with a colon or a space cannot be used: $p" ;; esac
done
for n in "$ARTIFACT_NAME" "$CHECKPOINT_NAME"; do
  case "$n" in ""|*/*) die "a model name must be a plain directory name: $n" ;; esac
done
for w in "$WINDOW" "$CAP_ROOT"; do
  for r in "$TREE" "$MODELS"; do
    if overlaps "$w" "$r"; then die "$w overlaps $r"; fi
  done
done
if overlaps "$WINDOW" "$CAP_ROOT"; then die "WINDOW and CAP_ROOT overlap"; fi
[ -d "$TREE" ] || die "TREE is missing"
if [ -z "$FROM" ]; then
  if [ -d "$CAP_ROOT" ] && [ -n "$(ls -A "$CAP_ROOT")" ]; then die "CAP_ROOT exists and is not empty: use --from to resume"; fi
else
  [ -f "$CAP_ROOT/chain/rc.txt" ] || die "--from needs $CAP_ROOT/chain/rc.txt of an earlier run"
fi
if [ "$DRY" -eq 0 ]; then
  for t in podman jq; do command -v "$t" >/dev/null 2>&1 || die "$t is missing"; done
fi

# set_step NAME: GATE (the log folder), PYARGV (the container command after the interpreter),
# EXTRA_ENV and ORACLE (1 for the steps that need the oracle's extra package)
GATE=""
ORACLE=0
PYARGV=()
EXTRA_ENV=()
set_step() {
  ORACLE=0
  EXTRA_ENV=()
  local g="$VOL/gates"
  case "$1" in
    battery-gpu)
      GATE=memory
      PYARGV=(-m pytest -q -rA tests/t0/families/test_qwen4_gates_gpu.py) ;;
    oracle-deps)
      GATE=memory
      PYARGV=(-m pip install --no-deps --target "$VOL/oracle-pydeps" transformers==5.26.0) ;;
    battery-oracle)
      GATE=memory
      ORACLE=1
      EXTRA_ENV=(QWEN4_ORACLE_E2E=1)
      PYARGV=(-m pytest -q -rA tests/t0/families/test_qwen4_oracle_bf16.py) ;;
    corpus)
      GATE=quality
      PYARGV=(tools/amd/gate_quality_qwen4.py corpus --wikitext-dir "$VOL/wikitext" --code-root "$CODE_ROOT" --out "$g/seq/quality.json") ;;
    prompts)
      GATE=toolcall
      PYARGV=(tools/amd/gate_toolcall_qwen4.py prompts --out-tf "$g/seq/tf.json" --out-free "$g/seq/free.json") ;;
    oracle-score)
      GATE=quality
      ORACLE=1
      PYARGV=(tools/amd/oracle_bf16_qwen4.py score --checkpoint "/models/$CHECKPOINT_NAME" --sequences "$g/seq/quality.json" "$g/seq/tf.json" --out "$g/oracle" --device cuda) ;;
    engine-quality)
      GATE=quality
      PYARGV=(tools/amd/gate_quality_qwen4.py engine --artifact "/models/$ARTIFACT_NAME" --out "$g/quality" --backend torch --sequences "$g/seq/quality.json") ;;
    engine-tf)
      GATE=toolcall
      PYARGV=(tools/amd/gate_toolcall_qwen4.py engine-tf --artifact "/models/$ARTIFACT_NAME" --out "$g/tf" --backend torch --no-verify --sequences "$g/seq/tf.json") ;;
    engine-free)
      GATE=toolcall
      PYARGV=(tools/amd/gate_toolcall_qwen4.py engine-free --artifact "/models/$ARTIFACT_NAME" --out "$g/free" --backend torch --no-verify --prompts "$g/seq/free.json") ;;
    oracle-generate)
      GATE=toolcall
      ORACLE=1
      PYARGV=(tools/amd/oracle_bf16_qwen4.py generate --checkpoint "/models/$CHECKPOINT_NAME" --prompts "$g/seq/free.json" --out "$g/oracle-gen" --threads 4) ;;
    judge-quality)
      GATE=quality
      PYARGV=(tools/amd/gate_quality_qwen4.py judge --sequences "$g/seq/quality.json" --engine "$g/quality/engine-quality.json" --oracle "$g/oracle" --out "$g/judge-quality") ;;
    judge-toolcall)
      GATE=toolcall
      PYARGV=(tools/amd/gate_toolcall_qwen4.py judge --tf "$g/seq/tf.json" --free "$g/seq/free.json" --engine-tf "$g/tf/engine-tf.json" --engine-free "$g/free/engine-free.json" --oracle-score "$g/oracle" --oracle-gen "$g/oracle-gen" --out "$g/judge-toolcall") ;;
    threshold)
      GATE=memory
      PYARGV=(tools/amd/gate_memory_qwen4.py threshold --out "$g/threshold") ;;
    judge-memory)
      GATE=memory
      PYARGV=(tools/amd/gate_memory_qwen4.py judge --threshold "$g/threshold/threshold.json" --engine "$g/quality/engine-quality.json" --engine "$g/tf/engine-tf.json" --engine "$g/free/engine-free.json" --leak-from "$g/quality/engine-quality.json" --out "$g/judge-memory") ;;
    *) die "unknown step $1" ;;
  esac
}

# build_cmd: the run.sh command of the current step in CMD
build_cmd() {
  local pp="/work"
  if [ "$ORACLE" -eq 1 ]; then pp="/work:$VOL/oracle-pydeps"; EXTRA_ENV=(${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1); fi
  CMD=(bash tools/amd/run.sh "$IMAGE" env HOME="$VOL/home" TRITON_CACHE_DIR="$VOL/triton-cache"
       PYTHONPATH="$pp" ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} PYTHONDONTWRITEBYTECODE=1 "$PY" "${PYARGV[@]}")
}

if [ "$DRY" -eq 1 ]; then
  echo "# dry run: nothing is created; steps $FROM_I to $UNTIL_I of $N_STEPS"
  i=0
  for s in $STEPS; do
    i=$((i + 1))
    if [ "$i" -lt "$FROM_I" ] || [ "$i" -gt "$UNTIL_I" ]; then continue; fi
    set_step "$s"
    build_cmd
    printf '%s [%s]: cd %q && SLOTSTREAM_TRITON_CACHE=%q SLOTSTREAM_MODELS=%q ' "$s" "$GATE" "$TREE" "$WINDOW" "$MODELS"
    printf '%q ' "${CMD[@]}"
    echo
  done
  exit 0
fi

CHAIN="$CAP_ROOT/chain"
mkdir -p "$CHAIN" "$CAP_ROOT/quality" "$CAP_ROOT/toolcall" "$CAP_ROOT/memory" \
         "$WINDOW/home" "$WINDOW/triton-cache" "$WINDOW/gates"
if [ -z "$FROM" ]; then
  date -u +%Y%m%dT%H%M%S > "$CHAIN/stamp"
  {
    echo "stamp=$(cat "$CHAIN/stamp")"
    echo "image=$IMAGE"
    echo "chain=bash tools/amd/gates_chain_qwen4.sh <tree> <models-dir> <artifact-name> <checkpoint-name> <window-dir> <cap-root>"
    echo "window_a=--until engine-free"
    echo "window_b=--from oracle-generate"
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
  if [ "$name" = "oracle-deps" ] && [ -d "$WINDOW/oracle-pydeps" ] && [ -n "$(ls -A "$WINDOW/oracle-pydeps")" ]; then
    echo "$name rc=0 present" >> "$CHAIN/rc.txt"
    LAST_RC=0
    return 0
  fi
  build_cmd
  set +e
  (cd "$TREE" && SLOTSTREAM_TRITON_CACHE="$WINDOW" SLOTSTREAM_MODELS="$MODELS" "${CMD[@]}") \
    > "$CAP_ROOT/$GATE/$name.stdout.txt" 2> "$CAP_ROOT/$GATE/$name.stderr.txt"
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
    judge-quality|judge-toolcall|judge-memory)
      if [ "$LAST_RC" -ne 0 ] && [ "$LAST_RC" -ne 1 ]; then abort "$s" "$LAST_RC"; fi ;;
    *)
      if [ "$LAST_RC" -ne 0 ]; then abort "$s" "$LAST_RC"; fi ;;
  esac
done

if [ "$UNTIL_I" -lt "$N_STEPS" ]; then
  echo "status=partial until=$UNTIL" > "$CHAIN/END"
  exit 0
fi

# --- the three captures -------------------------------------------------------------------------
G="$WINDOW/gates"
fail_assembly() { echo "gates_chain: assembly lacks $1" >&2; abort assemble 3; }
put() {  # put SRC DEST_DIR [NAME]: copy one file into a capture, refuse when it is missing
  [ -f "$1" ] || fail_assembly "$1"
  cp "$1" "$2/${3:-$(basename "$1")}"
}
put_dir() {  # put_dir SRC_DIR DEST_DIR: copy the json files of a folder
  [ -d "$1" ] || fail_assembly "$1"
  cp "$1"/*.json "$2/"
}
sha12() { jq -r '.sha256[0:12]' "$1"; }

QD="$CAP_ROOT/$STAMP-familias-qwen4-gate-quality"
TD="$CAP_ROOT/$STAMP-familias-qwen4-gate-toolcall"
MD="$CAP_ROOT/$STAMP-familias-qwen4-gate-memory"
mkdir -p "$QD" "$TD" "$MD"
(cd "$TREE" && bash tools/amd/run.sh status) > "$CHAIN/health-after.txt" 2>&1 || echo "health probe failed" >> "$CHAIN/health-after.txt"

QSHA="$(sha12 "$G/seq/quality.json")"
TSHA="$(sha12 "$G/seq/tf.json")"
FSHA="$(sha12 "$G/seq/free.json")"
put "$G/quality/env.json" "$QD"
put "$G/quality/engine-quality.json" "$QD"
put "$G/oracle/score-$QSHA/score.json" "$QD"
put "$G/seq/corpus-meta.json" "$QD"
put "$G/judge-quality/quality-summary.json" "$QD"
put "$G/judge-quality/verdict.json" "$QD"
cp "$CAP_ROOT"/quality/*.txt "$QD/"

put "$G/tf/env.json" "$TD"
put "$G/tf/engine-tf.json" "$TD"
put "$G/free/engine-free.json" "$TD"
put "$G/oracle/score-$TSHA/score.json" "$TD"
put "$G/oracle-gen/generate.json" "$TD"
[ -d "$G/oracle-gen/gen-$FSHA" ] || fail_assembly "$G/oracle-gen/gen-$FSHA"
cp "$G/oracle-gen/gen-$FSHA"/*.json "$TD/"
jq -n --slurpfile tf "$G/seq/tf.json" --slurpfile fr "$G/seq/free.json" \
  '{tf: {sha256: $tf[0].sha256, meta: $tf[0].meta}, free: {sha256: $fr[0].sha256, meta: $fr[0].meta}}' > "$TD/prompts-meta.json"
put "$G/judge-toolcall/toolcall-summary.json" "$TD"
put "$G/judge-toolcall/verdict.json" "$TD"
cp "$CAP_ROOT"/toolcall/*.txt "$TD/"

put "$G/threshold/threshold.json" "$MD"
put "$G/judge-memory/memory-summary.json" "$MD"
put "$G/judge-memory/verdict.json" "$MD"
cp "$CAP_ROOT"/memory/*.txt "$MD/"
put "$CHAIN/health-before.txt" "$MD"
put "$CHAIN/health-after.txt" "$MD"
put "$CHAIN/command.txt" "$MD"

QV="$(jq -r .verdict "$G/judge-quality/verdict.json")"
TV="$(jq -r .verdict "$G/judge-toolcall/verdict.json")"
MV="$(jq -r .verdict "$G/judge-memory/verdict.json")"
echo "status=complete quality=$QV toolcall=$TV memory=$MV" > "$CHAIN/END"
for d in "$QD" "$TD" "$MD"; do
  cp "$CHAIN/rc.txt" "$d/rc.txt"
  cp "$CHAIN/END" "$d/END"
done
if [ "$QV" = "PASS" ] && [ "$TV" = "PASS" ] && [ "$MV" = "PASS" ]; then exit 0; fi
exit 1

#!/usr/bin/env bash
# DR2 host chain (rule parity31-real-v2): one short container per dump trace (a trace the host
# copied into OUT from the first run is reported `present`), one compare-v2 container, then a
# host-side byte check of every output file. Runs on the AMD host (podman, the pinned image) and, with
# --dry-run, anywhere with bash 3.2 and jq: the dry run prints the plan and creates nothing.
#
#   tools/amd/goldens_chain.sh [--dry-run] TREE PYDEPS ARTIFACT DUMPS OUT CAP
#
#   TREE      the repo tree copy, mounted read-only at /work
#   PYDEPS    the numpy dependency directory, mounted read-only at /pydeps
#   ARTIFACT  the qwen4-mixb-v1 artifact directory, mounted read-only at /artifact
#   DUMPS     the directory holding the dump-bf16-* dumps, mounted read-only at /dumps
#   OUT       a new directory for the traces and verdicts, mounted read-write at /out
#   CAP       a new directory for the capture (logs, rc, END), outside OUT and the tree
#
# Exit codes: 2 refused before any container started; 3 host check failed; otherwise the
# compare exit code (0 PASS, 1 FAIL) or the code of the first step that aborted the chain.
# GOLDENS_IMAGE overrides the image and must carry @sha256:; GOLDENS_STEP_TIMEOUT_S is the
# hard timeout of each container (default 1800).
set -euo pipefail

IMAGE_PINNED="docker.io/kyuz0/amd-strix-halo-comfyui@sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae"
IMAGE="${GOLDENS_IMAGE:-$IMAGE_PINNED}"
# the first run's verdict (a path inside the tree mounted at /work): its trace sha256 gate the
# reuse of the free traces that the host copied into OUT before the chain
V1_VERDICT="/work/db/sources/runs/2026/12/20261208T160916-qwen4-goldens/verdict.json"
STEP_TIMEOUT="${GOLDENS_STEP_TIMEOUT_S:-1800}"

die() { echo "goldens_chain: $*" >&2; exit 2; }

DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
[ "$#" -eq 6 ] || die "usage: goldens_chain.sh [--dry-run] TREE PYDEPS ARTIFACT DUMPS OUT CAP"

case "$IMAGE" in *@sha256:*) ;; *) die "GOLDENS_IMAGE must carry @sha256:<digest>" ;; esac
case "$STEP_TIMEOUT" in ''|*[!0-9]*) die "GOLDENS_STEP_TIMEOUT_S must be a whole number of seconds" ;; esac

# canon PATH: absolute path with symlinks resolved up to the first existing ancestor, nothing
# created (bash 3.2 has no realpath -m, and cd ... && pwd -P fails on a fresh directory)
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

# overlaps A B: true when A and B are the same path or one contains the other
overlaps() {
  case "$1/" in "$2/"*) return 0 ;; esac
  case "$2/" in "$1/"*) return 0 ;; esac
  return 1
}

TREE="$(canon "$1")"
PYDEPS="$(canon "$2")"
ARTIFACT="$(canon "$3")"
DUMPS="$(canon "$4")"
OUT="$(canon "$5")"
CAP="$(canon "$6")"

for p in "$TREE" "$PYDEPS" "$ARTIFACT" "$DUMPS" "$OUT" "$CAP"; do
  case "$p" in *:*|*" "*) die "a path with a colon or a space cannot be a mount source: $p" ;; esac
done
for w in "$OUT" "$CAP"; do
  for r in "$TREE" "$PYDEPS" "$ARTIFACT" "$DUMPS"; do
    if overlaps "$w" "$r"; then die "$w overlaps $r"; fi
  done
done
if overlaps "$OUT" "$CAP"; then die "OUT and CAP overlap"; fi

[ -d "$TREE" ] || die "TREE is missing"
[ -d "$ARTIFACT" ] || die "ARTIFACT is missing"
[ -d "$DUMPS" ] || die "DUMPS is missing"
if [ "$DRY" -eq 0 ]; then [ -d "$PYDEPS" ] || die "PYDEPS is missing"; fi
[ ! -e "$OUT/verdict.json" ] || die "$OUT/verdict.json already exists"
if [ "$DRY" -eq 0 ] && [ -d "$CAP" ] && [ -n "$(ls -A "$CAP")" ]; then
  die "CAP exists and is not empty"
fi

if [ "$DRY" -eq 0 ]; then TOOLS="podman jq sha256sum timeout"; else TOOLS="jq"; fi
for t in $TOOLS; do command -v "$t" >/dev/null 2>&1 || die "$t is missing"; done

# the dumps: exactly one faithful (control null), at least one control, a valid meta.json each
FAITHFUL=""
CONTROLS=""
N_FAITHFUL=0
N_CONTROLS=0
for d in "$DUMPS"/dump-*; do
  [ -d "$d" ] || continue
  name="$(basename "$d")"
  case "$name" in *[!A-Za-z0-9._-]*) die "dump name $name has an unusual character" ;; esac
  [ -f "$d/meta.json" ] || die "$name has no meta.json"
  ctl="$(jq -c 'if type == "object" and has("control") then .control else error("no control key") end' "$d/meta.json" 2>/dev/null)" \
    || die "$name has no valid meta.json"
  if [ "$ctl" = "null" ]; then
    N_FAITHFUL=$((N_FAITHFUL + 1))
    FAITHFUL="$name"
  else
    N_CONTROLS=$((N_CONTROLS + 1))
    CONTROLS="$CONTROLS $name"
  fi
done
[ "$N_FAITHFUL" -ge 1 ] || [ "$N_CONTROLS" -ge 1 ] || die "no dump-* directory under DUMPS"
[ "$N_FAITHFUL" -eq 1 ] || die "exactly one dump must have a null control, found $N_FAITHFUL"
[ "$N_CONTROLS" -ge 1 ] || die "no control dump"
ORDER="$FAITHFUL$CONTROLS"
N_DUMPS=$((N_CONTROLS + 1))

# build_cmd STEP ARGS...: the timeout-wrapped container command in CMD
build_cmd() {
  local step="$1"
  shift
  CMD=(timeout -k 30 "$STEP_TIMEOUT" podman run --rm --name "q4g-$step"
    --network=none --read-only --tmpfs /tmp:rw,size=256m
    --cpus=4 --memory=6g --security-opt label=disable
    -e PYTHONPATH=/work:/pydeps -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e HOME=/tmp
    -e OPENBLAS_NUM_THREADS=4 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e NUMEXPR_NUM_THREADS=4
    -v "$TREE:/work:ro" -v "$PYDEPS:/pydeps:ro" -v "$ARTIFACT:/artifact:ro"
    -v "$DUMPS:/dumps:ro" -v "$OUT:/out"
    -w /work --entrypoint /bin/sh "$IMAGE"
    -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' sh
    /opt/venv/bin/python tools/amd/goldens_qwen4.py "$@"
    --artifact /artifact --dumps /dumps --ids tools/amd/qwen4_dr2_ids.json --out /out)
}

if [ "$DRY" -eq 1 ]; then
  echo "# dry run: nothing is created; $N_DUMPS trace steps, then one compare step"
  for name in $ORDER; do
    build_cmd "trace-$name" trace --dump "$name"
    printf '%q ' "${CMD[@]}"; echo
  done
  build_cmd compare compare-v2 --v1-verdict "$V1_VERDICT"
  printf '%q ' "${CMD[@]}"; echo
  echo "# host check after the last container:"
  echo "(cd $OUT && sha256sum -c --quiet SHA256SUMS)"
  exit 0
fi

mkdir -p "$OUT" "$CAP"
STAMP="$(date -u +%Y%m%dT%H%M%S)"
{
  echo "stamp=$STAMP"
  echo "image=$IMAGE"
  echo "step_timeout_s=$STEP_TIMEOUT"
  echo "dump_order=$ORDER"
  echo "chain=bash tools/amd/goldens_chain.sh <tree> <pydeps> <artifact-dir> <dumps-dir> <out-dir> <cap-dir>"
  echo "ids=tools/amd/qwen4_dr2_ids.json"
} > "$CAP/command.txt"

bash "$TREE/tools/amd/run.sh" status > "$CAP/health-before.txt" 2>&1 || echo "health probe failed" >> "$CAP/health-before.txt"

LAST_RC=0
# run_step STEP ARGS...: one container; its rc and wall time go to rc.txt and LAST_RC
run_step() {
  local step="$1" start
  shift
  build_cmd "$step" "$@"
  start="$(date +%s)"
  set +e
  # a container left by a killed chain or a reboot would make `podman run` fail on its name
  podman rm -f "q4g-$step" >/dev/null 2>&1
  "${CMD[@]}" > "$CAP/$step.stdout.txt" 2> "$CAP/$step.stderr.txt"
  LAST_RC=$?
  set -e
  podman rm -f "q4g-$step" >/dev/null 2>&1 || true
  echo "$step rc=$LAST_RC wall_s=$(( $(date +%s) - start ))" >> "$CAP/rc.txt"
}

abort() {  # abort STEP RC
  echo "status=aborted step=$1 rc=$2" > "$CAP/END"
  exit "$2"
}

for name in $ORDER; do
  run_step "trace-$name" trace --dump "$name"
  [ "$LAST_RC" -eq 0 ] || abort "trace-$name" "$LAST_RC"
done
run_step compare compare-v2 --v1-verdict "$V1_VERDICT"
if [ "$LAST_RC" -ne 0 ] && [ "$LAST_RC" -ne 1 ]; then abort compare "$LAST_RC"; fi
COMPARE_RC="$LAST_RC"

# the host check: coreutils on the host, after the last container has exited
HC_OK=1
{
  echo "sha256sum -c over every output file"
  (cd "$OUT" && sha256sum -c --quiet SHA256SUMS) && echo "ok" || { echo "MISMATCH"; HC_OK=0; }
  want="$(jq -r .verdict_sha256 "$CAP/compare.stdout.txt" 2>/dev/null || echo missing)"
  got="$(sha256sum "$OUT/verdict.json" 2>/dev/null | cut -d' ' -f1 || true)"
  if [ -n "$got" ] && [ "$want" = "$got" ]; then echo "verdict sha256 ok"; else echo "verdict sha256 differs: want $want got $got"; HC_OK=0; fi
  if jq -e "(.dumps | length) == $N_DUMPS and .torch_blocked == true" "$OUT/verdict.json" >/dev/null; then
    echo "summary shape ok"
  else
    echo "summary shape wrong"; HC_OK=0
  fi
} > "$CAP/host-check.txt" 2>&1 || HC_OK=0
if [ "$HC_OK" -ne 1 ]; then
  echo "status=host-check-failed" > "$CAP/END"
  exit 3
fi

cp "$OUT/verdict.json" "$CAP/verdict.json"
for f in "$OUT"/verdict-*.json; do cp "$f" "$CAP/$(basename "$f")"; done
cp "$OUT/SHA256SUMS" "$CAP/SHA256SUMS"
for name in $ORDER; do
  cp "$OUT/trace-$name/trace.json" "$CAP/trace-$name.json"
  cp "$OUT/trace-pinned-$name/trace.json" "$CAP/trace-pinned-$name.json"
done
bash "$TREE/tools/amd/run.sh" status > "$CAP/health-after.txt" 2>&1 || echo "health probe failed" >> "$CAP/health-after.txt"

VERDICT="$(jq -r .verdict "$OUT/verdict.json")"
VSHA="$(sha256sum "$OUT/verdict.json" | cut -d' ' -f1)"
echo "status=complete compare_rc=$COMPARE_RC verdict=$VERDICT verdict_sha256=$VSHA host_check=ok" > "$CAP/END"
exit "$COMPARE_RC"

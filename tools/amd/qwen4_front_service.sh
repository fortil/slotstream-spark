#!/usr/bin/env bash
# Guarded standalone service wrapper for the Qwen4 HTTP front on the AMD host
# (PLAN-qwen4-front.md section 4). It starts, preflights or stops the serving
# container directly and never goes through tools/amd/run.sh, and it never
# touches a CPU thermal knob: boost and scaling_max_freq belong to the host's
# own thermal guardians, and a SIGKILL during a non-cancelable prefill would
# otherwise leave the host throttled for the resident neighbor.
#
# Subcommands:
#   start      wait-and-retry preflight, then the serving container (default)
#   preflight  one lightweight host check, no GPU device, no weights
#   stop       clean-stop trigger: STOP file plus SIGTERM to the container
#
#   qwen4_front_service.sh [start|preflight] [--wait] [--retry-interval-s N]
#       [--max-wait-s S] [--retry-on-cut 0|1] [--profile streamed|full]
#       [--image IMG] [--meminfo PATH] [--drm-root PATH] [--dry-run]
#       <tree> <models-dir> <artifact-name> <state-dir>
#   qwen4_front_service.sh stop [--dry-run] <state-dir>
#
# State under <state-dir>: run/rc.txt appends "<timestamp> <phase> rc=<n>" for
# every preflight attempt and every serve end; run/END holds one line
# "ts=<ts> status=stopped|aborted|refused|cut phase=<p> rc=<n>"; run/STOP is
# the clean-stop trigger of docs/guard.md; logs/service.log carries the
# lifecycle lines. Request telemetry lives in logs/requests.jsonl inside the
# serving container and never in this wrapper's output.
#
# Exit codes: 0 clean start/stop/preflight, 2 a wrapper or config refusal,
# 75 a guard refusal (preflight never cleared, serve refused), 76 the memory
# guard cut, 137 the kernel OOM kill of the serving container.
set -u

PROG="qwen4_front_service.sh"
PODMAN_BIN="${QWEN4_FRONT_PODMAN:-podman}"
CONTAINER_NAME="slotstream-qwen4-front"
DEFAULT_IMAGE="slotstream-amd:local"
MAX_RETRY_INTERVAL_S=120
# The pre-registered profile thresholds of PLAN-qwen4-front.md section 3:
# the neighbor GTT limit and the preflight MemAvailable floors.
NEIGHBOR_GTT_LIMIT_MIB=39612
STREAMED_FLOOR_KB=55084111
FULL_FLOOR_KB=65966671

MODE="start"
WAIT=0
RETRY_INTERVAL_S=30
MAX_WAIT_S=0            # 0 = wait until the host clears, no deadline
RETRY_ON_CUT=0
IMAGE="${SLOTSTREAM_AMD_IMAGE:-$DEFAULT_IMAGE}"
PROFILE="${SLOTSTREAM_QWEN4_PROFILE:-streamed}"
MEMINFO_PATH=""
DRM_PATH=""
DRY_RUN=0
POS1="" POS2="" POS3="" POS4="" NPOS=0
CMD=()                  # the exact podman command currently being built
CHILD=""
WATCHER=""
CYCLE_RC=0              # the last preflight attempt's exit code

usage() {
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
}

die() {  # die <rc> <message>
  printf '%s: %s\n' "$PROG" "$2" >&2
  exit "$1"
}

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

log() {
  local line
  line="$(ts) $*"
  printf '%s\n' "$line" >&2
  [ "$DRY_RUN" -eq 1 ] && return 0
  mkdir -p "$LOG_DIR"
  printf '%s\n' "$line" >> "$LOG_FILE"
}

rc_record() {  # rc_record <phase> <rc>
  [ "$DRY_RUN" -eq 1 ] && return 0
  mkdir -p "$RUN_DIR"
  printf '%s %s rc=%s\n' "$(ts)" "$1" "$2" >> "$RC_TXT"
}

end_record() {  # end_record <status> <phase> <rc>
  [ "$DRY_RUN" -eq 1 ] && return 0
  mkdir -p "$RUN_DIR"
  printf 'ts=%s status=%s phase=%s rc=%s\n' "$(ts)" "$1" "$2" "$3" > "$END_FILE"
}

json_num() {  # json_num <field> <json-text> -> the last integer value of the field
  printf '%s' "$2" | sed -n "s/.*\"$1\": \([0-9][0-9]*\).*/\1/p" | tail -n 1
}

floor_kb_for() {
  if [ "$PROFILE" = "full" ]; then printf '%s\n' "$FULL_FLOOR_KB"
  else printf '%s\n' "$STREAMED_FLOOR_KB"; fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    start|preflight|stop)
      MODE="$1"; shift ;;
    --wait)
      WAIT=1; shift ;;
    --retry-interval-s)
      [ $# -ge 2 ] || die 2 "--retry-interval-s needs a value"
      RETRY_INTERVAL_S="$2"; shift 2 ;;
    --max-wait-s)
      [ $# -ge 2 ] || die 2 "--max-wait-s needs a value"
      MAX_WAIT_S="$2"; shift 2 ;;
    --retry-on-cut)
      [ $# -ge 2 ] || die 2 "--retry-on-cut needs a value"
      RETRY_ON_CUT="$2"; shift 2 ;;
    --profile)
      [ $# -ge 2 ] || die 2 "--profile needs a value"
      PROFILE="$2"; shift 2 ;;
    --image)
      [ $# -ge 2 ] || die 2 "--image needs a value"
      IMAGE="$2"; shift 2 ;;
    --meminfo)
      [ $# -ge 2 ] || die 2 "--meminfo needs a value"
      MEMINFO_PATH="$2"; shift 2 ;;
    --drm-root)
      [ $# -ge 2 ] || die 2 "--drm-root needs a value"
      DRM_PATH="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; break ;;
    -*)
      die 2 "unknown option: $1" ;;
    *)
      NPOS=$((NPOS + 1))
      if [ "$NPOS" -gt 4 ]; then die 2 "too many positional arguments"; fi
      eval "POS$NPOS=\$1"
      shift ;;
  esac
done

case "$RETRY_INTERVAL_S" in
  ''|*[!0-9]*) die 2 "--retry-interval-s must be a positive integer" ;;
esac
[ "$RETRY_INTERVAL_S" -ge 1 ] || die 2 "--retry-interval-s must be >= 1"
[ "$RETRY_INTERVAL_S" -le "$MAX_RETRY_INTERVAL_S" ] || RETRY_INTERVAL_S="$MAX_RETRY_INTERVAL_S"
case "$MAX_WAIT_S" in
  ''|*[!0-9]*) die 2 "--max-wait-s must be a non-negative integer" ;;
esac
case "$RETRY_ON_CUT" in
  0|1) ;;
  *) die 2 "--retry-on-cut must be 0 or 1" ;;
esac
case "$PROFILE" in
  streamed|full) ;;
  *) die 2 "profile must be streamed or full, got $PROFILE" ;;
esac
case "$MODE" in
  stop)
    [ "$NPOS" -eq 1 ] || die 2 "stop takes exactly one positional: <state-dir>"
    STATE_DIR="$POS1" ;;
  *)
    [ "$NPOS" -eq 4 ] || die 2 "start and preflight take four positionals: <tree> <models-dir> <artifact-name> <state-dir>"
    TREE="$POS1"; MODELS_DIR="$POS2"; ARTIFACT="$POS3"; STATE_DIR="$POS4"
    case "$ARTIFACT" in
      ''|*[!A-Za-z0-9._-]*) die 2 "artifact name must match [A-Za-z0-9._-]+, got $ARTIFACT" ;;
    esac
    ;;
esac

RUN_DIR="$STATE_DIR/run"
LOG_DIR="$STATE_DIR/logs"
LOG_FILE="$LOG_DIR/service.log"
RC_TXT="$RUN_DIR/rc.txt"
END_FILE="$RUN_DIR/END"
STOP_FILE="$RUN_DIR/STOP"

# --- signals --------------------------------------------------------------------------------
STOP_REQUESTED=0
on_signal() { STOP_REQUESTED=1; }
serve_trap() {
  STOP_REQUESTED=1
  if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; fi
}
# Installed here, before any wait: a SIGTERM during the preflight cycle or the
# interruptible sleeps must set the flag the sleeps poll (END then records
# status=stopped phase=preflight rc=0 and STOP is removed), never kill the
# wrapper with the default disposition. run_serve swaps in serve_trap for the
# serve container and restores this afterwards.
trap on_signal TERM INT HUP

# --- the preflight driver -------------------------------------------------------------------
# One attempt touches no GPU device and allocates no weights: it reads
# /proc/meminfo and /sys/class/drm/card*/device/mem_info_gtt_used. The default
# driver is a one-shot container over the same image the serve container uses;
# a host python3 with numpy is the fallback. QWEN4_FRONT_PREFLIGHT_PY overrides
# the driver with an explicit command (tests and dry hosts), and
# QWEN4_FRONT_PODMAN replaces the podman binary.
resolve_preflight() {
  if [ -n "${QWEN4_FRONT_PREFLIGHT_PY:-}" ]; then
    PREFLIGHT_MODE="command"
  elif command -v "$PODMAN_BIN" >/dev/null 2>&1; then
    PREFLIGHT_MODE="podman"
  elif command -v python3 >/dev/null 2>&1 \
       && python3 -c 'import numpy' >/dev/null 2>&1; then
    PREFLIGHT_MODE="python3"
  else
    die 2 "no preflight driver: install podman or a python3 with numpy"
  fi
}

build_preflight_cmd() {
  CMD=()
  if [ "$PREFLIGHT_MODE" = "podman" ]; then
    # label=disable keeps the preflight container working on SELinux-enforcing
    # hosts: without it the mounted tree is unreadable and the check reports a
    # config refusal instead of the guard measurement (same flag the serve
    # command already carries for the same reason)
    CMD+=("$PODMAN_BIN" run --rm --security-opt label=disable -w /work -v "$TREE":/work:ro
          --entrypoint /opt/venv/bin/python "$IMAGE"
          tools/amd/serve_qwen4.py preflight --profile "$PROFILE")
  elif [ "$PREFLIGHT_MODE" = "command" ]; then
    # shellcheck disable=SC2086 - the hook is word-split on purpose
    CMD+=($QWEN4_FRONT_PREFLIGHT_PY preflight --profile "$PROFILE")
  else
    CMD+=(python3 "$TREE/tools/amd/serve_qwen4.py" preflight --profile "$PROFILE")
  fi
  [ -n "$MEMINFO_PATH" ] && CMD+=(--meminfo "$MEMINFO_PATH")
  [ -n "$DRM_PATH" ] && CMD+=(--drm-root "$DRM_PATH")
}

PREFLIGHT_OUT=""
PREFLIGHT_ERR=""
preflight_once() {  # -> the attempt's exit code; both streams kept in globals
  build_preflight_cmd
  local out_file
  out_file=$(mktemp) || return 2
  PREFLIGHT_OUT=""
  PREFLIGHT_ERR=$("${CMD[@]}" 2>&1 >"$out_file")
  local rc=$?
  PREFLIGHT_OUT=$(cat "$out_file" 2>/dev/null || true)
  rm -f "$out_file"
  CYCLE_RC="$rc"
  return "$rc"
}

# --- interruptible wait ---------------------------------------------------------------------
# One-second slices so SIGTERM, SIGINT and the STOP trigger land immediately;
# the plan's "sleep N & wait $!" semantics hold inside every slice.
stop_requested_now() {  # -> 0 a stop is requested, 1 keep going
  [ "$STOP_REQUESTED" -ne 0 ] && return 0
  [ -f "$STOP_FILE" ] && return 0
  return 1
}

sleep_interruptible() {  # sleep_interruptible <seconds> -> 0 done, 3 interrupted
  local remaining="$1"
  while [ "$remaining" -gt 0 ]; do
    if stop_requested_now; then return 3; fi
    sleep 1 & SLEEP_PID=$!
    wait "$SLEEP_PID" || true
    remaining=$((remaining - 1))
  done
  # A signal landing during the last slice's wait sets the flag after the loop
  # header checked it: fall through to 3, or a SIGTERM on the final slice would
  # let the preflight cycle run another attempt and start serve.
  if stop_requested_now; then return 3; fi
  return 0
}

# --- wait-and-retry cycle -------------------------------------------------------------------
# Runs preflight attempts with bounded backoff (30 s initial, doubling to the
# 120 s cap) until the host clears both thresholds. -> 0 ready, 3 stopped,
# 4 the --max-wait-s deadline expired, 5 the last attempt still refused
# (its exit code is in CYCLE_RC).
preflight_cycle() {
  local interval="$RETRY_INTERVAL_S" rc gtt mem wait_start now
  wait_start=0
  while :; do
    preflight_once
    rc=$?
    rc_record preflight "$rc"
    if [ "$rc" -eq 0 ]; then
      log "preflight ok: profile=$PROFILE gtt_used_mib=$(json_num gtt_used_mib "$PREFLIGHT_OUT") mem_avail_mib=$(json_num mem_avail_mib "$PREFLIGHT_OUT")"
      return 0
    fi
    gtt=$(json_num gtt_used_mib "$PREFLIGHT_ERR")
    mem=$(json_num mem_avail_mib "$PREFLIGHT_ERR")
    log "waiting profile=$PROFILE rc=$rc gtt_used_mib=${gtt:-unknown} mem_avail_mib=${mem:-unknown} limit_mib=$NEIGHBOR_GTT_LIMIT_MIB floor_kb=$(floor_kb_for) next_poll_s=$interval"
    if [ "$WAIT" -ne 1 ]; then
      log "no --wait: giving up after one refused attempt"
      return 5
    fi
    if [ "$MAX_WAIT_S" -gt 0 ]; then
      now=$(date +%s)
      [ "$wait_start" -eq 0 ] && wait_start="$now"
      if [ "$((now - wait_start))" -ge "$MAX_WAIT_S" ]; then
        log "--max-wait-s $MAX_WAIT_S expired while the host was occupied"
        return 4
      fi
    fi
    sleep_interruptible "$interval"
    if [ $? -eq 3 ]; then return 3; fi
    interval=$((interval * 2))
    [ "$interval" -gt "$MAX_RETRY_INTERVAL_S" ] && interval="$MAX_RETRY_INTERVAL_S"
  done
}

preflight_cycle_finish() {  # shared END/exit handling for a non-ready cycle
  case "$1" in
    3)
      log "stop trigger seen during preflight wait: staying down"
      rm -f "$STOP_FILE"
      end_record stopped preflight 0
      return 0 ;;
    4|5)
      if [ "$CYCLE_RC" -eq 75 ]; then
        log "preflight never cleared: refusing without touching the GPU"
        end_record refused preflight 75
        return 75
      fi
      log "preflight refused with rc=$CYCLE_RC: $(printf '%s' "$PREFLIGHT_ERR" | tail -n 1)"
      end_record aborted preflight "$CYCLE_RC"
      return "$CYCLE_RC" ;;
    *)
      end_record aborted preflight "$CYCLE_RC"
      return "$CYCLE_RC" ;;
  esac
}

# --- the serving container ------------------------------------------------------------------
build_serve_cmd() {
  CMD=("$PODMAN_BIN" run --rm --name "$CONTAINER_NAME"
       --cpus=4
       --security-opt label=disable
       --device /dev/kfd --device /dev/dri
       --group-add keep-groups
       --network host
       --mount type=tmpfs,dst=/cache,tmpfs-size=8g
       -v "$STATE_DIR":/cache/triton
       -v "$MODELS_DIR":/models:ro
       -v "$TREE":/work:ro
       -e HOME=/cache/triton/home
       -e TRITON_CACHE_DIR=/cache/triton/triton-cache
       -e SLOTSTREAM_TUNING_DEVICE=gfx1151
       -e SLOTIO_BACKEND=hip
       -w /work
       -e PYTHONPATH=/work
       -e PYTHONDONTWRITEBYTECODE=1
       -e SLOTSTREAM_QWEN4_PROFILE)
  [ -n "${SLOTSTREAM_QWEN4_PORT:-}" ] && CMD+=(-e SLOTSTREAM_QWEN4_PORT)
  [ -n "${SLOTSTREAM_EXTRA_BIND:-}" ] && CMD+=(-e SLOTSTREAM_EXTRA_BIND)
  [ -n "${SLOTSTREAM_API_KEY:-}" ] && CMD+=(-e SLOTSTREAM_API_KEY)
  CMD+=(--entrypoint /bin/sh "$IMAGE" -c
        "echo 1000 > /proc/self/oom_score_adj; exec /opt/venv/bin/python tools/amd/serve_qwen4.py serve --state-dir /cache/triton --bind-host 127.0.0.1 --artifact /models/$ARTIFACT --profile $PROFILE")
}

print_cmd() {  # print_cmd <label> <element...>
  local label="$1"; shift
  local quoted=""
  local arg
  for arg in "$@"; do
    quoted="$quoted $(printf '%q' "$arg")"
  done
  printf '%s:%s\n' "$label" "$quoted" >&2
}

watch_during_serve() {
  while :; do
    if [ -n "$CHILD" ] && ! kill -0 "$CHILD" 2>/dev/null; then
      return 0
    fi
    if [ -f "$STOP_FILE" ]; then
      log "stop trigger seen: SIGTERM to $CONTAINER_NAME (150 s drain inside the unit's 180 s window)"
      [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null || true
    elif [ "$STOP_REQUESTED" -ne 0 ]; then
      # a SIGTERM that landed between the fork and the serve_trap install: the
      # flag is set but nothing forwarded it to the container yet
      log "stop signal seen: SIGTERM to $CONTAINER_NAME (150 s drain inside the unit's 180 s window)"
      [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null || true
    fi
    sleep 5 & SLEEP_PID=$!
    wait "$SLEEP_PID" || true
  done
}

run_serve() {  # -> the serve container's exit code
  build_serve_cmd
  if [ "$DRY_RUN" -eq 1 ]; then
    print_cmd serve "${CMD[@]}"
    return 0
  fi
  mkdir -p "$STATE_DIR" "$LOG_DIR" "$RUN_DIR"
  log "serve starting profile=$PROFILE image=$IMAGE container=$CONTAINER_NAME"
  # The reposo checker reads run/START as the serving-window start: refresh it at
  # every real container launch so a retry restarts the idle clock with the window.
  printf '%s\n' "$(date -u +%s)" > "$RUN_DIR/START"
  # Clear a dead leftover container from a crash without ever touching a live one
  # (never -f: .model.lock stays authoritative; a live container is never killed).
  "$PODMAN_BIN" rm --ignore "$CONTAINER_NAME" >/dev/null 2>&1 || true
  CHILD=""
  "${CMD[@]}" > >(tee -a "$LOG_FILE" >&2) 2>&1 &
  CHILD=$!
  trap serve_trap TERM INT HUP
  watch_during_serve &
  WATCHER=$!
  local rc=0
  wait "$CHILD" || rc=$?
  # A signal-interrupted wait returns >128 while the child is still draining:
  # keep waiting and let the final reap decide rc, so a clean stop records
  # status=stopped serve rc=0 instead of the interrupted wait's 143.
  while kill -0 "$CHILD" 2>/dev/null; do
    rc=0
    wait "$CHILD" || rc=$?
  done
  CHILD=""
  trap on_signal TERM INT HUP
  kill "$WATCHER" 2>/dev/null || true
  wait "$WATCHER" 2>/dev/null || true
  if [ -f "$STOP_FILE" ]; then
    log "clean-stop trigger consumed"
    rm -f "$STOP_FILE"
  fi
  return "$rc"
}

# --- subcommands ----------------------------------------------------------------------------
cmd_start() {
  local cycle_rc rc
  if [ "$DRY_RUN" -eq 1 ]; then
    log "dry-run mode=start profile=$PROFILE image=$IMAGE podman=$PODMAN_BIN"
    log "dry-run thresholds: gtt_used_mib <= $NEIGHBOR_GTT_LIMIT_MIB, MemAvailable >= $(floor_kb_for) kB ($PROFILE)"
    log "dry-run wait: retry_interval=${RETRY_INTERVAL_S}s backoff doubling to the ${MAX_RETRY_INTERVAL_S}s cap, max_wait=${MAX_WAIT_S}s (0 = unlimited), retry_on_cut=$RETRY_ON_CUT"
    resolve_preflight
    build_preflight_cmd
    print_cmd preflight "${CMD[@]}"
    build_serve_cmd
    print_cmd serve "${CMD[@]}"
    log "dry-run stop path: touch $STOP_FILE, then podman stop -t 150 $CONTAINER_NAME; nothing was created"
    return 0
  fi
  if [ -f "$STOP_FILE" ]; then
    rm -f "$STOP_FILE"
    log "stop trigger present at start: staying down"
    end_record stopped preflight 0
    return 0
  fi
  # Stamp the serving-window start before the first preflight attempt; the reposo
  # checker anchors its idle clock on this file (run_serve refreshes it at launch).
  mkdir -p "$RUN_DIR"
  printf '%s\n' "$(date -u +%s)" > "$RUN_DIR/START"
  resolve_preflight
  preflight_cycle
  cycle_rc=$?
  if [ "$cycle_rc" -ne 0 ]; then
    preflight_cycle_finish "$cycle_rc"
    return $?
  fi

  local cut_retry=0
  while :; do
    run_serve
    rc=$?
    rc_record serve "$rc"
    case "$rc" in
      0)
        end_record stopped serve 0
        return 0 ;;
      2)
        log "config, bind or artifact-hash refusal (rc 2): never retried"
        end_record aborted serve 2
        return 2 ;;
      75)
        if [ "$WAIT" -eq 1 ]; then
          log "serve refused (rc 75): re-entering the wait-and-retry loop"
          preflight_cycle
          cycle_rc=$?
          if [ "$cycle_rc" -ne 0 ]; then
            preflight_cycle_finish "$cycle_rc"
            return $?
          fi
          continue
        else
          log "serve refused (rc 75) without --wait: not retrying"
          end_record refused serve 75
          return 75
        fi ;;
      76)
        if [ "$RETRY_ON_CUT" -eq 1 ] && [ "$cut_retry" -eq 0 ]; then
          cut_retry=1
          log "memory guard cut (rc 76): one retry allowed after a clean preflight"
          preflight_cycle
          cycle_rc=$?
          if [ "$cycle_rc" -eq 0 ]; then continue; fi
          log "preflight did not clear after the cut: staying down"
        else
          log "memory guard cut (rc 76): operator inspection required"
        fi
        end_record cut serve 76
        return 76 ;;
      137)
        log "kernel OOM kill (rc 137): never auto-restarted, inspect the host first"
        end_record aborted serve 137
        return 137 ;;
      *)
        log "serve ended with rc=$rc: aborted"
        end_record aborted serve "$rc"
        return "$rc" ;;
    esac
  done
}

cmd_preflight() {
  resolve_preflight
  if [ "$DRY_RUN" -eq 1 ]; then
    log "dry-run mode=preflight profile=$PROFILE"
    build_preflight_cmd
    print_cmd preflight "${CMD[@]}"
    return 0
  fi
  preflight_once
  local rc=$?
  rc_record preflight "$rc"
  [ -n "$PREFLIGHT_OUT" ] && printf '%s\n' "$PREFLIGHT_OUT"
  if [ "$rc" -ne 0 ]; then
    log "preflight refused rc=$rc: $(printf '%s' "$PREFLIGHT_ERR" | tail -n 1)"
  fi
  return "$rc"
}

cmd_stop() {
  if [ "$DRY_RUN" -eq 1 ]; then
    log "dry-run mode=stop state_dir=$STATE_DIR"
    log "dry-run stop path: touch $STOP_FILE, then podman stop -t 150 $CONTAINER_NAME; nothing was created"
    return 0
  fi
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  touch "$STOP_FILE"
  log "stop requested: STOP trigger written, SIGTERM to $CONTAINER_NAME with a 150 s drain"
  if command -v "$PODMAN_BIN" >/dev/null 2>&1; then
    "$PODMAN_BIN" stop -t 150 "$CONTAINER_NAME" \
      || log "podman stop returned nonzero (the container may already be gone)"
  else
    log "podman not found: the STOP trigger alone stops the serving wrapper's serve loop"
  fi
  # The trigger stays until the serving wrapper consumes it after its container
  # exits ("clean-stop trigger consumed"); with no wrapper running it stays as
  # the staying-down signal the next start consumes.
  log "stop subcommand done: END is written by the serving wrapper when its container exits"
  return 0
}

case "$MODE" in
  start) cmd_start ;;
  preflight) cmd_preflight ;;
  stop) cmd_stop ;;
esac
exit $?

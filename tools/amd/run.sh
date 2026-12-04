#!/usr/bin/env bash
# Host wrapper for every AMD run (plan v2 step 3). Reproducible image, reversible thermal
# discipline, one model at a time, neighbor-safe:
#   tools/amd/run.sh status                  # health probe (the LLM-gate HEALTH command)
#   tools/amd/run.sh <image> CMD [ARGS...]   # probe, apply knobs, run, restore, probe
#
# Thermal knobs are fail-closed: the exit trap is installed before any knob is touched, every
# read/restore happens before its write, any failure to APPLY aborts before the container
# starts, and any failure to RESTORE changes the exit code and keeps the per-run save directory
# for manual recovery. Boost's original value is saved and restored, not blindly rewritten to 1.
# Every run gets its own state directory, so concurrent runs never clobber each other's saves.
set -euo pipefail

IMAGE="${SLOTSTREAM_AMD_IMAGE:-slotstream-amd:local}"
CPU_CEILING_KHZ="${SLOTSTREAM_CPU_CEILING_KHZ:-3000000}"
TRITON_CACHE_HOST="${SLOTSTREAM_TRITON_CACHE:-$HOME/slotstream-amd/triton-cache}"
MODELS_HOST="${SLOTSTREAM_MODELS:-$HOME/models}"

probe() {  # one-line health snapshot; never fails the run by itself
  local mem cpu gpu gtt load
  mem=$(awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo "?")
  cpu=$(for f in /sys/class/hwmon/hwmon*; do
          [ -r "$f/name" ] && grep -q k10temp "$f/name" 2>/dev/null && cat "$f/temp1_input" 2>/dev/null && break
        done | awk '{printf "%.1f", $1/1000}')
  gpu=$(for f in /sys/class/hwmon/hwmon*; do
          [ -r "$f/name" ] && grep -q amdgpu "$f/name" 2>/dev/null && cat "$f/temp1_input" 2>/dev/null && break
        done | awk '{printf "%.1f", $1/1000}')
  gtt=""
  for c in /sys/class/drm/card?/device; do
    if [ -r "$c/mem_info_gtt_used" ]; then
      gtt=$(awk '{printf "%d", $1/1024/1024}' "$c/mem_info_gtt_used")
      break
    fi
  done
  load=$(cut -d' ' -f1 /proc/loadavg)
  echo "health: mem_avail_mib=${mem} cpu_c=${cpu:-?} gpu_c=${gpu:-?} gtt_used_mib=${gtt:-?} load1=${load}"
}

apply_knobs() {  # fails (non-zero) if ANY save or write fails, before the container starts
  sudo -n /bin/sh -c '
    set -e
    d="$1"; ceil="$2"
    cat /sys/devices/system/cpu/cpufreq/boost > "$d/boost.tmp" && mv "$d/boost.tmp" "$d/boost"
    echo 0 > /sys/devices/system/cpu/cpufreq/boost
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do
      cpu=$(basename "$(dirname "$(dirname "$f")")")
      cat "$f" > "$d/freq-$cpu.tmp" && mv "$d/freq-$cpu.tmp" "$d/freq-$cpu.save"
      echo "$ceil" > "$f"
    done
  ' apply "$SAVE_DIR" "$CPU_CEILING_KHZ"
}

restore_knobs() {  # tries everything; non-zero if any piece of state remains unrestored
  sudo -n /bin/sh -c '
    bad=0
    d="$1"
    if [ -s "$d/boost" ]; then
      cat "$d/boost" > /sys/devices/system/cpu/cpufreq/boost || bad=1
    fi
    for s in "$d"/freq-*.save; do
      [ -s "$s" ] || continue
      cpu=${s##"$d"/freq-}; cpu=${cpu%.save}
      cat "$s" > "/sys/devices/system/cpu/$cpu/cpufreq/scaling_max_freq" || bad=1
    done
    [ "$bad" = 0 ] || exit 9
  ' restore "$SAVE_DIR"
}

on_exit() {
  local orig=$?
  if [ "${KNOBS_APPLIED:-0}" != "1" ]; then
    exit "$orig"
  fi
  if restore_knobs; then
    rm -rf "$SAVE_DIR"
    exit "$orig"
  fi
  # a host left modified outranks whatever the container returned
  echo "run.sh: host thermal state NOT fully restored; saves kept in $SAVE_DIR for manual recovery" >&2
  exit 8
}

if [ "${1:-}" = "status" ]; then
  probe
  exit 0
fi

if [ $# -lt 2 ]; then
  echo "usage: run.sh status | run.sh <image> CMD [ARGS...]" >&2
  exit 2
fi
IMAGE="$1"; shift

if ! command -v sudo > /dev/null || ! sudo -n true 2> /dev/null; then
  if [ "${RUN_ALLOW_UNSAFE:-0}" != "1" ]; then
    echo "run.sh: no passwordless sudo for the thermal knobs; refusing a heavy run (RUN_ALLOW_UNSAFE=1 overrides)" >&2
    exit 3
  fi
else
  trap on_exit EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  SAVE_DIR=$(mktemp -d /tmp/amd-run-state-XXXXXX)
  # the flag goes up BEFORE applying: from this point the knobs may be partially applied and
  # every exit path - including an apply failure - must restore
  KNOBS_APPLIED=1
  apply_knobs  # a failure aborts here, with the trap restoring what got applied
fi

mkdir -p "$TRITON_CACHE_HOST"
probe
set +e
podman run --rm \
  --cpus=4 \
  --security-opt label=disable \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  -e HOME=/cache \
  -e SLOTSTREAM_TUNING_DEVICE=gfx1151 \
  -e SLOTIO_BACKEND=hip \
  --mount type=tmpfs,dst=/cache,tmpfs-size=8g \
  -v "$TRITON_CACHE_HOST:/cache/triton" \
  -v "$MODELS_HOST:/models:ro" \
  -v "$PWD:/work:ro" \
  -w /work \
  --entrypoint /bin/sh \
  "$IMAGE" -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' /bin/sh "$@"
rc=$?
set -e
probe
exit $rc

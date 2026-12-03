#!/usr/bin/env bash
# Host wrapper for every AMD run (plan v2 step 3). Reproducible image, reversible thermal
# discipline, one model at a time, neighbor-safe:
#   tools/amd/run.sh status                  # health probe (the LLM-gate HEALTH command)
#   tools/amd/run.sh <image> CMD [ARGS...]   # probe, apply knobs, run, restore, probe
#
# Knobs applied for the duration of the run and always restored on exit:
#   --cpus=4, CPU boost off, per-cpu scaling_max_freq ceiling 3000 MHz (needs sudo -n;
#   without it the heavy run refuses unless RUN_ALLOW_UNSAFE=1).
# The container gets oom_score_adj 1000, /dev/kfd + /dev/dri, keep-groups, SELinux label
# disabled, a tmpfs /cache as HOME and a persistent Triton cache bind under it.
set -euo pipefail

IMAGE="${SLOTSTREAM_AMD_IMAGE:-slotstream-amd:local}"
CPU_CEILING_KHZ="${SLOTSTREAM_CPU_CEILING_KHZ:-3000000}"
TRITON_CACHE_HOST="${SLOTSTREAM_TRITON_CACHE:-$HOME/slotstream-amd/triton-cache}"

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

apply_knobs() {
  sudo -n /bin/sh -c '
    echo 0 > /sys/devices/system/cpu/cpufreq/boost || true
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do
      cat "$f" > /tmp/amd-run-freq-$(basename $(dirname $(dirname "$f"))).save 2>/dev/null || true
      echo '"$CPU_CEILING_KHZ"' > "$f" 2>/dev/null || true
    done
  '
}

restore_knobs() {
  sudo -n /bin/sh -c '
    for s in /tmp/amd-run-freq-*.save; do
      [ -e "$s" ] || continue
      cpu=${s#/tmp/amd-run-freq-}
      cpu=${cpu%.save}
      # keep the save file until the value is actually written back
      cat "$s" > /sys/devices/system/cpu/$cpu/cpufreq/scaling_max_freq && rm -f "$s"
    done
    echo 1 > /sys/devices/system/cpu/cpufreq/boost || true
  ' || true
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
  apply_knobs
  trap restore_knobs EXIT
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
  -v "$PWD:/work:ro" \
  -w /work \
  --entrypoint /bin/sh \
  "$IMAGE" -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' /bin/sh "$@"
rc=$?
set -e
probe
exit $rc

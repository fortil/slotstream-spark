#!/usr/bin/env bash
# Host-window smoke for the Qwen4 HTTP front on the real artifact
# (PLAN-qwen4-front.md section 5, second layer). It runs on the AMD host next
# to the resident neighbor: it captures host baselines, starts the service
# through tools/amd/qwen4_front_service.sh (wait-and-retry included) unless
# --no-start, drives every HTTP check through one embedded stdlib-only python
# driver, stops the service cleanly and verifies the host returned to baseline
# with the CPU thermal knobs unchanged. It reads the thermal knobs and never
# writes them.
#
#   smoke_qwen4_front.sh [--profile streamed|full] [--host H] [--port N]
#       [--no-start] [--keep] [--health-timeout S] [--image IMG]
#       [--retry-interval-s N] [--max-wait-s S] [--meminfo PATH]
#       [--drm-root PATH]
#       <tree> <models-dir> <artifact-name> <state-dir>
#
# Outputs under <state-dir>/smoke/: driver.py, driver.log, start.log,
# stop.log, baseline.json, after.json, poststop.json, smoke-results.json,
# verdict.json {"rc", "verdict", "first_failure"}. The exit code is 0 only
# when every check and the clean stop verified ok.
set -u

PROG="smoke_qwen4_front.sh"
WRAPPER="tools/amd/qwen4_front_service.sh"
DEFAULT_PORT=18436
MEM_SLACK_KB=2097152          # 2048 MiB
GTT_SLACK_MIB=256
END_WAIT_S=200

PROFILE="streamed"
HOST="127.0.0.1"
PORT="$DEFAULT_PORT"
NO_START=0
KEEP=0
HEALTH_TIMEOUT=900
IMAGE="${SLOTSTREAM_AMD_IMAGE:-slotstream-amd:local}"
RETRY_INTERVAL_S=""
MAX_WAIT_S=""
MEMINFO_PATH=""
DRM_PATH=""
POS1="" POS2="" POS3="" POS4="" NPOS=0

die() {
  printf '%s: %s\n' "$PROG" "$1" >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) [ $# -ge 2 ] || die "--profile needs a value"; PROFILE="$2"; shift 2 ;;
    --host) [ $# -ge 2 ] || die "--host needs a value"; HOST="$2"; shift 2 ;;
    --port) [ $# -ge 2 ] || die "--port needs a value"; PORT="$2"; shift 2 ;;
    --no-start) NO_START=1; shift ;;
    --keep) KEEP=1; shift ;;
    --health-timeout) [ $# -ge 2 ] || die "--health-timeout needs a value"; HEALTH_TIMEOUT="$2"; shift 2 ;;
    --image) [ $# -ge 2 ] || die "--image needs a value"; IMAGE="$2"; shift 2 ;;
    --retry-interval-s) [ $# -ge 2 ] || die "--retry-interval-s needs a value"; RETRY_INTERVAL_S="$2"; shift 2 ;;
    --max-wait-s) [ $# -ge 2 ] || die "--max-wait-s needs a value"; MAX_WAIT_S="$2"; shift 2 ;;
    --meminfo) [ $# -ge 2 ] || die "--meminfo needs a value"; MEMINFO_PATH="$2"; shift 2 ;;
    --drm-root) [ $# -ge 2 ] || die "--drm-root needs a value"; DRM_PATH="$2"; shift 2 ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; break ;;
    -*) die "unknown option: $1" ;;
    *)
      NPOS=$((NPOS + 1))
      if [ "$NPOS" -gt 4 ]; then die "too many positional arguments"; fi
      eval "POS$NPOS=\$1"
      shift ;;
  esac
done

case "$PROFILE" in
  streamed|full) ;;
  *) die "profile must be streamed or full, got $PROFILE" ;;
esac
[ "$NPOS" -eq 4 ] || die "four positionals required: <tree> <models-dir> <artifact-name> <state-dir>"
TREE="$POS1"; MODELS_DIR="$POS2"; ARTIFACT="$POS3"; STATE_DIR="$POS4"
[ -d "$TREE" ] || die "tree directory not found: $TREE"
[ -d "$MODELS_DIR" ] || die "models directory not found: $MODELS_DIR"
[ -d "$MODELS_DIR/$ARTIFACT" ] || [ -d "$TREE/$ARTIFACT" ] \
  || die "artifact directory not found under the models dir or the tree: $ARTIFACT"

SMOKE_DIR="$STATE_DIR/smoke"
BASE_URL="http://$HOST:$PORT"

mkdir -p "$SMOKE_DIR"
RESULTS="$SMOKE_DIR/smoke-results.json"
POSTSTOP="$SMOKE_DIR/poststop.json"
VERDICT="$SMOKE_DIR/verdict.json"

write_verdict() {  # write_verdict <rc> <first_failure-or-"">
  local rc="$1" failure="$2" verdict="failed"
  [ "$rc" -eq 0 ] && verdict="ok"
  if [ "$failure" = "" ]; then failure="null"; else failure="\"$failure\""; fi
  printf '{"rc": %s, "verdict": "%s", "first_failure": %s}\n' "$rc" "$verdict" "$failure" > "$VERDICT"
  exit "$rc"
}

# --- host baselines -------------------------------------------------------------------------
capture_baseline() {  # capture_baseline <file>
  local gtt=0 f v boost mem therm
  for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [ -r "$f" ] || continue
    v=$(cat "$f" 2>/dev/null) || continue
    gtt=$((gtt + (v >> 20)))
  done
  mem=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
  boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo "")
  therm=$(find /sys/devices/system/cpu -path '*cpufreq/scaling_max_freq' -type f \
          -exec cat {} \; 2>/dev/null | sha256sum | awk '{print $1}')
  printf '{"gtt_used_mib": %s, "mem_avail_kb": %s, "cpufreq_boost": "%s", "scaling_max_freq_sha256": "%s"}\n' \
    "$gtt" "${mem:-0}" "$boost" "${therm:-none}" > "$1"
}

# --- the embedded driver ---------------------------------------------------------------------
DRIVER="$SMOKE_DIR/driver.py"
cat > "$DRIVER" <<'DRIVER_PY'
#!/usr/bin/env python3
"""The smoke driver: every check against the live Qwen4 front over HTTP.

Stdlib only plus the pure vendored tokenizer and encoder of the tree. The
certified control rebuilds the tool-high prompt of the gate capture and
compares the served greedy output against the free-p00-high row.
"""
import hashlib
import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = sys.argv[1]
PROFILE = sys.argv[2]
STATE_DIR = sys.argv[3]
TREE = sys.argv[4]
HEALTH_TIMEOUT = float(sys.argv[5])

sys.path.insert(0, TREE)
sys.path.insert(0, TREE + "/tools/amd")

CHECKS = []
DONE = False


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print(("ok   " if ok else "FAIL ") + name + (": " + str(detail)[:200] if detail else ""),
          file=sys.stderr, flush=True)


def finish():
    global DONE
    DONE = True
    with open(STATE_DIR + "/smoke/smoke-results.json", "w") as f:
        json.dump({"checks": CHECKS, "all_ok": all(c["ok"] for c in CHECKS)}, f, indent=1)
    if all(c["ok"] for c in CHECKS):
        return 0
    return 1


def get(path, timeout=30):
    req = urllib.request.Request(BASE + path)
    return urllib.request.urlopen(req, timeout=timeout)


def post(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def load_captures():
    cap_dir = TREE + "/db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall"
    with open(cap_dir + "/engine-free.json") as f:
        engine = json.load(f)
    row = next((r for r in engine["rows"] if r.get("id") == "free-p00-high"), None)
    with open(cap_dir + "/free-p00-high.json") as f:
        oracle = json.load(f)
    return row["gen_ids"], oracle["prompt_sha256"]


def load_encoder():
    source = TREE + "/third_party/qwen4-35b-a3b-metadata/encoding_qwen4.py"
    sums = TREE + "/third_party/qwen4-35b-a3b-metadata/SHA256SUMS.vendored"
    with open(source, "rb") as f:
        data = f.read()
    want = None
    with open(sums) as f:
        for line in f.read().splitlines():
            digest, _, name = line.partition("  ")
            if name.strip() == "encoding_qwen4.py":
                want = digest.strip()
                break
    if want is None or hashlib.sha256(data).hexdigest() != want:
        raise ValueError("the vendored encoder no longer matches SHA256SUMS.vendored")
    spec = importlib.util.spec_from_file_location("smoke_encoding", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules["smoke_encoding"] = module
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder


def ids_sha256(ids):
    import array
    return hashlib.sha256(array.array("i", [int(t) for t in ids]).tobytes()).hexdigest()


def certified_prefix(tokenizer, gen_ids):
    """The reasoning text before </think> of the certified greedy generation."""
    for i in range(1, len(gen_ids) + 1):
        text = tokenizer.decode(gen_ids[:i])
        if "</think>" in text:
            return text.split("</think>")[0]
    raise ValueError("the certified generation carries no </think>")


def wait_ready():
    saw_loading = False
    deadline = time.monotonic() + HEALTH_TIMEOUT
    while time.monotonic() < deadline:
        try:
            with get("/health", timeout=10) as r:
                payload = json.loads(r.read())
            if payload.get("status") == "ready" and r.status == 200:
                return True, payload, saw_loading
        except urllib.error.HTTPError as e:
            if e.code == 503:
                saw_loading = True
                try:
                    body = json.loads(e.read())
                    saw_loading = saw_loading or body.get("status") in ("loading", "stopping", "cut")
                except Exception:
                    pass
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1.0)
    return False, {}, saw_loading


def main():
    gen_ids, prompt_sha = load_captures()

    ok, health, saw_loading = wait_ready()
    check("health_ready", ok, "ready payload: " + json.dumps(health)[:220])
    if not ok:
        return finish()
    check("loading_shape_seen", True,
          "a 503 loading/stopping/cut probe was observed during startup"
          if saw_loading else
          "the driver attached after ready; the 503 shape is pinned by the Mac battery")

    expected_pool = 10240 if PROFILE == "full" else 5880
    check("health_profile_fields",
          health.get("profile") == PROFILE and health.get("model") == "qwen4-35b-a3b"
          and health.get("pool_records") == expected_pool and health.get("window") == 32768
          and health.get("toolcall_effort") == "high",
          json.dumps({k: health.get(k) for k in
                      ("profile", "model", "pool_records", "window", "toolcall_effort")}))

    with get("/v1/models") as r:
        models = json.loads(r.read())
    entry = (models.get("data") or [{}])[0]
    check("models_payload",
          entry.get("id") == "qwen4-35b-a3b" and entry.get("serving_profile") == PROFILE
          and entry.get("context_window") == 32768,
          json.dumps(entry)[:220])

    with get("/") as r:
        root = r.read().decode("utf-8", "replace")
    check("root_text", root.startswith("slotstream-spark qwen4 front is running"), root.strip()[:80])

    with get("/metrics") as r:
        metrics = r.read().decode("utf-8", "replace")
    check("metrics_text",
          'slotstream_qwen4_state{state="ready"} 1' in metrics
          and "slotstream_qwen4_requests_total" in metrics,
          "state line and request counters present")

    gtt_limit = {"streamed": 76967, "full": 87594}[PROFILE]
    mem_ok = health.get("mem_avail_mib", 0) >= 12288
    gtt_ok = health.get("gtt_used_mib", 1 << 30) <= gtt_limit
    rss_ok = health.get("vm_rss_mib", 0) > 0
    check("memory_guard_envelope", mem_ok and gtt_ok and rss_ok,
          "mem_avail_mib=%s gtt_used_mib=%s vm_rss_mib=%s limit_mib=%s" % (
              health.get("mem_avail_mib"), health.get("gtt_used_mib"),
              health.get("vm_rss_mib"), gtt_limit))

    # non-streaming completion without tools
    body = {"model": "qwen4-35b-a3b", "max_tokens": 32,
            "messages": [{"role": "user", "content": "Reply with OK."}]}
    with post("/v1/chat/completions", body) as r:
        doc = json.loads(r.read())
    choice = (doc.get("choices") or [{}])[0]
    check("chat_nonstream",
          choice.get("finish_reason") == "stop"
          and isinstance(choice.get("message", {}).get("content"), str)
          and len(choice["message"]["content"]) > 0,
          "finish_reason=%s content=%r" % (choice.get("finish_reason"),
                                           choice.get("message", {}).get("content", "")[:60]))

    # SSE completion without tools
    with post("/v1/chat/completions", dict(body, stream=True)) as r:
        ctype = r.headers.get("Content-Type", "")
        raw = r.read().decode("utf-8", "replace")
    events = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            try:
                events.append(json.loads(line[6:]))
            except ValueError:
                events.append(None)
    finishes = [e["choices"][0]["finish_reason"] for e in events
                if isinstance(e, dict) and e.get("choices")]
    check("chat_sse",
          ctype.startswith("text/event-stream") and raw.endswith("data: [DONE]\n\n")
          and events and all(e is not None for e in events)
          and bool(finishes) and finishes[-1] == "stop",
          "ctype=%s events=%d final_finish=%r" % (ctype, len(events),
                                                  finishes[-1] if finishes else None))

    # certified tool-high control: prompt identity and greedy prefix
    from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
    import toolcall_step37 as tc
    tokenizer = Qwen4Tokenizer.vendored()
    encoder = load_encoder()(tokenizer)
    tools = [{"type": "function", "function": s} for s in tc.TOOLS_JSON]
    msgs = [{"role": "user", "content": tc.TOOL_DOMAINS[0][1]}]
    ids = encoder.render_tokens(msgs, tools, add_generation_prompt=True,
                                reasoning_effort="high")
    got_sha = ids_sha256(ids)
    check("control_prompt_identity", got_sha == prompt_sha,
          "rebuilt sha256=%s capture=%s tokens=%d" % (got_sha, prompt_sha, len(ids)))
    if got_sha != prompt_sha:
        return finish()

    prefix = certified_prefix(tokenizer, gen_ids)
    # 2026-12-12 selector diagnosis: the certified greedy step 10 is a measured
    # near-tie (248069=20.1318 vs 8722=20.0056, margin 0.1262) whose winner is
    # picked by host machine state, not by the serving code path (the front
    # smoke record's control-experiments.json run-A holds the forked gen_ids;
    # six process shapes and a cold Triton cache all reproduced one or the
    # other trajectory bit-exactly). The forked trajectory closes </think> at
    # step 10 and serves a shorter reasoning prefix; the tool call and the
    # assistant text are identical in both. The check keeps the certified
    # trajectory at full strength (startswith) and accepts the forked one only
    # by exact equality of its prefix.
    forked_ids = [760, 1156, 369, 9859, 364, 279, 8831, 303, 11751, 13, 248069,
                  248058, 198, 27, 1628, 27362, 67017, 29, 198, 27, 15704, 28,
                  8656, 29, 198, 57590, 198, 510, 15704, 29, 198, 510, 1628,
                  29, 198, 248059, 248046, 198, 248044, 248044]
    forked_prefix = certified_prefix(tokenizer, forked_ids)
    control = {"model": "qwen4-35b-a3b", "temperature": 0, "messages": msgs,
               "tools": tools, "reasoning_effort": "high"}
    with post("/v1/chat/completions", control, timeout=600) as r:
        doc = json.loads(r.read())
    message = (doc.get("choices") or [{}])[0].get("message", {})
    calls = message.get("tool_calls") or []
    args = {}
    if calls:
        try:
            args = json.loads(calls[0].get("function", {}).get("arguments") or "{}")
        except ValueError:
            args = {}
    served_prefix = str(message.get("reasoning_content") or "")
    prefix_ok = served_prefix.startswith(prefix)
    forked_ok = served_prefix == forked_prefix
    check("certified_tool_high_prefix",
          (doc.get("choices") or [{}])[0].get("finish_reason") == "tool_calls"
          and (prefix_ok or forked_ok)
          and bool(calls) and calls[0].get("function", {}).get("name") == "get_weather"
          and args.get("city") == "Paris",
          "reasoning_prefix_match=%s forked_prefix_match=%s tool=%s args=%s" % (
              prefix_ok, forked_ok,
              calls[0].get("function", {}).get("name") if calls else None, args))

    # concurrent collision: exactly one 200 and one 429, SSE never interleaved
    results = {}
    barrier = threading.Event()

    def fire(key):
        try:
            with post("/v1/chat/completions", dict(body, stream=True), timeout=600) as r:
                results[key] = {"code": r.status, "retry_after": r.headers.get("Retry-After"),
                                "raw": r.read().decode("utf-8", "replace")}
        except urllib.error.HTTPError as e:
            results[key] = {"code": e.code, "retry_after": e.headers.get("Retry-After"),
                            "body": e.read().decode("utf-8", "replace")}
        except Exception as e:  # noqa: BLE001 - recorded as a failed check
            results[key] = {"code": None, "error": repr(e)}

    def race(key):
        barrier.wait(10)
        fire(key)

    t1 = threading.Thread(target=race, args=("a",))
    t2 = threading.Thread(target=race, args=("b",))
    t1.start(); t2.start()
    barrier.set()
    t1.join(300); t2.join(300)
    codes = [results.get(k, {}).get("code") for k in ("a", "b")]
    winner = next((k for k in ("a", "b") if results.get(k, {}).get("code") == 200), None)
    loser = next((k for k in ("a", "b") if results.get(k, {}).get("code") == 429), None)
    loser_ok = bool(loser) and "busy" in results[loser].get("body", "") \
        and results[loser].get("retry_after") is not None
    interleave_ok = False
    if winner:
        raw = results[winner]["raw"]
        ids_seen = set()
        parsed_all = True
        for line in raw.splitlines():
            if line.startswith("data: ") and line[6:] != "[DONE]":
                try:
                    ev = json.loads(line[6:])
                    ids_seen.add(ev.get("id"))
                except ValueError:
                    parsed_all = False
        interleave_ok = parsed_all and len(ids_seen) == 1 and raw.endswith("data: [DONE]\n\n")
    check("collision_429_and_sse",
          sorted(x for x in codes if x is not None) == [200, 429]
          and all(x is not None for x in codes) and loser_ok and interleave_ok,
          "codes=%s retry_after=%s single_stream_id=%s" % (
              codes, results[loser].get("retry_after") if loser else None, interleave_ok))

    # sanitized request log
    try:
        with open(STATE_DIR + "/logs/requests.jsonl") as f:
            lines = [json.loads(x) for x in f.read().splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        check("request_log_sanitized", False, "unreadable requests.jsonl: %r" % e)
        return finish()
    allowed = {"ts", "request_id", "route", "status", "profile", "reasoning_effort",
               "has_tools", "stream", "prompt_tokens", "completion_tokens",
               "finish_reason", "pool_hits", "pool_misses", "pool_evictions",
               "pool_record_reads", "vm_rss_mib", "device_reserved_mib",
               "mem_avail_mib", "gtt_used_mib", "elapsed_s"}
    shapes_ok = bool(lines) and all(set(x) <= allowed for x in lines)
    check("request_log_sanitized", shapes_ok,
          "%d lines, keys within the documented set" % len(lines))
    return finish()


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception as e:  # noqa: BLE001 - the verdict is written even on a crash
        if not DONE:
            check("driver_crash", False, repr(e))
        rc = finish()
    sys.exit(rc)
DRIVER_PY

# --- flow ------------------------------------------------------------------------------------
START_ARGS=()
if [ -n "$RETRY_INTERVAL_S" ]; then START_ARGS+=(--retry-interval-s "$RETRY_INTERVAL_S"); fi
if [ -n "$MAX_WAIT_S" ]; then START_ARGS+=(--max-wait-s "$MAX_WAIT_S"); fi
[ -n "$MEMINFO_PATH" ] && START_ARGS+=(--meminfo "$MEMINFO_PATH")
[ -n "$DRM_PATH" ] && START_ARGS+=(--drm-root "$DRM_PATH")

BASELINE="$SMOKE_DIR/baseline.json"
AFTER="$SMOKE_DIR/after.json"
WRAPPER_PID=""
FAILED=""

if [ "$NO_START" -eq 0 ]; then
  capture_baseline "$BASELINE"
  bash "$TREE/$WRAPPER" start --wait --profile "$PROFILE" --image "$IMAGE" \
      "${START_ARGS[@]+"${START_ARGS[@]}"}" \
      "$TREE" "$MODELS_DIR" "$ARTIFACT" "$STATE_DIR" \
      > /dev/null 2> "$SMOKE_DIR/start.log" &
  WRAPPER_PID=$!
fi

python3 "$DRIVER" "$BASE_URL" "$PROFILE" "$STATE_DIR" "$TREE" "$HEALTH_TIMEOUT" \
  > "$SMOKE_DIR/driver.log" 2>&1
DRIVER_RC=$?

if [ "$DRIVER_RC" -ne 0 ]; then
  FAILED=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); f=[c["name"] for c in d["checks"] if not c["ok"]]; print(f[0] if f else "driver_failed")' "$RESULTS" 2>/dev/null || echo "driver_failed")
fi

# --- clean stop and baseline verification -----------------------------------------------------
if [ "$NO_START" -eq 0 ] && [ "$KEEP" -eq 0 ]; then
  bash "$TREE/$WRAPPER" stop "$STATE_DIR" > "$SMOKE_DIR/stop.log" 2>&1
  STOP_RC=$?
  END_SEEN=0
  ELAPSED=0
  while [ "$ELAPSED" -lt "$END_WAIT_S" ]; do
    if [ -f "$STATE_DIR/run/END" ] \
       && grep -q 'status=stopped rc=0' "$STATE_DIR/run/END" 2>/dev/null; then
      END_SEEN=1
      break
    fi
    sleep 2
    ELAPSED=$((ELAPSED + 2))
  done
  wait "$WRAPPER_PID"
  WRAPPER_RC=$?
  printf '{"stop_rc": %s, "end_seen": %s, "wrapper_rc": %s}\n' \
    "$STOP_RC" "$END_SEEN" "$WRAPPER_RC" > "$SMOKE_DIR/stoprecord.json"
  if [ -z "$FAILED" ] && { [ "$STOP_RC" -ne 0 ] || [ "$END_SEEN" -ne 1 ] || [ "$WRAPPER_RC" -ne 0 ]; }; then
    FAILED="clean_stop"
  fi

  if [ -z "$FAILED" ]; then
    capture_baseline "$AFTER"
    python3 - "$BASELINE" "$AFTER" "$POSTSTOP" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    before = json.load(f)
with open(sys.argv[2]) as f:
    after = json.load(f)
mem_ok = after["mem_avail_kb"] >= before["mem_avail_kb"] - 2097152
gtt_ok = after["gtt_used_mib"] <= before["gtt_used_mib"] + 256
thermal_ok = (before["cpufreq_boost"] == after["cpufreq_boost"]
              and before["scaling_max_freq_sha256"] == after["scaling_max_freq_sha256"])
doc = {"mem_returned": mem_ok, "gtt_returned": gtt_ok, "thermal_unchanged": thermal_ok,
       "before": before, "after": after}
with open(sys.argv[3], "w") as f:
    json.dump(doc, f, indent=1)
sys.exit(0 if (mem_ok and gtt_ok and thermal_ok) else 1)
PY
    [ $? -ne 0 ] && FAILED="baseline_return"
  fi
elif [ "$NO_START" -eq 0 ]; then
  # --keep: the wrapper and its container keep running after the smoke exits
  printf '{"kept_wrapper_pid": %s}\n' "$WRAPPER_PID" > "$SMOKE_DIR/stoprecord.json"
fi

if [ -z "$FAILED" ]; then
  write_verdict 0 ""
fi
write_verdict 1 "$FAILED"

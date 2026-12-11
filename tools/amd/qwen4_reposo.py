#!/usr/bin/env python3
"""Reposo: clean-stop the on-demand Qwen4 front after it has been idle long enough.

Fired every 5 minutes by `slotstream-qwen4-reposo.timer`. The checker reads the
front's `/metrics` (busy, queue depth, state), the serving-window start
(`run/START`, fallback `run/.model.lock` mtime) and the tail of
`logs/requests.jsonl`, and only when the front has been idle past the threshold
runs `<stop-script> stop <state-dir>` — the wrapper's clean stop. Everything
ambiguous keeps the front up: a busy or queued front, a loading front, a
stopping front, unreachable metrics while the container runs, an unknown start
time, a unit that is not active. Fail safe by design; the decision is always
printed as one structured JSON line.

Idle is measured as `max(0.0, now - max(service_start_ts, last_request_ts))`,
so a freshly started window dominates a stale request log and a backwards clock
skew clamps to zero instead of producing a phantom idle. Standard library only,
zero thermal paths, `oom_score_adj` 1000 best-effort on Linux.
"""
import argparse
import calendar
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_ID = "qwen4-35b-a3b"
DEFAULT_UNIT = "slotstream-qwen4-front.service"
DEFAULT_METRICS_PORT = 18438
DEFAULT_STATE_CMD = "systemctl --user show --property=ActiveState --value"
DEFAULT_CONTAINER_CMD = ("podman ps -a --filter name=slotstream-qwen4-front "
                         "--format {{.State}}")
DEFAULT_STOP_SCRIPT = str(Path(__file__).resolve().parent / "qwen4_front_service.sh")
IDLE_MINUTES_DEFAULT = 20.0
METRICS_TIMEOUT_S = 5.0
COMMAND_TIMEOUT_S = 15.0
STOP_TIMEOUT_S = 200.0  # the wrapper stop drains up to 150 s (podman stop -t 150)
REQUEST_LOG_TAIL_BYTES = 65536
ACTIVE_STATES = frozenset({"active", "activating", "reloading"})
OOM_SCORE_ADJ_PATH = "/proc/self/oom_score_adj"


# --- evidence readers ---------------------------------------------------------------------------
def parse_metrics(text):
    """-> {"busy", "queue_depth", "state"} from the front's Prometheus exposition
    (slotstream_qwen4_busy, slotstream_qwen4_queue_depth, slotstream_qwen4_state).
    Raises ValueError when none of the three gauges is present."""
    busy = None
    queue_depth = None
    state = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.rpartition(" ")
        if key == "slotstream_qwen4_busy":
            busy = int(value)
        elif key == "slotstream_qwen4_queue_depth":
            queue_depth = int(value)
        elif key.startswith('slotstream_qwen4_state{'):
            inner = key.split('state="', 1)[-1]
            state = inner.split('"', 1)[0]
    if busy is None and queue_depth is None and state is None:
        raise ValueError("no slotstream_qwen4 gauges in the metrics body")
    return {"busy": busy, "queue_depth": queue_depth, "state": state}


def fetch_metrics(metrics_url):
    """GET the metrics URL; -> the parsed gauges, or None on any failure (refused
    TCP, timeout, non-200, unparseable body) so the caller can fail safe."""
    if not metrics_url:
        return None
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(metrics_url, timeout=METRICS_TIMEOUT_S) as answer:
            body = answer.read(1 << 20).decode("utf-8", "replace")
        return parse_metrics(body)
    except (OSError, ValueError, EOFError):
        return None


def iso_utc_epoch(ts):
    """-> epoch seconds for a request-log `ts`: a number as-is, an ISO UTC string
    through the `%Y-%m-%dT%H:%M:%SZ` template, else None."""
    if isinstance(ts, (int, float)):
        return float(ts)
    if not isinstance(ts, str):
        return None
    text = ts.strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return float(calendar.timegm(time.strptime(text, "%Y-%m-%dT%H:%M:%SZ")))
    except ValueError:
        return None


def last_request_timestamp(state_dir):
    """Tail-read `<state-dir>/logs/requests.jsonl` and -> the last valid `ts` as
    epoch seconds; blank and corrupt trailing lines are skipped; None when the
    log is missing or holds no valid record (the caller falls back to START)."""
    path = Path(state_dir) / "logs" / "requests.jsonl"
    try:
        size = path.stat().st_size
    except OSError:
        return None
    try:
        with open(path, "rb") as fh:
            if size > REQUEST_LOG_TAIL_BYTES:
                fh.seek(size - REQUEST_LOG_TAIL_BYTES)
            blob = fh.read()
    except OSError:
        return None
    for line in reversed(blob.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line.decode("utf-8", "replace"))
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        epoch = iso_utc_epoch(record.get("ts"))
        if epoch is not None:
            return epoch
    return None


def read_start_timestamp(state_dir):
    """-> epoch seconds of the current serving window: `run/START` (its UTC epoch
    content, else its mtime), else `run/.model.lock` mtime, else None (the caller
    fails safe with skip_unknown_start)."""
    run_dir = Path(state_dir) / "run"
    start = run_dir / "START"
    text = ""
    try:
        text = start.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    if text:
        try:
            return float(int(text))
        except ValueError:
            pass
    for probe in (start, run_dir / ".model.lock"):
        try:
            return probe.stat().st_mtime
        except OSError:
            continue
    return None


def unit_state(state_cmd, unit):
    """-> the systemd ActiveState of `unit` via `--state-cmd` (the unit name is
    appended as the last argument), lowercased; "unknown" when it cannot be read."""
    if not state_cmd:
        return "unknown"
    argv = shlex.split(state_cmd) + [unit]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    first = (proc.stdout or "").strip().splitlines()
    return first[0].strip().lower() if first and first[0].strip() else "unknown"


def container_state(container_cmd):
    """-> the serving container's state via `--container-cmd` (run verbatim), or
    None when the command fails or prints nothing (no container: preflight wait)."""
    if not container_cmd:
        return None
    try:
        proc = subprocess.run(shlex.split(container_cmd), capture_output=True,
                              text=True, timeout=COMMAND_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first = (proc.stdout or "").strip().splitlines()
    return first[0].strip() if first and first[0].strip() else None


# --- the decision -------------------------------------------------------------------------------
def decide_reposo(now, *, unit_state, container_state, metrics, start_ts,
                  last_request_ts, threshold_s, dry_run):
    """The pure reposo decision. -> one decision record dict; never raises, never
    touches the system. `stop_triggered` means "the threshold is met, run the stop
    script" and the caller executes it; `would_stop` is the same verdict under
    --dry-run without any invocation."""
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
              "unit_state": unit_state, "container_state": container_state,
              "busy": None, "queue_depth": None, "front_state": None,
              "start_ts": start_ts, "last_request_ts": last_request_ts,
              "idle_s": None, "threshold_s": threshold_s}
    if unit_state not in ACTIVE_STATES:
        record["decision"] = "skip_inactive"
        return record
    if metrics is not None:
        record.update(busy=metrics["busy"], queue_depth=metrics["queue_depth"],
                      front_state=metrics["state"])
        if metrics["busy"] or metrics["queue_depth"]:
            record["decision"] = "keep_alive"
            record["reason"] = "busy" if metrics["busy"] else "queued"
            return record
        if metrics["state"] == "loading":
            record["decision"] = "keep_alive"
            record["reason"] = "loading"
            return record
        if metrics["state"] == "stopping":
            record["decision"] = "skip_stopping"
            return record
    elif container_state == "running":
        # metrics unreachable while the container runs: the front may be serving
        # and the checker cannot see it. Never stop on a blind window.
        record["decision"] = "skip_metrics_unreachable"
        return record
    if start_ts is None:
        record["decision"] = "skip_unknown_start"
        return record
    anchor = max(start_ts, last_request_ts) if last_request_ts is not None else start_ts
    idle_s = max(0.0, now - anchor)
    record["idle_s"] = idle_s
    if idle_s < threshold_s:
        record["decision"] = "keep_alive"
        record["reason"] = "not_idle_yet"
        return record
    record["decision"] = "stop_triggered" if not dry_run else "would_stop"
    return record


def set_oom_score_adj_best_effort():
    """AGENTS.md: oom_score_adj 1000 on every process this project starts. Linux
    only and best-effort: the checker still runs when the write fails."""
    if sys.platform != "linux":
        return
    try:
        with open(OOM_SCORE_ADJ_PATH, "w", encoding="ascii") as fh:
            fh.write("1000")
    except OSError:
        pass


def run_reposo(args, *, now=None):
    """Gather the evidence, decide, and when the decision is stop_triggered run the
    stop script. Prints exactly one structured JSON decision line; -> exit code 0."""
    now = time.time() if now is None else now
    set_oom_score_adj_best_effort()
    state = unit_state(args.state_cmd, args.unit)
    container = container_state(args.container_cmd)
    metrics = fetch_metrics(args.metrics_url)
    start_ts = read_start_timestamp(args.state_dir)
    last_request_ts = last_request_timestamp(args.state_dir)
    threshold_s = args.idle_minutes * 60.0
    record = decide_reposo(now, unit_state=state, container_state=container,
                           metrics=metrics, start_ts=start_ts,
                           last_request_ts=last_request_ts, threshold_s=threshold_s,
                           dry_run=args.dry_run)
    if record["decision"] == "stop_triggered":
        argv = [args.stop_script, "stop", str(args.state_dir)]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=STOP_TIMEOUT_S)
            record["stop_rc"] = proc.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            record["stop_rc"] = None
            record["stop_error"] = str(exc)
    print(json.dumps(record, sort_keys=True), flush=True)
    return 0


def _non_negative(text):
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state-dir", required=True,
                        help="the front's state dir (START, .model.lock, requests.jsonl)")
    parser.add_argument("--metrics-url", default=None,
                        help="the front /metrics URL (default: loopback "
                             "SLOTSTREAM_QWEN4_PORT or 18438)")
    parser.add_argument("--unit", default=DEFAULT_UNIT)
    parser.add_argument("--idle-minutes", type=_non_negative,
                        default=IDLE_MINUTES_DEFAULT,
                        help="idle minutes before the clean stop (0 allows an "
                             "immediate live gate verification)")
    parser.add_argument("--stop-script", default=DEFAULT_STOP_SCRIPT,
                        help="invoked as <stop-script> stop <state-dir>")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the decision, never invoke the stop script")
    parser.add_argument("--state-cmd", default=DEFAULT_STATE_CMD,
                        help="command that prints the unit ActiveState; the unit "
                             "name is appended")
    parser.add_argument("--container-cmd", default=DEFAULT_CONTAINER_CMD,
                        help="command that prints the serving container state "
                             "(empty output means no container)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not args.metrics_url:
        port = os.environ.get("SLOTSTREAM_QWEN4_PORT") or DEFAULT_METRICS_PORT
        args.metrics_url = f"http://127.0.0.1:{port}/metrics"
    return run_reposo(args)


if __name__ == "__main__":
    sys.exit(main())

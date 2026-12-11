"""The reposo battery: every decision branch of the idle checker, deterministically.

PLAN-qwen4-service.md step 5. The pure `decide_reposo` receives fixed instants;
the run-level tests drive `run_reposo` and the CLI `main` with fake systemd
scripts, a fake stop script and a localhost fake metrics server, so no GPU, no
real systemd and no external network take part. Covered branches: inactive
skips without writing STOP; busy, queued and loading keep alive past the
threshold; stopping skips; a fresh START dominates a stale request log; the
1199 s / 1200 s boundary; `--idle-minutes 0` still respects busy and loading;
`--dry-run` answers would_stop without calling the stop script; missing,
empty and corrupt-tail request logs fall back to START; a missing START falls
back to the `.model.lock` mtime and an absent both fails safe; unreachable
metrics with the container running fail safe; the preflight wait (no
container) may clean-stop once idle enough; a backwards clock skew clamps
idle to zero. Torch is blocked via sys.modules like the rest of the Mac
battery.
"""
import contextlib
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_reposo as r  # noqa: E402

REPOSO = ROOT / "tools" / "amd" / "qwen4_reposo.py"
STOP_SCRIPT_BAN = ("read_layer", "read_chunk", "fromfile", "pread", "os.open")
THERMAL_KNOBS = ("scaling_max_freq", "cpufreq", "boost",
                 "/sys/devices/system/cpu/cpufreq")
BENCHMARK_CLOCKS = ("perf_counter", "process_time", "elapsed_time", "timeit",
                    "cuda.Event", "synchronize")
REPOSO_ALLOWED = {"argparse", "calendar", "json", "os", "shlex", "subprocess",
                  "sys", "time", "urllib.request", "pathlib"}
NOW = 1_765_400_000.0     # a fixed instant: 2026-12-10T23:33:20Z
THRESHOLD_S = 20 * 60.0


@pytest.fixture(scope="module", autouse=True)
def _no_torch():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    yield
    mp.undo()


def iso(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def make_state(tmp_path, *, start_epoch=None, lock_epoch=None, requests=None):
    """A state dir shaped like the wrapper's: run/START (UTC epoch content),
    run/.model.lock (mtime evidence) and logs/requests.jsonl."""
    state_dir = tmp_path / "state"
    run_dir = state_dir / "run"
    logs_dir = state_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    if start_epoch is not None:
        (run_dir / "START").write_text(str(int(start_epoch)))
    if lock_epoch is not None:
        lock = run_dir / ".model.lock"
        lock.write_text("4242")
        os.utime(lock, (lock_epoch, lock_epoch))
    if requests is not None:
        (logs_dir / "requests.jsonl").write_text(requests)
    return state_dir


def fake_script(tmp_path, name, body):
    script = tmp_path / name
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


def fake_cmds(tmp_path, unit_state="active", container=""):
    """Fake `--state-cmd`/`--container-cmd`: the state script prints the unit
    ActiveState, the container script prints the container state (empty output
    means no container: preflight wait)."""
    state_file = tmp_path / "unit-state.txt"
    state_file.write_text(unit_state)
    container_file = tmp_path / "container-state.txt"
    container_file.write_text(container)
    state_cmd = f"{fake_script(tmp_path, 'fake_state.sh', 'cat \"$1\"')} {state_file}"
    container_cmd = f"{fake_script(tmp_path, 'fake_container.sh', 'cat \"$1\"')} {container_file}"
    return state_cmd, container_cmd


def fake_stop_script(tmp_path):
    marker = tmp_path / "stop-calls.txt"
    script = fake_script(tmp_path, "fake_stop.sh", f"echo stop >> {marker}\n")
    return script, marker


def parsed_args(tmp_path, **overrides):
    argv = ["--state-dir", str(tmp_path / "state")]
    args = r.build_parser().parse_args(argv)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def request_log_line(epoch, **fields):
    record = {"ts": iso(epoch), "route": "/v1/chat/completions", "status": 200}
    record.update(fields)
    return json.dumps(record) + "\n"


METRICS_READY = "slotstream_qwen4_busy 0\nslotstream_qwen4_queue_depth 0\n" \
    'slotstream_qwen4_state{state="ready"} 1\n'
METRICS_BUSY = "slotstream_qwen4_busy 1\nslotstream_qwen4_queue_depth 0\n" \
    'slotstream_qwen4_state{state="ready"} 1\n'
METRICS_QUEUED = "slotstream_qwen4_busy 0\nslotstream_qwen4_queue_depth 2\n" \
    'slotstream_qwen4_state{state="ready"} 1\n'
METRICS_LOADING = "slotstream_qwen4_busy 0\nslotstream_qwen4_queue_depth 0\n" \
    'slotstream_qwen4_state{state="loading"} 1\n'
METRICS_STOPPING = "slotstream_qwen4_busy 0\nslotstream_qwen4_queue_depth 0\n" \
    'slotstream_qwen4_state{state="stopping"} 1\n'


@contextlib.contextmanager
def metrics_server(body_text):
    """A fake front /metrics endpoint on an ephemeral loopback port."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            payload = body_text.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/metrics"
    finally:
        server.shutdown()
        server.server_close()


REFUSED_URL = "http://127.0.0.1:1/metrics"   # port 1: the TCP connect is refused at once


# --- the pure decision ---------------------------------------------------------------------------
def decide(metrics=None, *, unit_state="active", container_state="running",
           start_ts=NOW - 3 * 3600, last_request_ts=None, threshold_s=THRESHOLD_S,
           dry_run=False, now=NOW):
    return r.decide_reposo(now, unit_state=unit_state, container_state=container_state,
                           metrics=metrics, start_ts=start_ts,
                           last_request_ts=last_request_ts, threshold_s=threshold_s,
                           dry_run=dry_run)


def test_inactive_unit_skips_without_stop():
    record = decide(unit_state="inactive")
    assert record["decision"] == "skip_inactive"
    record = decide(unit_state="failed")
    assert record["decision"] == "skip_inactive"
    record = decide(unit_state="unknown")
    assert record["decision"] == "skip_inactive"


def test_busy_queued_and_loading_keep_alive_past_the_threshold():
    metrics = r.parse_metrics(METRICS_BUSY)
    assert decide(metrics)["decision"] == "keep_alive"
    assert decide(metrics)["reason"] == "busy"
    metrics = r.parse_metrics(METRICS_QUEUED)
    assert decide(metrics)["decision"] == "keep_alive"
    assert decide(metrics)["reason"] == "queued"
    metrics = r.parse_metrics(METRICS_LOADING)
    assert decide(metrics)["decision"] == "keep_alive"
    assert decide(metrics)["reason"] == "loading"


def test_stopping_front_skips_even_when_idle_for_hours():
    metrics = r.parse_metrics(METRICS_STOPPING)
    record = decide(metrics)
    assert record["decision"] == "skip_stopping"


def test_fresh_start_dominates_a_stale_request_log():
    metrics = r.parse_metrics(METRICS_READY)
    record = decide(metrics, start_ts=NOW - 120,
                    last_request_ts=NOW - 3 * 3600)
    assert record["decision"] == "keep_alive"
    assert record["reason"] == "not_idle_yet"
    assert record["idle_s"] == pytest.approx(120.0)


def test_boundary_1199_keeps_alive_and_1200_stops():
    metrics = r.parse_metrics(METRICS_READY)
    record = decide(metrics, start_ts=NOW - 1199)
    assert record["decision"] == "keep_alive"
    assert record["reason"] == "not_idle_yet"
    record = decide(metrics, start_ts=NOW - 1200)
    assert record["decision"] == "stop_triggered"
    record = decide(metrics, start_ts=NOW - 1200, dry_run=True)
    assert record["decision"] == "would_stop"


def test_backwards_clock_skew_clamps_idle_to_zero():
    metrics = r.parse_metrics(METRICS_READY)
    record = decide(metrics, start_ts=NOW - 3 * 3600,
                    last_request_ts=NOW + 600)   # a request ts ahead of now
    assert record["decision"] == "keep_alive"
    assert record["reason"] == "not_idle_yet"
    assert record["idle_s"] == 0.0


def test_zero_threshold_still_respects_busy_and_loading():
    metrics = r.parse_metrics(METRICS_BUSY)
    assert decide(metrics, threshold_s=0.0, start_ts=NOW - 3 * 3600) \
        .__getitem__("decision") == "keep_alive"
    metrics = r.parse_metrics(METRICS_LOADING)
    assert decide(metrics, threshold_s=0.0, start_ts=NOW - 3 * 3600) \
        .__getitem__("decision") == "keep_alive"
    metrics = r.parse_metrics(METRICS_READY)
    assert decide(metrics, threshold_s=0.0, start_ts=NOW - 3 * 3600) \
        .__getitem__("decision") == "stop_triggered"


def test_unreachable_metrics_with_container_running_fails_safe():
    record = decide(metrics=None, container_state="running",
                    start_ts=NOW - 3 * 3600)
    assert record["decision"] == "skip_metrics_unreachable"


def test_unknown_start_fails_safe():
    record = decide(r.parse_metrics(METRICS_READY), start_ts=None)
    assert record["decision"] == "skip_unknown_start"


# --- the evidence readers -------------------------------------------------------------------------
def test_parse_metrics_round_trip():
    gauges = r.parse_metrics(METRICS_READY)
    assert gauges == {"busy": 0, "queue_depth": 0, "state": "ready"}
    gauges = r.parse_metrics(METRICS_BUSY)
    assert gauges["busy"] == 1 and gauges["queue_depth"] == 0
    with pytest.raises(ValueError):
        r.parse_metrics("# HELP nothing here\n")


def test_last_request_timestamp_skips_corrupt_tail(tmp_path):
    state_dir = make_state(tmp_path, requests=request_log_line(NOW - 3 * 3600)
                           + "\n" + "not json at all\n" + "\n")
    assert r.last_request_timestamp(state_dir) == pytest.approx(NOW - 3 * 3600)
    assert r.last_request_timestamp(tmp_path / "absent") is None
    empty = make_state(tmp_path / "e", requests="")
    assert r.last_request_timestamp(empty) is None


def test_read_start_timestamp_prefers_start_then_lock(tmp_path):
    state_dir = make_state(tmp_path, start_epoch=NOW - 120, lock_epoch=NOW - 3 * 3600)
    assert r.read_start_timestamp(state_dir) == pytest.approx(float(int(NOW - 120)))
    state_dir = make_state(tmp_path / "b", lock_epoch=NOW - 3 * 3600)
    assert r.read_start_timestamp(state_dir) == pytest.approx(NOW - 3 * 3600)
    assert r.read_start_timestamp(tmp_path / "absent") is None


# --- run-level and CLI ---------------------------------------------------------------------------
def test_run_skips_inactive_and_writes_no_stop(tmp_path):
    state_cmd, container_cmd = fake_cmds(tmp_path, unit_state="inactive")
    stop_script, marker = fake_stop_script(tmp_path)
    state_dir = make_state(tmp_path, start_epoch=NOW - 3 * 3600)
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script, metrics_url=REFUSED_URL)
    assert r.run_reposo(args, now=NOW) == 0
    assert not (state_dir / "run" / "STOP").exists()
    assert not marker.exists()


def test_run_keeps_alive_when_busy(tmp_path):
    state_cmd, container_cmd = fake_cmds(tmp_path)
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=NOW - 3 * 3600)
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script)
    with metrics_server(METRICS_BUSY) as url:
        args.metrics_url = url
        r.run_reposo(args, now=NOW)
    assert not marker.exists()


def test_run_stops_at_1200_and_respects_dry_run(tmp_path):
    state_cmd, container_cmd = fake_cmds(tmp_path)
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=NOW - 1200,
               requests=request_log_line(NOW - 3 * 3600))
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script, dry_run=True)
    with metrics_server(METRICS_READY) as url:
        args.metrics_url = url
        r.run_reposo(args, now=NOW)
    assert not marker.exists()  # would_stop never calls the stop script
    args.dry_run = False
    with metrics_server(METRICS_READY) as url:
        args.metrics_url = url
        r.run_reposo(args, now=NOW)
    assert marker.exists()
    assert marker.read_text().count("stop") == 1


def test_run_unreachable_metrics_with_container_running_never_stops(tmp_path):
    state_cmd, container_cmd = fake_cmds(tmp_path, container="running")
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=NOW - 3 * 3600)
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script, metrics_url=REFUSED_URL)
    r.run_reposo(args, now=NOW)
    assert not marker.exists()


def test_run_preflight_wait_without_container_stops_when_idle(tmp_path):
    """The wrapper is active but no container is up (preflight refused and
    retrying): once the window is idle past the threshold the clean stop runs."""
    state_cmd, container_cmd = fake_cmds(tmp_path, container="")
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=NOW - 3 * 3600)
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script, metrics_url=REFUSED_URL)
    r.run_reposo(args, now=NOW)
    assert marker.exists()


def test_run_falls_back_to_lock_mtime_and_fails_safe_without_either(tmp_path):
    state_cmd, container_cmd = fake_cmds(tmp_path)
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path / "lock-only", lock_epoch=NOW - 3 * 3600)
    args = parsed_args(tmp_path, state_cmd=state_cmd, container_cmd=container_cmd,
                       stop_script=stop_script, metrics_url=REFUSED_URL)
    args.state_dir = tmp_path / "lock-only" / "state"
    with metrics_server(METRICS_READY) as url:
        args.metrics_url = url
        r.run_reposo(args, now=NOW)
    assert marker.exists()
    marker.unlink()
    empty = tmp_path / "neither" / "state"
    (empty / "run").mkdir(parents=True)
    (empty / "logs").mkdir(parents=True)
    args.state_dir = empty
    with metrics_server(METRICS_READY) as url:
        args.metrics_url = url
        r.run_reposo(args, now=NOW)
    assert not marker.exists()  # skip_unknown_start keeps the front up


def test_cli_end_to_end_stop(tmp_path, capsys):
    """The unit's own ExecStart path: main() against a fake metrics server, fake
    systemd scripts and a fake stop script, with the START stamp 3 hours old."""
    state_cmd, container_cmd = fake_cmds(tmp_path, unit_state="active",
                                         container="running")
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=time.time() - 3 * 3600)
    with metrics_server(METRICS_READY) as url:
        rc = r.main(["--state-dir", str(tmp_path / "state"), "--metrics-url", url,
                     "--state-cmd", state_cmd, "--container-cmd", container_cmd,
                     "--stop-script", stop_script])
    assert rc == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    record = json.loads(lines[-1])
    assert record["decision"] == "stop_triggered"
    assert record["busy"] == 0 and record["front_state"] == "ready"
    assert record["idle_s"] == pytest.approx(3 * 3600, rel=0.01)
    assert record["threshold_s"] == THRESHOLD_S
    assert marker.exists()


def test_cli_end_to_end_dry_run_prints_would_stop(tmp_path, capsys):
    state_cmd, container_cmd = fake_cmds(tmp_path)
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=time.time() - 3 * 3600)
    with metrics_server(METRICS_READY) as url:
        rc = r.main(["--state-dir", str(tmp_path / "state"), "--metrics-url", url,
                     "--state-cmd", state_cmd, "--container-cmd", container_cmd,
                     "--stop-script", stop_script, "--dry-run"])
    assert rc == 0
    record = json.loads([line for line in capsys.readouterr().out.splitlines()
                         if line.strip()][-1])
    assert record["decision"] == "would_stop"
    assert not marker.exists()


def test_cli_zero_threshold_triggers_stop(tmp_path, capsys):
    state_cmd, container_cmd = fake_cmds(tmp_path)
    stop_script, marker = fake_stop_script(tmp_path)
    make_state(tmp_path, start_epoch=time.time() - 120)
    with metrics_server(METRICS_READY) as url:
        rc = r.main(["--state-dir", str(tmp_path / "state"), "--metrics-url", url,
                     "--state-cmd", state_cmd, "--container-cmd", container_cmd,
                     "--stop-script", stop_script, "--idle-minutes", "0"])
    assert rc == 0
    record = json.loads([line for line in capsys.readouterr().out.splitlines()
                         if line.strip()][-1])
    assert record["decision"] == "stop_triggered"
    assert marker.exists()


# --- static checks on the checker itself ----------------------------------------------------------
def test_reposo_import_allowlist():
    import ast
    tree = ast.parse(REPOSO.read_text())
    got = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            got |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            got.add(node.module)
    assert got <= REPOSO_ALLOWED, sorted(got - REPOSO_ALLOWED)
    forbidden = {"starlette", "uvicorn", "fastapi", "httpx", "jinja2", "tokenizers",
                 "sglang", "torch"}
    assert not {name.split(".")[0] for name in got} & forbidden


def test_reposo_imports_succeed_with_torch_blocked():
    import subprocess
    code = ("import sys; sys.modules['torch'] = None; "
            f"sys.path.insert(0, {str(ROOT / 'tools' / 'amd')!r}); "
            "import qwen4_reposo; "
            "print('reposo-ok')")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "reposo-ok"


def test_reposo_carries_no_bans():
    text = REPOSO.read_text()
    for banned in STOP_SCRIPT_BAN + THERMAL_KNOBS + BENCHMARK_CLOCKS:
        assert banned not in text, banned

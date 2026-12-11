"""The unit battery of the on-demand Qwen4 service (four units, live guardian).

PLAN-qwen4-service.md steps 2-3. Part (a) pins every directive of the four
systemd user units: the front unit wraps `qwen4_front_service.sh` (never
`podman run` directly), orders `Environment=` before `EnvironmentFile=`, and
carries no `[Install]`; the guardian unit is the only always-on service
(`Restart=on-failure`, `WantedBy=default.target`); the reposo service is a
oneshot on a 5-minute timer; all four carry `OOMScoreAdjust=1000`, the shared
env-file override, and zero thermal knobs or private terms. Part (b) drives
the stdlib demand guardian live on loopback port 0 with fake systemd scripts:
GET routes observe the unit without waking it, a chat POST wakes the unit once
inside the debounce window and is refused `429 starting` with `Retry-After:
10`, a failed unit is never auto-restarted (`503 aborted`), the relay is
byte-for-byte with zero buffering once the backend accepts TCP, and an extra
bind fails closed without a key and rejects unauthorized requests `401` before
waking. Torch is blocked via sys.modules like the rest of the Mac battery.
"""
import contextlib
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import private_terms_check as ptc  # noqa: E402
import qwen4_guardian as g  # noqa: E402

FRONT_UNIT = ROOT / "deploy" / "slotstream-qwen4-front.service"
GUARDIAN_UNIT = ROOT / "deploy" / "slotstream-qwen4-guardian.service"
REPOSO_UNIT = ROOT / "deploy" / "slotstream-qwen4-reposo.service"
REPOSO_TIMER = ROOT / "deploy" / "slotstream-qwen4-reposo.timer"
ALL_UNITS = (FRONT_UNIT, GUARDIAN_UNIT, REPOSO_UNIT, REPOSO_TIMER)
SERVICE_UNITS = (FRONT_UNIT, GUARDIAN_UNIT, REPOSO_UNIT)
THERMAL_KNOBS = ("scaling_max_freq", "cpufreq", "boost",
                 "/sys/devices/system/cpu/cpufreq")
BULK_READ_BANS = ("read_layer", "read_chunk", "fromfile", "pread", "os.open")
DEFAULT_UNIT_NAME = "slotstream-qwen4-front.service"
EXTRA_BIND_ADDR = "127.0.0.55"     # loopback: never a private address in this file


@pytest.fixture(scope="module", autouse=True)
def _no_torch():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    yield
    mp.undo()


# --- part (a): the unit directives -------------------------------------------------------------
def unit_sections(path):
    """-> {section: [(key, value)]} of one systemd unit, comments and blanks dropped."""
    out = {}
    section = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            out.setdefault(section, [])
            continue
        assert section is not None, line
        key, _, value = line.partition("=")
        out[section].append((key.strip(), value.strip()))
    return out


def directives(sections, section, key):
    return [value for name, value in sections[section] if name == key]


def one(sections, section, key):
    got = directives(sections, section, key)
    assert len(got) == 1, (section, key, got)
    return got[0]


def environment(sections):
    return dict(tuple(v.split("=", 1)) for v in directives(sections, "Service",
                                                           "Environment"))


def environment_file_after_environment(sections):
    names = [name for name, _ in sections["Service"]]
    return names.index("EnvironmentFile") > max(
        i for i, name in enumerate(names) if name == "Environment")


def test_front_unit_wraps_the_wrapper_and_never_installs():
    s = unit_sections(FRONT_UNIT)
    assert "Install" not in s
    assert one(s, "Service", "Type") == "simple"
    assert one(s, "Service", "Restart") == "no"
    assert one(s, "Service", "OOMScoreAdjust") == "1000"
    assert one(s, "Service", "KillMode") == "control-group"
    assert one(s, "Service", "TimeoutStopSec") == "180"
    assert one(s, "Service", "ExecStart") == (
        "/usr/bin/bash ${TREE}/tools/amd/qwen4_front_service.sh start --wait "
        "--profile ${SLOTSTREAM_QWEN4_PROFILE} --image ${IMAGE} "
        "${TREE} ${MODELS_DIR} ${QWEN4_ARTIFACT} ${STATE_DIR}")
    assert one(s, "Service", "ExecStop") == (
        "/usr/bin/bash ${TREE}/tools/amd/qwen4_front_service.sh stop ${STATE_DIR}")


def test_front_unit_environment_defaults():
    s = unit_sections(FRONT_UNIT)
    env = environment(s)
    assert env["TREE"] == "%h/slotstream-amd/qwen4-front/tree"
    assert env["MODELS_DIR"] == "%h/models"
    assert env["QWEN4_ARTIFACT"] == "qwen4-35b-a3b-artifact"
    assert env["STATE_DIR"] == "%h/slotstream-amd/qwen4-front"
    assert env["IMAGE"] == "slotstream-amd:local"
    assert env["SLOTSTREAM_QWEN4_PROFILE"] == "streamed"
    assert env["SLOTSTREAM_QWEN4_PORT"] == "18438"
    assert env["SLOTSTREAM_EXTRA_BIND"] == ""
    assert env["SLOTSTREAM_API_KEY"] == ""
    assert one(s, "Service", "EnvironmentFile") == "-%h/slotstream-amd/qwen4-front.env"
    assert environment_file_after_environment(s)


def test_guardian_unit_is_the_only_always_on_service():
    s = unit_sections(GUARDIAN_UNIT)
    assert one(s, "Service", "Type") == "simple"
    assert one(s, "Service", "Restart") == "on-failure"
    assert one(s, "Service", "RestartSec") == "5"
    assert one(s, "Service", "OOMScoreAdjust") == "1000"
    assert one(s, "Service", "KillMode") == "control-group"
    assert one(s, "Service", "TimeoutStopSec") == "15"
    assert one(s, "Service", "ExecStart") == (
        "/usr/bin/python3 ${TREE}/tools/amd/qwen4_guardian.py --state-dir ${STATE_DIR}")
    assert one(s, "Install", "WantedBy") == "default.target"
    env = environment(s)
    assert env["TREE"] == "%h/slotstream-amd/qwen4-front/tree"
    assert env["STATE_DIR"] == "%h/slotstream-amd/qwen4-front"
    assert env["SLOTSTREAM_EXTRA_BIND"] == ""
    assert env["SLOTSTREAM_API_KEY"] == ""
    assert one(s, "Service", "EnvironmentFile") == "-%h/slotstream-amd/qwen4-front.env"
    assert environment_file_after_environment(s)


def test_reposo_service_is_a_oneshot_without_install():
    s = unit_sections(REPOSO_UNIT)
    assert one(s, "Service", "Type") == "oneshot"
    assert one(s, "Service", "OOMScoreAdjust") == "1000"
    assert one(s, "Service", "TimeoutStartSec") == "180"
    assert one(s, "Service", "ExecStart") == (
        "/usr/bin/python3 ${TREE}/tools/amd/qwen4_reposo.py --state-dir ${STATE_DIR}")
    assert "Install" not in s
    env = environment(s)
    assert env["TREE"] == "%h/slotstream-amd/qwen4-front/tree"
    assert env["STATE_DIR"] == "%h/slotstream-amd/qwen4-front"
    assert one(s, "Service", "EnvironmentFile") == "-%h/slotstream-amd/qwen4-front.env"
    assert environment_file_after_environment(s)


def test_reposo_timer_polls_every_five_minutes():
    s = unit_sections(REPOSO_TIMER)
    assert one(s, "Timer", "OnBootSec") == "5min"
    assert one(s, "Timer", "OnUnitActiveSec") == "5min"
    assert one(s, "Timer", "AccuracySec") == "30s"
    assert one(s, "Timer", "Persistent") == "false"
    assert one(s, "Timer", "Unit") == "slotstream-qwen4-reposo.service"
    assert one(s, "Install", "WantedBy") == "timers.target"


def test_all_units_share_the_env_file_and_carry_no_bans():
    terms = ptc.load_terms(ptc.resolve_terms_path(None))
    for path in ALL_UNITS:
        text = path.read_text()
        for banned in BULK_READ_BANS + THERMAL_KNOBS:
            assert banned not in text, (path.name, banned)
        assert list(ptc.scan_text(text, terms)) == []
    for path in SERVICE_UNITS:
        s = unit_sections(path)
        assert one(s, "Service", "OOMScoreAdjust") == "1000"
        assert one(s, "Service", "EnvironmentFile") \
            == "-%h/slotstream-amd/qwen4-front.env"
        assert environment_file_after_environment(s)
    for path in SERVICE_UNITS[:2]:
        assert "%h/slotstream-amd/qwen4-front" in path.read_text()


# --- part (b): the live guardian ----------------------------------------------------------------
def unit_battery(tmp_path, state, *, extra_key=None):
    """A guardian server on loopback port 0 with fake systemd scripts: the state
    script prints the given ActiveState, the start script appends one line per
    real start invocation."""
    state_file = tmp_path / "unit-state.txt"
    state_file.write_text(state)
    count_file = tmp_path / "start-count.txt"
    state_script = tmp_path / "fake_state.sh"
    state_script.write_text("#!/bin/sh\ncat \"$1\"\n")
    start_script = tmp_path / "fake_start.sh"
    start_script.write_text("#!/bin/sh\necho \"$$\" >> \"$1\"\n")
    state_script.chmod(0o755)
    start_script.chmod(0o755)
    guardian = g.Qwen4Guardian(state_dir=None, start_cmd=f"{start_script} {count_file}",
                               state_cmd=f"{state_script} {state_file}")
    server = g._GuardianServer(("127.0.0.1", 0), guardian,
                               requires_key=extra_key is not None,
                               api_key=extra_key or "")
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server, thread, count_file


@contextlib.contextmanager
def live_guardian(tmp_path, state="inactive", **kwargs):
    server, _thread, count_file = unit_battery(tmp_path, state, **kwargs)
    try:
        yield server, count_file, tmp_path
    finally:
        server.shutdown()
        server.server_close()


def stub_roundtrip(port, raw, timeout=5.0):
    """One HTTP roundtrip on the stub path; reads until EOF (Connection: close)."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.sendall(raw)
        return read_to_eof(sock, timeout)


def read_to_eof(sock, timeout=5.0):
    sock.settimeout(timeout)
    buf = b""
    while True:
        try:
            chunk = sock.recv(65536)
        except socket.timeout:
            raise AssertionError("no bytes arrived in time; the relay stalled")
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
    return buf


def get(path, extra=b""):
    return b"GET " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n" + extra + b"\r\n"


def post(path, body, extra=b""):
    return (b"POST " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}".encode() + b"\r\n" + extra + b"\r\n"
            + body)


def status_line(buf):
    return buf.split(b"\r\n", 1)[0].decode()


def header(buf, name):
    wanted = name.lower().encode()
    for line in buf.split(b"\r\n")[1:]:
        key, _, value = line.partition(b":")
        if key.strip().lower() == wanted:
            return value.strip().decode()
    return None


def body_json(buf):
    return json.loads(buf.partition(b"\r\n\r\n")[2])


def start_count(count_file):
    return len(count_file.read_text().splitlines()) if count_file.exists() else 0


def test_get_routes_observe_without_waking(tmp_path):
    with live_guardian(tmp_path) as (server, count_file, _):
        port = server.server_address[1]
        health = stub_roundtrip(port, get("/health"))
        assert status_line(health).startswith("HTTP/1.1 503")
        assert header(health, "Connection") == "close"
        payload = body_json(health)
        assert payload["status"] == "stopped"
        assert payload["model"] == g.MODEL_ID
        assert payload["unit"] == DEFAULT_UNIT_NAME
        assert payload["unit_state"] == "inactive"
        models = stub_roundtrip(port, get("/v1/models"))
        assert status_line(models).startswith("HTTP/1.1 503")
        root = stub_roundtrip(port, get("/"))
        assert status_line(root).startswith("HTTP/1.1 503")
        metrics = stub_roundtrip(port, get("/metrics"))
        assert status_line(metrics).startswith("HTTP/1.1 200")
        assert 'slotstream_qwen4_guardian_state{state="stopped"} 1' \
            in metrics.partition(b"\r\n\r\n")[2].decode()
        assert start_count(count_file) == 0


def test_an_active_unit_reads_as_starting(tmp_path):
    with live_guardian(tmp_path, "active") as (server, count_file, _):
        port = server.server_address[1]
        health = stub_roundtrip(port, get("/health"))
        payload = body_json(health)
        assert payload["status"] == "starting"
        assert header(health, "Retry-After") == "10"
        metrics = stub_roundtrip(port, get("/metrics"))
        assert 'slotstream_qwen4_guardian_state{state="starting"} 1' \
            in metrics.partition(b"\r\n\r\n")[2].decode()
        answer = stub_roundtrip(port, post("/v1/chat/completions",
                                           json.dumps({"messages": []}).encode()))
        assert status_line(answer).startswith("HTTP/1.1 429")
        assert start_count(count_file) == 1


def test_chat_post_wakes_once_with_debounce_and_answers_429(tmp_path):
    with live_guardian(tmp_path) as (server, count_file, _):
        port = server.server_address[1]
        raw = post("/v1/chat/completions", json.dumps({"model": g.MODEL_ID,
                                                       "messages": []}).encode())
        first = stub_roundtrip(port, raw)
        assert status_line(first).startswith("HTTP/1.1 429")
        assert header(first, "Retry-After") == "10"
        assert header(first, "Connection") == "close"
        payload = body_json(first)
        assert payload["error"]["code"] == "starting"
        assert payload["error"]["type"] == "rate_limit_error"
        assert start_count(count_file) == 1
        second = stub_roundtrip(port, raw)
        assert status_line(second).startswith("HTTP/1.1 429")
        assert start_count(count_file) == 1  # debounced inside the window


def test_failed_unit_is_never_restarted(tmp_path):
    with live_guardian(tmp_path, "failed") as (server, count_file, _):
        port = server.server_address[1]
        answer = stub_roundtrip(port, post("/v1/chat/completions",
                                           json.dumps({"messages": []}).encode()))
        assert status_line(answer).startswith("HTTP/1.1 503")
        payload = body_json(answer)
        assert payload["error"]["code"] == "aborted"
        assert payload["error"]["type"] == "overloaded_error"
        assert "reset-failed" in payload["error"]["message"]
        assert start_count(count_file) == 0
        health = stub_roundtrip(port, get("/health"))
        assert body_json(health)["unit_state"] == "failed"
        metrics = stub_roundtrip(port, get("/metrics"))
        assert 'slotstream_qwen4_guardian_state{state="failed"} 1' \
            in metrics.partition(b"\r\n\r\n")[2].decode()


def test_health_detail_reads_run_end(tmp_path):
    with live_guardian(tmp_path) as (server, _, state_dir):
        server.guardian.state_dir = state_dir
        run_dir = state_dir / "run"
        run_dir.mkdir()
        (run_dir / "END").write_text(
            "ts=2026-12-11T00:00:00Z status=stopped phase=serve rc=0")
        payload = body_json(stub_roundtrip(server.server_address[1], get("/health")))
        assert payload["detail"]["status"] == "stopped"
        assert payload["detail"]["phase"] == "serve"
        assert payload["detail"]["rc"] == "0"


def quiet_drain(conn):
    """Read whatever already arrived, until a short quiet window; the stub backend
    never parses, it only drains before answering."""
    conn.settimeout(0.3)
    drained = b""
    try:
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            drained += chunk
    except socket.timeout:
        pass
    return drained


def echo_backend(response, gate=None, second=None):
    """A stub backend on an ephemeral loopback port that answers with the exact
    given bytes; with a gate it writes `second` only after the client observed
    the first chunk, then closes cleanly."""
    bound = threading.Event()
    holder = {}

    def serve():
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(4)
        holder["port"] = server.getsockname()[1]
        bound.set()
        try:
            conn, _ = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            quiet_drain(conn)
            if gate is None:
                conn.sendall(response)
            else:
                conn.sendall(response)
                if not gate.wait(10):
                    raise AssertionError("the client never observed the first chunk")
                conn.sendall(second)
            conn.shutdown(socket.SHUT_WR)
            time.sleep(0.2)
            conn.close()
        except OSError:
            pass
        finally:
            server.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert bound.wait(5)
    return holder["port"]


def test_relay_is_byte_for_byte(tmp_path):
    with live_guardian(tmp_path) as (server, count_file, _):
        canned = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                  b"Content-Length: 15\r\n\r\n{\"answer\": true}\n")
        backend_port = echo_backend(canned)
        server.guardian.backend_host = "127.0.0.1"
        server.guardian.backend_port = backend_port
        request = post("/v1/chat/completions", json.dumps({"messages": [],
                                                           "stream": True}).encode())
        buf = stub_roundtrip(server.server_address[1], request)
        assert buf == canned  # every byte the backend wrote reached the client
        assert start_count(count_file) == 0  # the relay never wakes the unit


def test_relay_streams_sse_without_buffering(tmp_path):
    with live_guardian(tmp_path) as (server, _, _):
        chunk_one = b"data: one\n\n"
        chunk_two = b"data: two\n\n"
        gate = threading.Event()
        backend_port = echo_backend(chunk_one, gate=gate, second=chunk_two)
        server.guardian.backend_host = "127.0.0.1"
        server.guardian.backend_port = backend_port
        with socket.create_connection(("127.0.0.1", server.server_address[1]),
                                      timeout=5) as sock:
            sock.sendall(post("/v1/chat/completions",
                              json.dumps({"stream": True}).encode()))
            first = sock.recv(65536)
            assert first == chunk_one  # chunk two does not exist yet
            gate.set()
            rest = read_to_eof(sock)
            assert rest == chunk_two


def test_extra_bind_fails_closed(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("SLOTSTREAM_EXTRA_BIND", raising=False)
        mp.delenv("SLOTSTREAM_API_KEY", raising=False)
        assert g.resolve_extra_bind(None, None) is None
        assert g.resolve_extra_bind("", "") is None
        for wildcard in ("0.0.0.0", "::", "*"):
            with pytest.raises(ValueError):
                g.resolve_extra_bind(wildcard, "k")
        with pytest.raises(ValueError):
            g.resolve_extra_bind(EXTRA_BIND_ADDR, "")
        with pytest.raises(ValueError):
            g.resolve_extra_bind_from_env({"SLOTSTREAM_EXTRA_BIND": "0.0.0.0",
                                           "SLOTSTREAM_API_KEY": "k"})
        assert g.resolve_extra_bind_from_env({"SLOTSTREAM_EXTRA_BIND": EXTRA_BIND_ADDR,
                                              "SLOTSTREAM_API_KEY": "k"}) \
            == EXTRA_BIND_ADDR
        assert g.resolve_extra_bind_from_env({}) is None
        args = g.build_parser().parse_args(
            ["--state-dir", str(tmp_path), "--extra-bind", "0.0.0.0", "--api-key", "k"])
        assert g.run_guardian(args) == 2
        args = g.build_parser().parse_args(
            ["--state-dir", str(tmp_path), "--extra-bind", EXTRA_BIND_ADDR])
        assert g.run_guardian(args) == 2  # a bind without a key never opens a socket


def test_extra_bind_rejects_unauthorized_before_waking(tmp_path):
    with live_guardian(tmp_path, extra_key="secret-key-1") as (server, count_file, _):
        port = server.server_address[1]
        health = stub_roundtrip(port, get("/health"))
        assert status_line(health).startswith("HTTP/1.1 401")
        assert header(health, "Connection") == "close"
        assert start_count(count_file) == 0
        wrong = stub_roundtrip(port, post("/v1/chat/completions",
                                          json.dumps({"messages": []}).encode(),
                                          extra=b"Authorization: Bearer wrong\r\n"))
        assert status_line(wrong).startswith("HTTP/1.1 401")
        assert body_json(wrong)["error"]["code"] == "unauthorized"
        assert start_count(count_file) == 0  # the 401 comes before any wake
        right = stub_roundtrip(port, post("/v1/chat/completions",
                                          json.dumps({"messages": []}).encode(),
                                          extra=b"Authorization: Bearer secret-key-1\r\n"))
        assert status_line(right).startswith("HTTP/1.1 429")
        assert start_count(count_file) == 1

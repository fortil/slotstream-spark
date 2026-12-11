#!/usr/bin/env python3
"""Always-on demand guardian for the Qwen4 HTTP front on the AMD host.

The guardian is the address clients use (`127.0.0.1:18436`, the port the front
itself held before the on-demand service). It never loads the model: when the
backend front answers on its internal loopback port (`127.0.0.1:18438`) the
guardian splices the two TCP streams byte for byte, so SSE and keep-alive
clients see the real front. While the backend is down the guardian answers
itself: GET routes observe the state without waking anything, and only a POST
to `/v1/chat/completions` runs the debounced `systemctl --user start
--no-block` of the front unit.

Fail-closed rules carried over from the serving unit: a unit in systemd
`failed` state (the runbook's rc 2/76/137 outcomes) is never auto-restarted;
the guardian answers `503 aborted` until the operator runs
`systemctl --user reset-failed`. An optional extra bind (the one declared
exception of `docs/server-api.md`) is refused at startup unless
`SLOTSTREAM_API_KEY` is set, rejects wildcards, requires Bearer auth on every
request and answers with `Connection: close`.

Standard library only, zero thermal paths, `oom_score_adj` 1000 best-effort
on Linux (AGENTS.md: every process this project starts).
"""
import argparse
import hmac
import json
import os
import shlex
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

MODEL_ID = "qwen4-35b-a3b"
LISTEN_HOST_DEFAULT = "127.0.0.1"
LISTEN_PORT_DEFAULT = 18436
BACKEND_HOST_DEFAULT = "127.0.0.1"
BACKEND_PORT_DEFAULT = 18438
DEFAULT_UNIT = "slotstream-qwen4-front.service"
DEFAULT_START_CMD = "systemctl --user start --no-block"
DEFAULT_STATE_CMD = "systemctl --user show --property=ActiveState --value"
START_DEBOUNCE_S_DEFAULT = 10.0
RETRY_S = 10                      # the Retry-After of every 429 and of a starting 503
BACKEND_PROBE_S = 1.0             # backend connect timeout before the stub answers
REQUEST_TIMEOUT_S = 15.0          # stub-path read timeout for one client request
MAX_BODY_BYTES = 8 << 20          # stub-path body cap; the relay path forwards untouched
RELAY_CHUNK = 65536
SPLICE_JOIN_TIMEOUT_S = 30.0
STARTING_STATES = frozenset({"active", "activating", "reloading"})
FAILED_STATE = "failed"
EXTRA_BIND_WILDCARDS = ("0.0.0.0", "::", "*")
OOM_SCORE_ADJ_PATH = "/proc/self/oom_score_adj"


# --- configuration helpers -------------------------------------------------------------------
def resolve_extra_bind(extra_bind, api_key):
    """The one declared extra bind: an explicit address, never a wildcard, never
    without a key. -> the address, or None when unset (same contract as the front)."""
    if extra_bind in (None, ""):
        return None
    extra_bind = str(extra_bind).strip()
    if extra_bind in EXTRA_BIND_WILDCARDS:
        raise ValueError(f"extra bind {extra_bind!r} is a wildcard address; "
                         "name one local address or leave it empty")
    if not api_key:
        raise ValueError("an extra bind needs an API key set (SLOTSTREAM_API_KEY)")
    return extra_bind


def resolve_extra_bind_from_env(environ=None, cli_bind=None, cli_key=None):
    """The CLI flags win over the environment; empty means unset at that layer."""
    environ = os.environ if environ is None else environ
    bind = cli_bind if cli_bind else environ.get("SLOTSTREAM_EXTRA_BIND")
    key = cli_key if cli_key else environ.get("SLOTSTREAM_API_KEY")
    return resolve_extra_bind(bind, key)


def read_end_status(state_dir):
    """Parse `<state-dir>/run/END` ("ts=... status=... phase=... rc=...") -> dict, or
    None when the file is missing or does not parse."""
    path = Path(state_dir) / "run" / "END"
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not text:
        return None
    fields = {}
    for part in text.splitlines()[0].split():
        if "=" in part:
            key, value = part.split("=", 1)
            fields[key] = value
    return fields or None


def set_oom_score_adj_best_effort():
    """AGENTS.md: oom_score_adj 1000 on every process this project starts. Linux only
    and best-effort: the guardian stays up when the write fails."""
    if sys.platform != "linux":
        return
    try:
        with open(OOM_SCORE_ADJ_PATH, "w", encoding="ascii") as fh:
            fh.write("1000")
    except OSError:
        pass


# --- the guardian ----------------------------------------------------------------------------
class Qwen4Guardian:
    """State and decisions of one guardian instance; the network layer calls in here."""

    def __init__(self, *, unit=DEFAULT_UNIT, state_dir=None,
                 start_cmd=DEFAULT_START_CMD, state_cmd=DEFAULT_STATE_CMD,
                 debounce_s=START_DEBOUNCE_S_DEFAULT,
                 backend_host=BACKEND_HOST_DEFAULT, backend_port=BACKEND_PORT_DEFAULT):
        self.unit = unit
        self.state_dir = state_dir
        self.start_cmd = start_cmd
        self.state_cmd = state_cmd
        self.debounce_s = float(debounce_s)
        self.backend_host = backend_host
        self.backend_port = backend_port
        self._start_lock = threading.Lock()
        self._last_start = 0.0

    def unit_state(self):
        """-> the systemd ActiveState of the unit via `--state-cmd` (the unit name is
        appended as the last argument), lowercased; "unknown" when it cannot be read."""
        if not self.state_cmd:
            return "unknown"
        argv = shlex.split(self.state_cmd) + [self.unit]
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=15.0)
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        first = (proc.stdout or "").strip().splitlines()
        if not first:
            return "unknown"
        return first[0].strip().lower() or "unknown"

    def request_start(self):
        """One debounced start invocation. -> True when this call ran the start command,
        False when a start was already requested inside the debounce window."""
        with self._start_lock:
            now = time.monotonic()
            if now - self._last_start < self.debounce_s:
                return False
            self._last_start = now
            argv = shlex.split(self.start_cmd) + [self.unit]
            try:
                subprocess.run(argv, capture_output=True, text=True, timeout=15.0)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"guardian: start command failed: {exc}", file=sys.stderr,
                      flush=True)
            return True

    def stub_state(self):
        """-> (status, retry, unit_state) for the stub answers while the backend is
        down. A unit systemd holds active (or activating) is a starting front; a start
        requested inside the debounce window is one too; anything else is stopped."""
        state = self.unit_state()
        if state in STARTING_STATES or self._recent_start():
            return "starting", True, state
        return "stopped", False, state

    def _recent_start(self):
        return (time.monotonic() - self._last_start) < self.debounce_s

    def health_payload(self):
        """The GET /health body while the backend is down, in the front's health shape
        plus the guardian-only fields (`unit`, `unit_state`, `detail`)."""
        status, _, unit_state = self.stub_state()
        payload = {"status": status, "model": MODEL_ID, "unit": self.unit,
                   "unit_state": unit_state}
        end = read_end_status(self.state_dir) if self.state_dir else None
        if end:
            payload["detail"] = end
        return payload

    def metrics_text(self):
        """The GET /metrics body while the backend is down: one gauge with the
        guardian-side states, exactly one of them 1."""
        _, _, unit_state = self.stub_state()
        gauge_state = FAILED_STATE if unit_state == FAILED_STATE else \
            self.stub_state()[0]
        lines = ["# HELP slotstream_qwen4_guardian_state guardian-side state of the "
                 "front unit.",
                 "# TYPE slotstream_qwen4_guardian_state gauge"]
        for name in ("stopped", "starting", FAILED_STATE):
            lines.append(f'slotstream_qwen4_guardian_state{{state="{name}"}} '
                         f"{1 if name == gauge_state else 0}")
        return "\n".join(lines) + "\n"

    def refuse_error(self, status, message, code):
        return {"error": {"message": message, "type": _error_type(status),
                          "code": code}}

    def wake_decision(self):
        """The POST /v1/chat/completions decision while the backend is down.
        -> (status, payload, headers). A failed unit is never auto-restarted; anything
        else gets the debounced start and the 429 starting answer."""
        state = self.unit_state()
        if state == FAILED_STATE:
            payload = self.refuse_error(
                503, f"{self.unit} is in systemd {FAILED_STATE} state; inspect the host "
                     f"and run systemctl --user reset-failed {self.unit} before the next "
                     "start", "aborted")
            return 503, payload, {}
        invoked = self.request_start()
        started = "invoked" if invoked else "already requested inside the debounce window"
        payload = self.refuse_error(
            429, f"the front is starting; retry after the Retry-After seconds "
                 f"(start {started})", "starting")
        return 429, payload, {"Retry-After": str(RETRY_S)}


def _error_type(status):
    return {429: "rate_limit_error", 503: "overloaded_error"}.get(int(status),
                                                                  "invalid_request_error")


# --- the relay -------------------------------------------------------------------------------
def _splice(client, backend):
    """Move bytes both ways until either side closes, unbuffered (`TCP_NODELAY` on both
    ends, one recv per sendall): SSE chunks reach the client as the front writes them."""
    for sock in (client, backend):
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def pump(src, dst):
        try:
            while True:
                data = src.recv(RELAY_CHUNK)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    downstream = threading.Thread(target=pump, args=(client, backend), daemon=True)
    upstream = threading.Thread(target=pump, args=(backend, client), daemon=True)
    downstream.start()
    upstream.start()
    # a client that never sends FIN after the backend half-closes would hold the
    # threads and sockets open until process exit; bound the wait and force the
    # release (the daemon pump threads die on the closed sockets' OSError)
    downstream.join(SPLICE_JOIN_TIMEOUT_S)
    upstream.join(SPLICE_JOIN_TIMEOUT_S)
    for sock in (client, backend):
        try:
            sock.close()
        except OSError:
            pass


# --- the stub protocol -----------------------------------------------------------------------
class _StubRequest:
    """One parsed client request on the stub path (headers plus a bounded body, or a
    None body when the head carries chunked encoding or a body over the cap)."""

    def __init__(self, method, path, headers, body):
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body

    def header(self, name):
        return self.headers.get(name.lower())


def _read_request(sock):
    """Read one HTTP request head (and a bounded body when present) -> _StubRequest, or
    None when the client walks away or the head does not parse."""
    sock.settimeout(REQUEST_TIMEOUT_S)
    head = bytearray()
    while b"\r\n\r\n" not in head:
        try:
            chunk = sock.recv(4096)
        except OSError:
            return None
        if not chunk:
            return None
        head += chunk
        if len(head) > 65536:
            return None
    raw = bytes(head)
    raw_head, _, rest = raw.partition(b"\r\n\r\n")
    lines = raw_head.decode("latin-1").split("\r\n")
    parts = lines[0].split()
    if len(parts) != 3:
        return None
    method, path = parts[0], parts[1]
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    if "transfer-encoding" in headers:
        return _StubRequest(method, path, headers, None)
    length = headers.get("content-length")
    if not length:
        return _StubRequest(method, path, headers, b"")
    try:
        wanted = int(length)
    except ValueError:
        return None
    if wanted > MAX_BODY_BYTES:
        return _StubRequest(method, path, headers, None)
    body = rest[:wanted]
    while len(body) < wanted:
        try:
            chunk = sock.recv(min(RELAY_CHUNK, wanted - len(body)))
        except OSError:
            return None
        if not chunk:
            return None
        body += chunk
    return _StubRequest(method, path, headers, body)


def _send_stub(sock, status, payload=None, text=None, headers=None):
    """One stub answer; the stub path never keeps a connection alive."""
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"
    else:
        body = (text or "").encode("utf-8")
        content_type = "text/plain; charset=utf-8"
    head_lines = [f"HTTP/1.1 {status}",
                  f"Content-Type: {content_type}",
                  f"Content-Length: {len(body)}",
                  "Connection: close"]
    for key, value in (headers or {}).items():
        head_lines.append(f"{key}: {value}")
    try:
        sock.sendall(("\r\n".join(head_lines) + "\r\n\r\n").encode("latin-1") + body)
    except OSError:
        pass


def _bearer_authorized(req, api_key):
    header = req.header("authorization") or ""
    scheme, _, token = header.partition(" ")
    return scheme.strip().lower() == "bearer" and \
        hmac.compare_digest(token.strip(), api_key)


def answer_stub(sock, guardian, *, requires_key=False, api_key=""):
    """The whole stub-path routing while the backend refuses TCP. A request on the
    extra bind is rejected 401 before anything else, so it can never wake the unit."""
    req = _read_request(sock)
    if req is None:
        return
    if req.body is None:
        if "transfer-encoding" in req.headers:
            _send_stub(sock, 411, guardian.refuse_error(
                411, "chunked bodies are refused; send Content-Length",
                "length_required"))
        else:
            _send_stub(sock, 413, guardian.refuse_error(
                413, "the request body is too large", "request_too_large"))
        return
    if requires_key and not _bearer_authorized(req, api_key):
        _send_stub(sock, 401, guardian.refuse_error(
            401, "the extra bind needs Authorization: Bearer <SLOTSTREAM_API_KEY>",
            "unauthorized"))
        return
    route = req.path.split("?")[0]
    method = req.method.upper()
    if method == "POST" and route == "/v1/chat/completions":
        status, payload, headers = guardian.wake_decision()
        _send_stub(sock, status, payload, headers=headers)
        return
    if method != "GET":
        _send_stub(sock, 404, guardian.refuse_error(404, f"unknown route {route}",
                                                    "not_found"))
        return
    if route == "/health":
        status, retry, _ = guardian.stub_state()
        headers = {"Retry-After": str(RETRY_S)} if retry else {}
        _send_stub(sock, 503, guardian.health_payload(), headers=headers)
        return
    if route == "/v1/models":
        status, retry, _ = guardian.stub_state()
        payload = guardian.refuse_error(503, f"the front is {status}", status)
        headers = {"Retry-After": str(RETRY_S)} if retry else {}
        _send_stub(sock, 503, payload, headers=headers)
        return
    if route == "/metrics":
        _send_stub(sock, 200, text=guardian.metrics_text())
        return
    if route == "/":
        _send_stub(sock, 503, text="slotstream-spark qwen4 front is stopped\n")
        return
    _send_stub(sock, 404, guardian.refuse_error(404, f"unknown route {route}",
                                                "not_found"))


# --- the socket layer ------------------------------------------------------------------------
class _GuardianServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, guardian, *, requires_key=False, api_key=""):
        self.guardian = guardian
        self.requires_key = requires_key
        self.api_key = api_key
        super().__init__(address, _GuardianHandler)


class _GuardianHandler(socketserver.BaseRequestHandler):
    def setup(self):
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().setup()

    def handle(self):
        server = self.server
        try:
            backend = socket.create_connection(
                (server.guardian.backend_host, server.guardian.backend_port),
                timeout=BACKEND_PROBE_S)
        except OSError:
            backend = None
        if backend is not None:
            try:
                _splice(self.request, backend)
            finally:
                try:
                    backend.close()
                except OSError:
                    pass
            return
        answer_stub(self.request, server.guardian,
                    requires_key=server.requires_key, api_key=server.api_key)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state-dir", required=True,
                        help="the front's state dir (run/END is read for /health detail)")
    parser.add_argument("--listen-host", default=LISTEN_HOST_DEFAULT)
    parser.add_argument("--listen-port", type=int, default=LISTEN_PORT_DEFAULT)
    parser.add_argument("--backend-host", default=BACKEND_HOST_DEFAULT)
    parser.add_argument("--backend-port", type=int, default=BACKEND_PORT_DEFAULT)
    parser.add_argument("--unit", default=DEFAULT_UNIT)
    parser.add_argument("--start-cmd", default=DEFAULT_START_CMD,
                        help="command the wake runs; the unit name is appended")
    parser.add_argument("--state-cmd", default=DEFAULT_STATE_CMD,
                        help="command that prints the unit ActiveState; the unit name "
                             "is appended")
    parser.add_argument("--debounce-s", type=float, default=START_DEBOUNCE_S_DEFAULT,
                        help="minimum seconds between two wake start invocations")
    parser.add_argument("--extra-bind", default="",
                        help="one local address also served with Bearer auth "
                             "(default: SLOTSTREAM_EXTRA_BIND from the environment)")
    parser.add_argument("--api-key", default="",
                        help="the Bearer key of the extra bind (default: "
                             "SLOTSTREAM_API_KEY from the environment)")
    return parser


def _shutdown_servers(servers):
    for server in servers:
        server.shutdown()


def run_guardian(args):
    """Resolve the extra bind (exit 2 on a fail-closed refusal), open the servers and
    serve until SIGTERM/SIGINT. -> the process exit code."""
    guardian = Qwen4Guardian(unit=args.unit, state_dir=args.state_dir,
                             start_cmd=args.start_cmd, state_cmd=args.state_cmd,
                             debounce_s=args.debounce_s,
                             backend_host=args.backend_host,
                             backend_port=args.backend_port)
    try:
        extra_bind = resolve_extra_bind_from_env(cli_bind=args.extra_bind,
                                                 cli_key=args.api_key)
    except ValueError as exc:
        print(f"guardian: {exc}", file=sys.stderr)
        return 2
    api_key = args.api_key if args.api_key else os.environ.get("SLOTSTREAM_API_KEY", "")
    set_oom_score_adj_best_effort()
    try:
        servers = [_GuardianServer((args.listen_host, args.listen_port), guardian)]
        if extra_bind:
            servers.append(_GuardianServer((extra_bind, args.listen_port), guardian,
                                           requires_key=True, api_key=api_key))
    except OSError as exc:
        print(f"guardian: cannot bind: {exc}", file=sys.stderr)
        return 2

    def stop_handler(_signum, _frame):
        threading.Thread(target=_shutdown_servers, args=(servers,), daemon=True).start()

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    for server in servers:
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2},
                         daemon=True).start()
    for server in servers:
        address = server.server_address
        label = "extra" if server.requires_key else "loopback"
        print(f"guardian: {label} listening on {address[0]}:{address[1]} -> "
              f"{args.backend_host}:{args.backend_port}, unit {args.unit}",
              file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(0.5)
    finally:
        _shutdown_servers(servers)


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run_guardian(args)


if __name__ == "__main__":
    sys.exit(main())

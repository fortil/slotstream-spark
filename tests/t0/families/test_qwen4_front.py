"""The Mac battery of the resident Qwen4 HTTP front (torch blocked via sys.modules).

A stub engine behind a real `ThreadingHTTPServer` on loopback port 0 drives every
group of PLAN-qwen4-front.md section 5: (a) wire protocol and dialect-shaped
refusals, (b) the certified-configuration boundary, (c) the single-slot gate with
its bounded FIFO queue, (d) streaming with think and tool-call splitting, (e)
startup, guard and shutdown including the preflight boundaries and the service
wrapper, and (f) the runbook and hygiene checks. The stub replays the certified
tool-high control capture, so the prompt hash and the greedy prefix are pinned
against the same evidence the gate used.
"""
import argparse
import array
import hashlib
import http.client
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import docs_check  # noqa: E402
import private_terms_check as ptc  # noqa: E402
import runbook_check  # noqa: E402
import toolcall_step37 as tc  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer  # noqa: E402
from slotstream_spark.runtime import qwen4_serving as sv  # noqa: E402
from slotstream_spark.server import qwen4_front as F  # noqa: E402
import serve_qwen4 as serve_mod  # noqa: E402
import qwen4_gate_common as gate_common  # noqa: E402
import qwen4_guardian as guardian_mod  # noqa: E402
import qwen4_reposo as reposo_mod  # noqa: E402
from serve_qwen4 import StubAdapter  # noqa: E402

GATE_CAPTURE = ROOT / "db" / "sources" / "runs" / "2026" / "12" \
    / "20261208T205513-familias-qwen4-gate-toolcall"
RUNBOOK = ROOT / "tools" / "amd" / "QWEN4-FRONT-RUNBOOK.md"
WRAPPER = ROOT / "tools" / "amd" / "qwen4_front_service.sh"
SYNC_SCRIPT = ROOT / "tools" / "amd" / "sync_qwen4_tree.sh"
INSTALL_SCRIPT = ROOT / "tools" / "amd" / "install_qwen4_units.sh"
SMOKE = ROOT / "tools" / "amd" / "smoke_qwen4_front.sh"
UNIT = ROOT / "deploy" / "slotstream-qwen4-front.service"
CAPTURED_PROMPT_SHA256 = "dafdb565defdaa6fed993c89456071be3c0e6093b22500c5502b7799ca822ba1"
HOST_AVAIL_KB = 67_000_000          # far above both profile floors
STREAMED_FLOOR_KB = 55_084_111
FULL_FLOOR_KB = 65_966_671
NEIGHBOR_GTT_LIMIT_MIB = 39_612
TOOLS_WRAPPED = [{"type": "function", "function": dict(s)} for s in tc.TOOLS_JSON]
CERT_BODY = {"model": F.MODEL_ID,
             "messages": [{"role": "user", "content": tc.TOOL_DOMAINS[0][1]}],
             "tools": TOOLS_WRAPPED, "reasoning_effort": "high"}
LOG_KEYS = {"ts", "request_id", "route", "status", "profile", "reasoning_effort",
            "has_tools", "stream", "prompt_tokens", "completion_tokens", "finish_reason",
            "pool_hits", "pool_misses", "pool_evictions", "pool_record_reads",
            "vm_rss_mib", "device_reserved_mib", "mem_avail_mib", "gtt_used_mib",
            "elapsed_s"}


@pytest.fixture(scope="module", autouse=True)
def _no_torch():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def tok():
    return Qwen4Tokenizer.vendored()


@pytest.fixture(scope="module")
def encoder_cls():
    return F.load_chat_encoder()


@pytest.fixture(scope="module")
def capture():
    engine = json.loads((GATE_CAPTURE / "engine-free.json").read_text())
    row = next(r for r in engine["rows"] if r["id"] == "free-p00-high")
    prompt = json.loads((GATE_CAPTURE / "free-p00-high.json").read_text())
    gen_ids = [int(t) for t in row["gen_ids"]]
    return {"gen_ids": gen_ids, "script": gen_ids + [int(QWEN4.eos_ids[0])],
            "prompt_sha256": prompt["prompt_sha256"]}


def ids_sha256(ids):
    return hashlib.sha256(array.array("i", [int(t) for t in ids]).tobytes()).hexdigest()


def _fake_host(root: Path, avail_kb=HOST_AVAIL_KB, gtt_mib=1000, oom="1000"):
    root.mkdir(parents=True, exist_ok=True)
    meminfo = root / "meminfo"
    meminfo.write_text(f"MemTotal: 4000000000 kB\nMemAvailable: {avail_kb} kB\n")
    dev = root / "drm" / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(gtt_mib << 20))
    oom_path = root / "oom_score_adj"
    oom_path.write_text(oom + "\n")
    return {"meminfo": str(meminfo), "drm": str(root / "drm"), "oom": str(oom_path),
            "meminfo_path": meminfo}


class _Stack:
    def __init__(self, front, servers):
        self.front = front
        self.servers = servers
        self.threads = [threading.Thread(target=s.serve_forever,
                                         kwargs={"poll_interval": 0.05}, daemon=True)
                        for s in servers]
        for thread in self.threads:
            thread.start()

    @property
    def port(self):
        return self.servers[0].server_address[1]

    def close(self):
        for server in self.servers:
            server.shutdown()
        for server in self.servers:
            server.server_close()


def make_stack(tmp_path, capture, tok, encoder_cls, script, *, queue_max=0, attach=True,
               profile="streamed", avail_kb=HOST_AVAIL_KB, api_key="", keepalive_s=15.0,
               adapter=None, prefill_delay_s=0.0, step_delay_s=0.0, log=True):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 4000000000 kB\nMemAvailable: {avail_kb} kB\n")
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    ad = adapter or StubAdapter(tok, QWEN4.eos_ids, script=script, meminfo_path=str(meminfo),
                                prefill_delay_s=prefill_delay_s, step_delay_s=step_delay_s)
    cfg = sv.serving_config(QWEN4, profile=profile, bind_host="127.0.0.1")
    front = F.Qwen4Front(profile=profile, cfg=cfg, tokenizer=tok, encoder_cls=encoder_cls,
                         adapter=ad, queue_max=queue_max,
                         requests_log=str(logs / "requests.jsonl") if log else None,
                         meminfo_path=str(meminfo), keepalive_s=keepalive_s, api_key=api_key)
    if attach:
        front.attach(ad)
    return _Stack(front, [F.FrontHTTPServer(("127.0.0.1", 0), front)]), meminfo


def _request(port, method, path, body=None, headers=None, timeout=30.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = None
        hdrs = dict(headers or {})
        if body is not None:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        return resp, resp.read()
    finally:
        conn.close()


def _json_request(port, method, path, body=None, headers=None, timeout=30.0):
    resp, data = _request(port, method, path, body, headers, timeout)
    return resp, json.loads(data.decode("utf-8"))


def _sse(port, body, headers=None, timeout=30.0):
    resp, data = _request(port, "POST", "/v1/chat/completions", body, headers, timeout)
    raw = data.decode("utf-8")
    events = []
    for line in raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[len("data: "):]))
    return resp, raw, events


def chat_body(**over):
    body = {"model": F.MODEL_ID,
            "messages": [{"role": "user", "content": "Reply with OK."}]}
    body.update(over)
    return body


class _RecordingStub(StubAdapter):
    """A stub that records the engine entry points requests actually reach, so a test
    can prove a refused or disconnected request never touched the engine."""

    def __init__(self, *args, calls, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = calls

    def reset(self):
        self.calls.append("reset")
        super().reset()

    def forward(self, chunk_ids):
        self.calls.append("forward")
        return super().forward(chunk_ids)

    def decode_step(self, token):
        self.calls.append("decode")
        return super().decode_step(token)


def _raw_post(sock, body):
    """One keep-alive POST over a raw socket, so the test closes the socket at will."""
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                 b"Content-Type: application/json\r\nContent-Length: "
                 + str(len(body)).encode() + b"\r\n\r\n" + body)


def _wait_until(predicate, timeout=10.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def _metrics_value(stack, needle):
    text = _request(stack.port, "GET", "/metrics")[1].decode("utf-8")
    for line in text.splitlines():
        if line.startswith(needle):
            return line.rsplit(" ", 1)[1]
    return None


def _read_log(meminfo_dir):
    path = meminfo_dir.parent / "logs" / "requests.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- (a) protocol conformance -----------------------------------------------------------------------
def test_root_route_and_options_shape(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, data = _request(stack.port, "GET", "/")
        assert resp.status == 200
        assert data.decode("utf-8") == F.ROOT_TEXT + "\n"
        resp, data = _request(stack.port, "OPTIONS", "/")
        assert resp.status == 204
        assert resp.getheader("Allow") == "GET, POST, OPTIONS"
    finally:
        stack.close()


def test_health_across_the_lifecycle(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          attach=False)
    try:
        resp, payload = _json_request(stack.port, "GET", "/health")
        assert resp.status == 503
        assert payload["status"] == "loading" and payload["profile"] == "streamed"
        assert payload["model"] == F.MODEL_ID
        assert resp.getheader("Retry-After") == str(F.RETRY_STATE_S)
        stack.front.attach(stack.front.adapter)
        resp, payload = _json_request(stack.port, "GET", "/health")
        assert resp.status == 200 and payload["status"] == "ready"
        assert payload["pool_records"] == 5880 and payload["window"] == 32768
        assert payload["toolcall_effort"] == "high"
        for field in ("vm_rss_mib", "device_reserved_mib", "mem_avail_mib", "gtt_used_mib"):
            assert field in payload
        stack.front.begin_stop()
        resp, payload = _json_request(stack.port, "GET", "/health")
        assert resp.status == 503 and payload["status"] == "stopping"
    finally:
        stack.close()


def test_models_and_metrics_pins(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          attach=False)
    try:
        resp, payload = _json_request(stack.port, "GET", "/v1/models")
        assert resp.status == 503 and payload["error"]["code"] == "loading"
        stack.front.attach(stack.front.adapter)
        resp, payload = _json_request(stack.port, "GET", "/v1/models")
        model = payload["data"][0]
        assert model["id"] == F.MODEL_ID and payload["object"] == "list"
        assert model["context_window"] == 32768 and model["serving_profile"] == "streamed"
        assert model["max_output_tokens"] == F.DEFAULT_MAX_OUTPUT_TOKENS
        text = _request(stack.port, "GET", "/metrics")[1].decode("utf-8")
        assert 'slotstream_qwen4_state{state="ready"} 1' in text
        assert "slotstream_qwen4_busy " in text
        _json_request(stack.port, "POST", "/v1/chat/completions", chat_body())
        text = _request(stack.port, "GET", "/metrics")[1].decode("utf-8")
        assert ('slotstream_qwen4_requests_total{route="/v1/chat/completions",'
                'status="200"} 1') in text
    finally:
        stack.close()


def test_unknown_routes_answer_in_the_dialect_of_the_path(tmp_path, capture, tok,
                                                          encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, payload = _json_request(stack.port, "GET", "/nope")
        assert resp.status == 404 and payload["error"]["code"] == "not_found"
        assert set(payload["error"]) == {"message", "type", "code"}
        resp, payload = _json_request(stack.port, "POST", "/v1/messages", {"model": "x"})
        assert resp.status == 404
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "not_found_error"
        resp, payload = _json_request(stack.port, "POST", "/api/chat", {"model": "x"})
        assert resp.status == 404 and set(payload) == {"error"}
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions/extra",
                                      {"model": "x"})
        assert resp.status == 404 and payload["error"]["code"] == "not_found"
    finally:
        stack.close()


def test_bad_bodies_are_dialect_refusals(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      b"{not json")
        assert resp.status == 400 and payload["error"]["code"] == "invalid_request_error"
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", b"[1,2]")
        assert resp.status == 400
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "hi"}]})
        assert resp.status == 400 and "model" in payload["error"]["message"]
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      {"model": F.MODEL_ID, "messages": "nope"})
        assert resp.status == 400 and "messages" in payload["error"]["message"]
    finally:
        stack.close()


def test_body_size_limit_drains_and_chunked_refused(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        big = b'{"model":"x","pad":"' + b"p" * ((F.MAX_BODY_BYTES) + 64) + b'"}'
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", big,
                                      timeout=60.0)
        assert resp.status == 413 and payload["error"]["code"] == "request_too_large"
        conn = http.client.HTTPConnection("127.0.0.1", stack.port, timeout=30.0)
        try:
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.putheader("Content-Type", "application/json")
            conn.endheaders()
            conn.send(b"2\r\n{}\r\n0\r\n\r\n")
            resp = conn.getresponse()
            payload = json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()
        assert resp.status == 411 and payload["error"]["code"] == "length_required"
    finally:
        stack.close()


def test_cross_origin_is_loopback_only(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, _ = _request(stack.port, "GET", "/health",
                           headers={"Origin": "http://localhost:5173"})
        assert resp.status == 200
        assert resp.getheader("Access-Control-Allow-Origin") == "http://localhost:5173"
        assert resp.getheader("Vary") == "Origin"
        resp, payload = _json_request(stack.port, "GET", "/health",
                                      headers={"Origin": "http://evil.example"})
        assert resp.status == 403 and payload["error"]["code"] == "forbidden"
    finally:
        stack.close()


def test_vision_refused_before_tokenizing_and_before_the_gate(tmp_path, capture, tok,
                                                              encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        body = chat_body(messages=[{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}]}])
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 400 and payload["error"]["code"] == "invalid_image"
        assert "vision off" in payload["error"]["message"]
        assert stack.front.gate.busy is False
        assert stack.front.active_generations == 0
    finally:
        stack.close()


def test_post_while_loading_is_429_never_503(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          attach=False)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 429 and payload["error"]["code"] == "loading"
        assert resp.getheader("Retry-After") == str(F.RETRY_STATE_S)
    finally:
        stack.close()


# --- (b) certified enforcement ----------------------------------------------------------------------
def test_prompt_identity_through_the_front(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        req = F.parse_chat_request(stack.front,
                                   json.dumps(CERT_BODY).encode("utf-8"))
        assert req.effort == "high" and req.tool_definitions
        ids = stack.front.encode_prompt(req)
        assert len(ids) == 679
        assert ids_sha256(ids) == capture["prompt_sha256"] == CAPTURED_PROMPT_SHA256
    finally:
        stack.close()


@pytest.mark.parametrize("override", [
    {"reasoning_effort": "off"}, {"reasoning_effort": "low"},
    {"reasoning_effort": "xhigh"}, {"enable_thinking": False},
    {"reasoning_effort": "nope"},
])
def test_tools_are_certified_at_effort_high_only(tmp_path, capture, tok, encoder_cls,
                                                 override):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        body = dict(CERT_BODY, **override)
        if "enable_thinking" in override:
            body.pop("reasoning_effort", None)   # effort omitted: (False, None) -> "off"
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 400
        if override.get("reasoning_effort") == "nope":
            assert payload["error"]["code"] == "invalid_request_error"
            assert "reasoning_effort must be one of" in payload["error"]["message"]
        else:
            assert payload["error"]["code"] == "uncertified_toolcall_effort"
            assert "familias-qwen4-toolcall-acceptance" in payload["error"]["message"]
    finally:
        stack.close()


def test_conflicting_thinking_settings_refused(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        body = chat_body(enable_thinking=False, reasoning_effort="high")
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 400
        assert "conflicting thinking settings" in payload["error"]["message"]
    finally:
        stack.close()


def test_tool_choice_rules(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, _ = _json_request(stack.port, "POST", "/v1/chat/completions",
                                dict(CERT_BODY, tool_choice="auto"))
        assert resp.status == 200
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      dict(CERT_BODY, tool_choice={
                                          "type": "function",
                                          "function": {"name": "get_weather"}}))
        assert resp.status == 400 and "tool_choice" in payload["error"]["message"]
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(tool_choice="auto"))
        assert resp.status == 400 and "tool_choice needs tools" in payload["error"]["message"]
    finally:
        stack.close()


@pytest.mark.parametrize("key, value, code", [
    ("temperature", 0.7, "unsupported_sampling"),
    ("top_p", 0.5, "unsupported_sampling"),
    ("top_k", 4, "unsupported_sampling"),
    ("min_p", 0.1, "unsupported_sampling"),
    ("presence_penalty", 1.0, "unsupported_sampling"),
    ("frequency_penalty", 1.0, "unsupported_sampling"),
    ("n", 2, "unsupported_sampling"),
    ("logprobs", True, "unsupported_sampling"),
    ("top_logprobs", 1, "unsupported_sampling"),
    ("logit_bias", {"1": 1}, "invalid_request_error"),
    ("echo", True, "unsupported_sampling"),
    ("store", True, "invalid_request_error"),
    ("parallel_tool_calls", True, "invalid_request_error"),
    ("response_format", {"type": "json_object"}, "invalid_request_error"),
    ("service_tier", "flex", "invalid_request_error"),
])
def test_greedy_only_boundary_refusals(tmp_path, capture, tok, encoder_cls, key, value,
                                       code):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(**{key: value}))
        assert resp.status == 400 and payload["error"]["code"] == code
    finally:
        stack.close()


def test_greedy_defaults_are_accepted(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        body = chat_body(temperature=0, top_p=1.0, top_k=1, n=1, seed=7,
                         service_tier="auto", response_format={"type": "text"},
                         stop=["OK"], max_tokens=64)
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 200 and payload["choices"][0]["finish_reason"] == "stop"
    finally:
        stack.close()


def test_negative_temperature_and_nan_constants_are_refused(tmp_path, capture, tok,
                                                            encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(temperature=-1))
        assert resp.status == 400 and payload["error"]["code"] == "invalid_request_error"
        assert "temperature must be 0 or omitted" in payload["error"]["message"]
        raw = ('{"model": "%s", "temperature": NaN, "messages": [{"role": "user", '
               '"content": "hi"}]}' % F.MODEL_ID).encode("utf-8")
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", raw)
        assert resp.status == 400 and "not valid JSON" in payload["error"]["message"]
        raw = ('{"model": "%s", "top_p": Infinity, "messages": [{"role": "user", '
               '"content": "hi"}]}' % F.MODEL_ID).encode("utf-8")
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", raw)
        assert resp.status == 400 and "not valid JSON" in payload["error"]["message"]
    finally:
        stack.close()


def test_context_length_refusals(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        window = stack.front.cfg.window
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=window))
        assert resp.status == 400 and payload["error"]["code"] == "context_length_exceeded"
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=0))
        assert resp.status == 400 and "positive integer" in payload["error"]["message"]
        real_encode = stack.front.encode_prompt
        stack.front.encode_prompt = lambda req: list(range(window))
        try:
            resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                          chat_body())
            assert resp.status == 400
            assert payload["error"]["code"] == "context_length_exceeded"
        finally:
            stack.front.encode_prompt = real_encode
        req = F.parse_chat_request(stack.front, json.dumps(chat_body()).encode("utf-8"))
        assert stack.front.resolve_max_tokens(req, 100) == F.DEFAULT_MAX_OUTPUT_TOKENS
        req.max_tokens = 5
        assert stack.front.resolve_max_tokens(req, window - 5) == 5
        req.max_tokens = 6
        with pytest.raises(F.FrontError) as raised:
            stack.front.resolve_max_tokens(req, window - 5)
        assert raised.value.status == 400
        assert raised.value.code == "context_length_exceeded"
    finally:
        stack.close()


def test_no_tools_with_effort_off_precloses_think(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("plain answer", allow_special=False) \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        body = chat_body(reasoning_effort="off")
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 200
        message = payload["choices"][0]["message"]
        assert message["content"] == "plain answer"
        assert message.get("reasoning_content") in (None, "")
    finally:
        stack.close()


def test_think_stays_open_until_the_close_tag(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("hello there", allow_special=False) \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=64))
        assert resp.status == 200
        message = payload["choices"][0]["message"]
        assert message.get("reasoning_content") == "hello there"
        assert message.get("content") in (None, "")
    finally:
        stack.close()


def test_non_loopback_bind_refused(tmp_path, capture, tok, encoder_cls):
    with pytest.raises(ValueError):
        sv.ServingConfig.validate_bind_host("0.0.0.0")
    with pytest.raises(ValueError):
        sv.serving_config(QWEN4, profile="streamed", bind_host="0.0.0.0")


def test_extra_bind_rules(tmp_path, capture, tok, encoder_cls):
    assert F.resolve_extra_bind(None, "") is None
    assert F.resolve_extra_bind("", "") is None
    assert F.resolve_extra_bind("192.0.2.9", "k") == "192.0.2.9"
    for address in ("0.0.0.0", "::", "*"):
        with pytest.raises(ValueError):
            F.resolve_extra_bind(address, "k")
    with pytest.raises(ValueError):
        F.resolve_extra_bind("192.0.2.9", "")
    assert serve_mod.resolve_extra_bind(
        {"SLOTSTREAM_EXTRA_BIND": "192.0.2.9", "SLOTSTREAM_API_KEY": "k"}) == "192.0.2.9"
    with pytest.raises(ValueError):
        serve_mod.resolve_extra_bind({"SLOTSTREAM_EXTRA_BIND": "192.0.2.9"})


def test_extra_bind_needs_the_bearer_key(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          api_key="sekrit")
    extra = F.FrontHTTPServer(("127.0.0.1", 0), stack.front, requires_key=True)
    stack.servers.append(extra)
    thread = threading.Thread(target=extra.serve_forever, kwargs={"poll_interval": 0.05},
                              daemon=True)
    thread.start()
    try:
        port = extra.server_address[1]
        resp, payload = _json_request(port, "GET", "/health")
        assert resp.status == 401 and payload["error"]["code"] == "unauthorized"
        resp, payload = _json_request(port, "GET", "/health",
                                      headers={"Authorization": "Bearer wrong"})
        assert resp.status == 401
        resp, payload = _json_request(port, "GET", "/health",
                                      headers={"Authorization": "Bearer sekrit"})
        assert resp.status == 200 and payload["status"] == "ready"
        resp, payload = _json_request(stack.port, "GET", "/health")
        assert resp.status == 200          # the loopback address never asks
    finally:
        stack.close()


# --- (c) queue and concurrency ----------------------------------------------------------------------
def test_busy_is_429_with_retry_after_never_503(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        ticket = stack.front.gate.enter()
        try:
            resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                          chat_body())
            assert resp.status == 429
            assert payload["error"]["code"] == "busy"
            assert resp.getheader("Retry-After") == str(F.RETRY_BUSY_S)
            assert _metrics_value(stack, "slotstream_qwen4_busy ") == "1"
        finally:
            stack.front.gate.leave()
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 200
    finally:
        stack.close()


def test_gate_fifo_cancel_and_overflow():
    gate = F.GenerationGate(2)
    assert gate.enter_fast() == 0
    results = {}

    def waiter(name, ev=None):
        results[name] = gate.enter(ev)

    first = threading.Thread(target=waiter, args=("first", threading.Event()))
    first.start()
    time.sleep(0.05)
    assert gate.waiting == 1
    second = threading.Thread(target=waiter, args=("second",))
    second.start()
    time.sleep(0.05)
    assert gate.waiting == 2
    assert gate.enter() is None                # over the bounded queue
    gate.cancel(1)                             # a canceled waiter leaves the queue
    first.join(2.0)
    assert not first.is_alive()
    assert results["first"] is None
    gate.leave()                               # the slot frees and grants ticket 2
    second.join(2.0)
    assert not second.is_alive()
    assert results["second"] == 2
    gate.leave()
    assert gate.enter_fast() == 0


def test_concurrent_streams_never_interleave_and_collision_is_429(tmp_path, capture, tok,
                                                                  encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          queue_max=0)
    barrier = threading.Barrier(2)
    out = {}

    def stream(name):
        body = chat_body(stream=True, max_tokens=64)
        barrier.wait()
        conn = http.client.HTTPConnection("127.0.0.1", stack.port, timeout=30.0)
        try:
            conn.request("POST", "/v1/chat/completions",
                         body=json.dumps(body).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            out[name] = (resp.status, raw)
        finally:
            conn.close()

    threads = [threading.Thread(target=stream, args=(n,)) for n in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30.0)
    statuses = sorted(out[name][0] for name in out)
    assert statuses == [200, 429]
    winner_raw = next(raw for status, raw in out.values() if status == 200)
    loser_raw = next(raw for status, raw in out.values() if status == 429)
    assert "busy" in loser_raw
    ids_seen = set()
    for line in winner_raw.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            ids_seen.add(json.loads(line[6:])["id"])
    assert len(ids_seen) == 1
    assert winner_raw.endswith("data: [DONE]\n\n")
    winner_events = [json.loads(line[6:]) for line in winner_raw.splitlines()
                     if line.startswith("data: ") and line != "data: [DONE]"]
    assert winner_events[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(e["id"] in ids_seen for e in winner_events)
    assert winner_events[0]["choices"][0]["delta"].get("role") == "assistant"
    stack.close()


def test_fifo_queue_serves_in_order_and_overflows(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("well ", allow_special=False) * 12 \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script, queue_max=2,
                          step_delay_s=0.02)
    order = {}
    out = {}

    def chat(name, delay):
        time.sleep(delay)
        started = time.monotonic()
        try:
            resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                          chat_body(max_tokens=256), timeout=60.0)
            out[name] = (resp.status, payload)
        except Exception as e:  # noqa: BLE001 - surfaced through the assert below
            out[name] = (0, repr(e))
        order[name] = time.monotonic() - started

    threads = [threading.Thread(target=chat, args=(name, delay))
               for name, delay in (("a", 0.0), ("b", 0.15), ("c", 0.30), ("d", 0.45))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90.0)
    assert out["d"][0] == 429 and out["d"][1]["error"]["code"] == "busy"
    for name in ("a", "b", "c"):
        assert out[name][0] == 200, out[name]
        assert out[name][1]["choices"][0]["finish_reason"] == "stop"
    assert order["a"] < order["b"] < order["c"]
    stack.close()


def test_client_disconnect_releases_the_gate(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("alpha ", allow_special=False) * 40 \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script, step_delay_s=0.03)
    sock = socket.create_connection(("127.0.0.1", stack.port), timeout=10.0)
    body = json.dumps(chat_body(stream=True, max_tokens=256)).encode("utf-8")
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\n"
                 b"Host: 127.0.0.1\r\nContent-Type: application/json\r\n"
                 b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    sock.settimeout(5.0)
    seen = sock.recv(256)
    assert b"200" in seen or seen.startswith(b"HTTP/1.1 200")
    sock.close()
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        if _metrics_value(stack, "slotstream_qwen4_busy ") == "0":
            break
        time.sleep(0.1)
    assert _metrics_value(stack, "slotstream_qwen4_busy ") == "0"
    resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                  chat_body(max_tokens=64))
    assert resp.status == 200
    stack.close()


def test_queued_waiter_leaves_the_queue_on_disconnect(tmp_path, capture, tok,
                                                      encoder_cls):
    script = tok.tokenize_segment("held ", allow_special=False) * 20 \
        + [int(QWEN4.eos_ids[0])]
    calls = []
    adapter = _RecordingStub(tok, QWEN4.eos_ids, script=script, calls=calls,
                             meminfo_path=str(tmp_path / "meminfo"), step_delay_s=0.03)
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script, queue_max=1,
                          adapter=adapter)
    holder = socket.create_connection(("127.0.0.1", stack.port), timeout=10.0)
    _raw_post(holder, json.dumps(chat_body(stream=True, max_tokens=256)).encode("utf-8"))
    assert _wait_until(lambda: stack.front.gate.busy)
    waiter = socket.create_connection(("127.0.0.1", stack.port), timeout=10.0)
    _raw_post(waiter, json.dumps(chat_body(stream=True, max_tokens=64)).encode("utf-8"))
    assert _wait_until(lambda: stack.front.gate.waiting == 1)
    waiter.close()   # the client walks away while still queued
    assert _wait_until(lambda: stack.front.gate.waiting == 0, timeout=6.0)
    assert _wait_until(lambda: not stack.front.gate.busy, timeout=30.0)
    # the dead waiter never ran encode, admission or prefill: one reset, the holder's
    assert calls.count("reset") == 1
    resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                  chat_body(max_tokens=64))
    assert resp.status == 200
    assert calls.count("reset") == 2
    holder.close()
    stack.close()


def test_stop_drains_queued_waiters_that_never_touch_the_engine(tmp_path, capture, tok,
                                                                encoder_cls):
    """The finding-1 window: a waiter is sitting in the queue when stop fires. It must
    get a 429 refusal naming the state and the engine must never see it — the active
    count cannot hit zero across the gate handoff."""
    script = tok.tokenize_segment("held ", allow_special=False) * 20 \
        + [int(QWEN4.eos_ids[0])]
    calls = []
    adapter = _RecordingStub(tok, QWEN4.eos_ids, script=script, calls=calls,
                             meminfo_path=str(tmp_path / "meminfo"), step_delay_s=0.03)
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script, queue_max=2,
                          adapter=adapter)
    holder_out, waiter_out = {}, {}

    def holder():
        holder_out["resp"] = _json_request(stack.port, "POST", "/v1/chat/completions",
                                           chat_body(max_tokens=256), timeout=60.0)

    def waiter():
        waiter_out["resp"] = _json_request(stack.port, "POST", "/v1/chat/completions",
                                           chat_body(max_tokens=64), timeout=60.0)

    threads = [threading.Thread(target=holder, daemon=True),
               threading.Thread(target=waiter, daemon=True)]
    threads[0].start()
    assert _wait_until(lambda: stack.front.gate.busy)
    threads[1].start()
    assert _wait_until(lambda: stack.front.gate.waiting == 1)
    resets_before_stop = calls.count("reset")
    stack.front.begin_stop()
    for thread in threads:
        thread.join(30.0)
        assert not thread.is_alive()
    holder_resp, holder_payload = holder_out["resp"]
    assert holder_resp.status == 429 and holder_payload["error"]["code"] == "stopping"
    waiter_resp, waiter_payload = waiter_out["resp"]
    assert waiter_resp.status == 429 and waiter_payload["error"]["code"] == "stopping"
    assert stack.front.gate.waiting == 0
    assert resets_before_stop == 1                    # only the holder ever ran
    assert calls.count("reset") == resets_before_stop   # the waiter never touched the engine
    stack.close()


def _parking_gate(gate):
    """Shadow the gate condition's `wait` so every waiter parks right after a wait
    returns, holding no lock: the test can then probe the gate exactly in the
    leave()-to-claim handoff window. -> (park, release)."""
    park, release = threading.Event(), threading.Event()
    original_wait = gate._cv.wait

    def parked_wait(timeout=None):
        got = original_wait(timeout)
        gate._cv.release()   # park holding nothing: the handoff stays in flight
        park.set()
        release.wait(30.0)
        gate._cv.acquire()
        return got

    gate._cv.wait = parked_wait
    return park, release


def test_gate_handoff_holds_the_slot_against_a_new_request():
    """Finding 1a: while a granted handoff is in flight (the promoted waiter is parked
    before it re-acquires the gate lock), a new request must get the queue or the busy
    refusal, never a second concurrent slot. The slot stays owned from `leave()` to the
    waiter's claim."""
    gate = F.GenerationGate(2)
    assert gate.enter_fast() == 0           # a holder owns the slot
    park, release = _parking_gate(gate)
    state = {}

    def waiter():
        state["b"] = gate.enter(threading.Event())

    b = threading.Thread(target=waiter)
    b.start()
    assert _wait_until(lambda: gate.waiting == 1)
    gate.leave()                            # pops B, grants it, keeps the slot busy
    assert park.wait(10.0)                  # B parked: the handoff is in flight right now
    assert gate._granted is not None and gate.busy
    assert gate.enter_fast() is None        # a new request can never take a second slot
    d_cancel = threading.Event()

    def late_caller():
        state["d"] = gate.enter(d_cancel)

    d = threading.Thread(target=late_caller)
    d.start()
    assert _wait_until(lambda: gate.waiting == 1)   # D queued behind the grant in flight
    assert state.get("d") is None
    release.set()                           # B resumes and claims its grant
    b.join(10.0)
    assert state["b"] == 1                  # the granted waiter took the slot, not D
    gate.leave()                            # B is done: the queue hands the slot to D
    d.join(10.0)
    assert state["d"] == 2
    gate.leave()
    assert not gate.busy and gate.waiting == 0
    assert gate.enter_fast() == 0           # the gate still grants cleanly afterwards


def test_cancelled_grant_still_releases_the_slot_and_serves_the_next_waiter(
        tmp_path, capture, tok, encoder_cls):
    """Finding 1b: a waiter promoted by `leave()` whose client disconnects before it
    claims the grant must still run the full refusal-and-cleanup path: it was
    registered on grant, so it must refuse without touching the engine and still call
    `gate.leave()` and unregister itself. active_generations returns to 0, the waiter
    behind it is served, and a shutdown never hangs on the leaked count."""
    script = tok.tokenize_segment("held ", allow_special=False) * 20 \
        + [int(QWEN4.eos_ids[0])]
    calls = []
    adapter = _RecordingStub(tok, QWEN4.eos_ids, script=script, calls=calls,
                             meminfo_path=str(tmp_path / "meminfo"), step_delay_s=0.03)
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, script,
                                queue_max=2, adapter=adapter)
    front = stack.front
    gate = front.gate
    park, release = _parking_gate(gate)
    holder_out, late_out = {}, {}

    def holder():
        holder_out["resp"] = _json_request(stack.port, "POST", "/v1/chat/completions",
                                           chat_body(max_tokens=64), timeout=60.0)

    def late_caller():
        try:
            late_out["resp"] = _json_request(stack.port, "POST", "/v1/chat/completions",
                                             chat_body(max_tokens=64), timeout=60.0)
        except Exception as e:  # noqa: BLE001 - a stranded queue surfaces here
            late_out["resp"] = (0, repr(e))

    holder_thread = threading.Thread(target=holder, daemon=True)
    holder_thread.start()
    assert _wait_until(lambda: gate.busy)
    granted = socket.create_connection(("127.0.0.1", stack.port), timeout=10.0)
    _raw_post(granted, json.dumps(chat_body(max_tokens=64)).encode("utf-8"))
    assert _wait_until(lambda: gate.waiting == 1)
    assert park.wait(10.0)                  # B parked inside its queue wait
    holder_thread.join(60.0)
    assert not holder_thread.is_alive()
    assert holder_out["resp"][0].status == 200
    # the holder's response bytes reach the client before its handler finally runs,
    # so wait for the handoff itself: B is parked and never claims, so `_granted`
    # stays set, and with exactly one registered cancel that entry is B's grant,
    # not the holder's (which unregisters only after the grant)
    assert _wait_until(lambda: gate._granted is not None
                       and len(list(front._cancels)) == 1)
    with front._active_lock:
        registered = list(front._cancels)
    assert len(registered) == 1
    b_cancel = registered[0]
    assert front.active_generations == 1   # the in-flight grant holds the count up
    granted.close()                         # the granted waiter's client walks away
    assert _wait_until(lambda: b_cancel.is_set())
    late_thread = threading.Thread(target=late_caller, daemon=True)
    late_thread.start()
    assert _wait_until(lambda: gate.waiting == 1)   # C queues behind the grant in flight
    release.set()                           # B resumes: claim, refuse, and clean up
    assert _wait_until(lambda: front.active_generations == 0, timeout=30.0)
    late_thread.join(60.0)
    assert not late_thread.is_alive()
    resp, payload = late_out["resp"]
    assert resp.status == 200 and payload["choices"][0]["finish_reason"] == "stop"
    assert front.active_generations == 0    # the cancelled grant unregistered itself
    assert not gate.busy and gate.waiting == 0
    assert calls.count("reset") == 2        # holder + C; the cancelled grant never ran
    assert _wait_until(lambda: any(line["status"] == 429 for line in _read_log(meminfo)))
    refusal = next(line for line in _read_log(meminfo) if line["status"] == 429)
    assert refusal["finish_reason"] == "ready"   # refused before the engine, front ready
    front.stop_grace_s = 1.0
    started = time.monotonic()
    front.finish_stop([])
    assert time.monotonic() - started < 5.0   # a leaked grant would stall the drain here
    stack.close()


def test_attach_never_overwrites_a_concurrent_stop(tmp_path, capture, tok, encoder_cls):
    """Finding 1c: `attach` reads the stop request and flips the state under the same
    lock `begin_stop` and `cut` use, so a load finishing while a stop lands can never
    leave the front ready."""
    for _ in range(25):
        stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                              attach=False)
        front = stack.front
        barrier = threading.Barrier(2)

        def do_attach():
            barrier.wait()
            front.attach(front.adapter)

        def do_stop():
            barrier.wait()
            front.begin_stop()

        threads = [threading.Thread(target=do_attach, daemon=True),
                   threading.Thread(target=do_stop, daemon=True)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30.0)
            assert not thread.is_alive()
        assert front.state == "stopping"   # ready can never survive a concurrent stop
        stack.close()


# --- (d) streaming, think and tool calls ------------------------------------------------------------
def test_sse_first_chunk_carries_role_and_the_done_marker(tmp_path, capture, tok,
                                                          encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, raw, events = _sse(stack.port, chat_body(stream=True, max_tokens=64))
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "text/event-stream"
        assert raw.endswith("data: [DONE]\n\n")
        assert events[0]["choices"][0]["delta"].get("role") == "assistant"
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert events[-1]["choices"][0]["delta"] == {}
        assert all(e["object"] == "chat.completion.chunk" for e in events)
    finally:
        stack.close()


def test_stream_options_include_usage(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, raw, events = _sse(stack.port, chat_body(stream=True, max_tokens=64,
                                                       stream_options={"include_usage": True}))
        assert resp.status == 200 and raw.endswith("data: [DONE]\n\n")
        final = events[-1]
        assert final["choices"][0]["finish_reason"] == "stop"
        usage = final["usage"]
        assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] == 41
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        resp, raw, events = _sse(stack.port, chat_body(stream=True, max_tokens=64))
        assert resp.status == 200
        assert all("usage" not in event for event in events)
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=64,
                                                stream_options={"include_usage": True}))
        assert resp.status == 200 and payload["usage"]["completion_tokens"] == 41
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=64,
                                                stream_options={"include_usage": "yes"}))
        assert resp.status == 400 and "boolean" in payload["error"]["message"]
    finally:
        stack.close()


def test_incremental_utf8_repairs_split_multibyte_tokens(tmp_path, capture, tok,
                                                         encoder_cls):
    head = tok.tokenize_segment("observed ", allow_special=False)
    script = head + [248069] + [156, 94, 94] \
        + tok.tokenize_segment(" tail", allow_special=False) + [int(QWEN4.eos_ids[0])]
    whole = tok.decode([156, 94, 94])
    assert "�" not in whole
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=64))
        assert resp.status == 200
        message = payload["choices"][0]["message"]
        assert message["reasoning_content"] == "observed "
        assert whole in message["content"] and message["content"].endswith(" tail")
        assert "�" not in json.dumps(payload, ensure_ascii=False)
    finally:
        stack.close()


def test_newline_after_think_close_is_stripped(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("reasoned", allow_special=False) + [248069] \
        + tok.tokenize_segment("\n\nAnswer here.", allow_special=False) \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(max_tokens=64))
        assert resp.status == 200
        message = payload["choices"][0]["message"]
        assert message["reasoning_content"] == "reasoned"
        assert message["content"] == "Answer here."
    finally:
        stack.close()


def test_ping_keepalive_during_a_silent_prefill(tmp_path, capture, tok, encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                          keepalive_s=0.2, prefill_delay_s=0.6)
    try:
        resp, raw, events = _sse(stack.port, chat_body(stream=True, max_tokens=64),
                                  timeout=60.0)
        assert resp.status == 200
        assert ": ping\n\n" in raw
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert raw.endswith("data: [DONE]\n\n")
    finally:
        stack.close()


def test_certified_tool_high_reply_matches_the_capture(tmp_path, capture, tok,
                                                       encoder_cls):
    prefix = ""
    for tid in capture["gen_ids"]:
        prefix += tok.decode([tid])
        if "</think>" in prefix:
            break
    assert "</think>" in prefix
    prefix = prefix[:prefix.index("</think>")]   # the close tag never enters reasoning_content
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      CERT_BODY)
        assert resp.status == 200
        choice = payload["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls"
        assert message.get("content") in (None, "")
        assert message["reasoning_content"].startswith(prefix)
        call = message["tool_calls"][0]
        assert call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
        assert payload["usage"]["completion_tokens"] == 41   # 40 ids + the counted eos
    finally:
        stack.close()


def test_streamed_tool_call_fragments_match_the_folded_reply(tmp_path, capture, tok,
                                                             encoder_cls):
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        resp, folded = _json_request(stack.port, "POST", "/v1/chat/completions", CERT_BODY)
        folded_args = folded["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        resp, raw, events = _sse(stack.port, dict(CERT_BODY, stream=True))
        assert resp.status == 200 and raw.endswith("data: [DONE]\n\n")
        fragments, names, indexes = [], [], []
        for event in events:
            delta = event["choices"][0]["delta"]
            for call in delta.get("tool_calls") or []:
                indexes.append(call["index"])
                if call["function"].get("name"):
                    names.append(call["function"]["name"])
                if call["function"].get("arguments"):
                    fragments.append(call["function"]["arguments"])
        assert names == ["get_weather"]
        assert set(indexes) == {0}
        assert "".join(fragments) == folded_args
        assert json.loads(folded_args) == {"city": "Paris"}
        assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    finally:
        stack.close()


def test_stop_sequence_ends_the_answer(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("say OK now", allow_special=False) \
        + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(stop="OK", max_tokens=64,
                                                reasoning_effort="off"))
        assert resp.status == 200
        choice = payload["choices"][0]
        assert choice["finish_reason"] == "stop"
        content = choice["message"]["content"]
        assert content.startswith("say") and "OK" not in content
    finally:
        stack.close()


def test_stop_string_on_the_last_allowed_token_finishes_stop(tmp_path, capture, tok,
                                                             encoder_cls):
    head = tok.tokenize_segment("Ze", allow_special=False)
    tail = tok.tokenize_segment("bra", allow_special=False)
    assert len(head) >= 1 and len(tail) >= 1
    limit = len(head) + len(tail)   # the stop string completes on the last allowed token
    script = head + tail + [int(QWEN4.eos_ids[0])]
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, script)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body(stop=["Zebra"], max_tokens=limit,
                                                reasoning_effort="off"))
        assert resp.status == 200
        choice = payload["choices"][0]
        assert choice["finish_reason"] == "stop", choice
        assert "Zebra" not in choice["message"]["content"]
    finally:
        stack.close()


# --- (e) startup, guard and shutdown ----------------------------------------------------------------
def test_profile_pins_streamed_and_full(tmp_path, capture, tok, encoder_cls):
    streamed = sv.serving_config(QWEN4, profile="streamed", bind_host="127.0.0.1")
    full = sv.serving_config(QWEN4, profile="full", bind_host="127.0.0.1")
    assert (streamed.pool_records, streamed.group_experts, streamed.prefill_chunk,
            streamed.window) == (5880, 256, 1024, 32768)
    assert (full.pool_records, full.group_experts, full.prefill_chunk,
            full.window) == (10240, 256, 1024, 32768)
    assert full.toolcall_effort == "high" and full.oom_score_adj == 1000
    stack, _ = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        assert stack.front.cfg.pool_records == 5880
        # the floor's transient allowance is the frozen literal terms of Plan section 3
        # stage 6, computed here independently of the helper it must match
        transient = 2 * streamed.prefill_chunk * QWEN4.vocab_size * 4 \
            + sv.SERVING_ACT_ALLOWANCE_BYTES
        assert stack.front.request_floor_bytes() \
            == pack_qwen4.DM12_FLOOR_BYTES + transient
    finally:
        stack.close()


@pytest.mark.parametrize("profile", ("streamed", "full"))
def test_transient_helper_equals_the_own_device_tail_terms(profile):
    """Plan section 3 stage 6: the request-transient helper is exactly the trailing
    terms `serving_own_device_mib` adds before its MiB shift — byte for byte, nothing
    missing, nothing extra."""
    cfg = sv.serving_config(QWEN4, profile=profile, bind_host="127.0.0.1")
    need = sv.serving_need(QWEN4, cfg)
    chunk = cfg.prefill_chunk
    loaded_bytes = (need["table"] + need["residents"] + need["pool"] + need["caches"]
                    + need["states"] + need["workspace"])
    transient = sv.serving_request_transient_bytes(QWEN4, chunk)
    assert (loaded_bytes + transient) >> 20 \
        == sv.serving_own_device_mib(QWEN4, need, chunk)
    assert transient == 2 * chunk * QWEN4.vocab_size * 4 + sv.SERVING_ACT_ALLOWANCE_BYTES


def test_plan_blocks_match_the_gate_implementation():
    """Plan section 1: the front-owned planner keeps the exact semantics of the gate's
    `plan_blocks`, including the refusals."""
    subs = (3, 14, 128, 1024)
    ns = list(range(1, 48)) + [127, 128, 129, 1022, 1023, 1024, 1025, 2047, 2048,
                               4095, 4096]
    for sub in subs:
        for n in ns:
            blocks = F.plan_blocks(n, sub)
            assert blocks == gate_common.plan_blocks(n, sub), (n, sub)
            assert sum(blocks) == n and max(blocks) <= sub
            assert all(block != 1 for block in blocks[1:])   # no lone block mid-sequence
    for n, sub in ((0, 14), (-2, 14), (7, 2), (7, 0)):
        with pytest.raises(ValueError):
            F.plan_blocks(n, sub)
        with pytest.raises(ValueError):
            gate_common.plan_blocks(n, sub)


@pytest.mark.parametrize("profile, avail_kb, gtt_mib, rc", [
    ("streamed", STREAMED_FLOOR_KB, 1000, 0),
    ("streamed", STREAMED_FLOOR_KB - 1, 1000, 75),
    ("full", FULL_FLOOR_KB, 1000, 0),
    ("full", FULL_FLOOR_KB - 1, 1000, 75),
    ("streamed", HOST_AVAIL_KB, NEIGHBOR_GTT_LIMIT_MIB, 0),
    ("streamed", HOST_AVAIL_KB, NEIGHBOR_GTT_LIMIT_MIB + 1, 75),
])
def test_preflight_subprocess_boundaries(tmp_path, profile, avail_kb, gtt_mib, rc):
    host = _fake_host(tmp_path / "host", avail_kb=avail_kb, gtt_mib=gtt_mib)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "amd" / "serve_qwen4.py"), "preflight",
         "--profile", profile, "--meminfo", host["meminfo"], "--drm-root", host["drm"]],
        capture_output=True, text=True, timeout=120,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert proc.returncode == rc
    if rc == 0:
        doc = json.loads(proc.stdout.strip().splitlines()[-1])
        assert doc["ok"] is True and doc["profile"] == profile
        assert doc["gtt_used_mib"] == gtt_mib
        assert doc["mem_avail_mib"] == avail_kb >> 10
    else:
        assert '"ok": false' in proc.stderr
        assert proc.stderr.count("preflight") >= 1


def test_admission_429_under_low_live_memory(tmp_path, capture, tok, encoder_cls):
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"],
                                avail_kb=1_000_000)
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 429 and payload["error"]["code"] == "memory_pressure"
        assert resp.getheader("Retry-After") == str(F.RETRY_STATE_S)
        meminfo.write_text(f"MemTotal: 4000000000 kB\nMemAvailable: {HOST_AVAIL_KB} kB\n")
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 200
        lines = _read_log(meminfo)
        refusals = [line for line in lines if line["status"] == 429]
        assert refusals and refusals[0]["finish_reason"] == "memory_pressure"
    finally:
        stack.close()


class _CutStub(StubAdapter):
    def decode_step(self, token):
        raise pack_qwen4.PackCut("cut rehearsal: the guard fired mid-flight")


def test_packcut_midflight_switches_to_cut_and_429s(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("gamma ", allow_special=False) * 8 \
        + [int(QWEN4.eos_ids[0])]
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, script,
                                adapter=_CutStub(tok, QWEN4.eos_ids, script=script,
                                                 meminfo_path=str(tmp_path / "meminfo")))
    try:
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 429 and payload["error"]["code"] == "cut"
        assert stack.front.state == "cut"
        resp, payload = _json_request(stack.port, "GET", "/health")
        assert resp.status == 503 and payload["status"] == "cut"
        resp, payload = _json_request(stack.port, "POST", "/v1/chat/completions",
                                      chat_body())
        assert resp.status == 429 and payload["error"]["code"] == "cut"
    finally:
        stack.close()


def test_begin_stop_cancels_the_active_generation(tmp_path, capture, tok, encoder_cls):
    script = tok.tokenize_segment("delta ", allow_special=False) * 40 \
        + [int(QWEN4.eos_ids[0])]
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, script,
                                step_delay_s=0.03)
    out = {}

    def chat():
        out["resp"] = _json_request(stack.port, "POST", "/v1/chat/completions",
                                    chat_body(max_tokens=256), timeout=60.0)

    thread = threading.Thread(target=chat, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not stack.front.gate.busy:
        time.sleep(0.05)
    assert stack.front.gate.busy
    stack.front.begin_stop()
    thread.join(60.0)
    resp, payload = out["resp"]
    assert resp.status == 429 and payload["error"]["code"] == "stopping"
    resp, payload = _json_request(stack.port, "GET", "/health")
    assert resp.status == 503 and payload["status"] == "stopping"
    stack.close()


def test_request_log_is_sanitized(tmp_path, capture, tok, encoder_cls):
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    try:
        marker = "PROMPT-MARKER-should-never-appear"
        body = chat_body(messages=[{"role": "user", "content": f"{marker} weather?"}])
        resp, _ = _json_request(stack.port, "POST", "/v1/chat/completions", body)
        assert resp.status == 200
        resp, _ = _json_request(stack.port, "POST", "/v1/chat/completions",
                                b"{ malformed")   # a refused generation request: logged
        assert resp.status == 400
        # the refusal line is written by the handler thread after the response
        # bytes are already out; poll instead of reading the file immediately
        assert _wait_until(lambda: len(_read_log(meminfo)) >= 2), _read_log(meminfo)
        lines = _read_log(meminfo)
        assert len(lines) == 2
        record = next(line for line in lines if line["status"] == 200)
        refusal = next(line for line in lines if line["status"] == 400)
        assert set(record) == LOG_KEYS and set(refusal) == LOG_KEYS
        assert record["route"] == "/v1/chat/completions" and record["status"] == 200
        assert record["prompt_tokens"] > 0 and record["completion_tokens"] == 41
        assert refusal["route"] == "/v1/chat/completions"
        assert refusal["request_id"] is None
        assert refusal["finish_reason"] == "invalid_request_error"
        assert marker not in json.dumps(lines)
        assert record["ts"].endswith("Z") and re.match(r"^\d{4}-\d{2}-\d{2}T", record["ts"])
    finally:
        stack.close()


def test_keepalive_connection_counts_and_logs_the_second_refusal(tmp_path, capture, tok,
                                                                 encoder_cls):
    """Finding 2: HTTP/1.1 reuses one handler instance across the requests of a
    persistent connection, so `_generation_finalized` must reset per request: a
    refusal that follows a served generation on the same socket must still be counted
    in /metrics and logged to requests.jsonl."""
    stack, meminfo = make_stack(tmp_path, capture, tok, encoder_cls, capture["script"])
    conn = http.client.HTTPConnection("127.0.0.1", stack.port, timeout=30.0)
    try:
        body = json.dumps(chat_body(max_tokens=64)).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json"})
        first = conn.getresponse()
        first.read()
        assert first.status == 200
        conn.request("POST", "/v1/chat/completions", body=b"{ malformed",
                     headers={"Content-Type": "application/json"})
        second = conn.getresponse()
        second.read()
        assert second.status == 400   # same socket, same handler instance
    finally:
        conn.close()
    needle = ('slotstream_qwen4_requests_total{route="/v1/chat/completions",'
              'status="400"} 1')
    assert _wait_until(lambda: needle
                       in _request(stack.port, "GET", "/metrics")[1].decode("utf-8"))
    assert _wait_until(lambda: any(line["status"] == 400 for line in _read_log(meminfo)))
    refusal = next(line for line in _read_log(meminfo) if line["status"] == 400)
    assert refusal["finish_reason"] == "invalid_request_error"
    stack.close()


def _serve_args(tmp_path, **over):
    host = _fake_host(tmp_path / "host")
    state = tmp_path / "state"
    fields = dict(profile="streamed", bind_host="127.0.0.1", backend="stub",
                  artifact=None, port=0, queue_max=0, state_dir=str(state),
                  meminfo=host["meminfo"], drm_root=host["drm"], oom_path=host["oom"],
                  requests_log=str(state / "logs" / "requests.jsonl"), no_verify=True,
                  allow_buffered=True, stub_prefill_delay_s=0.0, stub_step_delay_s=0.0)
    fields.update(over)
    return argparse.Namespace(**fields)


def test_serve_refuses_a_non_loopback_bind_with_rc2(tmp_path):
    assert serve_mod.cmd_serve(_serve_args(tmp_path, bind_host="0.0.0.0")) == 2


def test_serve_refuses_a_wrong_oom_score_adj_with_rc75(tmp_path):
    host = _fake_host(tmp_path / "host", oom="500")
    state = tmp_path / "state"
    args = argparse.Namespace(profile="streamed", bind_host="127.0.0.1", backend="stub",
                              artifact=None, port=0, queue_max=0, state_dir=str(state),
                              meminfo=host["meminfo"], drm_root=host["drm"],
                              oom_path=host["oom"],
                              requests_log=str(state / "logs" / "requests.jsonl"),
                              no_verify=True, allow_buffered=True,
                              stub_prefill_delay_s=0.0, stub_step_delay_s=0.0)
    assert serve_mod.cmd_serve(args) == 75


def test_serve_guard_cut_mid_load_returns_rc76(tmp_path, monkeypatch):
    def cut_open(args, cfg, guard):
        raise pack_qwen4.PackCut("cut rehearsal at load")

    monkeypatch.setattr(serve_mod, "open_torch", cut_open)
    args = _serve_args(tmp_path, backend="torch", artifact="dummy-artifact")
    assert serve_mod.cmd_serve(args) == serve_mod.RC_CUT


def test_serve_unexpected_load_error_cuts_with_rc2(tmp_path, monkeypatch):
    """An exception outside the caught set must cut the front, not leave /health in
    loading forever."""
    def boom(args, cfg, guard):
        raise RuntimeError("unexpected artifact defect rehearsal")

    monkeypatch.setattr(serve_mod, "open_torch", boom)
    args = _serve_args(tmp_path, backend="torch", artifact="dummy-artifact")
    assert serve_mod.cmd_serve(args) == serve_mod.RC_CONFIG


def test_serve_sigterm_drains_and_stops_with_rc0(tmp_path, capture, tok, encoder_cls):
    host = _fake_host(tmp_path / "host")
    state = tmp_path / "state"
    port = 18989
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": str(ROOT)}
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "tools" / "amd" / "serve_qwen4.py"), "serve",
         "--backend", "stub", "--state-dir", str(state), "--bind-host", "127.0.0.1",
         "--port", str(port), "--meminfo", host["meminfo"], "--drm-root", host["drm"],
         "--oom-path", host["oom"]],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    ready = False
    deadline = time.monotonic() + 120.0
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                resp, payload = _json_request(port, "GET", "/health", timeout=3.0)
                if resp.status == 200 and payload["status"] == "ready":
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.2)
        assert ready, "the stub serve never reached ready"
        proc.terminate()
        try:
            _, stderr = proc.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
            raise AssertionError("the stub serve ignored SIGTERM")
        assert proc.returncode == 0
        assert '"event": "ready"' in stderr and '"event": "stopping"' in stderr
        assert '"event": "stopped"' in stderr and '"rc": 0' in stderr
        assert not (state / "logs" / "requests.jsonl").exists()   # no requests were served
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


# --- the wrapper -------------------------------------------------------------------------------------
def _write_fake(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    path.chmod(0o755)
    return path


FAKE_OK = '#!/usr/bin/env bash\necho \'{"ok": true, "profile": "streamed", ' \
          '"gtt_used_mib": 1000, "mem_avail_mib": 60000, "floor_bytes": 12884901888}\'\n'


def _wrapper_env(tmp_path):
    return {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}


def test_wrapper_dry_run_prints_and_creates_nothing(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    tree, models, state = tmp_path / "tree", tmp_path / "models", tmp_path / "state"
    tree.mkdir(); models.mkdir()
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", "--wait", "--dry-run", "--image", "img:x",
         str(tree), str(models), "qwen4-35b-a3b-artifact", str(state)],
        capture_output=True, text=True, timeout=60,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 0, proc.stderr
    err = proc.stderr
    assert "dry-run" in err
    assert f"gtt_used_mib <= {NEIGHBOR_GTT_LIMIT_MIB}" in err
    assert f"MemAvailable >= {STREAMED_FLOOR_KB} kB (streamed)" in err
    assert "retry_on_cut=0" in err
    assert re.search(r"^preflight: .* preflight --profile streamed", err, re.M)
    serve_line = next(line for line in err.splitlines() if line.startswith("serve:"))
    readable = serve_line.replace("\\ ", " ")   # print_cmd quotes with printf %q
    for flag in ("--cpus=4", "--security-opt", "--device", "--group-add", "--network",
                 "--mount", "-w", "--entrypoint", "/bin/sh", "img:x",
                 "--artifact /models/qwen4-35b-a3b-artifact", "--profile streamed"):
        assert flag in readable, flag
    assert "cpufreq" not in err
    assert not (state / "run").exists() and not (state / "logs").exists()
    assert not state.exists()


def test_wrapper_stays_down_when_the_stop_trigger_exists(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    state = tmp_path / "state"
    (state / "run").mkdir(parents=True)
    (state / "run" / "STOP").write_text("")
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", str(tmp_path / "tree"), str(tmp_path / "models"),
         "qwen4-35b-a3b-artifact", str(state)],
        capture_output=True, text=True, timeout=60,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 0, proc.stderr
    end = (state / "run" / "END").read_text()
    assert re.match(r"^ts=\S+ status=stopped phase=preflight rc=0$", end)
    assert not (state / "run" / "STOP").exists()
    assert "staying down" in proc.stderr


def test_wrapper_preflight_subcommand_passthrough(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    proc = subprocess.run(
        ["bash", str(WRAPPER), "preflight", str(tmp_path / "tree"),
         str(tmp_path / "models"), "qwen4-35b-a3b-artifact", str(tmp_path / "state")],
        capture_output=True, text=True, timeout=60,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout.strip().splitlines()[-1])
    assert doc["ok"] is True and doc["profile"] == "streamed"


FAKE_FLAKY = '#!/usr/bin/env bash\n' \
             'N=$(cat "$FAKE_COUNT" 2>/dev/null || echo 0)\n' \
             'N=$((N+1)); echo "$N" > "$FAKE_COUNT"\n' \
             'if [ "$N" -le 2 ]; then\n' \
             '  echo \'{"ok": false, "profile": "streamed", "gtt_used_mib": 40000, ' \
             '"mem_avail_mib": 50000}\' >&2\n' \
             '  exit 75\n' \
             'fi\n' \
             'echo \'{"ok": true, "profile": "streamed", "gtt_used_mib": 1000, ' \
             '"mem_avail_mib": 60000}\'\n'

FAKE_ALWAYS_REFUSE = '#!/usr/bin/env bash\n' \
                     'echo \'{"ok": false, "profile": "streamed", "gtt_used_mib": 40000, ' \
                     '"mem_avail_mib": 50000}\' >&2\n' \
                     'exit 75\n'

FAKE_PODMAN = '#!/usr/bin/env bash\n' \
              'case "$1" in\n' \
              '  run)\n' \
              '    shift\n' \
              '    ( trap "exit 0" TERM INT; while :; do sleep 1; done ) &\n' \
              '    child=$!\n' \
              '    echo "$child" > "$FAKE_STATE/fake.pid"\n' \
              '    trap "kill -TERM $child 2>/dev/null; exit 0" TERM INT\n' \
              '    wait "$child"\n' \
              '    ;;\n' \
              '  stop)\n' \
              '    if [ -f "$FAKE_STATE/fake.pid" ]; then\n' \
              '      kill -TERM "$(cat "$FAKE_STATE/fake.pid")" 2>/dev/null || true\n' \
              '      for _ in 1 2 3 4 5; do\n' \
              '        kill -0 "$(cat "$FAKE_STATE/fake.pid")" 2>/dev/null || break\n' \
              '        sleep 0.2\n' \
              '      done\n' \
              '    fi\n' \
              '    echo "fake-podman stop"\n' \
              '    ;;\n' \
              '  *)\n' \
              '    echo "fake-podman $*"\n' \
              '    ;;\n' \
              'esac\n'

FAKE_CUT_PODMAN = '#!/usr/bin/env bash\n' \
                  'if [ "$1" != "run" ]; then exit 0; fi\n' \
                  'N=$(cat "$FAKE_SERVE_COUNT" 2>/dev/null || echo 0)\n' \
                  'N=$((N+1)); echo "$N" > "$FAKE_SERVE_COUNT"\n' \
                  'if [ "$N" -le 1 ]; then exit 76; fi\n' \
                  'exit 0\n'


def test_wrapper_wait_and_retry_then_clean_stop(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_FLAKY)
    podman = _write_fake(tmp_path, "fake_podman.sh", FAKE_PODMAN)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    env = dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake),
               QWEN4_FRONT_PODMAN=str(podman), FAKE_COUNT=str(tmp_path / "count"),
               FAKE_STATE=str(state))
    proc = subprocess.Popen(
        ["bash", str(WRAPPER), "start", "--wait", "--retry-interval-s", "1",
         "--max-wait-s", "60", str(tree), str(models), "qwen4-35b-a3b-artifact",
         str(state)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        env=env)
    try:
        pid_file = state / "fake.pid"
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not pid_file.exists():
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        assert pid_file.exists(), "the wrapper never reached the serve phase"
        stop = subprocess.run(["bash", str(WRAPPER), "stop", str(state)],
                              capture_output=True, text=True, timeout=60, env=env)
        assert stop.returncode == 0, stop.stderr
        try:
            _, stderr = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise AssertionError("the wrapper ignored the clean stop")
        assert proc.returncode == 0
        end = (state / "run" / "END").read_text()
        assert re.match(r"^ts=\S+ status=stopped phase=serve rc=0$", end)
        rc_lines = (state / "run" / "rc.txt").read_text().splitlines()
        assert len(rc_lines) == 4
        assert rc_lines[0].endswith("preflight rc=75")
        assert rc_lines[1].endswith("preflight rc=75")
        assert rc_lines[2].endswith("preflight rc=0")
        assert rc_lines[3].endswith("serve rc=0")
        for line in rc_lines:
            assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z (preflight|serve) rc=\d+$",
                            line)
        service_log = (state / "logs" / "service.log").read_text()
        assert service_log.count("waiting profile=streamed rc=75") == 2
        assert "next_poll_s=1" in service_log and "next_poll_s=2" in service_log
        assert "clean-stop trigger consumed" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def test_wrapper_refuses_after_max_wait(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_ALWAYS_REFUSE)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", "--wait", "--retry-interval-s", "1",
         "--max-wait-s", "1", str(tree), str(models), "qwen4-35b-a3b-artifact", str(state)],
        capture_output=True, text=True, timeout=60,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 75
    end = (state / "run" / "END").read_text()
    assert re.match(r"^ts=\S+ status=refused phase=preflight rc=75$", end)
    assert "expired while the host was occupied" in proc.stderr


@pytest.mark.parametrize("retry, expect_rc, expect_status, expect_lines", [
    ("0", 76, "cut", 2),
    ("1", 0, "stopped", 4),
])
def test_wrapper_retry_on_cut(tmp_path, retry, expect_rc, expect_status, expect_lines):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    podman = _write_fake(tmp_path, "fake_podman.sh", FAKE_CUT_PODMAN)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", "--wait", "--retry-on-cut", retry,
         "--retry-interval-s", "1", str(tree), str(models), "qwen4-35b-a3b-artifact",
         str(state)],
        capture_output=True, text=True, timeout=120,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake),
                 QWEN4_FRONT_PODMAN=str(podman), FAKE_SERVE_COUNT=str(tmp_path / "count")))
    assert proc.returncode == expect_rc, proc.stderr
    end = (state / "run" / "END").read_text()
    assert re.match(rf"^ts=\S+ status={expect_status} phase=serve rc={expect_rc}$", end)
    rc_lines = (state / "run" / "rc.txt").read_text().splitlines()
    assert len(rc_lines) == expect_lines
    assert rc_lines[-1].endswith(f"serve rc={expect_rc}")
    if retry == "1":
        assert rc_lines[0].endswith("preflight rc=0")
        assert rc_lines[1].endswith("serve rc=76")
        assert rc_lines[2].endswith("preflight rc=0")
        assert rc_lines[3].endswith("serve rc=0")
        assert "one retry allowed after a clean preflight" in proc.stderr
    else:
        assert rc_lines[0].endswith("preflight rc=0")
        assert "operator inspection required" in proc.stderr


def test_wrapper_sigterm_during_the_preflight_wait_stops_cleanly(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_ALWAYS_REFUSE)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    proc = subprocess.Popen(
        ["bash", str(WRAPPER), "start", "--wait", "--retry-interval-s", "2",
         str(tree), str(models), "qwen4-35b-a3b-artifact", str(state)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    try:
        rc_txt = state / "run" / "rc.txt"
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if rc_txt.exists() and rc_txt.read_text().strip():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        assert rc_txt.exists(), "the wrapper never ran its first preflight attempt"
        proc.terminate()
        try:
            _, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise AssertionError("the wrapper ignored SIGTERM during the preflight wait")
        assert proc.returncode == 0
        end = (state / "run" / "END").read_text()
        assert re.match(r"^ts=\S+ status=stopped phase=preflight rc=0$", end)
        assert not (state / "run" / "STOP").exists()
        assert "staying down" in stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def test_wrapper_sigterm_during_serve_records_stopped_rc0(tmp_path):
    fake = _write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    podman = _write_fake(tmp_path, "fake_podman.sh", FAKE_PODMAN)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    proc = subprocess.Popen(
        ["bash", str(WRAPPER), "start", "--wait", str(tree), str(models),
         "qwen4-35b-a3b-artifact", str(state)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        env=dict(_wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake),
                 QWEN4_FRONT_PODMAN=str(podman), FAKE_STATE=str(state)))
    try:
        pid_file = state / "fake.pid"
        assert _wait_until(lambda: pid_file.exists(), timeout=60.0, interval=0.2), \
            "the wrapper never reached the serve phase"
        proc.terminate()
        try:
            _, stderr = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise AssertionError("the wrapper ignored SIGTERM during serve")
        assert proc.returncode == 0
        end = (state / "run" / "END").read_text()
        assert re.match(r"^ts=\S+ status=stopped phase=serve rc=0$", end)
        rc_lines = (state / "run" / "rc.txt").read_text().splitlines()
        assert rc_lines[-1].endswith("serve rc=0")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


# --- (f) runbook and hygiene ------------------------------------------------------------------------
def test_runbook_characters_local_paths_and_pins():
    text = RUNBOOK.read_text()
    assert [f"{ch!r} ({name})" for ch, name in docs_check.FORBIDDEN.items()
            if ch in text] == []
    assert [name for pattern, name in docs_check.LOCAL if pattern.search(text)] == []
    for pin in ("39612", "55,084,111 kB", "65,966,671 kB", "127.0.0.1:18436",
                "127.0.0.1:18438", "18437", "status=cut rc=76", "status=aborted rc=137",
                "uncertified_toolcall_effort", "never restart", "systemctl --user",
                "slotstream-qwen4-guardian.service", "slotstream-qwen4-reposo.timer",
                "qwen4-front/tree", "reset-failed", "run/END", "150 s"):
        assert pin in text, pin
    assert "CLOUD=on" not in text


def test_runbook_repository_paths_exist():
    text = RUNBOOK.read_text()
    missing = []
    for span in runbook_check.SPAN.findall(text):
        for raw in span.split():
            tok_ = raw.strip(",;:()")
            if (any(c in tok_ for c in "$<>*~=") or "://" in tok_ or tok_.startswith("-")
                    or tok_.startswith("/") or not re.match(r"^[\w./@+-]+$", tok_)):
                continue
            if runbook_check.UNIT.match(tok_):
                continue   # a systemd unit name; deploy/ coverage is the unit-contract test
            looks_path = (("/" in tok_ and not tok_.endswith("/"))
                          or tok_.endswith(runbook_check.EXTS))
            if looks_path and not (ROOT / tok_).exists():
                missing.append(tok_)
    assert missing == []


def test_runbook_flags_exist_in_the_wrapper_and_serve():
    text = RUNBOOK.read_text()
    wrapper_flags = set(re.findall(r"(--[a-z0-9-]+)", WRAPPER.read_text()))
    serve_flags = set()
    for sub in ("preflight", "serve"):
        parser = serve_mod.build_parser()
        subparsers = next(a for a in parser._actions
                          if isinstance(a, argparse._SubParsersAction)).choices
        serve_flags |= set(subparsers[sub]._option_string_actions)
    service_flags = set()
    for script in (guardian_mod.__file__, reposo_mod.__file__,
                   str(SYNC_SCRIPT), str(INSTALL_SCRIPT)):
        service_flags |= set(re.findall(r"(--[a-z0-9][a-z0-9-]+)",
                                        Path(script).read_text()))
    for module in (guardian_mod, reposo_mod):
        for action in module.build_parser()._actions:
            service_flags.update(action.option_strings)
    external = {"--user", "--no-block",          # systemctl/journalctl flags
                "--property",                    # loginctl show-user --property=Linger
                "--filter",                      # podman ps --filter
                "--dangerously-skip-permissions"}   # a claude-code flag the runbook forbids
    runbook_flags = set(re.findall(r"(--[a-z0-9][a-z0-9-]+)", text))
    known = wrapper_flags | serve_flags | service_flags | external
    unknown = runbook_flags - known
    assert unknown == set(), unknown
    usage = "\n".join(WRAPPER.read_text().splitlines()[1:31])
    for flag in ("--wait", "--retry-interval-s", "--max-wait-s", "--retry-on-cut",
                 "--profile", "--image", "--meminfo", "--drm-root", "--dry-run"):
        assert flag in usage and flag in wrapper_flags


def test_runbook_passes_private_terms():
    terms = ptc.load_terms(ptc.resolve_terms_path(None))
    text = RUNBOOK.read_text()
    assert list(ptc.scan_text(text, terms)) == []
    for path in (WRAPPER, SMOKE):
        assert list(ptc.scan_text(path.read_text(), terms)) == []


def test_no_cpu_thermal_knob_is_touched():
    front_py = (ROOT / "slotstream_spark" / "server" / "qwen4_front.py").read_text()
    serve_py = (ROOT / "tools" / "amd" / "serve_qwen4.py").read_text()
    wrapper = WRAPPER.read_text()
    unit = UNIT.read_text()
    for text in (front_py, serve_py, wrapper, unit):
        assert "/sys/devices/system/cpu/cpufreq" not in text
    for path in (WRAPPER, UNIT):
        executable = "\n".join(line for line in path.read_text().splitlines()
                               if not line.lstrip().startswith(("#", "*")))
        for knob in ("scaling_max_freq", "cpufreq", "boost"):
            assert knob not in executable, (path.name, knob)
    # the smoke layer reads the knobs to verify they are unchanged and never writes them
    smoke = SMOKE.read_text()
    assert "cpufreq" in smoke and not re.search(r">\s*/sys/devices", smoke)
    assert not re.search(r"tee\b.*sys/devices", smoke)


def test_wrapper_and_unit_share_the_podman_flag_contract():
    """On-demand plan: the podman container contract stays pinned on the wrapper;
    the unit pins how the wrapper is invoked instead of carrying podman flags."""
    wrapper = WRAPPER.read_text()
    unit = UNIT.read_text()
    wrapper_only = ("--cpus=4", "--security-opt label=disable", "--device /dev/kfd",
                    "--device /dev/dri", "--group-add keep-groups", "--network host",
                    "--mount type=tmpfs,dst=/cache,tmpfs-size=8g",
                    "-e HOME=/cache/triton/home",
                    "-e TRITON_CACHE_DIR=/cache/triton/triton-cache",
                    "-e SLOTSTREAM_TUNING_DEVICE=gfx1151", "-e SLOTIO_BACKEND=hip",
                    "-w /work", "-e PYTHONPATH=/work", "-e PYTHONDONTWRITEBYTECODE=1",
                    "-e SLOTSTREAM_QWEN4_PROFILE",
                    "echo 1000 > /proc/self/oom_score_adj",
                    "/opt/venv/bin/python tools/amd/serve_qwen4.py serve",
                    "--state-dir /cache/triton", "--bind-host 127.0.0.1",
                    "podman stop -t 150")
    for flag in wrapper_only:
        assert flag in wrapper, flag
        assert flag not in unit, flag
    for unit_only in ("OOMScoreAdjust=1000", "KillMode=control-group",
                      "TimeoutStopSec=180", "Restart=no"):
        assert unit_only in unit
    assert "qwen4_front_service.sh start --wait --profile ${SLOTSTREAM_QWEN4_PROFILE}" \
        in unit
    assert "--image ${IMAGE}" in unit
    assert "${TREE} ${MODELS_DIR} ${QWEN4_ARTIFACT} ${STATE_DIR}" in unit
    assert "qwen4_front_service.sh stop ${STATE_DIR}" in unit
    for entry in ("SLOTSTREAM_QWEN4_PORT", "SLOTSTREAM_EXTRA_BIND", "SLOTSTREAM_API_KEY"):
        assert entry in wrapper and entry in unit

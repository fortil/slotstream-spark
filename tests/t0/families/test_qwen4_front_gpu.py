"""The GPU battery of the resident Qwen4 HTTP front (HIP or CUDA only, never on the Mac).

The real front object (`Qwen4Front` plus `FrontHTTPServer` on loopback port 0) is served
by a real `Qwen4Engine` over `TorchBackend` on the tiny fixture artifact, in both serving
profiles: the health payload reports the profile pins and a live GTT reading, chat works
streaming and folded, the certified tool-call boundary still refuses non-high efforts,
the single slot answers 429 busy, and the engine release returns the device memory.
"""
import gc
import json
import os
import sys
import threading
from pathlib import Path

import pytest

pytestmark = pytest.mark.cuda
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_gate_common as gqc  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime import qwen4_serving as sv  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine  # noqa: E402
from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.server import qwen4_front as front_mod  # noqa: E402
import serve_qwen4  # noqa: E402
from synth_qwen4_model import (MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact,  # noqa: E402
                               tiny_model_spec)

import http.client  # noqa: E402

SPEC = tiny_model_spec()
MEMINFO = "/proc/meminfo"


@pytest.fixture(scope="module", autouse=True)
def _neighbor_guard():
    """The explicit neighbor check and the guard preflight, before anything touches the device."""
    if smoke.torch_refusals(os.environ):
        pytest.skip("; ".join(smoke.torch_refusals(os.environ)))
    gqc.neighbor_preflight(rt.DRM_ROOT)
    rt.NeighborGuard(MEMINFO, floor=pack_qwen4.DM12_FLOOR_BYTES, budget=4 << 30,
                     drm_root=rt.DRM_ROOT).preflight()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


class _TinyTokenizer:
    """The TokenizerProtocol over the tiny vocab: text folds into ids below 93 so the
    96-row embedding stays in range, and decode answers a constant word (the tiny
    weights are not a language model; only the wire contract is under test)."""

    def tokenize_segment(self, text, *, allow_special=False):
        return [ord(ch) % 93 or 1 for ch in text] or [1]

    def decode(self, token_ids, **kwargs):
        return "ok"


class _TinyEncoder:
    """The encoder surface the front uses, pinning every prompt to the tiny fixture's
    `MODEL_PROMPT` ids so prefill and decode stay inside the 96-token vocab."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, messages, tools=None, add_generation_prompt=False,
               enable_thinking=None, reasoning_effort=None):
        return []

    def to_tokens(self, segments):
        return list(MODEL_PROMPT)


class _GpuStack:
    def __init__(self, art, tmp_path, profile):
        self.loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES,
                                  allow_buffered=True)
        cfg = sv.serving_config(SPEC, profile=profile, bind_host="127.0.0.1")
        self.cfg = cfg
        self.engine = Qwen4Engine(TorchBackend("cuda"), self.loader,
                                  pool_records=cfg.pool_records,
                                  group_experts=cfg.group_experts, block_m=cfg.block_m)
        adapter = serve_qwen4.TorchAdapter(self.engine, meminfo_path=MEMINFO,
                                           drm_root=rt.DRM_ROOT)
        logs = tmp_path / "logs"
        logs.mkdir(exist_ok=True)
        self.front = front_mod.Qwen4Front(profile=profile, cfg=cfg,
                                          tokenizer=_TinyTokenizer(),
                                          encoder_cls=_TinyEncoder, adapter=adapter,
                                          queue_max=0,
                                          requests_log=str(logs / "requests.jsonl"),
                                          meminfo_path=MEMINFO, max_output_tokens=64)
        self.front.attach(adapter)
        self.server = front_mod.FrontHTTPServer(("127.0.0.1", 0), self.front)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    @property
    def port(self):
        return self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        adapter = self.front.adapter
        adapter.release()
        self.loader.close()


def _request(port, method, path, body=None, headers=None, timeout=60.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = None
        hdrs = dict(headers or {})
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        return resp, resp.read()
    finally:
        conn.close()


def chat_body(model_id, **over):
    body = {"model": model_id,
            "messages": [{"role": "user", "content": "Reply with one short word."}],
            "max_tokens": 8}
    body.update(over)
    return body


@pytest.mark.parametrize("profile", ["streamed", "full"])
def test_real_front_serves_chat_in_both_profiles(art, tmp_path, profile):
    stack = _GpuStack(art, tmp_path, profile)
    try:
        resp, data = _request(stack.port, "GET", "/health")
        payload = json.loads(data.decode("utf-8"))
        assert resp.status == 200 and payload["status"] == "ready"
        assert payload["profile"] == profile
        assert payload["pool_records"] == stack.cfg.pool_records
        assert payload["window"] == stack.cfg.window
        assert payload["toolcall_effort"] == stack.cfg.toolcall_effort
        assert payload["gtt_used_mib"] > 0 and payload["vm_rss_mib"] > 0
        resp, data = _request(stack.port, "GET", "/v1/models")
        model = json.loads(data.decode("utf-8"))["data"][0]
        assert model["serving_profile"] == profile
        resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                              chat_body(front_mod.MODEL_ID))
        payload = json.loads(data.decode("utf-8"))
        assert resp.status == 200
        choice = payload["choices"][0]
        assert choice["finish_reason"] in ("stop", "length")
        assert isinstance(choice["message"]["content"], str)
        assert payload["usage"]["completion_tokens"] > 0
        resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                              chat_body(front_mod.MODEL_ID, stream=True))
        raw = data.decode("utf-8")
        events = [json.loads(line[6:]) for line in raw.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert resp.status == 200 and raw.endswith("data: [DONE]\n\n")
        assert events[0]["choices"][0]["delta"].get("role") == "assistant"
        assert events[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    finally:
        stack.close()


def test_certified_boundary_holds_on_gpu(art, tmp_path):
    stack = _GpuStack(art, tmp_path, "streamed")
    try:
        tools = [{"type": "function",
                  "function": {"name": "echo", "description": "echo the input",
                               "parameters": {"type": "object", "properties": {},
                                              "required": []}}}]
        resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                              chat_body(front_mod.MODEL_ID, tools=tools,
                                        reasoning_effort="low"))
        payload = json.loads(data.decode("utf-8"))
        assert resp.status == 400
        assert payload["error"]["code"] == "uncertified_toolcall_effort"
        resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                              chat_body(front_mod.MODEL_ID, tools=tools,
                                        reasoning_effort="high"))
        assert resp.status == 200
        resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                              chat_body(front_mod.MODEL_ID, temperature=0.5))
        assert resp.status == 400
    finally:
        stack.close()


def test_busy_429_on_gpu(art, tmp_path):
    stack = _GpuStack(art, tmp_path, "streamed")
    try:
        ticket = stack.front.gate.enter()
        try:
            resp, data = _request(stack.port, "POST", "/v1/chat/completions",
                                  chat_body(front_mod.MODEL_ID))
            payload = json.loads(data.decode("utf-8"))
            assert resp.status == 429 and payload["error"]["code"] == "busy"
        finally:
            stack.front.gate.leave()
        resp, _ = _request(stack.port, "POST", "/v1/chat/completions",
                           chat_body(front_mod.MODEL_ID))
        assert resp.status == 200
    finally:
        stack.close()


def test_engine_release_returns_the_device_memory(art, tmp_path):
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_reserved()
    stack = _GpuStack(art, tmp_path, "streamed")
    try:
        resp, _ = _request(stack.port, "POST", "/v1/chat/completions",
                           chat_body(front_mod.MODEL_ID))
        assert resp.status == 200
        during = torch.cuda.memory_reserved()
        assert during > baseline
    finally:
        stack.close()
    gc.collect()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved()
    assert after <= baseline + (1 << 20)

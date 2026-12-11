"""The resident HTTP front of the Qwen4 serving process.

One stdlib `ThreadingHTTPServer` on loopback (plus one optional extra bind guarded by a
bearer key) in front of a single `Qwen4Engine` instance. The front owns the whole request
side: wire limits, the certified-configuration boundary (tools only at effort `high`,
greedy-only sampling, no prefill-style scoring, context length), the single-slot gate with
its optional bounded FIFO queue, prompt rendering over the vendored encoder, think and
tool-call splitting with incremental detokenization, SSE framing with 15 s keepalives,
health, metrics, sanitized JSONL request logging, and the shutdown coordination.

The numeric engine side stays behind a small adapter object (see `tools/amd/serve_qwen4.py`):
`reset`, `forward`, `decode_step`, `argmax`, `decode`, `mem_available`, `pool_counters`,
`telemetry`, `close`. The front never imports torch and never touches the decode numerics.
"""
import collections
import hashlib
import hmac
import importlib.util
import json
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from slotstream_spark.model.families import pack_qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
from slotstream_spark.runtime import qwen4_serving
from slotstream_spark.runtime.qwen4_serving import ServingConfig
from slotstream_spark.server.detok import IncrementalDecoder, decode_once
from slotstream_spark.server.output import OutputAccumulator
from slotstream_spark.server.think import ThinkSplitter
from slotstream_spark.server.tool_calls import Text, ToolCallSplitter, ToolDefinition

MODEL_ID = "qwen4-35b-a3b"
DEFAULT_PORT = 18436
ROOT_TEXT = "slotstream-spark qwen4 front is running"
MAX_BODY_BYTES = 32 << 20
MAX_DRAIN_BYTES = 256 << 20
DRAIN_TOTAL_S = 10.0
LIMIT_CONCURRENCY = 32
BACKLOG = 16
KEEPALIVE_S = 15.0
DEFAULT_MAX_OUTPUT_TOKENS = 4096
RETRY_BUSY_S = 5
RETRY_STATE_S = 10
SSE_HEADERS = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
               "Connection": "close"}
DONE = "data: [DONE]\n\n"
PING = ": ping\n\n"
# The one declared extra bind of docs/server-api.md; never a wildcard address.
EXTRA_BIND_WILDCARDS = ("", "0.0.0.0", "::", "*")
LOOPBACK_ORIGINS = frozenset({"127.0.0.1", "::1", "localhost"})
# Text only: a content part carrying any of these is refused before tokenizing.
VISION_PART_NAMES = frozenset({"image", "image_url", "video", "video_url",
                               "audio", "audio_url"})
_TOOLCALL_RECORD = "db/records/decisions/familias-qwen4-toolcall-acceptance.md"
ENCODER_RELPATH = Path("third_party") / "qwen4-35b-a3b-metadata" / "encoding_qwen4.py"
ENCODER_SUMS = Path("third_party") / "qwen4-35b-a3b-metadata" / "SHA256SUMS.vendored"
# The Anthropic error type of every status the front can answer with.
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error",
                         403: "permission_error", 404: "not_found_error",
                         413: "request_too_large", 429: "rate_limit_error",
                         503: "overloaded_error"}


class FrontError(Exception):
    """A refusal with its wire shape: HTTP status, error type, code, message, Retry-After."""

    def __init__(self, status, message, code="invalid_request_error",
                 type_="invalid_request_error", retry_after=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.type = type_
        self.retry_after = retry_after


def _invalid(message, code="invalid_request_error"):
    return FrontError(400, message, code=code)


def error_payload(path, status, message, code, type_="invalid_request_error"):
    """The refusal in the shape of the route's dialect, so an SDK can parse it."""
    if path.startswith("/v1/messages"):
        return {"type": "error",
                "error": {"type": ANTHROPIC_ERROR_TYPES.get(int(status), "api_error"),
                          "message": message}}
    if path.startswith("/api/"):
        return {"error": message}
    return {"error": {"message": message, "type": type_, "code": code}}


# --- the vendored encoder -----------------------------------------------------------------
def load_chat_encoder(repo_root=None):
    """Import the vendored `Qwen4ChatEncoder` by path, byte-compiled nowhere, after its
    SHA256 matches `SHA256SUMS.vendored`. -> the class, not an instance."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    source = root / ENCODER_RELPATH
    sums = root / ENCODER_SUMS
    data = source.read_bytes()
    want = None
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name.strip() == ENCODER_RELPATH.name:
            want = digest.strip()
            break
    if want is None:
        raise ValueError(f"{ENCODER_SUMS} has no entry for {ENCODER_RELPATH.name}")
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{source.name}: sha256 {got} differs from the pinned {want}")
    old_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("qwen4_front_encoding", source)
        module = importlib.util.module_from_spec(spec)
        # dataclasses resolves its own annotations through sys.modules; the module must be
        # registered before exec and leaves no name behind.
        sys.modules["qwen4_front_encoding"] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop("qwen4_front_encoding", None)
    finally:
        sys.dont_write_bytecode = old_dont_write
    return module.Qwen4ChatEncoder


# --- the front-owned block planner ---------------------------------------------------------
def plan_blocks(n, sub):
    """Block lengths of at most `sub` that sum to `n` and never hold a block of length 1
    unless `n == 1`: a one-token block at a positive position would take the decode path of
    `Qwen4Engine._block`. The exact semantics of `tools/amd/qwen4_gate_common.plan_blocks`."""
    if n < 1 or sub < 3:
        raise ValueError(f"plan_blocks needs n >= 1 and sub >= 3, got n={n!r} sub={sub!r}")
    blocks = [sub] * (n // sub) + ([n % sub] if n % sub else [])
    if len(blocks) > 1 and blocks[-1] == 1:
        blocks[-2] -= 1
        blocks[-1] = 2
    return blocks


# --- request parsing -----------------------------------------------------------------------
class AutoToolChoice:
    """The only tool_choice the boundary accepts: omitted or `"auto"`. `OutputAccumulator`
    reads `kind` and `is_named_tool`; both mean no constraint."""

    kind = "auto"
    label = "auto"
    is_named_tool = False
    name = None


class ChatRequest:
    """The validated request, ready for the gate: no field here is unnormalized."""

    def __init__(self):
        self.model = MODEL_ID
        self.messages = []
        self.tools_openai = []
        self.tool_definitions = []
        self.stream = False
        self.want_usage = False
        self.include_reasoning = True
        self.reasoning_effort = None      # as the client sent it
        self.enable_thinking = None       # as the client sent it (`think` folded in)
        self.effort = "high"              # effective, via THINKING_MAPPING
        self.stop = []
        self.max_tokens = None
        self.rid = "chatcmpl-" + uuid.uuid4().hex[:12]
        self.created = int(time.time())


def _as_int_list(items):
    return [int(i) for i in items]


def _reject_constant(name):
    """`json.loads` calls this for the non-standard literals NaN, Infinity, -Infinity:
    the boundary refuses them instead of letting a NaN sampling value compare false
    against every bound."""
    raise ValueError(f"non-standard JSON constant {name}")


def _reject_vision(messages):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            names = set(part) | ({part.get("type")} if isinstance(part.get("type"), str) else set())
            if names & VISION_PART_NAMES:
                raise _invalid("this server was started with --vision off; images are not accepted",
                               code="invalid_image")


def _parse_tools(raw):
    if not isinstance(raw, list):
        raise _invalid("tools must be a list of function tool objects")
    out = []
    for tool in raw:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise _invalid("every tool must be {\"type\": \"function\", \"function\": {...}}")
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) \
                or not function["name"]:
            raise _invalid("every tool function needs a non-empty name")
        parameters = function.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise _invalid(f"tool {function['name']!r} parameters must be an object")
        description = function.get("description")
        if description is not None and not isinstance(description, str):
            raise _invalid(f"tool {function['name']!r} description must be a string")
        out.append(ToolDefinition(function["name"], description or "",
                                  parameters if parameters is not None
                                  else {"type": "object", "properties": {}}))
    return out


def _sampling_refusals(body):
    """The greedy-only boundary: every accepted default and every refusal with its code."""
    def number(key):
        value = body.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _invalid(f"{key} must be a number")
        return float(value)

    temperature = number("temperature")
    if temperature is not None and temperature < 0:
        raise _invalid("temperature must be 0 or omitted")
    if temperature is not None and temperature > 0:
        raise _invalid("temperature must be 0 or omitted: the certified engine path is "
                       "greedy argmax decoding", code="unsupported_sampling")
    top_p = number("top_p")
    if top_p is not None and top_p > 1.0:
        raise _invalid("top_p must be in (0, 1]")
    if top_p is not None and top_p < 1.0:
        raise _invalid("top_p must be 1.0 or omitted: the engine samples nothing",
                       code="unsupported_sampling")
    top_k = body.get("top_k")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise _invalid("top_k must be an integer")
        if top_k != 1:
            raise _invalid("top_k must be 1 or omitted: the engine samples nothing",
                           code="unsupported_sampling")
    for key in ("min_p", "presence_penalty", "frequency_penalty"):
        value = number(key)
        if value not in (None, 0.0):
            raise _invalid(f"{key} must be 0 or omitted: the engine samples nothing",
                           code="unsupported_sampling")
    n = body.get("n")
    if n is not None and n != 1:
        raise _invalid("n must be 1 or omitted: one choice per request",
                       code="unsupported_sampling")
    if body.get("logprobs"):
        raise _invalid("logprobs is not supported: the engine does not score alternatives",
                       code="unsupported_sampling")
    if body.get("top_logprobs") is not None:
        raise _invalid("top_logprobs is not supported", code="unsupported_sampling")
    if body.get("logit_bias") is not None:
        raise _invalid("logit_bias is not supported over a greedy argmax path")
    if body.get("echo"):
        raise _invalid("echo is not supported", code="unsupported_sampling")
    if body.get("store"):
        raise _invalid("store is not supported: the server stores no responses")
    tier = body.get("service_tier")
    if tier is not None and tier != "auto":
        raise _invalid("service_tier must be \"auto\" or omitted")
    fmt = body.get("response_format")
    if fmt is not None:
        if not isinstance(fmt, dict) or fmt.get("type") != "text":
            raise _invalid("response_format must be {\"type\": \"text\"} or omitted: no "
                           "constrained decoding is certified")
    if body.get("parallel_tool_calls") is not None:
        raise _invalid("parallel_tool_calls is not accepted: only the default is certified")
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise _invalid("seed must be an integer")
    user = body.get("user")
    if user is not None and not isinstance(user, str):
        raise _invalid("user must be a string")
    include_reasoning = body.get("include_reasoning")
    if include_reasoning is not None and not isinstance(include_reasoning, bool):
        raise _invalid("include_reasoning must be a boolean")


def parse_chat_request(front, raw):
    """Validate one `/v1/chat/completions` body against the certified boundary. The
    reasoning effort is resolved through `THINKING_MAPPING` and the tool-calling pin is
    enforced before anything is tokenized or the gate is taken."""
    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError):
        raise _invalid("request body is not valid JSON")
    if not isinstance(body, dict):
        raise _invalid("request body must be a JSON object")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _invalid("model is required")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages \
            or not all(isinstance(m, dict) for m in messages):
        raise _invalid("messages must be a non-empty list of message objects")

    stream = body.get("stream")
    if stream is not None and not isinstance(stream, bool):
        raise _invalid("stream must be a boolean")

    options = body.get("stream_options")
    want_usage = False
    if options is not None:
        if not isinstance(options, dict):
            raise _invalid("stream_options must be an object")
        include_usage = options.get("include_usage")
        if include_usage is not None:
            if not isinstance(include_usage, bool):
                raise _invalid("stream_options.include_usage must be a boolean")
            want_usage = include_usage

    tools = body.get("tools")
    tool_definitions = _parse_tools(tools) if tools is not None else []

    choice = body.get("tool_choice")
    if choice is not None and choice != "auto":
        raise _invalid("tool_choice must be \"auto\" or omitted: a named tool_choice is "
                       "not certified over the greedy path")
    if choice is not None and not tool_definitions:
        raise _invalid("tool_choice needs tools")

    _sampling_refusals(body)
    _reject_vision(messages)

    enable = body.get("enable_thinking")
    think_alias = body.get("think")
    if think_alias is not None:
        if enable is not None and think_alias != enable:
            raise _invalid("think and enable_thinking disagree")
        enable = think_alias
    if enable is not None and not isinstance(enable, bool):
        raise _invalid("enable_thinking must be a boolean")
    effort = body.get("reasoning_effort")
    if effort is not None and (not isinstance(effort, str)
                               or effort not in front.encoder_cls.SUPPORTED_REASONING_EFFORTS):
        raise _invalid(f"reasoning_effort must be one of "
                       f"{list(front.encoder_cls.SUPPORTED_REASONING_EFFORTS)} or omitted")
    effective = front.encoder_cls.THINKING_MAPPING.get((enable, effort))
    if effective is None:
        raise _invalid(f"conflicting thinking settings: enable_thinking={enable!r} "
                       f"reasoning_effort={effort!r}")

    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None and (not isinstance(stop, list)
                             or not all(isinstance(s, str) for s in stop)):
        raise _invalid("stop must be a string or a list of strings")
    stop = [s for s in (stop or []) if s]

    try:
        ServingConfig.validate_toolcall_effort(has_tools=bool(tool_definitions),
                                               reasoning_effort=effective)
    except ValueError as e:
        raise FrontError(400, f"{e} Tool-calling is certified at effort high only; see "
                              f"{_TOOLCALL_RECORD}.",
                         code="uncertified_toolcall_effort")

    req = ChatRequest()
    req.model = model
    req.messages = messages
    req.tools_openai = tools or []
    req.tool_definitions = tool_definitions
    req.stream = bool(stream)
    req.want_usage = want_usage and req.stream
    req.include_reasoning = body.get("include_reasoning", True)
    req.reasoning_effort = effort
    req.enable_thinking = enable
    req.effort = effective
    req.stop = stop
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens"))
    other = body.get("max_completion_tokens") if "max_tokens" in body else body.get("max_tokens")
    if max_tokens is not None and other is not None and other != max_tokens:
        raise _invalid("max_tokens and max_completion_tokens disagree")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise _invalid("max_tokens must be a positive integer")
    req.max_tokens = max_tokens
    return req


# --- the single-slot gate ------------------------------------------------------------------
class GenerationGate:
    """One generation slot plus an optional bounded FIFO waiter queue.

    `enter` returns a ticket immediately when the slot is free; with `queue_max > 0` a
    caller waits in FIFO order and leaves the queue at once when its `cancel` event fires
    (a disconnected client, polled with a bounded condition wait). Overflow and
    `queue_max == 0` collisions return None, which the handler turns into 429 `busy`,
    never 503; the same None after `drain()` means the front is refusing.

    `on_grant` fires under the gate lock on every grant path — the fast path and the
    queue handoff in `leave`. The front uses it to register the promoted waiter's cancel
    before the leaver unregisters, so the active-generation count never reaches zero
    across a handoff and a shutdown watching that count cannot release the engine under
    a live waiter."""

    def __init__(self, queue_max=0, on_grant=None):
        self.queue_max = max(0, int(queue_max))
        self._cv = threading.Condition()
        self._busy = False
        self._waiters = collections.deque()
        self._next_ticket = 0
        self._granted = None
        self._on_grant = on_grant
        self._refusing = False

    def _grant_fast(self, cancel):
        """Caller holds the cv: take the free slot and hand the cancel to the owner."""
        self._busy = True
        if self._on_grant is not None and cancel is not None:
            self._on_grant(cancel)

    def _drop_waiter(self, ticket):
        """Caller holds the cv: remove one waiter and any grant it never took."""
        for waiter in list(self._waiters):
            if waiter[0] == ticket:
                self._waiters.remove(waiter)
        if self._granted == ticket:
            self._granted = None
        self._cv.notify_all()

    def enter(self, cancel=None):
        """-> a ticket (an int, 0 for the fast path) when the slot is held, or None on
        overflow, cancel or a front that stopped admitting."""
        with self._cv:
            if self._refusing:
                return None
            if not self._busy and self._granted is None and not self._waiters:
                self._grant_fast(cancel)
                return 0
            if self.queue_max <= 0 or len(self._waiters) >= self.queue_max:
                return None
            ticket = self._next_ticket = self._next_ticket + 1
            self._waiters.append((ticket, cancel))
            while True:
                # the granted check runs before the cancel check: a waiter promoted by
                # leave() whose cancel fired in the window must still claim and reach
                # _generate's try/finally, which refuses it, releases the slot and
                # unregisters it. Returning None here would leak the grant forever.
                if self._granted == ticket:
                    self._granted = None
                    self._busy = True
                    return ticket   # already registered by the granting leave()
                if cancel is not None and cancel.is_set():
                    self._drop_waiter(ticket)   # the client left the queue
                    return None
                if not any(w[0] == ticket for w in self._waiters):
                    return None   # dropped by cancel() or drain()
                self._cv.wait(0.25)   # bounded: a set cancel is polled, not only notified

    def enter_fast(self, cancel=None):
        """Take a free slot without queueing; a ticket when held, None when busy. A
        grant in flight (a waiter promoted by `leave` that has not claimed it yet)
        owns the slot: the fast path stays closed until that waiter claims."""
        with self._cv:
            if self._refusing or self._busy or self._waiters \
                    or self._granted is not None:
                return None
            self._grant_fast(cancel)
            return 0

    def leave(self):
        """Release the slot and grant the next waiter, if any. The handoff registers the
        promoted waiter under this lock, before the leaver unregisters itself. The slot
        stays busy across the handoff: the granted waiter owns it from this moment, so
        a request arriving in the window before the waiter re-acquires this lock can
        only queue or take the busy refusal, never a second concurrent slot. A waiter
        whose cancel already fired is skipped instead of granted: it was never
        registered and must never own the slot."""
        with self._cv:
            while self._waiters and not self._refusing:
                ticket, cancel = self._waiters.popleft()
                if cancel is not None and cancel.is_set():
                    self._cv.notify_all()   # wake the skipped waiter so it exits
                    continue
                self._busy = True   # held across the handoff; the granted waiter releases it
                self._granted = ticket
                if self._on_grant is not None and cancel is not None:
                    self._on_grant(cancel)
                self._cv.notify_all()
                return
            self._busy = False

    def cancel(self, ticket):
        """Drop one waiter (its client disconnected)."""
        with self._cv:
            self._drop_waiter(ticket)

    def drain(self):
        """Stop admitting and wake every queued waiter: each returns None and is refused
        with the front's state instead of ever reaching the engine. `_granted` stays: a
        waiter already promoted by `leave` keeps its handoff and exits through
        `_generate`'s try/finally, which refuses it, releases the slot and unregisters
        it. Clearing the grant here would strand that waiter outside its cleanup and
        leak the active generation. One-way; the serving process exits after the stop
        or cut that calls it."""
        with self._cv:
            self._refusing = True
            self._waiters.clear()
            self._cv.notify_all()

    @property
    def busy(self):
        return self._busy

    @property
    def waiting(self):
        return len(self._waiters)


# --- the front object ----------------------------------------------------------------------
class Qwen4Front:
    """Shared state of the serving process: the boundary configuration, the gate, the
    adapter, the metrics counters and the sanitized request log."""

    def __init__(self, *, profile, cfg, tokenizer=None, encoder_cls=None, adapter=None,
                 queue_max=0, requests_log=None, meminfo_path="/proc/meminfo",
                 max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS, keepalive_s=KEEPALIVE_S,
                 stop_grace_s=150.0, api_key=None):
        self.profile = profile
        self.cfg = cfg
        self.adapter = adapter
        self.gate = GenerationGate(queue_max, on_grant=self.register_cancel)
        self.tokenizer = tokenizer if tokenizer is not None else Qwen4Tokenizer.vendored()
        self.encoder_cls = encoder_cls if encoder_cls is not None else load_chat_encoder()
        self.encoder = self.encoder_cls(self.tokenizer)
        self.max_output_tokens = max_output_tokens
        self.keepalive_s = keepalive_s
        self.stop_grace_s = stop_grace_s
        self.api_key = api_key or ""
        self.meminfo_path = meminfo_path
        self.started = time.time()
        self._log_lock = threading.Lock()
        self._log_path = Path(requests_log) if requests_log else None
        self._counters = collections.Counter()
        self._counter_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._conns = 0
        self._conns_lock = threading.Lock()
        self._active = 0
        self._active_lock = threading.Lock()
        self._cancels = set()
        self._stop_requested = False

    # --- lifecycle -------------------------------------------------------------------------
    @property
    def state(self):
        with self._state_lock:
            return self._state

    def _set_state(self, value):
        with self._state_lock:
            self._state = value

    _state = "loading"

    def attach(self, adapter):
        """The engine is loaded: accept generation requests. A stop or a cut that landed
        while the load was still running wins: the front stays down and the caller keeps
        the adapter. -> True when the front went ready, False otherwise. The stop check
        and the state flip share the lock with `begin_stop`/`cut`, so the two can never
        interleave into a ready front over a stop."""
        with self._state_lock:
            if self._stop_requested:
                return False
            self.adapter = adapter
            self._state = "ready"
            return True

    def begin_stop(self):
        """SIGTERM/SIGINT: refuse new generations, wake every queued waiter into a 429
        refusal, and cancel the active one at its next decode step (bounded drain happens
        in `finish_stop`). The flag and the state flip land under one lock: a concurrent
        `attach` can never overwrite the stop with ready."""
        with self._state_lock:
            self._stop_requested = True
            self._state = "stopping"
        self.gate.drain()
        self._cancel_active()

    def cut(self):
        """The guard fired mid-flight: switch to `cut`, drain the queue the same way, and
        stop serving; the process exits."""
        with self._state_lock:
            self._stop_requested = True
            self._state = "cut"
        self.gate.drain()
        self._cancel_active()

    def _cancel_active(self):
        with self._active_lock:
            for cancel in list(self._cancels):
                cancel.set()

    def register_cancel(self, cancel):
        with self._active_lock:
            self._cancels.add(cancel)
            self._active += 1

    def unregister_cancel(self, cancel):
        with self._active_lock:
            self._cancels.discard(cancel)
            self._active -= 1

    @property
    def active_generations(self):
        with self._active_lock:
            return self._active

    def finish_stop(self, shutdown_servers):
        """Wait for the bounded drain, then shut the listener sockets down. Callable from
        any thread; `shutdown_servers` must never block on the serve_forever thread."""
        deadline = time.monotonic() + self.stop_grace_s
        while self.active_generations > 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        for shutdown in shutdown_servers:
            thread = threading.Thread(target=shutdown, daemon=True)
            thread.start()
            thread.join(5.0)

    # --- prompt and admission --------------------------------------------------------------
    def encode_prompt(self, req):
        """Render and tokenize the conversation; encoder refusals are client errors."""
        segments = self.encoder.encode(req.messages, req.tools_openai or None,
                                       add_generation_prompt=True,
                                       enable_thinking=req.enable_thinking,
                                       reasoning_effort=req.reasoning_effort)
        return self.encoder.to_tokens(segments)

    def resolve_max_tokens(self, req, prompt_tokens):
        limit = self.cfg.window - prompt_tokens
        if req.max_tokens is None:
            return min(self.max_output_tokens, limit)
        if req.max_tokens > limit:
            raise FrontError(400, f"max_tokens {req.max_tokens} exceeds the room left in the "
                                  f"{self.cfg.window} token serving window after "
                                  f"{prompt_tokens} prompt tokens",
                             code="context_length_exceeded")
        return req.max_tokens

    def request_floor_bytes(self):
        """The live admission floor: the DM12 floor plus the request transient allowance
        (the same frozen terms as `serving_own_device_mib`)."""
        return pack_qwen4.DM12_FLOOR_BYTES + qwen4_serving.serving_request_transient_bytes(
            QWEN4, self.cfg.prefill_chunk)

    def admit_memory(self):
        """429 before the engine is touched when live MemAvailable is under the floor."""
        try:
            available = self.adapter.mem_available()
        except pack_qwen4.PackRefused:
            available = -1
        if available < self.request_floor_bytes():
            raise FrontError(429, "MemAvailable is under the floor this request needs; "
                                  "retry when the host frees memory",
                             code="memory_pressure", retry_after=RETRY_STATE_S)

    # --- health, metrics, logging ----------------------------------------------------------
    def health_payload(self):
        state = self.state
        if state != "ready":
            return {"status": state, "profile": self.profile, "model": MODEL_ID}
        snap = self.adapter.telemetry()
        return {"status": "ready", "profile": self.profile, "model": MODEL_ID,
                "pool_records": self.cfg.pool_records, "window": self.cfg.window,
                "toolcall_effort": self.cfg.toolcall_effort,
                "vm_rss_mib": snap.get("vm_rss_mib", 0),
                "device_reserved_mib": snap.get("device_reserved_mib", 0),
                "mem_avail_mib": snap.get("mem_avail_mib", 0),
                "gtt_used_mib": snap.get("gtt_used_mib", 0)}

    def models_payload(self):
        return {"object": "list",
                "data": [{"id": MODEL_ID, "object": "model",
                          "created": int(self.started), "owned_by": "slotstream-spark",
                          "context_window": self.cfg.window,
                          "max_output_tokens": self.max_output_tokens,
                          "serving_profile": self.profile}]}

    def count(self, route, status):
        with self._counter_lock:
            self._counters[(route, int(status))] += 1

    def metrics_text(self):
        adapter = self.adapter
        snap = {}
        if adapter is not None and self.state == "ready":
            try:
                snap = adapter.telemetry()
            except Exception:  # noqa: BLE001 - a mid-release adapter never fails /metrics
                snap = {}
        lines = ["# HELP slotstream_qwen4_requests_total requests by route and status.",
                 "# TYPE slotstream_qwen4_requests_total counter"]
        with self._counter_lock:
            counter_items = sorted(self._counters.items())
        for (route, status), value in counter_items:
            lines.append(f'slotstream_qwen4_requests_total{{route="{route}",'
                         f'status="{status}"}} {value}')
        lines += ["# TYPE slotstream_qwen4_busy gauge",
                  f"slotstream_qwen4_busy {1 if self.gate.busy else 0}",
                  "# TYPE slotstream_qwen4_queue_depth gauge",
                  f"slotstream_qwen4_queue_depth {self.gate.waiting}",
                  "# TYPE slotstream_qwen4_queue_max gauge",
                  f"slotstream_qwen4_queue_max {self.gate.queue_max}",
                  "# TYPE slotstream_qwen4_state gauge",
                  f'slotstream_qwen4_state{{state="{self.state}"}} 1']
        for name, label in (("pool_hits_total", "hits"), ("pool_misses_total", "misses"),
                            ("pool_evictions_total", "evictions"),
                            ("pool_record_reads_total", "record_reads")):
            lines.append(f"# TYPE slotstream_qwen4_{name} counter")
            value = 0
            adapter = self.adapter
            if adapter is not None:
                try:
                    value = adapter.pool_counters().get(label, 0)
                except Exception:  # noqa: BLE001 - the engine may be releasing
                    value = 0
            lines.append(f"slotstream_qwen4_{name} {value}")
        for key in ("mem_avail_mib", "gtt_used_mib", "vm_rss_mib", "device_reserved_mib"):
            lines.append(f"# TYPE slotstream_qwen4_{key} gauge")
            lines.append(f"slotstream_qwen4_{key} {snap.get(key, 0)}")
        return "\n".join(lines) + "\n"

    def log_request(self, record):
        """One sanitized JSONL line per completed or refused generation request. Prompts,
        replies, tool arguments, keys, host names and local paths never enter the log."""
        if self._log_path is None:
            return
        line = json.dumps(record, ensure_ascii=True, default=str)
        with self._log_lock:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# --- streaming helpers ---------------------------------------------------------------------
class SSEWriter:
    """The response body of one streaming request, shared with its keepalive emitter."""

    def __init__(self, handler):
        self._handler = handler
        self._lock = threading.Lock()
        self.last_write = time.monotonic()
        self.failed = False

    def raw(self, text):
        data = text.encode("utf-8")
        with self._lock:
            self._handler.wfile.write(data)
            self._handler.wfile.flush()
            self.last_write = time.monotonic()

    def event(self, payload):
        self.raw("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n")


def _peer_gone(sock):
    """True when the client closed its side (EOF readable), False when still connected."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


def _spawn_watchers(handler, writer, cancel, gate, ticket):
    """Keepalive emitter plus disconnect watcher for one request; both stop with `done`."""
    done = threading.Event()

    def ping_loop():
        while not done.wait(handler.server.front.keepalive_s):
            if cancel.is_set() or writer.failed:
                return
            if time.monotonic() - writer.last_write >= handler.server.front.keepalive_s:
                try:
                    writer.raw(PING)
                except OSError:
                    writer.failed = True
                    cancel.set()
                    if ticket:
                        gate.cancel(ticket)

    def watch_loop():
        sock = handler.connection
        while not done.wait(0.25):
            if _peer_gone(sock):
                writer.failed = True
                cancel.set()
                if ticket:
                    gate.cancel(ticket)
                return

    threads = [threading.Thread(target=ping_loop, daemon=True),
               threading.Thread(target=watch_loop, daemon=True)]
    for thread in threads:
        thread.start()
    return done, threads


def _spawn_disconnect_watcher(handler, cancel):
    """One daemon watcher that sets `cancel` as soon as the client side closes. Spawned
    before the gate is acquired: a queued waiter whose client leaves sets the event the
    gate polls, so it exits the queue without ever running encode, admission or prefill,
    and a stream=false request also gets its disconnect path (the SSE writer's watchers
    only exist once a stream is running). -> (done event, thread)."""
    done = threading.Event()
    sock = handler.connection

    def watch_loop():
        while not done.wait(0.25):
            if _peer_gone(sock):
                cancel.set()
                return

    thread = threading.Thread(target=watch_loop, daemon=True)
    thread.start()
    return done, thread


# --- the HTTP server and handler -----------------------------------------------------------
class FrontHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False   # handlers are daemons; server_close() never joins them, so
    allow_reuse_address = True   # a silent keep-alive client cannot stall the shutdown
    request_queue_size = BACKLOG

    def __init__(self, address, front, *, requires_key=False):
        self.front = front
        self.requires_key = requires_key
        super().__init__(address, FrontHandler)


class FrontHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "slotstream-qwen4-front"
    sys_version = ""

    # --- plumbing --------------------------------------------------------------------------
    def setup(self):
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        front = self.server.front
        with front._conns_lock:
            front._conns += 1
            self._counted = True
            self._over_cap = front._conns > LIMIT_CONCURRENCY

    def finish(self):
        front = self.server.front
        if getattr(self, "_counted", False):
            with front._conns_lock:
                front._conns -= 1
        super().finish()

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass  # request telemetry lives in requests.jsonl, not on stderr

    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        origin = self.headers.get("Origin")
        if origin is not None and self._loopback_origin():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status, text):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, error):
        headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
        self._send_json(error.status,
                        error_payload(self.path.split("?")[0], error.status, error.message,
                                      error.code, error.type),
                        headers)

    def _loopback_origin(self):
        origin = self.headers.get("Origin")
        if origin is None:
            return False
        host = origin.split("://")[-1].split("/")[0]
        # an Origin usually carries a port (http://localhost:5173); the trust
        # decision is about the host, so the port and the IPv6 brackets go.
        if host.startswith("[") and "]" in host:
            host = host[1:host.index("]")]
        elif ":" in host:
            host = host.rsplit(":", 1)[0]
        return host in LOOPBACK_ORIGINS

    def _authorized(self):
        server = self.server
        if not server.requires_key:
            return True
        header = self.headers.get("Authorization") or ""
        expected = "Bearer " + server.front.api_key
        return bool(server.front.api_key) and hmac.compare_digest(header, expected)

    # --- dispatch --------------------------------------------------------------------------
    def do_GET(self):
        self._guarded(self._get)

    def do_POST(self):
        self._guarded(self._post)

    def do_OPTIONS(self):
        self._guarded(self._options)

    def _guarded(self, method):
        front = self.server.front
        # HTTP/1.1 keeps this handler instance across the requests of one connection:
        # the finalized flag set by a served generation must reset per request, or a
        # later refusal on the same kept-alive socket is never counted or logged.
        self._generation_finalized = False
        try:
            if getattr(self, "_over_cap", False):
                raise FrontError(503, "the connection cap is full; retry later",
                                 code="insufficient_memory", retry_after=RETRY_STATE_S)
            if not self._authorized():
                raise FrontError(401, "a valid bearer key is required on this address",
                                 code="unauthorized")
            origin = self.headers.get("Origin")
            if origin is not None and not self._loopback_origin():
                raise FrontError(403, "origin not allowed", code="forbidden")
            method()
        except FrontError as error:
            try:
                self._send_error(error)
            except OSError:
                self.close_connection = True
            path = self.path.split("?")[0]
            finalized = getattr(self, "_generation_finalized", False)
            if not finalized:
                front.count(path, error.status)
            if self.command == "POST" and path == "/v1/chat/completions" \
                    and not finalized:
                self._log_refusal(error)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:  # noqa: BLE001 - one answer, then the connection dies
            try:
                self._send_json(500, error_payload(self.path.split("?")[0], 500,
                                                   "internal error", "internal_error"))
                front.count(self.path.split("?")[0], 500)
            except OSError:
                self.close_connection = True

    def _options(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         self.headers.get("Access-Control-Request-Headers", "content-type"))
        self.end_headers()

    # --- GET routes ------------------------------------------------------------------------
    def _get(self):
        front = self.server.front
        path = self.path.split("?")[0]
        if path == "/":
            return self._send_text(200, ROOT_TEXT + "\n")
        if path == "/health":
            payload = front.health_payload()
            if payload["status"] == "ready":
                self._send_json(200, payload)
            else:
                self._send_json(503, payload, {"Retry-After": str(RETRY_STATE_S)})
            return
        if path == "/metrics":
            return self._send_text(200, front.metrics_text())
        if path == "/v1/models":
            if front.state != "ready":
                raise FrontError(503, "the model is not ready", code=front.state,
                                 retry_after=RETRY_STATE_S)
            return self._send_json(200, front.models_payload())
        raise FrontError(404, f"unknown route {path}", code="not_found")

    # --- POST /v1/chat/completions ---------------------------------------------------------
    def _post(self):
        front = self.server.front
        path = self.path.split("?")[0]
        if path != "/v1/chat/completions":
            raise FrontError(404, f"unknown route {path}", code="not_found")
        if front.state != "ready":
            raise FrontError(429, f"the front is {front.state}", code=front.state,
                             retry_after=RETRY_STATE_S)
        req = parse_chat_request(front, self._read_body())
        self._generate(req)

    def _read_body(self):
        encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in encoding:
            raise FrontError(411, "chunked request bodies are not accepted; send "
                                  "Content-Length", code="length_required")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
            if length < 0:
                raise ValueError
        except ValueError:
            raise FrontError(400, "Content-Length is not a valid size")
        if length > MAX_BODY_BYTES:
            self._drain(length)
            raise FrontError(413, f"request body is larger than {MAX_BODY_BYTES >> 20} MiB",
                             code="request_too_large")
        data = self.rfile.read(length)
        if len(data) != length:
            raise FrontError(400, "request body ended early")
        return data

    def _drain(self, length):
        """Read and discard a refused body, bounded in bytes and time, so the client can
        read the 413. A body past the drain bound leaves bytes unread on the socket: the
        connection is closed instead of kept alive, so no poisoned pipelined request
        survives."""
        deadline = time.monotonic() + DRAIN_TOTAL_S
        remaining = min(length, MAX_DRAIN_BYTES)
        if length > MAX_DRAIN_BYTES:
            self.close_connection = True
        try:
            previous_timeout = self.connection.gettimeout()
        except OSError:
            previous_timeout = None
        try:
            while remaining > 0 and time.monotonic() < deadline:
                self.connection.settimeout(max(0.05, deadline - time.monotonic()))
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    self.close_connection = True
                    break
                remaining -= len(chunk)
            # the deadline expired with body bytes still unread: those bytes would
            # poison the next pipelined request, so the connection is not kept alive
            if remaining > 0:
                self.close_connection = True
        except OSError:
            self.close_connection = True
        finally:
            try:
                self.connection.settimeout(previous_timeout)
            except OSError:
                pass

    # --- logging ---------------------------------------------------------------------------
    def _log_record(self, status, finish_reason, req=None, prompt_tokens=None,
                    completion_tokens=None, error=None, elapsed=0.0):
        front = self.server.front
        pool = {"hits": 0, "misses": 0, "evictions": 0, "record_reads": 0}
        snap = {}
        if front.adapter is not None:
            try:
                pool = front.adapter.pool_counters()
                snap = front.adapter.telemetry()
            except Exception:  # noqa: BLE001 - the log line never fails the request
                pass
        return {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "request_id": req.rid if req else None,
                "route": "/v1/chat/completions",
                "status": int(status),
                "profile": front.profile,
                "reasoning_effort": req.effort if req else None,
                "has_tools": bool(req.tool_definitions) if req else False,
                "stream": bool(req.stream) if req else False,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason or error,
                "pool_hits": pool.get("hits", 0),
                "pool_misses": pool.get("misses", 0),
                "pool_evictions": pool.get("evictions", 0),
                "pool_record_reads": pool.get("record_reads", 0),
                "vm_rss_mib": snap.get("vm_rss_mib", 0),
                "device_reserved_mib": snap.get("device_reserved_mib", 0),
                "mem_avail_mib": snap.get("mem_avail_mib", 0),
                "gtt_used_mib": snap.get("gtt_used_mib", 0),
                "elapsed_s": round(elapsed, 3)}

    def _log_refusal(self, error):
        """One JSONL line for a POST refusal on the generation route that never reached
        `_generate`'s own log line (not ready, busy queue, bad body, refused drain).
        The plan's log discipline logs refused generation requests and omits only the
        GET /health and /v1/models polls."""
        self.server.front.log_request(
            self._log_record(error.status, None, error=error.code))

    # --- the generation --------------------------------------------------------------------
    def _generate(self, req):
        front = self.server.front
        gate = front.gate
        cancel = threading.Event()
        started = time.monotonic()
        # The disconnect watcher lives from before the queue until the response is done,
        # so a queued waiter leaves the queue at once and a stream=false client that
        # walks away also stops its generation.
        watch_done, watch_thread = _spawn_disconnect_watcher(self, cancel)
        ticket = gate.enter_fast(cancel)
        if ticket is None:
            ticket = gate.enter(cancel)
        if ticket is None:
            watch_done.set()
            watch_thread.join(1.0)
            if front.state != "ready":
                raise FrontError(429, f"the front is {front.state}", code=front.state,
                                 retry_after=RETRY_STATE_S)
            raise FrontError(429, "the single generation slot is held; retry after the "
                                  "backoff", code="busy", retry_after=RETRY_BUSY_S)
        status = 200
        finish_reason = None
        prompt_tokens = 0
        completion_tokens = 0
        error_code = None
        try:
            # Stop or cut may have landed while this request read its body or waited in
            # the queue: refuse here, with the slot held and the engine untouched. The
            # gate registered `cancel` under its lock on every grant path, so the
            # drain's cancellation reaches this request too. A granted handoff whose
            # cancel fired before its claim also lands here (the gate claims such a
            # grant unconditionally): it refuses before touching the engine and the
            # finally below still releases the slot and unregisters it.
            if front.state != "ready" or cancel.is_set():
                raise FrontError(429, f"the front is {front.state}", code=front.state,
                                 retry_after=RETRY_STATE_S)
            self._ticket = ticket
            try:
                ids = front.encode_prompt(req)
            except ValueError as e:
                raise _invalid(str(e))
            prompt_tokens = len(ids)
            if prompt_tokens == 0 or prompt_tokens >= front.cfg.window:
                raise FrontError(400, f"prompt is {prompt_tokens} tokens, leaving no reply "
                                      f"room in the {front.cfg.window} token serving window",
                                 code="context_length_exceeded")
            max_new = front.resolve_max_tokens(req, prompt_tokens)
            front.admit_memory()
            if req.stream:
                completion_tokens, finish_reason = self._run_stream(
                    front, req, ids, max_new, cancel)
            else:
                completion_tokens, finish_reason, payload = self._folded_generation(
                    front, req, ids, max_new, cancel)
                if finish_reason is None:
                    raise FrontError(429, f"the front is {front.state}", code=front.state,
                                     retry_after=RETRY_STATE_S)
                self._send_json(200, payload)
        except FrontError as error:
            status, error_code = error.status, error.code
            raise
        except pack_qwen4.PackCut as e:
            front.cut()
            status, error_code = 429, "cut"
            raise FrontError(429, f"the memory guard cut this request: {e}",
                             code="cut", retry_after=RETRY_STATE_S)
        finally:
            watch_done.set()
            watch_thread.join(1.0)
            gate.leave()
            front.unregister_cancel(cancel)
            front.count("/v1/chat/completions", status)
            front.log_request(self._log_record(status, finish_reason, req=req,
                                               prompt_tokens=prompt_tokens,
                                               completion_tokens=completion_tokens,
                                               error=error_code,
                                               elapsed=time.monotonic() - started))
            # counted and logged here: `_guarded` must not count or log this request again
            self._generation_finalized = True

    def _pipeline_factory(self, front, req):
        """Think splitter, tool-call splitter and output accumulator of one request. The
        prompt ends with think already open (efforts xhigh/high/low) or already closed
        (off), and reasoning never reaches the tool parser."""
        think = ThinkSplitter()
        if req.effort == "off":
            think.closed = True   # the prompt already carries <think></think>
        splitter = (ToolCallSplitter(req.tool_definitions,
                                     id_factory=lambda: "call_" + uuid.uuid4().hex)
                    if req.tool_definitions else None)
        acc = OutputAccumulator(req.tool_definitions, AutoToolChoice(), True,
                                stream_tool_arguments=req.stream,
                                allow_length_truncation=True)

        def push(text):
            if not text:
                return []
            out = []
            reasoning, body = think.push(text)
            if reasoning and req.include_reasoning:
                out.append(acc.reasoning_delta(reasoning))
            if body:
                events = splitter.push(body) if splitter else [Text(body)]
                out.extend(acc.consume(events))
            return out

        def flush():
            out = []
            reasoning, body = think.flush()
            if reasoning and req.include_reasoning:
                out.append(acc.reasoning_delta(reasoning))
            if body:
                events = splitter.push(body) if splitter else [Text(body)]
                out.extend(acc.consume(events))
            if splitter:
                out.extend(acc.consume(splitter.flush()))
            return out

        return push, flush, acc

    def _run_engine(self, front, req, ids, max_new, cancel, on_token, stop_when):
        """Prefill in the front-owned sub-blocks, then decode step by step, feeding every
        produced token to `on_token`. -> (completion_tokens, engine finish reason). A
        client cancel ends the loop at the next step; `stop_when` covers a matched stop
        string and a finished single tool call."""
        adapter = front.adapter
        if cancel.is_set():
            return 0, "cancelled"   # never touch an engine a stop may be tearing down
        adapter.reset()
        row = None
        start = 0
        for length in plan_blocks(len(ids), front.cfg.prefill_chunk):
            row = adapter.forward(ids[start:start + length])
            start += length
            if cancel.is_set() or stop_when():
                return 0, "cancelled"
        eos = set(adapter.eos_ids)
        tokens = []

        def take(token):
            """An end-of-sequence token ends the answer; it is counted but never decoded."""
            tokens.append(token)
            if token not in eos:
                on_token(token)

        take(adapter.argmax(row))
        engine_finish = "stop" if tokens[0] in eos else None
        while engine_finish is None and len(tokens) < max_new:
            if cancel.is_set():
                return len(tokens), "cancelled"
            if stop_when():
                return len(tokens), "stop"
            row = adapter.decode_step(tokens[-1])
            take(adapter.argmax(row))
            if tokens[-1] in eos:
                engine_finish = "stop"
        if engine_finish is None and stop_when():
            return len(tokens), "stop"   # the stop string completed on the last allowed token
        return len(tokens), engine_finish or "length"

    def _folded_generation(self, front, req, ids, max_new, cancel):
        """stream=false: the whole answer folds into one JSON body."""
        push, flush, acc = self._pipeline_factory(front, req)
        detok = IncrementalDecoder(front.tokenizer.decode, stop=req.stop)

        def on_token(token):
            push(detok.push(token))

        def stop_when():
            return detok.stopped is not None or acc.error is not None or acc.finished_single_call

        completion_tokens, engine_finish = self._run_engine(front, req, ids, max_new,
                                                            cancel, on_token, stop_when)
        if engine_finish == "cancelled":
            return completion_tokens, None, None
        push(detok.finish())
        flush()
        finish = acc.finish_reason(engine_finish)
        usage = {"prompt_tokens": len(ids), "completion_tokens": completion_tokens,
                 "total_tokens": len(ids) + completion_tokens}
        payload = {"id": req.rid, "object": "chat.completion", "created": req.created,
                   "model": req.model,
                   "choices": [{"index": 0, "finish_reason": finish,
                                "message": acc.message}],
                   "usage": usage}
        return completion_tokens, finish, payload

    def _run_stream(self, front, req, ids, max_new, cancel):
        """stream=true: OpenAI SSE chunks, `: ping` keepalives while nothing is visible,
        always a final chunk with `finish_reason`, then `data: [DONE]`."""
        self.send_response(200)
        for key, value in SSE_HEADERS.items():
            self.send_header(key, value)
        origin = self.headers.get("Origin")
        if origin is not None and self._loopback_origin():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.close_connection = True
        writer = SSEWriter(self)
        push, flush, acc = self._pipeline_factory(front, req)
        detok = IncrementalDecoder(front.tokenizer.decode, stop=req.stop)
        sent_role = False

        def chunk(delta, finish=None):
            body = {"id": req.rid, "object": "chat.completion.chunk",
                    "created": req.created, "model": req.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            writer.event(body)

        def emit(deltas):
            nonlocal sent_role
            for delta in deltas:
                if delta and not sent_role:
                    delta = dict(delta, role="assistant")
                    sent_role = True
                chunk(delta)

        def on_token(token):
            emit(push(detok.push(token)))

        def stop_when():
            return detok.stopped is not None or acc.error is not None or acc.finished_single_call

        done, threads = _spawn_watchers(self, writer, cancel, front.gate, self._ticket)
        completion_tokens = 0
        finish = None
        try:
            try:
                completion_tokens, engine_finish = self._run_engine(
                    front, req, ids, max_new, cancel, on_token, stop_when)
            except pack_qwen4.PackCut as e:
                front.cut()
                writer.event({"error": {"message": f"the memory guard cut this stream: {e}",
                                        "type": "invalid_request_error", "code": "cut"}})
                return 0, "cancelled"
            if engine_finish == "cancelled":
                if not writer.failed:
                    writer.event({"error": {"message": f"the front is {front.state}; the "
                                            "stream was cancelled",
                                            "type": "invalid_request_error",
                                            "code": front.state}})
                return 0, "cancelled"
            emit(push(detok.finish()))
            emit(flush())
            finish = acc.finish_reason(engine_finish)
            final = {"id": req.rid, "object": "chat.completion.chunk",
                     "created": req.created, "model": req.model,
                     "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
            if req.want_usage:
                final["usage"] = {"prompt_tokens": len(ids),
                                  "completion_tokens": completion_tokens,
                                  "total_tokens": len(ids) + completion_tokens}
            writer.event(final)
            writer.raw(DONE)
        except OSError:
            cancel.set()   # the client is gone; the engine loop notices at its next step
            return completion_tokens, "cancelled"
        finally:
            done.set()
            for thread in threads:
                thread.join(1.0)
        return completion_tokens, finish


# --- assembly ------------------------------------------------------------------------------
def resolve_extra_bind(extra_bind, api_key):
    """The one declared exception of docs/server-api.md: a specific container-bridge
    address plus a bearer key. Wildcards and a missing key refuse to start."""
    if extra_bind in (None, ""):
        return None
    extra_bind = str(extra_bind).strip()
    if extra_bind in EXTRA_BIND_WILDCARDS:
        raise ValueError(f"SLOTSTREAM_EXTRA_BIND {extra_bind!r} is a wildcard address; "
                         "a specific container gateway IP is required")
    if not api_key:
        raise ValueError("SLOTSTREAM_EXTRA_BIND needs SLOTSTREAM_API_KEY set")
    return extra_bind


def build_servers(front, bind_host, port, extra_bind=None):
    """The loopback server plus, when configured, the bearer-guarded extra-bind server."""
    servers = [FrontHTTPServer((bind_host, port), front)]
    if extra_bind:
        servers.append(FrontHTTPServer((extra_bind, port), front, requires_key=True))
    return servers


def serve_on(servers):
    """Run the listener sockets of an already-built server list until `front.finish_stop`
    shuts them down: the first server in this thread, the rest in daemon threads. The
    sockets close when the loop returns."""
    extra_threads = [threading.Thread(target=server.serve_forever,
                                      kwargs={"poll_interval": 0.5}, daemon=True)
                     for server in servers[1:]]
    for thread in extra_threads:
        thread.start()
    try:
        servers[0].serve_forever(poll_interval=0.5)
    finally:
        for server in servers:
            server.server_close()


def serve_forever(front, bind_host, port, extra_bind=None):
    """Build the servers for `front` and run them. -> the servers that ran, so the caller
    reads the final state after the loop returns."""
    servers = build_servers(front, bind_host, port, extra_bind)
    serve_on(servers)
    return servers

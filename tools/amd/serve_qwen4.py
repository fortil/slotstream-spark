#!/usr/bin/env python3
"""Preflight and serve the Qwen4 HTTP front on the AMD host.

Two subcommands:

  serve_qwen4.py preflight [--profile streamed|full] [--meminfo PATH] [--drm-root PATH]
      The lightweight host-side check that touches no GPU device and allocates no weights:
      the neighbor GTT limit and the profile's MemAvailable floor. Prints one JSON line with
      the observed `gtt_used_mib` and `mem_avail_mib`. Exit 0 ready, 75 refused.

  serve_qwen4.py serve --state-dir DIR [--artifact DIR] [--backend torch|stub]
      [--profile streamed|full] [--port N] [--bind-host HOST] [--queue-max N]
      [--no-verify] [--meminfo PATH] [--drm-root PATH] [--oom-path PATH]
      The full startup: `oom_score_adj` 1000, the one-model `.model.lock` flock, the frozen
      `serving_config`, both preflights, the vendored tokenizer and encoder, the listener
      bind in the loading state, then `Qwen4Engine.open` over `TorchBackend` and the ready
      transition. `--backend stub` is a Mac-only fake adapter for local CLI verification;
      it is refused on a machine with a CUDA device. On a Mac, `--meminfo` must point at a
      readable MemAvailable source (a synthetic file works) and `--drm-root` at a tree
      without cards, because procfs and the DRM sysfs do not exist here.

Exit codes follow tools/amd/gates and deploy/guard.sh: 0 clean, 2 a config, bind or
artifact-hash refusal, 75 a guard or setup refusal, 76 the memory guard cut. Lifecycle
events go to stderr as one JSON line each; request telemetry goes to
`<state-dir>/logs/requests.jsonl` (sanitized, never a prompt or a reply).

Top-level imports are the standard library plus the pure repository modules: torch loads
only inside the torch serve path.
"""
import argparse
import fcntl
import gc
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))

from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime import qwen4_serving as sv  # noqa: E402
from slotstream_spark.server import qwen4_front as front_mod  # noqa: E402
from qwen4_gate_common import neighbor_preflight  # noqa: E402

RC_OK, RC_CONFIG, RC_REFUSED, RC_CUT = 0, 2, 75, 76
DEFAULT_PORT = 18436
MAX_QUEUE = 4   # docs/server-api.md
MODEL_LOCK = ".model.lock"
LOG_NAME = "requests.jsonl"


def emit(event, **fields):
    """One lifecycle line on stderr: preflight, loading, ready, cut, stopping, stopped,
    unload. The wrapper and journald capture it; it never carries request content."""
    fields["event"] = event
    fields["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(fields, ensure_ascii=True), file=sys.stderr, flush=True)


def read_vm_rss_mib(path="/proc/self/status"):
    """VmRSS of this process in MiB; 0 when procfs does not exist (Mac)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) >> 10
    except (OSError, ValueError, IndexError):
        pass
    return 0


def safe_mem_avail_mib(meminfo):
    try:
        return pack_qwen4.read_mem_available(meminfo) >> 20
    except pack_qwen4.PackRefused:
        return 0


def resolve_profile(profile):
    if profile not in sv.SERVING_PROFILES:
        raise ValueError(f"profile {profile!r} is not one of {sv.SERVING_PROFILES}")
    return profile


def resolve_extra_bind(environ=None):
    environ = os.environ if environ is None else environ
    return front_mod.resolve_extra_bind(environ.get("SLOTSTREAM_EXTRA_BIND"),
                                        environ.get("SLOTSTREAM_API_KEY"))


# --- adapters ------------------------------------------------------------------------------
class TorchAdapter:
    """The engine behind the front: one `Qwen4Engine` over `TorchBackend`, driven exactly
    like the certified gate (`reset`, sub-block `forward`, one-token `decode_step`,
    `backend.argmax`). The front owns decode; the adapter only produces logits rows."""

    def __init__(self, engine, *, meminfo_path="/proc/meminfo", drm_root=rt.DRM_ROOT):
        self.engine = engine
        self.meminfo_path = meminfo_path
        self.drm_root = drm_root
        self.eos_ids = tuple(int(t) for t in engine.spec.eos_ids)

    def reset(self):
        self.engine.reset()

    def forward(self, chunk_ids):
        return self.engine.forward(chunk_ids)[-1]

    def decode_step(self, token):
        return self.engine.decode_step(token)

    def argmax(self, row):
        return int(self.engine.backend.argmax(row))

    def mem_available(self):
        return pack_qwen4.read_mem_available(self.meminfo_path)

    def pool_counters(self):
        return self.engine.pool.counters()

    def telemetry(self):
        import torch
        return {"vm_rss_mib": read_vm_rss_mib(),
                "device_reserved_mib": int(torch.cuda.memory_reserved()) >> 20,
                "mem_avail_mib": pack_qwen4.read_mem_available(self.meminfo_path) >> 20,
                "gtt_used_mib": rt.gtt_used_mib(self.drm_root)}

    def release(self):
        """Drop every reference the engine holds, close the loader, free the caches, and
        log the post-unload snapshot. The numbers are read from this process only."""
        engine = self.engine
        self.engine = None
        if engine is not None:
            backend = engine.backend
            engine.pool = None
            engine.state = None
            backend.table = None
            backend.w = None
            backend._state = None
            engine.close()
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
            reserved = int(torch.cuda.memory_reserved()) >> 20
        except Exception:  # noqa: BLE001 - a Mac run has no torch at all
            reserved = 0
        emit("unload", vm_rss_mib=read_vm_rss_mib(), device_reserved_mib=reserved,
             mem_avail_mib=safe_mem_avail_mib(self.meminfo_path),
             gtt_used_mib=rt.gtt_used_mib(self.drm_root))

    close = release


class _StubRow(dict):
    """A one-hot logits row; the stub's argmax reads the only warm entry."""


class StubAdapter:
    """A Mac-only fake engine for local CLI verification and the Mac battery: no weights,
    no GPU, a deterministic canned reply. `script` is the token sequence the front reads
    (the last entry repeats forever, so put an eos at the end to stop); `meminfo_path`
    drives the live admission check, so a synthetic meminfo file can exercise the 429
    `memory_pressure` refusal; the delays let a test see keepalives and slow prefill."""

    def __init__(self, tokenizer, eos_ids, script=(), *, meminfo_path="/proc/meminfo",
                 prefill_delay_s=0.0, step_delay_s=0.0):
        self._tokenizer = tokenizer
        self.eos_ids = tuple(int(t) for t in eos_ids)
        self._script = [int(t) for t in script] or [self.eos_ids[0]]
        self._meminfo = meminfo_path
        self._prefill_delay_s = prefill_delay_s
        self._step_delay_s = step_delay_s
        self._i = 0

    def reset(self):
        self._i = 0

    def _row(self, token):
        return _StubRow({int(token): 1.0})

    def forward(self, chunk_ids):
        if self._prefill_delay_s:
            time.sleep(self._prefill_delay_s)
        self._i = 0
        return self._row(self._script[0])

    def decode_step(self, token):
        if self._step_delay_s:
            time.sleep(self._step_delay_s)
        self._i += 1
        return self._row(self._script[min(self._i, len(self._script) - 1)])

    def argmax(self, row):
        return max(row, key=lambda k: row[k])

    def mem_available(self):
        return pack_qwen4.read_mem_available(self._meminfo)

    def pool_counters(self):
        return {"hits": 0, "misses": 0, "evictions": 0, "record_reads": 0}

    def telemetry(self):
        return {"vm_rss_mib": 0, "device_reserved_mib": 0,
                "mem_avail_mib": pack_qwen4.read_mem_available(self._meminfo) >> 20,
                "gtt_used_mib": 0}

    def release(self):
        self._i = 0

    close = release


def stub_refusal():
    """The stub exists for machines without the model host: a CUDA-capable torch refuses
    it. No torch at all (the Mac) allows it."""
    try:
        import torch
    except ImportError:
        return None
    try:
        if torch.cuda.is_available():
            return "the stub backend answers no real weights; it is refused on a GPU host"
    except Exception:  # noqa: BLE001 - a broken CUDA init still allows the stub
        pass
    return None


# --- preflight -----------------------------------------------------------------------------
def cmd_preflight(args):
    try:
        profile = resolve_profile(args.profile)
    except ValueError as e:
        emit("preflight", ok=False, error=str(e))
        return RC_CONFIG
    cfg = sv.serving_config(QWEN4, profile=profile, bind_host="127.0.0.1")
    need = sv.serving_need(QWEN4, cfg)
    guard = sv.serving_guard(args.meminfo, need, QWEN4, cfg.prefill_chunk, args.drm_root)
    try:
        gtt = neighbor_preflight(args.drm_root)
        free = guard.preflight()
    except pack_qwen4.PackRefused as e:
        emit("preflight", ok=False, profile=profile, error=str(e),
             gtt_used_mib=rt.gtt_used_mib(args.drm_root),
             mem_avail_mib=safe_mem_avail_mib(args.meminfo))
        return RC_REFUSED
    print(json.dumps({"ok": True, "profile": profile, "gtt_used_mib": gtt,
                      "mem_avail_mib": free >> 20,
                      "floor_bytes": pack_qwen4.DM12_FLOOR_BYTES}))
    return RC_OK


# --- serve ---------------------------------------------------------------------------------
def acquire_model_lock(state_dir):
    """The one-model rule of AGENTS.md: an exclusive non-blocking flock under
    `<state-dir>/run/`. -> the open file object, kept for the process lifetime."""
    run_dir = Path(state_dir) / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    handle = open(run_dir / MODEL_LOCK, "w")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        handle.close()
        raise pack_qwen4.PackRefused(
            f"{MODEL_LOCK} is held by another model process") from e
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def pack_tokenizer():
    """The vendored tokenizer, hash-verified by its own loader."""
    from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
    return Qwen4Tokenizer.vendored()


def verify_oom_score_adj(path) -> str:
    """Stage 1: the wrapper or the unit already wrote the knob before exec; this process
    only verifies it and refuses with 75 when it is not 1000. It never writes: a serve
    process that had to set its own knob would also mask a wrapper that forgot it. On a
    platform without procfs (darwin) a missing path is tolerated, the same rule as
    `pack_qwen4.ensure_oom_score_adj`, which the gate and bench tools keep using."""
    if not os.path.exists(path):
        if sys.platform == "darwin":
            return "absent"
        raise pack_qwen4.PackRefused(f"{path} is missing: AGENTS.md requires oom_score_adj "
                                     "1000 on every process the project starts")
    try:
        with open(path) as f:
            value = f.read().strip()
    except OSError as e:
        raise pack_qwen4.PackRefused(f"cannot read oom_score_adj: {e}") from e
    if value != "1000":
        raise pack_qwen4.PackRefused(f"oom_score_adj is {value!r}, expected 1000")
    return value


def load_generation_script(tokenizer):
    """The canned reply of the stub backend: the ids of `ok`, then the end of sequence."""
    ids = tokenizer.tokenize_segment("ok", allow_special=False)
    return list(ids) + [int(QWEN4.eos_ids[0])]


def open_torch(args, cfg, guard):
    """`Qwen4Engine.open` over `TorchBackend`: the manifest verification runs by default,
    and a failed load leaves no device memory behind."""
    from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend
    from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
    backend = TorchBackend("cuda", weights_bf16=cfg.weights_bf16)
    try:
        engine = Qwen4Engine.open(args.artifact, backend, spec=QWEN4,
                                  pool_records=cfg.pool_records,
                                  group_experts=cfg.group_experts,
                                  prefill_chunk=cfg.prefill_chunk, block_m=cfg.block_m,
                                  guard=guard, verify_hashes=not args.no_verify,
                                  allow_buffered=args.allow_buffered)
    except BaseException:
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - a Mac run has no torch at all
            pass
        raise
    return TorchAdapter(engine, meminfo_path=args.meminfo, drm_root=args.drm_root)


def cmd_serve(args):
    try:
        profile = resolve_profile(args.profile)
        sv.ServingConfig.validate_bind_host(args.bind_host)
        cfg = sv.serving_config(QWEN4, profile=profile, bind_host=args.bind_host)
        extra_bind = resolve_extra_bind()
    except ValueError as e:
        emit("preflight", ok=False, error=str(e))
        return RC_CONFIG

    if args.backend == "stub":
        refusal = stub_refusal()
        if refusal:
            emit("preflight", ok=False, error=refusal)
            return RC_CONFIG
    elif not args.artifact:
        emit("preflight", ok=False, error="--artifact is required for the torch backend")
        return RC_CONFIG

    queue_max = min(max(0, args.queue_max), MAX_QUEUE)
    requests_log = Path(args.requests_log) if args.requests_log \
        else Path(args.state_dir) / "logs" / LOG_NAME
    requests_log.parent.mkdir(parents=True, exist_ok=True)

    try:
        verify_oom_score_adj(args.oom_path)
    except pack_qwen4.PackRefused as e:
        emit("preflight", ok=False, error=str(e))
        return RC_REFUSED
    try:
        lock = acquire_model_lock(args.state_dir)
    except pack_qwen4.PackRefused as e:
        emit("preflight", ok=False, error=str(e))
        return RC_REFUSED

    need = sv.serving_need(QWEN4, cfg)
    guard = sv.serving_guard(args.meminfo, need, QWEN4, cfg.prefill_chunk, args.drm_root)
    try:
        neighbor_preflight(args.drm_root)
        guard.preflight()
    except pack_qwen4.PackRefused as e:
        emit("preflight", ok=False, error=str(e),
             gtt_used_mib=rt.gtt_used_mib(args.drm_root),
             mem_avail_mib=safe_mem_avail_mib(args.meminfo))
        return RC_REFUSED

    tokenizer = pack_tokenizer()
    encoder_cls = front_mod.load_chat_encoder()
    front = front_mod.Qwen4Front(
        profile=profile, cfg=cfg, tokenizer=tokenizer, encoder_cls=encoder_cls,
        queue_max=queue_max, requests_log=requests_log, meminfo_path=args.meminfo,
        api_key=os.environ.get("SLOTSTREAM_API_KEY") or "")
    try:
        servers = front_mod.build_servers(front, args.bind_host, args.port, extra_bind)
    except (OSError, ValueError) as e:
        emit("preflight", ok=False,
             error=f"cannot bind {args.bind_host}:{args.port}: {e}")
        return RC_CONFIG
    emit("loading", profile=profile, port=args.port, bind_host=args.bind_host,
         extra_bind=extra_bind or "", pool_records=cfg.pool_records, pid=os.getpid())

    exit_rc = {}
    stop = threading.Event()

    def bring_down():
        threading.Thread(target=front.finish_stop,
                         args=([server.shutdown for server in servers],),
                         daemon=True).start()

    def load_engine():
        try:
            if args.backend == "stub":
                adapter = StubAdapter(tokenizer, QWEN4.eos_ids,
                                      script=load_generation_script(tokenizer),
                                      meminfo_path=args.meminfo,
                                      prefill_delay_s=args.stub_prefill_delay_s,
                                      step_delay_s=args.stub_step_delay_s)
            else:
                adapter = open_torch(args, cfg, guard)
        except pack_qwen4.PackCut as e:
            emit("cut", error=str(e))
            exit_rc["rc"] = RC_CUT
            front.cut()
            return
        except pack_qwen4.PackRefused as e:
            emit("preflight", ok=False, error=str(e))
            exit_rc["rc"] = RC_REFUSED
            front.cut()
            return
        except (OSError, ValueError) as e:
            emit("preflight", ok=False,
                 error=f"cannot open the artifact: {type(e).__name__}")
            exit_rc["rc"] = RC_CONFIG
            front.cut()
            return
        except Exception as e:  # noqa: BLE001 - /health must never stick in loading
            emit("preflight", ok=False,
                 error=f"cannot open the artifact: {type(e).__name__}: {e}")
            exit_rc["rc"] = RC_CONFIG
            front.cut()
            return
        if front.attach(adapter):
            emit("ready", profile=profile, pool_records=cfg.pool_records, window=cfg.window,
                 toolcall_effort=cfg.toolcall_effort)
        else:
            # a SIGTERM landed while the load was still running: the front stays down,
            # so release what was just loaded and leave the process to its stop path
            adapter.release()

    def on_signal(signum, frame):
        emit("stopping", signum=signum)
        front.begin_stop()
        bring_down()

    def watch_cut():
        """The listener sockets must close when the guard cuts mid-flight, so the process
        can exit 76 promptly."""
        while not stop.wait(0.5):
            if front.state == "cut":
                bring_down()
                return

    previous = {signum: signal.getsignal(signum) for signum in (2, 15)}
    for signum in previous:
        signal.signal(signum, on_signal)

    watcher = threading.Thread(target=watch_cut, daemon=True)
    watcher.start()
    loader = threading.Thread(target=load_engine, daemon=True)
    loader.start()
    try:
        front_mod.serve_on(servers)
    finally:
        stop.set()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        loader.join(30.0)
        watcher.join(1.0)

    adapter, front.adapter = front.adapter, None
    if adapter is not None:
        adapter.release()
    lock.close()
    if "rc" in exit_rc:
        emit("stopped" if exit_rc["rc"] == RC_OK else "aborted", rc=exit_rc["rc"])
        return exit_rc["rc"]
    if front.state == "cut":
        emit("cut", rc=RC_CUT)
        return RC_CUT
    emit("stopped", rc=RC_OK)
    return RC_OK


def env_profile():
    """`SLOTSTREAM_QWEN4_PROFILE` selects the profile without a CLI flag; the flag wins."""
    value = os.environ.get("SLOTSTREAM_QWEN4_PROFILE") or "streamed"
    return value if value in sv.SERVING_PROFILES else "streamed"


def env_port():
    try:
        return int(os.environ.get("SLOTSTREAM_QWEN4_PORT") or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight", help="host-side guard check, no GPU, no weights")
    pre.add_argument("--profile", default=env_profile(), choices=sv.SERVING_PROFILES)
    pre.add_argument("--meminfo", default="/proc/meminfo")
    pre.add_argument("--drm-root", default=rt.DRM_ROOT)
    pre.set_defaults(func=cmd_preflight)

    serve = sub.add_parser("serve", help="run the front against the artifact")
    serve.add_argument("--state-dir", required=True)
    serve.add_argument("--artifact", default=None)
    serve.add_argument("--profile", default=env_profile(), choices=sv.SERVING_PROFILES)
    serve.add_argument("--port", type=int, default=env_port())
    serve.add_argument("--bind-host", default="127.0.0.1")
    serve.add_argument("--backend", choices=("torch", "stub"), default="torch")
    serve.add_argument("--queue-max", type=int, default=0)
    serve.add_argument("--no-verify", action="store_true")
    serve.add_argument("--allow-buffered", action="store_true")
    serve.add_argument("--meminfo", default="/proc/meminfo")
    serve.add_argument("--drm-root", default=rt.DRM_ROOT)
    serve.add_argument("--oom-path", default="/proc/self/oom_score_adj")
    serve.add_argument("--requests-log", default=None)
    serve.add_argument("--stub-prefill-delay-s", type=float, default=0.0)
    serve.add_argument("--stub-step-delay-s", type=float, default=0.0)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

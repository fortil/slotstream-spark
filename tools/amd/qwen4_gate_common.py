"""Shared helpers of the three Qwen4 gates: the engine configuration, the gate's own memory
guard, the explicit neighbor preflight, sub-block scoring and greedy generation, and the
memory marks every engine subcommand records.

Top-level imports are the standard library, numpy and the pure repository modules: torch loads
only inside the helpers that ask for the torch backend. Nothing here takes a time.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.kernels import tuning  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine  # noqa: E402

# The QSA tile decided by db/records/decisions/familias-qwen4-q7-tile.md; passed explicitly to
# both backends so a gate never depends on the module default.
DECIDED_BLOCK_M = 8
# Every sequence is scored or prefilled in blocks of at most this many tokens (see
# `score_sequence`): the engine concatenates the logits of one forward on the device.
GATE_SUB_BLOCK = 1024
# Activation allowance on top of the declared workspace and logits in the gate's own device
# footprint.
GATE_ACT_ALLOWANCE_BYTES = 1 << 30
# The neighbor ceiling of tools/amd/ENGINE-SMOKE-WINDOW.md: baseline 35,074 MiB plus 4,538 MiB.
NEIGHBOR_LIMIT_MIB = rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB
RC_OK, RC_FAIL, RC_REFUSED, RC_GUARD, RC_CUT = 0, 1, 2, 75, 76
STATUS_PATH = "/proc/self/status"

guard_verdict = smoke.guard_verdict
backend_line = smoke.backend_line


class Refused(smoke.Refused):
    """An input or environment refusal (exit 2)."""


# --- configuration and guards ----------------------------------------------------------------
def engine_config(spec) -> dict:
    """The engine configuration of every gate run: the largest pool `ExpertPool` admits
    (`num_experts - 1`) and a prefill chunk of `GATE_SUB_BLOCK`."""
    return {"pool_records": spec.num_experts - 1, "group_experts": spec.num_experts - 1,
            "prefill_chunk": min(spec.serving_window, GATE_SUB_BLOCK)}


def need_for(spec) -> dict:
    cfg = engine_config(spec)
    return rt.need_bytes(spec, window=spec.serving_window, pool_records=cfg["pool_records"],
                         prefill_chunk=cfg["prefill_chunk"])


def gate_own_device_mib(spec, need) -> int:
    """The gate's own device footprint in MiB: the declared table, residents, pool, caches and
    states, plus the prefill workspace, the logits of one sub-block (fp32, twice because the
    torch backend's `cat` copies) and an activation allowance. `rt.engine_guard` omits the last
    three."""
    chunk = engine_config(spec)["prefill_chunk"]
    return (need["table"] + need["residents"] + need["pool"] + need["caches"] + need["states"]
            + need["workspace"] + 2 * chunk * spec.vocab_size * 4 + GATE_ACT_ALLOWANCE_BYTES) >> 20


def gate_guard(meminfo, need, spec, drm_root) -> "rt.NeighborGuard":
    """The gate's guard: the DM12 floor, the declared peak as budget and a running GTT limit of
    baseline plus slack plus `gate_own_device_mib`. It is not `rt.engine_guard`."""
    return rt.NeighborGuard(meminfo, pack_qwen4.DM12_FLOOR_BYTES, need["peak_bytes"],
                            drm_root=drm_root, own_device_mib=gate_own_device_mib(spec, need))


def neighbor_preflight(drm_root, events=None) -> int:
    """Refuse (exit 75) when the GTT in use is over `NEIGHBOR_LIMIT_MIB`, before any weight is
    read. The guard's own preflight compares with its whole running limit, which includes the
    engine's footprint, and would accept a neighbor far above 39,612 MiB."""
    gtt = rt.gtt_used_mib(drm_root)
    ok = gtt <= NEIGHBOR_LIMIT_MIB
    if events is not None:
        events.append({"stage": "neighbor-preflight", "gtt_mib": gtt, "ok": ok})
    if not ok:
        raise pack_qwen4.PackRefused(
            f"neighbor GTT {gtt} MiB is over the {NEIGHBOR_LIMIT_MIB} MiB limit")
    return gtt


def add_engine_args(parser) -> None:
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=("torch", "twin"), required=True)
    parser.add_argument("--meminfo", default="/proc/meminfo")
    parser.add_argument("--drm-root", default=rt.DRM_ROOT)
    parser.add_argument("--oom-path", default="/proc/self/oom_score_adj")
    parser.add_argument("--status-path", default=STATUS_PATH)
    parser.add_argument("--allow-buffered", action="store_true")
    parser.add_argument("--no-verify", action="store_true")


def open_engine(args, spec, chunk_bytes, environ):
    """Open the artifact and build the engine at `engine_config`, after every refusal.
    -> (engine, raw loader, counting loader, guard, need, env)."""
    if args.backend == "torch":
        problems = smoke.torch_refusals(environ)
        if problems:
            raise Refused("; ".join(problems))
    elif tuning.device_key() != "gfx1151":
        raise Refused("the twin rehearsal needs the gfx1151 tuning key")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = smoke.build_env(args, spec)
    env["block_m"] = DECIDED_BLOCK_M
    try:
        smoke.write_env(out, env)
    except smoke.Refused as e:
        raise Refused(str(e)) from e
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    cfg = engine_config(spec)
    need = need_for(spec)
    guard = gate_guard(args.meminfo, need, spec, args.drm_root)
    try:
        neighbor_preflight(args.drm_root, guard.events)
        try:
            raw = Qwen4Loader(args.artifact, spec, chunk_bytes=chunk_bytes,
                              allow_buffered=args.allow_buffered)
        except (OSError, ValueError, KeyError) as e:
            raise Refused(f"cannot open the artifact: {type(e).__name__}") from e
        try:
            if not args.no_verify:
                failures = raw.verify_hashes()
                if failures:
                    raise Refused("artifact hashes differ: " + "; ".join(failures))
            counting = rt.CountingLoader(raw)
            engine = Qwen4Engine(smoke.make_backend(args.backend), counting,
                                 pool_records=cfg["pool_records"],
                                 group_experts=cfg["group_experts"],
                                 prefill_chunk=cfg["prefill_chunk"], block_m=DECIDED_BLOCK_M,
                                 guard=guard)
        except BaseException:
            raw.close()
            raise
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        e.guard_events = guard.events      # the caller writes them into verdict.json
        raise
    return engine, raw, counting, guard, need, env


# --- scoring and generation -------------------------------------------------------------------
def plan_blocks(n, sub) -> list:
    """Block lengths of at most `sub` that sum to `n` and never hold a block of length 1 unless
    `n == 1` (a one-token block at a positive position would take the decode path): when
    `n % sub == 1` and `n > sub`, the previous block gives up one token."""
    if n < 1 or sub < 3:
        raise ValueError(f"plan_blocks needs n >= 1 and sub >= 3, got n={n!r} sub={sub!r}")
    blocks = [sub] * (n // sub) + ([n % sub] if n % sub else [])
    if len(blocks) > 1 and blocks[-1] == 1:
        blocks[-2] -= 1
        blocks[-1] = 2
    return blocks


def score_rows(logits, targets, chunk=256):
    """-> (nll float64[n], argmax int64[n]) of `logits[n, V]` against `targets[n]`: a float64
    log-sum-exp per row chunk; the argmax is the first maximal index (ties to the lower id)."""
    logits = np.asarray(logits)
    targets = np.asarray(targets, dtype=np.int64)
    n = logits.shape[0]
    nll = np.empty(n, dtype=np.float64)
    arg = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        rows = logits[s:s + chunk].astype(np.float64)
        top = rows.max(axis=1, keepdims=True)
        lse = np.log(np.exp(rows - top).sum(axis=1)) + top[:, 0]
        picked = rows[np.arange(rows.shape[0]), targets[s:s + chunk]]
        nll[s:s + chunk] = lse - picked
        arg[s:s + chunk] = rows.argmax(axis=1)
    return nll, arg


def score_sequence(engine, ids, *, sub, release=None):
    """-> (nll float64[T-1], argmax int64[T-1]) of one sequence, never holding its full logits.

    The engine is reset, then each block of `plan_blocks` goes through `engine.forward` and its
    host logits are scored against the next tokens: the last row of a block predicts the first
    token of the next block, and only the final row of the sequence has no target."""
    ids = [int(t) for t in ids]
    if sub > engine.prefill_chunk:
        raise ValueError(f"sub {sub} is over the engine prefill chunk {engine.prefill_chunk}")
    engine.reset()
    nll, arg = [], []
    start = 0
    for length in plan_blocks(len(ids), sub):
        logits = engine.forward(ids[start:start + length])
        targets = ids[start + 1:start + length + 1]
        n, a = score_rows(logits[:len(targets)], targets)
        nll.append(n)
        arg.append(a)
        start += length
    if release is not None:
        release()
    return np.concatenate(nll), np.concatenate(arg)


def greedy_generate(engine, prompt_ids, max_new, stop_ids, *, sub):
    """Greedy decoding (ties to the lower id) with a sub-block prefill that keeps only the last
    logits row: otherwise `engine.generate`. `stop_ids=None` takes `spec.eos_ids`."""
    if max_new < 1:
        raise ValueError(f"greedy_generate: max_new must be >= 1, got {max_new!r}")
    ids = [int(t) for t in prompt_ids]
    if sub > engine.prefill_chunk:
        raise ValueError(f"sub {sub} is over the engine prefill chunk {engine.prefill_chunk}")
    stop = set(engine.spec.eos_ids) if stop_ids is None else {int(s) for s in stop_ids}
    engine.reset()
    row = None
    start = 0
    for length in plan_blocks(len(ids), sub):
        logits = engine.forward(ids[start:start + length])
        row = np.array(logits[-1])
        start += length
    tokens = [engine.backend.argmax(row)]
    stopped_on = tokens[0] if tokens[0] in stop else None
    while len(tokens) < max_new and stopped_on is None:
        row = engine.decode_step(tokens[-1])
        token = engine.backend.argmax(row)
        tokens.append(token)
        if token in stop:
            stopped_on = token
    return tokens, {"prompt_tokens": len(ids), "new_tokens": len(tokens), "stopped_on": stopped_on}


# --- memory marks -----------------------------------------------------------------------------
_STATUS_KEYS = {"VmHWM": "vm_hwm", "VmRSS": "vm_rss", "RssAnon": "rss_anon",
                "RssFile": "rss_file", "RssShmem": "rss_shmem"}


def read_status(path=STATUS_PATH) -> dict:
    """The memory fields of a procfs status file in bytes (kB times 1024)."""
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise Refused(f"the status file is unreadable: {type(e).__name__}") from e
    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in _STATUS_KEYS:
            try:
                out[_STATUS_KEYS[key]] = int(rest.split()[0]) * 1024
            except (IndexError, ValueError) as e:
                raise Refused(f"the status field {key} is malformed") from e
    missing = sorted(set(_STATUS_KEYS.values()) - set(out))
    if missing:
        raise Refused("the status file lacks " + ", ".join(missing))
    return out


def device_reserved(kind) -> int:
    if kind != "torch":
        return 0
    import torch
    return int(torch.cuda.memory_reserved())


def device_peak(kind) -> int:
    if kind != "torch":
        return 0
    import torch
    return int(torch.cuda.max_memory_reserved())


def mark_load_done(status_path, kind) -> dict:
    """Right after the load: the host high-water mark and the device peak so far, then the
    device peak counter is reset so the serve phase reports its own."""
    mark = {"host_hwm_bytes": read_status(status_path)["vm_hwm"],
            "device_max_reserved_bytes": device_peak(kind)}
    if kind == "torch":
        import torch
        torch.cuda.reset_peak_memory_stats()
    return mark


def guard_summary(events) -> dict:
    frees = [e["free_bytes"] for e in events if "free_bytes" in e]
    gtts = [e["gtt_mib"] for e in events if "gtt_mib" in e]
    pre = next((e for e in events if e.get("stage") == "preflight"), None)
    nei = next((e for e in events if e.get("stage") == "neighbor-preflight"), None)
    return {"n": len(events), "all_ok": all(e.get("ok") for e in events),
            "min_free_bytes": min(frees) if frees else None,
            "max_gtt_mib": max(gtts) if gtts else None,
            "preflight_free_bytes": pre["free_bytes"] if pre else None,
            "preflight_gtt_mib": nei["gtt_mib"] if nei else None}


def host_sample(guard, status_path, kind) -> dict:
    """One simultaneous host reading: MemAvailable, GTT, own RSS and the device reserved."""
    return {"free_bytes": pack_qwen4.read_mem_available(guard.meminfo_path),
            "gtt_mib": rt.gtt_used_mib(guard.drm_root),
            "vm_rss_bytes": read_status(status_path)["vm_rss"],
            "device_reserved_bytes": device_reserved(kind)}


def memory_block(args, need, guard, kind, load) -> dict:
    """The memory record of one engine run: the declared budget, the load mark, the serve-phase
    device peak, the RSS fields (INFO), the limits and the guard events. No summed own peak."""
    status = read_status(args.status_path)
    return {"declared": smoke.budget_for_capture(need), "load": load,
            "serve": {"device_max_reserved_bytes": device_peak(kind)},
            "status": {k: status[k] for k in ("vm_hwm", "rss_anon", "rss_file", "rss_shmem")},
            "gtt_limit_mib": guard.gtt_limit_mib, "neighbor_limit_mib": NEIGHBOR_LIMIT_MIB,
            "guard": guard_summary(guard.events)}


def ledger_summary(engine, counting) -> dict:
    entries = engine.ledger.entries
    reads = sum(e["record_reads"] for e in entries)
    nbytes = sum(e["record_bytes"] for e in entries)
    decode = [e["record_reads"] for e in entries if e["kind"] == "decode"]
    seen = counting.summary()["read_records_bytes"]
    return {"record_reads": reads, "record_bytes": nbytes,
            "decode_max_reads": max(decode) if decode else 0,
            "ledger_equals_loader": bool(nbytes == seen
                                         and nbytes == reads * engine.spec.expert_record.bytes_total)}


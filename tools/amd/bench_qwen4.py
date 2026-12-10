#!/usr/bin/env python3
"""The Qwen4 serving bench: the first throughput and latency measurement of the real artifact.

The pool unlock is measured, not assumed: the full profile holds every record of
`experts.bin` (10,240 records, 25 chunks) and the streamed profile holds 14 chunks under the
40 GiB usable window, both next to the resident neighbor under the guard. Decode throughput
and TTFT are timed here and only here; the methodology, the prompts, the bars and the claims
are pre-registered and have no command-line override.

Subcommands: `plan` (both profiles and every budget, no torch, no artifact), `prompts` (the
frozen prompt payloads), `threshold` (the 18 guard cases at the byte), `decode` and `ttft`
(the timed runs), `judge` (the binding bars, the pool-invariance pair and the
certified-numerics control against the tool-calling gate's v2 capture) and `record` (the
measurement record and its log line, rendered only from a capture).

Exit codes: 0 ok or PASS, 1 FAIL or unexpected error, 2 an input, stack, non-baseline or
control refusal, 75 the memory guard refused, 76 the memory guard cut a run in flight.

Top-level imports are the standard library, numpy and pure repository modules: torch loads
only inside the torch path, and every clock call lives inside the decode and ttft loops.
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "quality"))

import ppl_wikitext  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
import toolcall_step37 as tc  # noqa: E402
from slotstream_spark.kernels import tuning  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_artifact  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime import qwen4_serving as sv  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine  # noqa: E402

LABEL = "familias-qwen4-serving-bench"
DECODE_FORMAT = "qwen4-bench-decode-v1"
TTFT_FORMAT = "qwen4-bench-ttft-v1"
DECODE_NEW_TOKENS = 128
WARM_REPS = 5
WIKITEXT_ROWS_SHA256 = "5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c"
TOOL_HIGH_PROMPT_TOKENS = 512
# The certified-numerics control: the 6-bit engine generation of the free-p00-high greedy
# run at effort high, recorded by the tool-calling gate at the certified configuration
# (pool 255, group 255). The sibling bf16 oracle file pins the prompt identity only. Both
# are read-only evidence from the gate's v2 capture directory.
GATE_CAPTURE_DIR = ("db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall")
CONTROL_CAPTURE = GATE_CAPTURE_DIR + "/engine-free.json"
CONTROL_PROMPT_CAPTURE = GATE_CAPTURE_DIR + "/free-p00-high.json"
CONTROL_ROW_ID = "free-p00-high"
CONTROL_CONFIG = {"pool_records": 255, "group_experts": 255, "prefill_chunk": 1024}
CONTROL_BLOCK_M = 8
TOOL_HIGH_PROMPT_SHA256 = ("dafdb565defdaa6fed993c89456071be3c0e6093b22500c5502b7799ca822ba1")
# The frozen decode prompt ids of cmd_prompts: the judge requires exactly this set in both
# decode captures. The threshold case names of cmd_threshold, 9 per profile.
DECODE_PROMPT_IDS = ("prose-512", "code-512", "tool-high")
THRESHOLD_CASE_NAMES = ("preflight_mem_accept", "preflight_mem_refuse", "neighbor_accept",
                        "neighbor_refuse", "guard_preflight_over_neighbor_limit",
                        "checkpoint_gtt_pass", "checkpoint_gtt_cut", "checkpoint_floor_pass",
                        "checkpoint_floor_cut")
FLOOR = pack_qwen4.DM12_FLOOR_BYTES
NEIGHBOR_LIMIT_MIB = gc.NEIGHBOR_LIMIT_MIB
RC_OK, RC_FAIL, RC_REFUSED, RC_GUARD, RC_CUT = 0, 1, 2, 75, 76
Refused = gc.Refused

# The spec performance targets of db/records/decisions/familias-qwen4-spec.md section 12
# (lines 188 to 190): reported explicitly, never a pass/fail bar.
DECODE_TARGET_TOK_S = 10.0
TTFT_8K_TARGET_S = 60.0


# --- helpers ------------------------------------------------------------------------------------
def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{Path(path).name} is unreadable: {e}") from e


def write_json(path, obj) -> None:
    pack_qwen4.atomic_write_json(path, obj)


def ids_sha256(ids) -> str:
    return ppl_wikitext.ids_sha256([int(t) for t in ids])


def load_encoder():
    """The vendored reference encoder, loaded by file path with no bytecode cache so the
    vendored folder stays byte-exact (the loader of gate_toolcall_qwen4.py)."""
    import importlib.util
    meta = ROOT / "third_party" / "qwen4-35b-a3b-metadata"
    spec = importlib.util.spec_from_file_location("encoding_qwen4", meta / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module.Qwen4ChatEncoder(Qwen4Tokenizer.vendored())


def load_wikitext_ids(wikitext_dir, count, sha256_pin) -> list:
    """The first `count` tokens of the pinned WikiText-2 test split."""
    rows_file = Path(wikitext_dir) / "test_rows.json"
    try:
        raw = rows_file.read_bytes()
    except OSError as e:
        raise Refused(f"{rows_file.name} is unreadable: {e}") from e
    if hashlib.sha256(raw).hexdigest() != sha256_pin:
        raise Refused(f"{rows_file.name} differs from the pinned WikiText-2 rows")
    rows = json.loads(raw.decode())
    if not isinstance(rows, list) or not rows:
        raise Refused(f"{rows_file.name} holds no rows")
    return [int(t) for t in Qwen4Tokenizer.vendored().encode_ordinary("\n\n".join(rows))[:count]]


def read_sequences(path, kind) -> dict:
    payload = read_json(path)
    if not isinstance(payload, dict) or payload.get("format") != ock.SEQUENCES_FORMAT:
        raise Refused(f"{Path(path).name} is not a {ock.SEQUENCES_FORMAT} file")
    if payload.get("kind") != kind:
        raise Refused(f"{Path(path).name} is kind {payload.get('kind')!r}, need {kind!r}")
    seqs = {}
    for entry in payload.get("sequences") or []:
        sid, ids = entry.get("id"), entry.get("ids")
        if not isinstance(sid, str) or not isinstance(ids, list) or not ids:
            raise Refused(f"{Path(path).name} holds a malformed sequence")
        seqs[sid] = [int(t) for t in ids]
    return {"sha256": payload.get("sha256"), "meta": payload.get("meta") or {}, "sequences": seqs}


def pool_delta(before: dict, after: dict) -> dict:
    delta = {k: int(after[k]) - int(before[k])
             for k in ("hits", "misses", "evictions", "record_reads", "record_bytes")}
    delta["max_layer_resident"] = int(after["max_layer_resident"])
    reads = delta["hits"] + delta["misses"]
    delta["hit_rate"] = 1.0 if reads == 0 else delta["hits"] / reads
    return delta


def expected_chunks(spec) -> int:
    return len({qwen4_artifact.chunk_of(spec, r)[0] for r in range(qwen4_artifact.num_records(spec))})


def decode_max_reads(engine) -> int:
    reads = [e["record_reads"] for e in engine.ledger.entries if e["kind"] == "decode"]
    return max(reads) if reads else 0


def _required(doc, name, *path):
    """One capture field that must exist and be non-null, or a named Refused instead of a
    KeyError in the generic stack path."""
    cur = doc
    joined = ".".join(str(p) for p in path)
    for key in path:
        if not isinstance(cur, dict) or cur.get(key) is None:
            raise Refused(f"{name}: missing or null required field {joined}")
        cur = cur[key]
    return cur


def load_control(control_path, control_prompt_path):
    """The certified-numerics control: the engine generation of the free-p00-high greedy run
    recorded in engine-free.json at the certified gate configuration (pool 255, group 255),
    plus the oracle file's prompt identity from free-p00-high.json. -> (gen_ids, prompt_sha256)."""
    engine = read_json(control_path)
    ename = Path(control_path).name
    if not isinstance(engine, dict) or engine.get("status") != "ok":
        raise Refused(f"{ename} is not a status-ok engine capture")
    if engine.get("config") != CONTROL_CONFIG:
        raise Refused(f"{ename} config {engine.get('config')} is not the certified gate "
                      f"configuration pool 255 group 255 {CONTROL_CONFIG}")
    if engine.get("block_m") != CONTROL_BLOCK_M:
        raise Refused(f"{ename} block_m {engine.get('block_m')} is not the certified "
                      f"block_m {CONTROL_BLOCK_M}")
    rows = engine.get("rows")
    if not isinstance(rows, list):
        raise Refused(f"{ename}: missing or null required field rows")
    row = next((r for r in rows if isinstance(r, dict) and r.get("id") == CONTROL_ROW_ID), None)
    if row is None:
        raise Refused(f"{ename} holds no {CONTROL_ROW_ID} row")
    gen_ids = row.get("gen_ids")
    if not isinstance(gen_ids, list) or not gen_ids:
        raise Refused(f"{ename} {CONTROL_ROW_ID} gen_ids is missing, null or empty")
    oracle = read_json(control_prompt_path)
    prompt_sha256 = oracle.get("prompt_sha256") if isinstance(oracle, dict) else None
    if not isinstance(prompt_sha256, str) or not prompt_sha256:
        raise Refused(f"{Path(control_prompt_path).name}: missing or null required field "
                      "prompt_sha256: the prompt identity cannot be pinned")
    return [int(t) for t in gen_ids], prompt_sha256


# --- the engine ---------------------------------------------------------------------------------
def open_engine(args, spec, cfg, need, chunk_bytes, environ):
    """Open the artifact and build the serving engine at `cfg`, after every refusal.
    -> (engine, raw loader, counting loader, guard, env)."""
    if args.backend == "torch":
        problems = smoke.torch_refusals(environ)
        if problems:
            raise Refused("; ".join(problems))
    elif tuning.device_key() != "gfx1151":
        raise Refused("the twin rehearsal needs the gfx1151 tuning key")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = smoke.build_env(args, spec)
    env["block_m"] = cfg.block_m
    try:
        smoke.write_env(out, env)
    except smoke.Refused as e:
        raise Refused(str(e)) from e
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    guard = sv.serving_guard(args.meminfo, need, spec, cfg.prefill_chunk, args.drm_root)
    try:
        gc.neighbor_preflight(args.drm_root, guard.events)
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
                                 pool_records=cfg.pool_records, group_experts=cfg.group_experts,
                                 prefill_chunk=cfg.prefill_chunk, block_m=cfg.block_m, guard=guard)
        except BaseException:
            raw.close()
            raise
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        e.guard_events = guard.events      # the caller writes them into verdict.json
        raise
    return engine, raw, counting, guard, env


def timed_decode_rep(engine, ids, sub, decode_new, kind) -> dict:
    """One timed decode repetition, the only decode wall-time reader: `engine.reset()`, the
    sub-block prefill to token 0, then decode_new - 1 timed decode steps with the argmax and
    the engine's per-step guard checkpoint inside each interval. -> timings and greedy ids."""
    if kind == "torch":
        import torch

        def sync():
            torch.cuda.synchronize()
    else:

        def sync():
            return None
    engine.reset()
    greedy, step_s = [], []
    sync()
    start = time.perf_counter()
    row = None
    begin = 0
    for length in gc.plan_blocks(len(ids), sub):
        logits = engine.forward(ids[begin:begin + length])
        row = logits[-1]
        begin += length
    token = int(engine.backend.argmax(row))
    sync()
    prefill_s = time.perf_counter() - start
    greedy.append(token)
    finite = bool(np.isfinite(row).all()) and 0 <= token < engine.spec.vocab_size
    while len(greedy) < decode_new:
        sync()
        t0 = time.perf_counter()
        row = engine.decode_step(greedy[-1])
        token = int(engine.backend.argmax(row))
        sync()
        step_s.append(time.perf_counter() - t0)
        greedy.append(token)
        finite = (finite and bool(np.isfinite(row).all())
                  and 0 <= token < engine.spec.vocab_size)
    ordered = sorted(step_s)
    return {"decode_tok_s": (decode_new - 1) / sum(step_s) if step_s else 0.0,
            "prefill_s": prefill_s,
            "median_step_ms": statistics.median(step_s) * 1000.0 if step_s else 0.0,
            "p90_step_ms": ordered[int(len(ordered) * 0.9)] * 1000.0 if step_s else 0.0,
            "greedy_ids": greedy, "greedy_sha256": ids_sha256(greedy), "finite": finite}


def timed_ttft_rep(engine, ids, sub, kind) -> dict:
    """One timed ttft repetition, the only ttft wall-time reader: `engine.reset()` then the
    sub-block prefill through the argmax of the last row. -> ttft, sub-block times, token."""
    if kind == "torch":
        import torch

        def sync():
            torch.cuda.synchronize()
    else:

        def sync():
            return None
    engine.reset()
    sync()
    start = time.perf_counter()
    sub_s, row = [], None
    begin = 0
    for length in gc.plan_blocks(len(ids), sub):
        sync()
        t0 = time.perf_counter()
        logits = engine.forward(ids[begin:begin + length])
        sync()
        sub_s.append(time.perf_counter() - t0)
        row = logits[-1]
        begin += length
    first = int(engine.backend.argmax(row))
    ttft_s = time.perf_counter() - start
    finite = bool(np.isfinite(row).all()) and 0 <= first < engine.spec.vocab_size
    return {"ttft_s": ttft_s, "sub_block_s": sub_s, "first_token": first, "finite": finite}


# --- plan -----------------------------------------------------------------------------------------
def cmd_plan(args, spec) -> int:
    profiles = {}
    for profile in sv.SERVING_PROFILES:
        cfg = sv.serving_config(spec, profile=profile)
        need = sv.serving_need(spec, cfg)
        guard = sv.serving_guard("/dev/null", need, spec, cfg.prefill_chunk, "/dev/null")
        kb_accept = -(-(FLOOR + need["peak_bytes"]) // 1024)
        profiles[profile] = {
            "config": {"pool_records": cfg.pool_records, "group_experts": cfg.group_experts,
                       "prefill_chunk": cfg.prefill_chunk, "window": cfg.window,
                       "block_m": cfg.block_m, "weights_bf16": cfg.weights_bf16,
                       "toolcall_effort": cfg.toolcall_effort, "oom_score_adj": cfg.oom_score_adj},
            "budget": smoke.budget_for_capture(need),
            "declared_peak_bytes": need["peak_bytes"],
            "guard_min_mem_available": FLOOR + need["peak_bytes"],
            "preflight_mem_available_accept_kb": kb_accept,
            "preflight_mem_available_refuse_kb": kb_accept - 1,
            "own_device_mib": sv.serving_own_device_mib(spec, need, cfg.prefill_chunk),
            "gtt_limit_mib": guard.gtt_limit_mib,
            "neighbor_preflight_limit_mib": NEIGHBOR_LIMIT_MIB,
            "device_marks_cap_bytes": need["peak_bytes"],
        }
    doc = {"label": LABEL, "profiles": profiles,
           "methodology": {"decode_new_tokens": DECODE_NEW_TOKENS, "warm_reps": WARM_REPS,
                           "stop_ids": [], "cold_reps": 1,
                           "decode_prompts": ["prose-512", "code-512", "tool-high"],
                           "ttft_prompts": ["ttft-2048", "ttft-8192"],
                           "pool_state_honesty": ("cold means an empty ExpertPool in a fresh "
                                                  "container process; the host page cache is "
                                                  "never dropped and may be warm within a window")},
           "decode_target_tok_s": DECODE_TARGET_TOK_S, "ttft_8k_target_s": TTFT_8K_TARGET_S,
           "control_capture": CONTROL_CAPTURE, "control_prompt_capture": CONTROL_PROMPT_CAPTURE}
    print(json.dumps(doc, sort_keys=True))
    return RC_OK


# --- prompts --------------------------------------------------------------------------------------
def cmd_prompts(args, spec, wikitext_sha256=None) -> int:
    pin = WIKITEXT_ROWS_SHA256 if wikitext_sha256 is None else wikitext_sha256
    tok = Qwen4Tokenizer.vendored()
    code_file = Path(args.code_file)
    try:
        code_text = code_file.read_text()
    except OSError as e:
        raise Refused(f"{code_file.name} is unreadable: {e}") from e
    encoder = load_encoder()
    decode_seqs = {
        "prose-512": load_wikitext_ids(args.wikitext_dir, TOOL_HIGH_PROMPT_TOKENS, pin),
        "code-512": [int(t) for t in tok.encode_ordinary(code_text)[:TOOL_HIGH_PROMPT_TOKENS]],
        "tool-high": encoder.render_tokens([{"role": "user", "content": tc.TOOL_DOMAINS[0][1]}],
                                           tc.TOOLS_JSON, add_generation_prompt=True,
                                           reasoning_effort=sv.SERVING_TOOLCALL_EFFORT),
    }
    sv.ServingConfig.validate_toolcall_effort(has_tools=True,
                                              reasoning_effort=sv.SERVING_TOOLCALL_EFFORT)
    ttft_seqs = {sid: load_wikitext_ids(args.wikitext_dir, n, pin)
                 for sid, n in (("ttft-2048", 2048), ("ttft-8192", 8192))}
    meta = {"label": LABEL, "toolcall_effort": sv.SERVING_TOOLCALL_EFFORT,
            "decode_new_tokens": DECODE_NEW_TOKENS, "wikitext_rows_sha256": WIKITEXT_ROWS_SHA256,
            "code_file": code_file.name}
    sha_decode = ock.write_sequences(args.out_decode, "bench-decode", decode_seqs, meta)
    sha_ttft = ock.write_sequences(args.out_ttft, "bench-ttft", ttft_seqs, meta)
    prompts_meta = {"label": LABEL, "toolcall_effort": sv.SERVING_TOOLCALL_EFFORT,
                    "decode": {"sha256": sha_decode,
                               "prompts": {sid: {"tokens": len(ids), "ids_sha256": ids_sha256(ids)}
                                           for sid, ids in decode_seqs.items()}},
                    "ttft": {"sha256": sha_ttft,
                             "prompts": {sid: {"tokens": len(ids), "ids_sha256": ids_sha256(ids)}
                                         for sid, ids in ttft_seqs.items()}}}
    write_json(Path(args.out_decode).parent / "prompts-meta.json", prompts_meta)
    print(json.dumps({"status": "ok", "decode_prompts": len(decode_seqs),
                      "ttft_prompts": len(ttft_seqs), "sha256_decode": sha_decode,
                      "sha256_ttft": sha_ttft,
                      "tool_high_prompt_sha256": ids_sha256(decode_seqs["tool-high"])}))
    return RC_OK


# --- threshold ------------------------------------------------------------------------------------
def build_threshold(spec) -> dict:
    """The nine guard cases of each profile, on real guard objects over temporary meminfo and
    drm trees. `guard_preflight_over_neighbor_limit` expects a pass only when the profile's
    own device footprint lifts the guard limit above the neighbor ceiling."""
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        counter = [0]

        def trees(kb, gtt_mib):
            counter[0] += 1
            meminfo = root / f"meminfo{counter[0]}"
            meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {kb} kB\n")
            dev = root / f"drm{counter[0]}" / "card0" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_gtt_used").write_text(str(gtt_mib << 20))
            return str(meminfo), str(dev.parent.parent)

        def add(profile, name, value, unit, expected, fn):
            try:
                fn()
                observed = "pass"
            except pack_qwen4.PackError as e:
                observed = f"{'refuse' if e.exit_code == 75 else 'cut'}({e.exit_code})"
            cases.append({"profile": profile, "name": name, "value": value, "unit": unit,
                          "expected": expected, "observed": observed, "ok": observed == expected})

        for profile in sv.SERVING_PROFILES:
            cfg = sv.serving_config(spec, profile=profile)
            need = sv.serving_need(spec, cfg)

            def guard_for(kb, gtt_mib):
                meminfo, drm = trees(kb, gtt_mib)
                return sv.serving_guard(meminfo, need, spec, cfg.prefill_chunk, drm)

            kb_accept = -(-(FLOOR + need["peak_bytes"]) // 1024)
            kb_floor = FLOOR // 1024
            kb_big = kb_accept + (64 << 20)
            base = 1000
            limit = guard_for(kb_big, base).gtt_limit_mib
            over = "pass" if limit > NEIGHBOR_LIMIT_MIB else "refuse(75)"
            plan = [
                (kb_accept, "kB", "pass",
                 lambda: guard_for(kb_accept, base).preflight()),
                (kb_accept - 1, "kB", "refuse(75)",
                 lambda: guard_for(kb_accept - 1, base).preflight()),
                (NEIGHBOR_LIMIT_MIB, "MiB", "pass",
                 lambda: gc.neighbor_preflight(trees(kb_big, NEIGHBOR_LIMIT_MIB)[1])),
                (NEIGHBOR_LIMIT_MIB + 1, "MiB", "refuse(75)",
                 lambda: gc.neighbor_preflight(trees(kb_big, NEIGHBOR_LIMIT_MIB + 1)[1])),
                (NEIGHBOR_LIMIT_MIB + 1, "MiB", over,
                 lambda: guard_for(kb_big, NEIGHBOR_LIMIT_MIB + 1).preflight()),
                (limit, "MiB", "pass",
                 lambda: guard_for(kb_big, limit).checkpoint("gtt")),
                (limit + 1, "MiB", "cut(76)",
                 lambda: guard_for(kb_big, limit + 1).checkpoint("gtt")),
                (kb_floor, "kB", "pass",
                 lambda: guard_for(kb_floor, base).checkpoint("floor")),
                (kb_floor - 1, "kB", "cut(76)",
                 lambda: guard_for(kb_floor - 1, base).checkpoint("floor")),
            ]
            if len(plan) != len(THRESHOLD_CASE_NAMES):
                raise AssertionError("the threshold plan and THRESHOLD_CASE_NAMES diverged")
            for name, (value, unit, expected, fn) in zip(THRESHOLD_CASE_NAMES, plan):
                add(profile, name, value, unit, expected, fn)
    return {"label": LABEL, "floor_bytes": FLOOR, "neighbor_limit_mib": NEIGHBOR_LIMIT_MIB,
            "cases": cases, "all_ok": all(c["ok"] for c in cases)}


def cmd_threshold(args, spec) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = build_threshold(spec)
    write_json(out / "threshold.json", doc)
    bad = [f"{c['profile']}/{c['name']}" for c in doc["cases"] if not c["ok"]]
    print(f"bench: threshold {'ok' if not bad else 'FAILED ' + ', '.join(bad)}")
    return RC_OK if doc["all_ok"] else RC_FAIL


# --- decode and ttft ------------------------------------------------------------------------------
def process_result(args, spec, cfg, need, engine, counting, guard, load, profile, extra) -> dict:
    """The shared tail of a measurement process: the memory block, the ledger and pool
    evidence and the counters the judge recomputes."""
    return dict(extra,
                status="ok", label=LABEL, profile=profile, backend=args.backend,
                load_phase_cap_bytes=need["load_phase"], peak_bytes=need["peak_bytes"],
                toolcall_effort=cfg.toolcall_effort,
                memory=gc.memory_block(args, need, guard, args.backend, load),
                ledger=gc.ledger_summary(engine, counting),
                decode_max_reads=decode_max_reads(engine),
                pool=engine.pool.counters(), pool_observed=engine.pool.observed(),
                loader_calls=counting.summary(), unique_records=counting.unique_records(),
                chunks_touched=counting.chunks_touched(), guard_events=guard.events,
                budget=smoke.budget_for_capture(need))


def cmd_decode(args, spec, chunk_bytes, environ, *, decode_new=DECODE_NEW_TOKENS,
               reps=WARM_REPS) -> int:
    profile = args.profile
    out = Path(args.out)
    target = out / f"decode-{profile}.json"
    if target.exists():
        raise Refused(f"{target.name} exists: a bench result is never overwritten")
    payload = read_sequences(args.prompts, "bench-decode")
    cfg = sv.serving_config(spec, profile=profile)
    need = sv.serving_need(spec, cfg)
    engine = raw = None
    try:
        engine, raw, counting, guard, _env = open_engine(args, spec, cfg, need, chunk_bytes,
                                                         environ)
        load = gc.mark_load_done(args.status_path, args.backend)
        guard.checkpoint("load")
        results = []
        for sid, ids in payload["sequences"].items():
            rows = []
            for rep in range(reps + 1):
                before = engine.pool.counters()
                row = timed_decode_rep(engine, ids, cfg.prefill_chunk, decode_new, args.backend)
                row["rep"] = rep
                row["cold"] = rep == 0
                row["pool"] = pool_delta(before, engine.pool.counters())
                row["host"] = gc.host_sample(guard, args.status_path, args.backend)
                rows.append(row)
            results.append({"id": sid, "prompt_tokens": len(ids),
                            "prompt_sha256": ids_sha256(ids), "reps": rows})
        result = process_result(args, spec, cfg, need, engine, counting, guard, load, profile,
                                {"format": DECODE_FORMAT,
                                 "method": {"decode_new_tokens": decode_new, "warm_reps": reps,
                                            "stop_ids": [], "cold_reps": 1},
                                 "prompts": results})
        write_json(target, result)
        print(f"bench: decode-{profile} ok ({len(results)} prompts, {reps + 1} reps each)")
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, e.guard_events)
    finally:
        if raw is not None:
            raw.close()


def cmd_ttft(args, spec, chunk_bytes, environ, *, reps=WARM_REPS) -> int:
    profile, prompt_id = args.profile, args.prompt_id
    out = Path(args.out)
    target = out / f"ttft-{prompt_id}-{profile}.json"
    if target.exists():
        raise Refused(f"{target.name} exists: a bench result is never overwritten")
    payload = read_sequences(args.prompts, "bench-ttft")
    if prompt_id not in payload["sequences"]:
        raise Refused(f"{prompt_id} is not in the ttft prompt payload")
    ids = payload["sequences"][prompt_id]
    cfg = sv.serving_config(spec, profile=profile)
    need = sv.serving_need(spec, cfg)
    engine = raw = None
    try:
        engine, raw, counting, guard, _env = open_engine(args, spec, cfg, need, chunk_bytes,
                                                         environ)
        load = gc.mark_load_done(args.status_path, args.backend)
        guard.checkpoint("load")
        rows = []
        for rep in range(reps + 1):
            before = engine.pool.counters()
            row = timed_ttft_rep(engine, ids, cfg.prefill_chunk, args.backend)
            row["rep"] = rep
            row["cold"] = rep == 0
            row["pool"] = pool_delta(before, engine.pool.counters())
            row["host"] = gc.host_sample(guard, args.status_path, args.backend)
            rows.append(row)
        result = process_result(args, spec, cfg, need, engine, counting, guard, load, profile,
                                {"format": TTFT_FORMAT, "prompt_id": prompt_id,
                                 "prompt_tokens": len(ids), "prompt_sha256": ids_sha256(ids),
                                 "method": {"max_new": 1, "warm_reps": reps, "cold_reps": 1},
                                 "reps": rows})
        write_json(target, result)
        print(f"bench: {target.name} ok ({reps + 1} reps)")
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, e.guard_events)
    finally:
        if raw is not None:
            raw.close()


# --- judge ----------------------------------------------------------------------------------------
def _load_process(path, profile, declared, limit):
    name = Path(path).stem
    doc = read_json(path)
    if doc.get("status") != "ok":
        raise Refused(f"{name} is not status ok: not a stationary window")
    if doc.get("profile") != profile:
        raise Refused(f"{name} is profile {doc.get('profile')!r}, need {profile!r}")
    mem = doc.get("memory") or {}
    if mem.get("declared") != declared:
        raise Refused(f"{name}: the declared budget differs from the recomputed one")
    if mem.get("gtt_limit_mib") != limit:
        raise Refused(f"{name}: the running GTT limit differs from the recomputed one")
    _required(doc, name, "memory", "load", "host_hwm_bytes")
    _required(doc, name, "memory", "load", "device_max_reserved_bytes")
    _required(doc, name, "memory", "serve", "device_max_reserved_bytes")
    for field in ("all_ok", "min_free_bytes", "max_gtt_mib", "preflight_free_bytes"):
        _required(doc, name, "memory", "guard", field)
    if not isinstance(doc.get("guard_events"), list):
        raise Refused(f"{name}: missing or null required field guard_events")
    events = doc["guard_events"]
    recomputed = gc.guard_summary(events)
    for key in ("all_ok", "min_free_bytes", "max_gtt_mib", "preflight_free_bytes"):
        if mem.get("guard", {}).get(key) != recomputed.get(key):
            raise Refused(f"{name}: the guard summary field {key} does not recompute from "
                          "the events: not baseline evidence")
    pre = recomputed.get("preflight_gtt_mib")
    if pre is None or pre > NEIGHBOR_LIMIT_MIB:
        raise Refused(f"{name}: the neighbor GTT at preflight is {pre}, over "
                      f"{NEIGHBOR_LIMIT_MIB} MiB: not a baseline window")
    return name, doc


def _check_process_fields(name, doc, decode):
    """Fail closed on every field the judge consumes: pool counters, the pool_observed
    block, the ledger and loader counters, unique_records, chunks_touched, decode_max_reads,
    the prompts and their reps with the timing fields."""
    _required(doc, name, "ledger", "record_bytes")
    for field in ("read_records_bytes", "read_records_ids_per_call"):
        _required(doc, name, "loader_calls", field)
    for field in ("read_layer", "read_chunk"):
        _required(doc, name, "loader_calls", "calls", field)
    for field in ("record_reads", "misses", "evictions", "max_layer_resident"):
        _required(doc, name, "pool", field)
    for field in ("records", "group_experts", "max_call_experts"):
        _required(doc, name, "pool_observed", field)
    _required(doc, name, "unique_records")
    _required(doc, name, "chunks_touched")
    _required(doc, name, "decode_max_reads")
    prompts = doc.get("prompts") if decode else [{"reps": doc.get("reps")}]
    if not decode:
        _required(doc, name, "reps")
    if not isinstance(prompts, list) or not prompts:
        raise Refused(f"{name}: missing or null required field {'prompts' if decode else 'reps'}")
    timing = ("decode_tok_s", "prefill_s", "median_step_ms", "p90_step_ms") if decode else \
        ("ttft_s", "first_token")
    for prompt in prompts:
        reps = prompt.get("reps")
        if not isinstance(reps, list) or not reps:
            raise Refused(f"{name}: a {'prompt' if decode else 'capture'} holds no reps")
        for rep in reps:
            for field in timing:
                _required(rep, name, field)
            _required(rep, name, "pool", "misses")
            _required(rep, name, "pool", "record_reads")
            _required(rep, name, "pool", "hit_rate")
            if decode:
                _required(rep, name, "greedy_sha256")
                _required(rep, name, "greedy_ids")
            else:
                _required(rep, name, "sub_block_s")


def _check_threshold(threshold):
    """The exact expected case set, derived from this tool's own constants: refuse a file
    with missing or extra cases, a wrong label, or any non-ok case, even when all_ok is
    true. -> (ok, detail)."""
    if not isinstance(threshold, dict) or threshold.get("label") != LABEL:
        return False, f"the threshold file label {threshold.get('label') if isinstance(threshold, dict) else None} is not {LABEL}"
    cases = threshold.get("cases")
    if not isinstance(cases, list):
        return False, "missing or null required field cases"
    expected = {(p, n) for p in sv.SERVING_PROFILES for n in THRESHOLD_CASE_NAMES}
    got = {(c.get("profile"), c.get("name")) for c in cases if isinstance(c, dict)}
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        return False, f"cases are not the expected 18: missing {missing}, extra {extra}"
    if any(not c.get("ok") for c in cases):
        return False, "a guard threshold case is not ok"
    return True, "all 18 guard cases ok"


def _greedy_of(prompt_row, rep):
    try:
        return prompt_row["reps"][rep]["greedy_ids"]
    except (KeyError, IndexError, TypeError):
        return None


def cmd_judge(args, spec, environ, *, reps=WARM_REPS) -> int:
    threshold = read_json(args.threshold)
    cfgs = {p: sv.serving_config(spec, profile=p) for p in sv.SERVING_PROFILES}
    needs = {p: sv.serving_need(spec, cfgs[p]) for p in sv.SERVING_PROFILES}
    declared = {p: smoke.budget_for_capture(needs[p]) for p in sv.SERVING_PROFILES}
    limits = {p: sv.serving_guard("/dev/null", needs[p], spec, cfgs[p].prefill_chunk,
                                  "/dev/null").gtt_limit_mib for p in sv.SERVING_PROFILES}
    decode_full = _load_process(args.decode_full, "full", declared["full"], limits["full"])
    decode_streamed = _load_process(args.decode_streamed, "streamed", declared["streamed"],
                                    limits["streamed"])
    ttft_2048 = _load_process(args.ttft_2048, "full", declared["full"], limits["full"])
    ttft_8192 = _load_process(args.ttft_8192, "full", declared["full"], limits["full"])
    control_gen, control_prompt = load_control(args.control, args.control_prompt)

    checks = {}
    failures = []

    def check(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(f"{name}: {detail}" if detail else name)

    def process(name, doc, profile):
        mem = doc["memory"]
        peak = needs[profile]["peak_bytes"]
        load_phase = needs[profile]["load_phase"]
        guard_ok = bool(mem["guard"]["all_ok"])
        floor_ok = mem["guard"]["min_free_bytes"] >= FLOOR
        gtt_ok = mem["guard"]["max_gtt_mib"] <= limits[profile]
        drop = mem["guard"]["preflight_free_bytes"] - mem["guard"]["min_free_bytes"]
        envelope = (guard_ok and floor_ok and gtt_ok
                    and mem["load"]["host_hwm_bytes"] <= load_phase
                    and mem["load"]["device_max_reserved_bytes"] <= peak
                    and mem["serve"]["device_max_reserved_bytes"] <= peak
                    and drop <= peak)
        check(f"envelope:{name}", envelope,
              f"guard {guard_ok}, floor {floor_ok}, gtt {gtt_ok}, "
              f"load host {mem['load']['host_hwm_bytes']} B, "
              f"load device {mem['load']['device_max_reserved_bytes']} B, "
              f"serve device {mem['serve']['device_max_reserved_bytes']} B, "
              f"host drop {drop} B against peak {peak} B")
        size = spec.expert_record.bytes_total
        ledger = doc["ledger"]
        calls = doc["loader_calls"]
        pool = doc["pool"]
        ids_per_call = set(calls.get("read_records_ids_per_call") or [])
        ledger_ok = (ledger["record_bytes"] == calls["read_records_bytes"]
                     == pool["record_reads"] * size
                     and pool["misses"] == pool["record_reads"]
                     and calls["calls"]["read_layer"] == 0 and calls["calls"]["read_chunk"] == 0
                     and ids_per_call <= {1}
                     and doc["pool_observed"]["max_call_experts"]
                     <= doc["pool_observed"]["group_experts"]
                     and doc["decode_max_reads"] <= spec.num_layers * spec.top_k)
        check(f"ledger:{name}", ledger_ok,
              f"record_bytes {ledger['record_bytes']} vs loader {calls['read_records_bytes']}, "
              f"reads {pool['record_reads']} x {size} B, decode_max_reads "
              f"{doc['decode_max_reads']} of {spec.num_layers * spec.top_k}")
        return mem, pool

    check("threshold", *_check_threshold(threshold))

    _check_process_fields("decode-full", decode_full[1], decode=True)
    _check_process_fields("decode-streamed", decode_streamed[1], decode=True)
    _check_process_fields("ttft-2048-full", ttft_2048[1], decode=False)
    _check_process_fields("ttft-8192-full", ttft_8192[1], decode=False)

    _, pool_full = process("decode-full", decode_full[1], "full")
    _, pool_streamed = process("decode-streamed", decode_streamed[1], "streamed")
    process("ttft-2048-full", ttft_2048[1], "full")
    process("ttft-8192-full", ttft_8192[1], "full")

    num_records = qwen4_artifact.num_records(spec)
    chunks = expected_chunks(spec)
    # The owner re-anchored the unlock and coverage bars on 2026-12-10 (decision record
    # familias-qwen4-serving-bar-reanchor): the binding part is what a fixed prompt set can
    # prove about the pool itself. Per-layer saturation depends on which experts the frozen
    # prompts activate (9,726 of 10,240 in the first window: routing is skewed), so it is
    # reported as informational routing coverage, not judged here; the routing-dispersion
    # calibration slice owns that measurement.
    for name, doc in (("decode-full", decode_full[1]), ("ttft-2048-full", ttft_2048[1]),
                      ("ttft-8192-full", ttft_8192[1])):
        observed = doc["pool_observed"]
        pool = doc["pool"]
        unlock = (observed["records"] == num_records
                  and observed["group_experts"] == spec.num_experts)
        check(f"unlock:{name}", unlock,
              f"records {observed['records']}, group {observed['group_experts']}, "
              f"max_layer_resident {pool['max_layer_resident']}")
        routing = (f"max_layer_resident {pool['max_layer_resident']} of "
                   f"{spec.num_experts}, unique {doc['unique_records']} of {num_records}: "
                   "frozen-prompt routing coverage, informational; per-layer saturation is "
                   "owned by the routing-dispersion calibration")
        check(f"routing_coverage:{name}", True, routing)
    for name, doc in (("decode-full", decode_full[1]), ("ttft-8192-full", ttft_8192[1])):
        doc_pool = doc["pool"]
        coverage = doc["chunks_touched"] == chunks
        check(f"coverage:{name}", coverage,
              f"chunks_touched {doc['chunks_touched']} of {chunks}, "
              f"max_layer_resident {doc_pool['max_layer_resident']}")

    warm_rows = []
    for name, doc, profile in (("decode-full", decode_full[1], "full"),
                               ("decode-streamed", decode_streamed[1], "streamed")):
        warm_ok = True
        detail = []
        for prompt in doc["prompts"]:
            first = prompt["reps"][0]
            if first["greedy_sha256"] != ids_sha256(first["greedy_ids"]):
                warm_ok = False
                detail.append(f"{prompt['id']}: greedy_sha256 does not recompute")
            for rep in prompt["reps"][1:]:
                warm_rows.append((profile, prompt["id"], rep))
                same = rep["greedy_ids"] == first["greedy_ids"]
                if profile == "full":
                    quiet = (rep["pool"]["misses"] == 0 and rep["pool"]["record_reads"] == 0
                             and rep["pool"]["hit_rate"] == 1.0)
                else:
                    quiet = True
                if not same:
                    warm_ok = False
                    detail.append(f"{prompt['id']} rep {rep['rep']}: greedy ids differ from rep 0")
                if not quiet:
                    warm_ok = False
                    detail.append(f"{prompt['id']} rep {rep['rep']}: a warm rep re-reads "
                                  f"{rep['pool']['record_reads']} records")
        check(f"warm:{name}", warm_ok, "; ".join(detail))

    for name, doc in (("ttft-2048-full", ttft_2048[1]), ("ttft-8192-full", ttft_8192[1])):
        warm_ok = True
        detail = []
        rep0 = doc["reps"][0]
        for rep in doc["reps"][1:]:
            quiet = (rep["pool"]["misses"] == 0 and rep["pool"]["record_reads"] == 0
                     and rep["pool"]["hit_rate"] == 1.0)
            if rep["first_token"] != rep0["first_token"]:
                warm_ok = False
                detail.append(f"{name} rep {rep['rep']}: first token differs from rep 0")
            if not quiet:
                warm_ok = False
                detail.append(f"{name} rep {rep['rep']}: a warm rep re-reads "
                              f"{rep['pool']['record_reads']} records")
        check(f"warm:{name}", warm_ok, "; ".join(detail))
        no_reread = (doc["pool"]["evictions"] == 0
                     and doc["pool"]["record_reads"] == doc["unique_records"]
                     <= num_records)
        check(f"no_reread:{name}", no_reread,
              f"evictions {doc['pool']['evictions']}, record_reads "
              f"{doc['pool']['record_reads']}, unique {doc['unique_records']}")

    no_reread_full = (pool_full["evictions"] == 0
                      and pool_full["record_reads"] == decode_full[1]["unique_records"]
                      <= num_records)
    check("no_reread:decode-full", no_reread_full,
          f"evictions {pool_full['evictions']}, record_reads {pool_full['record_reads']}, "
          f"unique {decode_full[1]['unique_records']}")
    streamed_capacity = cfgs["streamed"].pool_records
    lru = (pool_streamed["evictions"] > 0
           and pool_streamed["evictions"] == max(0, pool_streamed["misses"] - streamed_capacity)
           and decode_streamed[1]["chunks_touched"] == chunks)
    check("lru:decode-streamed", lru,
          f"evictions {pool_streamed['evictions']}, misses {pool_streamed['misses']}, "
          f"capacity {streamed_capacity}, chunks_touched "
          f"{decode_streamed[1]['chunks_touched']} of {chunks}")

    effort_ok = all(doc[1]["toolcall_effort"] == sv.SERVING_TOOLCALL_EFFORT
                    for doc in (decode_full, decode_streamed))
    check("effort_pin", effort_ok, "toolcall_effort must be high in every decode process")

    prompts_full = {p["id"]: p for p in decode_full[1]["prompts"]}
    prompts_streamed = {p["id"]: p for p in decode_streamed[1]["prompts"]}
    for name, doc in (("decode-full", decode_full[1]), ("decode-streamed", decode_streamed[1])):
        ids = sorted(p["id"] for p in doc["prompts"])
        if ids != sorted(DECODE_PROMPT_IDS):
            raise Refused(f"{name}: prompt ids {ids} are not the frozen set "
                          f"{sorted(DECODE_PROMPT_IDS)}: extra or missing prompts")
        method = _required(doc, name, "method")
        if method.get("cold_reps") != 1 or method.get("warm_reps") != reps:
            raise Refused(f"{name}: method cold_reps/warm_reps "
                          f"{method.get('cold_reps')}/{method.get('warm_reps')} is not "
                          f"1 cold plus {reps} warm")
        for prompt in doc["prompts"]:
            if len(prompt["reps"]) != 1 + reps:
                raise Refused(f"{name}: {prompt['id']} holds {len(prompt['reps'])} reps, "
                              f"need 1 cold plus {reps} warm")
    invariance_ok, inv_detail = True, []
    for sid in prompts_full:
        if sid not in prompts_streamed:
            invariance_ok = False
            inv_detail.append(f"{sid}: missing in decode-streamed")
            continue
        for rep in range(len(prompts_full[sid]["reps"])):
            a = _greedy_of(prompts_full[sid], rep)
            b = _greedy_of(prompts_streamed[sid], rep)
            if a != b:
                invariance_ok = False
                fork = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                            min(len(a or []), len(b or [])))
                inv_detail.append(f"{sid} rep {rep}: first fork at token {fork}")
    check("pool_invariance", invariance_ok, "; ".join(inv_detail))

    tool_high = prompts_full.get("tool-high")
    control_ok, control_detail = True, []
    if tool_high is None:
        control_ok = False
        control_detail.append("tool-high is missing in decode-full")
    elif control_prompt != tool_high["prompt_sha256"]:
        control_ok = False
        control_detail.append(
            f"the control prompt identity {control_prompt} (free-p00-high.json, prompt "
            f"identity only) != bench {tool_high['prompt_sha256']}: not the certified prompt")
    else:
        for name, prompts in (("decode-full", prompts_full),
                              ("decode-streamed", prompts_streamed)):
            row = prompts.get("tool-high")
            if row is None:
                control_ok = False
                control_detail.append(f"tool-high is missing in {name}")
                continue
            got = _greedy_of(row, 0) or []
            prefix = got[:len(control_gen)]
            if prefix != control_gen:
                control_ok = False
                fork = next((i for i, (x, y) in enumerate(zip(prefix, control_gen)) if x != y),
                            len(prefix))
                control_detail.append(
                    f"{name}: greedy fork at token {fork} against the engine generation "
                    f"recorded in {Path(args.control).name} at the certified configuration "
                    "pool 255 group 255")
    if not control_ok:
        # A control mismatch means the evidence is not the certified configuration: refuse
        # (exit 2), name the reversal clause, and never empty-and-repeat inside one phase.
        raise Refused("certified_numerics: " + "; ".join(control_detail)
                      + ": triggers the reversal clause of "
                      "familias-qwen4-toolcall-acceptance.md")
    check("certified_numerics", True,
          "the tool-high greedy prefix matches the engine free-p00-high generation of "
          "engine-free.json at the certified configuration pool 255 group 255; "
          "free-p00-high.json pins the prompt identity only")

    finite_ok = True
    finite_detail = []
    decode_timing = ("decode_tok_s", "prefill_s", "median_step_ms", "p90_step_ms")
    for name, doc in (("decode-full", decode_full[1]), ("decode-streamed", decode_streamed[1]),
                      ("ttft-2048-full", ttft_2048[1]), ("ttft-8192-full", ttft_8192[1])):
        rows = []
        if "prompts" in doc:
            for prompt in doc["prompts"]:
                rows.extend(prompt["reps"])
        else:
            rows.extend(doc["reps"])
        for row in rows:
            tokens = row.get("greedy_ids", [row.get("first_token")])
            if not row.get("finite") or any(not isinstance(t, int)
                                            or not 0 <= t < spec.vocab_size for t in tokens):
                finite_ok = False
                finite_detail.append(f"{name}: a logit row or token id is not finite or in "
                                     f"[0, {spec.vocab_size})")
            fields = decode_timing if "greedy_ids" in row else ("ttft_s",)
            for field in fields:
                value = row.get(field)
                if not isinstance(value, (int, float)) or isinstance(value, bool) \
                        or not math.isfinite(value):
                    finite_ok = False
                    finite_detail.append(f"{name}: {field} is not finite")
            subs = row.get("sub_block_s")
            if subs is not None and (not isinstance(subs, list)
                                     or any(not isinstance(v, (int, float))
                                            or isinstance(v, bool) or not math.isfinite(v)
                                            for v in subs)):
                finite_ok = False
                finite_detail.append(f"{name}: sub_block_s is not finite")
    check("finite", finite_ok, "; ".join(finite_detail) if finite_detail else
          "every timing and logit row is finite and every token id is in "
          f"[0, {spec.vocab_size})")

    warm_tok_s = [rep["decode_tok_s"] for p in decode_full[1]["prompts"]
                  for rep in p["reps"][1:]]
    warm_median = statistics.median(warm_tok_s) if warm_tok_s else 0.0
    cold_8k = ttft_8192[1]["reps"][0]["ttft_s"]
    streamed_tok_s = [rep["decode_tok_s"] for p in decode_streamed[1]["prompts"]
                      for rep in p["reps"][1:]]
    streamed_median = statistics.median(streamed_tok_s) if streamed_tok_s else 0.0
    last_rep = decode_streamed[1]["prompts"][-1]["reps"][-1]
    performance = {
        "warm_decode_full_median_tok_s": warm_median,
        "warm_decode_full_target_tok_s": DECODE_TARGET_TOK_S,
        "warm_decode_full_target_met": bool(warm_median >= DECODE_TARGET_TOK_S),
        "cold_ttft_8192_full_s": cold_8k,
        "cold_ttft_8192_target_s": TTFT_8K_TARGET_S,
        "cold_ttft_8192_target_met": bool(cold_8k <= TTFT_8K_TARGET_S),
        "streamed_decode_warm_median_tok_s": streamed_median,
        "streamed_decode_last_hit_rate": last_rep["pool"]["hit_rate"],
        "informational": ("the performance targets are reported against the pre-registered "
                          "spec rows and never change the verdict"),
    }

    verdict = "PASS" if not failures else "FAIL"
    first = failures[0] if failures else None
    summary = {"label": LABEL, "verdict": verdict, "first_failure": first,
               "checks": checks, "performance": performance,
               "bars": {"neighbor_limit_mib": NEIGHBOR_LIMIT_MIB, "floor_bytes": FLOOR,
                        "threshold_cases": len(threshold.get("cases") or []),
                        "control_capture": CONTROL_CAPTURE,
                        "control_prompt_capture": CONTROL_PROMPT_CAPTURE},
               "processes": [p[0] for p in (decode_full, decode_streamed, ttft_2048, ttft_8192)]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "bench-summary.json", summary)
    lines = [f"# {LABEL}", "",
             f"Verdict: {verdict}" + (f" ({first})" if first else ""), "",
             "| check | ok | detail |", "|---|---|---|"]
    for name, c in sorted(checks.items()):
        lines.append(f"| {name} | {c['ok']} | {c['detail'].replace('|', '/')} |")
    lines += ["",
              f"Qwen4 25-chunk warm decode {warm_median:.2f} tok/s (target >= "
              f"{DECODE_TARGET_TOK_S:.1f}, met: {performance['warm_decode_full_target_met']}, "
              "median of 15 warm repetitions across 3 fixed prompts, 128 new tokens, 32K "
              "window, batch 1).",
              f"Qwen4 cold 8K TTFT {cold_8k:.2f} s (target <= {TTFT_8K_TARGET_S:.1f}, met: "
              f"{performance['cold_ttft_8192_target_met']}, 8,192 tokens, empty 25-chunk pool "
              "in a fresh container, sub-block 1024).",
              "Qwen4 pool 10,240 records across 25 chunks, 0 evictions, 0 warm re-reads.",
              f"INFO streamed 14-chunk profile: warm median {streamed_median:.2f} tok/s, "
              f"last-rep hit rate {last_rep['pool']['hit_rate']:.3f}."]
    (out / "bench-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "verdict.json", {"rc": RC_OK if verdict == "PASS" else RC_FAIL,
                                      "verdict": verdict, "first_failure": first})
    print(f"bench: {verdict}" + (f" ({first})" if first else ""))
    return RC_OK if verdict == "PASS" else RC_FAIL


# --- record ---------------------------------------------------------------------------------------
def _gib(n) -> str:
    return f"{n / (1 << 30):.2f} GiB"


def cmd_record(args) -> int:
    capture = Path(args.capture)
    summary = read_json(capture / "bench-summary.json")
    verdict = read_json(capture / "verdict.json")
    env = read_json(capture / "env.json")
    cap_id = Path(args.cap_rel.rstrip("/")).name
    perf = summary["performance"]
    if args.log_line:
        print(f"- {args.date} Qwen4 serving bench: record {LABEL}, verdict "
              f"{summary['verdict']}, capture {cap_id}; Qwen4 25-chunk warm decode "
              f"{perf['warm_decode_full_median_tok_s']:.2f} tok/s, Qwen4 cold 8K TTFT "
              f"{perf['cold_ttft_8192_full_s']:.2f} s, Qwen4 pool 10,240 records across 25 "
              f"chunks, 0 evictions, 0 warm re-reads; the streamed 14-chunk profile decodes at "
              f"{perf['streamed_decode_warm_median_tok_s']:.2f} tok/s with last-rep hit rate "
              f"{perf['streamed_decode_last_hit_rate']:.3f}.")
        return RC_OK
    backend = gc.backend_line(env) + (f", image {args.image_digest}" if args.image_digest else "")
    lines = [f"# {LABEL}: the Qwen4 pool unlock measured next to the resident neighbor",
             f"Date: {args.date}",
             f"Capture: {args.cap_rel.rstrip('/')}/",
             "Command: the steps of tools/amd/bench_chain_qwen4.sh, as written in "
             "tools/amd/SERVING-BENCH-WINDOW.md",
             backend,
             "",
             "| check | ok | detail |", "|---|---|---|"]
    for name, check in sorted(summary["checks"].items()):
        detail = check["detail"].replace("|", "/")
        lines.append(f"| {name} | {check['ok']} | {detail} |")
    lines += ["",
              f"Qwen4 25-chunk warm decode {perf['warm_decode_full_median_tok_s']:.2f} tok/s "
              f"(target >= {perf['warm_decode_full_target_tok_s']:.1f}, "
              f"met: {perf['warm_decode_full_target_met']}, median of 15 warm repetitions "
              f"across 3 fixed prompts, 128 new tokens, 32K window, batch 1).",
              f"Qwen4 cold 8K TTFT {perf['cold_ttft_8192_full_s']:.2f} s (target <= "
              f"{perf['cold_ttft_8192_target_s']:.1f}, met: {perf['cold_ttft_8192_target_met']}, "
              f"8,192 tokens, empty 25-chunk pool in a fresh container, sub-block 1024).",
              "Qwen4 pool 10,240 records across 25 chunks, 0 evictions, 0 warm re-reads "
              "(peak GTT and guard headroom in the checks table).",
              f"INFO streamed 14-chunk profile: warm median "
              f"{perf['streamed_decode_warm_median_tok_s']:.2f} tok/s, last-rep hit rate "
              f"{perf['streamed_decode_last_hit_rate']:.3f}; cold pool means an empty "
              "ExpertPool in a fresh container process, and the host page cache may be warm "
              "within a window."]
    if verdict["verdict"] == "PASS":
        reason = ("every binding bar holds: the guard envelope, the full-pool unlock, the "
                  "ledger and loader integrity, zero unexplained re-reads, the tool-calling "
                  "effort pin, pool-size invariance and the certified-numerics control "
                  "against the tool-calling gate's v2 capture")
    else:
        reason = f"first failure {summary['first_failure']}"
    lines += ["", f"Verdict: {verdict['verdict']} — {reason}"]
    print("\n".join(lines))
    return RC_OK


# --- main -----------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    pr = sub.add_parser("prompts")
    pr.add_argument("--wikitext-dir", required=True)
    pr.add_argument("--code-file", required=True)
    pr.add_argument("--out-decode", required=True)
    pr.add_argument("--out-ttft", required=True)
    th = sub.add_parser("threshold")
    th.add_argument("--out", required=True)
    de = sub.add_parser("decode")
    gc.add_engine_args(de)
    de.add_argument("--profile", choices=sv.SERVING_PROFILES, required=True)
    de.add_argument("--prompts", required=True)
    tt = sub.add_parser("ttft")
    gc.add_engine_args(tt)
    tt.add_argument("--profile", choices=sv.SERVING_PROFILES, required=True)
    tt.add_argument("--prompt-id", choices=("ttft-2048", "ttft-8192"), required=True)
    tt.add_argument("--prompts", required=True)
    ju = sub.add_parser("judge")
    ju.add_argument("--threshold", required=True)
    ju.add_argument("--decode-full", required=True)
    ju.add_argument("--decode-streamed", required=True)
    ju.add_argument("--ttft-2048", required=True)
    ju.add_argument("--ttft-8192", required=True)
    ju.add_argument("--control", required=True)
    ju.add_argument("--control-prompt", required=True)
    ju.add_argument("--out", required=True)
    re = sub.add_parser("record")
    re.add_argument("--capture", required=True)
    re.add_argument("--cap-rel", required=True)
    re.add_argument("--date", required=True)
    re.add_argument("--image-digest", default=None)
    re.add_argument("--log-line", action="store_true")
    return parser


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES, environ=None,
         decode_new=DECODE_NEW_TOKENS, reps=WARM_REPS, wikitext_sha256=None) -> int:
    import os
    environ = os.environ if environ is None else environ
    try:
        args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else RC_REFUSED
    try:
        if args.command == "plan":
            return cmd_plan(args, spec)
        if args.command == "prompts":
            return cmd_prompts(args, spec, wikitext_sha256=wikitext_sha256)
        if args.command == "threshold":
            return cmd_threshold(args, spec)
        if args.command == "decode":
            return cmd_decode(args, spec, chunk_bytes, environ, decode_new=decode_new,
                              reps=reps)
        if args.command == "ttft":
            return cmd_ttft(args, spec, chunk_bytes, environ, reps=reps)
        if args.command == "judge":
            return cmd_judge(args, spec, environ, reps=reps)
        return cmd_record(args)
    except Refused as e:
        print(f"bench: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())

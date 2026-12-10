#!/usr/bin/env python3
"""Diagnostic ablation of the two decisive tool-calling divergences of Qwen4 (records only).

The v2 gate closed FAIL on `tf-p07-off` (logits row 692) and `free-p20-off` (row 703). Two advisories
(audit/RECOMENDACION-gcarbon-punto7.md, audit/RECOMENDACION-k31-punto7.md) ask for a measurement of
where the displacement comes from before the owner's acceptance record closes the reversal clause of
db/records/decisions/familias-qwen4-toolcall-gate-v2.md. This tool scores the same two sequences under
different numerics and writes the top-2 evidence of every position. It decides nothing, sets no
threshold and touches neither the v2 rule nor the gates.

Subcommands: `plan`, `ref` and `judge` (no torch), `gpu` and `quant8` (torch, inside the window).
  ref     the numpy fp64 reference engine over the real artifact
  gpu     the torch backend in four variants: prefill, decode, and both with the routing weights
          rounded through bf16 (`weights_bf16`)
  quant8  the same engine with the routed experts re-quantized in memory from the 6-bit record to
          8-bit g64 (no new artifact): prefill and decode, plus an optional dense control
  judge   one comparison table per decisive position over the variant files and the bf16 oracle probe

The two sequences come from the gate's own inputs: the payloads `gate_toolcall_qwen4.py prompts`
writes and the `engine-tf.json` / `engine-free.json` of the v2 capture. `free-p20-off` is the prompt
followed by the tokens the engine generated. Nothing here reads a clock.

Exit codes: 0 ok, 1 an unexpected error, 2 an input or environment refusal, 75 the memory guard
refused, 76 the memory guard cut.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import gate_toolcall_qwen4 as gt  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_artifact  # noqa: E402
from slotstream_spark.model.families import qwen4_ref_ops as ref_ops  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402

LABEL = "familias-qwen4-ablation-toolcall"
FORMAT = "ablation-qwen4-v1"
# The two decisive positions of the archived v2 verdict (db/records/decisions/familias-qwen4-toolcall-gate-v2.md,
# db/records/measurements/familias-qwen4-gate-toolcall-v2.md): the logits row, the teacher-forced pair and
# the free-run pair of the same prompt. Rows are the probe's `position` (row r predicts token r + 1).
TARGET_SPECS = {
    "tf-p07-off": {"row": 692, "tf": "tf-p07-off", "free": "free-p07-off"},
    "free-p20-off": {"row": 703, "tf": "tf-p20-off", "free": "free-p20-off"},
}
GPU_VARIANTS = ("gpu-prefill", "gpu-decode", "gpu-prefill-bf16w", "gpu-decode-bf16w")
QUANT8_VARIANTS = ("quant8-prefill", "quant8-decode")
CONTROL_VARIANTS = ("dense-prefill", "dense-decode")
VARIANT_ORDER = ("ref-fp64",) + GPU_VARIANTS + QUANT8_VARIANTS + CONTROL_VARIANTS
REQUANT_BITS = 8                      # the brief: 8-bit
REQUANT_GROUP = 64                    # the brief: g64 (the artifact's own group size)
QUANT8_POOL_RECORDS = 64              # the dense fp32 copy of one record is 12 MiB: 64 records fit the allowance
REF_EXPERT_CACHE = 288                # fp64 records kept by the reference engine (one layer holds up to 256)
REF_BLOCK = 1024                      # one block holds the whole sequence: the expert cache stays warm per layer
REF_ALLOWANCE_BYTES = 4 << 30
RC_OK, RC_FAIL, RC_REFUSED, RC_GUARD, RC_CUT = gc.RC_OK, gc.RC_FAIL, gc.RC_REFUSED, gc.RC_GUARD, gc.RC_CUT
Refused = gc.Refused


# --- pure helpers ---------------------------------------------------------------------------------
def _lcp(a, b) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def row_record(position, z, paths=None) -> dict:
    """The top-2 evidence of one logits row (float64): top1 (first maximal id), top2, z1, z2, margin,
    max_abs_z, the argmax id and, for every path that emitted a token here, that token's logit."""
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    i1 = int(np.argmax(z))
    rest = z.copy()
    rest[i1] = -np.inf
    i2 = int(np.argmax(rest))
    rec = {"position": int(position), "top1": i1, "top2": i2, "z1": float(z[i1]), "z2": float(z[i2]),
           "margin": float(z[i1] - z[i2]), "max_abs_z": float(np.abs(z).max()), "argmax": i1}
    if paths:
        rec["path_logits"] = {name: {"token": int(t), "logit": float(z[int(t)])}
                              for name, t in sorted(paths.items())}
    return rec


def requant_groups(values, *, group=REQUANT_GROUP, bits=REQUANT_BITS) -> np.ndarray:
    """Affine re-quantization along the last axis, group by group: scale (max - min) / (2**bits - 1)
    and zero-point min kept in float, codes rounded half to even, then dequantized back. float64
    twin of the torch formula the quant8 backend runs on the device. A constant group stays exact."""
    v = np.asarray(values, dtype=np.float64)
    r, k = v.shape
    if k % group:
        raise ValueError(f"k ({k}) must be a multiple of the group ({group})")
    g = v.reshape(r, k // group, group)
    lo, hi = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    levels = float(2 ** bits - 1)
    scale = (hi - lo) / levels
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.round((g - lo) / safe), 0, levels)
    return (q * safe + lo).reshape(r, k)


def build_targets(tf_payload, free_payload, eng_tf_rows, eng_free_rows, specs=None) -> dict:
    """-> {id: target}. A target holds the scored `ids`, the decisive `row`, `prefill_len` (the prompt
    the decode variants prefill) and the token each engine path emitted per row, valid only while that
    path saw the same context (`paths[name] = {row: token}`). Every refusal names its input."""
    specs = TARGET_SPECS if specs is None else specs
    per = tf_payload["meta"].get("per_sequence") or {}
    out = {}
    for sid, cfg in specs.items():
        tf_ids = tf_payload["sequences"].get(cfg["tf"])
        prompt = free_payload["sequences"].get(cfg["free"])
        if tf_ids is None or prompt is None:
            raise Refused(f"{sid}: the payloads lack {cfg['tf']} or {cfg['free']}")
        if cfg["tf"] not in eng_tf_rows or cfg["free"] not in eng_free_rows:
            raise Refused(f"{sid}: the engine captures lack {cfg['tf']} or {cfg['free']}")
        gen = [int(t) for t in eng_free_rows[cfg["free"]]["gen_ids"]]
        free_ids = [int(t) for t in prompt] + gen
        if sid.startswith("tf-"):
            ids = [int(t) for t in tf_ids]
            if cfg["tf"] not in per:
                raise Refused(f"{sid}: no block range in the sequences meta")
            prefill_len = len(prompt) if ids[:len(prompt)] == [int(t) for t in prompt] else per[cfg["tf"]]["block"][0]
        elif sid.startswith("free-"):
            ids, prefill_len = free_ids, len(prompt)
        else:
            raise Refused(f"{sid}: a target id starts with tf- or free-")
        row = cfg["row"]
        if not (2 <= prefill_len <= len(ids) - 1) or not (prefill_len - 1 <= row <= len(ids) - 2):
            raise Refused(f"{sid}: row {row} is outside the scored rows {prefill_len - 1}..{len(ids) - 2}")
        b0, b1 = per[cfg["tf"]]["block"] if cfg["tf"] in per else (0, 0)
        tf_tokens = {b0 - 1 + k: int(t) for k, t in enumerate(eng_tf_rows[cfg["tf"]]["argmax_block"])}
        tf_lcp = _lcp(ids, [int(t) for t in tf_ids])
        free_tokens = {len(prompt) - 1 + j: t for j, t in enumerate(gen)}
        free_lcp = _lcp(ids, free_ids)
        paths = {"engine_tf": {r: t for r, t in tf_tokens.items() if r + 1 <= tf_lcp},
                 "engine_free": {r: t for r, t in free_tokens.items() if r + 1 <= free_lcp}}
        if row not in paths["engine_tf"] and row not in paths["engine_free"]:
            raise Refused(f"{sid}: no engine path emitted a token at row {row} over this context")
        out[sid] = {"id": sid, "ids": ids, "row": row, "prefill_len": int(prefill_len), "paths": paths,
                    "rec_start": int(prefill_len) - 1}
    return out


def path_tokens(target, row) -> dict:
    return {name: toks[row] for name, toks in target["paths"].items() if row in toks}


def _ids_sha(ids) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([int(t) for t in ids]).encode()).hexdigest()


def target_doc(target, rows) -> dict:
    return {"id": target["id"], "length": len(target["ids"]), "sha256_ids": _ids_sha(target["ids"]),
            "prefill_len": target["prefill_len"], "decisive_row": target["row"],
            "path_tokens_at_decisive_row": path_tokens(target, target["row"]), "rows": rows}


# --- scoring drivers (no torch: they take any engine with the gate engine's surface) ---------------
def score_prefill(engine, target, *, sub, emit) -> None:
    """Prefill the whole sequence in gate-style sub-blocks and emit the rows `rec_start..len-2`."""
    ids, last = target["ids"], len(target["ids"]) - 2
    engine.reset()
    start = 0
    for length in gc.plan_blocks(len(ids), sub):
        logits = engine.forward(ids[start:start + length])
        for k in range(logits.shape[0]):
            row = start + k
            if target["rec_start"] <= row <= last:
                emit(row, logits[k])
        start += length


def score_decode(engine, target, *, sub, emit) -> None:
    """Prefill `prefill_len` tokens, then feed the rest one token at a time (teacher-forced), the
    engine-free path: emits the same rows as `score_prefill`."""
    ids, n, last = target["ids"], target["prefill_len"], len(target["ids"]) - 2
    engine.reset()
    start, logits = 0, None
    for length in gc.plan_blocks(n, sub):
        logits = engine.forward(ids[start:start + length])
        start += length
    emit(n - 1, logits[-1])
    for pos in range(n, last + 1):
        emit(pos, engine.decode_step(ids[pos]))


def run_variant(engine, targets, mode, *, sub, release=None, checkpoint=None) -> dict:
    """-> {id: target_doc} of one variant (`mode` prefill or decode)."""
    scorer = {"prefill": score_prefill, "decode": score_decode}[mode]
    docs = {}
    for sid, target in targets.items():
        rows = []

        def emit(row, z, target=target, rows=rows):
            rows.append(row_record(row, z, path_tokens(target, row)))

        scorer(engine, target, sub=sub, emit=emit)
        if release is not None:
            release()
        if checkpoint is not None:
            checkpoint(sid)
        docs[sid] = target_doc(target, rows)
    return docs


def variant_file(out, variant) -> Path:
    return Path(out) / f"{variant}.json"


def write_variant(out, variant, kind, docs, config, extra=None) -> None:
    doc = {"format": FORMAT, "label": LABEL, "kind": kind, "variant": variant, "status": "ok",
           "config": config, "targets": docs}
    doc.update(extra or {})
    pack_qwen4.atomic_write_json(variant_file(out, variant), doc)


# --- plan -----------------------------------------------------------------------------------------
def quant8_pool(spec) -> int:
    return min(QUANT8_POOL_RECORDS, spec.num_experts - 1)


def quant8_need(spec) -> tuple:
    """-> (need, dense_mib): the declared memory of the quant8 run and the fp32 dense copy of its pool."""
    cfg = gc.engine_config(spec)
    pool = quant8_pool(spec)
    need = rt.need_bytes(spec, window=spec.serving_window, pool_records=pool, prefill_chunk=cfg["prefill_chunk"])
    dense = pool * 3 * spec.moe_intermediate * spec.hidden_size * 4
    return need, dense >> 20


def ref_budget(spec) -> int:
    cache = REF_EXPERT_CACHE * 3 * spec.moe_intermediate * spec.hidden_size * 8
    logits = 2 * REF_BLOCK * spec.vocab_size * 8
    return cache + logits + REF_ALLOWANCE_BYTES


def cmd_plan(args, spec) -> int:
    need = gc.need_for(spec)
    need8, dense_mib = quant8_need(spec)
    print(json.dumps({
        "label": LABEL, "format": FORMAT, "targets": TARGET_SPECS,
        "variants": {"ref": ["ref-fp64"], "gpu": list(GPU_VARIANTS), "quant8": list(QUANT8_VARIANTS),
                     "quant8_control": list(CONTROL_VARIANTS)},
        "requant": {"bits": REQUANT_BITS, "group": REQUANT_GROUP},
        "gpu": {"engine_config": gc.engine_config(spec), "budget": need,
                "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + need["peak_bytes"],
                "gate_own_device_mib": gc.gate_own_device_mib(spec, need)},
        "quant8": {"pool_records": quant8_pool(spec), "dense_pool_mib": dense_mib, "budget": need8,
                   "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + need8["peak_bytes"],
                   "own_device_mib": gc.gate_own_device_mib(spec, need8) + dense_mib},
        "ref": {"expert_cache_records": REF_EXPERT_CACHE, "block": REF_BLOCK, "budget_bytes": ref_budget(spec),
                "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + ref_budget(spec)},
        "neighbor_limit_mib": gc.NEIGHBOR_LIMIT_MIB}, sort_keys=True))
    return RC_OK


# --- inputs ---------------------------------------------------------------------------------------
def load_inputs(args, spec) -> dict:
    tf_payload = gt._read_payload(args.tf, spec)
    free_payload = gt._read_payload(args.free, spec)
    eng_tf, eng_free = gt._read_json(args.engine_tf), gt._read_json(args.engine_free)
    for name, doc in (("engine-tf", eng_tf), ("engine-free", eng_free)):
        if doc.get("status") != "ok":
            raise Refused(f"{name} is not status ok")
    return build_targets(tf_payload, free_payload, gt._by_id(eng_tf["rows"]), gt._by_id(eng_free["rows"]))


def add_input_args(parser) -> None:
    parser.add_argument("--tf", required=True, help="the teacher-forced payload of `gate_toolcall_qwen4.py prompts`")
    parser.add_argument("--free", required=True, help="the free-run payload of `gate_toolcall_qwen4.py prompts`")
    parser.add_argument("--engine-tf", required=True, help="engine-tf.json of the v2 capture")
    parser.add_argument("--engine-free", required=True, help="engine-free.json of the v2 capture")


def _refuse_existing(out, variants) -> None:
    for v in variants:
        if variant_file(out, v).exists():
            raise Refused(f"{variant_file(out, v).name} exists: a result is never overwritten")


# --- ref ------------------------------------------------------------------------------------------
def cmd_ref(args, spec, chunk_bytes, environ) -> int:
    from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
    targets = load_inputs(args, spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _refuse_existing(out, ("ref-fp64",))
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    guard = rt.NeighborGuard(args.meminfo, pack_qwen4.DM12_FLOOR_BYTES, ref_budget(spec), drm_root=args.drm_root)
    try:
        gc.neighbor_preflight(args.drm_root, guard.events)
        guard.preflight()
        try:
            engine = Qwen4RefEngine.open(args.artifact, spec, chunk_bytes=chunk_bytes,
                                         allow_buffered=args.allow_buffered, verify_hashes=not args.no_verify,
                                         expert_cache_records=REF_EXPERT_CACHE)
        except (OSError, ValueError, KeyError) as e:
            raise Refused(f"cannot open the artifact: {type(e).__name__}: {e}") from e
        docs = {}
        try:
            for sid, target in targets.items():
                docs[sid] = _ref_target(engine, target, guard)
        finally:
            engine.close()
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return smoke.guard_verdict(out, e, guard.events)
    write_variant(out, "ref-fp64", "ref", docs, {"engine": "Qwen4RefEngine", "dtype": "float64",
                                                 "block": REF_BLOCK, "expert_cache_records": REF_EXPERT_CACHE},
                  {"guard": gc.guard_summary(guard.events)})
    return RC_OK


def _ref_target(engine, target, guard) -> dict:
    ids, last = target["ids"], len(target["ids"]) - 2
    engine.reset()
    rows, start = [], 0
    fed = ids[:last + 1]                       # rows 0..last: the final token has no row to score
    while start < len(fed):
        chunk = fed[start:start + REF_BLOCK]
        logits = engine.forward(chunk)
        for k in range(logits.shape[0]):
            row = start + k
            if row >= target["rec_start"]:
                rows.append(row_record(row, logits[k], path_tokens(target, row)))
        start += len(chunk)
        guard.checkpoint(f"ref:{target['id']}@{start}")
    return target_doc(target, rows)


# --- gpu and quant8 -------------------------------------------------------------------------------
def make_quant8_backend_class():
    """The torch backend with the routed experts re-quantized in memory. Built lazily so this module
    imports without torch. `requant` False is the dense control (same dense compute, no re-quantization)."""
    import torch
    import torch.nn.functional as F
    from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend

    def _bf16_f32(bits):
        return torch.from_numpy((np.asarray(bits, dtype=np.uint32) << 16).view(np.float32))

    def requant_torch(values, group, bits):
        r, k = values.shape
        g = values.reshape(r, k // group, group)
        lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
        levels = float(2 ** bits - 1)
        scale = (hi - lo) / levels
        safe = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = torch.round((g - lo) / safe).clamp(0, levels)
        return (q * safe + lo).reshape(r, k)

    class Quant8Backend(TorchBackend):
        def __init__(self, device="cuda", *, requant=True):
            super().__init__(device)
            self.requant = bool(requant)
            self._dense = []

        def pool_alloc(self, records, words):
            self._dense = [None] * records
            return self._dense

        def pool_write(self, buffer, slot, words):
            spec, gs = self.spec, self.spec.group_size
            dense = []
            for proj in ("gate", "up", "down"):
                q, s, b = qwen4_artifact.decode_record(spec, np.asarray(words))[proj]
                qf = torch.from_numpy(q.astype(np.float32)).to(self.device)
                sf = _bf16_f32(s).to(self.device).repeat_interleave(gs, dim=1)
                bf = _bf16_f32(b).to(self.device).repeat_interleave(gs, dim=1)
                values = qf * sf + bf
                if self.requant:
                    values = requant_torch(values, REQUANT_GROUP, REQUANT_BITS)
                dense.append(values.contiguous())
            buffer[slot] = tuple(dense)

        def routed(self, x, slots_host, weights, buffer, start, end, *, decode):
            slots = np.asarray(slots_host)
            n, k = end - start, slots.shape[1]
            xs = (x[start].float().unsqueeze(0) if decode else x[start:end].float())
            w = weights[start:end].float()
            out_rows = torch.zeros((n, k, self.spec.hidden_size), dtype=torch.float32, device=self.device)
            for slot in sorted({int(s) for s in slots.reshape(-1) if s >= 0}):
                rows, ranks = np.nonzero(slots == slot)
                r = torch.from_numpy(rows).to(self.device)
                c = torch.from_numpy(ranks).to(self.device)
                gate, up, down = buffer[slot]
                xe = xs[r]
                a = F.silu(xe @ gate.T) * (xe @ up.T)
                if not decode:
                    a = a.to(torch.bfloat16).float()          # the prefill kernel keeps h in bf16
                out_rows[r, c] = (a @ down.T) * w[r, c].unsqueeze(-1)
            acc = torch.zeros((n, self.spec.hidden_size), dtype=torch.float32, device=self.device)
            for i in range(k):
                acc = acc + out_rows[:, i]
            return acc

    return Quant8Backend


def _open_engine(args, spec, chunk_bytes, environ, backend, cfg, need, extra_own_mib=0):
    """The gates' `open_engine` with an injected backend and config. -> (engine, raw, guard, need, env)."""
    from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
    from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = smoke.build_env(args, spec)
    env["block_m"] = gc.DECIDED_BLOCK_M
    try:
        smoke.write_env(out, env)
    except smoke.Refused as e:
        raise Refused(str(e)) from e
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    guard = rt.NeighborGuard(args.meminfo, pack_qwen4.DM12_FLOOR_BYTES, need["peak_bytes"], drm_root=args.drm_root,
                             own_device_mib=gc.gate_own_device_mib(spec, need) + extra_own_mib)
    try:
        gc.neighbor_preflight(args.drm_root, guard.events)
        try:
            raw = Qwen4Loader(args.artifact, spec, chunk_bytes=chunk_bytes, allow_buffered=args.allow_buffered)
        except (OSError, ValueError, KeyError) as e:
            raise Refused(f"cannot open the artifact: {type(e).__name__}") from e
        try:
            if not args.no_verify:
                failures = raw.verify_hashes()
                if failures:
                    raise Refused("artifact hashes differ: " + "; ".join(failures))
            engine = Qwen4Engine(backend, raw, pool_records=cfg["pool_records"], group_experts=cfg["group_experts"],
                                 prefill_chunk=cfg["prefill_chunk"], block_m=gc.DECIDED_BLOCK_M, guard=guard)
        except BaseException:
            raw.close()
            raise
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        e.guard_events = guard.events
        raise
    return engine, raw, guard, need, env


def _run_engine_variants(args, spec, chunk_bytes, environ, kind, plan) -> int:
    """`plan` = [(variant, mode, setup)], `setup(backend)` flips the backend switches. One engine load
    serves every variant; each variant file is written when its variant ends and never overwritten."""
    if args.backend != "torch":
        raise Refused("the ablation runs on the torch backend only")
    problems = smoke.torch_refusals(environ)
    if problems:
        raise Refused("; ".join(problems))
    targets = load_inputs(args, spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _refuse_existing(out, [p[0] for p in plan])
    backend, cfg, need, extra = _backend_for(kind, args, spec)
    try:
        engine, raw, guard, need, env = _open_engine(args, spec, chunk_bytes, environ, backend, cfg, need, extra)
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return smoke.guard_verdict(out, e, getattr(e, "guard_events", []))
    sub = min(gc.GATE_SUB_BLOCK, engine.prefill_chunk)
    try:
        for variant, mode, setup in plan:
            setup(engine.backend)
            docs = run_variant(engine, targets, mode, sub=sub, release=lambda: gt._release("torch"),
                               checkpoint=lambda sid, v=variant: guard.checkpoint(f"{v}:{sid}"))
            write_variant(out, variant, kind, docs, {**cfg, "mode": mode, "backend": "torch",
                                                     "block_m": gc.DECIDED_BLOCK_M, **_switches(engine.backend)},
                          {"guard": gc.guard_summary(guard.events),
                           "device_max_reserved_bytes": gc.device_peak("torch")})
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return smoke.guard_verdict(out, e, guard.events)
    except Exception as e:
        pack_qwen4.atomic_write_json(out / f"{kind}-error.json", {
            "label": LABEL, "status": "error", "error_class": type(e).__name__, "guard_events": guard.events})
        print(f"ablation: the engine stopped on {type(e).__name__}", file=sys.stderr)
        return RC_FAIL
    finally:
        raw.close()


def _switches(backend) -> dict:
    return {"weights_bf16": bool(getattr(backend, "weights_bf16", False)),
            "requant": (f"g{REQUANT_GROUP}x{REQUANT_BITS}" if getattr(backend, "requant", None) else
                        ("none" if hasattr(backend, "requant") else "6bit-kernels"))}


def _backend_for(kind, args, spec):
    if kind == "gpu":
        from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend
        return TorchBackend("cuda"), gc.engine_config(spec), gc.need_for(spec), 0
    cls = make_quant8_backend_class()
    need, dense_mib = quant8_need(spec)
    cfg = {"pool_records": quant8_pool(spec), "group_experts": quant8_pool(spec),
           "prefill_chunk": gc.engine_config(spec)["prefill_chunk"]}
    return cls("cuda", requant=True), cfg, need, dense_mib


def _set(**switches):
    def setup(backend):
        for key, value in switches.items():
            setattr(backend, key, value)
    return setup


def cmd_gpu(args, spec, chunk_bytes, environ) -> int:
    plan = [("gpu-prefill", "prefill", _set(weights_bf16=False)), ("gpu-decode", "decode", _set(weights_bf16=False)),
            ("gpu-prefill-bf16w", "prefill", _set(weights_bf16=True)),
            ("gpu-decode-bf16w", "decode", _set(weights_bf16=True))]
    return _run_engine_variants(args, spec, chunk_bytes, environ, "gpu", plan)


def cmd_quant8(args, spec, chunk_bytes, environ) -> int:
    plan = [("quant8-prefill", "prefill", _set(requant=True)), ("quant8-decode", "decode", _set(requant=True))]
    if args.with_control:
        plan += [("dense-prefill", "prefill", _set(requant=False)), ("dense-decode", "decode", _set(requant=False))]
    return _run_engine_variants(args, spec, chunk_bytes, environ, "quant8", plan)


# --- judge ----------------------------------------------------------------------------------------
def _read_variant(path) -> dict:
    doc = gt._read_json(path)
    if doc.get("format") != FORMAT or doc.get("status") != "ok" or not isinstance(doc.get("targets"), dict):
        raise Refused(f"{Path(path).name} is not an ok {FORMAT} variant file")
    return doc


def _row_at(tdoc, row):
    for rec in tdoc["rows"]:
        if rec["position"] == row:
            return rec
    return None


def _shared_rows_limit(probe, sid, t) -> int:
    """The last row the probe and a free target scored on identical contexts. The probe scored prompt plus
    the oracle greedy continuation, the free variant prompt plus the engine generated tokens: the shared
    run starts at `prefill_len - 1` and ends at the first row whose engine-free token diverges from the
    probe top1, or where either side holds no record. Rows past it sit on different contexts."""
    p = t["prefill_len"]
    limit = p - 1
    k = 1
    while True:
        r = p + k - 2
        vrow = _row_at(t, r)
        prec = probe.record(sid, r)
        if (vrow is None or prec is None or "engine_free" not in vrow.get("path_logits", {})
                or vrow["path_logits"]["engine_free"]["token"] != prec["top1"]):
            return limit
        limit = p + k - 1
        k += 1


def build_comparison(probe, docs) -> dict:
    """The comparison per decisive position. `docs` = variant documents. Records only: no verdict.
    A free target may be longer than the probe: both share the prompt and an initial run of continuation
    tokens, so its per-row agreement is counted only within that shared run and the entry says so."""
    names = {d["variant"] for d in docs}
    if len(names) != len(docs):
        raise Refused("two variant files carry the same variant name")
    ordered = sorted(docs, key=lambda d: (VARIANT_ORDER.index(d["variant"]) if d["variant"] in VARIANT_ORDER
                                          else len(VARIANT_ORDER), d["variant"]))
    sids = sorted({sid for d in ordered for sid in d["targets"]})
    result = {"label": LABEL, "format": FORMAT, "targets": {}}
    for sid in sids:
        if not probe.covers(sid):
            raise Refused(f"{sid}: the probe does not cover this sequence")
        pdoc = probe._load(sid)
        decisive = next(d["targets"][sid]["decisive_row"] for d in ordered if sid in d["targets"])
        rec = probe.record(sid, decisive)
        if rec is None:
            raise Refused(f"{sid}: the probe does not hold row {decisive}")
        shared = {}
        for d in ordered:
            t = d["targets"].get(sid)
            if t is None:
                continue
            if t["decisive_row"] != decisive:
                raise Refused(f"{sid}: {d['variant']} scored another sequence than the probe")
            if t["length"] == pdoc.get("length"):
                continue
            if not sid.startswith("free-"):
                raise Refused(f"{sid}: {d['variant']} scored another sequence than the probe")
            limit = _shared_rows_limit(probe, sid, t)
            if decisive > limit:
                raise Refused(f"{sid}: {d['variant']} left the probe sequence before the decisive row "
                              f"(shared context up to row {limit})")
            shared[d["variant"]] = limit
        entry = {"decisive_row": decisive, "oracle_bf16": {
            "top1": rec.get("top1"), "top2": rec.get("top2"), "margin": rec["margin"], "max_abs_z": rec["max_abs_z"],
            "threshold": gt._threshold(rec)}, "variants": {}}
        for d in ordered:
            t = d["targets"].get(sid)
            if t is None:
                continue
            at = _row_at(t, decisive)
            if at is None:
                raise Refused(f"{sid}: {d['variant']} holds no row {decisive}")
            compared = matches = 0
            limit = shared.get(d["variant"])
            for r in t["rows"]:
                if limit is not None and r["position"] > limit:
                    continue
                orc = probe.record(sid, r["position"])
                if orc is not None and orc.get("top1") is not None:
                    compared += 1
                    matches += int(r["top1"] == orc["top1"])
            v_entry = {
                "kind": d.get("kind"), "top1": at["top1"], "top2": at["top2"], "margin": at["margin"],
                "max_abs_z": at["max_abs_z"], "argmax_equals_oracle": bool(at["top1"] == rec.get("top1")),
                "path_logits": at.get("path_logits", {}), "rows_compared": compared, "rows_argmax_equal": matches}
            if limit is not None:
                v_entry.update({"shared_rows_limit": limit, "probe_length": pdoc.get("length"),
                                "variant_length": t["length"],
                                "rows_beyond_shared": sum(1 for r in t["rows"] if r["position"] > limit)})
            entry["variants"][d["variant"]] = v_entry
        result["targets"][sid] = entry
    return result


def render_table(comparison) -> str:
    lines = [f"# {LABEL}: comparison at the decisive positions", "",
             "Records only: no verdict and no new threshold. The bf16 threshold is the v2 rule's, shown for reading.", ""]
    for sid, e in comparison["targets"].items():
        o = e["oracle_bf16"]
        lines += [f"## {sid} (logits row {e['decisive_row']})", "",
                  f"bf16 oracle: top1 {o['top1']}, top2 {o['top2']}, margin {o['margin']:.4f}, "
                  f"threshold {o['threshold']:.4f}", "",
                  "| variant | top1 | top2 | margin | argmax equals oracle | rows argmax equal |",
                  "|---|---|---|---|---|---|"]
        notes = []
        for name, v in e["variants"].items():
            lines.append(f"| {name} | {v['top1']} | {v['top2']} | {v['margin']:.4f} | "
                         f"{'yes' if v['argmax_equals_oracle'] else 'no'} | {v['rows_argmax_equal']} of {v['rows_compared']} |")
            if "shared_rows_limit" in v:
                notes.append(f"{name} scored a different continuation than the probe (the engine tokens "
                             f"after the prompt versus the oracle): per-row agreement was counted only "
                             f"within the shared context up to row {v['shared_rows_limit']}, "
                             f"excluding {v['rows_beyond_shared']} rows beyond it.")
        if notes:
            lines.append("")
            lines.extend(notes)
        lines.append("")
    return "\n".join(lines)


def cmd_judge(args, spec) -> int:
    docs = [_read_variant(p) for p in args.variants]
    if not docs:
        raise Refused("judge needs at least one variant file")
    comparison = build_comparison(gt.Probe.from_dir(args.probe), docs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("ablation-comparison.json", "ablation-comparison.md"):
        if (out / name).exists():
            raise Refused(f"{name} exists: a result is never overwritten")
    table = render_table(comparison)
    pack_qwen4.atomic_write_json(out / "ablation-comparison.json", comparison)
    (out / "ablation-comparison.md").write_text(table + "\n")
    print(table)
    return RC_OK


# --- cli ------------------------------------------------------------------------------------------
def add_ref_args(parser) -> None:
    """The engine arguments of `gc.add_engine_args` without the backend choice (the reference is numpy)."""
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--meminfo", default="/proc/meminfo")
    parser.add_argument("--drm-root", default=rt.DRM_ROOT)
    parser.add_argument("--oom-path", default="/proc/self/oom_score_adj")
    parser.add_argument("--allow-buffered", action="store_true")
    parser.add_argument("--no-verify", action="store_true")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    for name in ("ref", "gpu", "quant8"):
        sp = sub.add_parser(name)
        add_input_args(sp)
        if name == "ref":
            add_ref_args(sp)
        else:
            gc.add_engine_args(sp)
        if name == "quant8":
            sp.add_argument("--with-control", action="store_true",
                            help="also run the dense control: the same dense expert compute without re-quantization")
    jd = sub.add_parser("judge")
    jd.add_argument("variants", nargs="+")
    jd.add_argument("--probe", required=True)
    jd.add_argument("--out", required=True)
    return p


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES, environ=None) -> int:
    import os
    environ = os.environ if environ is None else environ
    args = build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            return cmd_plan(args, spec)
        if args.command == "judge":
            return cmd_judge(args, spec)
        if args.command == "ref":
            return cmd_ref(args, spec, chunk_bytes, environ)
        if args.command == "gpu":
            return cmd_gpu(args, spec, chunk_bytes, environ)
        return cmd_quant8(args, spec, chunk_bytes, environ)
    except (Refused, gt.Refused) as e:
        print(f"ablation: {e}", file=sys.stderr)
        return RC_REFUSED
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        print(f"ablation: {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())

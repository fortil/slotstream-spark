#!/usr/bin/env python3
"""The tool-calling gate of Qwen4 on the host, against the bf16 oracle.

Two halves over the 21 prompts of `toolcall_step37.TOOL_DOMAINS`, at efforts `high` and `off`.
The teacher-forced half renders each call as an assistant turn with the vendored reference
encoder and compares the engine's argmax with the oracle's at every position of the call block.
The free-run half lets the engine and the oracle generate from the same prompt and compares the
parsed blocks with the repo's schema-typed comparator (`toolcall_step37.gate_compare`).

Subcommands: `plan`, `prompts` (pure Python), `engine-tf`, `engine-free`, `judge` and `record`.
`judge --rule v2 --probe <dir>` re-computes the verdict under the archived v2 rule
(db/records/decisions/familias-qwen4-toolcall-gate-v2.md) from the same captures plus the top-2 probe.
Every criterion is a module constant with its source. Nothing here reads a clock.

Exit codes: 0 ok or PASS, 1 FAIL or an unexpected error, 2 an input or environment refusal,
75 the memory guard refused, 76 the memory guard cut.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
import toolcall_step37 as tc  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_artifact  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer  # noqa: E402

LABEL = "familias-qwen4-gate-toolcall"
EFFORTS = ("high", "off")              # spec row "Tool-calling": efforts high and off
TF_AGREEMENT_MIN = 0.95                # spec row "Tool-calling" and DM7_3: mean agreement >= 95%
# The v2 rule (db/records/decisions/familias-qwen4-toolcall-gate-v2.md), applied as archived. The spread
# is the frozen scaled form of tests/t0/families/test_qwen4_engine_parity.py (FROZEN_SPREAD there, same value).
FROZEN_SPREAD = 0.0088
THR_FACTOR = 2.0                       # thr_t = 2.0 * FROZEN_SPREAD * max_abs_z (record v2, decisive position)
PIN_SLACK = 2                          # strength pin: len(decisive_nv) >= len(nv) - 2 per sequence and effort
PROBE_FORMAT = "probe-qwen4-top2-v1"   # tools/amd/oracle_bf16_qwen4.py PROBE_FORMAT
MAX_NEW = 1024                         # toolcall_step37 --max-new default (the DM7 h4 record)
TC_TAGS = ("tc/open", "tc/body", "tc/close")
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"
RC_OK, RC_FAIL, RC_REFUSED, RC_GUARD, RC_CUT = gc.RC_OK, gc.RC_FAIL, gc.RC_REFUSED, gc.RC_GUARD, gc.RC_CUT
Refused = gc.Refused


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{Path(path).name} is unreadable: {e}") from e


def _write_json(path, obj) -> None:
    pack_qwen4.atomic_write_json(path, obj)


def load_encoder():
    """The vendored reference encoder over the vendored tokenizer, loaded by file path with no
    bytecode cache so the vendored folder stays byte-exact."""
    module_spec = importlib.util.spec_from_file_location("encoding_qwen4", META / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules["encoding_qwen4"] = module
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old
    return module.Qwen4ChatEncoder(Qwen4Tokenizer.vendored())


def special_ids(spec) -> dict:
    special = Qwen4Tokenizer.vendored().special_tokens
    stop = sorted({special["</tool_call>"], special["<|im_end|>"]} | set(spec.eos_ids))
    return {"stop_ids": stop, "think_close_id": special["</think>"]}


# --- prompts -------------------------------------------------------------------------------------
def _body_text(name, pairs) -> str:
    body = ["<function=", name, ">\n"]
    for k, v in pairs:
        body += ["<parameter=", k, ">\n", v, "\n</parameter>\n"]
    body.append("</function>\n")
    return "".join(body)


def _spans(name, pairs):
    """Byte spans of the function name and of every argument value inside the rebuilt body."""
    spans = []
    pos = len(b"<function=")
    spans.append((pos, pos + len(name.encode())))
    pos += len(name.encode()) + len(b">\n")
    for k, v in pairs:
        pos += len(b"<parameter=") + len(k.encode()) + len(b">\n")
        spans.append((pos, pos + len(v.encode())))
        pos += len(v.encode()) + len(b"\n</parameter>\n")
    return spans


def build_tf_sequence(encoder, tok, index, effort):
    """-> (ids, meta) of one teacher-forced call: the segments' token concatenation, the block
    range over the `tc/*` segments and the body positions that overlap the name or a value."""
    name, user, params = tc.TOOL_DOMAINS[index]
    pairs = [(k, v) for k, v in params]
    messages = [{"role": "user", "content": user},
                {"role": "assistant", "reasoning_content": "",
                 "tool_calls": [{"function": {"name": name, "arguments": dict(params)}}]}]
    segments = encoder.encode(messages, tc.TOOLS_JSON, reasoning_effort=effort)
    ids, block, body_ids, body_start = [], [None, None], None, None
    for seg in segments:
        toks = tok.tokenize_segment(seg.text, allow_special=seg.allow_special)
        if seg.tag in TC_TAGS:
            if block[0] is None:
                block[0] = len(ids)
            block[1] = len(ids) + len(toks)
        if seg.tag == "tc/body":
            body_ids, body_start = toks, len(ids)
            body_text = seg.text
        ids += toks
    if block[0] is None or ids != encoder.to_tokens(segments):
        raise Refused(f"p{index:02d} {effort}: the segments do not rebuild the encoder tokens")
    if _body_text(name, pairs) != body_text:
        raise Refused(f"p{index:02d} {effort}: the rebuilt call body differs from the tc/body segment")
    spans = _spans(name, pairs)
    cursor, positions = 0, []
    for k, t in enumerate(body_ids):
        n = len(tok.decode_single_token_bytes(t))
        if any(cursor < b and cursor + n > a for a, b in spans):
            positions.append(body_start + k)
        cursor += n
    if cursor != len(body_text.encode()):
        raise Refused(f"p{index:02d} {effort}: the body tokens do not cover the body bytes")
    return ids, {"block": block, "name_value_positions": positions}


def cmd_prompts(args, spec) -> int:
    encoder, tok = load_encoder(), Qwen4Tokenizer.vendored()
    tf, per, free = {}, {}, {}
    for i in range(len(tc.TOOL_DOMAINS)):
        for effort in EFFORTS:
            sid = f"tf-p{i:02d}-{effort}"
            tf[sid], per[sid] = build_tf_sequence(encoder, tok, i, effort)
            user = tc.TOOL_DOMAINS[i][1]
            free[f"free-p{i:02d}-{effort}"] = encoder.render_tokens(
                [{"role": "user", "content": user}], tc.TOOLS_JSON,
                add_generation_prompt=True, reasoning_effort=effort)
    ids = special_ids(spec)
    sha_tf = ock.write_sequences(args.out_tf, "toolcall-tf",
                                 tf, {"label": LABEL, "efforts": list(EFFORTS), "per_sequence": per})
    sha_free = ock.write_sequences(args.out_free, "toolcall-free", free,
                                   {"label": LABEL, "efforts": list(EFFORTS), "max_new": MAX_NEW,
                                    "stop_ids": ids["stop_ids"], "think_close_id": ids["think_close_id"]})
    print(json.dumps({"status": "ok", "tf": len(tf), "free": len(free), "sha256_tf": sha_tf,
                      "sha256_free": sha_free}))
    return RC_OK


# --- plan ----------------------------------------------------------------------------------------
def cmd_plan(args, spec) -> int:
    need = gc.need_for(spec)
    guard = gc.gate_guard("/dev/null", need, spec, "/dev/null")
    print(json.dumps({
        "label": LABEL, "efforts": list(EFFORTS), "tf_agreement_min": TF_AGREEMENT_MIN,
        "max_new": MAX_NEW, "prompts": len(tc.TOOL_DOMAINS), **special_ids(spec),
        "engine_config": gc.engine_config(spec), "block_m": gc.DECIDED_BLOCK_M, "budget": need,
        "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + need["peak_bytes"],
        "gate_own_device_mib": gc.gate_own_device_mib(spec, need),
        "gtt_limit_mib": guard.gtt_limit_mib, "neighbor_limit_mib": gc.NEIGHBOR_LIMIT_MIB},
        sort_keys=True))
    return RC_OK


# --- engine halves -------------------------------------------------------------------------------
def _read_payload(path, spec):
    try:
        return ock.read_sequences(path, spec)
    except ValueError as e:
        raise Refused(str(e)) from e


def _release(kind):
    if kind == "torch":
        import torch
        torch.cuda.empty_cache()


def _run_engine(args, spec, chunk_bytes, environ, name, body):
    """Open the engine, run `body(engine, guard) -> rows` and write `<name>.json`; the guard
    exits write `verdict.json`."""
    out = Path(args.out)
    try:
        engine, raw, counting, guard, need, env = gc.open_engine(args, spec, chunk_bytes, environ)
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, getattr(e, "guard_events", []))
    if (out / f"{name}.json").exists():
        raw.close()
        raise Refused(f"{name}.json exists: a result is never overwritten")
    kind = args.backend
    try:
        load = gc.mark_load_done(args.status_path, kind)
        rows = body(engine, guard, kind)
        _write_json(out / f"{name}.json", {
            "label": LABEL, "status": "ok", "config": gc.engine_config(spec),
            "block_m": gc.DECIDED_BLOCK_M, "rows": rows,
            "memory": gc.memory_block(args, need, guard, kind, load),
            "ledger": gc.ledger_summary(engine, counting)})
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, guard.events)
    except Exception as e:
        _write_json(out / f"{name}.json", {"label": LABEL, "status": "error",
                                            "error_class": type(e).__name__,
                                            "guard_events": guard.events})
        print(f"toolcall: the engine stopped on {type(e).__name__}", file=sys.stderr)
        return RC_FAIL
    finally:
        raw.close()


def cmd_engine_tf(args, spec, chunk_bytes, environ) -> int:
    payload = _read_payload(args.sequences, spec)
    per = payload["meta"].get("per_sequence") or {}

    def body(engine, guard, kind):
        rows = []
        sub = min(gc.GATE_SUB_BLOCK, engine.prefill_chunk)
        for sid, ids in payload["sequences"].items():
            if sid not in per:
                raise Refused(f"{sid} has no block range in the sequences meta")
            b0, b1 = per[sid]["block"]
            nll, arg = gc.score_sequence(engine, ids, sub=sub, release=lambda: _release(kind))
            rows.append({"id": sid, "argmax_block": [int(t) for t in arg[b0 - 1:b1 - 1]],
                         "nll_sum": float(nll.sum()), "host": gc.host_sample(guard, args.status_path, kind)})
        return rows

    return _run_engine(args, spec, chunk_bytes, environ, "engine-tf", body)


def cmd_engine_free(args, spec, chunk_bytes, environ) -> int:
    payload = _read_payload(args.prompts, spec)
    meta = payload["meta"]
    if not isinstance(meta.get("stop_ids"), list) or not isinstance(meta.get("max_new"), int):
        raise Refused("the prompts file lacks meta.stop_ids or meta.max_new")

    def body(engine, guard, kind):
        rows = []
        sub = min(gc.GATE_SUB_BLOCK, engine.prefill_chunk)
        for sid, ids in payload["sequences"].items():
            tokens, info = gc.greedy_generate(engine, ids, meta["max_new"], meta["stop_ids"], sub=sub)
            _release(kind)
            rows.append({"id": sid, "gen_ids": tokens, "stopped_on": info["stopped_on"],
                         "new_tokens": info["new_tokens"],
                         "host": gc.host_sample(guard, args.status_path, kind)})
        return rows

    return _run_engine(args, spec, chunk_bytes, environ, "engine-free", body)


# --- judge ---------------------------------------------------------------------------------------
def _by_id(rows):
    return {r["id"]: r for r in rows}


def _content(tok, gen_ids, effort, think_close_id) -> str:
    """The text the call parser reads: after the first `</think>` at effort high (nothing when
    there is none), the whole generation at effort off."""
    ids = list(gen_ids)
    if effort == "high":
        if think_close_id not in ids:
            return ""
        ids = ids[ids.index(think_close_id) + 1:]
    return tok.decode(ids)


def _mismatch(row) -> dict:
    """Classify a comparator row: missing_block (a side has no parseable call), name, value (an
    argument differs) or type (an argument is missing or extra)."""
    if not row["parseable"]:
        return {"kind": "missing_block", "detail": {"no_call": bool(row.get("no_call"))}}
    if not row["name_ok"]:
        return {"kind": "name", "detail": {}}
    if row["args_ok"]:
        return {"kind": None, "detail": {}}
    m = row["mismatch"]
    kind = "value" if m["wrong"] else "type"
    return {"kind": kind, "detail": {"missing": m["missing"], "extra": m["extra"], "wrong": m["wrong"]}}


def _tf_half(effort, tf_payload, eng_rows, oracle_rows):
    per = tf_payload["meta"]["per_sequence"]
    positions = agree = 0
    divergences = []
    for sid, ids in tf_payload["sequences"].items():
        if not sid.endswith(f"-{effort}"):
            continue
        b0, b1 = per[sid]["block"]
        eng = eng_rows[sid]["argmax_block"]
        ref = [int(t) for t in oracle_rows[sid][1][b0 - 1:b1 - 1]]
        if len(eng) != b1 - b0 or len(ref) != b1 - b0:
            raise Refused(f"{sid}: the argmax rows do not cover the block")
        nv = set(per[sid]["name_value_positions"])
        for k, (a, b) in enumerate(zip(eng, ref)):
            positions += 1
            agree += int(a == b)
            if a != b and (b0 + k) in nv:
                divergences.append({"id": sid, "position": b0 + k})
    if positions == 0:
        raise Refused(f"no teacher-forced sequence at effort {effort}")
    return {"sequences": sum(1 for s in tf_payload["sequences"] if s.endswith(f"-{effort}")),
            "positions": positions, "agree": agree, "agreement": agree / positions,
            "name_value_divergences": len(divergences), "divergence_positions": divergences}


def _free_half(effort, free_payload, eng_rows, oracle_gens, tok):
    think = free_payload["meta"]["think_close_id"]
    eng_blocks, ref_blocks, rows = [], [], []
    for i in range(len(tc.TOOL_DOMAINS)):
        sid = f"free-p{i:02d}-{effort}"
        if sid not in eng_rows or sid not in oracle_gens:
            raise Refused(f"{sid}: a generation is missing")
        ce = _content(tok, eng_rows[sid]["gen_ids"], effort, think)
        cr = _content(tok, oracle_gens[sid]["gen_ids"], effort, think)
        eng_blocks.append({"text": ce})
        ref_blocks.append({"text": cr})
    cmp = tc.gate_compare(eng_blocks, ref_blocks)
    for i, row in enumerate(cmp["rows"]):
        sid = f"free-p{i:02d}-{effort}"
        parsed = tc.parse_block(eng_blocks[i]["text"])
        stop = eng_rows[sid]["stopped_on"]
        rows.append({"effort": effort, "id": sid, "function": row.get("function") or (parsed[0] if parsed else None),
                     "args": [[k, v] for k, v in (parsed[1].items() if parsed else [])],
                     "content": eng_blocks[i]["text"], "mismatch": _mismatch(row), "ok": bool(row["ok"]),
                     "stop": "max_new" if stop is None else int(stop)})
    return {"passed": cmp["passed"], "total": cmp["total"], "no_call": cmp["no_call"],
            "gate_pass": bool(cmp["gate_pass"])}, rows


def cmd_judge(args, spec) -> int:
    tf_payload, free_payload = _read_payload(args.tf, spec), _read_payload(args.free, spec)
    eng_tf, eng_free = _read_json(args.engine_tf), _read_json(args.engine_free)
    for name, doc, payload in (("engine-tf", eng_tf, tf_payload), ("engine-free", eng_free, free_payload)):
        if doc.get("status") != "ok":
            raise Refused(f"{name} is not status ok")
    try:
        oracle_rows = dict(zip(tf_payload["sequences"], ock.read_score(args.oracle_score, tf_payload)))
        oracle_gens = ock.read_generations(args.oracle_gen, free_payload)
    except ValueError as e:
        raise Refused(str(e)) from e
    eng_tf_rows, eng_free_rows = _by_id(eng_tf["rows"]), _by_id(eng_free["rows"])
    if set(eng_tf_rows) != set(tf_payload["sequences"]) or set(eng_free_rows) != set(free_payload["sequences"]):
        raise Refused("an engine file does not cover its payload")
    tok = Qwen4Tokenizer.vendored()
    tf_res, free_res, rows, failures = {}, {}, [], []
    for effort in EFFORTS:
        tf_res[effort] = _tf_half(effort, tf_payload, eng_tf_rows, oracle_rows)
        free_res[effort], effort_rows = _free_half(effort, free_payload, eng_free_rows, oracle_gens, tok)
        rows += effort_rows
        if tf_res[effort]["agreement"] < TF_AGREEMENT_MIN:
            failures.append(f"tf_agreement:{effort}: {tf_res[effort]['agreement']:.4f} is under {TF_AGREEMENT_MIN}")
        if tf_res[effort]["name_value_divergences"]:
            failures.append(f"tf_name_value:{effort}: {tf_res[effort]['name_value_divergences']} divergences")
        if not free_res[effort]["gate_pass"]:
            failures.append(f"free_run:{effort}: {free_res[effort]['passed']} of "
                            f"{free_res[effort]['total']} prompts passed")
    verdict = "PASS" if not failures else "FAIL"
    first = failures[0] if failures else None
    summary = {"label": LABEL, "verdict": verdict, "first_failure": first, "failures": failures,
               "bars": {"tf_agreement_min": TF_AGREEMENT_MIN, "name_value_divergences_max": 0,
                        "free_run_passed": len(tc.TOOL_DOMAINS)},
               "tf": tf_res, "free": free_res, "rows": rows}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "toolcall-summary.json", summary)
    rc = RC_OK if verdict == "PASS" else RC_FAIL
    _write_json(out / "verdict.json", {"rc": rc, "verdict": verdict, "first_failure": first})
    print(f"toolcall: {verdict}" + (f" ({first})" if first else ""))
    return rc


# --- judge v2 ------------------------------------------------------------------------------------
class Probe:
    """The top-2 probe directory: `probe.json` plus one `probe-<id>.json` per sequence. `record(id,
    row)` is the record of logits row `row`, None when the probe does not hold it."""

    def __init__(self, files, shas=None):
        self._files, self._shas, self._cache = files, shas or {}, {}

    @classmethod
    def from_dir(cls, path):
        root = Path(path)
        manifest = _read_json(root / "probe.json")
        if manifest.get("format") != PROBE_FORMAT or not isinstance(manifest.get("files"), list):
            raise Refused("probe.json is not a top-2 probe manifest")
        files = {}
        for entry in manifest["files"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise Refused("probe.json has a file entry without an id")
            files[entry["id"]] = entry
        return cls({sid: {"path": root / e["file"], "sha256": e.get("sha256"), "kind": e.get("kind")}
                    for sid, e in files.items()})

    def covers(self, sid) -> bool:
        return sid in self._files

    def _load(self, sid):
        if sid not in self._cache:
            entry = self._files.get(sid)
            if entry is None:
                self._cache[sid] = None
            elif "doc" in entry:
                self._cache[sid] = entry["doc"]
            else:
                import hashlib
                path = Path(entry["path"])
                try:
                    raw = path.read_bytes()
                except OSError as e:
                    raise Refused(f"probe file {path.name} is unreadable") from e
                if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                    raise Refused(f"probe file {path.name} does not match its manifest sha256")
                doc = json.loads(raw)
                if doc.get("format") != PROBE_FORMAT or doc.get("id") != sid:
                    raise Refused(f"probe file {path.name} is not the probe of {sid}")
                self._cache[sid] = doc
        return self._cache[sid]

    def sequences_sha(self, sid):
        doc = self._load(sid)
        return None if doc is None else doc.get("sequences_sha256")

    def record(self, sid, row):
        doc = self._load(sid)
        if doc is None:
            return None
        for rec in doc.get("positions", []):
            if rec.get("position") == row:
                for key in ("margin", "max_abs_z", "z1"):
                    if not isinstance(rec.get(key), (int, float)) or isinstance(rec.get(key), bool):
                        raise Refused(f"{sid}: probe row {row} has no numeric {key}")
                return rec
        return None


def _threshold(rec) -> float:
    return THR_FACTOR * FROZEN_SPREAD * rec["max_abs_z"]


def name_positions(ids, block, token_bytes) -> list:
    """Token positions of the call block that overlap the function name (the bytes between
    `<function=` and the next `>`)."""
    b0, b1 = block
    pieces = [token_bytes(t) for t in ids[b0:b1]]
    blob = b"".join(pieces)
    start = blob.find(b"<function=")
    if start < 0:
        raise Refused("a call block holds no function tag")
    start += len(b"<function=")
    end = blob.find(b">", start)
    if end < 0:
        raise Refused("a call block holds an unterminated function tag")
    out, cursor = [], 0
    for k, piece in enumerate(pieces):
        if cursor < end and cursor + len(piece) > start:
            out.append(b0 + k)
        cursor += len(piece)
    return out


def _tf_half_v2(effort, tf_payload, eng_rows, oracle_rows, probe, token_bytes):
    """-> (result, failures). A probe that does not hold a needed position refuses (fail closed).

    Probe scope (audit/DECISION-toolcall-bars-gpro-r2.md, clause c): the strength pin and every
    probe reading apply only to a sequence WITH at least one argmax divergence at a name/value
    position. A sequence without one has nothing the pin could protect, so it may be absent
    from the probe; for it the loop only accumulates agreement (and the name clause, which
    needs a divergence anyway).
    """
    per = tf_payload["meta"]["per_sequence"]
    positions = agree = 0
    divergences, pins, failures = [], [], []
    seqs = [s for s in tf_payload["sequences"] if s.endswith(f"-{effort}")]
    if not seqs:
        raise Refused(f"no teacher-forced sequence at effort {effort}")
    for sid in seqs:
        ids = tf_payload["sequences"][sid]
        b0, b1 = per[sid]["block"]
        eng = eng_rows[sid]["argmax_block"]
        ref = [int(t) for t in oracle_rows[sid][1][b0 - 1:b1 - 1]]
        if len(eng) != b1 - b0 or len(ref) != b1 - b0:
            raise Refused(f"{sid}: the argmax rows do not cover the block")
        nv = sorted(per[sid]["name_value_positions"])
        nv_set = set(nv)
        has_div = any(a != b and (b0 + k) in nv_set for k, (a, b) in enumerate(zip(eng, ref)))
        if not has_div:
            positions += len(eng)
            agree += sum(int(a == b) for a, b in zip(eng, ref))
            continue
        if not probe.covers(sid):
            raise Refused(f"{sid}: the probe does not cover this sequence")
        if probe.sequences_sha(sid) != tf_payload.get("sha256"):
            raise Refused(f"{sid}: the probe was taken over other sequences")
        names = set(name_positions(ids, (b0, b1), token_bytes))

        def rec_at(q):
            rec = probe.record(sid, q - 1)
            if rec is None:
                raise Refused(f"{sid}: the probe does not hold position {q}")
            return rec

        for k, (a, b) in enumerate(zip(eng, ref)):
            positions += 1
            agree += int(a == b)
            q = b0 + k
            if a == b or q not in set(nv):
                continue
            rec = rec_at(q)
            thr = _threshold(rec)
            div = {"id": sid, "position": q, "kind": "name" if q in names else "value",
                   "margin": rec["margin"], "threshold": thr, "decisive": rec["margin"] > thr,
                   "gap": None, "in_band": None}
            if not div["decisive"]:
                if not isinstance(rec.get("z_engine"), (int, float)):
                    raise Refused(f"{sid}: the probe holds no engine logit at position {q}")
                div["gap"] = rec["z1"] - rec["z_engine"]
                div["in_band"] = div["gap"] <= thr
            divergences.append(div)
        decisive = sum(1 for q in nv if rec_at(q)["margin"] > _threshold(rec_at(q)))
        pin = {"id": sid, "name_value": len(nv), "decisive": decisive,
               "ok": decisive >= len(nv) - PIN_SLACK}
        pins.append(pin)
    agreement = agree / positions
    if agreement < TF_AGREEMENT_MIN:
        failures.append(f"tf_agreement:{effort}: {agreement:.4f} is under {TF_AGREEMENT_MIN}")
    bad_name = [d for d in divergences if d["kind"] == "name"]
    if bad_name:
        failures.append(f"tf_name_divergence:{effort}: {len(bad_name)} argmax divergences in a function name")
    bad_dec = [d for d in divergences if d["decisive"]]
    if bad_dec:
        failures.append(f"tf_decisive:{effort}: {len(bad_dec)} decisive divergences")
    bad_band = [d for d in divergences if d["in_band"] is False]
    if bad_band:
        failures.append(f"tf_band:{effort}: {len(bad_band)} gaps over the threshold")
    bad_pin = [p for p in pins if not p["ok"]]
    if bad_pin:
        failures.append(f"tf_pin:{effort}: {len(bad_pin)} sequences under the strength pin")
    res = {"sequences": len(seqs), "positions": positions, "agree": agree, "agreement": agreement,
           "name_value_divergences": len(divergences), "divergence_positions": divergences,
           "decisive_divergences": len(bad_dec), "out_of_band": len(bad_band), "pins": pins}
    return res, failures


def _authority_channel(index, eng_text, ref_text, fixture_row, v1_row):
    """Channel (ii) of the v2 rule for one row -> (granted, reason). Nothing but a string value
    that the oracle degenerated to the empty string, against a non-empty fixture value, with the
    whole engine block passing the fixture screen, can use it."""
    pe, pr = tc.parse_block(eng_text), tc.parse_block(ref_text)
    if pe is None or pr is None:
        return False, "missing_block"
    if pe[0] != pr[0]:
        return False, "name"
    got, want = pe[1], pr[1]
    if any(k in got and k in want and got[k] == "" and want[k] != "" for k in got):
        return False, "engine_empty_against_oracle_value"
    if sorted(k for k in want if k not in got) or sorted(k for k in got if k not in want):
        return False, "missing_or_extra"
    if _mismatch(v1_row)["kind"] != "value":
        return False, "kind"
    wrong = [k for k in sorted(set(got) & set(want))
             if tc.canonical(got[k], tc.param_kind(pe[0], k)) != tc.canonical(want[k], tc.param_kind(pe[0], k))]
    if not wrong:
        return False, "kind"
    fixture = dict(tc.TOOL_DOMAINS[index][2])
    for k in wrong:
        if tc.param_kind(pe[0], k) != "string":
            return False, "non_string_key"
        if want[k] != "":
            return False, "oracle_value_not_empty"
        if fixture.get(k, "") == "":
            return False, "fixture_value_empty"
    if not fixture_row["ok"]:
        return False, "engine_block_fails_fixture"
    return True, "authority"


def _first_fork(sid, free_payload, eng_ids, ref_ids, probe):
    """The first generated position where the two trajectories differ, classified by the probe when
    it holds that position -> dict or None."""
    j = next((n for n, (a, b) in enumerate(zip(eng_ids, ref_ids)) if a != b), None)
    if j is None:
        return None
    out = {"index": j, "margin": None, "threshold": None, "gap": None, "decisive": None, "in_band": None}
    if probe is None or not probe.covers(sid):
        return out
    rec = probe.record(sid, len(free_payload["sequences"][sid]) - 1 + j)
    if rec is None:
        return out
    thr = _threshold(rec)
    out.update(margin=rec["margin"], threshold=thr, decisive=rec["margin"] > thr)
    if not out["decisive"] and isinstance(rec.get("z_engine"), (int, float)):
        out["gap"] = rec["z1"] - rec["z_engine"]
        out["in_band"] = out["gap"] <= thr
    return out


def _free_half_v2(effort, free_payload, eng_rows, oracle_gens, tok, probe):
    think = free_payload["meta"]["think_close_id"]
    eng_blocks, ref_blocks = [], []
    for i in range(len(tc.TOOL_DOMAINS)):
        sid = f"free-p{i:02d}-{effort}"
        if sid not in eng_rows or sid not in oracle_gens:
            raise Refused(f"{sid}: a generation is missing")
        eng_blocks.append({"text": _content(tok, eng_rows[sid]["gen_ids"], effort, think)})
        ref_blocks.append({"text": _content(tok, oracle_gens[sid]["gen_ids"], effort, think)})
    cmp = tc.gate_compare(eng_blocks, ref_blocks)
    eng_fix = tc.check_fixtures(eng_blocks)["rows"]
    ref_fix = tc.check_fixtures(ref_blocks)["rows"]
    rows, passed, no_call = [], 0, cmp["no_call"]
    for i, row in enumerate(cmp["rows"]):
        sid = f"free-p{i:02d}-{effort}"
        parsed = tc.parse_block(eng_blocks[i]["text"])
        stop = eng_rows[sid]["stopped_on"]
        v2 = {"channel": None, "cause": None, "reason": None, "first_fork": None}
        if row["ok"]:
            v2["channel"], ok = "identity", True
        else:
            ok, why = _authority_channel(i, eng_blocks[i]["text"], ref_blocks[i]["text"], eng_fix[i], row)
            v2["reason"] = why
            if ok:
                v2["channel"] = "authority"
            else:
                fork = _first_fork(sid, free_payload, list(eng_rows[sid]["gen_ids"]),
                                   list(oracle_gens[sid]["gen_ids"]), probe)
                v2["first_fork"] = fork
                joint = not eng_fix[i]["ok"] and not ref_fix[i]["ok"]
                if fork and (fork["decisive"] or fork["in_band"] is False):
                    v2["cause"] = "precision"
                elif fork and fork["decisive"] is False and fork["in_band"] and joint:
                    v2["cause"] = "undecidable-reformulation"
                else:
                    v2["cause"] = "structural"
        passed += int(ok)
        rows.append({"effort": effort, "id": sid,
                     "function": row.get("function") or (parsed[0] if parsed else None),
                     "args": [[k, v] for k, v in (parsed[1].items() if parsed else [])],
                     "content": eng_blocks[i]["text"], "mismatch": _mismatch(row), "ok": ok, "v2": v2,
                     "stop": "max_new" if stop is None else int(stop)})
    return {"passed": passed, "total": cmp["total"], "no_call": no_call,
            "gate_pass": passed == len(tc.TOOL_DOMAINS) == cmp["total"]}, rows


def cmd_judge_v2(args, spec) -> int:
    if not args.probe:
        raise Refused("--rule v2 needs --probe")
    out = Path(args.out)
    for name in ("toolcall-summary-v2.json", "verdict.json"):
        if (out / name).exists():
            raise Refused(f"{name} exists in --out: a v2 result is never written over another")
    tf_payload, free_payload = _read_payload(args.tf, spec), _read_payload(args.free, spec)
    eng_tf, eng_free = _read_json(args.engine_tf), _read_json(args.engine_free)
    for name, doc in (("engine-tf", eng_tf), ("engine-free", eng_free)):
        if doc.get("status") != "ok":
            raise Refused(f"{name} is not status ok")
    try:
        oracle_rows = dict(zip(tf_payload["sequences"], ock.read_score(args.oracle_score, tf_payload)))
        oracle_gens = ock.read_generations(args.oracle_gen, free_payload)
    except ValueError as e:
        raise Refused(str(e)) from e
    eng_tf_rows, eng_free_rows = _by_id(eng_tf["rows"]), _by_id(eng_free["rows"])
    if set(eng_tf_rows) != set(tf_payload["sequences"]) or set(eng_free_rows) != set(free_payload["sequences"]):
        raise Refused("an engine file does not cover its payload")
    probe = Probe.from_dir(args.probe)
    tok = Qwen4Tokenizer.vendored()
    tf_res, free_res, rows, failures = {}, {}, [], []
    for effort in EFFORTS:
        tf_res[effort], tf_fail = _tf_half_v2(effort, tf_payload, eng_tf_rows, oracle_rows, probe,
                                              tok.decode_single_token_bytes)
        failures += tf_fail
        free_res[effort], effort_rows = _free_half_v2(effort, free_payload, eng_free_rows, oracle_gens, tok, probe)
        rows += effort_rows
        for r in effort_rows:
            if not r["ok"]:
                failures.append(f"free_run:{effort}:{r['id']}: {r['v2']['cause']}")
    verdict = "PASS" if not failures else "FAIL"
    first = failures[0] if failures else None
    summary = {"label": LABEL, "rule": "v2", "verdict": verdict, "first_failure": first, "failures": failures,
               "bars": {"tf_agreement_min": TF_AGREEMENT_MIN, "name_divergences_max": 0,
                        "decisive_divergences_max": 0, "frozen_spread": FROZEN_SPREAD,
                        "threshold_factor": THR_FACTOR, "pin_slack": PIN_SLACK,
                        "free_run_passed": len(tc.TOOL_DOMAINS)},
               "tf": tf_res, "free": free_res, "rows": rows}
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "toolcall-summary-v2.json", summary)
    rc = RC_OK if verdict == "PASS" else RC_FAIL
    _write_json(out / "verdict.json", {"rc": rc, "verdict": verdict, "first_failure": first})
    print(f"toolcall: {verdict}" + (f" ({first})" if first else ""))
    return rc


# --- record --------------------------------------------------------------------------------------
def cmd_record(args) -> int:
    capture = Path(args.capture)
    summary = _read_json(capture / "toolcall-summary.json")
    verdict = _read_json(capture / "verdict.json")
    cap_id = Path(args.cap_rel.rstrip("/")).name
    tf, free = summary["tf"], summary["free"]
    if args.log_line:
        parts = "; ".join(
            f"effort {e}: agreement {tf[e]['agreement']:.4f} over {tf[e]['positions']} positions, "
            f"{tf[e]['name_value_divergences']} name or value divergences, {free[e]['passed']} of "
            f"{free[e]['total']} free-run calls equal" for e in EFFORTS)
        print(f"- {args.date} Qwen4 tool-calling gate: record {LABEL}, verdict {summary['verdict']}, "
              f"capture {cap_id}; {parts}; no timing was taken.")
        return RC_OK
    env = _read_json(capture / "env.json")
    backend = gc.backend_line(env) + (f", image {args.image_digest}" if args.image_digest else "")
    lines = [f"# {LABEL}: block agreement and free-run tool calls of the packed engine against the bf16 oracle",
             f"Date: {args.date}",
             f"Capture: {args.cap_rel.rstrip('/')}/",
             "Command: the tool-calling steps of tools/amd/gates_chain_qwen4.sh, as written in "
             "tools/amd/GATES-WINDOW.md",
             backend,
             f"Prompts: {summary['bars']['free_run_passed']} official-template calls at efforts "
             + " and ".join(EFFORTS),
             "",
             "| effort | TF positions | agreement | name or value divergences | free-run passed | no-call rows | ok |",
             "|---|---|---|---|---|---|---|"]
    for e in EFFORTS:
        ok = (tf[e]["agreement"] >= summary["bars"]["tf_agreement_min"]
              and tf[e]["name_value_divergences"] == 0 and free[e]["gate_pass"])
        lines.append(f"| {e} | {tf[e]['positions']} | {tf[e]['agreement']:.4f} | "
                     f"{tf[e]['name_value_divergences']} | {free[e]['passed']} of {free[e]['total']} | "
                     f"{free[e]['no_call']} | {ok} |")
    bad = [r for r in summary["rows"] if not r["ok"]]
    if bad:
        lines += ["", "Failing free-run rows (the arguments and the text stay in toolcall-summary.json):", "",
                  "| prompt | function | kind |", "|---|---|---|"]
        lines += [f"| {r['id']} | {r['function']} | {r['mismatch']['kind']} |" for r in bad]
    if verdict["verdict"] == "PASS":
        reason = (f"both efforts agree with the oracle on at least {summary['bars']['tf_agreement_min']} of the "
                  f"call-block positions with no name or value divergence, and every free-run call matches "
                  f"the oracle's; nothing was timed")
    else:
        reason = f"first failure {summary['first_failure']}; nothing was timed"
    lines += ["", f"Verdict: {verdict['verdict']} — {reason}"]
    print("\n".join(lines))
    return RC_OK


# --- main ----------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    pr = sub.add_parser("prompts")
    pr.add_argument("--out-tf", required=True)
    pr.add_argument("--out-free", required=True)
    tf = sub.add_parser("engine-tf")
    gc.add_engine_args(tf)
    tf.add_argument("--sequences", required=True)
    fr = sub.add_parser("engine-free")
    gc.add_engine_args(fr)
    fr.add_argument("--prompts", required=True)
    jd = sub.add_parser("judge")
    for flag in ("--tf", "--free", "--engine-tf", "--engine-free", "--oracle-score", "--oracle-gen", "--out"):
        jd.add_argument(flag, required=True)
    jd.add_argument("--rule", choices=("v1", "v2"), default="v1")
    jd.add_argument("--probe", default=None, help="the probe directory (probe.json), needed by --rule v2")
    rec = sub.add_parser("record")
    rec.add_argument("--capture", required=True)
    rec.add_argument("--cap-rel", required=True)
    rec.add_argument("--date", required=True)
    rec.add_argument("--image-digest", default=None)
    rec.add_argument("--log-line", action="store_true")
    return parser


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES, environ=None) -> int:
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
            return cmd_prompts(args, spec)
        if args.command == "engine-tf":
            return cmd_engine_tf(args, spec, chunk_bytes, environ)
        if args.command == "engine-free":
            return cmd_engine_free(args, spec, chunk_bytes, environ)
        if args.command == "judge":
            return cmd_judge_v2(args, spec) if args.rule == "v2" else cmd_judge(args, spec)
        return cmd_record(args)
    except Refused as e:
        print(f"toolcall: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())

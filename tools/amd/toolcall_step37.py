#!/usr/bin/env python3
"""DM7_3 hard gate (familias-dm7-step-weights-v3): free-run tool-calling of the packed
STEP37 engine vs the bf16 reference on the 21 official-template prompts of the S0.7 probe.

PASS requires, per prompt: a parseable <tool_call> block, the identical function name and
semantically equal argument values on both sides. The prompts and JSONSchema tool
definitions are the S0.7 fixtures verbatim (7 domains x 3 phrasings, the set the H3
record familias-step-h3-s07-tools.md measured on). This module imports torch only inside
the generation subcommands, so `compare` and the unit tests run anywhere.

Subcommands:
  engine --artifact ... --tokenizer ... --out blocks_engine.json
      Free-run the packed engine (greedy, stopped at the closing </tool_call> or
      --max-new) over the 21 prompts.
  bf16 --checkpoint ... --out blocks_bf16.json
      The same free-run through the official checkpoint via transformers (the heavy side:
      load it only in the full coexistence window).
  compare --engine blocks_engine.json --bf16 blocks_bf16.json
      Parse both block sets and print the gate table plus the verdict.
"""
import argparse
import json
import re
import sys
from pathlib import Path

# --- the S0.7 fixtures: 21 prompts, 7 domains, canonical order (p00..p20) ----------------

TOOL_DOMAINS = [
    ("get_weather", "What is the weather like in Paris right now? Use the weather tool.",
     [("city", "Paris"), ("unit", "celsius")]),
    ("get_weather", "How is the weather in Tokyo today, in fahrenheit?",
     [("city", "Tokyo"), ("unit", "fahrenheit")]),
    ("get_weather", "Check the current conditions in Berlin for me, celsius please.",
     [("city", "Berlin"), ("unit", "celsius")]),
    ("create_event", "Please schedule a team sync next Tuesday at 10:00 for 45 minutes in the Engineering calendar.",
     [("title", "Team sync"), ("date", "next Tuesday"), ("time", "10:00"), ("duration_minutes", "45"), ("calendar", "Engineering")]),
    ("create_event", "Add a dentist appointment on 2026-12-15 at 09:30, 60 minutes, personal calendar.",
     [("title", "Dentist appointment"), ("date", "2026-12-15"), ("time", "09:30"), ("duration_minutes", "60"), ("calendar", "personal")]),
    ("create_event", "Book a quarterly review meeting on March 3rd at 14:00 lasting 90 minutes in the Work calendar.",
     [("title", "Quarterly review"), ("date", "2027-03-03"), ("time", "14:00"), ("duration_minutes", "90"), ("calendar", "Work")]),
    ("calculator", "What is 17 percent of 2450? Use the calculator tool.",
     [("expression", "2450 * 0.17")]),
    ("calculator", "Compute the square root of 8281 with the calculator.",
     [("expression", "sqrt(8281)")]),
    ("calculator", "I need 45 * (128 + 62) / 9 evaluated, use the tool.",
     [("expression", "45 * (128 + 62) / 9")]),
    ("convert_currency", "Convert 250 US dollars to euros using the current rate.",
     [("amount", "250"), ("from_currency", "USD"), ("to_currency", "EUR")]),
    ("convert_currency", "How much is 1500 Japanese yen in British pounds? Use the conversion tool.",
     [("amount", "1500"), ("from_currency", "JPY"), ("to_currency", "GBP")]),
    ("convert_currency", "Turn 75 euros into Canadian dollars for me.",
     [("amount", "75"), ("from_currency", "EUR"), ("to_currency", "CAD")]),
    ("search_files", "Find all Python files under src/ that mention the word 'cache'.",
     [("path", "src"), ("pattern", "cache"), ("glob", "*.py")]),
    ("search_files", "Search the docs folder for occurrences of 'rate limit'.",
     [("path", "docs"), ("pattern", "rate limit")]),
    ("search_files", "Look for TODO comments in the config directory, only yaml files.",
     [("path", "config"), ("pattern", "TODO"), ("glob", "*.yaml")]),
    ("send_email", "Send an email to alice@example.com with subject 'Weekly report' saying the metrics are attached.",
     [("to", "alice@example.com"), ("subject", "Weekly report"), ("body", "The metrics are attached.")]),
    ("send_email", "Email bob@example.com about the deployment window with the text 'Deploy is scheduled for Friday 22:00 UTC'.",
     [("to", "bob@example.com"), ("subject", "Deployment window"), ("body", "Deploy is scheduled for Friday 22:00 UTC.")]),
    ("send_email", "Write to team@example.org, subject 'Offsite agenda', body listing 'Day 1: planning. Day 2: workshops.'",
     [("to", "team@example.org"), ("subject", "Offsite agenda"), ("body", "Day 1: planning. Day 2: workshops.")]),
    ("query_database", "Query the users table for records created after 2026-01-01, limit 20.",
     [("table", "users"), ("filters", "created_at > 2026-01-01"), ("limit", "20")]),
    ("query_database", "Get the top 5 orders by total amount from the orders table.",
     [("table", "orders"), ("filters", ""), ("limit", "5")]),
    ("query_database", "Count active sessions in the sessions table updated in the last hour.",
     [("table", "sessions"), ("filters", "updated_at > now() - interval '1 hour'"), ("limit", "1")]),
]

SCHEMAS = {
    "get_weather": {"name": "get_weather", "description": "Get current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}},
    "create_event": {"name": "create_event", "description": "Create a calendar event",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}, "duration_minutes": {"type": "integer"}, "calendar": {"type": "string"}}, "required": ["title", "date", "time", "duration_minutes"]}},
    "calculator": {"name": "calculator", "description": "Evaluate an arithmetic expression",
        "parameters": {"type": "object", "properties": {"expression": {"type": "math_expression"}}, "required": ["expression"]}},
    "convert_currency": {"name": "convert_currency", "description": "Convert an amount between currencies",
        "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["amount", "from_currency", "to_currency"]}},
    "search_files": {"name": "search_files", "description": "Search files under a path for a pattern",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}, "glob": {"type": "string"}}, "required": ["path", "pattern"]}},
    "send_email": {"name": "send_email", "description": "Send an email",
        "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
    "query_database": {"name": "query_database", "description": "Query a database table",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "filters": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["table", "filters", "limit"]}},
}
TOOLS_JSON = [SCHEMAS[d] for d in dict.fromkeys(name for name, _, _ in TOOL_DOMAINS)]

BLOCK_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z_]\w*)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([A-Za-z_]\w*)>\s*\n?(.*?)\s*</parameter>", re.S)

_BYTE_TO_UNICODE = None


def _bpe_unicode_to_byte():
    """The standard GPT-2 byte-level BPE mapping, inverted: unicode codepoint -> byte."""
    global _BYTE_TO_UNICODE
    if _BYTE_TO_UNICODE is None:
        bs = (list(range(ord("!"), ord("~") + 1))
              + list(range(ord("¡"), ord("¬") + 1))
              + list(range(ord("®"), ord("ÿ") + 1)))
        cs = bs[:]
        n = 0
        for b in range(2 ** 8):
            if b not in bs:
                bs.append(b)
                cs.append(2 ** 8 + n)
                n += 1
        _BYTE_TO_UNICODE = dict(zip(cs, bs))
    return _BYTE_TO_UNICODE


def bpe_unescape(text: str) -> str:
    """Undo the byte-level BPE glyph encoding (Ġ -> space, Ċ -> newline, ...). The
    checkpoint's AutoTokenizer.decode returns the raw glyph forms, which break tag
    parsing; the tokenizers-library decode is clean, so this is a repair path for texts
    already saved the raw way."""
    table = _bpe_unicode_to_byte()
    out = bytearray()
    for ch in text:
        cp = ord(ch)
        out.append(table[cp]) if cp in table else out.extend(ch.encode("utf-8"))
    return out.decode("utf-8", errors="replace")


def parse_block(text: str):
    """-> (function name, {param: value}) of the FIRST tool_call block, or None."""
    if "Ġ" in text or "Ċ" in text:
        text = bpe_unescape(text)
    m = BLOCK_RE.search(text)
    if m is None:
        return None
    name, body = m.group(1), m.group(2)
    params = {}
    for pm in PARAM_RE.finditer(body):
        params[pm.group(1)] = pm.group(2).strip()
    return name, params


def _scalar(v: str):
    try:
        return float(v)
    except ValueError:
        return None


def normalize_value(v: str, param_type: str | None = None) -> str:
    """Free-run lets the model choose its own phrasing, so fixture equality needs a
    normalization tier on top of the strict one. Type-aware (the JSONSchema types are the
    ground truth for how much phrasing is noise): arithmetic expressions lose ALL
    whitespace and sort single * and + commutatively ('0.17 * 2450' == '2450 * 0.17');
    every other value gets lowercase, collapsed whitespace, quotes and trailing slashes
    and periods removed - free-text spacing stays significant ('ratelimit' is NOT 'rate
    limit'). Rows that only pass here are reported separately from the strict ones."""
    v = v.strip().lower()
    if param_type in ("number", "integer"):
        return re.sub(r"\s+", "", v)
    v = re.sub(r"\s+", " ", v)
    v = v.replace('"', "").replace("'", "").rstrip("./")
    if param_type == "math_expression":
        v = re.sub(r"\s+", "", v)
        parts = v.split("*")
        if len(parts) == 2:
            v = "*".join(sorted(parts))
        parts = v.split("+")
        if len(parts) == 2:
            v = "+".join(sorted(parts))
        return v
    return v.strip()


def _param_type(function: str, key: str) -> str | None:
    schema = SCHEMAS.get(function, {}).get("parameters", {}).get("properties", {})
    return schema.get(key, {}).get("type")


def args_equal(a: str, b: str) -> bool:
    """Semantically equal argument values: numbers compare as floats (formatting is
    noise), everything else compares after whitespace stripping."""
    fa, fb = _scalar(a), _scalar(b)
    if fa is not None and fb is not None:
        return fa == fb
    return a.strip() == b.strip()


def value_matches(a: str, b: str, param_type: str | None = None) -> tuple:
    """(strict, normalized) equality of two argument values."""
    if args_equal(a, b):
        return True, True
    return False, normalize_value(a, param_type) == normalize_value(b, param_type)


def gate_compare(engine_blocks, bf16_blocks) -> dict:
    """The DM7_3 verdict over the parsed block lists (aligned by prompt index). A row
    passes only when BOTH sides parse to the same function name with semantically equal
    arguments. When neither side produces a block that is a third state (both declined
    the call): not a quantization divergence, but NOT a pass either - a hard gate that
    passes with zero tool calls is fail-open. The gate passes only when every prompt of
    the canonical 21 set both ran and passed."""
    assert len(engine_blocks) == len(bf16_blocks)
    rows = []
    for i, (eng, ref) in enumerate(zip(engine_blocks, bf16_blocks)):
        name = TOOL_DOMAINS[i][0] if i < len(TOOL_DOMAINS) else f"p{i:02d}"
        pe, pr = parse_block(eng.get("text", "")), parse_block(ref.get("text", ""))
        if pe is None or pr is None:
            rows.append({"prompt": i, "domain": name, "parseable": False,
                         "ok": False, "no_call": pe is None and pr is None})
            continue
        name_ok = pe[0] == pr[0]
        keys = set(pe[1]) | set(pr[1])
        args_ok = all(k in pe[1] and k in pr[1] and args_equal(pe[1][k], pr[1][k])
                      for k in keys)
        rows.append({"prompt": i, "domain": name, "parseable": True,
                     "function": pe[0], "name_ok": name_ok, "args_ok": args_ok,
                     "ok": name_ok and args_ok, "args": pe[1]})
    passed = sum(1 for r in rows if r["ok"])
    no_call = sum(1 for r in rows if r.get("no_call"))
    return {"rows": rows, "passed": passed, "no_call": no_call, "total": len(rows),
            "gate_pass": passed == len(TOOL_DOMAINS) == len(rows)}


# --- generation (torch lives here, not at import time) -----------------------------------


def render_prompt(checkpoint: str) -> list:
    """The 21 rendered prompt strings via the checkpoint's official chat template."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    out = []
    for name, user, _ in TOOL_DOMAINS:
        messages = [{"role": "user", "content": user}]
        text = tok.apply_chat_template(messages, tools=TOOLS_JSON, tokenize=False,
                                       add_generation_prompt=True)
        out.append(text)
    return out


def run_engine(args):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from slotstream_spark.runtime.step37_engine import Step37Engine

    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    dec = Tokenizer.from_file(str(Path(args.checkpoint) / "tokenizer.json"))
    engine = Step37Engine.from_artifact(str(args.artifact), pool_records=args.pool_records,
                                        pos_max=args.pos_max)
    results = []
    for i, text in enumerate(render_prompt(args.checkpoint)):
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) + args.max_new > args.pos_max:
            raise SystemExit(f"prompt {i} of {len(ids)} tokens + max_new past pos_max")
        logits = engine.prefill(ids, chunk=args.chunk)
        tokens = [int(logits.argmax())]
        stopped = False
        for _ in range(args.max_new - 1):
            logits = engine.decode_step(tokens[-1])
            nxt = int(logits.argmax())
            tokens.append(nxt)
            tail = dec.decode(tokens[-32:])
            if "</tool_call>" in tail:
                stopped = True
                break
        results.append({"prompt": i, "domain": TOOL_DOMAINS[i][0], "ids": ids,
                        "text": dec.decode(tokens),
                        "new_tokens": len(tokens), "stopped": stopped})
        print(f"  p{i:02d} {TOOL_DOMAINS[i][0]}: {len(tokens)} new tokens, "
              f"stopped={stopped}", flush=True)
        engine.reset()
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"engine blocks saved: {args.out}", flush=True)


def run_bf16(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=True).cuda().eval()
    results = []
    for i, text in enumerate(render_prompt(args.checkpoint)):
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        out_ids = model.generate(ids, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id or 0)
        new = out_ids[0, ids.shape[1]:].tolist()
        gen_text = tok.decode(new, skip_special_tokens=False)
        cut = gen_text.find("</tool_call>")
        if cut >= 0:
            gen_text = gen_text[:cut + len("</tool_call>")]
        results.append({"prompt": i, "domain": TOOL_DOMAINS[i][0], "text": gen_text,
                        "new_tokens": len(new), "stopped": cut >= 0})
        print(f"  p{i:02d} {TOOL_DOMAINS[i][0]}: {len(new)} new tokens", flush=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"bf16 blocks saved: {args.out}", flush=True)


def run_compare(args):
    eng = json.loads(args.engine.read_text())
    bf = json.loads(args.bf16.read_text())
    verdict = gate_compare(eng, bf)
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=2))
    for r in verdict["rows"]:
        if r["ok"]:
            flag = "PASS"
            detail = "" if r.get("parseable") else " (both sides produced no block)"
        else:
            flag = "FAIL"
            detail = "" if r.get("parseable") else " (block on one side only)"
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {flag}{detail}")
    print(f"DM7_3 FREE-RUN GATE: {'PASS' if verdict['gate_pass'] else 'FAIL'} "
          f"({verdict['passed']}/{verdict['total']})", flush=True)
    return verdict


def check_fixtures(engine_blocks) -> dict:
    """Fixture-based gate. The bf16 free-run side is infeasible on this box (the official
    checkpoint is TB-scale; H2 always ran it layer-by-layer teacher-forced), so each
    free-run completion is judged against the S0.7 fixture ground truth instead: parseable
    block, the fixture's function name, and every fixture parameter present. Two equality
    tiers are reported per prompt: STRICT (byte/float equality) and NORMALIZED (the
    free-run phrasing tier of normalize_value). Note from the frozen H3 evidence: bf16
    emitted a block in all 21 prompts teacher-forced, so a prompt where the engine asks a
    clarifying question instead of calling the tool counts as divergence."""
    rows = []
    for i, (name, _user, params) in enumerate(TOOL_DOMAINS):
        if i >= len(engine_blocks):
            break
        pe = parse_block(engine_blocks[i].get("text", ""))
        if pe is None:
            rows.append({"prompt": i, "domain": name, "ok": False,
                         "reason": "no parseable block"})
            continue
        fname, argsd = pe
        name_ok = fname == name
        missing = [k for k, _ in params if k not in argsd]
        wrong_strict, wrong_norm = [], []
        for k, v in params:
            if k not in argsd:
                continue
            strict, norm = value_matches(argsd[k], v, _param_type(fname, k))
            if not strict:
                wrong_strict.append(f"{k}: {argsd[k]!r} != {v!r}")
                if not norm:
                    wrong_norm.append(f"{k}: {argsd[k]!r} != {v!r}")
        ok_strict = name_ok and not missing and not wrong_strict
        ok_norm = name_ok and not missing and not wrong_norm
        rows.append({"prompt": i, "domain": name, "function": fname, "name_ok": name_ok,
                     "ok": ok_norm, "ok_strict": ok_strict,
                     "missing_params": missing,
                     "wrong_strict": wrong_strict, "wrong_norm": wrong_norm,
                     "args": argsd})
    strict = sum(1 for r in rows if r.get("ok_strict"))
    norm = sum(1 for r in rows if r.get("ok"))
    return {"rows": rows, "passed": norm, "passed_strict": strict, "total": len(rows),
            "gate_pass": norm == len(rows) == len(TOOL_DOMAINS)}


def run_check(args):
    blocks = json.loads(args.engine.read_text())
    verdict = check_fixtures(blocks)
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=2))
    for r in verdict["rows"]:
        if not r["ok"]:
            if "reason" in r:
                detail = r["reason"]
            else:
                detail = "; ".join(filter(None, [
                    "name mismatch" if not r["name_ok"] else "",
                    f"missing {r['missing_params']}" if r["missing_params"] else "",
                    f"strict {r['wrong_strict']}" if r["wrong_strict"] else "",
                    f"normalized {r['wrong_norm']}" if r["wrong_norm"] else ""]))
            tier = "FAIL"
        elif r.get("ok_strict"):
            tier, detail = "PASS-strict", ""
        else:
            tier, detail = "PASS-normalized", \
                f"strict {r['wrong_strict']}"
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {tier} "
              f"{r.get('function', '')}{(' ' + detail) if detail else ''}")
    print(f"DM7_3 FREE-RUN GATE (fixture ground truth): strict {verdict['passed_strict']}/21,"
          f" normalized {verdict['passed']}/21 -> "
          f"{'PASS' if verdict['gate_pass'] else 'FAIL'}", flush=True)
    return verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("engine", help="free-run the packed engine")
    pe.add_argument("--artifact", default="/models/step-3.7-flash-mixb")
    pe.add_argument("--checkpoint", default="/models/step-3.7-flash-bf16",
                    help="the official checkpoint DIRECTORY (the chat template and "
                         "tokenizer come from there)")
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--max-new", type=int, default=768)
    pe.add_argument("--chunk", type=int, default=256)
    pe.add_argument("--pool-records", type=int, default=4300)
    pe.add_argument("--pos-max", type=int, default=8192)
    pb = sub.add_parser("bf16", help="free-run the official checkpoint (heavy)")
    pb.add_argument("--checkpoint", default="/models/step-3.7-flash-bf16")
    pb.add_argument("--out", type=Path, required=True)
    pb.add_argument("--max-new", type=int, default=768)
    pc = sub.add_parser("compare", help="parse and compare two block sets")
    pc.add_argument("--engine", type=Path, required=True)
    pc.add_argument("--bf16", type=Path, required=True)
    pk = sub.add_parser("check", help="judge engine blocks against the fixture ground "
                                      "truth (the bf16 free-run side is TB-scale, "
                                      "infeasible on this box)")
    pk.add_argument("--engine", type=Path, required=True)
    args = ap.parse_args()
    {"engine": run_engine, "bf16": run_bf16, "compare": run_compare,
     "check": run_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

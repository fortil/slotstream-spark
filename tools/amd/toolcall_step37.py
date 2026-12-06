#!/usr/bin/env python3
"""DM7_3 hard gate (familias-dm7-step-weights-v3): free-run tool-calling of the packed
STEP37 engine vs the bf16 reference on the 21 official-template prompts of the S0.7 probe.

PASS requires, per prompt: a parseable <tool_call> block, the identical function name and
semantically equal argument values on both sides, judged by the one schema-typed
comparator `args_match` (rules in its docstring) that `check` uses as well. The prompts
and JSONSchema tool definitions are the S0.7 fixtures (7 domains x 3 phrasings, the set
the H3 record familias-step-h3-s07-tools.md measured on) with two prompt corrections from
the H4 measurement review: p03 carries an explicit date instead of "next Tuesday" and p05
states the year. This module imports torch only inside the generation subcommands, so
`compare`, `check` and the unit tests run anywhere.

Subcommands:
  engine --artifact ... --checkpoint ... --out blocks_engine.json
      Free-run the packed engine (greedy, stopped at the closing </tool_call>, at the
      turn end <|im_end|> or at --max-new, default 1024) over the 21 prompts, behind the
      fail-closed UMA preflight. The JSON keeps the generated ids next to the text.
  bf16 --checkpoint ... --out blocks_bf16.json
      The same free-run through the official checkpoint via transformers (the heavy side:
      load it only in the full coexistence window).
  compare --engine blocks_engine.json --bf16 blocks_bf16.json
      Parse both block sets and print the gate table plus the verdict.
  check --engine blocks_engine.json
      Screen the engine blocks against the fixtures (not the DM7_3 gate: the binding
      judge is the bf16 re-scoring, record familias-dm7-h4-toolgate).
"""
import argparse
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

# --- the S0.7 fixtures: 21 prompts, 7 domains, canonical order (p00..p20) ----------------

TOOL_DOMAINS = [
    ("get_weather", "What is the weather like in Paris right now? Use the weather tool.",
     [("city", "Paris"), ("unit", "celsius")]),
    ("get_weather", "How is the weather in Tokyo today, in fahrenheit?",
     [("city", "Tokyo"), ("unit", "fahrenheit")]),
    ("get_weather", "Check the current conditions in Berlin for me, celsius please.",
     [("city", "Berlin"), ("unit", "celsius")]),
    ("create_event", "Please schedule a team sync on Tuesday 2026-12-08 at 10:00 for 45 minutes in the Engineering calendar.",
     [("title", "Team sync"), ("date", "2026-12-08"), ("time", "10:00"), ("duration_minutes", "45"), ("calendar", "Engineering")]),
    ("create_event", "Add a dentist appointment on 2026-12-15 at 09:30, 60 minutes, personal calendar.",
     [("title", "Dentist appointment"), ("date", "2026-12-15"), ("time", "09:30"), ("duration_minutes", "60"), ("calendar", "personal")]),
    ("create_event", "Book a quarterly review meeting on March 3rd, 2027 at 14:00 lasting 90 minutes in the Work calendar.",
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
     [("table", "orders"), ("filters", "ORDER BY total_amount DESC"), ("limit", "5")]),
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


# --- the one schema-typed comparator (check and compare both use it) ----------------------

# Comparison types that refine a JSONSchema "string" without touching the schema the chat
# template renders (the tool definitions the model sees stay the S0.7 ones).
COMPARE_TYPES = {("search_files", "path"): "path"}

_NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_EXPR_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|(.))")


def param_kind(function: str, key: str) -> str:
    """The comparison kind of one argument: 'enum', 'integer', 'number',
    'math_expression', 'path' or 'string' (the default, also for unknown keys)."""
    if (function, key) in COMPARE_TYPES:
        return COMPARE_TYPES[(function, key)]
    prop = SCHEMAS.get(function, {}).get("parameters", {}).get("properties", {}).get(key, {})
    if "enum" in prop:
        return "enum"
    t = prop.get("type")
    return t if t in ("integer", "number", "math_expression") else "string"


def _number(v: str):
    """Exact value of a plain numeric literal, or None. Internal whitespace is rejected:
    '4 5' is not 45."""
    v = v.strip()
    if not _NUM_RE.fullmatch(v):
        return None
    return Fraction(v)


def eval_expression(v: str):
    """Exact Fraction value of an arithmetic expression over numeric literals, + - * /,
    unary sign and parentheses, by a recursive-descent parser (no eval()). None when the
    text uses anything else (a function call, %, a name) or divides by zero."""
    toks = []
    pos = 0
    v = v.strip()
    while pos < len(v):
        m = _EXPR_TOKEN_RE.match(v, pos)
        if m is None:
            break
        pos = m.end()
        if m.group(1) is not None:
            toks.append(Fraction(m.group(1)))
        elif m.group(2) in "+-*/()":
            toks.append(m.group(2))
        elif m.group(2).strip():
            return None
    i = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def take():
        nonlocal i
        i += 1
        return toks[i - 1]

    def expr():
        val = term()
        while peek() in ("+", "-"):
            op = take()
            rhs = term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def term():
        val = factor()
        while peek() in ("*", "/"):
            op = take()
            rhs = factor()
            val = val * rhs if op == "*" else val / rhs
        return val

    def factor():
        t = peek()
        if t in ("+", "-"):
            take()
            val = factor()
            return val if t == "+" else -val
        if t == "(":
            take()
            val = expr()
            if take() != ")":
                raise ValueError("unbalanced")
            return val
        if isinstance(t, Fraction):
            return take()
        raise ValueError("unexpected token")

    if not toks:
        return None
    try:
        val = expr()
    except (ValueError, ZeroDivisionError, IndexError):
        return None
    return val if i == len(toks) else None


def canonical(v: str, kind: str):
    """Canonical form of one argument value for its comparison kind. Two values are equal
    when their canonical forms are equal:

    - integer / number: the exact Fraction of a plain numeric literal ('45' == '45.0',
      '250' == '250.00'); an integer must be integral; internal whitespace ('4 5') or any
      other text makes the value invalid, and an invalid value only equals the identical
      stripped text.
    - math_expression: the exact Fraction value of the expression over + - * / and
      parentheses ('2450 * 0.17' == '0.17*2450' == '17/100*2450'); an expression outside
      that grammar ('sqrt(8281)') falls back to its text with all whitespace removed,
      case kept.
    - enum: stripped, whitespace collapsed, case-insensitive (the only case-insensitive
      kind: the schema fixes the vocabulary).
    - path: stripped, trailing slashes removed and nothing else ('src/' == 'src', but a
      trailing period stays).
    - string (free text, the default): whitespace collapsed to single spaces and stripped,
      double and single quotes removed; case and every other character significant
      ('TODO' != 'todo', 'rate limit' != 'ratelimit')."""
    if kind in ("integer", "number"):
        n = _number(v)
        if n is not None and (kind == "number" or n.denominator == 1):
            return ("num", n)
        return ("invalid", v.strip())
    if kind == "math_expression":
        n = eval_expression(v)
        return ("num", n) if n is not None else ("expr", re.sub(r"\s+", "", v))
    if kind == "enum":
        return ("str", re.sub(r"\s+", " ", v).strip().casefold())
    if kind == "path":
        p = v.strip()
        while len(p) > 1 and p.endswith("/"):
            p = p[:-1]
        return ("str", p)
    return ("str", re.sub(r"\s+", " ", v.replace('"', "").replace("'", "")).strip())


def args_match(function: str, got: dict, want: dict) -> dict:
    """Compare two argument dicts of `function` key by key over the UNION of their keys:
    a parameter only one side has (invented or omitted) is a mismatch, exactly like a
    wrong value. -> {'ok', 'missing' (in want only), 'extra' (in got only), 'wrong'}."""
    missing = sorted(k for k in want if k not in got)
    extra = sorted(k for k in got if k not in want)
    wrong = []
    for k in sorted(set(got) & set(want)):
        kind = param_kind(function, k)
        if canonical(got[k], kind) != canonical(want[k], kind):
            wrong.append(f"{k}: {got[k]!r} != {want[k]!r} ({kind})")
    return {"ok": not (missing or extra or wrong), "missing": missing, "extra": extra,
            "wrong": wrong}


def gate_compare(engine_blocks, bf16_blocks) -> dict:
    """The DM7_3 verdict over the parsed block lists (aligned by prompt index). A row
    passes only when BOTH sides parse to the same function name with equal arguments
    under `args_match` (engine side as got, bf16 side as want). When neither side
    produces a block that is a third state (both declined the call): not a quantization
    divergence, but NOT a pass either - a hard gate that passes with zero tool calls is
    fail-open. The gate passes only when every prompt of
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
        m = args_match(pe[0], pe[1], pr[1])
        args_ok = m["ok"]
        rows.append({"prompt": i, "domain": name, "parseable": True,
                     "function": pe[0], "name_ok": name_ok, "args_ok": args_ok,
                     "mismatch": m,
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


TURN_END = "<|im_end|>"
TOOL_END = "</tool_call>"


def stop_reason(tail_text: str, last_id: int, turn_end_id) -> str | None:
    """Why free-run decoding stops after the latest token, or None to go on: 'tool_call'
    when the decoded tail closes a block, 'turn_end' when the model ends its turn (the
    <|im_end|> id, or its text in a tail decoded with special tokens kept). Without the
    turn-end stop a model that answers in prose keeps decoding and invents turns."""
    if TOOL_END in tail_text:
        return "tool_call"
    if (turn_end_id is not None and last_id == turn_end_id) or TURN_END in tail_text:
        return "turn_end"
    return None


def _free_mem_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    raise SystemExit("cannot read MemAvailable - refusing to run blind")


NEIGHBOR_BASELINE_GTT_MIB = 35_074   # ia-local PR #230: router moved to one KV slot, three stable readings 2026-12-06
NEIGHBOR_SLACK_MIB = 4_538           # allow the idle jitter; above this it is serving


def _gtt_used_mib() -> int:
    """Summed GTT counters over the host's cards, in MiB (the counters are BYTES)."""
    total = 0
    for card in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            total += int(card.read_text()) // (2 ** 20)
        except OSError:
            pass
    return total


def _preflight(pos_max: int, pool_records: int, prompt_tokens: int, chunk: int) -> dict:
    """Fail-closed UMA preflight before the engine is built, the serve_step37 pattern:
    the step37_engine budget against MemAvailable minus the DM12 OS floor, plus the
    neighbor's LIVE GTT guard. Router history: with four KV slots its pool grew from the
    ~34.7 GiB resting baseline to ~99 GiB under serving load and the global OOM then
    took this process (the 2026-12-05 night-chain incident: the byte budget passed at
    start and the run died within a minute of the neighbor waking); since 2026-12-06 it
    runs one slot (ia-local PR #230 - resting 35,074 MiB, 5.4 KiB/token measured), and
    the historic multi-slot figures are the reversal case in the serving-config decision,
    so a start during a burst is still refused like serve does."""
    from slotstream_spark.runtime.step37_engine import (
        DM12_FLOOR_MIB, preflight_decide, preflight_need_mib)
    parts = preflight_need_mib(pos_max, pool_records, prompt_tokens, chunk=chunk)
    free = _free_mem_mib()
    gtt = _gtt_used_mib()
    ok = preflight_decide(parts["need_mib"], free, DM12_FLOOR_MIB) and \
        gtt <= NEIGHBOR_BASELINE_GTT_MIB + NEIGHBOR_SLACK_MIB
    print(f"preflight[toolcall]: need {parts['need_mib']} MiB (pool {pool_records} records, "
          f"pos_max {pos_max}, longest prompt {prompt_tokens}, chunk {chunk}) vs free "
          f"{free} MiB - {DM12_FLOOR_MIB} floor, GTT {gtt} MiB vs neighbor baseline "
          f"{NEIGHBOR_BASELINE_GTT_MIB} + {NEIGHBOR_SLACK_MIB} slack -> "
          f"{'OK' if ok else 'REFUSED'}", flush=True)
    if not ok:
        raise SystemExit("UMA preflight failed: lower --pool-records / --pos-max / --chunk "
                         "or free the host; a GTT above the neighbor baseline means the "
                         "resident service is awake and will grow further (DM12 keeps a "
                         "12 GiB OS floor)")
    return {"need_mib": parts["need_mib"], "free_mib": free, "floor_mib": DM12_FLOOR_MIB,
            "gtt_mib": gtt}


def run_engine(args):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    dec = Tokenizer.from_file(str(Path(args.checkpoint) / "tokenizer.json"))
    turn_end_id = dec.token_to_id(TURN_END)
    prompts = [tok(text, add_special_tokens=False).input_ids
               for text in render_prompt(args.checkpoint)]
    for i, ids in enumerate(prompts):
        if len(ids) + args.max_new > args.pos_max:
            raise SystemExit(f"prompt {i} of {len(ids)} tokens + max_new past pos_max")
    _preflight(args.pos_max, args.pool_records, max(len(ids) for ids in prompts),
                     args.chunk)

    from slotstream_spark.runtime.step37_engine import Step37Engine
    engine = Step37Engine.from_artifact(str(args.artifact), pool_records=args.pool_records,
                                        pos_max=args.pos_max)
    results = []
    for i, ids in enumerate(prompts):
        logits = engine.prefill(ids, chunk=args.chunk)
        tokens = [int(logits.argmax())]
        reason = stop_reason(dec.decode(tokens, skip_special_tokens=False), tokens[-1],
                             turn_end_id)
        while reason is None and len(tokens) < args.max_new:
            logits = engine.decode_step(tokens[-1])
            tokens.append(int(logits.argmax()))
            reason = stop_reason(dec.decode(tokens[-32:], skip_special_tokens=False),
                                 tokens[-1], turn_end_id)
        results.append({"prompt": i, "domain": TOOL_DOMAINS[i][0], "ids": ids,
                        "gen_ids": tokens, "text": dec.decode(tokens),
                        "new_tokens": len(tokens), "stopped": reason is not None,
                        "stop_reason": reason or "max_new"})
        print(f"  p{i:02d} {TOOL_DOMAINS[i][0]}: {len(tokens)} new tokens, "
              f"stop={reason or 'max_new'}", flush=True)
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
        flag = "PASS" if r["ok"] else "FAIL"
        if r.get("no_call"):
            detail = " (no block on either side: third state, not a pass)"
        elif not r.get("parseable"):
            detail = " (block on one side only)"
        elif not r["ok"]:
            m = r["mismatch"]
            detail = " " + "; ".join(filter(None, [
                "name mismatch" if not r["name_ok"] else "",
                f"missing {m['missing']}" if m["missing"] else "",
                f"extra {m['extra']}" if m["extra"] else "",
                f"wrong {m['wrong']}" if m["wrong"] else ""]))
        else:
            detail = ""
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {flag}{detail}")
    print(f"DM7_3 FREE-RUN GATE: {'PASS' if verdict['gate_pass'] else 'FAIL'} "
          f"({verdict['passed']}/{verdict['total']})", flush=True)
    return verdict


def check_fixtures(engine_blocks) -> dict:
    """Fixture screen, NOT the DM7_3 gate (record familias-dm7-h4-toolgate: fixtures are a
    teacher-forced answer key, the binding judge is the bf16 re-scoring). Each free-run
    completion is judged against the fixture: parseable block, the fixture's function name
    and `args_match` over the union of keys - the same comparator `gate_compare` uses, so
    an invented parameter fails here exactly as it fails there."""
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
        m = args_match(name, argsd, dict(params))
        rows.append({"prompt": i, "domain": name, "function": fname, "name_ok": name_ok,
                     "ok": name_ok and m["ok"], "mismatch": m, "args": argsd})
    passed = sum(1 for r in rows if r["ok"])
    return {"rows": rows, "passed": passed, "total": len(rows),
            "screen_pass": passed == len(rows) == len(TOOL_DOMAINS)}


def run_check(args):
    blocks = json.loads(args.engine.read_text())
    verdict = check_fixtures(blocks)
    print(json.dumps({k: v for k, v in verdict.items() if k != "rows"}, indent=2))
    for r in verdict["rows"]:
        if r["ok"]:
            tier, detail = "PASS", ""
        elif "reason" in r:
            tier, detail = "FAIL", r["reason"]
        else:
            m = r["mismatch"]
            tier = "FAIL"
            detail = "; ".join(filter(None, [
                "name mismatch" if not r["name_ok"] else "",
                f"missing {m['missing']}" if m["missing"] else "",
                f"extra {m['extra']}" if m["extra"] else "",
                f"wrong {m['wrong']}" if m["wrong"] else ""]))
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {tier} "
              f"{r.get('function', '')}{(' ' + detail) if detail else ''}")
    print(f"fixture screen (not the DM7_3 gate): {verdict['passed']}/{verdict['total']} -> "
          f"{'PASS' if verdict['screen_pass'] else 'FAIL'}", flush=True)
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
    pe.add_argument("--max-new", type=int, default=1024)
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
    pk = sub.add_parser("check", help="screen engine blocks against the fixtures (not the "
                                      "DM7_3 gate: the bf16 re-scoring is the judge)")
    pk.add_argument("--engine", type=Path, required=True)
    args = ap.parse_args()
    {"engine": run_engine, "bf16": run_bf16, "compare": run_compare,
     "check": run_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

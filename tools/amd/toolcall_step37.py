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
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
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


def parse_block(text: str):
    """-> (function name, {param: value}) of the FIRST tool_call block, or None."""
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


def args_equal(a: str, b: str) -> bool:
    """Semantically equal argument values: numbers compare as floats (formatting is
    noise), everything else compares after whitespace stripping."""
    fa, fb = _scalar(a), _scalar(b)
    if fa is not None and fb is not None:
        return fa == fb
    return a.strip() == b.strip()


def gate_compare(engine_blocks, bf16_blocks) -> dict:
    """The DM7_3 verdict over the parsed block lists (aligned by prompt index). The gate
    passes only when every prompt of the canonical 21 set was run and passed."""
    assert len(engine_blocks) == len(bf16_blocks)
    rows = []
    for i, (eng, ref) in enumerate(zip(engine_blocks, bf16_blocks)):
        name = TOOL_DOMAINS[i][0] if i < len(TOOL_DOMAINS) else f"p{i:02d}"
        pe, pr = parse_block(eng.get("text", "")), parse_block(ref.get("text", ""))
        if pe is None or pr is None:
            rows.append({"prompt": i, "domain": name, "parseable": False})
            continue
        name_ok = pe[0] == pr[0]
        keys = set(pe[1]) | set(pr[1])
        args_ok = all(k in pe[1] and k in pr[1] and args_equal(pe[1][k], pr[1][k])
                      for k in keys)
        rows.append({"prompt": i, "domain": name, "parseable": True,
                     "function": pe[0], "name_ok": name_ok, "args_ok": args_ok,
                     "args": pe[1]})
    passed = sum(1 for r in rows if r.get("parseable") and r.get("name_ok") and r.get("args_ok"))
    return {"rows": rows, "passed": passed, "total": len(rows),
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
    from transformers import AutoTokenizer
    from slotstream_spark.runtime.step37_engine import Step37Engine

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    engine = Step37Engine.from_artifact(str(args.artifact), pool_records=args.pool_records,
                                        pos_max=args.pos_max)
    results = []
    for i, text in enumerate(render_prompt(args.tokenizer)):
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
            tail = tok.decode(tokens[-32:], skip_special_tokens=False)
            if "</tool_call>" in tail:
                stopped = True
                break
        results.append({"prompt": i, "domain": TOOL_DOMAINS[i][0], "ids": ids,
                        "text": tok.decode(tokens, skip_special_tokens=False),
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
        flag = "PASS" if (r.get("parseable") and r.get("name_ok") and r.get("args_ok")) \
            else "FAIL"
        detail = "" if r.get("parseable") else " (unparseable)"
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {flag}{detail}")
    print(f"DM7_3 FREE-RUN GATE: {'PASS' if verdict['gate_pass'] else 'FAIL'} "
          f"({verdict['passed']}/{verdict['total']})", flush=True)
    return verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("engine", help="free-run the packed engine")
    pe.add_argument("--artifact", default="/models/step-3.7-flash-mixb")
    pe.add_argument("--tokenizer", default="/models/step-3.7-flash-bf16/tokenizer.json")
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
    args = ap.parse_args()
    {"engine": run_engine, "bf16": run_bf16, "compare": run_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

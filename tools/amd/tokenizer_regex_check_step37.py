#!/usr/bin/env python3
"""Tokenizer regex check for the STEP37 tool-call prompts (H4 measurement review, MENOR on
the tokenizer warning). Loading the official checkpoint's AutoTokenizer warns that its
pre-tokenizer regex is wrong and suggests fix_mistral_regex=True. This tool renders the
21 tool-call prompts with the official chat template (toolcall_step37.render_prompt) and
tokenizes each one twice, with the checkpoint as shipped and with fix_mistral_regex=True,
then reports per prompt whether the two id sequences differ and a summary.

No GPU and no model weights: only the tokenizer files of the checkpoint directory.

  tokenizer_regex_check_step37.py --checkpoint /models/step-3.7-flash-bf16 [--out r.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toolcall_step37 as tc  # noqa: E402


def first_diff(a: list, b: list):
    """Index of the first position where the two id lists differ, None if identical."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def diff_report(texts: list, encode_default, encode_fixed) -> dict:
    """Tokenize every text with both encoders (text -> list of ids) and compare."""
    rows = []
    for i, text in enumerate(texts):
        a, b = list(encode_default(text)), list(encode_fixed(text))
        fd = first_diff(a, b)
        rows.append({"prompt": i,
                     "domain": tc.TOOL_DOMAINS[i][0] if i < len(tc.TOOL_DOMAINS) else None,
                     "n_default": len(a), "n_fixed": len(b), "differ": fd is not None,
                     "first_diff": fd,
                     "default_ids_at_diff": a[fd:fd + 8] if fd is not None else [],
                     "fixed_ids_at_diff": b[fd:fd + 8] if fd is not None else []})
    differ = sum(1 for r in rows if r["differ"])
    return {"rows": rows, "total": len(rows), "differ": differ,
            "identical": len(rows) - differ}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="/models/step-3.7-flash-bf16",
                    help="the official checkpoint DIRECTORY (tokenizer and chat template)")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON copy of the report")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok_default = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    tok_fixed = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True,
                                              fix_mistral_regex=True)
    texts = tc.render_prompt(args.checkpoint)
    report = diff_report(
        texts,
        lambda t: tok_default(t, add_special_tokens=False).input_ids,
        lambda t: tok_fixed(t, add_special_tokens=False).input_ids)
    for r in report["rows"]:
        state = (f"DIFFER at {r['first_diff']}: {r['default_ids_at_diff']} vs "
                 f"{r['fixed_ids_at_diff']}") if r["differ"] else "identical"
        print(f"  p{r['prompt']:02d} {r['domain']:<18} {r['n_default']:>5} vs "
              f"{r['n_fixed']:>5} tokens  {state}")
    print(f"tokenizer regex check: {report['identical']}/{report['total']} identical, "
          f"{report['differ']} differ", flush=True)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

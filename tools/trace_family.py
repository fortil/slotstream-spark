#!/usr/bin/env python3
"""Routing trace capture over the heterogeneous regimes of the STEP37 AMD engine (plan-hip
step 10, the H3b workloads gate).

Runs the real-kernel prefill pass (tools/amd/quality_step37.py) once per regime corpus and
saves each regime's routing traces as `trace-<regime>.npz` with `ids` [tokens, 42, top_k]
int16 - the format tools/h_curve.py consumes for the CLOCK/LRU curve - plus a summary with
the CLOCK hit rate at the physical pool capacities. Regimes:

- wikitext: the pinned WikiText-2 test rows (the quality corpus, sha-checked);
- code: real Python/JSON files from the container's site-packages (the same source the
  S0.7 probe used), seeded shuffle;
- agents: the 21 official-template tool prompts and blocks of the S0.7 probe, re-rendered
  with the checkpoint tokenizer (imported from the local s07_tool_probe copy).

Run inside the slotstream-amd container, with the s07_tool_probe.py copy next to this file:
  PYTHONPATH=/work python tools/trace_family.py --wikitext-dir data/wikitext --out-dir data/traces
"""
import argparse
import glob
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "amd"))

import numpy as np  # noqa: E402

PHYSICAL_CAPACITIES = [4800, 5100, 5400]   # expert records resident (DM12 pool scale)


def clock_hit_rate(ids: np.ndarray, cap: int, n_layers: int, n_experts: int) -> float:
    """Global CLOCK cache over layer*n_experts+expert keys, H2 harness semantics: warmup on
    the first 20% of tokens, hit rate on the rest."""
    t_len, layers, top_k = ids.shape
    warmup = t_len // 5
    keys = [None] * cap
    ref = [False] * cap
    slot = {}
    hand = 0
    hits = 0
    total = 0
    for t in range(t_len):
        measure = t >= warmup
        for l in range(layers):
            for r in ids[t, l]:
                key = int(l) * n_experts + int(r)
                i = slot.get(key)
                if i is not None:
                    ref[i] = True
                    if measure:
                        hits += 1
                        total += 1
                    continue
                while ref[hand]:
                    ref[hand] = False
                    hand = (hand + 1) % cap
                old = keys[hand]
                if old is not None:
                    del slot[old]
                keys[hand] = key
                ref[hand] = False
                slot[key] = hand
                hand = (hand + 1) % cap
                if measure:
                    total += 1
    return hits / max(1, total)


def code_rows(limit_tokens: int, seed: int = 5) -> list[str]:
    """Real Python/JSON sources from site-packages (the S0.7 corpus source), seed-shuffled."""
    rng = random.Random(seed)
    py = sorted(glob.glob("/opt/venv/lib/python3.13/site-packages/**/*.py", recursive=True))
    js = sorted(glob.glob("/opt/venv/lib/python3.13/site-packages/**/*.json", recursive=True))
    rng.shuffle(py)
    rng.shuffle(js)
    texts = []
    total = 0
    for path in py + js:
        try:
            t = Path(path).read_text(errors="ignore")
        except OSError:
            continue
        if t.strip():
            texts.append(t)
            total += len(t)
            if total > limit_tokens * 3:   # chars -> tokens is roughly 3:1 for source code
                break
    return texts


def agent_rows() -> list[str]:
    """The S0.7 probe's official-template tool prompts with their tool_call blocks."""
    from transformers import AutoTokenizer
    import s07_tool_probe as s07
    tok = AutoTokenizer.from_pretrained("/models/step-3.7-flash-bf16", trust_remote_code=True)
    rows = []
    for fn, ask, params in s07.TOOL_DOMAINS:
        messages = [{"role": "user", "content": ask}]
        prompt_text = tok.apply_chat_template(messages, tools=[s07.SCHEMAS[fn]],
                                              tokenize=False, add_generation_prompt=True)
        rows.append(prompt_text + s07.build_block(fn, params))
    return rows


def run_regime(name: str, rows: list[str], args, out_dir: Path) -> Path:
    rows_file = out_dir / f"rows_{name}.json"
    rows_file.write_text(json.dumps(rows) + "\n")
    traces_file = out_dir / f"traces_{name}.npy"
    cmd = [sys.executable, str(ROOT / "tools" / "amd" / "quality_step37.py"),
           "--artifact", str(args.artifact), "--rows-file", str(rows_file),
           "--tokenizer", str(args.tokenizer), "--windows", str(args.windows),
           "--chunk", str(args.chunk), "--save-traces", str(traces_file),
           "--label", f"trace-{name}"]
    subprocess.run(cmd, check=True)
    traces = np.load(traces_file)
    npz = out_dir / f"trace-{name}.npz"
    np.savez(npz, ids=traces)
    return npz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--wikitext-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--regimes", default="wikitext,code,agents")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"regimes": {}, "physical_capacities": PHYSICAL_CAPACITIES}
    for name in args.regimes.split(","):
        name = name.strip()
        rows_sha = "unpinned"
        if name == "wikitext":
            rows_file = args.wikitext_dir / "test_rows.json"
            rows_sha = hashlib.sha256(rows_file.read_bytes()).hexdigest()
            pin = (args.wikitext_dir / "test_rows.sha256").read_text().strip()
            if rows_sha != pin:
                raise SystemExit(f"wikitext sha mismatch against the pin ({rows_sha[:12]})")
            rows = json.loads(rows_file.read_text())
        elif name == "code":
            rows = code_rows(args.windows * 2048)
        elif name == "agents":
            rows = agent_rows()
        else:
            raise SystemExit(f"unknown regime {name!r}")
        npz = run_regime(name, rows, args, args.out_dir)
        ids = np.load(npz)["ids"]
        h = {str(c): clock_hit_rate(ids, c, 42, 288) for c in PHYSICAL_CAPACITIES}
        summary["regimes"][name] = {"tokens": int(ids.shape[0]), "clock_h": h,
                                    "rows_sha": rows_sha, "trace": npz.name}
        print(f"{name}: {ids.shape[0]} tokens, CLOCK h at {PHYSICAL_CAPACITIES} -> {h}",
              flush=True)
    out = args.out_dir / "trace_family_summary.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"summary: {out}", flush=True)


if __name__ == "__main__":
    main()

"""Serving vertical entry point for the STEP37 Mix B engine on the AMD host (plan v3.5 H4,
slice 1). Three modes over `slotstream_spark.runtime.step37_engine`:

- smoke: prefill the start of the pinned WikiText window 0, greedy-decode a few tokens and
  print them, with the teacher-forced NLL of the last prefill position as the one-line
  sanity anchor against the frozen H2 window figure;
- ttft: one cold prompt (default 8192 tokens, one request, MTP off), report the prefill
  wall time as TTFT - the first token comes from the last prefill position, no decode step
  is involved - against the 60 s gate and the 48 s reference margin of H3;
- decode: prefill a short prompt, greedy-decode and report the steady-state median step,
  tokens/s end-to-end, the CLOCK pool hit rate and the miss bytes (pool defaults to 2048
  records = 24,960 MiB = 24.4 GiB; a 32,768-token serving window is set via
  --prompt-tokens/--max-new; the ~0.86 hit rate is a CLOCK-curve estimate and the decode
  speed it implies by the H4 linear method is ~1.9-2.0 tok/s, also an estimate, not
  measurements).

Fail-closed UMA preflight: resident + cache + pool bytes are computed before anything
loads and refused unless free memory covers them plus the 12 GiB OS floor of DM12
(record familias-dm6-dm12-coexistence.md). Summaries always print to stdout (the container
work tree is read-only); --out may copy the JSON to a /cache path.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from slotstream_spark.model.families import STEP37
from slotstream_spark.runtime.step37_engine import (
    DM12_FLOOR_MIB, RECORD_BYTES, Step37Engine, preflight_decide, preflight_need_mib)

MIB = 2 ** 20
NEIGHBOR_BASELINE_GTT_MIB = 35_074   # ia-local PR #230: router moved to one KV slot, three stable readings 2026-12-06
NEIGHBOR_SLACK_MIB = 4_538           # allow the idle jitter; above this it is serving


def _free_mem_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    raise SystemExit("cannot read MemAvailable - refusing to run blind")


def _gtt_used_mib() -> int:
    total = 0
    for card in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            total += int(card.read_text()) // (2 ** 20)   # the counters are in BYTES
        except OSError:
            pass
    return total


def _preflight(mode: str, pos_max: int, pool_records: int, prompt_tokens: int,
               chunk: int, pipelined: bool) -> dict:
    parts = preflight_need_mib(pos_max, pool_records, prompt_tokens, chunk=chunk,
                               pipelined_upload=pipelined)
    free = _free_mem_mib()
    gtt = _gtt_used_mib()
    # two guards: the byte budget against free memory, and the neighbor's LIVE footprint.
    # Router history: with four KV slots its pool grew from a ~34.7 GiB resting baseline
    # to ~99 GiB under serving load and started-run bursts got OOM-killed mid-flight;
    # since 2026-12-06 it runs ONE slot (ia-local PR #230) - resting 35,074 MiB, growth
    # 5.4 KiB/token measured on one 111K sequence (committed 35,656 MiB after it). The
    # historic multi-slot figures are the reversal case in the serving-config decision
    # (familias-step-h5-serving-config.md): if they return, this guard rejects the start
    ok = preflight_decide(parts["need_mib"], free, DM12_FLOOR_MIB) and \
        gtt <= NEIGHBOR_BASELINE_GTT_MIB + NEIGHBOR_SLACK_MIB
    path = "pipelined" if pipelined else "sync"
    line = (f"preflight[{mode}/{path}]: need {parts['need_mib']} MiB (residents "
            f"{parts['residents_mib']} + pool {pool_records} x {RECORD_BYTES // MIB} MiB "
            f"+ full caches {parts['full_caches_mib']} + prompt {parts['prompt_mib']} + "
            f"transient layer pool/staging {parts['transient_mib']} + chunk workspaces "
            f"{parts['workspace_mib']} + rings {parts['ring_mib']} + slack 512, exact "
            f"bytes ceil-rounded) vs free {free} MiB - {DM12_FLOOR_MIB} floor, GTT "
            f"{gtt} MiB vs neighbor baseline {NEIGHBOR_BASELINE_GTT_MIB} + "
            f"{NEIGHBOR_SLACK_MIB} slack -> {'OK' if ok else 'REFUSED'}")
    print(line, flush=True)
    if not ok:
        raise SystemExit("UMA preflight failed: lower --pool-records / --pos-max / "
                         "--prompt-tokens / --chunk, free the host, or WAIT - a GTT "
                         "above the neighbor baseline means it is serving and will "
                         "grow further (DM12 keeps a 12 GiB OS floor)")
    return {"need_mib": parts["need_mib"], "free_mib": free, "floor_mib": DM12_FLOOR_MIB,
            "gtt_mib": gtt, "parts": parts}


def _prompt_ids(args, n: int) -> torch.Tensor:
    """The first n tokens of the pinned WikiText window 0 (sha checked, the H2
    tokenization)."""
    rows_file = args.wikitext_dir / "test_rows.json"
    pin_file = args.wikitext_dir / "test_rows.sha256"
    rows = json.loads(rows_file.read_text())
    sha = hashlib.sha256(rows_file.read_bytes()).hexdigest()
    if sha != pin_file.read_text().strip():
        raise SystemExit("wikitext sha mismatch against the pin")
    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = [int(t) for t in tok.encode("\n\n".join(rows), add_special_tokens=False).ids]
    if len(ids) < n + 1:
        raise SystemExit(f"corpus too short for {n} prompt tokens")
    return torch.tensor(ids[:n], dtype=torch.long)


def run(args):
    if args.mode == "decode" and args.max_new < 2:
        raise SystemExit("decode mode needs --max-new >= 2 (the steady-state stats need "
                         "at least one decode step after the first sampled token)")
    pos_max = args.prompt_tokens + args.max_new + 64
    pool_records = args.pool_records
    if pool_records is None:
        pool_records = {"ttft": 336, "smoke": 1024, "decode": 2048}[args.mode]
    # the pipelined upload needs two pinned host staging buffers + two device ping-pong
    # pools (+7,020 MiB transient); decode serving stays SYNCHRONOUS - its steady
    # resident cost is the pool plus residents, the prefill transients free after ingest,
    # and this is the path the serving-config decision (familias-step-h5-serving-config)
    # budgets. The decode-gate figures were measured at pool 4000 and stay referenced by
    # the H4 record; the 2048 default is the coexistence configuration
    pipelined = args.mode != "decode" and not args.sync_upload
    pre = _preflight(args.mode, pos_max, pool_records, args.prompt_tokens, args.chunk,
                     pipelined)
    t0 = time.perf_counter()
    engine = Step37Engine.from_artifact(str(args.artifact), pool_records=pool_records,
                                        pos_max=pos_max, pipelined_upload=pipelined)
    print(f"residents + pool ready in {time.perf_counter() - t0:.0f}s "
          f"(pool {pool_records} records, pos_max {pos_max})", flush=True)
    full = _prompt_ids(args, args.prompt_tokens + 1)
    ids = full[:args.prompt_tokens]
    true_next = int(full[args.prompt_tokens])
    summary = {"mode": args.mode, "artifact": str(args.artifact),
               "prompt_tokens": args.prompt_tokens, "max_new": args.max_new,
               "chunk": args.chunk, "pool_records": pool_records, "pos_max": pos_max,
               "pipelined_upload": pipelined, "preflight": pre}

    if args.mode == "ttft":
        if args.sweep:
            chunks = [int(c) for c in args.sweep.split(",") if c.strip()]
            sweeps = []
            for c in chunks:
                engine.reset()
                prof = {}
                t1 = time.perf_counter()
                logits = engine.prefill(ids, chunk=c, profile=prof)
                ttft = time.perf_counter() - t1
                sweeps.append({"chunk": c, "ttft_s": round(ttft, 2),
                               "phases_s": {k: round(v, 2) for k, v in sorted(prof.items())},
                               "first_token": int(logits.argmax())})
                print(json.dumps(sweeps[-1]), flush=True)
            summary["sweep"] = sweeps
            print(json.dumps(summary, indent=2), flush=True)
            print("sweep done (each entry re-prefills the same prompt; the first entry "
                  "is the cold one)", flush=True)
            return summary
        t1 = time.perf_counter()
        logits = engine.prefill(ids, chunk=args.chunk)
        ttft = time.perf_counter() - t1
        first = int(logits.argmax())
        summary.update({"ttft_s": ttft, "first_token": first,
                        "gate_60s": ttft <= 60.0, "reference_48s": ttft <= 48.0})
        print(json.dumps(summary, indent=2), flush=True)
        print(f"TTFT cold {args.prompt_tokens} tokens = {ttft:.1f} s "
              f"(gate 60 s, H3 reference margin 48 s)", flush=True)
        return summary

    if args.mode == "decode":
        # the vara protocol (familias-vara-e2e): >= 5 warm-pool runs of the same prompt,
        # per-run (N-1)/sum over the measured window, the MEDIAN ACROSS RUNS is the gate
        # figure; run 1 carries the cold-pool miss storm and is reported separately
        runs = []
        for r in range(args.runs):
            engine.reset()
            tokens, info = engine.generate(ids, args.max_new, chunk=args.chunk)
            steps = info["steps_s"]
            warmup = args.max_new // 5
            measured = steps[warmup - 1:]   # aligned with the pool counters (205 steps at
            # max_new 256: measure from i = warmup, whose index is i-1)
            warm_tps = len(measured) / sum(measured) if measured else 0.0
            all_tps = len(steps) / sum(steps) if steps else 0.0
            p90 = sorted(measured)[int(len(measured) * 0.9)] if measured else 0.0
            runs.append({"run": r + 1, "e2e_tps_warm_window": round(warm_tps, 3),
                         "e2e_tps_all_steps": round(all_tps, 3),
                         "median_step_ms": round((info["median_step_s"] or 0) * 1000),
                         "p90_step_ms": round(p90 * 1000),
                         "pool_hit_rate": round(info["pool"]["hit_rate"], 4),
                         "pool_misses": info["pool"]["misses"],
                         "pool_bytes_read": info["pool"]["bytes_read"]})
            print(json.dumps(runs[-1]), flush=True)
        warm_list = [r["e2e_tps_warm_window"] for r in runs]
        median_tps = sorted(warm_list)[len(warm_list) // 2]
        summary["runs"] = runs
        summary["runs_n"] = args.runs
        summary["median_e2e_tps_warm"] = median_tps
        # the BINDING gate figure: median across runs of warm-pool E2E throughput
        summary["gate_2tps"] = bool(median_tps >= 2.0)
        print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2),
              flush=True)
        print(f"decode protocol ({args.runs} runs, warm pool): median E2E "
              f"{median_tps:.2f} tok/s -> gate >= 2.0: {summary['gate_2tps']}; "
              f"per-run warm figures: "
              f"{', '.join(f'{t:.2f}' for t in warm_list)}; run 1 all-steps mean "
              f"{runs[0]['e2e_tps_all_steps']:.2f} (first-request figure)", flush=True)
        return summary

    # smoke: greedy free run + the teacher-forced NLL of the last prefill position
    t1 = time.perf_counter()
    logits = engine.prefill(ids, chunk=args.chunk)
    prefill_s = time.perf_counter() - t1
    nll = -torch.log_softmax(logits.float(), -1)[true_next].item()
    tokens = [int(logits.argmax())]
    for _ in range(args.max_new - 1):
        logits = engine.decode_step(tokens[-1])
        tokens.append(int(logits.argmax()))
    text = Tokenizer.from_file(str(args.tokenizer)).decode(tokens)
    summary.update({"prefill_s": prefill_s, "first_token": tokens[0],
                    "true_next": true_next, "last_pos_nll": nll, "generated": text,
                    "generated_ids": tokens})
    print(json.dumps(summary, indent=2), flush=True)
    print(f"smoke: {len(tokens)} tokens; last-position NLL {nll:.3f} nats (ONE position, "
          f"indicative only - the frozen 0.192 nats figure is the window-0 mean over "
          f"2,047 positions, a different population); text: {text!r}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("smoke", "ttft", "decode"))
    ap.add_argument("--artifact", default="/models/step-3.7-flash-mixb")
    ap.add_argument("--tokenizer", default="/models/step-3.7-flash-bf16/tokenizer.json")
    ap.add_argument("--wikitext-dir", type=Path, default=Path("data/wikitext"))
    ap.add_argument("--prompt-tokens", type=int, default=None,
                    help="smoke 256, ttft 8192, decode 512")
    ap.add_argument("--max-new", type=int, default=None,
                    help="smoke 32, ttft 1 (unused), decode 256")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--sweep", default=None,
                    help="ttft mode: comma-separated chunk sizes to re-prefill the same "
                         "prompt with, printing the per-phase profile of each "
                         "(e.g. 256,512,1024,2048)")
    ap.add_argument("--runs", type=int, default=5,
                    help="decode mode: warm-pool protocol runs; the gate figure is the "
                         "median across runs of warm-window E2E throughput")
    ap.add_argument("--pool-records", type=int, default=None,
                    help="CLOCK pool slots; defaults per mode: 336 for ttft (prefill "
                         "streams its own pools), 1024 for smoke, 2048 for decode "
                         "(24,960 MiB = 24.4 GiB, coexistence with a one-slot "
                         "resident router)")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional JSON copy (a /cache path; stdout is always printed)")
    ap.add_argument("--sync-upload", action="store_true",
                    help="force the synchronous pool upload path (default: the pipelined "
                         "pinned upload for smoke/ttft, synchronous for decode, whose "
                         "measured gate configuration must not change)")
    args = ap.parse_args()
    defaults = {"smoke": (256, 32), "ttft": (8192, 1), "decode": (512, 256)}
    if args.prompt_tokens is None:
        args.prompt_tokens = defaults[args.mode][0]
    if args.max_new is None:
        args.max_new = defaults[args.mode][1]
    summary = run(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

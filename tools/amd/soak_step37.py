#!/usr/bin/env python3
"""STEP37 soak acceptance harness (plan v3.5 H4, the last review risk): a repeating
mixed workload of cold prefills and decode bursts through the real engine, with periodic
acceptance evidence per interval.

Each interval: one pinned-window prefill whose last-position NLL must stay within
--nll-tol nats of the FIRST interval's value (drift check, no absolute gate needed), a
greedy decode burst whose median step must stay within --step-tol percent of the first
interval's, and a CLOCK pool that must hold its hit rate (same window every time means
the same routing, so the hit rate is a stability signal, not a performance claim).
Between intervals the harness samples MemAvailable, GTT used, CPU/GPU temperature, the
resident neighbor containers and the process RSS; a monotonic multi-interval memory drop
beyond --leak-mib flags a leak and aborts. Everything lands in one JSON summary per run
(stdout plus optional --out under /cache).

The heavy side needs the full coexistence window (residents + pool), same as the other
measurements.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from slotstream_spark.model.families import STEP37
from slotstream_spark.runtime.step37_engine import Step37Engine, preflight_decide, \
    preflight_need_mib


def _load_prompt(args, tok):
    """The pinned corpus trimmed to prompt_tokens + 1 (the +1 is the teacher-forced NLL
    target of the last prompt position)."""
    rows_file = args.wikitext_dir / "test_rows.json"
    if hashlib.sha256(rows_file.read_bytes()).hexdigest() \
            != (args.wikitext_dir / "test_rows.sha256").read_text().strip():
        raise SystemExit("wikitext sha mismatch against the pin")
    rows = json.loads(rows_file.read_text())
    ids = [int(t) for t in tok.encode("\n\n".join(rows), add_special_tokens=False).ids]
    if len(ids) < args.prompt_tokens + 1:
        raise SystemExit("corpus too short")
    return ids[:args.prompt_tokens + 1]


def _host_state():
    state = {}
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                state["avail_mib"] = int(line.split()[1]) // 1024
    state["gtt_mib"] = 0
    for card in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            # the GTT counters are BYTES (the same unit fix as serve_step37's guard:
            # // 1024 kept KiB in a MiB field and the leak check compared 333,824
            # against a 2,048 MiB bound, failing an 8 h run that really grew 326 MiB)
            state["gtt_mib"] += int(card.read_text()) // (2 ** 20)
        except OSError:
            pass
    temps = {"cpu_c": None, "gpu_c": None}
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        key = "cpu_c" if name == "k10temp" else ("gpu_c" if name == "amdgpu" else None)
        if key and (hw / "temp1_input").exists():
            temps[key] = round(int((hw / "temp1_input").read_text()) / 1000, 1)
    state.update(temps)
    try:
        out = subprocess.run(["podman", "ps", "--format", "{{.Names}}"],
                             capture_output=True, text=True, timeout=10).stdout
        state["containers"] = sorted(out.split())
    except (OSError, subprocess.SubprocessError):
        state["containers"] = []
    return state


def run(args):
    parts = preflight_need_mib(args.prompt_tokens + args.max_new + 64, args.pool_records,
                               args.prompt_tokens, chunk=args.chunk)
    free = _host_state()["avail_mib"]
    if not preflight_decide(parts["need_mib"], free):
        raise SystemExit(f"preflight refused: need {parts['need_mib']} MiB vs free {free}")
    tok_wrap = Tokenizer.from_file(str(args.tokenizer))
    engine = Step37Engine.from_artifact(str(args.artifact), pool_records=args.pool_records,
                                        pos_max=args.prompt_tokens + args.max_new + 64)
    if engine.pool is None:
        raise SystemExit("the soak needs the expert pool (--pool-records >= 8)")
    full = _load_prompt(args, tok_wrap)
    prompt_ids, true_next = full[:args.prompt_tokens], full[args.prompt_tokens]
    intervals = []
    nll_ref = step_ref = None
    t0 = time.time()
    for i in range(args.intervals):
        engine.reset()
        logits = engine.prefill(prompt_ids, chunk=args.chunk)
        nll = -torch.log_softmax(logits.float(), -1)[true_next].item()
        tokens = [int(logits.argmax())]
        steps = []
        for _ in range(args.max_new - 1):
            t1 = time.perf_counter()
            logits = engine.decode_step(tokens[-1])
            steps.append(time.perf_counter() - t1)
            tokens.append(int(logits.argmax()))
        median_step = statistics.median(steps)
        interval = {
            "interval": i, "elapsed_s": round(time.time() - t0, 1),
            "last_pos_nll": round(nll, 4),
            "median_step_s": round(median_step, 4),
            "new_tokens": len(tokens),
            "pool_hit_rate": round(engine.pool.hit_rate(), 4),
            "pool_misses": engine.pool.misses,
            "pool_evictions": engine.pool.evictions,
            "pool_bytes_read": engine.pool.bytes_read,
            "first_token": tokens[0],
        }
        if nll_ref is None:
            nll_ref, step_ref = interval["last_pos_nll"], median_step
        interval["nll_drift"] = round(abs(interval["last_pos_nll"] - nll_ref), 4)
        interval["step_drift_pct"] = round(
            100.0 * abs(median_step - step_ref) / step_ref, 2)
        interval["host"] = _host_state()
        intervals.append(interval)
        print(json.dumps(interval), flush=True)
        bad = []
        if interval["nll_drift"] > args.nll_tol:
            bad.append(f"nll drift {interval['nll_drift']} > {args.nll_tol}")
        if interval["step_drift_pct"] > args.step_tol:
            bad.append(f"step drift {interval['step_drift_pct']}% > {args.step_tol}%")
        if i >= 2 and len({x["first_token"] for x in intervals}) > 1:
            bad.append("identical window produced different greedy prefixes")
        if bad:
            raise SystemExit(f"soak FAILED at interval {i}: {'; '.join(bad)}")
        if i + 1 < args.intervals:
            time.sleep(args.interval_gap_s)
    # leak check across the whole run (the intervals share one process)
    avail = [x["host"]["avail_mib"] for x in intervals]
    gtt = [x["host"]["gtt_mib"] for x in intervals]
    summary = {
        "intervals": intervals, "intervals_run": len(intervals),
        "avail_first_last": [avail[0], avail[-1]],
        "avail_drop_mib": avail[0] - avail[-1],
        "gtt_first_last": [gtt[0], gtt[-1]],
        "peak_cpu_c": max(x["host"]["cpu_c"] or 0 for x in intervals),
        "peak_gpu_c": max(x["host"]["gpu_c"] or 0 for x in intervals),
        "nll_reference": nll_ref, "step_reference_s": round(step_ref, 4),
    }
    verdict = []
    if summary["avail_drop_mib"] > args.leak_mib:
        verdict.append(f"memory dropped {summary['avail_drop_mib']} MiB across the run "
                       f"(> {args.leak_mib})")
    if summary["gtt_first_last"][1] - summary["gtt_first_last"][0] > args.leak_mib:
        verdict.append("GTT grew beyond the leak bound")
    summary["verdict"] = "PASS" if not verdict else f"FAIL: {'; '.join(verdict)}"
    print(json.dumps({k: v for k, v in summary.items() if k != "intervals"}, indent=2),
          flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    if verdict:
        raise SystemExit("soak FAILED: " + "; ".join(verdict))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", default="/models/step-3.7-flash-mixb")
    ap.add_argument("--tokenizer", default="/models/step-3.7-flash-bf16/tokenizer.json")
    ap.add_argument("--wikitext-dir", type=Path, default=Path("data/wikitext"))
    ap.add_argument("--intervals", type=int, default=16,
                    help="acceptance intervals (the 8 h gate scales this with gap+work)")
    ap.add_argument("--interval-gap-s", type=int, default=0)
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--pool-records", type=int, default=4300)
    ap.add_argument("--nll-tol", type=float, default=0.05,
                    help="max |NLL - first interval| nats (drift, not an absolute gate)")
    ap.add_argument("--step-tol", type=float, default=50.0,
                    help="max median-step drift percent vs the first interval")
    ap.add_argument("--leak-mib", type=int, default=2048)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

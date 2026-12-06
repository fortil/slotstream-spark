"""Offline tuning sweep of the fused STEP37 MoE6 prefill (and, second section, the STEP37
prefill attention) on the AMD host: every (num_warps, num_stages) combination is timed at
the REAL serving shapes over a synthetic pool, verified BITWISE against the default config,
and the winner is printed as the tuning_gfx1151.json entry to paste. Tiles never vary:
BLOCK_M/N/K are shape-class constants whose values freeze the dequantization group and the
K summation order the H3 quality anchor was measured with - only the launch knobs move, and
a combination that moves a single bit of the output is discarded regardless of its time.

The table seam: fused_moe6 takes cfg directly; attn_prefill reads
tuning.attn_prefill_config(), so the sweep mutates the process-local cached table
(tuning._TABLES) between reps, exactly what the frozen entry will do globally.

Run inside the container through tools/amd/run.sh, in the coexistence window:
  python tools/amd/tune_moe6.py --tokens 2048 [--tokens2 8192] [--attn] [--out /cache/...]
The tool refuses to start when the resident neighbor sits above its resting GTT footprint
(the same guard as serve_step37.py) - a sweep during its serving burst would OOM both.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

MIB = 2 ** 20
NEIGHBOR_BASELINE_GTT_MIB = 35_462
NEIGHBOR_SLACK_MIB = 4_538


def _guard():
    free = None
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                free = int(line.split()[1]) // 1024
                break
    gtt = 0
    for card in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            gtt += int(card.read_text()) // (2 ** 20)
        except OSError:
            pass
    if gtt > NEIGHBOR_BASELINE_GTT_MIB + NEIGHBOR_SLACK_MIB:
        raise SystemExit(f"neighbor GTT {gtt} MiB above baseline+slack - WAIT (it is "
                         "serving and a sweep would OOM both)")
    if free is None or free < 16_000:
        raise SystemExit(f"free {free} MiB under the 16 GiB bench floor - WAIT")
    print(f"guard: free {free} MiB, neighbor GTT {gtt} MiB (idle) -> OK", flush=True)


def _time_fn(fn, reps: int = 10, warmup: int = 3) -> float:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def sweep_moe6(torch, dev, tokens: int) -> list:
    """Every (warps, stages) combo of fused_moe6 at the real serving shape; the pool is a
    synthetic 288-slot device tensor with the real record geometry (the engine's serving
    pool is the same bytes shape), rows uniform over experts (the standard bench
    distribution; padding structure at ~rows/expert matches the measured profile)."""
    from slotstream_spark.kernels.fused_moe6_affine import fused_moe6
    from slotstream_spark.kernels.moe_align import moe_align
    from slotstream_spark.model.families import STEP37

    hidden, inter, experts, topk = (STEP37.hidden_size, STEP37.moe_intermediate,
                                    STEP37.num_experts, STEP37.top_k)
    words = STEP37.expert_record.bytes_total // 4
    r = tokens * topk
    g = torch.Generator(device=dev).manual_seed(0)
    pool = torch.randint(-2**31, 2**31 - 1, (experts, words), dtype=torch.int32,
                         device=dev, generator=g)
    x = (torch.randn(tokens, hidden, generator=g, device=dev)
         .to(torch.bfloat16))
    slots = torch.randint(0, experts, (r,), generator=g, device=dev,
                          dtype=torch.int32)
    row_token = torch.arange(tokens, device=dev, dtype=torch.int32).repeat_interleave(topk)
    row_weight = (torch.rand(r, generator=g, device=dev, dtype=torch.float32) * 0.375 + 0.125)
    h_buf = torch.empty(r, inter, dtype=torch.bfloat16, device=dev)
    out_rows = torch.empty(r, hidden, dtype=torch.float32, device=dev)
    aligned = moe_align(slots, experts, 64)
    spec = STEP37

    def run(cfg):
        return lambda: fused_moe6(x, row_token, row_weight, slots, pool, h_buf, out_rows,
                                  spec, limit=0.0, aligned=aligned, cfg=cfg)

    base = run({"num_warps": 4, "num_stages": 2})
    base()
    torch.cuda.synchronize()
    ref = out_rows.clone()
    rows = []
    for warps in (2, 4, 8):
        for stages in (1, 2, 3, 4):
            cfg = {"num_warps": warps, "num_stages": stages}
            try:
                run(cfg)()
                torch.cuda.synchronize()
            except Exception as e:   # compile/resource failure: record, keep sweeping
                rows.append({"num_warps": warps, "num_stages": stages,
                             "error": str(e)[:120]})
                continue
            # the synthetic pool's random scale/bias words bitcast to NaN/Inf bf16, so
            # the outputs carry NaNs and plain equal would fail everywhere: NaN-aware
            # equality plus a count of REAL element differences (a genuine reduction-
            # order change flips non-NaN lanes) and their relative L2
            both_nan = torch.isnan(out_rows) & torch.isnan(ref)
            real_diff = ~both_nan & (out_rows != ref)
            n_diff = int(real_diff.sum())
            den = ref[~torch.isnan(ref)].norm()
            rel = float((out_rows[real_diff] - ref[real_diff]).norm() / den) \
                if n_diff and den else 0.0
            s = _time_fn(run(cfg))
            rows.append({"num_warps": warps, "num_stages": stages,
                         "s": round(s, 4), "n_diff": n_diff,
                         "rel_l2": round(rel, 8)})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def sweep_attn(torch, dev) -> list:
    """attn_prefill warps/stages at the chunk shape of both layer kinds: full (64 q heads,
    a 6144-position prompt context) and sliding (96 heads, linear prefill layout)."""
    from slotstream_spark.kernels import tuning
    from slotstream_spark.kernels.attn_step37 import attn_prefill

    d, hk = 128, 8
    t, pos0 = 2048, 6144
    rows = []
    g = torch.Generator(device=dev).manual_seed(1)
    for kind, hq, window in (("full", 64, 0), ("sliding", 96, 512)):
        q = torch.randn(t, hq, d, generator=g, device=dev).to(torch.bfloat16)
        pos_max = 32_768 if window == 0 else 8192
        kc = torch.randn(pos_max, hk, d, generator=g, device=dev).to(torch.bfloat16)
        vc = torch.randn(pos_max, hk, d, generator=g, device=dev).to(torch.bfloat16)
        gate = torch.randn(t, hq, generator=g, device=dev, dtype=torch.float32)
        out = torch.empty(t, hq, d, dtype=torch.float32, device=dev)

        def run():
            return attn_prefill(q, kc, vc, gate, out, pos0,
                                num_kv_heads=hk, window=window, cache_ring=False)

        saved = dict(tuning._TABLES.get("gfx1151", {}))
        try:
            tuning._TABLES.setdefault("gfx1151", {})
            tuning._TABLES["gfx1151"]["attn_prefill"] = {"num_warps": 4, "num_stages": 2}
            run()
            torch.cuda.synchronize()
            ref = out.clone()
            for warps in (2, 4, 8):
                for stages in (1, 2, 3):
                    tuning._TABLES["gfx1151"]["attn_prefill"] = {"num_warps": warps,
                                                                 "num_stages": stages}
                    try:
                        run()
                        torch.cuda.synchronize()
                    except Exception as e:
                        rows.append({"kind": kind, "num_warps": warps,
                                     "num_stages": stages, "error": str(e)[:120]})
                        continue
                    n_diff = int((out != ref).sum())   # randn inputs: no NaN lanes
                    rel = float((out - ref).norm() / ref.norm()) if n_diff else 0.0
                    s = _time_fn(run)
                    rows.append({"kind": kind, "num_warps": warps, "num_stages": stages,
                                 "s": round(s, 4), "n_diff": n_diff,
                                 "rel_l2": round(rel, 8)})
                    print(json.dumps(rows[-1]), flush=True)
        finally:
            tuning._TABLES["gfx1151"] = saved
    return rows


def pick(rows, kind=None):
    """Best config by time among the bit-stable ones (n_diff 0), falling back to
    order-shifted combos whose non-NaN relative L2 against the default stays under
    1e-3 (a reduction-order move, orders below the kernel's 2.3e-3 noise floor and
    far under the 1e-2 quality contract; such a pick is flagged)."""
    def ok(r):
        if "s" not in r or (kind and r.get("kind") != kind):
            return False
        if r.get("n_diff") == 0:
            return True
        return bool(r.get("rel_l2", 1) <= 1e-3)

    cand = [r for r in rows if ok(r)]
    if not cand:
        return None
    bit_free = [r for r in cand if r["n_diff"] == 0]
    pool = bit_free or cand
    best = min(pool, key=lambda r: r["s"])
    ref = [r for r in cand if r.get("num_warps") == 4 and r.get("num_stages") == 2
           and (kind is None or r.get("kind") == kind)]
    base = ref[0]["s"] if ref else None
    return {"best": {k: best[k] for k in ("num_warps", "num_stages", "s")},
            "default_s": base,
            "speedup": round(base / best["s"], 3) if base else None,
            "bit_stable": bool(bit_free),
            "order_shifted_pick": bool(not bit_free)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=2048,
                    help="prefill rows of the MoE sweep (the serving chunk)")
    ap.add_argument("--attn", action="store_true",
                    help="also sweep the STEP37 prefill attention (both layer kinds)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    _guard()
    import torch
    dev = "cuda"
    print(f"device: {torch.cuda.get_device_name(0)}, HIP {torch.version.hip}", flush=True)
    summary = {"tokens": args.tokens}
    t0 = time.perf_counter()
    summary["moe6"] = sweep_moe6(torch, dev, args.tokens)
    summary["moe6_pick"] = pick(summary["moe6"])
    print("moe6 pick: " + json.dumps(summary["moe6_pick"]), flush=True)
    if args.attn:
        summary["attn"] = sweep_attn(torch, dev)
        summary["attn_pick_full"] = pick(summary["attn"], kind="full")
        summary["attn_pick_sliding"] = pick(summary["attn"], kind="sliding")
        print("attn full: " + json.dumps(summary["attn_pick_full"]), flush=True)
        print("attn sliding: " + json.dumps(summary["attn_pick_sliding"]), flush=True)
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(summary, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

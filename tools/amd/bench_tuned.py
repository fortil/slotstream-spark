#!/usr/bin/env python3
"""H1.3 verification: replay the SK-A2 shapes through the frozen gfx1151 tuning table.

Every shape is built, captured into a HIPGraph over a rotating buffer set and timed cold, the
same methodology as the SK-A2 sweep (record db/records/measurements/f0-sk-a2.md). The kernel
configs come from tuning.config_for at runtime, so this exercises the whole selection path:
SLOTSTREAM_TUNING_DEVICE=gfx1151 -> tuning_gfx1151.json -> gemv_affine. PASS requires each
shape to land within 5% of the recorded tuned rate.

Run on the AMD host: bash tools/amd/run.sh slotstream-amd:local /opt/venv/bin/python
tools/amd/bench_tuned.py
"""
import json
import sys
import time

import torch

from slotstream_spark.kernels import tuning
from slotstream_spark.kernels.gemv_affine import AffineWeight, gemv

# shape key -> (rotating buffers, recorded tuned GB/s from the SK-A2 sweep)
SHAPES = {
    "2560x2560x4x64": (48, 166.16),
    "1280x4096x4x64": (64, 79.46),
    "4096x4096x4x64": (20, 114.16),
    "10240x4096x4x64": (8, 149.30),
    "128000x4096x4x64": (1, 195.92),
}
TOLERANCE = 0.05


def bench_shape(n: int, k: int, bufs: int, bits: int = 4, gs: int = 64) -> float:
    weights = []
    for b in range(bufs):
        g = torch.Generator(device="cuda").manual_seed(1000 + b)
        q = torch.randint(-2**31, 2**31 - 1, (n, k * bits // 32), dtype=torch.int32, device="cuda", generator=g)
        s = (torch.randn(n, k // gs, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
        bi = (torch.randn(n, k // gs, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
        weights.append(AffineWeight(q, s, bi, bits, gs, n, k))
    x = torch.randn(1, k, device="cuda").to(torch.bfloat16)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for w in weights:
            gemv(x, w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for w in weights:
            gemv(x, w)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    # CUDA events bracket each replay on the GPU timeline: the measured window holds the kernels
    # only, not the host submission gaps between replays (a fixed ~2.5 us per graph node that the
    # SK-A2 harness did not pay)
    reps = 20
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(starts[i].elapsed_time(ends[i]) for i in range(reps))
    dt = times[reps // 2] / 1000.0
    per_weight = n * k * bits // 8 + 2 * n * (k // gs) * 2  # q bytes + bf16 scales and biases
    return per_weight * bufs / dt / 1e9


def main() -> int:
    if tuning.device_key() != "gfx1151":
        print("FAIL: SLOTSTREAM_TUNING_DEVICE must pin gfx1151 for this bench", file=sys.stderr)
        return 2
    table = json.loads(tuning.AMD_TABLE_PATH.read_text())
    failures = 0
    for key, (bufs, recorded) in SHAPES.items():
        n, k, bits, gs = (int(v) for v in key.split("x"))
        cfg = tuning.config_for(n, k, bits, gs)
        want = table["shapes"][key]["config"]
        if cfg != want:
            print(f"FAIL {key}: selection returned {cfg}, table says {want}")
            failures += 1
            continue
        torch.cuda.empty_cache()
        gbs = bench_shape(n, k, bufs, bits, gs)
        del_all = [o for o in list(globals().values()) if isinstance(o, list)]  # no-op guard
        drift = gbs / recorded - 1.0
        ok = abs(drift) <= TOLERANCE
        print(f"{key}: {gbs:7.2f} GB/s vs recorded {recorded:7.2f} ({drift:+.1%}) cfg {cfg} -> "
              f"{'ok' if ok else 'DRIFT'}")
        if not ok:
            failures += 1
        torch.cuda.empty_cache()
    print("BENCH PASS" if failures == 0 else f"BENCH FAIL ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

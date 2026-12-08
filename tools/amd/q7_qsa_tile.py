#!/usr/bin/env python3
"""Q7 timing harness for the QSA tile decision, run in the host window only.

The procedure, the exit codes and the records this tool produces are written in
tools/amd/Q7-WINDOW.md. It compiles and times BLOCK_M 8 (the vendored rule
`next_power_of_2(16 // 2)`) and BLOCK_M 16 (the decision record's `max(16, ...)`
fallback), both through `kernels.qsa_tile.qsa_attention`, over a cold rotation of
16 KV caches at the 32,768-position serving window, with paired ABBA quartets of
HIP-event-bracketed graph replays, and it decides by the written rule.

Exit codes: 0 a tile was decided, 1 no tile was eligible (Q7_REOPEN),
2 environment or tool refusal, 75 the neighbor guard refused.

Top-level imports are standard library plus the pure kernel modules: torch and
numpy load only inside `run()`, so `--plan-only` works on the Mac.
"""
import argparse
import importlib.metadata
import json
import os
import statistics
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from slotstream_spark.kernels import layout, tuning  # noqa: E402
from slotstream_spark.model.families import QWEN4  # noqa: E402

ROWS = (1, 256, 512, 2048)
ROTATION = 16
QUARTETS = {1: 8, 256: 8, 512: 8, 2048: 4}
REPLAYS = 10
STABILIZE_REPLAYS = 3
TIE_BAND = 0.02
SMEM_LIMIT = tuning.AMD_SMEM_LIMIT
RC_DECIDED, RC_REOPEN, RC_DEFECT, RC_GUARD = 0, 1, 2, 75

# Neighbor guard constants, the ones of tools/amd/tune_moe6.py:25-26,45: the idle GTT
# baseline plus its slack, and the 16,000 MiB MemAvailable bench floor.
NEIGHBOR_BASELINE_GTT_MIB = 35_462
NEIGHBOR_SLACK_MIB = 4_538
MEM_FLOOR_MIB = 16_000

with open(ROOT / "slotstream_spark" / "config" / "numeric_contract.toml", "rb") as _f:
    PARITY_REL = tomllib.load(_f)["ops"]["rel_l2_max"]

# One KV cache of the rotation: 512 pages of 64 positions, 2 KV heads, K and V of
# head_dim 256 each packed in the last axis, bf16 -> 67,108,864 B.
KV_CACHE_BYTES = 512 * 64 * 2 * 2 * QWEN4.head_dim * 2


def plan(args=None) -> dict:
    """The pure run plan: shapes, counts and limits, before any torch import."""
    group = QWEN4.num_attention_heads // QWEN4.num_key_value_heads
    selection_width = QWEN4.indexer_budget + QWEN4.indexer_ratio - 1
    return {
        "variants": list(layout.q7_variants(QWEN4)),
        "rows": list(ROWS),
        "rotation": ROTATION,
        "positions": QWEN4.serving_window,
        "selection_width": selection_width,
        "logical_columns": selection_width + 1,
        "kv_cache_bytes": KV_CACHE_BYTES,
        "rotation_bytes": ROTATION * KV_CACHE_BYTES,
        "quartets": {str(r): QUARTETS[r] for r in ROWS},
        "replays": REPLAYS,
        "stabilize_replays": STABILIZE_REPLAYS,
        "tie_band": TIE_BAND,
        "parity_rel": PARITY_REL,
        "smem_limit": SMEM_LIMIT,
        "group": group,
        "cache_pages": QWEN4.serving_window // 64,
        "page_size": 64,
    }


def expected_versions(lock_text: str) -> dict:
    """The torch and triton pins of requirements-amd.lock, the same source that wrote
    the image freeze."""
    pins = {}
    for line in lock_text.splitlines():
        line = line.strip()
        if line.startswith("torch=="):
            pins["torch"] = line.split("==", 1)[1]
        elif line.startswith("triton=="):
            pins["triton"] = line.split("==", 1)[1]
    return pins


def cache_is_cold(path) -> bool:
    """True when `path` is an existing directory with no regular file under it."""
    if not os.path.isdir(path):
        return False
    for _root, _dirs, files in os.walk(path):
        if files:
            return False
    return True


def paired_ratios(times8, times16) -> list:
    """The per-rep paired ratios median16 / median8."""
    return [t16 / t8 for t8, t16 in zip(times8, times16)]


def smem_within_limit(shared_rows, bm: int) -> bool:
    """True when at least one shared-memory record exists for `bm` and every record
    is within SMEM_LIMIT. No record at all means Triton attached no metadata, and a
    tile must not pass on the strength of a vacuous `default=0`."""
    entries = [row[3] for row in shared_rows if row[0] == bm]
    return bool(entries) and max(entries) <= SMEM_LIMIT


def decide(summary: dict) -> dict:
    """The written decision rule over the run summary.

    A tile is eligible when every row shape compiled, at least one shared-memory
    record exists for it over the recorded (block_m, block_n, num_splits) triples and
    all of them are at most `SMEM_LIMIT`, every parity is at most `PARITY_REL`, and
    its output is deterministic. With two eligible tiles: the median paired ratio at
    rows 1 decides outside the tie band, then rows 2048; a full tie keeps 8 (no
    padded rows, the upstream tile)."""
    eligible = {}
    for name, t in summary["tiles"].items():
        bm = int(name)
        if not all(t["compiled"].values()):
            continue
        if not smem_within_limit(t["shared"], bm):
            continue
        if not all(v <= PARITY_REL for v in t["parity"].values()):
            continue
        if not t["deterministic"]:
            continue
        eligible[bm] = t
    if not eligible:
        return {"rc": RC_REOPEN, "decision": "Q7_REOPEN", "block_m": None,
                "reason": "no tile compiled within the shared-memory, parity and "
                          "determinism limits"}
    if len(eligible) == 1:
        bm = next(iter(eligible))
        return {"rc": RC_DECIDED, "decision": f"QSA_BLOCK_M_{bm}", "block_m": bm,
                "reason": f"only BLOCK_M {bm} is eligible"}
    r1 = statistics.median(summary["ratios"]["1"])
    if r1 >= 1 + TIE_BAND:
        return {"rc": RC_DECIDED, "decision": "QSA_BLOCK_M_8", "block_m": 8,
                "reason": f"decode ratio r1 {r1:.4f} >= {1 + TIE_BAND}"}
    if r1 <= 1 - TIE_BAND:
        return {"rc": RC_DECIDED, "decision": "QSA_BLOCK_M_16", "block_m": 16,
                "reason": f"decode ratio r1 {r1:.4f} <= {1 - TIE_BAND}"}
    r_last = statistics.median(summary["ratios"]["2048"])
    if r_last >= 1 + TIE_BAND:
        return {"rc": RC_DECIDED, "decision": "QSA_BLOCK_M_8", "block_m": 8,
                "reason": f"decode ratio r1 {r1:.4f} inside the band; rows 2048 ratio "
                          f"{r_last:.4f} >= {1 + TIE_BAND}"}
    if r_last <= 1 - TIE_BAND:
        return {"rc": RC_DECIDED, "decision": "QSA_BLOCK_M_16", "block_m": 16,
                "reason": f"decode ratio r1 {r1:.4f} inside the band; rows 2048 ratio "
                          f"{r_last:.4f} <= {1 - TIE_BAND}"}
    return {"rc": RC_DECIDED, "decision": "QSA_BLOCK_M_8", "block_m": 8,
            "reason": f"ratios r1 {r1:.4f} and rows-2048 {r_last:.4f} inside the band; "
                      "the tie keeps the upstream tile (no padded rows)"}


# --- host-side preflight helpers -------------------------------------------------
def _guard_state() -> dict:
    """MemAvailable in MiB and the amdgpu GTT used, the tune_moe6 sources."""
    free = None
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                free = int(line.split()[1]) // 1024
                break
    gtt = 0
    from pathlib import Path as _P
    for card in _P("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            gtt += int(card.read_text()) // (2 ** 20)
        except OSError:
            pass
    return {"free_mib": free, "gtt_mib": gtt}


def _guard_refused(state: dict) -> bool:
    if state["gtt_mib"] > NEIGHBOR_BASELINE_GTT_MIB + NEIGHBOR_SLACK_MIB:
        return True
    return state["free_mib"] is None or state["free_mib"] < MEM_FLOOR_MIB


def _writable_dir(path) -> bool:
    return bool(path) and os.path.isdir(path) and os.access(path, os.W_OK)


# --- the run ------------------------------------------------------------------------
def _build_inputs(torch, np, dev, summary):
    """16 KV caches of the rotation plus the per-row-shape inputs, on the device."""
    from slotstream_spark.model.families import qwen4_ref_ops as ref
    pages = plan()["cache_pages"]
    inputs = {}
    rng = np.random.default_rng(20261206)
    caches = []
    for c in range(ROTATION):
        kv = torch.from_numpy(
            (rng.standard_normal((pages, 64, 2, 512)) * 0.3).astype(np.float32)
        ).to(torch.bfloat16).to(dev).contiguous()
        caches.append((kv[..., :256].contiguous(), kv[..., 256:].contiguous()))
    block_table = torch.arange(pages, dtype=torch.int32, device=dev)[None]
    for rows in ROWS:
        positions = list(range(QWEN4.serving_window - rows, QWEN4.serving_window))
        q = torch.from_numpy((rng.standard_normal((rows, 16, 256)) * 0.3).astype(np.float32)) \
            .to(torch.bfloat16).to(dev).contiguous()
        gate = torch.from_numpy((rng.standard_normal((rows, 16, 256)) * 0.3).astype(np.float32)) \
            .to(torch.bfloat16).to(dev).contiguous()
        logical = np.full((rows, plan()["logical_columns"]), -1, dtype=np.int32)
        for i, p in enumerate(positions):
            gscores = np.random.default_rng(31_000 + rows + i).standard_normal((p + 1) // 4)
            sel = ref.select_tokens(p, gscores, QWEN4.indexer_ratio, QWEN4.indexer_budget)
            logical[i, :len(sel)] = sel
            logical[i, -1] = len(sel)
        inputs[rows] = dict(q=q, gate=gate, logical=torch.from_numpy(logical).to(dev),
                            block_table=block_table,
                            token_to_req=torch.zeros(rows, dtype=torch.int32, device=dev),
                            positions=positions)
    return caches, inputs


def _one_call(torch, qsa_tile_mod, caches, inp, variant, use_prefill):
    """One attention call against cache `c` of the rotation."""
    c = inp.get("cursor", 0) % ROTATION
    k_cache, v_cache = caches[c]
    return qsa_tile_mod.qsa_attention(inp["q"], k_cache, v_cache, inp["logical"],
                                      inp["block_table"], inp["token_to_req"], use_prefill,
                                      output_gate=inp["gate"], block_m=variant)


def run(args, out_dir) -> int:
    import numpy as np
    import torch

    from slotstream_spark.kernels import qsa_tile as qsa_tile_mod
    from slotstream_spark.kernels import vendored
    from slotstream_spark.model.families import qwen4_ref_ops as ref

    dev = torch.device("cuda")
    summary = {"plan": plan(args), "rows": {}, "compile": {}, "parity": {},
               "tiles": {"8": {"compiled": {}, "shared": [], "parity": {}, "deterministic": True},
                         "16": {"compiled": {}, "shared": [], "parity": {}, "deterministic": True}},
               "ratios": {"1": [], "2048": []}}

    # --- compile phase, on the fresh cache --------------------------------------
    caches, inputs = _build_inputs(torch, np, dev, summary)
    for variant in plan()["variants"]:
        for rows in ROWS:
            inp = inputs[rows]
            t0 = time.perf_counter()
            err = None
            try:
                _one_call(torch, qsa_tile_mod, caches, inp, variant, rows > 1)
                torch.cuda.synchronize()
            except Exception as e:   # a failed compile never blocks the other tile
                err = f"{type(e).__name__}: {(str(e).splitlines() or [''])[0]}"
            wall = time.perf_counter() - t0
            compiled = err is None
            summary["tiles"][str(variant)]["compiled"][str(rows)] = compiled
            summary["compile"][f"m{variant}_rows{rows}"] = {
                "seconds": round(wall, 3), "error": err,
                "shared": [list(k) + [v] for k, v in qsa_tile_mod.SHARED.items() if k[0] == variant]}
            summary["tiles"][str(variant)]["shared"] = \
                [list(k) + [v] for k, v in qsa_tile_mod.SHARED.items() if k[0] == variant]

    # --- parity phase -------------------------------------------------------------
    for variant in plan()["variants"]:
        if not all(summary["tiles"][str(variant)]["compiled"].values()):
            continue
        parity = {}
        deterministic = True
        for rows in ROWS:
            inp = inputs[rows]
            out = _one_call(torch, qsa_tile_mod, caches, inp, variant, rows > 1)
            out2 = _one_call(torch, qsa_tile_mod, caches, inp, variant, rows > 1)
            if not torch.equal(out, out2):
                deterministic = False
            rels = []
            # the fp64 reference on pre-selected keys and values: all rows up to 512,
            # the first and last 64 of 2048 (the full cache would exhaust memory)
            eval_rows = (list(range(rows)) if rows <= 512
                         else list(range(64)) + list(range(rows - 64, rows)))
            bits = out.detach().cpu().view(torch.uint16).numpy()
            for i in eval_rows:
                sel = inp["logical"][i].detach().cpu().numpy()
                count = int(sel[-1])
                sel = sel[:count]
                sel = sel[sel >= 0]
                q64 = inp["q"][i].double().cpu().numpy()
                g64 = inp["gate"][i].double().cpu().numpy()
                kv_page, kv_off = sel // 64, sel % 64
                k64 = caches[0][0][kv_page, kv_off].double().cpu().numpy().transpose(1, 0, 2)
                v64 = caches[0][1][kv_page, kv_off].double().cpu().numpy().transpose(1, 0, 2)
                # k64 and v64 are already pre-selected: the reference token list is local
                rels.append(_rel_of_row(bits[i], q64, k64, v64, g64,
                                        np.arange(len(sel), dtype=np.int64), ref))
            parity[str(rows)] = max(rels)
        summary["tiles"][str(variant)]["parity"] = parity
        summary["tiles"][str(variant)]["deterministic"] = deterministic
    # M = 8 must equal the vendored launcher bit for bit (a mismatch is launcher drift)
    if all(summary["tiles"]["8"]["compiled"].values()) and summary["tiles"]["8"]["deterministic"]:
        inp = inputs[1]
        ours = _one_call(torch, qsa_tile_mod, caches, inp, 8, False)
        theirs = vendored._ops()["qsa"].qsa_sparse_paged_attention(
            inp["q"], caches[0][0], caches[0][1], inp["logical"], inp["block_table"],
            inp["token_to_req"], False, output_gate=inp["gate"])
        if not torch.equal(ours, theirs):
            print("q7: launcher drift: BLOCK_M 8 differs from the vendored launcher",
                  file=sys.stderr)
            return RC_DEFECT

    # --- timing phase, eligible tiles only, on the warm cache ----------------------
    eligible = [v for v in plan()["variants"]
                if all(summary["tiles"][str(v)]["compiled"].values())
                and smem_within_limit(summary["tiles"][str(v)]["shared"], v)
                and all(x <= PARITY_REL for x in summary["tiles"][str(v)]["parity"].values())
                and summary["tiles"][str(v)]["deterministic"]]
    for rows in ROWS:
        if _guard_refused(_guard_state()):
            print("q7: neighbor guard refused between row shapes", file=sys.stderr)
            return RC_GUARD
        inp = inputs[rows]
        use_prefill = rows > 1
        # capture one graph per variant over the 16 rotated calls, after 3 eager calls;
        # a failed capture falls back to an eager loop
        graphs = {}
        for variant in eligible:
            for _ in range(3):
                _one_call(torch, qsa_tile_mod, caches, inp, variant, use_prefill)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            captured = True
            try:
                warm_stream = torch.cuda.Stream()
                warm_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm_stream):
                    for _ in range(3):
                        _one_call(torch, qsa_tile_mod, caches, inp, variant, use_prefill)
                torch.cuda.current_stream().wait_stream(warm_stream)
                with torch.cuda.graph(graph):
                    for kc, vc in caches:
                        qsa_tile_mod.qsa_attention(inp["q"], kc, vc, inp["logical"],
                                                   inp["block_table"], inp["token_to_req"],
                                                   use_prefill, output_gate=inp["gate"],
                                                   block_m=variant)
            except Exception:
                captured = False
            graphs[variant] = graph if captured else None
            for _ in range(STABILIZE_REPLAYS):
                if captured:
                    graph.replay()
                else:
                    _rotated_eager(torch, qsa_tile_mod, caches, inp, variant, use_prefill)
                torch.cuda.synchronize()
        # the paired ABBA quartets: every replay is bracketed by its own event pair, so
        # each leg holds REPLAYS per-call times per quartet visit (runbook: events
        # around every replay, every raw replay time kept)
        raw = {v: [] for v in eligible}
        for _quartet in range(QUARTETS[rows]):
            for leg in (8, 16, 16, 8):
                if leg not in eligible:
                    continue
                for _ in range(REPLAYS):
                    starts = torch.cuda.Event(enable_timing=True)
                    stops = torch.cuda.Event(enable_timing=True)
                    starts.record()
                    if graphs[leg] is not None:
                        graphs[leg].replay()
                    else:
                        _rotated_eager(torch, qsa_tile_mod, caches, inp, leg, use_prefill)
                    stops.record()
                    torch.cuda.synchronize()
                    raw[leg].append(starts.elapsed_time(stops) * 1000.0 / ROTATION)
        times = {v: _block_medians(raw[v], QUARTETS[rows], REPLAYS) for v in eligible}
        if len(eligible) == 2:
            summary["ratios"][str(rows)] = paired_ratios(times[8], times[16])
        summary["rows"][str(rows)] = {
            str(v): {"median_us_per_block": times[v], "raw_us": raw[v],
                     "graph": graphs[v] is not None} for v in eligible}

    # --- outputs --------------------------------------------------------------------
    out_dir = Path(args.out)
    env = {
        "torch_version": torch.__version__,
        "triton_version": _triton_raw(),
        "device_name": torch.cuda.get_device_name(0),
        "gcn_arch_name": torch.cuda.get_device_properties(0).gcnArchName,
        "cache_files": sum(len(files) for _r, _d, files in os.walk(os.environ["TRITON_CACHE_DIR"])),
        "pins": expected_versions((ROOT / "requirements-amd.lock").read_text()),
    }
    (out_dir / "env.json").write_text(json.dumps(env, indent=1))
    (out_dir / "q7-summary.json").write_text(json.dumps(summary, indent=1))
    verdict = decide(summary)
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=1))
    print(f"q7: decision {verdict['decision']} block_m {verdict['block_m']} rc {verdict['rc']}")
    return verdict["rc"]


def _triton_raw():
    import triton
    return triton.__version__


def _rotated_eager(torch, qsa_tile_mod, caches, inp, variant, use_prefill):
    for kc, vc in caches:
        qsa_tile_mod.qsa_attention(inp["q"], kc, vc, inp["logical"], inp["block_table"],
                                   inp["token_to_req"], use_prefill, output_gate=inp["gate"],
                                   block_m=variant)


def _block_medians(raw_us, quartets, replays):
    """One median per ABBA quartet, over its two legs of `replays` replays each.

    `raw_us` holds the per-call microseconds of one variant in quartet order, two
    legs per quartet (the first and last visit of the ABBA order), so quartet i is
    the slice [i * 2 * replays, (i + 1) * 2 * replays)."""
    return [statistics.median(raw_us[i * 2 * replays:(i + 1) * 2 * replays])
            for i in range(quartets) if raw_us[i * 2 * replays:(i + 1) * 2 * replays]]


def _rel_of_row(bits_row, q64, k64, v64, g64, sel, ref):
    """Relative L2 of one output row against the fp64 reference on the selected keys."""
    import numpy as np
    from slotstream_spark.kernels import qwen4_twin as twin
    got = twin.bf16_to_f32(bits_row).astype(np.float64)
    want = _sparse64_ref(np, ref, q64, k64, v64, g64, sel)
    return twin.rel_l2(got, want)


def _sparse64_ref(np, ref, q64, k64, v64, g64, sel):
    out = np.empty((16, 256), dtype=np.float64)
    for h in range(2):
        heads = slice(h * 8, (h + 1) * 8)
        sc = (q64[heads] @ k64[h][sel].T) * (256 ** -0.5)
        p = np.exp(sc - sc.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[heads] = p @ v64[h][sel]
    return out * ref.sigmoid(g64)


def versions_match(pins: dict) -> tuple:
    """Compare the installed distributions against the lock pins.

    The comparison goes through `importlib.metadata.version`, the same source that
    wrote the freeze: the raw `__version__` strings may drop the local suffix and
    would false-reject the valid image. Returns (ok, message)."""
    for pkg, pin in pins.items():
        got = importlib.metadata.version(pkg)
        if got != pin:
            return False, f"{pkg} {got} is off the lock pin {pin}"
    return True, ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="output directory (must be empty)")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--warm-ok", action="store_true")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    if args.plan_only:
        print(json.dumps(plan(args)))
        return 0

    lock_pins = expected_versions((ROOT / "requirements-amd.lock").read_text())
    try:
        import torch  # noqa: F401
    except ImportError:
        print("q7: torch is not importable; this tool runs in the AMD container only",
              file=sys.stderr)
        return RC_DEFECT
    if not getattr(torch.version, "hip", None):
        print("q7: the runtime is not HIP", file=sys.stderr)
        return RC_DEFECT
    if not torch.cuda.is_available():
        print("q7: no CUDA/HIP device", file=sys.stderr)
        return RC_DEFECT
    arch = torch.cuda.get_device_properties(0).gcnArchName
    if not str(arch).startswith("gfx1151"):
        # the tuning key alone proves nothing: the container environment forces
        # SLOTSTREAM_TUNING_DEVICE=gfx1151, so the device itself is checked
        print(f"q7: device {arch} is not gfx1151", file=sys.stderr)
        return RC_DEFECT
    ok, message = versions_match(lock_pins)
    if not ok:
        print(f"q7: {message}", file=sys.stderr)
        return RC_DEFECT
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    if not _writable_dir(cache_dir):
        print("q7: TRITON_CACHE_DIR must name an existing writable directory", file=sys.stderr)
        return RC_DEFECT
    if not _writable_dir(os.environ.get("HOME")):
        print("q7: HOME must name an existing writable directory", file=sys.stderr)
        return RC_DEFECT
    if not args.warm_ok and not cache_is_cold(cache_dir):
        print("q7: the Triton cache is not cold; clear it so the first compile is a real "
              "compile (or pass --warm-ok)", file=sys.stderr)
        return RC_DEFECT
    if not args.out:
        print("q7: --out is required", file=sys.stderr)
        return RC_DEFECT
    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()):
        print("q7: --out must be empty", file=sys.stderr)
        return RC_DEFECT
    out_dir.mkdir(parents=True, exist_ok=True)
    if _guard_refused(_guard_state()):
        state = _guard_state()
        print(f"q7: neighbor guard refused (free {state['free_mib']} MiB, "
              f"neighbor GTT {state['gtt_mib']} MiB); wait and retry", file=sys.stderr)
        return RC_GUARD
    return run(args, out_dir)


if __name__ == "__main__":
    sys.exit(main())

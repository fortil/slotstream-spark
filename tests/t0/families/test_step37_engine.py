"""STEP37 serving vertical wiring tests (plan v3.5 H4 slice 1): the autoregressive engine
against three independent anchors, all with synthetic weights at the full spec geometry.

1. BIT equality against an inline composition that re-derives the verified formulas with its
   own state (chunk-major prefill over linear caches, explicit ring handoff, steploop decode
   over the ring) - catches wiring bugs (wrong cache per layer, wrong position, pool slots
   pointing at the wrong record) at bit precision;
2. tolerance equality against a pure-torch linear-window reference whose decode reads the
   FULL linear history (never the ring) with fp32 softmax math - catches semantic errors a
   mirrored inline composition could share (handoff off-by-one, ring wrap eviction);
3. the CLOCK pool against the trace-simulator rules replayed on the same access stream.

The aliasing source serves 8 distinct synthetic records so expert e always reads record
e % 8 on every layer; engine and references share the same bytes, which keeps the numeric
comparisons about wiring, not weights.
"""
import random

import pytest

torch = pytest.importorskip("torch")

from slotstream_spark.kernels.attn_step37 import attn_decode, attn_prefill  # noqa: E402
from slotstream_spark.kernels.fused_moe6_affine import fused_moe6, shared_expert  # noqa: E402
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order  # noqa: E402
from slotstream_spark.kernels.gemm_affine import gemm  # noqa: E402
from slotstream_spark.kernels.gemv_affine import AffineWeight, gemv  # noqa: E402
from slotstream_spark.kernels.moe_gemv_affine import moe6_gateup, moe6_proj  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from slotstream_spark.model.families import backend_ops as ops  # noqa: E402
from slotstream_spark.model.families.loader import MixBLoader  # noqa: E402
from slotstream_spark.runtime.step37_engine import (  # noqa: E402
    MixBRecordSource, RECORD_WORDS, Step37Engine, Step37Pool)
from synth_step37 import make_record  # noqa: E402

H, INT, D = STEP37.hidden_size, STEP37.moe_intermediate, STEP37.head_dim
GS, TOPK, WINDOW = STEP37.group_size, STEP37.top_k, STEP37.sliding_window
V = 512                       # embed/lm_head rows of the test weights (ids stay below)
CHIP_TOL = 1e-3               # linear-window reference: same fp32 math, other sum order;
                              # the run prints the per-step rels - archive the observed
                              # maxima with the slice record on the next target run
CHUNK_TOL = 1e-3              # cross-chunk invariance: the known ulp-level tile drift stays
                              # under bf16 rounding, so both sides stay bit-close


def _affine(rows, k, seed, device="cuda"):
    """Random 8-bit g64 weight built directly as stored words (no fp32 quantize pass)."""
    g = torch.Generator().manual_seed(seed)
    qw = torch.randint(-2**31, 2**31 - 1, (rows, k // 4), generator=g,
                       dtype=torch.int64).to(torch.int32)
    qs = (torch.randn(rows, k // GS, generator=g).abs() * 5e-4 + 1e-4).to(torch.bfloat16)
    qb = (torch.randn(rows, k // GS, generator=g) * 0.02).to(torch.bfloat16)
    return AffineWeight(qw.to(device), qs.to(device), qb.to(device), 8, GS, rows, k)


def _make_weights(seed0, device="cuda"):
    layers = {}
    for l in range(STEP37.num_layers):
        hq = 96 if l in STEP37.sliding_layers else 64
        r = {}
        for i, (name, rows, k) in enumerate(
                (("q_proj", hq * D, H), ("k_proj", 8 * D, H), ("v_proj", 8 * D, H),
                 ("o_proj", H, hq * D), ("g_proj", hq, H))):
            r[name] = _affine(rows, k, seed0 + l * 40 + i, device)
        if l in STEP37.moe_layers:
            for i, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                rows, k = (INT, H) if proj != "down_proj" else (H, INT)
                r[f"share_{proj}"] = _affine(rows, k, seed0 + l * 40 + 10 + i, device)
            r["router"] = _affine(STEP37.num_experts, H, seed0 + l * 40 + 13, device)
            g = torch.Generator().manual_seed(seed0 + l * 40 + 14)
            r["router_bias"] = torch.randn(STEP37.num_experts, generator=g).to(device)
        else:
            for i, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
                rows, k = (11264, H) if proj != "down_proj" else (H, 11264)
                r[f"mlp_{proj}"] = _affine(rows, k, seed0 + l * 40 + 10 + i, device)
        for i, name in enumerate(("q_norm", "k_norm", "in_norm", "post_norm")):
            g = torch.Generator().manual_seed(seed0 + l * 40 + 20 + i)
            shape = (D,) if name in ("q_norm", "k_norm") else (H,)
            r[name] = torch.randn(shape, generator=g).to(torch.bfloat16).to(device)
        layers[l] = r
    g = torch.Generator().manual_seed(seed0 + 9999)
    return {
        "layers": layers,
        "embed": torch.randn(V, H, generator=g).to(torch.bfloat16).to(device),
        "lm_head": _affine(V, H, seed0 + 9998, device),
        "final_norm": torch.randn(H, generator=torch.Generator().manual_seed(seed0 + 9997))
        .to(torch.bfloat16).to(device),
    }


class _AliasSource:
    """8 distinct synthetic records; expert e reads record e % 8 on every layer."""

    def __init__(self, device="cuda", seed=77):
        g = torch.Generator().manual_seed(seed)
        recs = []
        for _ in range(8):
            rec, _kept = make_record(generator=g)
            recs.append(rec)
        self.cpu = torch.stack(recs)
        self.gpu = self.cpu.to(device)

    def fetch(self, pool_layer, experts):
        rows = [self.cpu[int(e) % 8] for e in experts]
        return torch.stack(rows) if rows else torch.empty(0, RECORD_WORDS, dtype=torch.int32)

    def layer_pool(self, pool_layer):
        return self.gpu.repeat(STEP37.num_experts // 8, 1)

    def layer_pool_host(self, pool_layer):
        return self.cpu.repeat(STEP37.num_experts // 8, 1)

    def layer_pool_host_into(self, pool_layer, out):
        out.copy_(self.layer_pool_host(pool_layer))
        return out


class _ZeroSource:
    def fetch(self, pool_layer, experts):
        return torch.zeros(len(list(experts)), RECORD_WORDS, dtype=torch.int32)


def _rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).norm() / b.norm())


# ---- anchor 1 + 2: the engine pipeline against inline and linear-window state -----------

def _ref_chunk(x, r, kcache, vcache, pos0, kind, cos, sin, pool, limit_e, limit_s):
    """The verified prefill composition, written on the test's own state."""
    t_len = x.shape[0]
    hq = r["q_proj"].n // D
    ct, st = cos[pos0:pos0 + t_len][:, None, :], sin[pos0:pos0 + t_len][:, None, :]
    normed = ops.rms_norm(x, r["in_norm"])
    q = gemm(normed, r["q_proj"]).to(torch.bfloat16).reshape(t_len, hq, D)
    k = gemm(normed, r["k_proj"]).to(torch.bfloat16).reshape(t_len, 8, D)
    v = gemm(normed, r["v_proj"]).to(torch.bfloat16).reshape(t_len, 8, D)
    gate = gemm(normed, r["g_proj"])
    q = ops.rms_norm(q, r["q_norm"])
    k = ops.rms_norm(k, r["k_norm"])
    q, k = ops.rope_apply(q, k, ct, st)
    kcache[pos0:pos0 + t_len] = k
    vcache[pos0:pos0 + t_len] = v
    att = torch.empty(t_len, hq, D, dtype=torch.float32, device=x.device)
    attn_prefill(q.contiguous(), kcache, vcache, gate, att, pos0,
                 window=WINDOW if kind == "sliding" else 0, cache_ring=False)
    o = gemm(att.to(torch.bfloat16).reshape(t_len, hq * D), r["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, r["post_norm"])
    if pool is None:
        g = ops.silu_clamp(gemm(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                           gemm(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
        return (x.float() + gemm(g, r["mlp_down_proj"])).to(torch.bfloat16)
    ids, wt = ops.router_top8_batch(normed2, r["router"], r["router_bias"])
    slots = ids.reshape(-1).contiguous()
    row_token = torch.arange(t_len, dtype=torch.int32, device=x.device).repeat_interleave(TOPK)
    h_buf = torch.empty(t_len * TOPK, INT, dtype=torch.bfloat16, device=x.device)
    out_rows = torch.empty(t_len * TOPK, H, dtype=torch.float32, device=x.device)
    fused_moe6(normed2, row_token, wt.reshape(-1).contiguous(), slots, pool, h_buf,
               out_rows, STEP37, limit=limit_e)
    acc = combine_rank_order(out_rows, t_len, TOPK)
    acc = acc + shared_expert(normed2, r["share_gate_proj"], r["share_up_proj"],
                              r["share_down_proj"], limit=limit_s)
    return (x.float() + acc).to(torch.bfloat16)


def _ref_decode_ring(x, r, l, p, caches, cos_f, sin_f, cos_s, sin_s, pool8, limit_e, limit_s):
    """The steploop decode composition over the ring, on the test's own state."""
    kind = "full" if l in STEP37.full_layers else "sliding"
    cos, sin = (cos_f, sin_f) if kind == "full" else (cos_s, sin_s)
    lin_k, lin_v, ring_k, ring_v = caches
    normed = ops.rms_norm(x, r["in_norm"])
    hq = r["q_proj"].n // D
    q = gemv(normed, r["q_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    k = gemv(normed, r["k_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    v = gemv(normed, r["v_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    gate = gemv(normed, r["g_proj"]).to(torch.bfloat16).float().reshape(-1)
    q = ops.rms_norm(q, r["q_norm"])
    k = ops.rms_norm(k, r["k_norm"])
    q, k = ops.rope_apply(q, k, cos[p:p + 1], sin[p:p + 1])
    if kind == "full":
        kc, vc = lin_k["full", l], lin_v["full", l]
        slot, visible, start, window = p, p + 1, 0, 0
    else:
        kc, vc = ring_k[l], ring_v[l]
        slot = p % WINDOW
        visible = min(p + 1, WINDOW)
        start = p - visible + 1
        window = WINDOW
    kc[slot] = k
    vc[slot] = v
    att = torch.empty(hq, D, dtype=torch.float32, device=x.device)
    attn_decode(q.contiguous(), kc, vc, gate, att, start, visible, window=window)
    o = gemv(att.to(torch.bfloat16).reshape(1, -1), r["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, r["post_norm"])
    if l not in STEP37.moe_layers:
        g = ops.silu_clamp(gemv(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                           gemv(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
        return (x.float() + gemv(g, r["mlp_down_proj"])).to(torch.bfloat16)
    ids, wt = ops.router_top8(normed2, r["router"], r["router_bias"])
    slots = ids % 8
    hg = torch.zeros(TOPK, 2, INT, device=x.device, dtype=torch.float32)
    moe6_gateup(pool8.data_ptr(), slots, normed2.float().reshape(-1), hg, STEP37)
    acc = torch.zeros(H, device=x.device, dtype=torch.float32)
    for i in range(TOPK):
        hh = ops.silu_clamp(hg[i, 0], hg[i, 1], limit_e)
        yr = torch.zeros(1, H, device=x.device, dtype=torch.float32)
        moe6_proj(pool8.data_ptr(), slots[i:i + 1], hh.contiguous(), yr, STEP37, "down")
        acc = acc + wt[i] * yr[0]
    sh = ops.silu_clamp(gemv(normed2, r["share_gate_proj"]).to(torch.bfloat16),
                        gemv(normed2, r["share_up_proj"]).to(torch.bfloat16), limit_s)
    acc = acc + gemv(sh.reshape(1, INT), r["share_down_proj"])[0]
    return (x.float() + acc).to(torch.bfloat16)


def _ref_decode_linear(x, r, l, p, caches, cos_f, sin_f, cos_s, sin_s, pool8, limit_e,
                       limit_s):
    """Pure-torch decode against the FULL linear history (never the ring): sliding reads
    exactly the (p - 512, p] rows with fp32 softmax math - independent of every kernel and
    of the handoff."""
    kind = "full" if l in STEP37.full_layers else "sliding"
    cos, sin = (cos_f, sin_f) if kind == "full" else (cos_s, sin_s)
    lin_k, lin_v, _ring_k, _ring_v = caches
    normed = ops.rms_norm(x, r["in_norm"])
    hq = r["q_proj"].n // D
    q = gemv(normed, r["q_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    k = gemv(normed, r["k_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    v = gemv(normed, r["v_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    gate = gemv(normed, r["g_proj"]).to(torch.bfloat16).float().reshape(-1)
    q = ops.rms_norm(q, r["q_norm"])
    k = ops.rms_norm(k, r["k_norm"])
    q, k = ops.rope_apply(q, k, cos[p:p + 1], sin[p:p + 1])
    if kind == "full":
        first, count = 0, p + 1
        kc, vc = lin_k["full", l], lin_v["full", l]
    else:
        count = min(p + 1, WINDOW)
        first = p - count + 1
        kc, vc = lin_k["sliding", l], lin_v["sliding", l]
    kc[p] = k
    vc[p] = v
    rows = torch.arange(first, first + count, device=x.device)
    kr = kc[rows]                                  # [count, 8, D] bf16
    vr = vc[rows]
    n_rep = hq // 8
    kr = kr.repeat_interleave(n_rep, dim=1).float().transpose(0, 1)   # [hq, count, D]
    vr = vr.repeat_interleave(n_rep, dim=1).float().transpose(0, 1)
    sc = torch.einsum("hd,hkd->hk", q.float(), kr) / (D ** 0.5)
    pmat = torch.softmax(sc, dim=-1)
    att = torch.einsum("hk,hkd->hd", pmat, vr)
    att = att / (1.0 + torch.exp(-gate))[:, None]
    o = gemv(att.to(torch.bfloat16).reshape(1, -1), r["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, r["post_norm"])
    if l not in STEP37.moe_layers:
        g = ops.silu_clamp(gemv(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                           gemv(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
        return (x.float() + gemv(g, r["mlp_down_proj"])).to(torch.bfloat16)
    ids, wt = ops.router_top8(normed2, r["router"], r["router_bias"])
    slots = ids % 8
    hg = torch.zeros(TOPK, 2, INT, device=x.device, dtype=torch.float32)
    moe6_gateup(pool8.data_ptr(), slots, normed2.float().reshape(-1), hg, STEP37)
    acc = torch.zeros(H, device=x.device, dtype=torch.float32)
    for i in range(TOPK):
        hh = ops.silu_clamp(hg[i, 0], hg[i, 1], limit_e)
        yr = torch.zeros(1, H, device=x.device, dtype=torch.float32)
        moe6_proj(pool8.data_ptr(), slots[i:i + 1], hh.contiguous(), yr, STEP37, "down")
        acc = acc + wt[i] * yr[0]
    sh = ops.silu_clamp(gemv(normed2, r["share_gate_proj"]).to(torch.bfloat16),
                        gemv(normed2, r["share_up_proj"]).to(torch.bfloat16), limit_s)
    acc = acc + gemv(sh.reshape(1, INT), r["share_down_proj"])[0]
    return (x.float() + acc).to(torch.bfloat16)


def _ref_pipeline(w, src, ids, new_steps, *, ring: bool, chunk=256, device="cuda"):
    """One reference run: prefill (chunk-major) then decode steps. ring=True uses the same
    kernel calls as the engine over its own handoff state (bit comparison); ring=False is
    the pure-torch linear-window anchor (tolerance comparison)."""
    t_total = int(ids.numel())
    span = t_total + new_steps
    llama3 = tuple(v for k, v in STEP37.rope_scaling if k != "rope_type")
    cos_f, sin_f = ops.rope_tables(64, STEP37.rope_theta_full, span, llama3=llama3, device=device)
    cos_s, sin_s = ops.rope_tables(D, STEP37.rope_theta_sliding, span, llama3=llama3, device=device)
    lin_k, lin_v = {}, {}
    for l in STEP37.full_layers:
        lin_k["full", l] = torch.zeros(span, 8, D, dtype=torch.bfloat16, device=device)
        lin_v["full", l] = torch.zeros(span, 8, D, dtype=torch.bfloat16, device=device)
    for l in STEP37.sliding_layers:
        lin_k["sliding", l] = torch.zeros(span, 8, D, dtype=torch.bfloat16, device=device)
        lin_v["sliding", l] = torch.zeros(span, 8, D, dtype=torch.bfloat16, device=device)
    pool8 = src.gpu
    for c0 in range(0, t_total, chunk):
        t = min(chunk, t_total - c0)
        x = w["embed"][ids[c0:c0 + t]]
        for l in range(STEP37.num_layers):
            kind = "full" if l in STEP37.full_layers else "sliding"
            cos, sin = (cos_f, sin_f) if kind == "full" else (cos_s, sin_s)
            kc = lin_k["full", l] if kind == "full" else lin_k["sliding", l]
            vc = lin_v["full", l] if kind == "full" else lin_v["sliding", l]
            pool = pool8.repeat(STEP37.num_experts // 8, 1) if l in STEP37.moe_layers else None
            le = STEP37.swiglu_limit_experts.get(l, 0.0)
            ls = STEP37.swiglu_limit_shared.get(l, 0.0)
            x = _ref_chunk(x, w["layers"][l], kc, vc, c0, kind, cos, sin, pool, le, ls)
    last = x[-1]
    ring_k: dict = {}
    ring_v: dict = {}
    if ring:
        n = min(WINDOW, t_total)
        p = torch.arange(t_total - n, t_total, device=device)
        rows = p % WINDOW
        for l in STEP37.sliding_layers:
            rk = torch.zeros(WINDOW, 8, D, dtype=torch.bfloat16, device=device)
            rv = torch.zeros(WINDOW, 8, D, dtype=torch.bfloat16, device=device)
            rk[rows] = lin_k["sliding", l][p]
            rv[rows] = lin_v["sliding", l][p]
            ring_k[l], ring_v[l] = rk, rv
    step_fn = _ref_decode_ring if ring else _ref_decode_linear
    caches = (lin_k, lin_v, ring_k, ring_v)
    logits0 = gemm(ops.rms_norm(last.unsqueeze(0), w["final_norm"]), w["lm_head"]).reshape(-1)
    outs = []
    prev = logits0
    for i in range(new_steps):
        token = int(prev.argmax())
        x = w["embed"][torch.tensor([token], device=device)]
        for l in range(STEP37.num_layers):
            le = STEP37.swiglu_limit_experts.get(l, 0.0)
            ls = STEP37.swiglu_limit_shared.get(l, 0.0)
            x = step_fn(x, w["layers"][l], l, t_total + i, caches, cos_f, sin_f, cos_s,
                        sin_s, pool8, le, ls)
        prev = gemm(ops.rms_norm(x, w["final_norm"]), w["lm_head"]).reshape(-1)
        outs.append(prev)
    return logits0, outs


@pytest.mark.cuda
def test_engine_matches_inline_ring_and_linear_window(env):
    """One engine run (600-token prompt crossing the ring handoff, 24 decode steps wrapping
    the ring) against the bit anchor and the linear-window anchor."""
    torch.manual_seed(0)
    w, src = env
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, V, (600,), generator=g)
    engine = Step37Engine(w, src, pool_records=64, pos_max=1024)
    logits0 = engine.prefill(ids, chunk=256)
    tokens, infos = [], []
    for _ in range(24):
        logits = engine.decode_step(tokens[-1] if tokens else int(logits0.argmax()))
        tokens.append(int(logits.argmax()))
        infos.append(logits)
    assert engine.pos == 624

    ref0, refs = _ref_pipeline(w, src, ids, 24, ring=True)
    assert torch.equal(logits0, ref0), _rel(logits0, ref0)
    for i, (got, want) in enumerate(zip(infos, refs)):
        assert torch.equal(got, want), (i, _rel(got, want))

    lin0, lins = _ref_pipeline(w, src, ids, 24, ring=False)
    rels = [_rel(logits0, lin0)] + [_rel(a, b) for a, b in zip(infos, lins)]
    print("linear-window rels:", " ".join(f"{r:.2e}" for r in rels), flush=True)
    assert rels[0] <= CHIP_TOL and int(logits0.argmax()) == int(lin0.argmax())
    for i, (got, want) in enumerate(zip(infos, lins)):
        assert rels[i + 1] <= CHIP_TOL, (i, rels[i + 1])
        assert int(got.argmax()) == int(want.argmax()), i


@pytest.mark.cuda
def test_engine_chunking_invariance(env):
    """The same prompt prefill+decoded with one chunk and with ragged chunks: the known
    ulp-level tile drift is the only allowed difference."""
    w, src = env
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, V, (96,), generator=g)
    runs = {}
    for tag, chunk in (("one", 96), ("ragged", 37)):
        engine = Step37Engine(w, src, pool_records=64, pos_max=192)
        lg = engine.prefill(ids, chunk=chunk)
        steps = [lg.clone()]
        tok = int(lg.argmax())
        for _ in range(4):
            lg2 = engine.decode_step(tok)
            tok = int(lg2.argmax())
            steps.append(lg2.clone())
        runs[tag] = steps
    for i, (a, b) in enumerate(zip(runs["one"], runs["ragged"])):
        r = _rel(a, b)
        assert r <= CHUNK_TOL, (i, r)
        assert int(a.argmax()) == int(b.argmax()), i


# ---- anchor 3: the CLOCK pool against the simulator --------------------------------------

def _sim_clock(stream, cap, n_experts=STEP37.num_experts):
    """The trace-family simulator rules inline: keys (layer, expert), insert ref CLEAR, a
    hit sets ref, the hand clears set bits while sweeping; returns hit flags per access and
    the final key/ref/hand/eviction state for full-state comparison."""
    keys = [None] * cap
    ref = [False] * cap
    slot = {}
    hand = 0
    flags = []
    evictions = 0
    for layer, expert in stream:
        key = layer * n_experts + expert
        i = slot.get(key)
        if i is not None:
            ref[i] = True
            flags.append(True)
            continue
        while ref[hand]:
            ref[hand] = False
            hand = (hand + 1) % cap
        old = keys[hand]
        if old is not None:
            del slot[old]
            evictions += 1
        keys[hand] = key
        ref[hand] = False
        slot[key] = hand
        hand = (hand + 1) % cap
        flags.append(False)
    return flags, keys, ref, hand, evictions


@pytest.mark.cuda
def test_pool_matches_clock_simulator():
    """Same access stream (with duplicates and batched calls, the shape the engine hands
    the pool) through the simulator and the pool: identical decisions per access and an
    identical final state (slot->key, ref bits, hand, eviction count)."""
    rng = random.Random(9)
    cap = 200
    pool = Step37Pool(cap, _ZeroSource(), device="cuda")
    stream = [(l, rng.randrange(STEP37.num_experts))
              for t in range(50) for l in range(len(STEP37.moe_layers))
              for _ in range(TOPK)]
    # force duplicates inside single calls: every fourth id repeats the previous one
    stream = [stream[i - 1] if i % 4 == 3 else s for i, s in enumerate(stream)]
    flags, sim_keys, sim_ref, sim_hand, sim_evictions = _sim_clock(stream, cap)
    pos = 0
    for t in range(50):
        for l in range(len(STEP37.moe_layers)):
            ids = [e for (ly, e) in stream[pos:pos + TOPK]]
            assert all(ly == l for ly, _ in stream[pos:pos + TOPK])
            got = pool.slot_rows(l, torch.tensor(ids, dtype=torch.int32, device="cuda"),
                                 measure=True)
            # every returned row must hold the requested expert's record for this call
            for i, e in enumerate(ids):
                assert pool.keys[int(got[i])] == (l, e), (t, l, i)
            pos += TOPK
    assert pos == len(stream)
    assert pool.hits == sum(flags)
    assert pool.misses == len(flags) - sum(flags)
    assert pool.evictions == sim_evictions
    assert pool.bytes_read == pool.misses * RECORD_WORDS * 4
    assert pool.hand == sim_hand
    assert [None if k is None else k[0] * STEP37.num_experts + k[1]
            for k in pool.keys] == sim_keys
    assert pool.ref == sim_ref
    # warmup exclusion: none of the four counters moves while measure=False, but the CLOCK
    # state itself must still advance (the simulator also keeps filling during warmup)
    pool.reset_stats()
    before_hand = pool.hand
    for i in range(3):
        pool.slot_rows(0, torch.tensor([i, i], dtype=torch.int32, device="cuda"),
                       measure=False)
    assert (pool.hits, pool.misses, pool.evictions, pool.bytes_read) == (0, 0, 0, 0)
    assert pool.hand != before_hand
    with pytest.raises(ValueError):
        Step37Pool(TOPK - 1, _ZeroSource(), device="cuda")   # capacity below top_k


@pytest.mark.cuda
def test_preflight_formula():
    """The budget arithmetic: bytes accumulated exactly and rounded UP once, pool fully
    committed, prefill transients included, and chunk-proportional workspaces (the second
    review round: h_buf + out_rows at chunk 8192 alone are 1,280 MiB, more than the old
    fixed slack)."""
    from slotstream_spark.runtime.step37_engine import (
        DM12_FLOOR_MIB, PIPELINED_MARGIN_MIB, preflight_decide, preflight_need_mib)
    assert PIPELINED_MARGIN_MIB == 10_240   # bounded by the two soak points (3,286, 11,456)
    ttft = preflight_need_mib(pos_max=8257, pool_records=336, prompt_tokens=8192, chunk=256)
    assert ttft["pool_mib"] == 4095          # 336 x 12,779,520 B
    assert ttft["full_caches_mib"] == 387    # 8257 x 49,152 B
    assert ttft["prompt_mib"] == 1120        # 8192 x (135,168 + 8,192) B
    assert ttft["transient_mib"] == 14440    # 4 x 288 records (pinned x2 + ping-pong x2) + 400
    assert ttft["workspace_mib"] == 293      # 256 x (8 x 1280 x 2 + 8 x 4096 x 4) + 256 MiB
    assert ttft["margin_mib"] == 10240       # the measured allocator/RSS overshoot
    assert ttft["need_mib"] == 39358         # exact byte sum, ceil-rounded once
    big = preflight_need_mib(pos_max=8257, pool_records=336, prompt_tokens=8192, chunk=8192)
    assert big["workspace_mib"] == 1440 and big["need_mib"] == 40505
    dec = preflight_need_mib(pos_max=832, pool_records=4300, prompt_tokens=512, chunk=256,
                             pipelined_upload=False)   # decode keeps the measured shape
    assert dec["pool_mib"] == 52406
    assert dec["need_mib"] == 69011     # no margin on the sync path: its budget is the
    # measured decode-gate configuration (accepted at 1.1 GiB slack and survived)
    assert preflight_need_mib(pos_max=832, pool_records=4300, prompt_tokens=512,
                              chunk=256)["need_mib"] == 69011 + 7020 + 10240
    sync = preflight_need_mib(pos_max=8257, pool_records=336, prompt_tokens=8192,
                              chunk=256, pipelined_upload=False)
    assert sync["transient_mib"] == 7420 and sync["need_mib"] == 22098   # the measured pre-pipeline budget
    # the accept/refuse branches at the threshold, with a substituted MemAvailable
    assert preflight_decide(ttft["need_mib"], DM12_FLOOR_MIB + ttft["need_mib"])
    assert preflight_decide(ttft["need_mib"], DM12_FLOOR_MIB + ttft["need_mib"] + 1)
    assert not preflight_decide(ttft["need_mib"], DM12_FLOOR_MIB + ttft["need_mib"] - 1)
    assert not preflight_decide(100, 100)


@pytest.mark.cuda
def test_loader_expert_records_roundtrip(tmp_path):
    from test_loader_mixb import _write_artifact
    d, layer_recs = _write_artifact(tmp_path, pool_layers=2, num_experts=4, seed=3)
    loader = MixBLoader(d, num_experts=4)
    got = loader.expert_records(1, [3, 0])
    assert torch.equal(got[0], layer_recs[1][3][0])
    assert torch.equal(got[1], layer_recs[1][0][0])
    empty = loader.expert_records(0, [])
    assert empty.shape == (0, RECORD_WORDS) and empty.dtype == torch.int32
    src = MixBRecordSource(loader)
    assert torch.equal(src.fetch(0, [2])[0], layer_recs[0][2][0])
    with pytest.raises(ValueError):
        loader.expert_records(0, [4])
    with pytest.raises(ValueError):
        loader.expert_records(2, [0])


@pytest.mark.cuda
def test_engine_guards(env):
    w, src = env
    engine = Step37Engine(w, src, pool_records=8, pos_max=48)
    ids = torch.arange(10) % V
    assert int(engine.prefill(ids, chunk=8).argmax()) >= 0
    assert engine.pos == 10
    with pytest.raises(ValueError):
        engine.prefill(ids, chunk=8)          # no reset between sequences
    with pytest.raises(ValueError):
        Step37Engine(w, src, pool_records=8, pos_max=48).prefill(torch.arange(60) % V)
    engine.reset()
    assert engine.pos == 0
    lg = engine.prefill(ids, chunk=8)
    tok = int(lg.argmax())
    for _ in range(38):
        tok = int(engine.decode_step(tok).argmax())
    assert engine.pos == 48
    with pytest.raises(ValueError):
        engine.decode_step(tok)               # past pos_max
    with pytest.raises(ValueError):
        engine.decode_step(-3)                # outside the embedding table
    nopool = Step37Engine(w, src, pool_records=0, pos_max=48)
    nopool.prefill(ids, chunk=8)
    with pytest.raises(ValueError):
        nopool.decode_step(1)
    with pytest.raises(ValueError):
        Step37Engine(w, src, pool_records=0, pos_max=48).prefill(ids, chunk=0)


@pytest.mark.cuda
def test_loader_pool_layer_streamed_matches_bulk(tmp_path):
    """The streamed loader path (bounded host staging) must produce the identical device
    tensor the bulk read produces, chunk boundaries included."""
    from test_loader_mixb import _write_artifact
    d, layer_recs = _write_artifact(tmp_path, pool_layers=2, num_experts=4, seed=5)
    loader = MixBLoader(d, num_experts=4)
    for chunk in (1, 3, 32):     # 32 exceeds num_experts: the single-chunk path
        streamed = loader.pool_layer_streamed(1, device="cuda", chunk=chunk)
        bulk = loader.pool_layer(1, device="cuda")
        assert torch.equal(streamed, bulk)
    with pytest.raises(ValueError):
        loader.pool_layer_streamed(2, device="cuda")


@pytest.fixture(scope="module")
def env():
    if not torch.cuda.is_available():
        pytest.skip("cuda required")
    w = _make_weights(11)
    src = _AliasSource()
    yield w, src
    del w, src
    torch.cuda.empty_cache()

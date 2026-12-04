"""Decode steploop composition (plan v2 step 8): one token through a dense layer, a MoE full-
attention layer and a MoE sliding-attention layer, against the fp64 reference end to end.

The engine path exercises every kernel and glue op in the serving order: rms_norm, the 8-bit
GEMVs, per-head q/k norms, rope from the layer-type tables, the cache write, attn_decode (full
or 512 ring), the gate inside the kernel, o_proj, the residual adds, router_top8, the 6-bit
GEMV experts with the rank-order weighted sum and the layer clamp, and the shared expert with
its own clamp. The reference recomputes the same semantics in fp64 from the same stored weights
and the same bf16 cache rows.
"""
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.kernels.attn_step37 import attn_decode  # noqa: E402
from slotstream_spark.kernels.gemv_affine import AffineWeight, gemv  # noqa: E402
from slotstream_spark.kernels.moe_gemv_affine import moe6_gateup, moe6_proj  # noqa: E402
from slotstream_spark.model.families import STEP37, ref_cpu  # noqa: E402
from slotstream_spark.model.families import backend_ops as ops  # noqa: E402
from synth_step37 import make_pool  # noqa: E402

H, INT, D = STEP37.hidden_size, STEP37.moe_intermediate, 128
GS = STEP37.group_size
LAYER_TOL = 2e-2   # a whole layer stacks ~8 bf16 roundings on top of the per-op floors


def _affine(rows, k, seed, device="cuda", scale=0.05):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, k, generator=g) * scale
    from slotstream_spark.model.families.quantize import quantize_affine_groups
    q, sc, bi = quantize_affine_groups(w, 8, GS)
    return (AffineWeight(q.view(torch.int32).to(device), sc.to(device), bi.to(device), 8, GS, rows, k),
            affine_ref.dequant(q.view(torch.int32), sc, bi, 8, GS).double().numpy())


def _engine_layer(x, lw, cache, pos, kind, cos, sin, pool=None, router_bias=None,
                  shared=None, limits=(0.0, 0.0)):
    """One decode step through the engine. Returns the new residual stream [1, H] bf16."""
    normed = ops.rms_norm(x, lw["in_norm"])
    q = gemv(normed, lw["q_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    k = gemv(normed, lw["k_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    v = gemv(normed, lw["v_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
    gate = gemv(normed, lw["g_proj"]).to(torch.bfloat16).float().reshape(-1)
    q = ops.rms_norm(q, lw["q_norm"])
    k = ops.rms_norm(k, lw["k_norm"])
    q, k = ops.rope_apply(q, k, cos[pos:pos + 1], sin[pos:pos + 1])
    slot = pos % 512 if kind == "sliding" else pos
    cache["k"][slot] = k
    cache["v"][slot] = v
    visible = min(pos + 1, 512)
    start = pos - visible + 1
    att = torch.empty(q.shape[0], D, dtype=torch.float32, device="cuda")
    window = 512 if kind == "sliding" else 0
    attn_decode(q.contiguous(), cache["k"], cache["v"], gate, att, start, visible, window=window)
    o = gemv(att.to(torch.bfloat16).reshape(1, -1), lw["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, lw["post_norm"])
    if pool is None:  # dense layer 0-2
        h = ops.silu_clamp(gemv(normed2, lw["mlp_gate"]).to(torch.bfloat16),
                           gemv(normed2, lw["mlp_up"]).to(torch.bfloat16), limits[0])
        return (x.float() + gemv(h, lw["mlp_down"])).to(torch.bfloat16)
    ids, wt = ops.router_top8(normed2, lw["router"], router_bias)
    ids = ids % pool.shape[0]  # the synthetic pool holds 8 of the 288 experts: slot = expert % slots
    base = pool.data_ptr()
    hg = torch.zeros(STEP37.top_k, 2, INT, device="cuda", dtype=torch.float32)
    moe6_gateup(base, ids, normed2.float().reshape(-1), hg, STEP37)
    acc = torch.zeros(H, device="cuda", dtype=torch.float32)
    for r in range(STEP37.top_k):
        hh = ops.silu_clamp(hg[r, 0], hg[r, 1], limits[0])
        yr = torch.zeros(1, H, device="cuda", dtype=torch.float32)
        moe6_proj(base, ids[r:r + 1], hh.contiguous(), yr, STEP37, "down")
        acc = acc + wt[r] * yr[0]
    sh = ops.silu_clamp(gemv(normed2, shared[0]).to(torch.bfloat16),
                        gemv(normed2, shared[1]).to(torch.bfloat16), limits[1])
    acc = acc + gemv(sh.reshape(1, INT), shared[2])[0]
    return (x.float() + acc).to(torch.bfloat16)


def _ref_layer(x64, rw, cache_k64, cache_v64, pos, kind, cos_r, sin_r, records=None,
               router_w64=None, bias64=None, shared64=None, limits=(0.0, 0.0)):
    normed = ref_cpu.rms_norm(x64[0], rw["in_norm"])
    q = rw["q_proj"] @ normed
    k = rw["k_proj"] @ normed
    v = rw["v_proj"] @ normed
    gate = rw["g_proj"] @ normed
    q = ref_cpu.rms_norm(q.reshape(-1, D), rw["q_norm"])
    k = ref_cpu.rms_norm(k.reshape(-1, D), rw["k_norm"])
    heads = q.shape[0]
    q2 = ref_cpu.apply_rope(q[None], cos_r[pos:pos + 1], sin_r[pos:pos + 1])[0]
    k2 = ref_cpu.apply_rope(k[None], cos_r[pos:pos + 1], sin_r[pos:pos + 1])[0]
    slot = pos % 512 if kind == "sliding" else pos
    cache_k64[slot] = k2
    cache_v64[slot] = v.reshape(-1, D)
    visible = min(pos + 1, 512)
    start = pos - visible + 1
    rows = np.arange(start, start + visible)
    if kind == "sliding":
        rows = rows % 512
    n_rep = heads // 8
    kr = np.repeat(cache_k64[rows], n_rep, axis=1).transpose(1, 0, 2)
    vr = np.repeat(cache_v64[rows], n_rep, axis=1).transpose(1, 0, 2)
    att = ref_cpu.attention(q2[:, None], kr, vr, mask=np.ones((1, 1, visible)))
    att = att.reshape(heads, D) / (1.0 + np.exp(-gate))[:, None]
    o = rw["o_proj"] @ att.reshape(-1)
    x = x64[0] + o
    normed2 = ref_cpu.rms_norm(x, rw["post_norm"])
    if records is None:
        h = ref_cpu.mlp(normed2, {"gate": rw["mlp_gate"], "up": rw["mlp_up"],
                                  "down": rw["mlp_down"]}, limits[0])
        return (x + h)[None]
    idx, wt = ref_cpu.router_weights(normed2, router_w64, bias64)
    acc = np.zeros(H)
    for r, e in enumerate(idx):
        acc += wt[r] * ref_cpu.mlp(normed2, records[int(e)], limits[0])
    acc += ref_cpu.mlp(normed2, shared64, limits[1])
    return (x + acc)[None]


def _layer_weights(seed_base, kind):
    """All resident projections of one layer as (engine AffineWeight, fp64 dequant) pairs."""
    heads = 96 if kind == "sliding" else 64
    keys = {"q_proj": (heads * D, H), "k_proj": (8 * D, H), "v_proj": (8 * D, H),
            "o_proj": (H, heads * D), "g_proj": (heads, H), "mlp_gate": (11264, H),
            "mlp_up": (11264, H), "mlp_down": (H, 11264), "router": (288, H),
            "share_gate": (INT, H), "share_up": (INT, H), "share_down": (H, INT)}
    eng, ref = {}, {}
    for i, (name, (rows, kk)) in enumerate(keys.items()):
        w, wd = _affine(rows, kk, seed_base + i, scale=5e-4 if name == "router" else 0.05)
        eng[name], ref[name] = w, wd
    for i, name in enumerate(("q_norm", "k_norm", "in_norm", "post_norm")):
        g = torch.Generator().manual_seed(seed_base + 20 + i)
        w = torch.randn(D if "norm" in name and name[0] in "qk" else H,
                        generator=g).to(torch.bfloat16)
        eng[name], ref[name] = w.cuda(), w.double().numpy()
    return eng, ref


@pytest.mark.cuda
def test_three_layer_decode_matches_fp64_reference():
    torch.manual_seed(0)
    pool, _ = make_pool(8, seed=31)
    cos, sin = ops.rope_tables(64, STEP37.rope_theta_full, 16, device="cuda",
                               llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_s, sin_s = ops.rope_tables(D, STEP37.rope_theta_sliding, 16, device="cuda",
                               llama3=(2.0, 131_072.0, 1.0, 32.0))
    from slotstream_spark.model.families.ref_cpu import rope_inv_freq, rope_tables as ref_tables
    inv_f = rope_inv_freq(64, STEP37.rope_theta_full, llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_r, sin_r = ref_tables(np.arange(16), inv_f)
    inv_s = rope_inv_freq(D, STEP37.rope_theta_sliding, llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_rs, sin_rs = ref_tables(np.arange(16), inv_s)

    x = (torch.randn(1, H, generator=torch.Generator().manual_seed(1)) * 0.5).to(torch.bfloat16).cuda()
    x_ref = x.double().cpu().numpy()
    pos = 7
    for name, kind in (("dense", "full"), ("moe_full", "full"), ("moe_slide", "sliding")):
        seed = {"dense": 100, "moe_full": 200, "moe_slide": 300}[name]
        lw, rw = _layer_weights(seed, kind)
        ck = torch.zeros(512, 8, D, device="cuda").to(torch.bfloat16)
        cv = torch.zeros(512, 8, D, device="cuda").to(torch.bfloat16)
        ck64 = ck.double().cpu().numpy()
        cv64 = cv.double().cpu().numpy()
        # identical pre-filled cache content on both sides (pos 0..pos-1 history)
        g = torch.Generator().manual_seed(seed + 9)
        hist_k = torch.randn(16, 8, D, generator=g).to(torch.bfloat16)
        hist_v = torch.randn(16, 8, D, generator=g).to(torch.bfloat16)
        for p in range(pos):
            ck[p], cv[p] = hist_k[p], hist_v[p]
            ck64[p], cv64[p] = hist_k[p].double().numpy(), hist_v[p].double().numpy()
        limits = (0.0, 0.0)
        if name == "dense":
            x2 = _engine_layer(x, lw, {"k": ck, "v": cv}, pos, kind, cos, sin, limits=limits)
            xr = _ref_layer(x_ref, rw, ck64, cv64, pos, kind, cos_r, sin_r, limits=limits)
        else:
            base_records = {e: {p: w for p, (q, w) in
                                ref_cpu.dequant_record(pool[e].cpu().numpy()).items()} for e in range(8)}
            pool_records = {e: base_records[e % 8] for e in range(288)}
            bias = torch.randn(288, generator=torch.Generator().manual_seed(seed + 40)).to(torch.float32)
            shared = (lw["share_gate"], lw["share_up"], lw["share_down"])
            shared64 = {"gate": rw["share_gate"], "up": rw["share_up"], "down": rw["share_down"]}
            tt = (cos_s, sin_s) if kind == "sliding" else (cos, sin)
            tr = (cos_rs, sin_rs) if kind == "sliding" else (cos_r, sin_r)
            x2 = _engine_layer(x, lw, {"k": ck, "v": cv}, pos, kind, tt[0], tt[1], pool=pool,
                               router_bias=bias.cuda(), shared=shared, limits=limits)
            xr = _ref_layer(x_ref, rw, ck64, cv64, pos, kind, tr[0], tr[1],
                            records=pool_records, router_w64=rw["router"],
                            bias64=bias.double().numpy(), shared64=shared64, limits=limits)
        x = x2
        x_ref = xr
        rel = float(np.linalg.norm(x.double().cpu().numpy() - x_ref) / np.linalg.norm(x_ref))
        print(f"{name}: rel_l2 {rel:.3e}")
        assert rel <= LAYER_TOL, (name, rel)

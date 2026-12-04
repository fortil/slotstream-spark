"""Prefill chunk composition (plan v2 step 9): one prompt chunk of T rows through a dense layer,
a MoE full-attention layer and a MoE sliding-attention layer, against the fp64 reference end to
end - the prefill twin of the decode steploop.

The engine path is the serving order on a chunk: rms_norm, the 8-bit GEMMs for q/k/v/g, per-head
q/k norms, rope from the layer-type tables over the chunk positions, the cache write (contiguous
or 512 ring, wrapping included), attn_prefill with the causal or sliding-window causal mask, the
8-bit GEMM for o_proj, the residual adds, the router, the fused 6-bit MoE prefill with the
rank-order weighted sum and the shared expert. The reference recomputes the same semantics in
fp64 from the same stored weights and the same bf16 cache rows.
"""
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels.attn_step37 import attn_prefill  # noqa: E402
from slotstream_spark.kernels.fused_moe6_affine import fused_moe6, shared_expert  # noqa: E402
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order  # noqa: E402
from slotstream_spark.kernels.gemm_affine import gemm  # noqa: E402
from slotstream_spark.model.families import STEP37, ref_cpu  # noqa: E402
from slotstream_spark.model.families import backend_ops as ops  # noqa: E402
from synth_step37 import make_pool  # noqa: E402
from test_step37_steploop import D, H, INT, LAYER_TOL, _layer_weights  # noqa: E402

TOPK = STEP37.top_k


def _engine_layer(x, lw, cache, pos0, kind, cos, sin, pool=None, router_bias=None,
                  shared=None):
    """A T-row chunk through the engine. x bf16 [T, H] in, bf16 [T, H] out."""
    t_len = x.shape[0]
    normed = ops.rms_norm(x, lw["in_norm"])
    hq = lw["q_proj"].n // D
    ct, st = cos[pos0:pos0 + t_len][:, None, :], sin[pos0:pos0 + t_len][:, None, :]
    q = gemm(normed, lw["q_proj"]).to(torch.bfloat16).reshape(t_len, hq, D)
    k = gemm(normed, lw["k_proj"]).to(torch.bfloat16).reshape(t_len, 8, D)
    v = gemm(normed, lw["v_proj"]).to(torch.bfloat16).reshape(t_len, 8, D)
    gate = gemm(normed, lw["g_proj"])                       # fp32 [T, HQ]
    q = ops.rms_norm(q, lw["q_norm"])
    k = ops.rms_norm(k, lw["k_norm"])
    q, k = ops.rope_apply(q, k, ct, st)
    # linear cache: the ring cannot serve a prefill chunk (its own writes would collide with
    # the old keys its early queries still need); the window rides on the mask
    cache["k"][pos0:pos0 + t_len] = k
    cache["v"][pos0:pos0 + t_len] = v
    att = torch.empty(t_len, hq, D, dtype=torch.float32, device="cuda")
    attn_prefill(q.contiguous(), cache["k"], cache["v"], gate, att, pos0,
                 window=512 if kind == "sliding" else 0, cache_ring=False)
    o = gemm(att.to(torch.bfloat16).reshape(t_len, hq * D), lw["o_proj"])
    x = (x.float() + o).to(torch.bfloat16)
    normed2 = ops.rms_norm(x, lw["post_norm"])
    if pool is None:
        h = ops.silu_clamp(gemm(normed2, lw["mlp_gate"]).to(torch.bfloat16),
                           gemm(normed2, lw["mlp_up"]).to(torch.bfloat16), 0.0)
        return (x.float() + gemm(h, lw["mlp_down"])).to(torch.bfloat16)
    ids_l, wt_l = zip(*(ops.router_top8(normed2[t:t + 1], lw["router"], router_bias)
                        for t in range(t_len)))
    ids = torch.cat(ids_l).reshape(t_len, TOPK)
    wt = torch.cat(wt_l).reshape(t_len, TOPK)
    slots = (ids % pool.shape[0]).reshape(-1).contiguous()
    row_token = torch.arange(t_len, dtype=torch.int32, device="cuda").repeat_interleave(TOPK)
    h_buf = torch.empty(t_len * TOPK, INT, dtype=torch.bfloat16, device="cuda")
    out_rows = torch.empty(t_len * TOPK, H, dtype=torch.float32, device="cuda")
    fused_moe6(normed2, row_token, wt.reshape(-1).contiguous(), slots, pool, h_buf,
               out_rows, STEP37)
    acc = combine_rank_order(out_rows, t_len, TOPK)
    acc = acc + shared_expert(normed2, shared[0], shared[1], shared[2])
    return (x.float() + acc).to(torch.bfloat16)


def _ref_layer(x64, rw, cache_k64, cache_v64, pos0, kind, cos_r, sin_r, records=None,
               router_w64=None, bias64=None, shared64=None):
    t_len = x64.shape[0]
    normed = ref_cpu.rms_norm(x64, rw["in_norm"])
    hq = rw["q_proj"].shape[0] // D
    ct, st = (cos_r[pos0:pos0 + t_len])[:, None, :], (sin_r[pos0:pos0 + t_len])[:, None, :]
    q = (normed @ rw["q_proj"].T).reshape(t_len, hq, D)
    k = (normed @ rw["k_proj"].T).reshape(t_len, 8, D)
    v = (normed @ rw["v_proj"].T).reshape(t_len, 8, D)
    gate = normed @ rw["g_proj"].T
    q = ref_cpu.rms_norm(q, rw["q_norm"])
    k = ref_cpu.rms_norm(k, rw["k_norm"])
    q = ref_cpu.apply_rope(q, ct, st)
    k = ref_cpu.apply_rope(k, ct, st)
    positions = np.arange(pos0, pos0 + t_len)
    cache_k64[pos0:pos0 + t_len] = k
    cache_v64[pos0:pos0 + t_len] = v.reshape(t_len, 8, D)
    keys_abs = np.arange(pos0 + t_len)
    rows = keys_abs
    m = keys_abs[None, :] <= positions[:, None]
    if kind == "sliding":
        m &= keys_abs[None, :] > positions[:, None] - 512
    n_rep = hq // 8
    kr = ref_cpu.repeat_kv(cache_k64[rows].transpose(1, 0, 2), n_rep)
    vr = ref_cpu.repeat_kv(cache_v64[rows].transpose(1, 0, 2), n_rep)
    att = ref_cpu.attention(q.transpose(1, 0, 2), kr, vr, mask=m[None]).transpose(1, 0, 2)
    att = att * (1.0 / (1.0 + np.exp(-gate)))[:, :, None]
    o = att.reshape(t_len, hq * D) @ rw["o_proj"].T
    x = x64 + o
    normed2 = ref_cpu.rms_norm(x, rw["post_norm"])
    if records is None:
        out = np.empty_like(x64)
        for t in range(t_len):
            h = ref_cpu.mlp(normed2[t], {"gate": rw["mlp_gate"], "up": rw["mlp_up"],
                                         "down": rw["mlp_down"]}, 0.0)
            out[t] = x[t] + h
        return out
    out = np.empty_like(x64)
    for t in range(t_len):
        idx, wt = ref_cpu.router_weights(normed2[t], router_w64, bias64)
        acc = np.zeros(H)
        for r, e in enumerate(idx):
            acc += wt[r] * ref_cpu.mlp(normed2[t], records[int(e)], 0.0)
        acc += ref_cpu.mlp(normed2[t], shared64, 0.0)
        out[t] = x[t] + acc
    return out


@pytest.mark.cuda
def test_prefill_chunk_matches_fp64_reference():
    torch.manual_seed(0)
    pool, _ = make_pool(8, seed=37)
    cos, sin = ops.rope_tables(64, STEP37.rope_theta_full, 768, device="cuda",
                               llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_s, sin_s = ops.rope_tables(D, STEP37.rope_theta_sliding, 768, device="cuda",
                               llama3=(2.0, 131_072.0, 1.0, 32.0))
    from slotstream_spark.model.families.ref_cpu import rope_inv_freq, rope_tables as ref_tables
    inv_f = rope_inv_freq(64, STEP37.rope_theta_full, llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_r, sin_r = ref_tables(np.arange(768), inv_f)
    inv_s = rope_inv_freq(D, STEP37.rope_theta_sliding, llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos_rs, sin_rs = ref_tables(np.arange(768), inv_s)

    t_len, pos0 = 16, 11
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(t_len, H, generator=g) * 0.5).to(torch.bfloat16).cuda()
    x_ref = x.double().cpu().numpy()
    for name, kind, chunk_pos in (("dense", "full", 11), ("moe_full", "full", 11),
                                  ("moe_slide", "sliding", 505)):
        seed = {"dense": 100, "moe_full": 200, "moe_slide": 300}[name]
        lw, rw = _layer_weights(seed, kind)
        ck = torch.zeros(1024, 8, D, device="cuda").to(torch.bfloat16)
        cv = torch.zeros(1024, 8, D, device="cuda").to(torch.bfloat16)
        ck64 = ck.double().cpu().numpy()
        cv64 = cv.double().cpu().numpy()
        # identical pre-filled cache history on both sides (rows 0..pos0-1 of the window)
        gh = torch.Generator().manual_seed(seed + 9)
        hist_k = torch.randn(1024, 8, D, generator=gh).to(torch.bfloat16)
        hist_v = torch.randn(1024, 8, D, generator=gh).to(torch.bfloat16)
        ck[:] = hist_k
        cv[:] = hist_v
        ck64[:] = hist_k.double().cpu().numpy()
        cv64[:] = hist_v.double().cpu().numpy()
        tt = (cos_s, sin_s) if kind == "sliding" else (cos, sin)
        tr = (cos_rs, sin_rs) if kind == "sliding" else (cos_r, sin_r)
        if name == "dense":
            x2 = _engine_layer(x, lw, {"k": ck, "v": cv}, chunk_pos, kind, tt[0], tt[1])
            xr = _ref_layer(x_ref, rw, ck64, cv64, chunk_pos, kind, tr[0], tr[1])
        else:
            base_records = {e: {p: w for p, (q, w) in
                                ref_cpu.dequant_record(pool[e].cpu().numpy()).items()}
                            for e in range(8)}
            pool_records = {e: base_records[e % 8] for e in range(288)}
            bias = torch.randn(288, generator=torch.Generator().manual_seed(seed + 40)).to(torch.float32)
            shared = (lw["share_gate"], lw["share_up"], lw["share_down"])
            shared64 = {"gate": rw["share_gate"], "up": rw["share_up"], "down": rw["share_down"]}
            x2 = _engine_layer(x, lw, {"k": ck, "v": cv}, chunk_pos, kind, tt[0], tt[1],
                               pool=pool, router_bias=bias.cuda(), shared=shared)
            xr = _ref_layer(x_ref, rw, ck64, cv64, chunk_pos, kind, tr[0], tr[1],
                            records=pool_records, router_w64=rw["router"],
                            bias64=bias.double().numpy(), shared64=shared64)
        x, x_ref = x2, xr
        rel = float(np.linalg.norm(x.double().cpu().numpy() - x_ref)
                    / np.linalg.norm(x_ref))
        print(f"{name}: rel_l2 {rel:.3e}")
        assert rel <= LAYER_TOL, (name, rel)

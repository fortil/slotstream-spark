"""Fused 6-bit MoE prefill (plan v3.5 step 6, slice 2) against the fp64 exact-dequant oracle.

The batch is the production shape class: T tokens x top-8 pool slot ids with duplicates inside a
token, rows padded to BLOCK_M with sentinel tails through `moe_align`, the official SwiGLU clamp
as a compile-time limit, and the shared expert over resident 8-bit weights. Exact checks: the
SwiGLU formula against the official op sequence, row invariance bit-for-bit, and eager == HIPGraph
replay. Accuracy: rel_l2 <= [ops] fused_moe_rel_l2_max (1e-2; the floor is the four bf16 roundings,
about 2.3e-3) and the clamp control must exceed control_min_ratio x limit.
"""
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from slotstream_spark.kernels import affine_ref, gemv_affine, tuning  # noqa: E402
from slotstream_spark.kernels.fused_moe6_affine import (BLOCK_M, fused_moe6,  # noqa: E402
                                                        moe6_prefill_config, shared_expert,
                                                        swiglu_torch)
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order  # noqa: E402
from slotstream_spark.kernels.gemv_affine import AffineWeight  # noqa: E402
from slotstream_spark.kernels.moe_align import moe_align  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from slotstream_spark.model.families.quantize import quantize_affine_groups  # noqa: E402
from synth_step37 import make_pool  # noqa: E402

pytestmark = pytest.mark.cuda

OPS = tomllib.loads((Path(tuning.__file__).parents[1] / "config" / "numeric_contract.toml").read_text())["ops"]
LIMIT = OPS["fused_moe_rel_l2_max"]
CONTROL = OPS["control_min_ratio"] * LIMIT

H = STEP37.hidden_size
INT = STEP37.moe_intermediate
TOPK = STEP37.top_k
# eight picks over four slots: rank 0/4/7 repeat slot 3, so every token carries duplicates
PATTERN4 = (3, 3, 1, 0, 3, 2, 1, 3)


def _batch(t, s, seed, scale=1.0):
    """A routed batch: pool [s, record_words], x bf16 [t, H], slots [t, 8] with duplicates,
    positive weights [t, 8], plus the flat row arrays the kernel takes."""
    pool, keep = make_pool(s, seed=seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 100)
    x = (torch.randn(t, H, generator=g, device="cuda") * scale).to(torch.bfloat16)
    slots = torch.tensor([[(PATTERN4[i] + ti) % s for i in range(TOPK)] for ti in range(t)],
                         dtype=torch.int32)
    weights = torch.linspace(0.05, 0.20, TOPK).repeat(t, 1)
    row_token = torch.arange(t, dtype=torch.int32).repeat_interleave(TOPK)
    return (pool, keep, x, slots.to("cuda"), weights.to("cuda"),
            row_token.to("cuda"), slots.reshape(-1).to("cuda"), weights.reshape(-1).to("cuda"))


def _run_fused(pool, x, row_token, row_weight, expert_slots, limit, out_rows=None, h_buf=None):
    r = row_token.numel()
    if out_rows is None:
        out_rows = torch.empty(r, H, dtype=torch.float32, device="cuda")
    if h_buf is None:
        h_buf = torch.empty(r, INT, dtype=torch.bfloat16, device="cuda")
    fused_moe6(x, row_token, row_weight, expert_slots, pool, h_buf, out_rows, STEP37, limit=limit)
    return combine_rank_order(out_rows, x.shape[0], TOPK)


def _oracle(pool_keep, slots, weights, x, limit):
    """fp64 exact-dequant reference of the routed sum, rank order, inactive slots (-1) skipped."""
    cache: dict[int, dict] = {}

    def w64(slot, proj):
        entry = cache.setdefault(slot, {})
        if proj not in entry:
            q, sc, bi = pool_keep[slot][proj]
            entry[proj] = affine_ref.dequant(affine_ref.pack6(q), sc, bi, 6, STEP37.group_size).double()
        return entry[proj]

    out = torch.zeros(x.shape[0], H, dtype=torch.float64)
    xd = x.double().cpu()
    for ti in range(x.shape[0]):
        acc = torch.zeros(H, dtype=torch.float64)
        for k in range(TOPK):
            slot = int(slots[ti, k])
            if slot < 0:
                continue
            g = w64(slot, "gate") @ xd[ti]
            u = w64(slot, "up") @ xd[ti]
            silu = g / (1.0 + torch.exp(-g))
            if limit > 0.0:
                silu = silu.clamp(max=limit)
                u = u.clamp(min=-limit, max=limit)
            acc = acc + float(weights[ti, k]) * (w64(slot, "down") @ (silu * u))
        out[ti] = acc
    return out


def _rel(y, ref):
    return float(((y.double().cpu() - ref).norm() / ref.norm()))


def test_parity_with_duplicates_and_sentinel_tails():
    pool, keep, x, slots, weights, row_token, expert_slots, row_weight = _batch(3, 4, seed=5)
    y = _run_fused(pool, x, row_token, row_weight, expert_slots, limit=0.0)
    ref = _oracle(keep, slots, weights, x, limit=0.0)
    assert _rel(y, ref) <= LIMIT, _rel(y, ref)
    # row invariance bit-for-bit: a token inside the batch equals its own call. The single call
    # gets a one-row x view, so its row_token must name rows OF THAT VIEW (zeros).
    zero_tokens = torch.zeros(TOPK, dtype=torch.int32, device="cuda")
    for ti in range(3):
        single = _run_fused(pool, x[ti:ti + 1], zero_tokens,
                            row_weight[ti * TOPK:(ti + 1) * TOPK],
                            expert_slots[ti * TOPK:(ti + 1) * TOPK], limit=0.0)
        assert torch.equal(y[ti], single[0])
    assert torch.equal(y, _run_fused(pool, x, row_token, row_weight, expert_slots, limit=0.0))


def test_inactive_row_is_left_untouched():
    pool, keep, x, slots, weights, row_token, expert_slots, row_weight = _batch(2, 4, seed=6)
    expert_slots[3] = -1  # token 0, rank 3 is inactive: its out row keeps the caller's fill
    out_rows = torch.full((row_token.numel(), H), 7.0, dtype=torch.float32, device="cuda")
    y = _run_fused(pool, x, row_token, row_weight, expert_slots, limit=0.0, out_rows=out_rows)
    assert torch.equal(out_rows[3], torch.full((H,), 7.0, device="cuda"))
    # the oracle must see the edited flat ids, not the pre-edit [T, 8] tensor
    ref = _oracle(keep, expert_slots.view(2, TOPK), weights, x, limit=0.0)
    assert _rel(y, ref) <= LIMIT, _rel(y, ref)


def test_swiglu_limit_routed_is_official_and_load_bearing():
    pool, keep, x, slots, weights, row_token, expert_slots, row_weight = _batch(3, 4, seed=7, scale=100.0)
    y = _run_fused(pool, x, row_token, row_weight, expert_slots, limit=7.0)
    ref = _oracle(keep, slots, weights, x, limit=7.0)
    assert _rel(y, ref) <= LIMIT, _rel(y, ref)
    y_free = _run_fused(pool, x, row_token, row_weight, expert_slots, limit=0.0)
    assert _rel(y_free, ref) > CONTROL, _rel(y_free, ref)


def test_swiglu_torch_matches_the_official_op_sequence():
    g = torch.randn(64, 32) * 100.0
    u = torch.randn(64, 32) * 100.0
    want = (torch.sigmoid(g) * g).clamp(max=7.0) * u.clamp(min=-7.0, max=7.0)
    assert torch.equal(swiglu_torch(g, u, 7.0), want)
    want_free = torch.sigmoid(g) * g * u
    assert torch.equal(swiglu_torch(g, u, 0.0), want_free)


def test_shared_expert_8bit_with_clamp_16():
    g_cpu = torch.randn(INT, H) * 0.05
    u_cpu = torch.randn(INT, H) * 0.05
    d_cpu = torch.randn(H, INT) * 0.05

    def _w(w_cpu):
        # the canonical quantizer gives uint8 bytes; AffineWeight carries int32 words
        q, sc, bi = quantize_affine_groups(w_cpu.to("cuda"), 8, 64)
        qw = q.view(torch.int32)
        return (AffineWeight(qw, sc, bi, 8, 64, *w_cpu.shape),
                affine_ref.dequant(qw, sc, bi, 8, 64).double().cpu())

    wg, wg64 = _w(g_cpu)
    wu, wu64 = _w(u_cpu)
    wd, wd64 = _w(d_cpu)
    g = torch.Generator(device="cuda").manual_seed(31)
    x = (torch.randn(4, H, generator=g, device="cuda") * 100.0).to(torch.bfloat16)

    xd = x.double().cpu()
    g64 = xd @ wg64.t()          # [T, INT]
    u64 = xd @ wu64.t()
    silu = g64 / (1.0 + torch.exp(-g64))
    ref = (silu.clamp(max=16.0) * u64.clamp(min=-16.0, max=16.0)) @ wd64.t()   # [T, H]

    y = shared_expert(x, wg, wu, wd, limit=16.0)
    assert _rel(y, ref) <= LIMIT, _rel(y, ref)
    y_free = shared_expert(x, wg, wu, wd, limit=0.0)
    assert _rel(y_free, ref) > CONTROL, _rel(y_free, ref)


def test_eager_equals_graph_replay_bit_for_bit():
    pool, _, x, slots, weights, row_token, expert_slots, row_weight = _batch(3, 4, seed=11)
    r = row_token.numel()
    h_buf = torch.empty(r, INT, dtype=torch.bfloat16, device="cuda")
    out_rows = torch.empty(r, H, dtype=torch.float32, device="cuda")
    aligned = moe_align(expert_slots, pool.shape[0], BLOCK_M)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):  # compile before capture
            fused_moe6(x, row_token, row_weight, expert_slots, pool, h_buf, out_rows, STEP37,
                       limit=0.0, aligned=aligned)
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        fused_moe6(x, row_token, row_weight, expert_slots, pool, h_buf, out_rows, STEP37,
                   limit=0.0, aligned=aligned)

    h_eager = torch.empty_like(h_buf)
    out_eager = torch.empty_like(out_rows)
    fused_moe6(x, row_token, row_weight, expert_slots, pool, h_eager, out_eager, STEP37,
               limit=0.0, aligned=aligned)
    h_buf.fill_(float("nan"))  # the replay must rewrite both buffers, not leave stale bits
    out_rows.fill_(7.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_rows, out_eager)
    assert torch.equal(h_buf, h_eager)


def test_launches_fit_the_device_shared_memory():
    pool, _, x, slots, weights, row_token, expert_slots, row_weight = _batch(2, 4, seed=13)
    _run_fused(pool, x, row_token, row_weight, expert_slots, limit=0.0)
    cap = tuning.AMD_SMEM_LIMIT if tuning.device_key() == "gfx1151" else tuning.SMEM_LIMIT
    for name in ("fused_moe6_gate_up", "fused_moe6_down"):
        sh = gemv_affine.SHARED_BYTES.get(name)
        assert sh, name
        assert sh <= cap, (name, sh, cap)
    print("fused moe6 shared bytes", {n: gemv_affine.SHARED_BYTES.get(n)
                                      for n in ("fused_moe6_gate_up", "fused_moe6_down")})


def test_wrapper_validation():
    pool, _, x, slots, weights, row_token, expert_slots, row_weight = _batch(2, 4, seed=17)
    h = torch.empty(row_token.numel(), INT, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(row_token.numel(), H, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):  # cfg keys are exactly warps and stages
        fused_moe6(x, row_token, row_weight, expert_slots, pool, h, out, STEP37,
                   cfg={"num_warps": 4})
    with pytest.raises(ValueError):  # R must be T*top_k
        fused_moe6(x, row_token[:3], row_weight[:3], expert_slots[:3], pool, h[:3], out[:3], STEP37)
    with pytest.raises(ValueError):  # the pool row length is the spec record
        fused_moe6(x, row_token, row_weight, expert_slots, pool[:, :-1], h, out, STEP37)
    with pytest.raises(ValueError):
        fused_moe6(x, row_token, row_weight, expert_slots, pool, h, out, STEP37, limit=-1.0)
    with pytest.raises(ValueError):
        fused_moe6(x.float(), row_token, row_weight, expert_slots, pool, h, out, STEP37)
    cfg = moe6_prefill_config()
    assert set(cfg) == {"num_warps", "num_stages"}

"""Decode attention and the glue ops against the NumPy fp64 reference (plan v2 step 8).

Cache layout: [pos_max, 8, 128] bf16 contiguous, or the same content addressed as a 512-wide
ring (modular rows), which must equal the contiguous read of the same window. The position
values tag the cache rows (v row s carries the constant s), so the window check is a
known-answer: the kernel's output must be the exact softmax over the tagged rows the reference
selects. eager == HIPGraph replay bit-for-bit is asserted for the ring mode."""
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels import tuning  # noqa: E402
from slotstream_spark.kernels.attn_step37 import attn_decode  # noqa: E402
from slotstream_spark.kernels.gemv_affine import AffineWeight  # noqa: E402
from slotstream_spark.model.families import ref_cpu  # noqa: E402
from slotstream_spark.model.families import backend_ops  # noqa: E402

OPS = tomllib.loads((Path(tuning.__file__).parents[1] / "config" / "numeric_contract.toml").read_text())["ops"]
LIMIT = OPS["attn_oracle_rel_l2_max"]   # 5e-3; the floor is the bf16 cache/q readout
Hq, Hkv, D = 96, 8, 128


def _cache(pos_max, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(pos_max, Hkv, D, generator=g, device="cuda").to(torch.bfloat16)
    v = torch.randn(pos_max, Hkv, D, generator=g, device="cuda").to(torch.bfloat16)
    return k, v


def _ref_row(q64, k64, v64, gate64, visible_rows, n_rep):
    """fp64 reference of one decode row over explicit cache rows, gate included. The cache is
    [S, Hkv, D]: repeat each kv head n_rep times, then bring heads to axis 0 (HF grouping: q
    head h reads kv head h // n_rep)."""
    qh = q64.reshape(Hq, 1, D)
    kr = np.repeat(k64[visible_rows], n_rep, axis=1).transpose(1, 0, 2)      # [Hq, S, D]
    vr = np.repeat(v64[visible_rows], n_rep, axis=1).transpose(1, 0, 2)
    out = ref_cpu.attention(qh, kr, vr, mask=np.ones((1, 1, len(visible_rows))))
    return out.reshape(Hq, D) / (1.0 + np.exp(-gate64))[:, None]


def test_attn_decode_full_parity_vs_ref():
    pos_max = 600
    k, v = _cache(pos_max, seed=3)
    g = torch.Generator(device="cuda").manual_seed(4)
    q = torch.randn(Hq, D, generator=g, device="cuda").to(torch.bfloat16)
    gate = torch.randn(Hq, generator=g, device="cuda").to(torch.float32)
    out = torch.empty(Hq, D, dtype=torch.float32, device="cuda")
    pos = 599
    attn_decode(q, k, v, gate, out, start=0, visible=pos + 1)
    ref = _ref_row(q.double().cpu().numpy(), k.double().cpu().numpy(), v.double().cpu().numpy(),
                   gate.double().cpu().numpy(), np.arange(pos + 1), n_rep=Hq // Hkv)
    rel = float(np.linalg.norm(out.double().cpu().numpy() - ref) / np.linalg.norm(ref))
    assert rel <= LIMIT, rel


def test_attn_decode_sliding_window_is_the_last_512_rows():
    pos_max = 512
    k, v = _cache(pos_max, seed=5)
    g = torch.Generator(device="cuda").manual_seed(5)
    q = torch.randn(Hq, D, generator=g, device="cuda").to(torch.bfloat16)
    gate = torch.zeros(Hq, device="cuda")
    out_ring = torch.empty(Hq, D, dtype=torch.float32, device="cuda")
    pos = 699  # absolute position; the ring cache holds absolute rows pos % 512
    attn_decode(q, k, v, gate, out_ring, start=pos - 511, visible=512, window=512)
    # a contiguous cache holding the SAME 512 absolute rows in order must give identical bits:
    # row (start + s) % 512 of the ring equals row s of the linear layout
    k_lin = k[(torch.arange(pos - 511, pos + 1, device="cuda") % 512)].contiguous()
    v_lin = v[(torch.arange(pos - 511, pos + 1, device="cuda") % 512)].contiguous()
    out_lin = torch.empty_like(out_ring)
    attn_decode(q, k_lin, v_lin, gate, out_lin, start=0, visible=512)
    assert torch.equal(out_ring, out_lin)          # the ring reads the same rows bit for bit
    ref = _ref_row(q.double().cpu().numpy(), k_lin.double().cpu().numpy(),
                   v_lin.double().cpu().numpy(), gate.double().cpu().numpy(),
                   np.arange(512), n_rep=Hq // Hkv)
    rel = float(np.linalg.norm(out_ring.double().cpu().numpy() - ref) / np.linalg.norm(ref))
    assert rel <= LIMIT, rel


def test_attn_decode_early_positions_and_bit_invariance():
    k, v = _cache(64, seed=7)
    g = torch.Generator(device="cuda").manual_seed(8)
    q = torch.randn(Hq, D, generator=g, device="cuda").to(torch.bfloat16)
    gate = torch.randn(Hq, generator=g, device="cuda").to(torch.float32)
    out = torch.empty(Hq, D, dtype=torch.float32, device="cuda")
    for pos in (0, 1, 17, 63):
        attn_decode(q, k, v, gate, out, start=0, visible=pos + 1)
        ref = _ref_row(q.double().cpu().numpy(), k.double().cpu().numpy(), v.double().cpu().numpy(),
                       gate.double().cpu().numpy(), np.arange(pos + 1), n_rep=Hq // Hkv)
        rel = float(np.linalg.norm(out.double().cpu().numpy() - ref) / np.linalg.norm(ref))
        assert rel <= LIMIT, (pos, rel)
    out2 = torch.empty_like(out)
    attn_decode(q, k, v, gate, out, start=0, visible=18)
    attn_decode(q, k, v, gate, out2, start=0, visible=18)
    assert torch.equal(out, out2)  # a second identical call is bit-identical


def test_attn_decode_ring_replays_bit_for_bit_under_hipgraph():
    g = torch.Generator(device="cuda").manual_seed(9)
    k = torch.randn(512, Hkv, D, generator=g, device="cuda").to(torch.bfloat16)
    v = torch.randn(512, Hkv, D, generator=g, device="cuda").to(torch.bfloat16)
    q = torch.randn(Hq, D, generator=g, device="cuda").to(torch.bfloat16)
    gate = torch.randn(Hq, generator=g, device="cuda").to(torch.float32)
    out = torch.empty(Hq, D, dtype=torch.float32, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        attn_decode(q, k, v, gate, out, start=0, visible=512, window=512)
        attn_decode(q, k, v, gate, out, start=0, visible=512, window=512)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        attn_decode(q, k, v, gate, out, start=0, visible=512, window=512)
    eager = torch.empty_like(out)
    attn_decode(q, k, v, gate, eager, start=0, visible=512, window=512)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_glue_ops_official_conventions():
    g = torch.Generator().manual_seed(11)
    x = (torch.randn(4, 64, generator=g)).to(torch.bfloat16)
    w = (torch.randn(64, generator=g)).to(torch.bfloat16)
    xd, wd = x.double().numpy(), w.double().numpy()
    want = xd * (wd + 1.0) / np.sqrt((xd * xd).mean(-1, keepdims=True) + 1e-5)
    got = backend_ops.rms_norm(x, w)
    assert float(np.abs(got.double().numpy() - want).max() / np.abs(want).max()) < 0.02
    gate = (torch.randn(8, generator=g) * 10.0).to(torch.bfloat16)
    up = (torch.randn(8, generator=g) * 10.0).to(torch.bfloat16)
    gd, ud = gate.double().numpy(), up.double().numpy()
    want_h = np.minimum(gd / (1 + np.exp(-gd)), 7.0) * np.clip(ud, -7.0, 7.0)
    got_h = backend_ops.silu_clamp(gate, up, 7.0)
    assert float(np.abs(got_h.float().double().numpy() - want_h).max()
                 / np.abs(want_h).max()) < 0.02
    cos, sin = backend_ops.rope_tables(64, 5_000_000.0, 4, llama3=(2.0, 131_072.0, 1.0, 32.0),
                                       device="cpu")
    rcos, rsin = ref_cpu.rope_tables(np.arange(4), ref_cpu.rope_inv_freq(64, 5_000_000.0,
                                                                        llama3=(2.0, 131_072.0, 1.0, 32.0)))
    assert float(np.abs(cos.cpu().numpy() - rcos).max()) < 1e-6
    assert float(np.abs(sin.cpu().numpy() - rsin).max()) < 1e-6
    q = torch.randn(4, 128, generator=g).to(torch.bfloat16)
    k = torch.randn(2, 128, generator=g).to(torch.bfloat16)
    qq, kk = backend_ops.rope_apply(q, k, cos[1:2], sin[1:2])
    want_q = ref_cpu.apply_rope(q.double().numpy(), rcos[1:2], rsin[1:2])
    want_k = ref_cpu.apply_rope(k.double().numpy(), rcos[1:2], rsin[1:2])
    assert float(np.abs(qq.double().numpy() - want_q).max() / np.abs(want_q).max()) < 0.02
    assert float(np.abs(kk.double().numpy() - want_k).max() / np.abs(want_k).max()) < 0.02


@pytest.mark.cuda
def test_router_top8_matches_ref_semantics():
    g = torch.Generator().manual_seed(13)
    qw = torch.randint(-2**31, 2**31 - 1, (288, 1024), generator=g, dtype=torch.int64).to(torch.int32)
    # with real-scale gate weights the logits reach +/-16 and the sigmoid saturates: every such
    # expert ties at p == 1.0 in fp32 and top-k order between ties is scan order, not value
    # order. These small scales keep the logits inside the sigmoid's sensitive range so the
    # fp32 engine and the fp64 reference cannot disagree about the top-8 SET boundary.
    s = (torch.randn(288, 64, generator=g) * 2.5e-4).to(torch.bfloat16)
    b = (torch.randn(288, 64, generator=g) * 1e-3).to(torch.bfloat16)
    bias = (torch.randn(288, generator=g) * 1.0).to(torch.float32)
    x = torch.randn(1, 4096, generator=torch.Generator().manual_seed(14)).to(torch.bfloat16)
    w = AffineWeight(qw.cuda(), s.cuda(), b.cuda(), 8, 64, 288, 4096)
    idx, wt = backend_ops.router_top8(x.cuda(), w, bias.cuda())
    gate64 = ref_cpu.dequant_affine8(qw.numpy(), s.double().numpy(), b.double().numpy())
    logits = gate64 @ x[0].double().numpy() + bias.double().numpy()
    p = 1.0 / (1.0 + np.exp(-logits))
    p = p / p.sum()
    want_idx = np.argsort(-p, kind="stable")[:8]
    want_w = p[want_idx]
    want_w = want_w / want_w.sum() * 3.0
    assert set(idx.cpu().tolist()) == set(want_idx.tolist())
    order = np.argsort(idx.cpu().numpy())
    assert np.allclose(wt.cpu().numpy()[order], want_w[np.argsort(want_idx)], atol=1e-6)
    assert abs(float(wt.sum()) - 3.0) < 1e-5

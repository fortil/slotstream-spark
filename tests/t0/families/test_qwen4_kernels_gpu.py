"""Host-window GPU parity battery for the Qwen4 kernels.

This module runs ONLY in the host window, through tools/amd/run.sh and per
tools/amd/Q7-WINDOW.md; on the Mac it is collected and skipped for lack of torch.
Every kernel is compared with its numpy twin (running in the container) and with
the fp64 formulas of `qwen4_ref_ops` at Qwen4 shapes, under the tolerances of the
numeric contract. GPU work outside this battery belongs to the Q7 tool.
"""
import os
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.kernels import gemv_affine, gemm_affine  # noqa: E402
from slotstream_spark.kernels import ple_rows6, qsa_tile, tuning  # noqa: E402
from slotstream_spark.kernels import qwen4_ops, vendored  # noqa: E402
from slotstream_spark.kernels.fused_moe6_affine import BLOCK_M  # noqa: E402
from slotstream_spark.kernels.moe_align import moe_align  # noqa: E402
from slotstream_spark.kernels import qwen4_twin as twin  # noqa: E402
from slotstream_spark.kernels import qwen4_twin_ops as tops  # noqa: E402
from slotstream_spark.model.families import QWEN4, qwen4_loader  # noqa: E402
from slotstream_spark.model.families import qwen4_artifact as qa  # noqa: E402
from slotstream_spark.model.families import qwen4_ref_ops as ref  # noqa: E402
from synth_qwen4 import bf16_bits, encode_rows_np, quantize_groups_np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OPS = tomllib.loads((ROOT / "slotstream_spark" / "config" / "numeric_contract.toml").read_text())["ops"]
REL_L2_MAX = OPS["rel_l2_max"]
HC_REL = OPS["hc_rel_l2_max"]
FUSED_REL = OPS["fused_moe_rel_l2_max"]
DECODE_REL = 1e-6

DEV = torch.device("cuda")
AFFINE_CLASSES = ((256, 8192), (8192, 256), (8192, 2048), (4096, 2048), (2048, 4096),
                  (512, 2048), (2048, 2048), (2048, 512), (248320, 2048))
BF16_CLASSES = ((640, 2048), (32, 2048), (256, 2048), (1, 2048), (4, 8192))


def _rng(*parts):
    return np.random.default_rng(zlib.crc32(repr(parts).encode()) & 0x7FFFFFFF)


def _dev(a, dtype=None):
    t = torch.from_numpy(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    return t.to(DEV)


def _rel2np(got, want):
    return twin.rel_l2(got.detach().cpu().float().numpy(), np.asarray(want))


def _bits_np(t):
    """bf16 torch tensor -> uint16 numpy bits."""
    return t.detach().cpu().view(torch.uint16).numpy()


def _f32_np(t):
    return t.detach().float().cpu().numpy()


@pytest.fixture(scope="module", autouse=True)
def _neighbor_guard():
    """Neighbor-guard preflight before any GPU test: the packer's MemoryGuard with a
    16 GiB MemAvailable budget (the bench floor of the neighbor guard)."""
    from slotstream_spark.model.families.pack_qwen4 import MemoryGuard
    MemoryGuard("/proc/meminfo", floor=0, budget=16 * 2 ** 30).preflight()
    yield


def _affine_weight(shape, seed):
    """8-bit g64 AffineWeight of one class, plus the numpy parts the twins read."""
    n, k = shape
    rng = _rng("w8", n, k, seed)
    q_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
    s = bf16_bits(rng.standard_normal((n, k // 64)).astype(np.float32) * 0.02 + 0.02)
    b = bf16_bits(rng.standard_normal((n, k // 64)).astype(np.float32) * 0.02)
    w = gemv_affine.AffineWeight(q=_dev(qa.pack_codes(q_u8, 8)), s=_dev(s).view(torch.bfloat16),
                                 b=_dev(b).view(torch.bfloat16), bits=8, gs=64, n=n, k=k)
    return w, (q_u8, s, b)


def _dequant_ref_fp64(tq, ts, tb, x_dev, slice_rows=2048):
    """fp64 [R, N] reference in row slices (the lm_head class does not fit whole)."""
    parts = []
    n = tq.shape[0]
    for r0 in range(0, n, slice_rows):
        sl = slice(r0, min(r0 + slice_rows, n))
        wd = affine_ref.dequant(tq[sl], ts[sl], tb[sl], 8, 64)
        parts.append(affine_ref.gemv_ref64(x_dev, wd))
    return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


# --- dense GEMVs and the GEMM ---------------------------------------------------------
@pytest.mark.parametrize("shape", AFFINE_CLASSES)
def test_gemv8_qwen4_classes(shape):
    n, k = shape
    cfg = tuning.config_for(n, k, 8, 64)
    w, (q_u8, s, b) = _affine_weight(shape, 0)
    x = _rng("x8", n, k).standard_normal((3, k)).astype(np.float32)
    x_dev = _dev(x)
    got = gemv_affine.gemv(x_dev, w)
    want = _dequant_ref_fp64(w.q, w.s, w.b, x_dev)
    assert _rel2np(got, _f32_np(want)) <= DECODE_REL
    for i in range(3):
        assert torch.equal(gemv_affine.gemv(x_dev[i:i + 1], w), got[i:i + 1])
    rows = min(n, 256)
    tgot = twin.gemv8(x, qa.pack_codes(q_u8[:rows], 8), s[:rows], b[:rows], group_size=64,
                      block_k=cfg["block_k"], split_k=cfg["split_k"])
    assert _rel2np(got[:, :rows], tgot) <= DECODE_REL


@pytest.mark.parametrize("shape", BF16_CLASSES)
def test_gemv_dense_qwen4_classes(shape):
    n, k = shape
    cfg = tuning.config_for(n, k, 16, 0)
    rng = _rng("wd", n, k)
    w_bits = bf16_bits(rng.standard_normal((n, k)).astype(np.float32) * 0.05)
    w = gemv_affine.DenseWeight(_dev(w_bits).view(torch.bfloat16))
    x = _rng("xd", n, k).standard_normal((3, k)).astype(np.float32)
    x_dev = _dev(x)
    got = gemv_affine.gemv(x_dev, w)
    assert _rel2np(got, _f32_np(affine_ref.gemv_ref64(x_dev, w.w))) <= DECODE_REL
    for i in range(3):
        assert torch.equal(gemv_affine.gemv(x_dev[i:i + 1], w), got[i:i + 1])
    tgot = twin.gemv_dense(x, w_bits, block_k=cfg["block_k"], split_k=cfg["split_k"])
    assert _rel2np(got, tgot) <= DECODE_REL


@pytest.mark.parametrize("shape,kind", [(s, "affine") for s in AFFINE_CLASSES]
                        + [(s, "bf16") for s in BF16_CLASSES])
def test_gemm_qwen4_classes(shape, kind):
    n, k = shape
    rng = _rng("gm", n, k, kind)
    x_bits = bf16_bits(rng.standard_normal((300, k)).astype(np.float32) * 0.5)
    x_dev = _dev(x_bits).view(torch.bfloat16)
    if kind == "affine":
        w, (q_u8, s, b) = _affine_weight(shape, 1)
        got = gemm_affine.gemm(x_dev, w)
        parts = []
        for r0 in range(0, n, 2048):
            sl = slice(r0, min(r0 + 2048, n))
            wd = affine_ref.dequant(w.q[sl], w.s[sl], w.b[sl], 8, 64)
            parts.append(affine_ref.gemv_ref64(x_dev, wd))
        want = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
    else:
        w_bits = bf16_bits(rng.standard_normal((n, k)).astype(np.float32) * 0.05)
        w = gemv_affine.DenseWeight(_dev(w_bits).view(torch.bfloat16))
        got = gemm_affine.gemm(x_dev, w)
        want = affine_ref.gemv_ref64(x_dev, w.w)
    assert _rel2np(got, _f32_np(want)) <= FUSED_REL
    assert torch.equal(gemm_affine.gemm(x_dev[:8], w), got[:8])
    if kind == "affine":
        cfg = tuning.gemm_config_for(n, k, 8)
        rows = min(n, 256)
        tgot = twin.gemv8(twin.bf16_to_f32(x_bits[:3]), qa.pack_codes(q_u8[:rows], 8),
                          s[:rows], b[:rows], group_size=64, block_k=cfg["block_k"], split_k=1)
        assert _rel2np(got[:3, :rows], tgot) <= 5e-3


def test_linear_sends_8bit_to_gemm_in_prefill():
    w, _ = _affine_weight((512, 2048), 2)
    x = torch.randn(2, 2048, dtype=torch.bfloat16, device=DEV)
    calls = gemm_affine.STATS["calls"]
    qwen4_ops.linear(x, w, prefill=True)
    assert gemm_affine.STATS["calls"] == calls + 1
    qwen4_ops.linear(x, w, prefill=False)
    assert gemm_affine.STATS["calls"] == calls + 1


# --- the routed experts -----------------------------------------------------------------
def _pool_and_parts(records=12, seed=5):
    parts_all, words = [], []
    for rid in range(records):
        parts = {}
        for pi, (proj, (rows, k)) in enumerate(qa.record_shapes(QWEN4).items()):
            rng = np.random.default_rng(seed * 1000 + rid * 10 + pi)
            w = rng.standard_normal((rows, k)).astype(np.float32) * 0.02
            q, s, b = quantize_groups_np(w, 6, 64)
            parts[proj] = (q, s, b)
        parts_all.append(parts)
        words.append(qa.encode_record(QWEN4, parts).view("<i4"))
    return np.stack(words), parts_all


def _f64_expert(parts, proj):
    q, s, b = parts[proj]
    return ref.affine_values(q, s, b, 64)


def test_routed_decode_qwen4():
    pool_np, parts_all = _pool_and_parts()
    pool = _dev(pool_np)
    slots = np.array([3, 3, 1, 0, 7, 2, 11, 3], dtype=np.int32)
    rng = np.random.default_rng(6)
    x = rng.standard_normal(QWEN4.hidden_size).astype(np.float32)
    w = np.abs(rng.standard_normal(len(slots)).astype(np.float32))
    w = (w / w.sum()).astype(np.float32)
    got = qwen4_ops.routed_decode(pool.data_ptr(), _dev(slots), _dev(w), _dev(x), QWEN4)
    x64 = x.astype(np.float64)
    acc = np.zeros_like(x64)
    for i, s in enumerate(slots):
        p = parts_all[int(s)]
        g = x64 @ _f64_expert(p, "gate").T
        u = x64 @ _f64_expert(p, "up").T
        acc = acc + w[i] * ((ref.silu(g) * u) @ _f64_expert(p, "down").T)
    assert _rel2np(got, acc) <= DECODE_REL
    assert _rel2np(got, twin.moe6_decode(pool_np, slots, w, x, QWEN4)) <= DECODE_REL
    perm = list(range(len(pool_np)))[::-1]
    pool2 = _dev(pool_np[perm])
    slots2 = np.array([perm.index(int(s)) for s in slots], dtype=np.int32)
    got2 = qwen4_ops.routed_decode(pool2.data_ptr(), _dev(slots2), _dev(w), _dev(x), QWEN4)
    assert torch.equal(got, got2)


@pytest.mark.parametrize("t", (64, 300))
def test_routed_prefill_qwen4(t):
    pool_np, parts_all = _pool_and_parts()
    pool = _dev(pool_np)
    rng = np.random.default_rng(100 + t)
    x_bits = bf16_bits(rng.standard_normal((t, QWEN4.hidden_size)).astype(np.float32) * 0.5)
    x_dev = _dev(x_bits).view(torch.bfloat16)
    slots = rng.integers(0, 12, size=(t, QWEN4.top_k)).astype(np.int32)
    slots[t // 2, 0] = -1                                   # one inactive row
    weights = np.abs(rng.standard_normal((t, QWEN4.top_k)).astype(np.float32)) + 0.05
    weights /= weights.sum(axis=1, keepdims=True)
    slots_dev, weights_dev = _dev(slots), _dev(weights)
    got = qwen4_ops.routed_prefill(x_dev, slots_dev, weights_dev, pool, QWEN4)
    x64 = twin.bf16_to_f32(x_bits).astype(np.float64)
    ref_rows = np.zeros((t, QWEN4.hidden_size), dtype=np.float64)
    for i in range(t):
        for j in range(QWEN4.top_k):
            s = int(slots[i, j])
            if s < 0:
                continue
            p = parts_all[s]
            g = x64[i] @ _f64_expert(p, "gate").T
            u = x64[i] @ _f64_expert(p, "up").T
            ref_rows[i] += weights[i, j] * ((ref.silu(g) * u) @ _f64_expert(p, "down").T)
    assert _rel2np(got, ref_rows) <= FUSED_REL
    if t == 300:
        got_small = qwen4_ops.routed_prefill(x_dev[:64], slots_dev[:64], weights_dev[:64], pool, QWEN4)
        assert torch.equal(got_small, got[:64])
    # a HIPGraph replay of the same call equals eager
    aligned = moe_align(slots_dev.reshape(-1), pool.shape[0], BLOCK_M)   # outside the capture
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        out_warm = qwen4_ops.routed_prefill(x_dev, slots_dev, weights_dev, pool, QWEN4, aligned=aligned)
    torch.cuda.current_stream().wait_stream(warm_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = qwen4_ops.routed_prefill(x_dev, slots_dev, weights_dev, pool, QWEN4, aligned=aligned)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_warm)


# --- the PLE row gather -------------------------------------------------------------------
def _synth_table(rows=4096, seed=7):
    rng = np.random.default_rng(seed)
    rows_bits = bf16_bits(rng.standard_normal((rows, QWEN4.ngram_row_values)).astype(np.float32) * 0.02)
    rows_u8 = encode_rows_np(rows_bits, QWEN4)
    return np.ascontiguousarray(rows_u8).view("<i4")


def test_ple_rows6_synthetic():
    table = _synth_table()
    rng = np.random.default_rng(8)
    ids = np.array([0, 1, 4095] + list(rng.choice(4096, size=64, replace=False)), dtype=np.int64)
    got = ple_rows6.ple_rows6(_dev(table), _dev(ids), QWEN4)
    assert np.array_equal(_bits_np(got), twin.ple_rows6(table, ids, QWEN4))


def test_ple_rows6_real_artifact():
    directory = os.environ.get("SLOTSTREAM_QWEN4_ARTIFACT")
    if not directory:
        pytest.skip("SLOTSTREAM_QWEN4_ARTIFACT is not set")
    loader = qwen4_loader.Qwen4Loader(directory)
    per_shard = QWEN4.ngram_rows_per_shard
    ids = []
    for shard in range(QWEN4.ngram_parts):
        ids += [shard * per_shard, (shard + 1) * per_shard - 1]
    rng = np.random.default_rng(9)
    ids += list(rng.choice(QWEN4.ngram_rows, size=256, replace=False))
    ids = np.array(sorted(set(int(i) for i in ids)), dtype=np.int64)
    table = np.ascontiguousarray(loader.ngram_rows(ids.tolist())).view("<i4")
    local_ids = np.arange(len(ids), dtype=np.int64)   # the partial table holds exactly these rows
    got = ple_rows6.ple_rows6(_dev(table), _dev(local_ids), QWEN4)
    assert np.array_equal(_bits_np(got), twin.ple_rows6(table, local_ids, QWEN4))


def test_ple_rows6_int64_addressing():
    if os.environ.get("SLOTSTREAM_Q4_BIG_TABLE") != "1":
        pytest.skip("SLOTSTREAM_Q4_BIG_TABLE is not set")
    rows = 82_595_526
    table = torch.zeros(rows, 26, dtype=torch.int32, device=DEV)
    last = _synth_table(64, 10)[-1:]
    table[-1:] = _dev(last)
    ids = torch.tensor([rows - 1], dtype=torch.int64, device=DEV)
    got = ple_rows6.ple_rows6(table, ids, QWEN4)
    assert np.array_equal(_bits_np(got), twin.ple_rows6(last, np.array([0]), QWEN4))
    del table
    torch.cuda.empty_cache()


# --- norms, hyper-connections, router, shared expert ----------------------------------------
@pytest.mark.parametrize("d,group", ((8192, 2048), (256, None), (128, None), (8192, 2048)))
def test_norms_qwen4_classes(d, group):
    rng = _rng("gpu-norm", d)
    x_bits = bf16_bits(rng.standard_normal((4, d)).astype(np.float32) * 0.5)
    w_bits = bf16_bits((rng.standard_normal(d) * 0.05).astype(np.float32))
    x_dev = _dev(x_bits).view(torch.bfloat16)
    w_dev = _dev(w_bits).view(torch.bfloat16)
    got = qwen4_ops.rms_norm(x_dev, w_dev, 1e-6, group=group, out_dtype=torch.float32)
    assert _rel2np(got, tops.rms_norm(x_bits, w_bits, 1e-6, group=group)) <= DECODE_REL
    want64 = ref.rms_norm(twin.bf16_to_f32(x_bits).astype(np.float64), ref.fold_norm(w_bits),
                          1e-6, group=group)
    assert _rel2np(got, want64) <= DECODE_REL
    gate_bits = bf16_bits(rng.standard_normal((4, 128)).astype(np.float32))
    ggot = qwen4_ops.rms_norm_gated(_dev(gate_bits).view(torch.bfloat16), w_dev[:128],
                                    _dev(gate_bits).view(torch.bfloat16), 1e-6)
    twin_g = twin.bf16_to_f32(tops.rms_norm_gated(gate_bits, w_bits[:128], gate_bits, 1e-6))
    assert _rel2np(ggot, twin_g) <= REL_L2_MAX


def test_hc_mix_raw_norm_qwen4():
    rng = _rng("hc-mix")
    hyp_bits = bf16_bits(rng.standard_normal((3, 8192)).astype(np.float32) * 0.3)
    w_bits = bf16_bits((rng.standard_normal(8192) * 0.05).astype(np.float32))
    down_bits = bf16_bits(rng.standard_normal((256, 8192)).astype(np.float32) * 0.05)
    up_bits = bf16_bits(rng.standard_normal((8192, 256)).astype(np.float32) * 0.05)
    hyp = _dev(hyp_bits).view(torch.bfloat16)
    w_dev = _dev(w_bits).view(torch.bfloat16)
    down = gemv_affine.DenseWeight(_dev(down_bits).view(torch.bfloat16))
    up = gemv_affine.DenseWeight(_dev(up_bits).view(torch.bfloat16))
    mixed, inj, hn = qwen4_ops.hc_mix(hyp, w_dev, down, up, spec=QWEN4)
    want, _ = ref.hc_mix(twin.bf16_to_f32(hyp_bits).astype(np.float64), ref.fold_norm(w_bits),
                         twin.bf16_to_f32(down_bits).astype(np.float64),
                         twin.bf16_to_f32(up_bits).astype(np.float64), QWEN4.hc_count, 1e-6)
    assert _rel2np(mixed, want) <= HC_REL
    mixed_ctrl, _, _ = vendored.hc_mix(hyp, w_dev, down, up, hc_count=QWEN4.hc_count,
                                       eps=1e-6, raw_norm=False)
    assert _rel2np(mixed_ctrl, want) > 0.05


def test_hc_residual_norm_raw_norm_qwen4():
    rng = _rng("hc-res")
    hyp_bits = bf16_bits(rng.standard_normal((3, 8192)).astype(np.float32) * 0.3)
    out_bits = bf16_bits(rng.standard_normal((3, 2048)).astype(np.float32) * 0.3)
    inj = rng.standard_normal((3, 4)).astype(np.float32)
    w_bits = bf16_bits((rng.standard_normal(8192) * 0.05).astype(np.float32))
    new_hyp, hn = qwen4_ops.hc_residual_norm(_dev(hyp_bits).view(torch.bfloat16),
                                             _dev(out_bits).view(torch.bfloat16),
                                             _dev(inj), _dev(w_bits).view(torch.bfloat16), spec=QWEN4)
    hyp64 = twin.bf16_to_f32(hyp_bits).astype(np.float64)
    weights = 2.0 * ref.sigmoid(inj.astype(np.float64) / QWEN4.hc_count)
    injected = ref.hc_inject(hyp64, twin.bf16_to_f32(out_bits).astype(np.float64), weights)
    want_hn = ref.rms_norm(injected, ref.fold_norm(w_bits), 1e-6, group=QWEN4.hidden_size)
    assert _rel2np(hn, want_hn) <= HC_REL
    assert _rel2np(new_hyp, injected) <= HC_REL


def test_route_qwen4():
    rng = _rng("gpu-route")
    logits = rng.uniform(-1.0, 0.9, size=(16, 256)).astype(np.float32)
    top = 3.0 - 0.15 * np.arange(8, dtype=np.float32) \
        + rng.uniform(0.0, 0.02, size=(16, 8)).astype(np.float32)
    logits[:, :8] = top
    logits[:, 8] = np.float32(1.0)
    ids, w = qwen4_ops.route(_dev(logits), 8)
    tids, _ = tops.route(logits, 8)
    assert ids.cpu().numpy().tolist() == tids.tolist()
    l64 = twin.bf16_to_f32(twin.to_bf16_bits(logits)).astype(np.float64)
    w_np = w.detach().cpu().numpy()
    for r in range(16):
        _, want_w = ref.router_topk(l64[r], 8)
        rel = np.abs(w_np[r].astype(np.float64) - want_w) / want_w
        assert rel.max() <= DECODE_REL


def test_shared_expert_qwen4():
    wg, _ = _affine_weight((512, 2048), 3)
    wu, _ = _affine_weight((512, 2048), 4)
    wd, _ = _affine_weight((2048, 512), 5)
    rng = _rng("shared")
    sg_bits = bf16_bits(rng.standard_normal((1, 2048)).astype(np.float32) * 0.05)
    wsg = gemv_affine.DenseWeight(_dev(sg_bits).view(torch.bfloat16))
    x_bits = bf16_bits(rng.standard_normal((4, 2048)).astype(np.float32) * 0.5)
    x_dev = _dev(x_bits).view(torch.bfloat16)
    got = qwen4_ops.shared_expert(x_dev, wg, wu, wd, wsg, prefill=True)
    x64 = twin.bf16_to_f32(x_bits).astype(np.float64)

    def _deq(w):
        return affine_ref.dequant(w.q.cpu(), w.s.cpu(), w.b.cpu(), 8, 64).numpy().astype(np.float64)

    g = x64 @ _deq(wg).T
    u = x64 @ _deq(wu).T
    h = ref.silu(g) * u
    gate = ref.sigmoid(x64 @ twin.bf16_to_f32(sg_bits).astype(np.float64).T)
    y = (h @ _deq(wd).T) * gate
    assert _rel2np(got, y) <= FUSED_REL
    assert _rel2np(got, h @ _deq(wd).T) > FUSED_REL


def test_ple_embedding_qwen4():
    table = _synth_table(64, 11)
    rng = _rng("ple-emb")
    ids = rng.integers(0, 64, size=(4, QWEN4.ngram_heads)).astype(np.int64)
    got = qwen4_ops.ple_embedding(_dev(table), _dev(ids), QWEN4)
    want = twin.ple_rows6(table, ids.reshape(-1), QWEN4).reshape(4, -1)
    assert np.array_equal(_bits_np(got), want)
    assert tuple(got.shape) == (4, QWEN4.ngram_heads * 128)


# --- the QSA tile ------------------------------------------------------------------------------
def _qsa_inputs(rows, pages=64, seed=500):
    """bf16 QSA inputs on a `pages`-page cache: per-row selections from `select_tokens`
    at positions near the end, packed [rows, 2052] with the trailing count column."""
    rng = np.random.default_rng(seed + rows)
    kv_bits = bf16_bits(rng.standard_normal((pages, 64, 2, 512)).astype(np.float32) * 0.3)
    kv = _dev(kv_bits).view(torch.bfloat16)
    k_cache = kv[..., :256].contiguous()
    v_cache = kv[..., 256:].contiguous()
    if rows > 3:
        positions = [pages * 64 - rows + i for i in range(rows)]
    else:
        positions = list((4093, 4094, 4095)[:rows])
    q_bits = bf16_bits(rng.standard_normal((rows, 16, 256)).astype(np.float32) * 0.3)
    gate_bits = bf16_bits(rng.standard_normal((rows, 16, 256)).astype(np.float32) * 0.3)
    logical = np.full((rows, 2052), -1, dtype=np.int32)
    for i, p in enumerate(positions):
        gs = np.random.default_rng(900 + i).standard_normal((p + 1) // 4)
        sel = ref.select_tokens(p, gs, 4, 2048)
        logical[i, :len(sel)] = sel
        logical[i, 2051] = len(sel)
    return k_cache, v_cache, q_bits, gate_bits, logical, positions


def _sparse64_row(q_row, k64, v64, tokens):
    """fp64 sparse attention of one query row: q [16, 256], k/v [S, 2, 256] (position first) -> [16, 256]."""
    out = np.empty((16, 256), dtype=np.float64)
    sel = np.asarray(tokens, dtype=np.int64)
    for h in range(2):
        heads = slice(h * 8, (h + 1) * 8)
        sc = (q_row[heads] @ k64[sel, h].T) * (256 ** -0.5)
        p = np.exp(sc - sc.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[heads] = p @ v64[sel, h]
    return out


def test_qsa_tile_both_block_m():
    k_cache, v_cache, q_bits, gate_bits, logical, positions = _qsa_inputs(300)
    block_table = torch.arange(64, dtype=torch.int32, device=DEV)[None]
    token_to_req = torch.zeros(300, dtype=torch.int32, device=DEV)
    q_dev = _dev(q_bits).view(torch.bfloat16)
    gate_dev = _dev(gate_bits).view(torch.bfloat16)
    logical_dev = _dev(logical)
    qsa_tile.SHARED.clear()
    outs = {}
    for bm in (8, 16):
        outs[bm] = qsa_tile.qsa_attention(q_dev, k_cache, v_cache, logical_dev, block_table,
                                          token_to_req, True, output_gate=gate_dev, block_m=bm)
        again = qsa_tile.qsa_attention(q_dev, k_cache, v_cache, logical_dev, block_table,
                                       token_to_req, True, output_gate=gate_dev, block_m=bm)
        assert torch.equal(outs[bm], again)
        recorded = [v for key, v in qsa_tile.SHARED.items() if key[0] == bm]
        assert recorded, f"no shared-memory record for BLOCK_M {bm}"
        assert max(recorded) <= tuning.AMD_SMEM_LIMIT
    vendored_out = vendored._ops()["qsa"].qsa_sparse_paged_attention(
        q_dev, k_cache, v_cache, logical_dev, block_table, token_to_req, True, output_gate=gate_dev)
    assert torch.equal(outs[8], vendored_out)
    bits8, bits16 = _bits_np(outs[8]), _bits_np(outs[16])
    rel816 = twin.rel_l2(twin.bf16_to_f32(bits8).astype(np.float64),
                         twin.bf16_to_f32(bits16).astype(np.float64))
    print(f"qsa tile M8 vs M16 relative L2: {rel816:.6f}")
    k64 = twin.bf16_to_f32(_bits_np(k_cache).reshape(4096, 2, 256)).astype(np.float64)
    v64 = twin.bf16_to_f32(_bits_np(v_cache).reshape(4096, 2, 256)).astype(np.float64)
    q64 = twin.bf16_to_f32(q_bits).astype(np.float64)
    g64 = twin.bf16_to_f32(gate_bits).astype(np.float64)
    for i, p in enumerate(positions):
        sel = logical[i, :int(logical[i, 2051])]
        sel = sel[sel >= 0]
        want = _sparse64_row(q64[i], k64, v64, sel) * ref.sigmoid(g64[i])
        for bm in (8, 16):
            got = twin.bf16_to_f32((bits8 if bm == 8 else bits16)[i:i + 1]).astype(np.float64)[0]
            assert twin.rel_l2(got, want) <= REL_L2_MAX
    # the split-K decode regime over the same cache
    one_logical = _dev(logical[:1])
    one_ttr = torch.zeros(1, dtype=torch.int32, device=DEV)
    for bm in (8, 16):
        d_out = qsa_tile.qsa_attention(q_dev[:1], k_cache, v_cache, one_logical, block_table,
                                       one_ttr, False, output_gate=gate_dev[:1], block_m=bm)
        assert tuple(d_out.shape) == (1, 16, 256)


def _store_inputs(t, seed):
    """Synthetic Qwen4 store inputs: the fused qkv rows ([q, gate] per head, then k, then v),
    the indexer projections and the four raw norm weights."""
    rng = np.random.default_rng(seed)
    q_bits = bf16_bits(rng.standard_normal((t, 16, 256)).astype(np.float32) * 0.3)
    gate_bits = bf16_bits(rng.standard_normal((t, 16, 256)).astype(np.float32) * 0.3)
    k_bits = bf16_bits(rng.standard_normal((t, 2, 256)).astype(np.float32) * 0.3)
    v_bits = bf16_bits(rng.standard_normal((t, 2, 256)).astype(np.float32) * 0.3)
    iq_bits = bf16_bits(rng.standard_normal((t, 4, 128)).astype(np.float32) * 0.3)
    ik_bits = bf16_bits(rng.standard_normal((t, 128)).astype(np.float32) * 0.3)
    qkv = np.zeros((t, 9216), dtype=np.uint16)
    for h in range(16):
        qkv[:, h * 512:h * 512 + 256] = q_bits[:, h]
        qkv[:, h * 512 + 256:h * 512 + 512] = gate_bits[:, h]
    qkv[:, 8192:8704] = k_bits.reshape(t, 512)
    qkv[:, 8704:9216] = v_bits.reshape(t, 512)
    norms = [bf16_bits((rng.standard_normal(width) * 0.05).astype(np.float32))
             for width in (256, 256, 128, 128)]
    return dict(qkv=qkv, q=q_bits, gate=gate_bits, k=k_bits, v=v_bits, iq=iq_bits, ik=ik_bits,
                q_norm=norms[0], k_norm=norms[1], iq_norm=norms[2], ik_norm=norms[3])


def test_qsa_store_raw_norms_qwen4():
    d = _store_inputs(16, 701)
    cache = qwen4_ops.qsa_cache(QWEN4, DEV)
    qkv_dev = _dev(d["qkv"]).view(torch.bfloat16)
    iq_dev = _dev(d["iq"].reshape(16, 512)).view(torch.bfloat16)
    ik_dev = _dev(d["ik"]).view(torch.bfloat16)
    norm_devs = [_dev(d[n]).view(torch.bfloat16) for n in ("q_norm", "k_norm", "iq_norm", "ik_norm")]
    q_idx, q, gate = qwen4_ops.qsa_store(cache, qkv_dev, iq_dev, ik_dev, 0, *norm_devs)
    pos = np.arange(16)
    cos, sin = ref.rope_tables(pos, 64, float(QWEN4.rope_theta))
    want_q = ref.rope(ref.rms_norm(twin.bf16_to_f32(d["q"]).astype(np.float64),
                                   ref.fold_norm(d["q_norm"]), 1e-6), cos, sin)
    assert _rel2np(q, want_q) <= REL_L2_MAX
    k64 = twin.bf16_to_f32(_bits_np(cache.main_kv[0, :16, :, :256])).astype(np.float64)
    want_k = ref.rope(ref.rms_norm(twin.bf16_to_f32(d["k"]).astype(np.float64),
                                   ref.fold_norm(d["k_norm"]), 1e-6), cos, sin)
    assert twin.rel_l2(k64, want_k) <= REL_L2_MAX
    want_iq = ref.rope(ref.rms_norm(twin.bf16_to_f32(d["iq"]).astype(np.float64),
                                    ref.fold_norm(d["iq_norm"]), 1e-6), cos, sin)
    assert _rel2np(q_idx, want_iq) <= REL_L2_MAX
    comp_slots = cache.last["comp"][3].detach().cpu().numpy()
    comp_slots = comp_slots[comp_slots >= 0]        # PAD_SLOT_ID sits on non-boundary tokens
    assert len(comp_slots) == 4
    got_ik = twin.bf16_to_f32(_bits_np(cache.comp[comp_slots // 64, comp_slots % 64, 0])).astype(np.float64)
    want_ik = np.stack([ref.compress_group_key(
        twin.bf16_to_f32(d["ik"][4 * g:4 * g + 4]).astype(np.float64), ref.fold_norm(d["ik_norm"]),
        1e-6, cos[4 * g:4 * g + 1], sin[4 * g:4 * g + 1]) for g in range(4)])
    assert twin.rel_l2(got_ik, want_ik) <= REL_L2_MAX
    # control: the folded convention applied to raw weights is wrong by construction,
    # on all four arguments (q and k of the main cache, iq and ik of the compressed cache)
    cache2 = qwen4_ops.qsa_cache(QWEN4, DEV)
    q_idx2, q2, _ = vendored.qsa_store_kv(cache2, qkv_dev, iq_dev, ik_dev, 0, *norm_devs,
                                          raw_norms=False)
    assert _rel2np(q2, want_q) > 0.2
    assert _rel2np(q_idx2, want_iq) > 0.2
    k64_ctrl = twin.bf16_to_f32(_bits_np(cache2.main_kv[0, :16, :, :256])).astype(np.float64)
    assert twin.rel_l2(k64_ctrl, want_k) > 0.2
    ctrl_slots = cache2.last["comp"][3].detach().cpu().numpy()
    ctrl_slots = ctrl_slots[ctrl_slots >= 0]
    assert len(ctrl_slots) == 4
    got_ik_ctrl = twin.bf16_to_f32(
        _bits_np(cache2.comp[ctrl_slots // 64, ctrl_slots % 64, 0])).astype(np.float64)
    assert twin.rel_l2(got_ik_ctrl, want_ik) > 0.2


def test_qwen4_adapter_qsa_path():
    d = _store_inputs(2049, 702)
    cache = qwen4_ops.qsa_cache(QWEN4, DEV)
    qkv_dev = _dev(d["qkv"][:2048]).view(torch.bfloat16)
    iq_dev = _dev(d["iq"][:2048].reshape(2048, 512)).view(torch.bfloat16)
    ik_dev = _dev(d["ik"][:2048]).view(torch.bfloat16)
    norm_devs = [_dev(d[n]).view(torch.bfloat16) for n in ("q_norm", "k_norm", "iq_norm", "ik_norm")]
    q_idx, q, gate = qwen4_ops.qsa_store(cache, qkv_dev, iq_dev, ik_dev, 0, *norm_devs)
    outs = {}
    for bm in (8, 16):
        outs[bm] = qwen4_ops.qsa_attend(cache, q_idx, q, gate, decode=False, block_m=bm)
        assert tuple(outs[bm].shape) == (2048, 16, 256)
    logical_prefill = cache.last["logical"].detach().cpu().numpy()
    # one more token, stored and attended across the 2,048-token chunk boundary
    qkv_one = _dev(d["qkv"][2048:2049]).view(torch.bfloat16)
    iq_one = _dev(d["iq"][2048:2049].reshape(1, 512)).view(torch.bfloat16)
    ik_one = _dev(d["ik"][2048:2049]).view(torch.bfloat16)
    q_idx2, q2, gate2 = qwen4_ops.qsa_store(cache, qkv_one, iq_one, ik_one, 2048, *norm_devs)
    dec = {}
    for bm in (8, 16):
        dec[bm] = qwen4_ops.qsa_attend(cache, q_idx2, q2, gate2, decode=True, block_m=bm)
        assert tuple(dec[bm].shape) == (1, 16, 256)
    logical_dec = cache.last["logical"].detach().cpu().numpy()
    with pytest.raises(RuntimeError):
        qwen4_ops.qsa_attend(cache, q_idx2, q2, gate2, decode=True)
    # fp64 on a declared subset: 32 prefill rows and the one decode row, through the cache
    k64 = twin.bf16_to_f32(_bits_np(cache.main_kv[..., :256]).reshape(32768, 2, 256)).astype(np.float64)
    v64 = twin.bf16_to_f32(_bits_np(cache.main_kv[..., 256:]).reshape(32768, 2, 256)).astype(np.float64)
    # q as qsa_attend receives it: normalized, rotated and returned by qsa_store
    q64 = twin.bf16_to_f32(_bits_np(q)).astype(np.float64)
    q64_dec = twin.bf16_to_f32(_bits_np(q2)).astype(np.float64)
    g64 = twin.bf16_to_f32(d["gate"]).astype(np.float64)
    bits_by_bm = {bm: _bits_np(outs[bm]) for bm in outs}
    for i in range(0, 2048, 64):
        sel = logical_prefill[i, :int(logical_prefill[i, 2051])]
        sel = sel[sel >= 0]
        want = _sparse64_row(q64[i], k64, v64, sel) * ref.sigmoid(g64[i])
        for bm in (8, 16):
            got = twin.bf16_to_f32(bits_by_bm[bm][i:i + 1]).astype(np.float64)[0]
            assert twin.rel_l2(got, want) <= REL_L2_MAX
    sel = logical_dec[0, :int(logical_dec[0, 2051])]
    sel = sel[sel >= 0]
    want_dec = _sparse64_row(q64_dec[0], k64, v64, sel) * ref.sigmoid(g64[2048])
    for bm in (8, 16):
        got = twin.bf16_to_f32(_bits_np(dec[bm])).astype(np.float64)[0]
        assert twin.rel_l2(got, want_dec) <= REL_L2_MAX


# --- GDN ---------------------------------------------------------------------------------------
def _gdn_inputs(t, seed=800):
    rng = np.random.default_rng(seed)
    q_raw = bf16_bits(rng.standard_normal((1, t, 16, 128)).astype(np.float32) * 0.5)
    k_raw = bf16_bits(rng.standard_normal((1, t, 16, 128)).astype(np.float32) * 0.5)
    v_bits = bf16_bits(rng.standard_normal((1, t, 32, 128)).astype(np.float32) * 0.5)
    g = (-np.exp(rng.standard_normal((1, t, 32)).astype(np.float32)) * 0.1).astype(np.float32)
    beta = rng.uniform(0.01, 0.99, size=(1, t, 32)).astype(np.float32)
    return q_raw, k_raw, v_bits, g, beta


def test_gdn_qwen4_heads():
    t = 300
    q_raw, k_raw, v_bits, g, beta = _gdn_inputs(t)
    q64, k64 = ref.gdn_qk(twin.bf16_to_f32(q_raw).astype(np.float64)[0],
                          twin.bf16_to_f32(k_raw).astype(np.float64)[0], 32)
    v64 = twin.bf16_to_f32(v_bits).astype(np.float64)[0]
    outs, state = ref.gdn_recurrent(np.zeros((32, 128, 128)), q64, k64, v64,
                                    g.astype(np.float64)[0], beta.astype(np.float64)[0])
    state_dev = torch.zeros(1, 32, 128, 128, dtype=torch.float32, device=DEV)
    args = (_dev(q_raw).view(torch.bfloat16), _dev(k_raw).view(torch.bfloat16),
            _dev(v_bits).view(torch.bfloat16), _dev(g), _dev(beta), state_dev)
    o_dec, s_dec = vendored.gdn_decode(*args)
    assert _rel2np(o_dec[0], outs) <= REL_L2_MAX
    assert _rel2np(s_dec[0], state) <= REL_L2_MAX
    o_pre, s_pre = vendored.gdn_prefill(*args)
    assert _rel2np(o_pre[0], outs) <= REL_L2_MAX
    assert _rel2np(s_pre[0], state) <= REL_L2_MAX
    # cross-check the chunked prefill against 300 sequential one-token decodes
    state_seq = torch.zeros(1, 32, 128, 128, dtype=torch.float32, device=DEV)
    acc = []
    for i in range(t):
        o_i, state_seq = vendored.gdn_decode(
            _dev(q_raw[:, i:i + 1]).view(torch.bfloat16), _dev(k_raw[:, i:i + 1]).view(torch.bfloat16),
            _dev(v_bits[:, i:i + 1]).view(torch.bfloat16), _dev(g[:, i:i + 1]),
            _dev(beta[:, i:i + 1]), state_seq)
        acc.append(o_i[0, 0])
    assert _rel2np(o_pre[0], torch.stack(acc).detach().cpu().numpy()) <= REL_L2_MAX


# --- the real artifact ---------------------------------------------------------------------------
def test_real_artifact_records_and_resident():
    directory = os.environ.get("SLOTSTREAM_QWEN4_ARTIFACT")
    if not directory:
        pytest.skip("SLOTSTREAM_QWEN4_ARTIFACT is not set")
    loader = qwen4_loader.Qwen4Loader(directory)
    pool_np = loader.read_layer(0)[:16]
    pool = _dev(pool_np)
    rng = np.random.default_rng(900)
    x = rng.standard_normal(QWEN4.hidden_size).astype(np.float32)
    slots = np.array([3, 3, 1, 0, 7, 2, 11, 3], dtype=np.int32)
    w = np.abs(rng.standard_normal(len(slots)).astype(np.float32))
    w = (w / w.sum()).astype(np.float32)
    got = qwen4_ops.routed_decode(pool.data_ptr(), _dev(slots), _dev(w), _dev(x), QWEN4)
    assert _rel2np(got, twin.moe6_decode(pool_np, slots, w, x, QWEN4)) <= DECODE_REL
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    ra = loader.resident_affine(name)
    w8 = gemv_affine.AffineWeight(
        q=_dev(ra.q),
        s=torch.from_numpy(np.ascontiguousarray(ra.s)).to(DEV).view(torch.bfloat16),
        b=torch.from_numpy(np.ascontiguousarray(ra.b)).to(DEV).view(torch.bfloat16),
        bits=ra.bits, gs=ra.gs, n=ra.n, k=ra.k)
    xg = torch.from_numpy(np.ascontiguousarray(x[None, :])).to(DEV)   # the gemv paths take 2-D x
    ggot = gemv_affine.gemv(xg, w8)
    cfg = tuning.config_for(ra.n, ra.k, 8, 64)
    tg = twin.gemv8(x[None, :], ra.q[:256], ra.s[:256], ra.b[:256], group_size=64,
                    block_k=cfg["block_k"], split_k=cfg["split_k"])
    assert _rel2np(ggot[:, :256], tg) <= DECODE_REL

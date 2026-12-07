"""Numpy goldens of the Qwen4 kernels against fp64, with declared tolerances and
negative controls (numpy only, no hypothesis).

Tolerances come from `[ops]` of the numeric contract plus the fp32-path limits of
spec section 12; every control must exceed `control_min_ratio` times its limit.
Fixtures are seeded and quantized with `synth_qwen4.quantize_groups_np`.
"""
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.kernels import tuning
from slotstream_spark.kernels import qwen4_twin as twin
from slotstream_spark.kernels import qwen4_twin_ops as tops
from slotstream_spark.model.families import QWEN4
from slotstream_spark.model.families import qwen4_artifact as qa
from slotstream_spark.model.families import qwen4_ref_ops as ref
from synth_qwen4 import bf16_bits, encode_rows_np, quantize_groups_np

ROOT = Path(__file__).resolve().parents[3]
OPS = tomllib.loads((ROOT / "slotstream_spark" / "config" / "numeric_contract.toml").read_text())["ops"]
REL_L2_MAX = OPS["rel_l2_max"]
HC_REL = OPS["hc_rel_l2_max"]
FUSED_REL = OPS["fused_moe_rel_l2_max"]
DECODE_REL = 1e-6
NORM_REL = 1e-6
CONTROL = OPS["control_min_ratio"]

AFFINE_CLASSES = ((256, 8192), (8192, 256), (8192, 2048), (4096, 2048), (2048, 4096),
                  (512, 2048), (2048, 2048), (2048, 512), (248320, 2048))
BF16_CLASSES = ((640, 2048), (32, 2048), (256, 2048), (1, 2048), (4, 8192))


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(parts).encode()) & 0x7FFFFFFF)


# --- (a) gemv8 over the 9 affine classes ---------------------------------------
@pytest.mark.parametrize("shape", sorted(AFFINE_CLASSES))
def test_gemv8_qwen4_class(shape, monkeypatch):
    n, k = shape
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    cfg = tuning.config_for(n, k, 8, 64)
    rows = min(n, 256)
    rng = _rng("gemv8", n, k)
    w = (rng.standard_normal((rows, k)) * 0.05).astype(np.float32)
    q, s, b = quantize_groups_np(w, 8, 64)
    x = rng.standard_normal((3, k)).astype(np.float32)
    got = twin.gemv8(x, qa.pack_codes(q, 8), s, b, group_size=64,
                     block_k=cfg["block_k"], split_k=cfg["split_k"])
    want = (ref.affine_values(q, s, b, 64) @ x.T.astype(np.float64)).T
    assert twin.rel_l2(got, want) <= DECODE_REL
    s_perm = s.copy()
    s_perm[:, 0::2], s_perm[:, 1::2] = s[:, 1::2].copy(), s[:, 0::2].copy()
    got_perm = twin.gemv8(x, qa.pack_codes(q, 8), s_perm, b, group_size=64,
                          block_k=cfg["block_k"], split_k=cfg["split_k"])
    assert twin.rel_l2(got_perm, want) > CONTROL * DECODE_REL


# --- (b) gemv_dense over the 5 bf16 classes --------------------------------------
@pytest.mark.parametrize("shape", sorted(BF16_CLASSES))
def test_gemv_dense_qwen4_class(shape, monkeypatch):
    n, k = shape
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    cfg = tuning.config_for(n, k, 16, 0)
    rows = min(n, 256)
    rng = _rng("dense", n, k)
    w_bits = bf16_bits(rng.standard_normal((rows, k)) * 0.05)
    x = rng.standard_normal((3, k)).astype(np.float32)
    got = twin.gemv_dense(x, w_bits, block_k=cfg["block_k"], split_k=cfg["split_k"])
    want = (twin.bf16_to_f32(w_bits).astype(np.float64) @ x.T.astype(np.float64)).T
    assert twin.rel_l2(got, want) <= DECODE_REL


# --- fixtures for the expert pool --------------------------------------------------
def _pool(records: int = 12, seed: int = 21):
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


def _f64_decode(parts_all, slots, weights, x64):
    acc = np.zeros_like(x64)
    for i, slot in enumerate(slots):
        p = parts_all[int(slot)]
        g = x64 @ _f64_expert(p, "gate").T
        u = x64 @ _f64_expert(p, "up").T
        h = ref.silu(g) * u
        y = h @ _f64_expert(p, "down").T
        acc = acc + weights[i] * y
    return acc


# --- (c) moe6_decode ------------------------------------------------------------
def test_moe6_decode_qwen4():
    pool, parts_all = _pool()
    slots = [3, 3, 1, 0, 7, 2, 11, 3]
    rng = _rng("decode")
    x = rng.standard_normal(QWEN4.hidden_size).astype(np.float32)
    w = np.abs(rng.standard_normal(len(slots)).astype(np.float32))
    w = (w / w.sum()).astype(np.float32)
    got = twin.moe6_decode(pool, slots, w, x, QWEN4)
    want = _f64_decode(parts_all, slots, w.astype(np.float64), x.astype(np.float64))
    assert twin.rel_l2(got, want) <= DECODE_REL
    perm = list(range(12))[::-1]
    pool2 = pool[perm]
    slots2 = [perm.index(s) for s in slots]
    got2 = twin.moe6_decode(pool2, slots2, w, x, QWEN4)
    assert np.array_equal(got2.view(np.uint32), got.view(np.uint32))
    swapped = []
    for i, slot in enumerate(slots):
        p = parts_all[int(slot)]
        g = x.astype(np.float64) @ _f64_expert(p, "up").T
        u = x.astype(np.float64) @ _f64_expert(p, "gate").T
        y = (ref.silu(g) * u) @ _f64_expert(p, "down").T
        swapped.append(y)
    want_swap = np.zeros_like(want)
    for i, y in enumerate(swapped):
        want_swap = want_swap + w[i] * y
    assert twin.rel_l2(got, want_swap) > CONTROL * DECODE_REL


# --- (d) fused_moe6 ---------------------------------------------------------------
def test_fused_moe6_qwen4():
    pool, parts_all = _pool()
    t = 6
    top_k = QWEN4.top_k
    rng = _rng("fused")
    x_bits = bf16_bits(rng.standard_normal((t, QWEN4.hidden_size)).astype(np.float32) * 0.5)
    row_token = np.repeat(np.arange(t, dtype=np.int64), top_k)
    slots = rng.integers(0, 12, size=t * top_k)
    slots = np.concatenate([slots[:-1], [-1]])           # one inactive row
    weights = np.abs(rng.standard_normal(t * top_k).astype(np.float32))
    weights = (weights / weights.sum()).astype(np.float32)
    got = twin.fused_moe6(x_bits, row_token, weights, slots, pool, QWEN4)
    x64 = twin.bf16_to_f32(x_bits).astype(np.float64)
    worst = 0.0
    for i in range(row_token.shape[0]):
        if slots[i] < 0:
            assert np.all(got[i] == 0)
            continue
        p = parts_all[int(slots[i])]
        g = x64[row_token[i]] @ _f64_expert(p, "gate").T
        u = x64[row_token[i]] @ _f64_expert(p, "up").T
        y = (ref.silu(g) * u) @ _f64_expert(p, "down").T * weights[i]
        worst = max(worst, twin.rel_l2(got[i], y))
    assert worst <= FUSED_REL
    combined = twin.combine_rank_order(got, t, top_k)
    ref_rows = np.zeros_like(combined)
    for i in range(row_token.shape[0]):
        if slots[i] < 0:
            continue
        p = parts_all[int(slots[i])]
        g = x64[row_token[i]] @ _f64_expert(p, "gate").T
        u = x64[row_token[i]] @ _f64_expert(p, "up").T
        y = (ref.silu(g) * u) @ _f64_expert(p, "down").T * weights[i]
        ref_rows[row_token[i]] += y
    assert twin.rel_l2(combined, ref_rows) <= FUSED_REL
    got_swap = _fused_swap(parts_all, x64, row_token, weights, slots)
    assert twin.rel_l2(got, got_swap) > 0.1


def _fused_swap(parts_all, x64, row_token, weights, slots):
    out = np.zeros((row_token.shape[0], QWEN4.hidden_size), dtype=np.float64)
    for i in range(row_token.shape[0]):
        if slots[i] < 0:
            continue
        p = parts_all[int(slots[i])]
        g = x64[row_token[i]] @ _f64_expert(p, "up").T
        u = x64[row_token[i]] @ _f64_expert(p, "gate").T
        out[row_token[i]] += (ref.silu(g) * u) @ _f64_expert(p, "down").T * weights[i]
    return out.astype(np.float32)


# --- (e) combine_rank_order ---------------------------------------------------------
def test_combine_rank_order_qwen4():
    rng = _rng("combine")
    t, k, h = 5, 8, 64
    v = rng.standard_normal((t * k, h)).astype(np.float32)
    got = twin.combine_rank_order(v, t, k)
    seq = v.reshape(t, k, h)[:, 0].astype(np.float32).copy()
    for r in range(1, k):
        seq = seq + v.reshape(t, k, h)[:, r]
    assert np.array_equal(got.view(np.uint32), seq.view(np.uint32))
    crafted = np.zeros((1 * 3, 1), dtype=np.float32)
    crafted[0, 0], crafted[1, 0], crafted[2, 0] = 1.0, 1e8, -1e8
    forward = twin.combine_rank_order(crafted, 1, 3)
    reversed_rows = crafted[[2, 1, 0]]
    backward = twin.combine_rank_order(reversed_rows, 1, 3)
    assert not np.array_equal(forward.view(np.uint32), backward.view(np.uint32))


# --- (f) ple_rows6 -------------------------------------------------------------------
def test_ple_rows6_qwen4():
    rng = _rng("ple")
    rows_bits = bf16_bits(rng.standard_normal((640, QWEN4.ngram_row_values)).astype(np.float32) * 0.02)
    rows_u8 = __import__("synth_qwen4").encode_rows_np(rows_bits, QWEN4)
    table = np.ascontiguousarray(rows_u8).view("<i4")
    ids = np.array([0, 1, 5, 37, 300, 431, 638, 639] + list(rng.choice(640, size=32, replace=False)),
                   dtype=np.int64)
    got = twin.ple_rows6(table, ids, QWEN4)
    q, s, b = qa.decode_ngram_rows(QWEN4, rows_u8)
    want = twin.to_bf16_bits(ref.affine_values(q, s, b, 64).astype(np.float32))
    assert np.array_equal(got, want[ids])
    s_swap = s.copy()
    s_swap[:, 0::2], s_swap[:, 1::2] = s[:, 1::2].copy(), s[:, 0::2].copy()
    rows_swap = qa.encode_ngram_rows(QWEN4, q, s_swap, b)
    table_swap = np.ascontiguousarray(rows_swap).view("<i4")
    got_swap = twin.ple_rows6(table_swap, ids, QWEN4)
    assert not np.array_equal(got_swap, want[ids])


# --- (g) the four ordinary norm classes ------------------------------------------------
def _norm_fixture(d):
    rng = _rng("norm", d)
    x_bits = bf16_bits(rng.standard_normal((4, d)).astype(np.float32) * 0.5)
    w_f32 = rng.standard_normal(d).astype(np.float32) * 0.05
    w_f32[0:4] = np.float32([2 ** -9, -(2 ** -10), 3 * 2 ** -12, 0.0])
    return x_bits, bf16_bits(w_f32)


@pytest.mark.parametrize("d,group,fn", ((8192, 2048, "vendor_norm"), (256, None, "vendor_norm"),
                                        (128, None, "vendor_norm"), (8192, 2048, "rms_norm")))
def test_norm_classes_qwen4(d, group, fn):
    x_bits, w_bits = _norm_fixture(d)
    w32 = twin.bf16_to_f32(w_bits)
    if fn == "vendor_norm":
        got = tops.vendor_norm(x_bits, w32, 1e-6, group=group)
    else:
        got = tops.rms_norm(x_bits, w_bits, 1e-6, group=group)
    want = ref.rms_norm(twin.bf16_to_f32(x_bits).astype(np.float64),
                        ref.fold_norm(w_bits), 1e-6, group=group)
    assert twin.rel_l2(got, want) <= NORM_REL
    ctrl1 = tops.vendor_norm(x_bits, (w32 - np.float32(1.0)).astype(np.float32), 1e-6, group=group)
    assert twin.rel_l2(ctrl1, want) > 1e-5
    fold_bf16 = twin.to_bf16_bits(np.float32(1.0) + w32)
    ctrl2 = tops.vendor_norm(x_bits, (twin.bf16_to_f32(fold_bf16) - np.float32(1.0)).astype(np.float32),
                             1e-6, group=group)
    assert twin.rel_l2(ctrl2, want) > 1e-5
    x32 = twin.bf16_to_f32(x_bits)
    scale = np.float32(np.sqrt(1e-6 / np.mean(x32.astype(np.float64) ** 2)))
    x_small = twin.to_bf16_bits(x32 * scale)
    ctrl3 = tops.vendor_norm(x_small, w32, 1e-5, group=group)
    want_small = ref.rms_norm(twin.bf16_to_f32(x_small).astype(np.float64),
                              ref.fold_norm(w_bits), 1e-6, group=group)
    assert twin.rel_l2(ctrl3, want_small) > 1e-5


# --- (h) the gated GDN norm -------------------------------------------------------------
def test_rms_norm_gated_qwen4():
    rng = _rng("gated")
    x_bits = bf16_bits(rng.standard_normal((4, 128)).astype(np.float32) * 0.5)
    w_bits = bf16_bits((1.0 + rng.standard_normal(128) * 0.1).astype(np.float32))
    gate_bits = bf16_bits(rng.standard_normal((4, 128)).astype(np.float32))
    got = twin.bf16_to_f32(tops.rms_norm_gated(x_bits, w_bits, gate_bits, 1e-6)).astype(np.float64)
    want = ref.rms_norm_gated(twin.bf16_to_f32(x_bits).astype(np.float64),
                              twin.bf16_to_f32(w_bits).astype(np.float64),
                              twin.bf16_to_f32(gate_bits).astype(np.float64), 1e-6)
    assert twin.rel_l2(got, want) <= REL_L2_MAX
    plus_one = want / twin.bf16_to_f32(w_bits).astype(np.float64) \
        * (twin.bf16_to_f32(w_bits).astype(np.float64) + 1.0)
    assert twin.rel_l2(got, plus_one) > 0.2


# --- (i) the router ------------------------------------------------------------------
def _route_logits():
    rng = _rng("route")
    logits = rng.uniform(-1.0, 0.9, size=(16, 256)).astype(np.float32)
    top = 3.0 - 0.15 * np.arange(8, dtype=np.float32) + rng.uniform(0.0, 0.02, size=(16, 8)).astype(np.float32)
    logits[:, :8] = top
    logits[:, 8] = np.float32(1.0)
    return logits


def test_route_qwen4():
    logits = _route_logits()
    l64 = twin.bf16_to_f32(twin.to_bf16_bits(logits)).astype(np.float64)
    gap = np.sort(l64, axis=1)[:, -8] - np.sort(l64, axis=1)[:, -9]
    assert np.all(gap >= 0.05)
    ids, w = tops.route(logits, 8)
    want_w_all = np.empty((16, 8), dtype=np.float64)
    for r in range(16):
        want_ids, want_w = ref.router_topk(l64[r], 8)
        want_w_all[r] = want_w
        assert ids[r].tolist() == want_ids.tolist()
        rel = np.abs(w[r].astype(np.float64) - want_w) / want_w
        assert rel.max() <= DECODE_REL
    ids_b, w_b = tops.route(logits, 8, weights_bf16=True)
    assert np.array_equal(ids_b, ids)
    exact = twin.bf16_to_f32(twin.to_bf16_bits(w))
    assert np.array_equal(w_b.view(np.uint32), exact.view(np.uint32))
    rel_b = np.abs(w_b.astype(np.float64) - want_w_all) / want_w_all
    assert 1e-5 < rel_b.max() <= 2 ** -8 + 1e-6
    tie = np.full((1, 256), -1.0, dtype=np.float32)
    tie[0, 0] = tie[0, 1] = 5.0
    tie_ids, _ = tops.route(tie, 2)
    assert tie_ids.tolist() == [[0, 1]]


# --- (j) the QSA tile -----------------------------------------------------------------
def _qsa_fixture():
    rng = _rng("qsa")
    s = 4096
    k_bits = bf16_bits(rng.standard_normal((s, 2, 256)).astype(np.float32) * 0.3)
    v_bits = bf16_bits(rng.standard_normal((s, 2, 256)).astype(np.float32) * 0.3)
    positions = (4093, 4094, 4095)
    q_bits = bf16_bits(rng.standard_normal((3, 16, 256)).astype(np.float32) * 0.3)
    gate_bits = bf16_bits(rng.standard_normal((3, 16, 256)).astype(np.float32) * 0.3)
    tokens = []
    for i, p in enumerate(positions):
        gscores = np.random.default_rng(100 + i).standard_normal((p + 1) // 4)
        tokens.append(ref.select_tokens(p, gscores, 4, 2048))
    return q_bits, k_bits, v_bits, gate_bits, tokens


def test_qsa_tile_qwen4():
    q_bits, k_bits, v_bits, gate_bits, tokens = _qsa_fixture()
    got = {}
    for bm, bn in ((8, 32), (16, 32), (8, 64), (16, 64)):
        got[(bm, bn)] = tops.qsa_tile(q_bits, k_bits, v_bits, gate_bits, tokens,
                                      block_m=bm, block_n=bn)
    assert np.array_equal(got[(8, 32)], got[(16, 32)])
    assert np.array_equal(got[(8, 64)], got[(16, 64)])
    k64 = twin.bf16_to_f32(k_bits).astype(np.float64).transpose(1, 0, 2)   # [Hkv, S, D]
    v64 = twin.bf16_to_f32(v_bits).astype(np.float64).transpose(1, 0, 2)
    q64 = twin.bf16_to_f32(q_bits).astype(np.float64)
    g64 = twin.bf16_to_f32(gate_bits).astype(np.float64)
    worst = 0.0
    for r, p in enumerate((4093, 4094, 4095)):
        want = ref.sparse_attention(q64[r], k64, v64, tokens[r], 256 ** -0.5) * ref.sigmoid(g64[r])
        for key in got:
            out64 = twin.bf16_to_f32(got[key][r]).astype(np.float64)
            worst = max(worst, twin.rel_l2(out64, want))
    assert worst <= REL_L2_MAX
    keys_i = np.stack([k64[h % 2] for h in range(16)])
    values_i = np.stack([v64[h % 2] for h in range(16)])
    for r, p in enumerate((4093, 4094, 4095)):
        want_ctrl = ref.sparse_attention(q64[r], keys_i, values_i, tokens[r], 256 ** -0.5) \
            * ref.sigmoid(g64[r])
        out64 = twin.bf16_to_f32(got[(8, 32)][r]).astype(np.float64)
        assert twin.rel_l2(out64, want_ctrl) > 0.2

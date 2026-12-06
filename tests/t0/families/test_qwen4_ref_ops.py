"""Op goldens for the Qwen4 reference ops: scalar transliteration and convention traps.

Every vectorized op is compared with `_qwen4_pyref` (loops and math) at rel 1e-12, and the
conventions that must not drift get their own golden: the fp32 fold against the bf16 fold
and the unfolded weight, the eps from the spec against the Step eps, the conv in
cross-correlation orientation, and the gated delta rule against hand computed values.
"""
import io
import math
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

import _qwen4_pyref as pyref
from slotstream_spark.model import mlx_ckpt
from slotstream_spark.model.families import ref_cpu
from slotstream_spark.model.families import qwen4_ref_ops as ops
from synth_qwen4 import bf16_bits, bf16_to_f32

ROOT = Path(__file__).resolve().parents[3]
EPS = 1e-6


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _code_text(path) -> str:
    """The token stream of a module with docstrings and comments removed."""
    skip = {tokenize.COMMENT, tokenize.STRING, 61, 62, 63}  # 61..63: FSTRING_* on 3.12
    parts = []
    for tok in tokenize.generate_tokens(io.StringIO(Path(path).read_text()).readline):
        if tok.type in skip:
            continue
        parts.append(tok.string)
    return " ".join(parts)


def test_ops_module_imports_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_ref_ops"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_ops_module_carries_no_step_eps_and_no_step_norm():
    text = _code_text(ROOT / "slotstream_spark" / "model" / "families" / "qwen4_ref_ops.py")
    assert "ref_cpu.rms_norm" not in text
    assert "1e-5" not in text


def test_bf16_values_matches_mlx_decode():
    bits = bf16_bits(np.linspace(-3.0, 3.0, 37, dtype=np.float32))
    got = ops.bf16_values(bits)
    want = mlx_ckpt.bf16_to_f32(bits).astype(np.float64)
    assert np.array_equal(got, want) and got.dtype == np.float64


def test_affine_values_matches_the_value_rule():
    rng = np.random.default_rng(0)
    q = rng.integers(0, 256, size=(5, 128), dtype=np.uint8)
    s = bf16_bits(rng.standard_normal((5, 2)) * 0.02)
    b = bf16_bits(rng.standard_normal((5, 2)) * 0.02)
    got = ops.affine_values(q, s, b, 64)
    want = q.astype(np.float64) * np.repeat(bf16_to_f32(s), 64, axis=-1).astype(np.float64) \
        + np.repeat(bf16_to_f32(b), 64, axis=-1).astype(np.float64)
    assert np.array_equal(got, want)
    with pytest.raises(ValueError):
        ops.affine_values(q, s[:, :1], b, 64)
    with pytest.raises(ValueError):
        ops.affine_values(q.astype(np.int32), s, b, 64)


def test_each_norm_op_matches_the_scalar_transliteration():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 32)) * 0.3
    w = bf16_to_f32(bf16_bits(rng.standard_normal(32) * 0.05)).astype(np.float64)
    for row in range(4):
        got = ops.rms_norm(x[row], w, EPS, group=8)
        want = pyref.rms_grouped(list(map(float, x[row])), list(map(float, w)), EPS, 8)
        assert _rel(got, want) <= 1e-12
    got = ops.rms_norm(x, w, EPS)
    want = [pyref.rms_grouped(list(map(float, x[r])), list(map(float, w)), EPS, 32)
            for r in range(4)]
    assert _rel(got, np.array(want)) <= 1e-12


def test_gated_norm_matches_the_scalar_transliteration_and_zero_weight_is_zero():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 16)) * 0.4
    w = bf16_to_f32(bf16_bits(rng.standard_normal(16) * 0.05)).astype(np.float64)
    gate = rng.standard_normal((3, 16))
    got = ops.rms_norm_gated(x, w, gate, EPS)
    want = np.array([pyref.rms_gated_scalar(list(map(float, x[r])), list(map(float, w)),
                                           list(map(float, gate[r])), EPS) for r in range(3)])
    assert _rel(got, want) <= 1e-12
    assert np.array_equal(ops.rms_norm_gated(x, np.zeros(16), gate, EPS), np.zeros((3, 16)))


def test_l2norm_and_softplus_match_the_scalar_transliteration():
    rng = np.random.default_rng(3)
    x = list(rng.standard_normal(9) * 2.0)
    assert _rel(ops.l2norm(np.array(x)), pyref.l2norm_scalar(x)) <= 1e-12
    xs = np.linspace(-25.0, 25.0, 41)
    for value in xs:
        assert abs(float(ops.softplus(value)) - pyref.softplus_scalar(float(value))) <= 1e-12
    assert ops.softplus(np.float64(25.0)) == 25.0


def test_fold_golden_separates_fp32_fold_from_bf16_fold_and_no_fold():
    values = np.array([2.0 ** -9, -(2.0 ** -10), 3.0 * 2.0 ** -12], dtype=np.float32)
    bits = bf16_bits(values)
    folded = ops.fold_norm(bits)
    assert folded[0] == np.float64(np.float32(1.0) + np.float32(2.0 ** -9))
    assert folded[1] == np.float64(np.float32(1.0) + np.float32(-(2.0 ** -10)))
    assert folded[2] == np.float64(np.float32(1.0) + np.float32(3.0 * 2.0 ** -12))
    bf16_fold = bf16_to_f32(bf16_bits(1.0 + values)).astype(np.float64)
    assert np.array_equal(bf16_fold, np.ones(3)), "the bf16 fold collapses these weights to 1"

    rng = np.random.default_rng(4)
    w8 = np.concatenate([values, np.array([2.0 ** -11, -(2.0 ** -11), 5.0 * 2.0 ** -12,
                                           2.0 ** -8, 7.0 * 2.0 ** -13], dtype=np.float32)])
    bits8 = bf16_bits(w8)
    x8 = rng.standard_normal((1, 8)) * 0.5
    out_fp32 = ops.rms_norm(x8, ops.fold_norm(bits8), EPS)
    out_bf16 = ops.rms_norm(x8, bf16_to_f32(bf16_bits(1.0 + w8)).astype(np.float64), EPS)
    out_raw = ops.rms_norm(x8, bf16_to_f32(bits8).astype(np.float64), EPS)
    assert _rel(out_fp32, out_bf16) > 1e-4
    assert _rel(out_fp32, out_raw) > 1e-4


def test_eps_golden_separates_the_spec_eps_from_the_step_eps():
    x = np.full((1, 16), 1e-3)  # mean(x^2) = 1e-6
    out_spec = ops.rms_norm(x, np.ones(16), 1e-6)
    out_step = ops.rms_norm(x, np.ones(16), 1e-5)
    assert _rel(out_spec, out_step) > 0.30


def test_grouped_norm_at_real_width_equals_independent_group_norms():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 8192))
    w = np.ones(8192)
    got = ops.rms_norm(x, w, EPS, group=2048)
    for i in range(3):
        for j in range(4):
            one = ops.rms_norm(x[i, 2048 * j:2048 * (j + 1)][None, :], np.ones(2048), EPS)
            assert np.array_equal(got[i, 2048 * j:2048 * (j + 1)], one[0])


def test_causal_conv_matches_the_scalar_transliteration():
    rng = np.random.default_rng(6)
    t, c, k, dil = 7, 5, 4, 2
    x = rng.standard_normal((t, c))
    state = rng.standard_normal(((k - 1) * dil, c))
    w = rng.standard_normal((c, k))
    got_y, got_s = ops.causal_conv(x, state, w, dil)
    want_y, want_s = pyref.causal_conv_scalar(x.tolist(), state.tolist(), w.tolist(), dil)
    assert _rel(got_y, np.array(want_y)) <= 1e-12
    assert np.array_equal(got_s, np.array(want_s))
    assert got_s.shape == ((k - 1) * dil, c)


def test_conv_impulse_lands_in_the_official_tap_order():
    c, k, dil = 3, 4, 3
    w = np.arange(c * k, dtype=np.float64).reshape(c, k)
    x = np.zeros((12, c))
    x[0] = 1.0
    y, state = ops.causal_conv(x, np.zeros(((k - 1) * dil, c)), w, dil)
    for t, j in ((0, 3), (3, 2), (6, 1), (9, 0)):
        assert np.array_equal(y[t], w[:, j]), f"t={t}: expected tap {j}"
    for t in (1, 2, 4, 5, 7, 8, 10, 11):
        assert np.array_equal(y[t], np.zeros(c))
    assert np.array_equal(state, np.zeros(((k - 1) * dil, c)))


def test_conv_split_invariance():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 6))
    w = rng.standard_normal((6, 4))
    full, state_full = ops.causal_conv(x, np.zeros((3, 6)), w, 1)
    y5, s5 = ops.causal_conv(x[:5], np.zeros((3, 6)), w, 1)
    y7, s7 = ops.causal_conv(x[5:], s5, w, 1)
    assert np.array_equal(full, np.vstack([y5, y7]))
    assert np.array_equal(state_full, s7)


def test_gdn_hand_values():
    state0 = np.zeros((1, 2, 2))
    q = np.array([[[1.0, 1.0]], [[2.0, 0.0]]])          # [T=2, Hv=1, Dk=2]
    k = np.array([[[1.0, 0.0]], [[0.0, 2.0]]])
    v = np.array([[[2.0, 3.0]], [[4.0, -2.0]]])
    g = np.array([[-math.log(2.0)], [-math.log(2.0)]])  # [T, Hv]
    beta = np.array([[0.5], [0.25]])
    out, state = ops.gdn_recurrent(state0, q, k, v, g, beta)
    assert np.array_equal(out, np.array([[[1.0, 1.5]], [[1.0, 1.5]]]))
    assert np.array_equal(state, np.array([[[0.5, 0.75], [2.0, -1.0]]]))


def test_gdn_token_loop_equals_block_call():
    rng = np.random.default_rng(8)
    t, hv, dk, dv = 5, 3, 2, 4
    state0 = rng.standard_normal((hv, dk, dv))
    q = rng.standard_normal((t, hv, dk))
    k = rng.standard_normal((t, hv, dk))
    v = rng.standard_normal((t, hv, dv))
    g = -rng.random((t, hv))
    beta = rng.random((t, hv))
    out_block, state_block = ops.gdn_recurrent(state0, q, k, v, g, beta)
    state = state0.copy()
    outs = []
    for i in range(t):
        oi, state = ops.gdn_recurrent(state, q[i:i + 1], k[i:i + 1], v[i:i + 1],
                                      g[i:i + 1], beta[i:i + 1])
        outs.append(oi[0])
    assert np.array_equal(out_block, np.stack(outs))
    assert np.array_equal(state_block, state)


# --- step 3: rotary, selection, sparse attention, hyper-connections, PLE, router, SwiGLU -----

def test_rope_matches_the_scalar_rotate_half():
    rng = np.random.default_rng(10)
    t, heads, dim, rot = 5, 3, 16, 8
    x = rng.standard_normal((t, heads, dim))
    cos, sin = ops.rope_tables(np.arange(t), rot, 10_000.0)
    got = ops.rope(x, cos, sin)
    for ti in range(t):
        for hi in range(heads):
            want_rot = np.zeros(rot)
            for j in range(rot):
                rotated = pyref.rotate_half_scalar(list(map(float, x[ti, hi, :rot])))
                want_rot[j] = x[ti, hi, j] * cos[ti, j] + rotated[j] * sin[ti, j]
            want = np.concatenate([want_rot, x[ti, hi, rot:]])
            assert np.array_equal(got[ti, hi], want), f"({ti}, {hi})"
    assert cos.shape == (t, rot) and sin.shape == (t, rot)


def test_rope_at_real_widths_keeps_the_tail_and_the_origin():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((6, 2, 256))
    cos, sin = ops.rope_tables(np.arange(6), 64, 10_000_000.0)
    got = ops.rope(x, cos, sin)
    assert np.array_equal(got[..., 64:], x[..., 64:]), "dims at or above rotary_dim moved"
    assert np.array_equal(got[0], x[0]), "position 0 is the identity"
    xi = rng.standard_normal((6, 2, 128))
    cosi, sini = ops.rope_tables(np.arange(6), 64, 10_000_000.0)
    goti = ops.rope(xi, cosi, sini)
    assert np.array_equal(goti[..., 64:], xi[..., 64:])
    assert np.array_equal(goti[0], xi[0])


def test_select_tokens_goldens():
    scores = np.zeros(8)
    assert ops.select_tokens(2, scores, 4, 8).tolist() == [0, 1, 2]
    assert ops.select_tokens(3, scores, 4, 8).tolist() == [0, 1, 2, 3]
    favour = np.array([5.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert ops.select_tokens(13, favour, 4, 8).tolist() == [0, 1, 2, 3, 8, 9, 10, 11, 12, 13]
    tie = np.array([0.0, 1.0, 1.0, 0.0])
    assert ops.select_tokens(11, tie, 4, 8).tolist() == [4, 5, 6, 7, 8, 9, 10, 11]
    for p in range(32):
        assert ops.select_tokens(p, favour, 4, 128).tolist() == list(range(p + 1))


def test_select_tokens_matches_the_scalar_transliteration():
    rng = np.random.default_rng(12)
    scores = rng.standard_normal(16)
    for p in (0, 1, 3, 4, 5, 7, 8, 12, 15, 16, 31):
        got = ops.select_tokens(p, scores, 4, 8)
        want = pyref.select_tokens_scalar(p, scores.tolist(), 4, 8)
        assert got.tolist() == want, f"p={p}"


def test_tie_keeps_the_lower_group_id():
    scores = np.array([0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    got = ops.select_tokens(14, scores, 4, 4)  # budget 4: one group slot, tie between 1 and 2
    assert got.tolist() == [4, 5, 6, 7, 12, 13, 14], "group 1 won the tie, its tokens 4..7 lead"


def test_sparse_attention_over_the_full_causal_set_matches_plain_attention():
    rng = np.random.default_rng(13)
    hq, hkv, s, dh = 4, 2, 9, 8
    q = rng.standard_normal((hq, dh))
    keys = rng.standard_normal((hkv, s, dh))
    values = rng.standard_normal((hkv, s, dh))
    tokens = np.arange(s)
    got = ops.sparse_attention(q, keys, values, tokens, dh ** -0.5)
    want = ref_cpu.attention(q[:, None, :], ref_cpu.repeat_kv(keys, hq // hkv),
                             ref_cpu.repeat_kv(values, hq // hkv),
                             mask=np.ones((1, 1, s), dtype=bool), scaling=dh ** -0.5)[:, 0, :]
    assert np.array_equal(got, want)


def test_compress_group_key_ropes_the_normed_mean_at_the_group_start():
    rng = np.random.default_rng(14)
    ratio, di, rot = 4, 12, 8
    raw = rng.standard_normal((ratio, di))
    w = bf16_to_f32(bf16_bits(rng.standard_normal(di) * 0.05)).astype(np.float64)
    cos, sin = ops.rope_tables(np.array([5]), rot, 1000.0)
    got = ops.compress_group_key(raw, w, EPS, cos[0], sin[0])
    want = ref_cpu.apply_rope(ops.rms_norm(raw.mean(axis=0)[None, :], w, EPS)[None, :],
                              cos[0][None, None, :], sin[0][None, None, :])[0, 0]
    assert np.array_equal(got, want)


def test_indexer_scores_matches_the_direct_composition():
    rng = np.random.default_rng(15)
    hi, g, di = 3, 7, 8
    q = rng.standard_normal((hi, di))
    keys = rng.standard_normal((g, di))
    got = ops.indexer_scores(q, keys)
    want = np.maximum(q @ keys.T, 0.0).sum(axis=0) / math.sqrt(di)
    assert np.array_equal(got, want)


def test_hc_block_matches_the_scalar_transliteration_and_zero_up_gives_half():
    rng = np.random.default_rng(16)
    n, h, r = 4, 6, 5
    hyper = rng.standard_normal((1, n * h)) * 0.4
    w_norm = bf16_to_f32(bf16_bits(rng.standard_normal(n * h) * 0.05)).astype(np.float64)
    w_down = rng.standard_normal((r, n * h))
    w_up = rng.standard_normal((n * h, r))
    w_inject = rng.standard_normal((n, n * h))
    got_mixed, got_normed = ops.hc_mix(hyper, w_norm, w_down, w_up, n, EPS)
    want_mixed, want_inject = pyref.hc_block_scalar(hyper[0].tolist(), w_norm.tolist(),
                                                   w_down.tolist(), w_up.tolist(),
                                                   w_inject.tolist(), n, EPS)
    assert _rel(got_mixed[0], want_mixed) <= 1e-12
    got_inject = ops.hc_inject_weights(got_normed, w_inject, n)[0]
    assert _rel(got_inject, want_inject) <= 1e-12
    zero_up = np.zeros((n * h, r))
    mixed0, normed0 = ops.hc_mix(hyper, w_norm, w_down, zero_up, n, EPS)
    assert np.array_equal(mixed0, 0.5 * normed0.reshape(1, n, h).mean(axis=1))
    zero_inject = np.zeros((n, n * h))
    assert np.array_equal(ops.hc_inject_weights(normed0, zero_inject, n), np.ones((1, n)))


def test_hc_inject_one_hot_lands_in_every_stream_at_the_same_offset():
    n, h = 3, 5
    hyper = np.zeros((2, n * h))
    out = np.zeros((2, h))
    out[0, 2] = 1.0
    out[1, 0] = -2.0
    weights = np.array([[0.5, 1.5, -1.0], [2.0, 0.25, -0.75]])
    got = ops.hc_inject(hyper, out, weights)
    want = np.zeros((2, n * h))
    for s in range(n):
        want[0, s * h + 2] = 1.0 * weights[0, s]
        want[1, s * h + 0] = -2.0 * weights[1, s]
    assert np.array_equal(got, want)


def test_ple_gate_signed_square_root():
    h = 16
    key = np.ones((1, 1, h))
    query = np.full((1, 1, h), -0.25 * math.sqrt(h) / h)
    got = ops.ple_gate(key, query)
    assert got.shape == (1, 1, 1) and got[0, 0, 0] == -0.5
    zero = ops.ple_gate(key, np.zeros((1, 1, h)))
    assert zero[0, 0, 0] == 0.0
    rng = np.random.default_rng(17)
    k2 = rng.standard_normal((1, 2, h)).tolist()[0]
    q2 = rng.standard_normal((1, 2, h)).tolist()[0]
    assert abs(float(ops.ple_gate(np.array(k2)[None, :], np.array(q2)[None, :])[0, 0, 0])
               - pyref.ple_gate_scalar(k2[0], q2[0])) <= 1e-12


def test_router_topk_matches_the_scalar_transliteration_and_sums_to_one():
    rng = np.random.default_rng(18)
    logits = rng.standard_normal(6) * 2.0
    ids, weights = ops.router_topk(logits, 3)
    want_ids, want_w = pyref.router_topk_scalar(logits.tolist(), 3)
    assert ids.tolist() == want_ids
    assert _rel(weights, np.array(want_w)) <= 1e-12
    assert abs(float(weights.sum()) - 1.0) <= 1e-15
    tie_ids, tie_w = ops.router_topk(np.array([1.0, 1.0, 0.5]), 2)
    assert tie_ids.tolist() == [0, 1], "a tie keeps the lower id"


def test_swiglu_matches_the_scalar_transliteration():
    rng = np.random.default_rng(19)
    t, h, i = 2, 6, 4
    x = rng.standard_normal((t, h))
    gate = rng.standard_normal((i, h))
    up = rng.standard_normal((i, h))
    down = rng.standard_normal((h, i))
    got = ops.swiglu(x, gate, up, down)
    for ti in range(t):
        want = pyref.swiglu_scalar(x[ti].tolist(), gate.tolist(), up.tolist(), down.tolist())
        assert _rel(got[ti], want) <= 1e-12


def test_moe_combine_is_order_independent():
    rng = np.random.default_rng(20)
    ids = np.array([3, 0, 2])
    weights = rng.random(3)
    outputs = {e: rng.standard_normal(8) for e in range(4)}
    got = ops.moe_combine(outputs, ids, weights)
    manual = np.zeros(8)
    for pos in (2, 0, 1):  # a different summation order
        manual = manual + weights[pos] * outputs[int(ids[pos])]
    assert np.max(np.abs(got - manual)) <= 1e-15
    assert ids[0] != np.sort(ids)[0], "the input ids arrive in rank order, not sorted"

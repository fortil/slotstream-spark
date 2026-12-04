"""Attention reference semantics (plan v2 step 8) in pure NumPy fp64: RoPE (llama3 branches,
partial rotation, position-equivariance), resident 8-bit unpack, causal/sliding masks, and the
GQA repeat layout. No torch: runs wherever numpy does."""
import numpy as np
import pytest

from slotstream_spark.model.families import ref_cpu

np.random.seed(0)


def test_rope_inv_freq_llama3_three_branches():
    inv = ref_cpu.rope_inv_freq(64, 5_000_000.0, llama3=(2.0, 131_072.0, 1.0, 32.0))
    plain = ref_cpu.rope_inv_freq(64, 5_000_000.0)
    wl = 2.0 * np.pi / plain
    assert np.array_equal(inv[wl < 131_072.0 / 32.0], plain[wl < 131_072.0 / 32.0])  # high band untouched
    assert np.allclose(inv[wl > 131_072.0], plain[wl > 131_072.0] / 2.0)             # low band / factor
    mid = (wl >= 131_072.0 / 32.0) & (wl <= 131_072.0)
    assert mid.any()
    smooth = (131_072.0 / wl[mid] - 1.0) / (32.0 - 1.0)
    assert np.allclose(inv[mid], (1 - smooth) * plain[mid] / 2.0 + smooth * plain[mid])


def test_rope_preserves_norms_and_is_translation_equivariant():
    inv = ref_cpu.rope_inv_freq(64, 5_000_000.0, llama3=(2.0, 131_072.0, 1.0, 32.0))
    cos, sin = ref_cpu.rope_tables(np.arange(16), inv)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 16, 128))
    y = ref_cpu.apply_rope(x, cos, sin)
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-12)
    assert np.allclose(y[..., 64:], x[..., 64:])               # the tail passes through
    y0 = ref_cpu.apply_rope(x, ref_cpu.rope_tables(np.zeros(16), inv)[0], np.zeros((16, 64)))
    assert np.allclose(y0, x)                                   # position 0 is the identity
    # scores q(a) . k(b) depend only on a - b
    q = rng.normal(size=(3, 16, 128))
    k = rng.normal(size=(3, 16, 128))
    qr = ref_cpu.apply_rope(q, cos, sin)
    kr = ref_cpu.apply_rope(k, cos, sin)
    s = np.einsum("td,hsd->hs", qr[:, 0], kr)
    cos2, sin2 = ref_cpu.rope_tables(np.arange(16, 32), inv)
    qr2 = ref_cpu.apply_rope(q, cos2, sin2)
    kr2 = ref_cpu.apply_rope(k, cos2, sin2)
    s2 = np.einsum("td,hsd->hs", qr2[:, 0], kr2)
    assert np.allclose(s, s2, atol=1e-9)


def test_unpack_codes8_roundtrip_and_dequant():
    codes = np.arange(24, dtype=np.uint8).reshape(2, 12) * 3
    words = np.zeros((2, 3), dtype=np.int32)
    w = words.view(np.uint32)
    for j in range(4):
        w[:, :] |= codes[:, j::4].astype(np.uint32) << (8 * j)
    assert np.array_equal(ref_cpu.unpack_codes8(words.astype(np.int32)), codes)
    s = np.array([[0.5, 1.5, 2.5]])
    b = np.array([[0.1, -0.2, 0.3]])
    dq = ref_cpu.dequant_affine8(words.astype(np.int32), s, b, gs=4)
    want = codes[0].astype(np.float64) * np.repeat(s[0], 4) + np.repeat(b[0], 4)
    assert np.array_equal(dq[0], want)


def test_attention_masks_and_softmax():
    rng = np.random.default_rng(2)
    q = rng.normal(size=(1, 3, 4))
    k = rng.normal(size=(1, 3, 4))
    v = rng.normal(size=(1, 3, 4))
    out = ref_cpu.attention(q, k, v, mask=ref_cpu.causal_mask(3, 3))
    assert np.allclose(out[0, 0], v[0, 0])               # row 0 sees only itself
    assert np.linalg.norm(out[0, 2] - (v[0, 0] + v[0, 1] + v[0, 2]) / 3) > 1e-6  # not a plain mean
    row2 = ref_cpu.attention(q[0, 2:3], k, v, mask=ref_cpu.causal_mask(3, 3)[:, 2:3, :])[0]
    manual = np.exp((q[0, 2] @ k[0].T / 2.0)[:3])
    manual = manual / manual.sum()
    assert np.allclose(row2[0], manual @ v[0])
    out_s = ref_cpu.attention(q, k, v, mask=ref_cpu.causal_mask(3, 3, window=2))
    assert np.allclose(out_s[0, 0], v[0, 0])             # window still covers position 0
    only12 = ref_cpu.attention(q[0, 2:3], k[0:1, 1:], v[0:1, 1:], mask=np.ones((1, 1, 2)))[0]
    with pytest.raises(ValueError):  # a [T, S] mask must not broadcast across the batch dim
        ref_cpu.attention(q, k, v, mask=ref_cpu.causal_mask(3, 3)[0])
    assert np.allclose(out_s[0, 2], only12[0])           # row 2 window = positions 1..2


def test_repeat_kv_layout_matches_head_grouping():
    k = np.stack([np.full((3, 2), 0.0), np.full((3, 2), 1.0)])
    rep = ref_cpu.repeat_kv(k, 3)
    assert rep.shape == (6, 3, 2)
    assert np.array_equal(rep[0], rep[1]) and np.array_equal(rep[1], rep[2])   # head 0 group
    assert np.array_equal(rep[3], rep[5]) and rep[3][0, 0] == 1.0              # head 3 group

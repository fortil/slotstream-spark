"""Numpy twins of the Qwen4 norm, router and attention ops.

Same contract as `qwen4_twin`: each function mirrors the rounding points of the
op it twins (modeling lines in the docstrings, the vendored QSA kernel for
`qsa_tile`), reads bf16 through `qwen4_twin.bf16_to_f32` and stores through
`to_bf16_bits`, and never imports torch.
"""
import numpy as np

from slotstream_spark.kernels import layout
from slotstream_spark.kernels.qwen4_twin import bf16_to_f32, to_bf16_bits

LOG2E = 1.4426950408889634


def _normed_f32(x_f32, eps: float, group: int | None = None) -> np.ndarray:
    """`x / sqrt(mean(x^2) + eps)` in fp32 over the last axis, or over consecutive
    `group`-wide blocks of the last axis when given."""
    if group is None:
        var = np.mean(x_f32 * x_f32, axis=-1, keepdims=True, dtype=np.float32)
        return x_f32 * (np.float32(1.0) / np.sqrt(var + np.float32(eps)))
    shape = x_f32.shape
    grouped = x_f32.reshape(*shape[:-1], -1, group)
    var = np.mean(grouped * grouped, axis=-1, keepdims=True, dtype=np.float32)
    normed = grouped * (np.float32(1.0) / np.sqrt(var + np.float32(eps)))
    return normed.reshape(shape)


def rms_norm(x_bits, w_raw_bits, eps: float, *, group: int | None = None) -> np.ndarray:
    """The ordinary Qwen4 RMS norm, pre-store (modeling:85-96): fp32
    `x * (1/sqrt(mean(x^2) + eps)) * (float32(1.0) + w)` -> float32."""
    x = bf16_to_f32(x_bits)
    w = bf16_to_f32(w_raw_bits)
    return _normed_f32(x, eps, group) * (np.float32(1.0) + w)


def rms_norm_gated(x_bits, w_raw_bits, gate_bits, eps: float) -> np.ndarray:
    """The gated GDN output norm (modeling:111-120): normalize in fp32, round to
    bf16, multiply by the raw bf16 `w` in fp32 and round to bf16, multiply by
    `sigmoid(gate)` in fp32 and round to bf16 -> uint16 bits."""
    x = bf16_to_f32(x_bits)
    w = bf16_to_f32(w_raw_bits)
    gate = bf16_to_f32(gate_bits)
    normed_bits = to_bf16_bits(_normed_f32(x, eps))
    weighted = np.float32(1.0) * bf16_to_f32(to_bf16_bits(w * bf16_to_f32(normed_bits)))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate))
    return to_bf16_bits(weighted * sig)


def vendor_norm(x_bits, w_passed_f32, eps: float, *, group: int | None = None) -> np.ndarray:
    """What a vendored gemma kernel computes for a passed weight: the kernel adds
    1 itself, so `x / rms * (1 + w_passed)` -> float32."""
    x = bf16_to_f32(x_bits)
    return _normed_f32(x, eps, group) * (np.float32(1.0) + np.asarray(w_passed_f32, dtype=np.float32))


def route(logits_f32, top_k: int, *, weights_bf16: bool = False) -> tuple:
    """Twin of the Qwen4 router (modeling:716-725): round the logits to bf16,
    softmax in fp32 (`exp(l - max) / sum`), take a stable top-k by
    `argsort(-p, kind="stable")` (value descending, lower index first),
    renormalize in fp32, and round the weights through bf16 when `weights_bf16`.
    Returns (ids int32 [T, k], weights float32 [T, k])."""
    logits = np.asarray(logits_f32, dtype=np.float32)
    shifted = to_bf16_bits(logits)
    l32 = bf16_to_f32(shifted).astype(np.float32)
    m = l32.max(axis=-1, keepdims=True)
    e = np.exp(l32 - m)
    p = e / e.sum(axis=-1, keepdims=True, dtype=np.float32)
    order = np.argsort(-p, axis=-1, kind="stable")[:, :top_k]
    rows = np.arange(p.shape[0])[:, None]
    w = p[rows, order]
    w = w / w.sum(axis=-1, keepdims=True, dtype=np.float32)
    if weights_bf16:
        w = bf16_to_f32(to_bf16_bits(w))
    return order.astype(np.int32), w.astype(np.float32)


def qsa_tile(q_bits, k_bits, v_bits, gate_bits, tokens, *, block_m: int, block_n: int) -> np.ndarray:
    """Twin of the vendored QSA main kernel's split-1 path (`qsa.py:97-224`).

    q [T, Hq, D], k/v [S, Hkv, D], gate [T, Hq, D] all bf16 bits; `tokens` is one
    int64 array of selected key positions per row. Per row and KV head the query
    heads `[h*group, (h+1)*group)` are zero-padded to `block_m` rows that are
    discarded at the store; the selected tokens run in tiles of `block_n`; scores
    are `(Q @ K^T) * D^-0.5 * log2(e)` in fp32 with one fp32 accumulation per
    query row (independent of block_m, so M8 and M16 are bitwise equal by
    construction); the online softmax uses exp2; `acc = acc * alpha + bf16(p) @ V`
    with fp32 accumulation and `l = l * alpha + sum(p)` over fp32 `p`; the output
    is `acc / l` rounded to bf16, times `sigmoid(gate)` in fp32, rounded to bf16.
    Returns uint16 [T, Hq, D]."""
    q = bf16_to_f32(q_bits).astype(np.float32)
    k = bf16_to_f32(k_bits).astype(np.float32)
    v = bf16_to_f32(v_bits).astype(np.float32)
    gate = bf16_to_f32(gate_bits).astype(np.float32)
    t, hq, d = q.shape
    hkv = k.shape[1]
    if v.shape != k.shape or gate.shape != q.shape:
        raise ValueError("qsa_tile needs matching shapes")
    group = hq // hkv
    if hq % hkv:
        raise ValueError("query heads must divide into kv heads")
    bm = layout.qsa_block_m(group, block_m)
    score_scale = np.float32(d ** -0.5 * LOG2E)
    out = np.zeros((t, hq, d), dtype=np.uint16)
    for r in range(t):
        sel = np.asarray(tokens[r], dtype=np.int64)
        for h in range(hkv):
            heads = q[r, h * group:(h + 1) * group]                 # [group, D]
            padded = np.zeros((bm, d), dtype=np.float32)
            padded[:heads.shape[0]] = heads
            keys = k[:, h]                                          # [S, D]
            vals = v[:, h]                                          # [S, D]
            keys_sel = keys[sel]                                    # [n_sel, D]
            # scores per padded query row, one explicit fp32 accumulation in d order
            # (the same order for every block_m, so M8 and M16 are bitwise equal)
            scores = np.zeros((bm, sel.shape[0]), dtype=np.float32)
            for dd in range(d):
                scores += padded[:, dd, None] * keys_sel[:, dd]
            scores *= score_scale
            m_run = np.full(bm, -np.float32(1.0e20), dtype=np.float32)
            l_run = np.zeros(bm, dtype=np.float32)
            acc = np.zeros((bm, d), dtype=np.float32)
            for j0 in range(0, sel.shape[0], block_n):
                cols = slice(j0, min(j0 + block_n, sel.shape[0]))
                tile = scores[:, cols]
                tile = np.where(np.isfinite(tile), tile, -np.float32(1.0e20))
                m_new = np.maximum(m_run, tile.max(axis=1))
                alpha = np.exp2(m_run - m_new)
                p = np.exp2(tile - m_new[:, None])
                acc = acc * alpha[:, None] \
                    + (bf16_to_f32(to_bf16_bits(p)) @ vals[sel[cols]]).astype(np.float32)
                l_run = l_run * alpha + p.sum(axis=1, dtype=np.float32)
                m_run = m_new
            inv = np.float32(1.0) / np.maximum(l_run, np.float32(1.0e-20))
            normalized = np.where((l_run > 0)[:, None], acc * inv[:, None], np.float32(0.0))
            normed_bits = to_bf16_bits(normalized[:heads.shape[0]])
            gated = bf16_to_f32(normed_bits) \
                * (np.float32(1.0) / (np.float32(1.0) + np.exp(-gate[r, h * group:(h + 1) * group])))
            out[r, h * group:(h + 1) * group] = to_bf16_bits(gated)
    return out

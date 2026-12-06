# SPDX-License-Identifier: Apache-2.0
# Transliterates the Apache-2.0 modeling of Qwen4Moe in transformers v5.26.0
# (third_party/transformers-5.26.0-qwen4_moe/transformers-v5.26.0-modeling_qwen4_moe.py,
# Copyright 2026 The Qwen Team and The HuggingFace Inc. team); modified: float64 numpy, no torch.
"""Float64 numpy formulas of the Qwen4 reference engine, one function per official op.

Every function mirrors the named lines of the vendored transformers 5.26.0 modeling in
float64 and nothing else: this module is the stateless formula layer the reference engine,
the oracle map and the parity harness all share. It runs on the Mac (numpy only, no torch,
no weights, no byte rules: dequantization consumes the codes point 1 already unpacked), it
never calls the Step reference (`ref_cpu`) for norms because the Step spec carries another
eps convention, and it reads the norm eps from the caller (the engine passes
`spec.rms_norm_eps`). Conventions from the decision record: the ordinary norm folds once in
float32 (`1.0 + w.float()`, modeling:95), the gated GDN norm multiplies by `w` as stored,
and the hyper-connection and PLE norms are grouped per stream width.
"""
import numpy as np

from slotstream_spark.model import mlx_ckpt
from slotstream_spark.model.families import ref_cpu


def bf16_values(bits) -> np.ndarray:
    """Stored bf16 bits (uint16, any shape) -> float64 values, via `mlx_ckpt.bf16_to_f32`."""
    return mlx_ckpt.bf16_to_f32(np.asarray(bits, dtype=np.uint16)).astype(np.float64)


def affine_values(q, scales, biases, group_size: int) -> np.ndarray:
    """The artifact value rule: uint8 codes [R, K] with uint16 bf16 scales and biases
    [R, K // group_size] -> float64 [R, K] of `q * scale + bias` (modeling of the affine
    kernels; the bit layout stays in point 1). ValueError on any shape or dtype mismatch."""
    q = np.asarray(q)
    scales = np.asarray(scales)
    biases = np.asarray(biases)
    if q.ndim != 2 or q.dtype != np.uint8:
        raise ValueError(f"q must be 2-D uint8 [R, K], got shape {q.shape} dtype {q.dtype}")
    r, k = q.shape
    if group_size <= 0 or k % group_size:
        raise ValueError(f"k ({k}) must be a positive multiple of group_size ({group_size})")
    g = k // group_size
    if scales.dtype != np.uint16 or scales.shape != (r, g):
        raise ValueError(f"scales must be uint16 [{r}, {g}], got {scales.shape} {scales.dtype}")
    if biases.dtype != np.uint16 or biases.shape != (r, g):
        raise ValueError(f"biases must be uint16 [{r}, {g}], got {biases.shape} {biases.dtype}")
    scale = np.repeat(bf16_values(scales), group_size, axis=-1)
    bias = np.repeat(bf16_values(biases), group_size, axis=-1)
    return q.astype(np.float64) * scale + bias


def fold_norm(w_bits) -> np.ndarray:
    """The ordinary norm fold in float32: stored bf16 bits -> `(1.0 + w.float()).float64`
    (modeling:91-96). The bf16 rounding of `1 + w` would collapse weights near zero; this
    one is the convention the fixture's fixed values pin."""
    w32 = mlx_ckpt.bf16_to_f32(np.asarray(w_bits, dtype=np.uint16))
    return (np.float32(1.0) + w32).astype(np.float64)


def rms_norm(x, w_folded, eps: float, group: int | None = None) -> np.ndarray:
    """`x / sqrt(mean(x^2) + eps) * w_folded` over the last axis, or over consecutive groups
    of `group` values when given (modeling:85-96 with `group_size`). float64 throughout."""
    x = np.asarray(x, dtype=np.float64)
    w_folded = np.asarray(w_folded, dtype=np.float64)
    if group is None:
        var = (x * x).mean(-1, keepdims=True)
        return x * (1.0 / np.sqrt(var + eps)) * w_folded
    shape = x.shape
    grouped = x.reshape(*shape[:-1], -1, group)
    var = (grouped * grouped).mean(-1, keepdims=True)
    normed = grouped * (1.0 / np.sqrt(var + eps))
    return normed.reshape(shape) * w_folded


def rms_norm_gated(x, w_raw, gate, eps: float) -> np.ndarray:
    """The GDN output norm: `w * x / sqrt(mean(x^2) + eps) * sigmoid(gate)`, the weight as
    stored with no plus one (modeling:111-120; the gate activation is sigmoid because
    `output_gate_type` resolves to it, modeling:495-497)."""
    x = np.asarray(x, dtype=np.float64)
    var = (x * x).mean(-1, keepdims=True)
    normed = x * (1.0 / np.sqrt(var + eps))
    return np.asarray(w_raw, dtype=np.float64) * normed * sigmoid(gate)


def l2norm(x, eps: float = 1e-6) -> np.ndarray:
    """`x / sqrt(sum(x^2) + eps)` over the last axis, the FLA-aligned l2norm of the GDN
    (modeling:236-239)."""
    x = np.asarray(x, dtype=np.float64)
    return x * (1.0 / np.sqrt((x * x).sum(-1, keepdims=True) + eps))


def sigmoid(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))


def silu(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x * sigmoid(x)


def softplus(x) -> np.ndarray:
    """`log1p(exp(x))`, the identity above torch's threshold of 20 (F.softplus default)."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x > 20.0, x, np.log1p(np.exp(x)))


def causal_conv(x_new, state, w, dilation: int) -> tuple:
    """Causal depthwise convolution in the official cross-correlation orientation
    (modeling:136-177, `F.conv1d` with left padding): `x_new` [T, C] over `state` [S, C]
    with taps `w` [C, K]; S = (K - 1) * dilation. `y[t] = sum_j w[:, j] *
    concat(state, x_new)[t + S - (K - 1 - j) * dilation]`, so the newest input meets
    `w[:, K - 1]`. Returns `(y [T, C], new_state [S, C])`, the last S rows of the concat."""
    x_new = np.asarray(x_new, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    t, c = x_new.shape
    k = w.shape[1]
    s = (k - 1) * dilation
    if state.shape != (s, c):
        raise ValueError(f"state must be [{s}, {c}], got {state.shape}")
    if w.shape[0] != c or w.ndim != 2:
        raise ValueError(f"taps must be [{c}, K], got {w.shape}")
    xx = np.concatenate([state, x_new], axis=0)
    y = np.zeros((t, c), dtype=np.float64)
    for j in range(k):
        idx = np.arange(t) + s - (k - 1 - j) * dilation
        valid = idx >= 0
        y[valid] += xx[idx[valid]] * w[:, j][None, :]
    return y, xx[t:t + s]


def gdn_qk(q, k, value_heads: int) -> tuple:
    """Repeat each key head `value_heads // Hk` times consecutively, l2norm both, scale the
    queries by `Dk^-0.5` (modeling:404-420, the head preparation both official kernels do
    in float32; here float64). q, k [T, Hk, Dk] -> (q, k) [T, Hv, Dk]."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    hk = q.shape[1]
    if value_heads % hk:
        raise ValueError(f"value_heads {value_heads} is not a multiple of key heads {hk}")
    rep = value_heads // hk
    q = np.repeat(q, rep, axis=1)
    k = np.repeat(k, rep, axis=1)
    scale = q.shape[-1] ** -0.5
    return l2norm(q) * scale, l2norm(k)


def gdn_decay(a, a_log, dt_bias) -> np.ndarray:
    """`-exp(A_log) * softplus(a + dt_bias)`, the per-token decay in log space
    (modeling:561; A_log and dt_bias enter as raw stored weights)."""
    a = np.asarray(a, dtype=np.float64)
    a_log = np.asarray(a_log, dtype=np.float64)
    dt_bias = np.asarray(dt_bias, dtype=np.float64)
    return -np.exp(a_log) * softplus(a + dt_bias)


def gdn_recurrent(state, q, k, v, g, beta) -> tuple:
    """The recurrent gated delta rule, one token at a time (modeling:432-443): decay the
    state by `exp(g)`, read `kv = k^T S`, write the delta update
    `S += outer(k, (v - kv) * beta)`, read `out = q^T S`. state [Hv, Dk, Dv], q and k
    [T, Hv, Dk] (already repeated, l2normed and scaled), v [T, Hv, Dv], g and beta
    [T, Hv] -> (out [T, Hv, Dv], state)."""
    state = np.array(state, dtype=np.float64, copy=True)
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    outs = []
    for t in range(q.shape[0]):
        state = state * np.exp(g[t])[:, None, None]
        kv = (state * k[t][:, :, None]).sum(axis=1)
        delta = (v[t] - kv) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        outs.append((state * q[t][:, :, None]).sum(axis=1))
    return np.stack(outs, axis=0), state


# --- rotary embeddings, indexer selection and sparse attention ------------------------------
# Text positions make the official mrope recomposition a no-op: the three position axes are
# equal, so every grid reads the same frequencies (modeling:1083, 1092-1101, 1629-1639), and
# the tables are the plain default ones with no llama3 scaling.

def rope_tables(positions, rotary_dim: int, theta: float) -> tuple:
    """fp64 (cos, sin) [T, rotary_dim] at the given text positions, the HF `cat(freqs, freqs)`
    layout, from `ref_cpu.rope_tables` over `ref_cpu.rope_inv_freq` (default rope type,
    modeling:1059-1077)."""
    return ref_cpu.rope_tables(positions, ref_cpu.rope_inv_freq(rotary_dim, theta))


def rope(x, cos, sin) -> np.ndarray:
    """Rotate the first cos-width dims of every head: x [T, H, D] -> [T, H, D]
    (modeling:1254-1289) through `ref_cpu.apply_rope` on the [H, T, D] transpose."""
    x = np.asarray(x, dtype=np.float64)
    cos = np.asarray(cos, dtype=np.float64)
    sin = np.asarray(sin, dtype=np.float64)
    transposed = np.swapaxes(x, 0, 1)
    rot = cos.shape[-1]
    cos_b = cos[None, :, :]
    sin_b = sin[None, :, :]
    rotated = ref_cpu.apply_rope(transposed[..., :rot], cos_b, sin_b)
    return np.swapaxes(np.concatenate([rotated, transposed[..., rot:]], axis=-1), 0, 1)


def compress_group_key(raw, k_norm_folded, eps: float, cos_start, sin_start) -> np.ndarray:
    """One indexer key group: the float64 mean over the `ratio` raw keys, the plain rms norm
    with the indexer layernorm, then rope at the group's first position (modeling:1343-1348).
    raw [ratio, Di] -> [Di]."""
    raw = np.asarray(raw, dtype=np.float64)
    mean = raw.mean(axis=0)
    normed = rms_norm(mean[None, :], k_norm_folded, eps)
    return rope(normed[:, None, :], np.asarray(cos_start)[None, :],
                np.asarray(sin_start)[None, :])[0, 0]


def indexer_scores(q, keys) -> np.ndarray:
    """relu(q @ keys^T) summed over the indexer heads, scaled by Di^-0.5
    (modeling:1356-1357). q [Hi, Di], keys [G, Di] -> [G]."""
    q = np.asarray(q, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.float64)
    return np.maximum(q @ keys.T, 0.0).sum(axis=0) / np.sqrt(q.shape[-1])


def select_tokens(p: int, scores, ratio: int, budget: int) -> np.ndarray:
    """The QSA selection for one query at position p (modeling:1182-1244, the mask step after
    the 5.19.0 sibling's inline construction, assumption A4): only the `complete = (p + 1) //
    ratio` complete groups are candidates, the top `min(budget // ratio, complete)` groups by
    a stable descending score sort (ties keep the lower group id) contribute all their tokens,
    and the incomplete tail `ratio * complete .. p` joins outside the budget. Returns int64
    ascending."""
    scores = np.asarray(scores, dtype=np.float64)
    complete = (p + 1) // ratio
    top = min(budget // ratio, complete)
    ids = np.zeros(0, dtype=np.int64)
    if top > 0:
        groups = np.sort(np.argsort(-scores[:complete], kind="stable")[:top])
        ids = (groups[:, None] * ratio + np.arange(ratio)[None, :]).reshape(-1).astype(np.int64)
    tail = np.arange(ratio * complete, p + 1, dtype=np.int64)
    return np.sort(np.concatenate([ids, tail]))


def sparse_attention(q, keys, values, tokens, scaling: float) -> np.ndarray:
    """One query position against the selected keys (modeling:1362-1396 with the boolean
    top-k mask): q [Hq, Dh], keys and values [Hkv, S, Dh], tokens the allowed key positions,
    `scaling` Dh^-0.5 -> [Hq, Dh]. The key heads are repeated to Hq first
    (`ref_cpu.repeat_kv`) and the mask is [1, 1, S], true only at `tokens`."""
    q = np.asarray(q, dtype=np.float64)[:, None, :]
    keys = np.asarray(keys, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n_rep = q.shape[0] // keys.shape[0]
    keys = ref_cpu.repeat_kv(keys, n_rep)
    values = ref_cpu.repeat_kv(values, n_rep)
    mask = np.zeros((1, 1, keys.shape[-2]), dtype=bool)
    mask[0, 0, np.asarray(tokens, dtype=np.int64)] = True
    return ref_cpu.attention(q, keys, values, mask=mask, scaling=scaling)[:, 0, :]


# --- hyper-connections, PLE gate, router, SwiGLU and MoE combine -----------------------------

def hc_mix(hyper, w_norm_folded, w_down, w_up, n: int, eps: float) -> tuple:
    """The hyper-connection input mix (modeling:1509-1515): the grouped norm over each stream
    width, the low-rank mix `sigmoid(w_up @ silu(w_down @ normed / n))`, and the mean over the
    n streams of mix times normed. hyper [T, n * H] -> (mixed [T, H], normed [T, n * H])."""
    hyper = np.asarray(hyper, dtype=np.float64)
    width = hyper.shape[-1] // n
    normed = rms_norm(hyper, w_norm_folded, eps, group=width)
    inner = silu(normed @ np.asarray(w_down, dtype=np.float64).T / n)
    mix = sigmoid(inner @ np.asarray(w_up, dtype=np.float64).T)
    mixed = (mix.reshape(-1, n, width) * normed.reshape(-1, n, width)).mean(axis=1)
    return mixed, normed


def hc_inject_weights(normed, w_inject, n: int) -> np.ndarray:
    """The residual write gates: `2 * sigmoid(w_inject @ normed / n)` (modeling:1518).
    normed [T, n * H], w_inject [n, n * H] -> [T, n]."""
    normed = np.asarray(normed, dtype=np.float64)
    return 2.0 * sigmoid(normed @ np.asarray(w_inject, dtype=np.float64).T / n)


def hc_inject(hyper, out, weights) -> np.ndarray:
    """hyper + the stream-major flatten of `out` times each stream's weight
    (modeling:1564-1565): index [t, s * H + h] gains out[t, h] * weights[t, s].
    hyper [T, n * H], out [T, H], weights [T, n] -> [T, n * H]."""
    hyper = np.asarray(hyper, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = hyper.shape[-1] // out.shape[-1]
    injection = (out[:, None, :] * weights[:, :, None]).reshape(hyper.shape)
    return hyper + injection


def ple_gate(key_normed, query_normed) -> np.ndarray:
    """The PLE gate: the per-stream dot scaled by H^-0.5, then the signed square root with
    the 1e-6 clamp (modeling:981-982). key/query [T, n, H] -> [T, n, 1]."""
    key_normed = np.asarray(key_normed, dtype=np.float64)
    query_normed = np.asarray(query_normed, dtype=np.float64)
    d = (key_normed * query_normed).sum(-1, keepdims=True) / np.sqrt(key_normed.shape[-1])
    return np.sqrt(np.maximum(np.abs(d), 1e-6)) * np.sign(d)


def router_topk(logits, k: int) -> tuple:
    """fp64 softmax, stable descending top k, renormalised over the k, no bf16 cast (the
    deliberate departure from modeling:716-725, D1 of the plan). logits [E] -> (ids [k] in
    rank order, weights [k])."""
    logits = np.asarray(logits, dtype=np.float64)
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    order = np.argsort(-probs, kind="stable")[:k]
    weights = probs[order]
    weights = weights / weights.sum()
    return order.astype(np.int64), weights


def swiglu(x, gate, up, down) -> np.ndarray:
    """`down @ (silu(x @ gate^T) * (x @ up^T))` (modeling:662-664, 698-700; both projections
    stored [I, H], down [H, I], no limits for Qwen4)."""
    x = np.asarray(x, dtype=np.float64)
    g = silu(x @ np.asarray(gate, dtype=np.float64).T)
    u = x @ np.asarray(up, dtype=np.float64).T
    return (g * u) @ np.asarray(down, dtype=np.float64).T


def moe_combine(outputs: dict, ids, weights) -> np.ndarray:
    """Sum `weight * output` in ascending expert id (modeling:692-702, the official
    `index_add_` accumulation order, in fp64 per D1). outputs {expert: [H]}, ids and weights
    aligned."""
    ids = np.asarray(ids, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    out = np.zeros_like(next(iter(outputs.values())))
    for i in np.argsort(ids, kind="stable"):
        out = out + weights[int(i)] * outputs[int(ids[i])]
    return out

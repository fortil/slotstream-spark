"""NumPy fp64 reference of the STEP37 ops (plan v2 step 7, the MF3a `ref_cpu` backend).

Conventions are the official `modeling_step3p7.py` ones, frozen in the spec:

- RMSNorm multiplies by `(weight + 1)` with eps 1e-5 (`official_plus_one`: weights are stored
  WITHOUT the +1 and the layer adds it);
- SwiGLU clamps the silu output at `max=limit` and `up` to `[-limit, limit]`, only in the layers
  that set a limit (43/44: 7.0 routed, 16.0 shared);
- the decoder layer adds the shared expert and the routed sum, both fed the SAME post-attention
  normed states: `ffn = moe(x) + shared(x)`;
- the router takes sigmoid in full precision, selects top-8 by (probability + bias), renormaliz
  es the selection (no all-expert normalisation) and scales by 3.0.

Everything takes and returns float64 numpy arrays. The routed sum runs in router rank order; the
official loop accumulates by expert id through `index_add_` whose order is unspecified - in fp64
the order is immaterial, which is the point of running the reference in double precision.
"""
import numpy as np

from . import STEP37

RMS_EPS = 1e-5


def rms_norm(x64: np.ndarray, w_raw64: np.ndarray) -> np.ndarray:
    """x [., H] fp64 and the STORED norm (without +1) -> the official normed output."""
    x64 = np.asarray(x64, dtype=np.float64)
    var = (x64 * x64).mean(-1, keepdims=True)
    return x64 * (np.asarray(w_raw64, dtype=np.float64) + 1.0) / np.sqrt(var + RMS_EPS)


def unpack_codes6(words32: np.ndarray) -> np.ndarray:
    """int32 [R, K*6//32] -> uint8 [R, K]; the two MLX word crossings at shifts 30 and 28."""
    words = np.asarray(words32, dtype=np.int32)
    r, total = words.shape
    kk = np.arange((total * 32) // 6)
    j6 = 6 * kk
    wi, sh = j6 >> 5, j6 & 31
    w0 = words[:, wi]
    out = np.empty((r, kk.size), dtype=np.uint8)
    plain = ~((sh == 30) | (sh == 28))
    out[:, plain] = (w0[:, plain] >> sh[plain]) & 63
    m = sh == 30
    out[:, m] = ((w0[:, m] >> 30) & 3) | ((words[:, wi[m] + 1] & 15) << 2)
    m = sh == 28
    out[:, m] = ((w0[:, m] >> 28) & 15) | ((words[:, wi[m] + 1] & 3) << 4)
    return out


def halves_to_f64(words32: np.ndarray) -> np.ndarray:
    """int32 [R, G//2] of bf16 halves packed two per word -> float64 [R, G]."""
    w = np.asarray(words32, dtype=np.uint32)
    out = np.empty((w.shape[0], w.shape[1] * 2), dtype=np.float64)
    out[:, 0::2] = ((w & 0xFFFF) << 16).view(np.float32)
    out[:, 1::2] = (w >> 16 << 16).view(np.float32)
    return out


def dequant_record(rec_words32: np.ndarray, spec=STEP37) -> dict:
    """One int32 record -> {proj: (q uint8 [rows, k], w float64 [rows, k])} for gate/up/down."""
    rec = np.asarray(rec_words32, dtype=np.int32).reshape(-1)
    out = {}
    for proj, rows, kdim in (("gate", spec.moe_intermediate, spec.hidden_size),
                             ("up", spec.moe_intermediate, spec.hidden_size),
                             ("down", spec.hidden_size, spec.moe_intermediate)):
        gs = spec.group_size
        woff = spec.expert_record.piece(proj, "weight")[0] // 4
        soff = spec.expert_record.piece(proj, "scales")[0] // 4
        boff = spec.expert_record.piece(proj, "biases")[0] // 4
        wl = rows * kdim * 6 // 32
        gl = rows * (kdim // gs) // 2
        q = unpack_codes6(rec[woff:woff + wl].reshape(rows, wl // rows))
        s = halves_to_f64(rec[soff:soff + gl].reshape(rows, gl // rows))
        b = halves_to_f64(rec[boff:boff + gl].reshape(rows, gl // rows))
        out[proj] = (q, q.astype(np.float64) * np.repeat(s, gs, axis=-1)
                     + np.repeat(b, gs, axis=-1))
    return out


def silu(x64: np.ndarray) -> np.ndarray:
    return x64 / (1.0 + np.exp(-x64))


def mlp(x64: np.ndarray, w64: dict, limit: float = 0.0) -> np.ndarray:
    """gate/up/down float64 [rows, k] -> the official SwiGLU block with the optional clamp."""
    g = silu(w64["gate"] @ x64)
    u = w64["up"] @ x64
    if limit > 0.0:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    return w64["down"] @ (g * u)


def router_weights(x64: np.ndarray, wr64: np.ndarray, bias64: np.ndarray,
                   top_k: int = STEP37.top_k, scaling: float = STEP37.router_scaling) -> tuple:
    """fp64 mirror of the official `router_bias_func`: sigmoid of the gate logits, SELECTION
    by (probability + bias), weights = the selected raw probabilities renormalised over the
    top-k (no all-expert normalisation) and scaled. Stable ordering on ties keeps the scan
    order deterministic. Returns (int64 indices [top_k], float64 weights [top_k])."""
    logits = np.asarray(wr64, dtype=np.float64) @ x64
    p = 1.0 / (1.0 + np.exp(-logits))
    sel = p + np.asarray(bias64, dtype=np.float64)
    idx = np.argsort(-sel, kind="stable")[:top_k]
    w = p[idx]
    w = w / (w.sum() + 1e-20) * scaling
    return idx.astype(np.int64), w


def moe_ffn(x64: np.ndarray, records_w64: dict, router_w64: np.ndarray, bias64: np.ndarray,
            shared_w64: dict, limit: float = 0.0, shared_limit: float = 0.0) -> np.ndarray:
    """The official FFN of a MoE layer: routed sum + shared expert, one shared input."""
    idx, w = router_weights(x64, router_w64, bias64)
    out = np.zeros_like(x64, dtype=np.float64)
    for rank, e in enumerate(idx):
        out += w[rank] * mlp(x64, records_w64[int(e)], limit)
    out += mlp(x64, shared_w64, shared_limit)
    return out


# --- attention (plan v2 step 8; the official Step3p7Attention semantics) --------------------
# q_norm/k_norm (Gemma per-head RMSNorm, +1 convention) BEFORE rope; the attention gate is
# PER HEAD, applied to the head's whole head_dim vector AFTER attention (sigmoid(g_proj x));
# rope rotates the first `partial * head_dim` dims (full layers: 0.5 x 128 = 64, theta
# 5,000,000; sliding layers: full 128, theta 10,000 - BOTH carry the llama3 scaling,
# verified against the official rotary embedding).

def unpack_codes8(words32: np.ndarray) -> np.ndarray:
    """int32 [R, K//4] resident words -> uint8 codes [R, K], one byte per element."""
    w = np.asarray(words32, dtype=np.uint32)
    out = np.empty((w.shape[0], w.shape[1] * 4), dtype=np.uint8)
    for j in range(4):
        out[:, j::4] = (w >> (8 * j)) & 0xFF
    return out


def dequant_affine8(qwords32: np.ndarray, s64: np.ndarray, b64: np.ndarray,
                    gs: int = STEP37.group_size) -> np.ndarray:
    """Resident 8-bit g64 words + float64 scales/biases [rows, groups] -> float64 [rows, k]."""
    q = unpack_codes8(qwords32).astype(np.float64)
    return q * np.repeat(s64, gs, axis=-1) + np.repeat(b64, gs, axis=-1)


def rope_inv_freq(dim_rotary: int, theta: float, llama3=None) -> np.ndarray:
    """Per-frequency base values over dim_rotary (the rotated width); llama3 =
    (factor, original_max_position_embeddings, low_freq_factor, high_freq_factor) applies the
    official three-branch wavelength rule."""
    d = np.arange(0, dim_rotary, 2, dtype=np.float64) / dim_rotary
    inv = 1.0 / (theta ** d)
    if llama3:
        factor, orig, low, high = llama3
        wl = 2.0 * np.pi / inv
        low_w, high_w = orig / low, orig / high
        smooth = (orig / wl - low) / (high - low)   # only consumed inside the middle band
        inv = np.where(wl < high_w, inv,
                       np.where(wl > low_w, inv / factor,
                                (1.0 - smooth) * inv / factor + smooth * inv))
    return inv


def rope_tables(positions, inv_freq: np.ndarray) -> tuple:
    """fp64 (cos, sin) [T, dim_rotary]; each frequency spans two adjacent columns, the HF
    `cat(freqs, freqs)` layout that rotate_half pairs."""
    ang = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    ang = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang), np.sin(ang)


def apply_rope(x64: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x [..., T, D]: rotate the first cos-width dims (HF rotate_half), pass the rest through."""
    rot = cos.shape[-1]
    xr, xp = x64[..., :rot], x64[..., rot:]
    half = rot // 2
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rh * sin, xp], axis=-1)


def attention(q64: np.ndarray, k64: np.ndarray, v64: np.ndarray, mask=None,
              scaling: float | None = None) -> np.ndarray:
    """q [Hq, T, D], k/v [Hkv, S, D] already repeated to Hq; fp64 softmax with the causal or
    sliding mask (True where a position may attend)."""
    scaling = 1.0 / np.sqrt(q64.shape[-1]) if scaling is None else scaling
    scores = (q64 * scaling) @ np.swapaxes(k64, -1, -2)
    if mask is not None:
        # the mask must be scores-shaped up to leading 1s (head broadcast only); a [T, S] mask
        # against [B, T, S] scores would silently broadcast across the batch dim
        mask = np.asarray(mask)
        if mask.ndim != scores.ndim or mask.shape[-2:] != scores.shape[-2:] \
                or any(m not in (1, s) for m, s in zip(mask.shape[:-2], scores.shape[:-2])):
            raise ValueError(f"mask {mask.shape} does not match scores {scores.shape}")
        scores = np.where(mask, scores, -np.inf)
    scores -= scores.max(-1, keepdims=True)
    w = np.exp(scores)
    w /= w.sum(-1, keepdims=True)
    return w @ v64


def repeat_kv(kv64: np.ndarray, n_rep: int) -> np.ndarray:
    """[Hkv, S, D] -> [Hkv * n_rep, S, D]; q head h reads kv head h // n_rep (HF layout)."""
    return np.repeat(kv64, n_rep, axis=0)


def causal_mask(t: int, s: int, window: int | None = None) -> np.ndarray:
    """True where query t may attend key s: causal, or sliding-window causal. Returns [1, T, S]
    (one explicit head axis so it cannot broadcast across batch by accident)."""
    pos = np.arange(t)[:, None] - np.arange(s)[None, :]
    m = pos >= 0
    if window is not None:
        m &= pos < window
    return m[None, :, :]

# SPDX-License-Identifier: Apache-2.0
# Portions derived from the Qwen3.8-Flash-Next vendored qsa decode pattern (gather + inline
# softmax over a single query row); modified for Step-3.7: GQA 8 groups with 64/96 heads, a
# per-head sigmoid gate applied to the whole head output, and a contiguous prefix or a 512-wide
# ring KV with modular indices.
"""STEP37 attention: decode (one query row) and chunked prefill (tl.dot tiles), fp32 online
softmax.

Semantics (the official Step3p7Attention, frozen in the spec): q and k arrive POST q_norm/k_norm
and POST rope (those run before the cache write, so the kernels see cache-ready values), v is
untouched, scores use head_dim**-0.5 scaling, and the per-head attention gate multiplies the
head's output by sigmoid(gate_h) before the o_proj (which is the resident 8-bit path, not part
of these kernels).

`attn_decode` reads a contiguous KV [pos_max, kv_heads, 128]: the visible window is the rows
`start .. start+visible` (full attention: start = 0, visible = pos + 1). `WINDOW=512` switches
to the sliding ring: the same rows addressed by `(start + s) % 512`, so the launch shape and
the load pattern never depend on the absolute position and a HIPGraph replays for every step.
The online softmax runs in fp32 over position blocks in a fixed order, so a row's bits depend
only on its q and the cache rows it reads.

`attn_prefill` runs one prompt chunk of T rows starting at absolute position pos0: query row t
sees the keys in `(pos0 + t - window, pos0 + t]`. Full attention reads the contiguous rows
0..pos0+T-1. The sliding window rides on the mask; the cache layout is chosen by `cache_ring`:
a linear full-history cache for prefill chunks (the ring cannot serve a chunk - its own writes
would collide with the old keys its early queries still need, whose slots are the same
`(position) % 512` the chunk writes for its future positions), or the decode ring row
`(absolute position) % 512` when a caller manages the ring the way decode does. Keys are
scanned in one
fixed order from `lo` (0 for full; the tile's own window start for sliding), masked
scores are exactly -inf, and a fully masked block leaves the running max and sum untouched
(exp(-inf) = 0, alpha = 1), so a row's value depends only on its own q, its gate and the cache
rows it reads. One ulp-level exception is known and measured: when the other rows of a tile
flip between padded and live, the masked lanes enter the MMA tree as exact zeros whose sign can
leak through exact-cancellation lanes (~2.5 fp32 ulps, three orders under the contract gate).
"""
import torch
import triton
import triton.language as tl

from .gemv_affine import _note
from . import tuning

HEAD_DIM = 128
BLOCK_H = 16
BLOCK_S = 128
BLOCK_M = 64   # prefill query rows per tile (== BLOCK_N so the first scanned key block always
BLOCK_N = 64   # holds a visible key for every live row in a sliding chunk: no -inf/-inf lane)


@triton.jit
def _attn_decode(q_ptr, k_ptr, v_ptr, gate_ptr, out_ptr, start, visible,
                 HKV: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr, WINDOW: tl.constexpr,
                 BH: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    heads = pid * BH + tl.arange(0, BH)
    hm = heads < HQ
    d = tl.arange(0, D)
    kv_head = heads // (HQ // HKV)
    q = tl.load(q_ptr + heads[:, None] * D + d[None, :], mask=hm[:, None], other=0.0).to(tl.float32)
    scaling = 1.0 / float(D) ** 0.5     # a compile-time constant (head_dim is constexpr)
    acc = tl.zeros((BH, D), dtype=tl.float32)
    m_i = tl.full((BH,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BH,), dtype=tl.float32)
    for s0 in range(0, visible, BS):
        s = s0 + tl.arange(0, BS)
        sm = s < visible
        if WINDOW > 0:
            row = (start + s) % WINDOW
        else:
            row = start + s
        base = (row * HKV + kv_head[:, None]) * D            # [BH, BS] row starts
        kp = k_ptr + base[:, :, None] + d[None, None, :]     # [BH, BS, D]
        k = tl.load(kp, mask=sm[None, :, None], other=0.0).to(tl.float32)
        sc = tl.sum(q[:, None, :] * k, axis=2) * scaling                     # [BH, BS]
        sc = tl.where(sm[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])                                      # masked lanes -> 0
        v = tl.load(v_ptr + base[:, :, None] + d[None, None, :],
                    mask=sm[None, :, None], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v, axis=1)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    acc = acc / l_i[:, None]
    gate = tl.load(gate_ptr + heads, mask=hm, other=0.0)
    acc = acc / (1.0 + tl.exp(-gate[:, None])) * tl.where(hm[:, None], 1.0, 0.0)
    tl.store(out_ptr + heads[:, None] * D + d[None, :], acc, mask=hm[:, None])


def attn_decode(q, k_cache, v_cache, gate, out, start: int, visible: int, *,
                num_kv_heads: int = 8, window: int = 0) -> torch.Tensor:
    """q bf16 [HQ, 128] (post norm+rope) · k_cache/v_cache bf16 [pos_max, HKV, 128] · gate fp32
    [HQ] (the g_proj logits, pre-sigmoid) · out fp32 [HQ, 128] (post gate) -> out.
    The visible rows are `start .. start+visible` (ring mode: `window=512` addresses them
    modulo 512). `visible` must be >= 1; row layout per HF: query head h reads kv head
    h // (HQ // HKV)."""
    if window not in (0, 512):
        raise ValueError("window must be 0 (contiguous prefix) or 512 (the sliding ring)")
    hq, d = q.shape
    if q.dtype != torch.bfloat16 or q.dim() != 2 or d != HEAD_DIM or not q.is_contiguous():
        raise ValueError("q must be contiguous bf16 [HQ, 128]")
    if hq not in (64, 96) or hq % num_kv_heads:
        raise ValueError(f"HQ={hq} must be 64 or 96 and a multiple of HKV={num_kv_heads}")
    for name, c in (("k_cache", k_cache), ("v_cache", v_cache)):
        if c.dtype != torch.bfloat16 or c.dim() != 3 or c.shape[1:] != (num_kv_heads, HEAD_DIM) \
                or not c.is_contiguous():
            raise ValueError(f"{name} must be contiguous bf16 [pos_max, {num_kv_heads}, 128]")
    if gate.dtype != torch.float32 or gate.shape != (hq,) or not gate.is_contiguous():
        raise ValueError("gate must be contiguous fp32 [HQ]")
    if out.dtype != torch.float32 or out.shape != (hq, HEAD_DIM) or not out.is_contiguous():
        raise ValueError("out must be contiguous fp32 [HQ, 128]")
    if not 1 <= visible <= (window if window else k_cache.shape[0]) \
            or (window and visible > window) or start < 0:
        raise ValueError(f"invalid start/visible {start}/{visible} for window {window}")
    if not window and start + visible > k_cache.shape[0]:
        raise ValueError("contiguous read past the cache end")
    h = _attn_decode[(triton.cdiv(hq, BLOCK_H),)](
        q, k_cache, v_cache, gate, out, start, visible,
        HKV=num_kv_heads, HQ=hq, D=HEAD_DIM, WINDOW=window,
        BH=BLOCK_H, BS=BLOCK_S, num_warps=4)
    _note("attn_decode", h)
    return out


@triton.jit
def _attn_prefill(q_ptr, k_ptr, v_ptr, gate_ptr, out_ptr, pos0, t_len,
                  HKV: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
                  WINDOW: tl.constexpr, RING: tl.constexpr, BM: tl.constexpr,
                  BN: tl.constexpr):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)                 # local query rows of this tile
    rm = rows < t_len
    d = tl.arange(0, D)
    q = tl.load(q_ptr + rows[:, None] * (HQ * D) + h * D + d[None, :],
                mask=rm[:, None], other=0.0)             # bf16 [BM, D]
    kv_head = h // (HQ // HKV)
    hi = pos0 + t_len                                    # first absolute key NOT visible
    # every row of THIS tile sits at or before pos0 + (pid_m + 1) * BM - 1, so keys at or
    # beyond pos0 + (pid_m + 1) * BM are masked for the whole tile; scanning them is a
    # no-op (a fully masked block leaves the online softmax untouched), so capping hi by
    # tile is bit-identical and skips the quadratic tail that grows with the chunk
    hi = min(hi, pos0 + (pid_m + 1) * BM)
    if WINDOW > 0:
        # per-TILE lo: this tile's first row (pid_m * BM) sees nothing older than its own
        # window start, so with BM <= BN the first scanned block always holds a visible key
        # for every live row - no -inf-minus--inf lane, hence no NaN in the online softmax
        lo = tl.maximum(pos0 + pid_m * BM - WINDOW + 1, 0)
    else:
        lo = 0
    scaling = 1.0 / float(D) ** 0.5
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    for n0 in range(lo, hi, BN):
        keys = n0 + tl.arange(0, BN)                     # absolute key positions
        km = keys < hi
        if RING:
            krow = keys % WINDOW
        else:
            krow = keys
        kp = k_ptr + krow[:, None] * (HKV * D) + kv_head * D + d[None, :]
        k = tl.load(kp, mask=km[:, None], other=0.0)     # bf16 [BN, D]
        sc = tl.dot(q, tl.trans(k)) * scaling            # fp32 [BM, BN]
        qpos = pos0 + rows
        valid = (keys[None, :] <= qpos[:, None]) & km[None, :] & rm[:, None]
        if WINDOW > 0:
            valid = valid & (keys[None, :] > qpos[:, None] - WINDOW)
        sc = tl.where(valid, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])                  # masked lanes -> exactly 0
        vp = v_ptr + krow[:, None] * (HKV * D) + kv_head * D + d[None, :]
        v = tl.load(vp, mask=km[:, None], other=0.0)     # bf16 [BN, D]
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new
    acc = acc / l_i[:, None]
    gate = tl.load(gate_ptr + rows * HQ + h, mask=rm, other=0.0)
    acc = acc / (1.0 + tl.exp(-gate[:, None]))
    tl.store(out_ptr + rows[:, None] * (HQ * D) + h * D + d[None, :], acc, mask=rm[:, None])


def attn_prefill(q, k_cache, v_cache, gate, out, pos0: int, *,
                 num_kv_heads: int = 8, window: int = 0,
                 cache_ring: bool | None = None) -> torch.Tensor:
    """q bf16 [T, HQ, 128] (post norm+rope, absolute positions pos0..pos0+T-1) · k_cache/v_cache
    bf16 [pos_max, HKV, 128] · gate fp32 [T, HQ] (the g_proj logits, pre-sigmoid) · out fp32
    [T, HQ, 128] (post gate) -> out. Full attention (window=0) reads the contiguous rows
    0..pos0+T-1. Sliding window (window=512) masks the keys to `(pos0 + t - 512, pos0 + t]` and
    addresses them through `cache_ring`: True reads the ring row `(absolute position) % 512`
    (the DECODE cache layout - valid for one decode position at a time, NEVER for a prefill
    chunk, whose own writes would collide with the old keys its early queries still need;
    OPT-IN ONLY - the default is the linear prefill layout);
    False (the PREFILL layout) reads the linear rows 0..pos0+T-1 of a full-history cache. Row
    layout per HF: query head h reads kv head h // (HQ // HKV)."""
    if window not in (0, 512):
        raise ValueError("window must be 0 (contiguous prefix) or 512 (the sliding ring)")
    if cache_ring is None:
        cache_ring = False   # fail-closed default: the ring is opt-in, never a chunk default
    t_len, hq, d = q.shape
    if cache_ring and not window:
        raise ValueError("cache_ring needs window=512 (no modulo without a window)")
    if not cache_ring and window and pos0 + t_len > k_cache.shape[0]:
        raise ValueError("linear windowed read past the cache end")
    if q.dtype != torch.bfloat16 or q.dim() != 3 or d != HEAD_DIM or not q.is_contiguous():
        raise ValueError("q must be contiguous bf16 [T, HQ, 128]")
    if hq not in (64, 96) or hq % num_kv_heads:
        raise ValueError(f"HQ={hq} must be 64 or 96 and a multiple of HKV={num_kv_heads}")
    if cache_ring and k_cache.shape[0] < window:
        raise ValueError("the ring cache must hold at least the window rows")
    for name, c in (("k_cache", k_cache), ("v_cache", v_cache)):
        if c.dtype != torch.bfloat16 or c.dim() != 3 or c.shape[1:] != (num_kv_heads, HEAD_DIM) \
                or not c.is_contiguous():
            raise ValueError(f"{name} must be contiguous bf16 [pos_max, {num_kv_heads}, 128]")
    if gate.dtype != torch.float32 or tuple(gate.shape) != (t_len, hq) or not gate.is_contiguous():
        raise ValueError("gate must be contiguous fp32 [T, HQ]")
    if out.dtype != torch.float32 or tuple(out.shape) != (t_len, hq, HEAD_DIM) \
            or not out.is_contiguous():
        raise ValueError("out must be contiguous fp32 [T, HQ, 128]")
    if pos0 < 0 or t_len < 1:
        raise ValueError(f"invalid pos0/t_len {pos0}/{t_len}")
    if not cache_ring and pos0 + t_len > k_cache.shape[0]:
        raise ValueError("contiguous read past the cache end")
    cfg = tuning.attn_prefill_config()
    h = _attn_prefill[(triton.cdiv(t_len, BLOCK_M), hq)](
        q, k_cache, v_cache, gate, out, pos0, t_len,
        HKV=num_kv_heads, HQ=hq, D=HEAD_DIM, WINDOW=window, RING=bool(cache_ring),
        BM=BLOCK_M, BN=BLOCK_N,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    _note("attn_prefill", h)
    return out

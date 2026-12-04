# SPDX-License-Identifier: Apache-2.0
# Portions derived from the Qwen3.8-Flash-Next vendored qsa decode pattern (gather + inline
# softmax over a single query row); modified for Step-3.7: GQA 8 groups with 64/96 heads, a
# per-head sigmoid gate applied to the whole head output, and a contiguous prefix or a 512-wide
# ring KV with modular indices.
"""Decode attention for STEP37: one query row against the KV, fp32 online softmax.

Semantics (the official Step3p7Attention, frozen in the spec): q and k arrive POST q_norm/k_norm
and POST rope (those run before the cache write, so the kernel sees cache-ready values), v is
untouched, scores use head_dim**-0.5 scaling, and the per-head attention gate multiplies the
head's output by sigmoid(gate_h) before the o_proj GEMV (which is the resident 8-bit path, not
part of this kernel).

`attn_decode` reads a contiguous KV [pos_max, kv_heads, 128]: the visible window is the rows
`start .. start+visible` (full attention: start = 0, visible = pos + 1). `WINDOW=512` switches
to the sliding ring: the same rows addressed by `(start + s) % 512`, so the launch shape and
the load pattern never depend on the absolute position and a HIPGraph replays for every step.
The online softmax runs in fp32 over position blocks in a fixed order, so a row's bits depend
only on its q and the cache rows it reads.
"""
import torch
import triton
import triton.language as tl

from .gemv_affine import _note

HEAD_DIM = 128
BLOCK_H = 16
BLOCK_S = 128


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

"""Qwen4 family entry module: the only module the future Qwen4 engine imports for compute.

It holds the Qwen4 conventions in one place: eps from the spec, the norm fold
`1.0 + w.float()` (modeling:85-96), raw norms for the vendored kernels, K = 8 and
SwiGLU limit 0.0, the shared-expert sigmoid gate (modeling:743), 8-bit residents
sent to the GEMM in prefill, and the fail-closed `QSA_BLOCK_M`. The spec-driven
kernels are called with Qwen4 parameters and are never edited.
"""
import torch
import torch.nn.functional as F

from . import layout, vendored
from .fused_moe6_affine import fused_moe6
from .fused_moe_affine import combine_rank_order
from .gemm_affine import gemm
from .gemv_affine import AffineWeight, DenseWeight, gemv
from .moe_gemv_affine import moe6_gateup, moe6_proj
from .ple_rows6 import ple_rows6
from .topk_stable import topk_stable

# The QSA tile is undecided until the Q7 window runs: this stays None (and
# qsa_attend refuses) until db/records/decisions/familias-qwen4-q7-tile.md sets it.
QSA_BLOCK_M: int | None = 8  # decided by db/records/decisions/familias-qwen4-q7-tile.md


def linear(x, w, *, prefill: bool) -> torch.Tensor:
    """One affine or dense projection: fp32 [R, N]. `prefill` sends bf16 rows through the
    tensor-core GEMM (the Qwen4 8-bit residents included); decode rows go through the GEMV."""
    if isinstance(w, AffineWeight) and w.bits != 8:
        raise ValueError(f"Qwen4 residents are 8-bit, got bits={w.bits}")
    if prefill:
        return gemm(x.contiguous(), w)
    return gemv(x.contiguous(), w)


def rms_norm(x, w_raw, eps, *, group=None, out_dtype=None) -> torch.Tensor:
    """The ordinary norm, modeling:85-96: fp32, grouped reshape when `group`,
    `out * (1.0 + w_raw.float())`, cast to `out_dtype or x.dtype`."""
    xf = x.float()
    if group is not None:
        shape = xf.shape
        grouped = xf.reshape(*shape[:-1], -1, group)
        var = grouped.pow(2).mean(-1, keepdim=True)
        normed = grouped * torch.rsqrt(var + eps)
        out = normed.reshape(shape) * (1.0 + w_raw.float())
    else:
        var = xf.pow(2).mean(-1, keepdim=True)
        out = xf * torch.rsqrt(var + eps) * (1.0 + w_raw.float())
    return out.to(out_dtype or x.dtype)


def rms_norm_gated(x, w_raw, gate, eps) -> torch.Tensor:
    """The gated GDN output norm, modeling:111-120: the raw weight (no plus one),
    then the sigmoid gate, both back in x's dtype."""
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    out = w_raw * normed.to(x.dtype)
    return (out * torch.sigmoid(gate.float())).to(x.dtype)


def route(logits, top_k: int, *, weights_bf16: bool = False) -> tuple:
    """The Qwen4 router, modeling:716-725: softmax in fp32 over the bf16 logits,
    `topk_stable` (ties to the lower index), renormalize over the k, and round the
    weights through bf16 when `weights_bf16`. Returns (ids int32 [T, k], weights fp32)."""
    probs = F.softmax(logits.to(torch.bfloat16), dim=-1, dtype=torch.float32)
    out_val = torch.empty((probs.shape[0], top_k), dtype=torch.float32, device=probs.device)
    ids, vals = topk_stable(probs.contiguous(), top_k, out_val=out_val)
    w = vals / vals.sum(-1, keepdim=True)
    if weights_bf16:
        w = w.to(torch.bfloat16).to(torch.float32)
    return ids, w


def routed_decode(base_addr: int, slots, weights, x, spec) -> torch.Tensor:
    """One token's routed experts: `moe6_gateup` into fp32, `F.silu(g) * u` in fp32,
    one `moe6_proj(..., "down")` per rank, summed `acc = acc + weights[i] * y[i]` in
    rank order -> fp32 [H]."""
    if slots.numel() != spec.top_k:
        raise ValueError(f"routed_decode takes exactly {spec.top_k} slots, got {slots.numel()}")
    if x.dtype != torch.float32 or x.dim() != 1 or x.shape[0] != spec.hidden_size or not x.is_contiguous():
        raise ValueError(f"x must be contiguous fp32 [{spec.hidden_size}]")
    if slots.dtype != torch.int32 or slots.dim() != 1 or not slots.is_contiguous():
        raise ValueError("slots must be contiguous int32 [K]")
    h = torch.zeros((spec.top_k, 2, spec.moe_intermediate), dtype=torch.float32, device=x.device)
    moe6_gateup(base_addr, slots, x, h, spec)
    a = F.silu(h[:, 0, :]) * h[:, 1, :]
    acc = torch.zeros(spec.hidden_size, dtype=torch.float32, device=x.device)
    y = torch.empty((1, spec.hidden_size), dtype=torch.float32, device=x.device)
    for i in range(spec.top_k):
        moe6_proj(base_addr, slots[i:i + 1], a[i].contiguous(), y, spec, "down")
        acc = acc + weights[i] * y[0]
    return acc


def routed_prefill(x, slots, weights, pool, spec, *, aligned=None) -> torch.Tensor:
    """The routed prefill: `fused_moe6` over the pool records (limit `spec.swiglu_limit_experts`)
    into zeroed fp32 rows, then `combine_rank_order` with K = `spec.top_k` -> fp32 [T, H].
    The rows of negative slots stay zeroed, so the combine never sees garbage.

    `aligned` carries a precomputed `moe_align` result made with the `BLOCK_M` of `fused_moe6_affine`
    (the tile `fused_moe6` uses); it is only valid for the same flattened `slots` of this call. It is
    required for HIPGraph capture, where `moe_align` must not run inside the graph."""
    t = x.shape[0]
    if slots.dtype != torch.int32 or tuple(slots.shape) != (t, spec.top_k) or not slots.is_contiguous():
        raise ValueError(f"slots must be contiguous int32 [{t}, {spec.top_k}]")
    if weights.dtype != torch.float32 or tuple(weights.shape) != (t, spec.top_k) or not weights.is_contiguous():
        raise ValueError(f"weights must be contiguous fp32 [{t}, {spec.top_k}]")
    row_token = torch.arange(t, device=x.device, dtype=torch.int32).repeat_interleave(spec.top_k)
    out_rows = torch.zeros((t * spec.top_k, spec.hidden_size), dtype=torch.float32, device=x.device)
    h_buf = torch.empty((t * spec.top_k, spec.moe_intermediate), dtype=torch.bfloat16, device=x.device)
    fused_moe6(x, row_token, weights.reshape(-1), slots.reshape(-1), pool, h_buf, out_rows, spec,
               limit=spec.swiglu_limit_experts, aligned=aligned)
    return combine_rank_order(out_rows, t, spec.top_k)


def shared_expert(x, w_gate, w_up, w_down, w_shared_gate, *, prefill: bool) -> torch.Tensor:
    """The dense shared expert with its sigmoid gate (modeling:743):
    `linear(silu(g) * u -> bf16, w_down)` times `sigmoid(linear(x, w_shared_gate))` -> fp32 [T, H]."""
    g = linear(x, w_gate, prefill=prefill)
    u = linear(x, w_up, prefill=prefill)
    y = linear((F.silu(g) * u).to(torch.bfloat16), w_down, prefill=prefill)
    return y * torch.sigmoid(linear(x, w_shared_gate, prefill=False))


def ple_embedding(table, ids, spec) -> torch.Tensor:
    """The PLE lookup: `ple_rows6` over the flattened ids -> bf16 [T, heads * values]."""
    values = layout.ngram_row_words(spec)["values"]
    rows = ple_rows6(table, ids.reshape(-1), spec)
    return rows.reshape(-1, spec.ngram_heads * values)


def qsa_shapes(spec) -> "vendored.QSAShapes":
    """The QSA geometry of the spec (page, comp_page and ring keep the defaults)."""
    return vendored.QSAShapes(num_q_heads=spec.num_attention_heads, num_kv_heads=spec.num_key_value_heads,
                              head_dim=spec.head_dim, index_heads=spec.indexer_heads,
                              index_dim=spec.indexer_head_dim, ratio=spec.indexer_ratio,
                              budget=spec.indexer_budget, rotary_dim=spec.rotary_dim,
                              rope_theta=float(spec.rope_theta), eps=spec.rms_norm_eps)


def qsa_cache(spec, device, max_ctx=None) -> "vendored.QSACache":
    """One layer's QSA caches at the serving window (or `max_ctx`)."""
    return vendored.QSACache(max_ctx or spec.serving_window, device, shapes=qsa_shapes(spec))


def qsa_store(cache, qkv, iq, ik, pos, q_norm, k_norm, iq_norm, ik_norm):
    """`vendored.qsa_store_kv` with the raw weights Qwen4 stores."""
    return vendored.qsa_store_kv(cache, qkv, iq, ik, pos, q_norm, k_norm, iq_norm, ik_norm,
                                 raw_norms=True)


def qsa_attend(cache, q_idx, q, gate, *, decode: bool, block_m=None):
    """Selection + sparse attention with the tile resolved from `block_m` or `QSA_BLOCK_M`.
    Fail-closed: with neither set this raises RuntimeError (the Q7 decision has not been
    taken), and an explicit 0 reaches `layout.qsa_block_m` and raises ValueError instead of
    silently meaning None."""
    resolved = QSA_BLOCK_M if block_m is None else block_m
    if resolved is None:
        raise RuntimeError("Q7 undecided: no block_m argument and QSA_BLOCK_M is not set "
                           "(db/records/decisions/familias-qwen4-q7-tile.md)")
    if decode:
        return vendored.qsa_decode(cache, q_idx, q, gate, block_m=resolved)
    return vendored.qsa_prefill(cache, q_idx, q, gate, block_m=resolved)


def hc_mix(hyp, norm_w, down, up, inject=None, *, spec):
    """`vendored.hc_mix` at the spec's stream count, eps and raw weight convention."""
    return vendored.hc_mix(hyp, norm_w, down, up, inject=inject, hc_count=spec.hc_count,
                           eps=spec.rms_norm_eps, raw_norm=True)


def hc_residual_norm(hyp, block_out, inj, next_norm_w, *, spec):
    """`vendored.hc_residual_norm` at the spec's stream count, eps and raw weight convention."""
    return vendored.hc_residual_norm(hyp, block_out, inj, next_norm_w, eps=spec.rms_norm_eps,
                                     hc_count=spec.hc_count, raw_norm=True)


# Same entry points as the vendored module (the Qwen4 engine imports them here).
hc_residual = vendored.hc_residual
gdn_decode = vendored.gdn_decode
gdn_prefill = vendored.gdn_prefill


def causal_conv_silu(x, state, taps, dilation: int) -> tuple:
    """The Qwen4 causal depthwise conv followed by silu (GDN: kernel 4, dilation 1, modeling:535-542;
    PLE: kernel 4, dilation = ngram_size, modeling:945-966). `x` bf16 [T, C], `state` [S, C] with
    S = (K - 1) * dilation, `taps` [C, K]; the newest row meets `taps[:, K - 1]`.
    Returns (silu(y) in x's dtype, contiguous [T, C]; new state = last S rows of the concat)."""
    if x.dim() != 2 or state.dim() != 2 or taps.dim() != 2:
        raise ValueError("x, state and taps must be 2-D")
    c = x.shape[1]
    k = taps.shape[1]
    s = (k - 1) * dilation
    if taps.shape[0] != c or tuple(state.shape) != (s, c):
        raise ValueError(f"state must be [{s}, {c}] and taps [{c}, K], got {tuple(state.shape)} {tuple(taps.shape)}")
    full = torch.cat([state, x], 0)
    y = F.conv1d(full.float().t().unsqueeze(0), taps.float().unsqueeze(1), None, groups=c,
                 dilation=dilation)[0].t()
    return F.silu(y).to(x.dtype).contiguous(), full[-s:].clone()


def gdn_gates(b, a, a_log, dt_bias) -> tuple:
    """The GDN gates, modeling:559-561: `beta = sigmoid(b)` and
    `g = -exp(A_log) * softplus(a + dt_bias)`, both fp32."""
    beta = torch.sigmoid(b.float())
    g = -a_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return beta, g


def ple_gated(key_normed, query_normed, value, *, spec) -> torch.Tensor:
    """The PLE gate, modeling:981-983: per-stream dot scaled by H^-0.5, signed square root with the
    1e-6 clamp, sigmoid, times the value, flattened over the streams -> `value.dtype`."""
    kn = key_normed.reshape(-1, spec.hc_count, spec.hidden_size)
    qn = query_normed.reshape(-1, spec.hc_count, spec.hidden_size)
    d = (kn.float() * qn.float()).sum(-1, keepdim=True) / (spec.hidden_size ** 0.5)
    gate = d.abs().clamp_min(1e-6).sqrt() * d.sign()
    return (torch.sigmoid(gate) * value.float().unsqueeze(-2)).flatten(-2).to(value.dtype)

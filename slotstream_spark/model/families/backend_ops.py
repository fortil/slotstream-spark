"""STEP37 decode-side glue ops (plan v2 step 8): the official conventions in torch fp32.

Everything here is eager == graph-safe by construction: fixed shapes per call site, no host
sync, no data-dependent control flow. Conventions are the official `modeling_step3p7.py` ones:

- RMSNorm multiplies by `(weight + 1)` with eps 1e-5, computed in fp32 over the bf16 input and
  cast back (the artifact stores norms WITHOUT the +1);
- the router computes logits in fp32 (the resident 8-bit gate GEMV plus the fp32 bias),
  sigmoid, normalization over all 288 experts, top-8, renormalisation, x 3.0;
- rope rotates the first `dim_rotary` dims with the HF rotate_half pairing and passes the rest
  through; the tables are built once per layer type (full: theta 5,000,000, 64 dims, llama3;
  sliding: theta 10,000, all 128 dims, no scaling).
"""
import torch

from slotstream_spark.kernels.gemv_affine import AffineWeight, gemv

from . import STEP37

RMS_EPS = 1e-5


def rms_norm(x: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
    """[., H] bf16 -> bf16; fp32 math, the +1 convention."""
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + RMS_EPS) * (w_raw.float() + 1.0)).to(x.dtype)


def silu_clamp(gate: torch.Tensor, up: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """The official SwiGLU in fp32 with the optional layer clamp, bf16 out."""
    g = torch.sigmoid(gate.float()) * gate.float()
    u = up.float()
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (g * u).to(gate.dtype)


def router_top8(x: torch.Tensor, gate_w: AffineWeight, bias: torch.Tensor,
                top_k: int = STEP37.top_k, scaling: float = STEP37.router_scaling) -> tuple:
    """x bf16 [1, H] -> (int32 slot/expert ids [top_k], fp32 weights [top_k]). fp32 logits from
    the resident gate GEMV + bias, sigmoid, sum-normalisation, top-k, renormalisation, x 3.0."""
    if x.dim() != 2 or x.shape[0] != 1:
        raise ValueError("router takes one token: x [1, H]")
    logits = gemv(x, gate_w).float().reshape(-1) + bias.float()
    p = torch.sigmoid(logits)
    p = p / p.sum()
    w, idx = torch.topk(p, top_k)
    return idx.to(torch.int32), (w / w.sum() * scaling).float()


def router_top8_batch(x: torch.Tensor, gate_w: AffineWeight, bias: torch.Tensor,
                      top_k: int = STEP37.top_k, scaling: float = STEP37.router_scaling) -> tuple:
    """x bf16 [T, H] -> (int32 ids [T, top_k], fp32 weights [T, top_k]). The same per-row
    official math as router_top8 (fp32 logits, sigmoid, sum-normalise, top-k, renormalise,
    x 3.0), batched: the GEMV kernel is row-independent, so each row equals its 1-row call."""
    if x.dim() != 2 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("x must be a contiguous bf16 [T, H] tensor")
    logits = gemv(x, gate_w).float() + bias.float()
    p = torch.sigmoid(logits)
    p = p / p.sum(-1, keepdim=True)
    w, idx = torch.topk(p, top_k, dim=-1)
    return idx.to(torch.int32), (w / w.sum(-1, keepdim=True) * scaling).float()


def rope_tables(dim_rotary: int, theta: float, max_positions: int, llama3=None,
                device="cuda") -> tuple:
    """fp32 (cos, sin) [max_positions, dim_rotary], the HF cat(freqs, freqs) layout; the
    arithmetic mirrors HF (fp32 throughout)."""
    d = torch.arange(0, dim_rotary, 2, dtype=torch.float32, device=device) / dim_rotary
    inv = 1.0 / (theta ** d)
    if llama3:
        factor, orig, low, high = llama3
        wl = 2.0 * torch.pi / inv
        low_w, high_w = orig / low, orig / high
        smooth = (orig / wl - low) / (high - low)
        inv = torch.where(wl < high_w, inv,
                          torch.where(wl > low_w, inv / factor,
                                      (1.0 - smooth) * inv / factor + smooth * inv))
    ang = torch.arange(max_positions, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def rope_apply(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple:
    """q [HQ, 128], k [HKV, 128] bf16 at ONE position; cos/sin fp32 [1, dim_rotary] rows of the
    tables. Returns the same shapes, bf16; the passthrough tail keeps its original bits."""

    def rot(x):
        r = cos.shape[-1]
        rot_part = x[..., :r].float()
        half = r // 2
        rh = torch.cat([-rot_part[..., half:], rot_part[..., :half]], dim=-1)
        return torch.cat(((rot_part * cos + rh * sin).to(x.dtype), x[..., r:]), dim=-1)

    return rot(q), rot(k)

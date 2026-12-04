"""STEP37 decode-side glue ops (plan v2 step 8): the official conventions in torch fp32.

Everything here is eager == graph-safe by construction: fixed shapes per call site, no host
sync, no data-dependent control flow. Conventions are the official `modeling_step3p7.py` ones:

- RMSNorm multiplies by `(weight + 1)` with eps 1e-5, computed in fp32 over the bf16 input and
  cast back (the artifact stores norms WITHOUT the +1);
- the router computes the gate logits in fp32 (the resident 8-bit gate GEMV), takes the
  sigmoid, selects top-8 by (probability + bias), renormalises the selection, x 3.0;
- rope rotates the first `dim_rotary` dims with the HF rotate_half pairing and passes the rest
  through; the tables are built once per layer type (full: theta 5,000,000, 64 dims; sliding:
  theta 10,000, all 128 dims - both with the llama3 scaling, verified against the official
  rotary embedding).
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


def _router_math(logits: torch.Tensor, bias: torch.Tensor, top_k: int,
                 scaling: float) -> tuple:
    """The official `router_bias_func` (modeling_step3p7.py, the use_moe_router_bias path):
    fp32 sigmoid of the gate logits, SELECTION by (probability + bias) - the bias rides on
    the probability, never on the logits, which is what breaks the sigmoid-saturation ties -
    then the weights are the raw probabilities of the selected experts renormalised over the
    top-k only (no normalisation over all experts) and scaled. The +1e-20 is the official
    epsilon."""
    p = torch.sigmoid(logits.float())
    _, idx = torch.topk(p + bias.float().unsqueeze(0), top_k, dim=-1)
    wp = torch.gather(p, -1, idx)
    wp = wp / (wp.sum(-1, keepdim=True) + 1e-20) * scaling
    return idx.to(torch.int32), wp.float()


def router_top8(x: torch.Tensor, gate_w: AffineWeight, bias: torch.Tensor,
                top_k: int = STEP37.top_k, scaling: float = STEP37.router_scaling) -> tuple:
    """x bf16 [1, H] -> (int32 slot/expert ids [top_k], fp32 weights [top_k])."""
    if x.dim() != 2 or x.shape[0] != 1:
        raise ValueError("router takes one token: x [1, H]")
    logits = gemv(x, gate_w).float().reshape(1, -1)
    idx, wp = _router_math(logits, bias, top_k, scaling)
    return idx.reshape(-1), wp.reshape(-1)


def router_top8_batch(x: torch.Tensor, gate_w: AffineWeight, bias: torch.Tensor,
                      top_k: int = STEP37.top_k, scaling: float = STEP37.router_scaling) -> tuple:
    """x bf16 [T, H] -> (int32 ids [T, top_k], fp32 weights [T, top_k]). The same per-row
    official math as router_top8, batched: the GEMV kernel is row-independent, so each row
    equals its 1-row call."""
    if x.dim() != 2 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("x must be a contiguous bf16 [T, H] tensor")
    return _router_math(gemv(x, gate_w).float(), bias, top_k, scaling)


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

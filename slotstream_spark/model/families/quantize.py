"""The canonical MLX affine quantizer for the STEP37 families (plan v2 step 5/9).

One implementation, used by the packer, the repack tooling and the consumer known-answer tests:
whatever quantizes the weights must be this function, so a fresh re-quantization is bit-comparable
with the packed artifact."""
import torch


def quantize_affine_groups(w: torch.Tensor, bits: int, gs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """bf16|fp32 [R, K] -> q uint8 [R, K], sc bf16 [R, K/gs], bi bf16 [R, K/gs].

    MLX affine: per group of gs, scale = (max - min) / (2^bits - 1) in fp32, bias = min, codes
    round((w - min) / scale) clipped to [0, 2^bits - 1]; scale and bias stored as bf16.

    For bit-identical results with the packed artifact, run this on the GPU the packer used:
    the fp32 division differs by one input ulp between CPU and GPU on rare values, which moves
    a near-tie code by one step (measured 6,219 of 5.24M codes on one gate projection; scales
    and biases are bit-stable either way)."""
    if bits not in (4, 6, 8):
        raise ValueError(f"unsupported bits={bits}")
    if w.dim() != 2 or w.shape[1] % gs:
        raise ValueError(f"w must be 2-D with K a multiple of gs={gs}")
    f = w.to(torch.float32)
    r, k = f.shape
    groups = f.reshape(r, k // gs, gs)
    w_min = groups.min(dim=-1, keepdim=True).values
    w_max = groups.max(dim=-1, keepdim=True).values
    levels = float((1 << bits) - 1)
    sc = (w_max - w_min) / levels
    sc_safe = torch.where(sc == 0, torch.ones_like(sc), sc)
    q = torch.clip(torch.round((groups - w_min) / sc_safe), 0, levels).to(torch.uint8).reshape(r, k)
    return q, sc_safe.to(torch.bfloat16).reshape(r, k // gs), w_min.to(torch.bfloat16).reshape(r, k // gs)

"""Reference math for MLX affine quantization (q*s + b), in torch.

Layout (MLX): a row of K values with `bits` bits each is a little-endian bit stream packed in
int32 words; element i sits at bits [bits*i, bits*(i+1)), so the low nibble holds the even
element for 4 bits. Scales and biases are bf16, one pair per group of `gs` elements.

The 6-bit layout (Mix B routed experts, STEP37) is the MLX affine-6bit stream: elements are
packed in groups of 16 into three int32 words, and two elements cross a word boundary (element
5 straddles words 0/1, element 10 straddles words 1/2). pack6/unpack6 implement exactly that
stream; unpack(q, 6) dispatches to it.
"""
import torch


def unpack6(words: torch.Tensor) -> torch.Tensor:
    """MLX 6-bit stream: int32 [N, K*3/16] -> uint8 [N, K], 16 elements per 3-word group."""
    n, words_per_row = words.shape
    if words_per_row % 3:
        raise ValueError(f"6-bit rows need a multiple of 3 int32 words, got {words_per_row}")
    # torch CPU shifts only on int64: treat each word as unsigned-in-int64 and mask
    t = (words.contiguous().to(torch.int64) & 0xFFFFFFFF).reshape(n, words_per_row // 3, 3)
    w0, w1, w2 = t[..., 0], t[..., 1], t[..., 2]
    v = torch.empty(n, words_per_row // 3, 16, dtype=torch.uint32, device=words.device)
    v[..., 0] = w0 & 63
    v[..., 1] = (w0 >> 6) & 63
    v[..., 2] = (w0 >> 12) & 63
    v[..., 3] = (w0 >> 18) & 63
    v[..., 4] = (w0 >> 24) & 63
    v[..., 5] = ((w0 >> 30) & 3) | ((w1 & 15) << 2)      # word crossing
    v[..., 6] = (w1 >> 4) & 63
    v[..., 7] = (w1 >> 10) & 63
    v[..., 8] = (w1 >> 16) & 63
    v[..., 9] = (w1 >> 22) & 63
    v[..., 10] = ((w1 >> 28) & 15) | ((w2 & 3) << 4)     # word crossing
    v[..., 11] = (w2 >> 2) & 63
    v[..., 12] = (w2 >> 8) & 63
    v[..., 13] = (w2 >> 14) & 63
    v[..., 14] = (w2 >> 20) & 63
    v[..., 15] = (w2 >> 26) & 63
    return v.reshape(n, -1).to(torch.uint8)


def pack6(q: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K] (0..63, K % 16 == 0) -> int32 [N, K*3/16], the inverse of unpack6."""
    n, k = q.shape
    if k % 16:
        raise ValueError(f"6-bit packing packs 16 elements per group, K={k}")
    if bool((q > 63).any()):
        raise ValueError("6-bit codes must be 0..63")
    t = q.contiguous().reshape(n, k // 16, 16).to(torch.int64)
    w0 = t[..., 0] | t[..., 1] << 6 | t[..., 2] << 12 | t[..., 3] << 18 | t[..., 4] << 24 | (t[..., 5] & 3) << 30
    w1 = (t[..., 5] >> 2) | t[..., 6] << 4 | t[..., 7] << 10 | t[..., 8] << 16 | t[..., 9] << 22 | (t[..., 10] & 15) << 28
    w2 = (t[..., 10] >> 4) | t[..., 11] << 2 | t[..., 12] << 8 | t[..., 13] << 14 | t[..., 14] << 20 | t[..., 15] << 26
    w = torch.stack([w0, w1, w2], dim=-1).reshape(n, k // 16 * 3)
    return (w & 0xFFFFFFFF).to(torch.int32).contiguous()


def unpack(q_u32: torch.Tensor, bits: int) -> torch.Tensor:
    """int32 [N, K*bits/32] -> uint8 [N, K], element i at bits [bits*i, bits*(i+1))."""
    if bits not in (4, 6, 8):
        raise ValueError(f"bits must be 4, 6 or 8, got {bits}")
    if bits == 6:
        return unpack6(q_u32)
    b = q_u32.contiguous().view(torch.uint8)  # little-endian bytes
    if bits == 8:
        return b.clone()
    lo = b & 15
    hi = b >> 4
    return torch.stack([lo, hi], dim=-1).reshape(b.shape[0], -1)


def dequant(q, s_bf16, b_bf16, bits: int, gs: int) -> torch.Tensor:
    """q int32 [N, K*bits/32], s/b bf16 [N, K/gs] -> fp32 [N, K] = q*s + b."""
    u = unpack(q, bits).to(torch.float32)
    n, k = u.shape
    if k % gs or s_bf16.shape != (n, k // gs) or b_bf16.shape != (n, k // gs):
        raise ValueError(f"shape mismatch: q {tuple(u.shape)} s {tuple(s_bf16.shape)} gs {gs}")
    s = s_bf16.to(torch.float32).repeat_interleave(gs, dim=1)
    b = b_bf16.to(torch.float32).repeat_interleave(gs, dim=1)
    return u * s + b


def gemv_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [R, K], w [N, K] (already dequantized or bf16) -> fp32 [R, N], accumulated in fp64."""
    return (x.to(torch.float64) @ w.to(torch.float64).T).to(torch.float32)


def gemv_ref64(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Same as gemv_ref but keeps the fp64 result (for error measurement)."""
    return x.to(torch.float64) @ w.to(torch.float64).T

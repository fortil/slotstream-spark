# SPDX-License-Identifier: Apache-2.0
# Portions derived from vllm/model_executor/layers/fused_moe/fused_moe.py, function `fused_moe_kernel_gptq_awq`
# (lines 64-296), vLLM v0.28.0 image file (sha256 in third_party/vendor/vllm-187a0eb9/fused_moe/ORIGIN.md);
# Copyright contributors to the vLLM project, Apache-2.0; modified by slotstream-spark: STEP37 6-bit pool
# records unpacked with the two MLX word crossings, bf16 scale halves packed two per int32 word, the
# official SwiGLU clamp as a compile-time limit, and records addressed by pool slot id instead of a
# pointer table.
"""Grouped 6-bit MoE prefill for the STEP37 Mix B pool: tensor-core `tl.dot` straight from records.

Same architecture as the Qwen 4-bit `fused_moe_affine`: `moe_align` sorts the (token, rank) rows by
pool slot id into BLOCK_M blocks with sentinel padding, one gate+up launch writes
`h = clamp(silu(x Wg^T), max=L) * clamp(x Wu^T, -L, L)` as bf16, one down launch writes
`y = (h Wd^T) * weight` as fp32 into `out_rows`, and the routed sum is taken in router rank order.
Differences from the 4-bit kernel: every record lives at `slot * record_words` inside ONE contiguous
int32 pool (no pointer table), the codes unpack with the two word crossings at shifts 30 and 28, the
scales and biases are bf16 halves packed two per int32 word, and the SwiGLU limit is a constexpr
because the official model clamps only in layers 43 and 44 (`config.swiglu_limits` 7.0 on expert
MLPs and `swiglu_limits_shared` 16.0 on the shared expert; `modeling_step3p7.py` clamps the silu
output with `max=limit` and `up` to `[-limit, limit]`, every other layer passes no limit).

Rounding path (the floor behind `[ops] fused_moe_rel_l2_max`): x bf16, the dequantized gate, up and
down tiles are cast to bf16 for `tl.dot` (q*s + b in fp32, one bf16 rounding), h is stored bf16 and
y fp32: four bf16 roundings, measured floor about 2.3e-3, limit 1e-2. BLOCK_M/N/K and the K order
are constants of the shape class, never functions of R, so each output row depends only on its own
x row and its record: rows of an M-row call equal a smaller call on those rows bit for bit, and the
launch shape is a function of (R, slots, BLOCK_M) alone, which makes the two launches graph-safe
(HIPGraph replays with different id/weight values in the same buffers).
"""
import torch
import triton
import triton.language as tl

from . import tuning
from .gemv_affine import _note
from .gemm_affine import gemm
from .moe_align import moe_align
from .moe_gemv_affine import _spec_offsets

# Fixed shape class (prefill): independent of R and of the slot count. BLOCK_K is exactly one
# scale group (gs 64), so one scale/bias pair per row per tile.
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64


@triton.jit
def _wtile6(p, w_off, s_off, b_off, offs_n, k0, NG: tl.constexpr, WORDS_ROW: tl.constexpr):
    """Dequantized bf16 tile [64, BN] of one 6-bit projection of one record: element j of a row
    sits in word 6j//32 at shift 6j%32; shifts 30 and 28 continue into the next word. Scales and
    biases are bf16 halves packed two per int32 word, one group per BK tile."""
    kk = k0 + tl.arange(0, 64)
    g0 = k0 // 64
    sidx = offs_n * NG + g0                       # bf16 half index of the tile's group, per row
    s_w = tl.load(p + s_off + sidx // 2)
    b_w = tl.load(p + b_off + sidx // 2)
    sh = (sidx % 2) * 16
    s = ((s_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    b = ((b_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    j6 = 6 * kk
    widx = j6 // 32
    shift = j6 % 32
    cross = (shift == 30) | (shift == 28)
    addr = offs_n[None, :] * WORDS_ROW + widx[:, None]
    w = tl.load(p + w_off + addr)
    wn = tl.load(p + w_off + addr + 1, mask=cross[:, None], other=0)
    q = tl.where(shift[:, None] == 30, ((w >> 30) & 3) | ((wn & 15) << 2),
                 tl.where(shift[:, None] == 28, ((w >> 28) & 15) | ((wn & 3) << 4),
                          (w >> shift[:, None]) & 63))
    return (q.to(tl.float32) * s[None, :] + b[None, :]).to(tl.bfloat16)


@triton.jit
def _gate_up6(x_ptr, row_token_ptr, sorted_ptr, block_expert_ptr, num_padded_ptr, pool_ptr, h_ptr, R,
              RECORD_WORDS: tl.constexpr,
              O_GW: tl.constexpr, O_GS: tl.constexpr, O_GB: tl.constexpr,
              O_UW: tl.constexpr, O_US: tl.constexpr, O_UB: tl.constexpr,
              HIDDEN: tl.constexpr, INT: tl.constexpr, NGU: tl.constexpr,
              WORDS_ROW: tl.constexpr, LIMIT: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * BM >= tl.load(num_padded_ptr):
        return
    e = tl.load(block_expert_ptr + pid_m)
    if e < 0:
        return
    offs_m = pid_m * BM + tl.arange(0, BM)
    row = tl.load(sorted_ptr + offs_m).to(tl.int64)
    rmask = row < R
    tok = tl.load(row_token_ptr + row, mask=rmask, other=0).to(tl.int64)
    p = pool_ptr.to(tl.pointer_type(tl.int32)) + e.to(tl.int64) * RECORD_WORDS
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = x_ptr + tok[:, None] * HIDDEN + offs_k[None, :]
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, HIDDEN, BK):
        a = tl.load(a_ptrs + k0, mask=rmask[:, None], other=0.0)
        accg = tl.dot(a, _wtile6(p, O_GW, O_GS, O_GB, offs_n, k0, NGU, WORDS_ROW), acc=accg)
        accu = tl.dot(a, _wtile6(p, O_UW, O_US, O_UB, offs_n, k0, NGU, WORDS_ROW), acc=accu)
    g = accg / (1.0 + tl.exp(-accg))
    if LIMIT > 0.0:
        g = tl.minimum(g, LIMIT)
        accu = tl.minimum(tl.maximum(accu, -LIMIT), LIMIT)
    h = g * accu
    tl.store(h_ptr + row[:, None] * INT + offs_n[None, :], h.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _down6(h_ptr, row_weight_ptr, sorted_ptr, block_expert_ptr, num_padded_ptr, pool_ptr, out_ptr, R,
           RECORD_WORDS: tl.constexpr,
           O_DW: tl.constexpr, O_DS: tl.constexpr, O_DB: tl.constexpr,
           HIDDEN: tl.constexpr, INT: tl.constexpr, NGD: tl.constexpr,
           WORDS_ROW_D: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * BM >= tl.load(num_padded_ptr):
        return
    e = tl.load(block_expert_ptr + pid_m)
    if e < 0:
        return
    offs_m = pid_m * BM + tl.arange(0, BM)
    row = tl.load(sorted_ptr + offs_m).to(tl.int64)
    rmask = row < R
    p = pool_ptr.to(tl.pointer_type(tl.int32)) + e.to(tl.int64) * RECORD_WORDS
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = h_ptr + row[:, None] * INT + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, INT, BK):
        a = tl.load(a_ptrs + k0, mask=rmask[:, None], other=0.0)
        acc = tl.dot(a, _wtile6(p, O_DW, O_DS, O_DB, offs_n, k0, NGD, WORDS_ROW_D), acc=acc)
    wt = tl.load(row_weight_ptr + row, mask=rmask, other=0.0)
    tl.store(out_ptr + row[:, None] * HIDDEN + offs_n[None, :], acc * wt[:, None], mask=rmask[:, None])


def moe6_prefill_config() -> dict:
    """Warps and stages of the fused launches; a constant of the shape class, never of R."""
    return dict(tuning.moe6_prefill_config())


def launch_gate_up6(x, row_token, aligned, pool, h_buf, spec, limit: float, cfg: dict):
    o = _spec_offsets(spec)
    sorted_rows, block_expert, num_padded = aligned
    grid = (spec.moe_intermediate // BLOCK_N, block_expert.numel())
    hd = _gate_up6[grid](x, row_token, sorted_rows, block_expert, num_padded, pool.data_ptr(), h_buf,
                         row_token.numel(),
                         RECORD_WORDS=o["record_words"],
                         O_GW=0, O_GS=o["sc"]["gate"], O_GB=o["bi"]["gate"],
                         O_UW=o["up_words"], O_US=o["sc"]["up"], O_UB=o["bi"]["up"],
                         HIDDEN=spec.hidden_size, INT=spec.moe_intermediate,
                         NGU=o["ng"]["gate"], WORDS_ROW=o["words_row"], LIMIT=limit,
                         BM=BLOCK_M, BN=BLOCK_N, BK=BLOCK_K,
                         num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    _note("fused_moe6_gate_up", hd)


def launch_down6(h_buf, row_weight, aligned, pool, out_rows, spec, cfg: dict):
    o = _spec_offsets(spec)
    sorted_rows, block_expert, num_padded = aligned
    grid = (spec.hidden_size // BLOCK_N, block_expert.numel())
    hd = _down6[grid](h_buf, row_weight, sorted_rows, block_expert, num_padded, pool.data_ptr(), out_rows, out_rows.shape[0],
                      RECORD_WORDS=o["record_words"],
                      O_DW=o["down_words"], O_DS=o["sc"]["down"], O_DB=o["bi"]["down"],
                      HIDDEN=spec.hidden_size, INT=spec.moe_intermediate,
                      NGD=o["ng"]["down"], WORDS_ROW_D=o["words_row_down"],
                      BM=BLOCK_M, BN=BLOCK_N, BK=BLOCK_K,
                      num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    _note("fused_moe6_down", hd)


def fused_moe6(x, row_token, row_weight, expert_slots, pool, h_buf, out_rows, spec, *,
               limit: float = 0.0, aligned=None, cfg: dict | None = None) -> torch.Tensor:
    """x bf16 [T, hidden] · row_token int32 [R] (x row of each work row) · row_weight fp32 [R] ·
    expert_slots int32 [R], pool-local slot ids, duplicates allowed and processed independently
    (a negative id marks the row inactive: its out_rows row is left untouched) · pool int32
    [slots, record_words] · h_buf bf16 [R, moe_intermediate] · out_rows fp32 [R, hidden] ->
    out_rows (combine with `combine_rank_order(out_rows, T, spec.top_k)` for the [T, hidden] sum).
    `limit` is the layer's SwiGLU clamp (0.0 = none); `aligned` may carry a precomputed
    `moe_align(expert_slots, pool slots, BLOCK_M)` result for graph capture."""
    t, hidden = x.shape
    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
        raise ValueError("x must be a contiguous 2-D bf16 tensor")
    if row_token.dtype != torch.int32 or row_token.numel() != row_weight.numel() \
            or row_token.numel() != expert_slots.numel():
        raise ValueError("row_token/row_weight/expert_slots must be int32/fp32/int32 [R] of one length")
    if row_weight.dtype != torch.float32 or expert_slots.dtype != torch.int32:
        raise ValueError("row_token/row_weight/expert_slots must be int32/fp32/int32 [R] of one length")
    r = row_token.numel()
    if r == 0 or r % spec.top_k or t != r // spec.top_k:
        raise ValueError(f"R={r} must be T*top_k with T={t}")
    o = _spec_offsets(spec)
    if pool.dtype != torch.int32 or pool.dim() != 2 or not pool.is_contiguous() \
            or pool.shape[1] != o["record_words"]:
        raise ValueError(f"pool must be contiguous int32 [slots, {o['record_words']}]")
    if spec.hidden_size % BLOCK_K or spec.moe_intermediate % BLOCK_K:
        raise ValueError("hidden and moe_intermediate must be multiples of the 64-wide scale group")
    for name, buf, dt in (("h_buf", h_buf, torch.bfloat16), ("out_rows", out_rows, torch.float32)):
        shape = (r, spec.moe_intermediate) if name == "h_buf" else (r, hidden)
        if buf.dtype != dt or tuple(buf.shape) != shape or not buf.is_contiguous():
            raise ValueError(f"{name} must be contiguous {str(dt)[6:]} {shape}")
    if limit < 0.0:
        raise ValueError("limit must be 0.0 (no clamp) or the layer's SwiGLU limit")
    c = moe6_prefill_config() if cfg is None else dict(cfg)
    if set(c) != {"num_warps", "num_stages"}:
        raise ValueError("cfg must hold exactly num_warps and num_stages")
    if aligned is None:
        aligned = moe_align(expert_slots, pool.shape[0], BLOCK_M)
    launch_gate_up6(x, row_token, aligned, pool, h_buf, spec, limit, c)
    launch_down6(h_buf, row_weight, aligned, pool, out_rows, spec, c)
    return out_rows


def swiglu_torch(gate: torch.Tensor, up: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """The official SwiGLU in fp32: silu(gate), then the layer clamp (`max=limit` on the silu
    output, `[-limit, limit]` on up) when one is set, then the product. `modeling_step3p7.py`
    computes both projections before clamping; the order does not matter because they are
    independent."""
    g = torch.sigmoid(gate.float()) * gate.float()
    u = up.float()
    if limit > 0.0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return g * u


def shared_expert(x, w_gate, w_up, w_down, *, limit: float = 0.0, out=None) -> torch.Tensor:
    """The dense shared expert over the resident 8-bit weights: gemm, swiglu (fp32, optional
    clamp), gemm. x bf16 [T, hidden] -> fp32 [T, hidden]."""
    g = gemm(x, w_gate)
    u = gemm(x, w_up)
    h = swiglu_torch(g, u, limit).to(torch.bfloat16)
    return gemm(h, w_down, out=out)

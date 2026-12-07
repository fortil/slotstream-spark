"""6-bit g64 row gather for the resident PLE n-gram table (Triton).

One program per token id: it reads the row's int32 words straight from the
resident `ngram.bin` image, unpacks the 128 codes with the two MLX word
crossings (the same rule as `moe_gemv_affine._moe6_proj`), dequantizes with the
row's bf16 scale and bias halves, and stores one bf16 row. The row base is
computed from an int64-cast id: the real table holds 160,003,584 rows of 26
words, so the last row's word offset (4,160,093,158) overflows int32.
"""
import torch
import triton
import triton.language as tl

from . import layout
from .gemv_affine import _note


@triton.jit
def _ple_rows6(table_ptr, ids_ptr, out_ptr, ROW_WORDS: tl.constexpr, SC_WORD0: tl.constexpr,
               BI_WORD0: tl.constexpr, NVALS: tl.constexpr):
    r = tl.program_id(0)
    rid = tl.load(ids_ptr + r).to(tl.int64)
    base = rid * ROW_WORDS
    j = tl.arange(0, NVALS)
    woff = (6 * j) // 32
    shift = (6 * j) % 32
    cross = (shift == 30) | (shift == 28)
    wn_off = tl.where(cross, 1, 0)
    w = tl.load(table_ptr + base + woff)
    wn = tl.load(table_ptr + base + woff + wn_off)
    v = tl.where(shift == 30, ((w >> 30) & 3) | ((wn & 15) << 2),
        tl.where(shift == 28, ((w >> 28) & 15) | ((wn & 3) << 4), (w >> shift) & 63))
    g = j // 64
    s_w = tl.load(table_ptr + base + SC_WORD0 + g // 2)
    b_w = tl.load(table_ptr + base + BI_WORD0 + g // 2)
    sh = (g % 2) * 16
    s = ((s_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    b = ((b_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    val = v.to(tl.float32) * s + b
    tl.store(out_ptr + r.to(tl.int64) * NVALS + j, val.to(tl.bfloat16))


def ple_rows6(table, ids, spec, out=None) -> torch.Tensor:
    """Gather dequantized rows of the resident n-gram table: table int32 [rows, row_words]
    (the resident `ngram.bin` image), ids int64 [n], spec with ngram_bits 6 and group 64
    -> bf16 [n, values]. No host sync: the caller keeps ids below the table's row count
    (NgramHasher ids are below the sum of the head sizes), because the kernel does not
    bounds-check them against the table."""
    if spec.ngram_bits != 6 or spec.group_size != 64:
        raise ValueError(f"ple_rows6 reads 6-bit g64 rows, got bits={spec.ngram_bits} "
                         f"group={spec.group_size}")
    w = layout.ngram_row_words(spec)
    values = w["values"]
    if values & (values - 1):
        raise ValueError(f"values must be a power of two for tl.arange, got {values}")
    if table.dtype != torch.int32 or table.dim() != 2 or not table.is_contiguous() \
            or table.shape[1] != w["row_words"]:
        raise ValueError(f"table must be contiguous int32 [rows, {w['row_words']}]")
    if ids.dtype != torch.int64 or ids.dim() != 1 or not ids.is_contiguous() \
            or ids.device != table.device:
        raise ValueError("ids must be contiguous int64 [n] on the table's device")
    n = ids.shape[0]
    if out is None:
        out = torch.empty((n, values), dtype=torch.bfloat16, device=table.device)
    if n == 0:
        return out   # a zero-program grid is an error; nothing to launch
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (n, values) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous bf16 [{n}, {values}]")
    h = _ple_rows6[(n,)](table, ids, out, ROW_WORDS=w["row_words"], SC_WORD0=w["scale_word0"],
                         BI_WORD0=w["bias_word0"], NVALS=values, num_warps=1)
    _note("ple_rows6", h)
    return out

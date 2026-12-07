# SPDX-License-Identifier: Apache-2.0
# Derived from third_party/vendor/vllm-187a0eb9/qwen4_exp_ops/qsa.py lines 605-769,
# `qsa_sparse_paged_attention` (upstream sha 187a0eb9, Copyright contributors to the
# vLLM project, Apache-2.0); modified by slotstream-spark: bf16 caches only (the fp8
# path is refused) and an explicit BLOCK_M tile.
"""QSA launcher with an explicit BLOCK_M.

The vendored launcher computes `next_power_of_2(group_size)`, which is 8 for Qwen4's
16 query heads over 2 KV heads. Q7 must compile and time BLOCK_M 8 and BLOCK_M 16
without editing the vendored tree, so this launcher passes the tile explicitly: the
launch arguments are the vendored ones apart from BLOCK_M (and IS_FP8, fixed False),
and `tests/t0/families/test_qwen4_kernel_pins.py` pins the argument lists against
the vendored call. In the window, M = 8 must equal the vendored launcher bit for bit.
"""
import torch

from . import layout, vendored
from .gemv_affine import _note

# metadata.shared per (block_m, block_n, num_splits) of the main kernel, with the
# merge kernel's usage maxed in under the same key. The config selector picks
# different block_n/splits/warps per row regime (rows 1, 256 and 2048 choose
# different triples on this stack), so a per-block_m key would lose the largest
# value and carry stale entries from a non-compiled shape.
SHARED: dict[tuple[int, int, int], int] = {}


def _record(key: tuple[int, int, int], shared) -> None:
    if shared is None:
        return
    SHARED[key] = max(SHARED.get(key, 0), int(shared))


def qsa_attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                  use_prefill_config: bool, *, output_gate, block_m: int, out=None) -> torch.Tensor:
    """Sparse GQA over paged bf16 K/V with an explicit BLOCK_M (see the module docstring).

    q [T, Hq, D], k_cache/v_cache [blocks, page, Hkv, D], logical_indices int32
    [T, selection_width + 1] with the trailing count column, block_table int32
    [reqs, width], token_to_req int32 [T], output_gate [T, Hq, D] -> bf16 [T, Hq, D]
    already multiplied by sigmoid(gate)."""
    qsa = vendored._ops()["qsa"]
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError("QSA packed indices need selection columns plus the count column")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    if k_cache.dtype != torch.bfloat16:
        raise ValueError("qsa_attention runs bf16 caches only; fp8 needs the vendored launcher")
    softmax_scale = head_dim ** -0.5
    output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    # the tile is validated even for an empty batch, so a bad block_m fails closed
    group_size = q.shape[1] // k_cache.shape[2]
    bm = layout.qsa_block_m(group_size, block_m)
    if not q.shape[0]:
        return out
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    block_n, partial_warps, num_tiles, num_splits = qsa._select_config(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, False)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized splits.
        partial_output = torch.empty((num_splits, *q.shape), dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((num_splits, q.shape[0], q.shape[1]),
                                  dtype=torch.float32, device=q.device)

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    hd = qsa._qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=bm,
        BLOCK_N=block_n,
        IS_FP8=False,
        num_warps=partial_warps,
        num_stages=1 if qsa._is_hip() else 2,
    )
    _record((bm, block_n, num_splits), getattr(getattr(hd, "metadata", None), "shared", None))
    _note(f"qsa_tile_m{bm}", hd)
    if num_splits == 1:
        return out

    hm = qsa._qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=qsa.triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    _record((bm, block_n, num_splits), getattr(getattr(hm, "metadata", None), "shared", None))
    _note(f"qsa_tile_m{bm}_merge", hm)
    return out

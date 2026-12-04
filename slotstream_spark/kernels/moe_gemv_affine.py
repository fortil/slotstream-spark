# SPDX-License-Identifier: MIT AND Apache-2.0
# Portions ported from helgard-orlm/qwen-flash-next-8gb@958d22e7ba0317750ccc38862b9667b1034a4dd1 qmoe.py:24-83 (Apache-2.0, section 4); modified.
"""MoE expert GEMVs for one token step, MLX affine 4-bit gs64 (q*s + b, fp32 accumulate).

Each expert lives in a 2,764,800 B record inside a pool slot. The kernels never see a slot
index from the host: they read `slot = map[layer*512 + e]` and `base = slot_ptr[slot]` from
device tables, so a CUDA graph depends only on routing. The per-row sum over the 10 routed
experts is its own kernel and adds in rank order (no torch.sum, no atomics), so a 3-row verify
equals three 1-row calls bit for bit and a record can move between slots without changing bits.

Record layout (bytes): gate.w 0, gate.s 819,200, gate.b 870,400, up.w 921,600, up.s 1,740,800,
up.b 1,792,000, down.w 1,843,200, down.s 2,662,400, down.b 2,713,600.
"""
import torch
import triton
import triton.language as tl

from . import tuning
from .gemv_affine import _note

HID, INTER, TOPK = 2560, 640, 10
RECORD_BYTES = 2_764_800
O_GATE_W, O_GATE_S, O_GATE_B = 0, 819_200, 870_400
O_UP_W, O_UP_S, O_UP_B = 921_600, 1_740_800, 1_792_000
O_DOWN_W, O_DOWN_S, O_DOWN_B = 1_843_200, 2_662_400, 2_713_600
GS = 64
EXPERTS_PER_LAYER = 512


@triton.jit
def _tile4(base, w_off, s_off, b_off, rows, rmask, k0, K, x_ptr, BK: tl.constexpr, GSZ: tl.constexpr):
    """Partial dot of BN rows x one chunk of BK elements: word-wise nibbles, one scale and bias per group.
    The K tail is masked in whole groups (K % GSZ == 0), so a masked word adds exact zeros."""
    wp = (base + w_off).to(tl.pointer_type(tl.uint32))
    sp = (base + s_off).to(tl.pointer_type(tl.bfloat16))
    bp = (base + b_off).to(tl.pointer_type(tl.bfloat16))
    NG: tl.constexpr = BK // GSZ
    ws = k0 // 8 + tl.arange(0, BK // 8)
    kmask = ws * 8 < K
    words = tl.load(wp + rows[:, None] * (K // 8) + ws[None, :], mask=rmask[:, None] & kmask[None, :], other=0)
    gidx = k0 // GSZ + tl.arange(0, NG)
    gm = rmask[:, None] & (gidx * GSZ < K)[None, :]
    sc = tl.load(sp + rows[:, None] * (K // GSZ) + gidx[None, :], mask=gm, other=0.0).to(tl.float32)
    bi = tl.load(bp + rows[:, None] * (K // GSZ) + gidx[None, :], mask=gm, other=0.0).to(tl.float32)
    gq = tl.zeros_like(sc)
    gx = tl.zeros([NG], dtype=tl.float32)
    for j in tl.static_range(8):
        xj = tl.load(x_ptr + ws * 8 + j, mask=kmask, other=0.0).to(tl.float32)
        qj = ((words >> (4 * j)) & 0xF).to(tl.float32)
        gq += tl.sum(tl.reshape(qj * xj[None, :], [sc.shape[0], NG, GSZ // 8]), axis=2)
        gx += tl.sum(tl.reshape(xj, [NG, GSZ // 8]), axis=1)
    return tl.sum(sc * gq + bi * gx[None, :], axis=1)


@triton.jit
def _gate_up(x_ptr, ids_ptr, map_ptr, slot_ptr, h_ptr, layer,
             O_GW: tl.constexpr, O_GS: tl.constexpr, O_GB: tl.constexpr,
             O_UW: tl.constexpr, O_US: tl.constexpr, O_UB: tl.constexpr,
             HIDDEN: tl.constexpr, INT: tl.constexpr, TK: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, KITER: tl.constexpr):
    pn = tl.program_id(0)
    j = tl.program_id(1)           # row * TOPK + rank
    r = j // TK
    e = tl.load(ids_ptr + j)
    slot = tl.load(map_ptr + layer * 512 + e).to(tl.int64)
    base = tl.load(slot_ptr + slot)
    rows = pn * BN + tl.arange(0, BN)
    rmask = rows < INT
    xr = x_ptr + r.to(tl.int64) * HIDDEN
    accg = tl.zeros([BN], dtype=tl.float32)
    accu = tl.zeros([BN], dtype=tl.float32)
    for it in tl.static_range(KITER):
        k0 = it * BK
        accg += _tile4(base, O_GW, O_GS, O_GB, rows, rmask, k0, HIDDEN, xr, BK, 64)
        accu += _tile4(base, O_UW, O_US, O_UB, rows, rmask, k0, HIDDEN, xr, BK, 64)
    h = accg / (1.0 + tl.exp(-accg)) * accu
    tl.store(h_ptr + j.to(tl.int64) * INT + rows, h, mask=rmask)


@triton.jit
def _down(h_ptr, ids_ptr, w_ptr, map_ptr, slot_ptr, o_ptr, layer,
          O_DW: tl.constexpr, O_DS: tl.constexpr, O_DB: tl.constexpr,
          HIDDEN: tl.constexpr, INT: tl.constexpr,
          BR: tl.constexpr, BKD: tl.constexpr, KITER_D: tl.constexpr):
    pn = tl.program_id(0)
    j = tl.program_id(1)
    e = tl.load(ids_ptr + j)
    slot = tl.load(map_ptr + layer * 512 + e).to(tl.int64)
    base = tl.load(slot_ptr + slot)
    rows = pn * BR + tl.arange(0, BR)
    rmask = rows < HIDDEN
    hr = h_ptr + j.to(tl.int64) * INT
    acc = tl.zeros([BR], dtype=tl.float32)
    for it in tl.static_range(KITER_D):
        acc += _tile4(base, O_DW, O_DS, O_DB, rows, rmask, it * BKD, INT, hr, BKD, 64)
    wt = tl.load(w_ptr + j)
    tl.store(o_ptr + j.to(tl.int64) * HIDDEN + rows, acc * wt, mask=rmask)


@triton.jit
def _rank_sum(o_ptr, out_ptr, HIDDEN: tl.constexpr, TK: tl.constexpr, BLOCK: tl.constexpr):
    pn = tl.program_id(0)
    r = tl.program_id(1)
    cols = pn * BLOCK + tl.arange(0, BLOCK)
    m = cols < HIDDEN
    base = o_ptr + r.to(tl.int64) * TK * HIDDEN
    acc = tl.load(base + cols, mask=m, other=0.0)
    for k in tl.static_range(1, TK):
        acc = acc + tl.load(base + k * HIDDEN + cols, mask=m, other=0.0)   # rank order, sequential fp32
    tl.store(out_ptr + r.to(tl.int64) * HIDDEN + cols, acc, mask=m)


def moe_decode(x, expert_ids, weights, layer: int, map_t, slot_ptr_t, h_buf, o_buf, out, cfg=None):
    """x [R,2560] bf16|fp32 · expert_ids int32 [R,10] (device) · weights fp32 [R,10] ·
    map_t int32 [49*512] · slot_ptr_t int64 [<=25088] · h_buf [R,10,640] f32 ·
    o_buf [R,10,2560] f32 · out [R,2560] f32 -> out."""
    r = x.shape[0]
    if x.dim() != 2 or x.shape[1] != HID or not x.is_contiguous():
        raise ValueError("x must be a contiguous [R, 2560] tensor")
    if tuple(expert_ids.shape) != (r, TOPK) or expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous():
        raise ValueError("expert_ids must be contiguous int32 [R, 10]")
    if tuple(weights.shape) != (r, TOPK) or weights.dtype != torch.float32 or not weights.is_contiguous():
        raise ValueError("weights must be contiguous fp32 [R, 10]")
    if map_t.dtype != torch.int32 or slot_ptr_t.dtype != torch.int64:
        raise ValueError("map_t must be int32 and slot_ptr_t int64")
    for t, shape in ((h_buf, (r, TOPK, INTER)), (o_buf, (r, TOPK, HID)), (out, (r, HID))):
        if tuple(t.shape) != shape or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"buffer must be contiguous fp32 {shape}")
    c = dict(cfg) if cfg is not None else tuning.moe_config()
    c.setdefault("bkd", tuning.MOE_DEFAULT["bkd"])
    if c["bk"] % 64 or c["bkd"] % 64:
        raise ValueError("bk and bkd must be multiples of 64")
    n = r * TOPK
    gate_up_kwargs = {} if "num_stages" not in c else {"num_stages": c["num_stages"]}
    hd = _gate_up[(INTER // c["bn"], n)](x, expert_ids, map_t, slot_ptr_t, h_buf, layer,
                                    O_GW=O_GATE_W, O_GS=O_GATE_S, O_GB=O_GATE_B,
                                    O_UW=O_UP_W, O_US=O_UP_S, O_UB=O_UP_B,
                                    HIDDEN=HID, INT=INTER, TK=TOPK, BN=c["bn"], BK=c["bk"], KITER=-(-HID // c["bk"]),
                                    num_warps=c["num_warps"], **gate_up_kwargs)
    _note("moe_gate_up", hd)
    hd = _down[(HID // c["br"], n)](h_buf, expert_ids, weights, map_t, slot_ptr_t, o_buf, layer,
                               O_DW=O_DOWN_W, O_DS=O_DOWN_S, O_DB=O_DOWN_B,
                               HIDDEN=HID, INT=INTER, BR=c["br"], BKD=c["bkd"], KITER_D=-(-INTER // c["bkd"]),
                               num_warps=c["num_warps"])
    _note("moe_down", hd)
    hd = _rank_sum[(triton.cdiv(HID, 256), r)](o_buf, out, HIDDEN=HID, TK=TOPK, BLOCK=256)
    _note("moe_rank_sum", hd)
    return out


# --- Mix B 6-bit routed experts (STEP37): raw pool records, offsets from the ModelSpec -------
# Every byte offset comes from the spec's ExpertRecordLayout (nine contiguous pieces), so the
# kernels carry no hardcoded geometry. Scales and biases travel as bf16 halves packed two per
# int32 word (the packer's canonical layout); the kernels address them as half-words.


def _spec_offsets(spec) -> dict:
    """Word offsets of every record piece plus the kernel geometry, straight from the spec."""
    rec = spec.expert_record
    word = lambda name, kind: rec.piece(name, kind)[0] // 4
    return {
        "record_words": rec.bytes_total // 4,
        "up_words": word("up", "weight"),    # gate starts at word 0; up is the projection stride
        "down_words": word("down", "weight"),
        "sc": {"gate": word("gate", "scales"), "up": word("up", "scales"), "down": word("down", "scales")},
        "bi": {"gate": word("gate", "biases"), "up": word("up", "biases"), "down": word("down", "biases")},
        "ng": {"gate": spec.hidden_size // spec.group_size, "up": spec.hidden_size // spec.group_size,
               "down": spec.moe_intermediate // spec.group_size},
        "words_row": spec.hidden_size * 6 // 32,   # per-row packed words for gate/up (768)
        "words_row_down": spec.moe_intermediate * 6 // 32,  # for down (320)
        "rows_gate_up": spec.moe_intermediate,
        "rows_down": spec.hidden_size,
    }


@triton.jit
def _moe6_proj(base_ptr, ids_ptr, x_ptr, y_ptr,
               RECORD_WORDS: tl.constexpr, PROJ_OFF: tl.constexpr,
               SC_OFF: tl.constexpr, BI_OFF: tl.constexpr,
               NG: tl.constexpr, WORDS_ROW: tl.constexpr, BR: tl.constexpr, Y_STRIDE: tl.constexpr):
    """One projection of one top-k 6-bit record straight from the pool: program (eidx, blk)
    covers BR rows. Codes unpack with the two MLX word crossings; scales/biases are bf16
    halves packed two per int32 word."""
    eidx = tl.program_id(0)
    blk = tl.program_id(1)
    pool = base_ptr.to(tl.pointer_type(tl.int32))  # the pool arrives as a plain device address
    eid = tl.load(ids_ptr + eidx)
    rec = eid.to(tl.int64) * RECORD_WORDS           # record base; piece offsets are absolute
    wbase = rec + PROJ_OFF                          # the projection's weight block
    rows = blk * BR + tl.arange(0, BR)
    acc = tl.zeros((BR,), tl.float32)
    j = tl.arange(0, 64)
    woff = (6 * j) // 32
    shift = (6 * j) % 32
    cross = (shift == 30) | (shift == 28)
    wn_off = tl.where(cross, 1, 0)
    for g in range(0, NG):
        off = wbase + rows[:, None] * WORDS_ROW + g * 12
        w = tl.load(pool + off + woff[None, :])
        wn = tl.load(pool + off + woff[None, :] + wn_off[None, :])
        v = tl.where(shift[None, :] == 30, ((w >> 30) & 3) | ((wn & 15) << 2),
            tl.where(shift[None, :] == 28, ((w >> 28) & 15) | ((wn & 3) << 4), (w >> shift[None, :]) & 63))
        x = tl.load(x_ptr + g * 64 + j)
        sidx = rows[:, None] * NG + g
        s_w = tl.load(pool + rec + SC_OFF + sidx // 2)
        b_w = tl.load(pool + rec + BI_OFF + sidx // 2)
        sh = (sidx % 2) * 16
        s = ((s_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        b = ((b_w >> sh) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        deq = v.to(tl.float32) * s + b
        acc += tl.sum(deq * x[None, :], axis=1)
    tl.store(y_ptr + eidx * Y_STRIDE + rows, acc)  # the out view may sit inside a [k, 2, inter] buffer


def moe6_proj(base_addr: int, expert_ids, x, out, spec, proj: str, br: int = 8, num_warps: int = 4):
    """proj in {"gate", "up", "down"}: out[eidx, row] = W_proj(record(eid)) @ x, fp32.
    base_addr is the pool device address; expert_ids are pool-local slot ids (int32 device)."""
    import torch
    import triton
    o = _spec_offsets(spec)
    cfg = {"gate": (o["ng"]["gate"], o["words_row"], 0, o["sc"]["gate"], o["bi"]["gate"]),
           "up": (o["ng"]["up"], o["words_row"], o["up_words"], o["sc"]["up"], o["bi"]["up"]),
           "down": (o["ng"]["down"], o["words_row_down"], o["down_words"], o["sc"]["down"], o["bi"]["down"])}
    ng, words_row, proj_off, sc_off, bi_off = cfg[proj]
    rows_total = o["rows_gate_up"] if proj in ("gate", "up") else o["rows_down"]
    k = ng * 64  # the projection's contraction length, checked against x below
    if x.numel() != k:
        raise ValueError(f"{proj} takes x of K={k}, got {tuple(x.shape)}")
    topk = expert_ids.numel()
    if out.shape != (topk, rows_total):
        raise ValueError(f"out must be {(topk, rows_total)}")
    if rows_total % br:
        raise ValueError(f"rows {rows_total} must be a multiple of br={br}")
    h = _moe6_proj[(topk, rows_total // br)](
        base_addr, expert_ids, x, out,
        RECORD_WORDS=o["record_words"], PROJ_OFF=proj_off, SC_OFF=sc_off, BI_OFF=bi_off,
        NG=ng, WORDS_ROW=words_row, BR=br, Y_STRIDE=out.stride(0), num_warps=num_warps)
    _note(f"moe6_{proj}", h)
    return out


def moe6_gateup(base_addr: int, expert_ids, x, h, spec, br: int = 8, num_warps: int = 4):
    """Gate and up together: h[e, proj, row] with proj 0 = gate, 1 = up."""
    import torch
    inter = spec.moe_intermediate
    topk = expert_ids.numel()
    if h.shape != (topk, 2, inter):
        raise ValueError(f"h must be {(topk, 2, inter)}, got {tuple(h.shape)}")
    for proj, idx in (("gate", 0), ("up", 1)):
        moe6_proj(base_addr, expert_ids, x, h[:, idx, :], spec, proj, br, num_warps)
    return h

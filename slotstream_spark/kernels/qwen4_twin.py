"""Numpy twins of the Qwen4 kernels' byte reading and linear math.

Each function mirrors the index expressions and rounding points of its kernel:
the bf16 stores, the fp32 accumulators, the split-K chunk order and the rank
order. The twins never import torch and never `qwen4_artifact` (so the tests
cross-check them against point 1's codecs), only numpy and `kernels.layout`.
Only numpy APIs present in both 2.4 (container) and 2.5 (Mac) are used.
"""
import numpy as np

from slotstream_spark.kernels import layout


# --- bf16 ---------------------------------------------------------------------
def bf16_to_f32(bits) -> np.ndarray:
    """uint16 bf16 bits -> float32: the 16-bit pattern in the high half of an f32."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def to_bf16_bits(x) -> np.ndarray:
    """float32 -> uint16 bf16 bits, round to nearest even. Inputs are finite;
    NaN maps to the canonical 0x7FC0."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    is_nan = ((u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) \
        & ((u & np.uint32(0x007FFFFF)) != 0)
    r = ((u >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bits = ((u + r) >> 16).astype(np.uint16)
    return np.where(is_nan, np.uint16(0x7FC0), bits)


def half_word(words_i32, index) -> np.ndarray:
    """The two-bf16-halves-per-int32-word rule: half `i` lives in word `i // 2`
    at bits `(i % 2) * 16`. `index` may be an array of half indices."""
    u = np.asarray(words_i32, dtype=np.int32).view(np.uint32)
    idx = np.asarray(index, dtype=np.int64)
    return ((u[idx // 2] >> ((idx % 2) * 16).astype(np.uint32)) & np.uint32(0xFFFF)).astype(np.uint16)


# --- 6-bit codes --------------------------------------------------------------
def unpack6(words_i32, values: int) -> np.ndarray:
    """int32 [R, W] packed 6-bit codes -> uint8 [R, values]. Element j sits in
    word (6j)//32 at shift (6j)%32; shifts 30 and 28 continue into the next word
    (the two MLX word crossings of the g64 packing)."""
    words = np.asarray(words_i32, dtype=np.int32)
    r, total = words.shape
    if values % 16:
        raise ValueError(f"6-bit unpack reads whole 16-element groups, values={values}")
    if total < values * 6 // 32:
        raise ValueError(f"words too short: {total} for {values} values")
    u = np.ascontiguousarray(words).view(np.uint32)
    j = np.arange(values)
    widx = (6 * j) // 32
    shift = (6 * j) % 32
    out = np.empty((r, values), dtype=np.uint8)
    plain = (shift != 30) & (shift != 28)
    jj = j[plain]
    out[:, jj] = ((u[:, widx[plain]] >> shift[plain].astype(np.uint32)) & np.uint32(63)).astype(np.uint8)
    # the two word crossings, exactly as the kernels write them: shift 30 gives
    # ((w>>30)&3)|((wn&15)<<2), shift 28 gives ((w>>28)&15)|((wn&3)<<4)
    for cut, wmask, nmask, nshift in ((30, 3, 15, 2), (28, 15, 3, 4)):
        jj = j[shift == cut]
        if jj.size:
            w = u[:, widx[shift == cut]]
            wn = u[:, widx[shift == cut] + 1]
            out[:, jj] = (((w >> cut) & wmask) | ((wn & nmask) << nshift)).astype(np.uint8)
    return out


def record_part(record_words_i32, proj: str, spec) -> tuple:
    """One projection of one 6-bit expert record, indexed exactly as `_moe6_proj`
    does: the weight block at the projection's word offset, then the bf16 scale
    and bias halves at word `off + half // 2`, half `row * groups + g`.

    record_words_i32 is int32 [record_words] -> (codes uint8 [rows, k],
    scales uint16 [rows, groups], biases uint16 [rows, groups])."""
    o = layout.spec_offsets(spec)
    proj_off = {"gate": 0, "up": o["up_words"], "down": o["down_words"]}[proj]
    ng = o["ng"][proj]
    words_row = o["words_row"] if proj in ("gate", "up") else o["words_row_down"]
    rows = o["rows_gate_up"] if proj in ("gate", "up") else o["rows_down"]
    words = np.asarray(record_words_i32, dtype=np.int32).reshape(-1)
    codes = unpack6(words[proj_off:proj_off + rows * words_row].reshape(rows, words_row), ng * 64)
    half = np.arange(rows * ng)
    sc_words = words[o["sc"][proj]:o["sc"][proj] + (rows * ng + 1) // 2]
    bi_words = words[o["bi"][proj]:o["bi"][proj] + (rows * ng + 1) // 2]
    scales = half_word(sc_words, half).reshape(rows, ng)
    biases = half_word(bi_words, half).reshape(rows, ng)
    return codes, scales, biases


# --- 8-bit residents ----------------------------------------------------------
def resident_codes8(qwords_i32) -> np.ndarray:
    """int32 [n, k // 4] of one 8-bit resident -> uint8 [n, k]: the little-endian
    byte view, exactly `w.q.view(torch.uint8)` in `_gemv_affine8`."""
    words = np.asarray(qwords_i32, dtype=np.int32)
    return np.ascontiguousarray(words).view("<u1").reshape(words.shape[0], words.shape[1] * 4)


def _dequant8(codes_u8, scales_u16, biases_u16, group_size: int) -> np.ndarray:
    """8-bit dequant in fp32: q * s + b with the group's bf16 scale and bias."""
    n, k = codes_u8.shape
    g = k // group_size
    s = np.repeat(bf16_to_f32(scales_u16), group_size, axis=-1)
    b = np.repeat(bf16_to_f32(biases_u16), group_size, axis=-1)
    return codes_u8.astype(np.float32) * s + b


# --- n-gram table ---------------------------------------------------------------
def ngram_row_parts(table_words, ids, spec) -> tuple:
    """Rows `ids` of the resident table (int32 [rows, row_words]) ->
    (codes uint8 [n, values], scales uint16 [n, groups], biases uint16 [n, groups]),
    reading the word fields of `layout.ngram_row_words`. ValueError unless the
    spec carries 6-bit codes at group 64 (the only format the kernel reads)."""
    if spec.ngram_bits != 6 or spec.group_size != 64:
        raise ValueError(f"ngram_row_parts reads 6-bit g64 rows, got bits={spec.ngram_bits} "
                         f"group={spec.group_size}")
    w = layout.ngram_row_words(spec)
    table = np.asarray(table_words, dtype=np.int32)
    ids = np.asarray(ids, dtype=np.int64)
    sel = np.ascontiguousarray(table[ids])
    codes = unpack6(sel[:, :w["code_words"]], w["values"])
    g = w["groups"]
    n = ids.shape[0]
    # each row carries its own scale words after the codes: half h = row * g + i
    # lives in word row * row_words + scale_word0 + i // 2 at bits (i % 2) * 16
    flat = sel.reshape(-1)
    h = np.arange(n * g)
    i = h % g
    row = h // g
    scales = _halves(flat, row * w["row_words"] + w["scale_word0"] + i // 2, i % 2).reshape(n, g)
    biases = _halves(flat, row * w["row_words"] + w["bias_word0"] + i // 2, i % 2).reshape(n, g)
    return codes, scales, biases


def _halves(words_u32_indexable, word_pos, half_in_word) -> np.ndarray:
    """uint16 halves at word positions `word_pos`, half index `half_in_word` in each word."""
    u = np.asarray(words_u32_indexable, dtype=np.int32).view(np.uint32)
    sh = (np.asarray(half_in_word, dtype=np.int64) % 2).astype(np.uint32) * np.uint32(16)
    return ((u[np.asarray(word_pos, dtype=np.int64)] >> sh) & np.uint32(0xFFFF)).astype(np.uint16)


def ple_rows6(table_words, ids, spec) -> np.ndarray:
    """The `ple_rows6` kernel: dequantize the selected rows, `q * s + b` in fp32
    with each group's scale and bias repeated over its 64 values, one bf16
    rounding -> uint16 [n, values]."""
    codes, scales, biases = ngram_row_parts(table_words, ids, spec)
    per = spec.group_size          # values per group (the repeat over j // 64)
    val = codes.astype(np.float32) * np.repeat(bf16_to_f32(scales), per, axis=-1) \
        + np.repeat(bf16_to_f32(biases), per, axis=-1)
    return to_bf16_bits(val)


# --- dense GEMVs ----------------------------------------------------------------
def _chunk_order(k: int, block_k: int, split_k: int) -> list:
    """The split-K work split of `gemv_affine.py`: kchunk = ceil(ceil(K/block_k)/split_k)
    * block_k; each split covers [s * kchunk, min((s + 1) * kchunk, K)) in block_k blocks."""
    kchunk = -(-(-(-k // block_k)) // split_k) * block_k
    spans = []
    for s in range(split_k):
        lo = s * kchunk
        hi = min(lo + kchunk, k)
        if lo >= hi:
            continue
        spans.append([(k0, min(k0 + block_k, hi)) for k0 in range(lo, hi, block_k)])
    return spans


def gemv8(x_f32, qwords_i32, qscales_u16, qbiases_u16, *, group_size: int, block_k: int,
          split_k: int) -> np.ndarray:
    """Twin of `_gemv_affine8` (+ `_splitk_reduce`): x fp32 [R, K], codes int32
    [N, K // 4], bf16 halves uint16 [N, K // group_size] -> fp32 [R, N].

    Dequantize `q * s + b` in fp32, then `p = deq * x` in fp32. Each split sums its
    block_k blocks in ascending k0 order in fp32; the splits are then added in
    index order, as `_splitk_reduce` does."""
    codes = resident_codes8(qwords_i32)
    deq = _dequant8(codes, qscales_u16, qbiases_u16, group_size)
    n, k = deq.shape
    x = np.asarray(x_f32, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != k:
        raise ValueError(f"x must be [R, {k}], got {x.shape}")
    out = np.zeros((x.shape[0], n), dtype=np.float32)
    spans = _chunk_order(k, block_k, split_k)
    for s, blocks in enumerate(spans):
        acc = np.zeros((x.shape[0], n), dtype=np.float32)
        for lo, hi in blocks:
            p = deq[:, lo:hi] * x[:, None, lo:hi]
            acc += p.sum(axis=2, dtype=np.float32)
        out += acc
    return out


def gemv_dense(x_f32, w_bits_u16, *, block_k: int, split_k: int) -> np.ndarray:
    """Twin of `_gemv_dense`: bf16 bits uint16 [N, K] widened to fp32, same chunk
    and split order as `gemv8` -> fp32 [R, N]."""
    w = bf16_to_f32(w_bits_u16)
    n, k = w.shape
    x = np.asarray(x_f32, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != k:
        raise ValueError(f"x must be [R, {k}], got {x.shape}")
    out = np.zeros((x.shape[0], n), dtype=np.float32)
    for blocks in _chunk_order(k, block_k, split_k):
        acc = np.zeros((x.shape[0], n), dtype=np.float32)
        for lo, hi in blocks:
            p = w[:, lo:hi] * x[:, None, lo:hi]
            acc += p.sum(axis=2, dtype=np.float32)
        out += acc
    return out


# --- routed experts ---------------------------------------------------------------
def moe6_proj(pool_i32, slots, x_f32, proj: str, spec) -> np.ndarray:
    """Twin of `moe6_proj`: pool int32 [slots, record_words], pool-local slot ids,
    x fp32 [K] -> fp32 [len(slots), rows], groups g = 0..groups-1 accumulated in
    order, exactly the kernel's per-group `acc += sum(deq * x)`."""
    o = layout.spec_offsets(spec)
    ng = o["ng"][proj]
    pool = np.asarray(pool_i32, dtype=np.int32)
    slots = np.asarray(slots, dtype=np.int64)
    x = np.asarray(x_f32, dtype=np.float32)
    if x.ndim != 1 or x.shape[0] != ng * 64:
        raise ValueError(f"{proj} takes x of K={ng * 64}, got {x.shape}")
    out = np.zeros((slots.shape[0], o["rows_gate_up"] if proj in ("gate", "up")
                    else o["rows_down"]), dtype=np.float32)
    for i, slot in enumerate(slots):
        codes, scales, biases = record_part(pool[slot], proj, spec)
        s = bf16_to_f32(scales)
        b = bf16_to_f32(biases)
        acc = out[i]
        for g in range(ng):
            deq = codes[:, g * 64:(g + 1) * 64].astype(np.float32) * s[:, g:g + 1] \
                + b[:, g:g + 1]
            acc += (deq * x[g * 64:(g + 1) * 64]).sum(axis=1, dtype=np.float32)
        out[i] = acc
    return out


def moe6_decode(pool, slots, weights_f32, x_f32, spec) -> np.ndarray:
    """Twin of the Step decode composition: gate and up per rank, `h = g * (1/(1+exp(-g))) * u`
    in fp32, down per rank, then `acc = acc + w[i] * y[i]` in rank order -> fp32 [H]."""
    slots = np.asarray(slots, dtype=np.int64)
    weights = np.asarray(weights_f32, dtype=np.float32)
    x = np.asarray(x_f32, dtype=np.float32)
    g = moe6_proj(pool, slots, x, "gate", spec)
    u = moe6_proj(pool, slots, x, "up", spec)
    h = g * (np.float32(1.0) / (np.float32(1.0) + np.exp(-g))) * u
    acc = np.zeros(x.shape[0], dtype=np.float32)
    for i in range(slots.shape[0]):
        y = moe6_proj(pool, slots[i:i + 1], h[i], "down", spec)
        acc = acc + weights[i] * y[0]
    return acc


def fused_moe6(x_bits, row_token, row_weight_f32, slots, pool, spec) -> np.ndarray:
    """Twin of the fused prefill along the `_wtile6` rounding path: x bf16 bits
    [T, H]; the dequantized gate, up and down tiles are rounded to bf16; the dots
    accumulate in fp32; `h = silu(g) * u` is rounded to bf16; `y = (h @ Wd^T) * weight`
    in fp32 -> fp32 [R, H]. Rows with a negative slot come back as zeros."""
    o = layout.spec_offsets(spec)
    x_bits = np.asarray(x_bits, dtype=np.uint16)
    row_token = np.asarray(row_token, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    weights = np.asarray(row_weight_f32, dtype=np.float32)
    r = row_token.shape[0]
    t = x_bits.shape[0]
    if row_token.shape[0] != r or slots.shape[0] != r or weights.shape[0] != r:
        raise ValueError("row_token/row_weight/slots must have one length")
    x_f32 = bf16_to_f32(x_bits)
    out = np.zeros((r, spec.hidden_size), dtype=np.float32)
    for i in range(r):
        slot = slots[i]
        if slot < 0:
            continue
        gate = _proj_bf16(pool, slot, "gate", spec)
        up = _proj_bf16(pool, slot, "up", spec)
        down = _proj_bf16(pool, slot, "down", spec)
        x_row = x_f32[row_token[i]]
        g = (x_row[None, :] @ gate.T)[0]
        u = (x_row[None, :] @ up.T)[0]
        h = g / (np.float32(1.0) + np.exp(-g)) * u
        h_bits = to_bf16_bits(h)
        y = (bf16_to_f32(h_bits)[None, :] @ down.T)[0]
        out[i] = y * weights[i]
    return out


def _proj_bf16(pool_i32, slot, proj: str, spec) -> np.ndarray:
    """Dequantized bf16 [rows, K] of one projection: `q * s + b` in fp32 with each
    group's bf16 scale and bias repeated over its 64 values, one bf16 rounding,
    the `_wtile6` value rule."""
    codes, scales, biases = record_part(np.asarray(pool_i32, dtype=np.int32)[slot], proj, spec)
    val = codes.astype(np.float32) * np.repeat(bf16_to_f32(scales), 64, axis=-1) \
        + np.repeat(bf16_to_f32(biases), 64, axis=-1)
    return bf16_to_f32(to_bf16_bits(val))


def combine_rank_order(out_rows, t: int, k: int) -> np.ndarray:
    """Twin of `fused_moe_affine.combine_rank_order`: fp32 [t*k, H], row = token*k + rank
    -> fp32 [t, H], summed in rank order with one fp32 add per rank."""
    v = np.asarray(out_rows, dtype=np.float32).reshape(t, k, -1)
    acc = np.array(v[:, 0], dtype=np.float32)
    for rank in range(1, k):
        acc = acc + v[:, rank]
    return acc


def rel_l2(a, ref) -> float:
    """||a - ref|| / ||ref|| in float64, the contract's op metric."""
    a64 = np.asarray(a, dtype=np.float64)
    ref64 = np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(a64 - ref64) / np.linalg.norm(ref64))

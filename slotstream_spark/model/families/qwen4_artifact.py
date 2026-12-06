"""Byte contract of the `qwen4-mixb-v1` artifact: codecs, addressing, residents, manifest.

This module is the single source of every byte rule of the Qwen4 artifact, shared by the
packer (build point 2) and the loader (`qwen4_loader.py`): the record and n-gram row codecs,
the record, chunk and shard addressing, the resident set and its safetensors header, and the
manifest template with its fail-closed check. The packer and the loader call the SAME functions,
so a writer whose layout differs from the reader cannot exist (the Step pack defect,
`familias-step-h3-pack.md`).

numpy only; torch is never imported here.
"""
import json
import re

import numpy as np

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families.qwen4 import QWEN4

FORMAT = "qwen4-mixb-v1"
EXPERTS_FILE = "experts.bin"
RESIDENTS_FILE = "residents.safetensors"
NGRAM_FILE = "ngram.bin"
MANIFEST_FILE = "manifest.json"
CHUNK_BYTES = 1 << 30
PREFIX = "model.language_model."
EMBED_NAME = "model.language_model.embed_tokens.weight"

_HEX64 = re.compile(r"[0-9a-f]{64}")


# --- bit codecs ---------------------------------------------------------------
def pack_codes(q: np.ndarray, bits: int) -> np.ndarray:
    """uint8 [R, K] codes -> int32 [R, K * bits // 32], the MLX affine little-endian stream.

    Bits 8: the contiguous bytes viewed as int32. Bits 6: each group of 16 codes c0..c15
    becomes three words with the crossings of `kernels/affine_ref.pack6` (code 5 straddles
    words 0/1, code 10 straddles words 1/2).
    """
    if bits not in (6, 8):
        raise ValueError(f"unsupported bits={bits}")
    q = np.asarray(q)
    if q.ndim != 2 or q.dtype != np.uint8:
        raise ValueError(f"q must be 2-D uint8, got shape {q.shape} dtype {q.dtype}")
    r, k = q.shape
    if bits == 8:
        if k % 4:
            raise ValueError(f"8-bit packing needs K a multiple of 4, K={k}")
        return np.ascontiguousarray(q).view("<i4")
    if k % 16:
        raise ValueError(f"6-bit packing packs 16 elements per group, K={k}")
    if q.size and int(q.max()) >= 64:
        raise ValueError("6-bit codes must be 0..63")
    t = q.reshape(r, k // 16, 16).astype(np.uint64)
    w0 = t[..., 0] | t[..., 1] << 6 | t[..., 2] << 12 | t[..., 3] << 18 | t[..., 4] << 24 \
        | (t[..., 5] & 3) << 30
    w1 = (t[..., 5] >> 2) | t[..., 6] << 4 | t[..., 7] << 10 | t[..., 8] << 16 \
        | t[..., 9] << 22 | (t[..., 10] & 15) << 28
    w2 = (t[..., 10] >> 4) | t[..., 11] << 2 | t[..., 12] << 8 | t[..., 13] << 14 \
        | t[..., 14] << 20 | t[..., 15] << 26
    w = np.stack([w0, w1, w2], axis=-1).astype(np.uint32)
    return np.ascontiguousarray(w).view(np.int32).reshape(r, k // 16 * 3)


def unpack_codes(words: np.ndarray, bits: int) -> np.ndarray:
    """int32 [R, W] -> uint8 [R, W * 32 // bits]: the exact inverse of `pack_codes`."""
    if bits not in (6, 8):
        raise ValueError(f"unsupported bits={bits}")
    words = np.asarray(words)
    if words.ndim != 2 or words.dtype != np.int32:
        raise ValueError(f"words must be 2-D int32, got shape {words.shape} dtype {words.dtype}")
    r, total = words.shape
    if bits == 8:
        return np.ascontiguousarray(words).view(np.uint8).reshape(r, total * 4)
    if total % 3:
        raise ValueError(f"6-bit rows need a multiple of 3 int32 words, got {total}")
    u = np.ascontiguousarray(words).view(np.uint32).reshape(r, total // 3, 3)
    w0, w1, w2 = u[..., 0], u[..., 1], u[..., 2]
    out = np.empty((r, total // 3, 16), dtype=np.uint32)
    out[..., 0] = w0 & 63
    out[..., 1] = (w0 >> 6) & 63
    out[..., 2] = (w0 >> 12) & 63
    out[..., 3] = (w0 >> 18) & 63
    out[..., 4] = (w0 >> 24) & 63
    out[..., 5] = ((w0 >> 30) & 3) | ((w1 & np.uint32(15)) << 2)
    out[..., 6] = (w1 >> 4) & 63
    out[..., 7] = (w1 >> 10) & 63
    out[..., 8] = (w1 >> 16) & 63
    out[..., 9] = (w1 >> 22) & 63
    out[..., 10] = ((w1 >> 28) & 15) | ((w2 & np.uint32(3)) << 4)
    out[..., 11] = (w2 >> 2) & 63
    out[..., 12] = (w2 >> 8) & 63
    out[..., 13] = (w2 >> 14) & 63
    out[..., 14] = (w2 >> 20) & 63
    out[..., 15] = (w2 >> 26) & 63
    return out.astype(np.uint8).reshape(r, total * 32 // 6)


# --- expert record ------------------------------------------------------------
def record_shapes(spec) -> dict:
    """{proj: (rows, k)} of the three expert projections: gate/up [I, H], down [H, I]."""
    return {"gate": (spec.moe_intermediate, spec.hidden_size),
            "up": (spec.moe_intermediate, spec.hidden_size),
            "down": (spec.hidden_size, spec.moe_intermediate)}


def encode_record(spec, parts: dict) -> np.ndarray:
    """{proj: (q uint8 [rows, k], scales uint16 [rows, k // gs], biases uint16 [rows, k // gs])}
    -> uint8 [spec.expert_record.bytes_total]: packed codes at `piece(proj, "weight")`, the
    scales and biases as row-major little-endian bf16 at `piece(proj, "scales"/"biases")`."""
    rec = np.zeros(spec.expert_record.bytes_total, dtype=np.uint8)
    shapes = record_shapes(spec)
    gs = spec.group_size
    for proj in ("gate", "up", "down"):
        rows, k = shapes[proj]
        if proj not in parts:
            raise ValueError(f"encode_record: parts is missing {proj!r}")
        q, s, b = parts[proj]
        q, s, b = np.asarray(q), np.asarray(s), np.asarray(b)
        if q.dtype != np.uint8 or q.shape != (rows, k):
            raise ValueError(f"{proj}: codes must be uint8 {(rows, k)}, got {q.shape} {q.dtype}")
        if q.size and int(q.max()) >= 2 ** spec.experts_bits:
            raise ValueError(f"{proj}: codes must be < 2**{spec.experts_bits}")
        groups = k // gs
        if s.dtype != np.uint16 or s.shape != (rows, groups):
            raise ValueError(f"{proj}: scales must be uint16 {(rows, groups)}, "
                             f"got {s.shape} {s.dtype}")
        if b.dtype != np.uint16 or b.shape != (rows, groups):
            raise ValueError(f"{proj}: biases must be uint16 {(rows, groups)}, "
                             f"got {b.shape} {b.dtype}")
        wbytes = pack_codes(q, spec.experts_bits).view("<u4").tobytes()
        sbytes = np.ascontiguousarray(s, dtype="<u2").tobytes()
        bbytes = np.ascontiguousarray(b, dtype="<u2").tobytes()
        for kind, blob in (("weight", wbytes), ("scales", sbytes), ("biases", bbytes)):
            off, ln = spec.expert_record.piece(proj, kind)
            if len(blob) != ln:
                raise ValueError(f"{proj}.{kind}: {len(blob)} B does not fill the piece of {ln} B")
            rec[off:off + ln] = np.frombuffer(blob, dtype=np.uint8)
    return rec


def decode_record(spec, record: np.ndarray) -> dict:
    """uint8 [bytes_total] or int32 [bytes_total // 4] -> the parts of `encode_record`."""
    record = np.asarray(record)
    total = spec.expert_record.bytes_total
    if record.dtype == np.int32:
        if record.size * 4 != total:
            raise ValueError(f"record must be int32 [{total // 4}], got shape {record.shape}")
        raw = np.ascontiguousarray(record).reshape(-1).view(np.uint8)
    elif record.dtype == np.uint8:
        if record.size != total:
            raise ValueError(f"record must be uint8 [{total}], got shape {record.shape}")
        raw = record.reshape(-1)
    else:
        raise ValueError(f"record dtype must be uint8 or int32, got {record.dtype}")
    shapes = record_shapes(spec)
    gs = spec.group_size
    out = {}
    for proj in ("gate", "up", "down"):
        rows, k = shapes[proj]
        woff, wln = spec.expert_record.piece(proj, "weight")
        words = raw[woff:woff + wln].view("<i4").reshape(rows, (wln // 4) // rows)
        q = unpack_codes(words, spec.experts_bits)
        soff, sln = spec.expert_record.piece(proj, "scales")
        boff, bln = spec.expert_record.piece(proj, "biases")
        scales = raw[soff:soff + sln].view("<u2").reshape(rows, k // gs)
        biases = raw[boff:boff + bln].view("<u2").reshape(rows, k // gs)
        out[proj] = (q, scales, biases)
    return out


# --- addressing ---------------------------------------------------------------
def num_records(spec) -> int:
    return len(spec.pool_layer_map) * spec.num_experts


def record_id(spec, layer: int, expert: int) -> int:
    if layer not in spec.pool_layer_map:
        raise ValueError(f"layer {layer} is outside the pool map {spec.pool_layer_map}")
    if not 0 <= expert < spec.num_experts:
        raise ValueError(f"expert {expert} outside [0, {spec.num_experts})")
    return spec.model_to_pool(layer) * spec.num_experts + expert


def record_offset(spec, rid: int) -> int:
    if not 0 <= rid < num_records(spec):
        raise ValueError(f"record id {rid} outside [0, {num_records(spec)})")
    return rid * spec.expert_record.bytes_total


def chunk_geometry(spec, chunk_bytes: int = CHUNK_BYTES) -> dict:
    per_chunk = chunk_bytes // spec.expert_record.bytes_total
    if per_chunk == 0:
        raise ValueError(f"chunk_bytes {chunk_bytes} holds no record of "
                         f"{spec.expert_record.bytes_total} B")
    records = num_records(spec)
    return {"records": records, "records_per_chunk": per_chunk,
            "chunks": -(-records // per_chunk), "last_chunk_records": records % per_chunk or per_chunk}


def chunk_of(spec, rid: int, chunk_bytes: int = CHUNK_BYTES) -> tuple[int, int]:
    return divmod(rid, chunk_geometry(spec, chunk_bytes)["records_per_chunk"])


def chunk_records(spec, chunk: int, chunk_bytes: int = CHUNK_BYTES) -> range:
    geo = chunk_geometry(spec, chunk_bytes)
    if not 0 <= chunk < geo["chunks"]:
        raise ValueError(f"chunk {chunk} outside [0, {geo['chunks']})")
    start = chunk * geo["records_per_chunk"]
    return range(start, min(start + geo["records_per_chunk"], geo["records"]))


# --- n-gram table ---------------------------------------------------------------
def ngram_fields(spec) -> dict[str, tuple[int, int]]:
    """Byte field of one table row: `{field: (start, end)}` inside the row bytes."""
    w = spec.ngram_row_values * spec.ngram_bits // 8
    g = spec.ngram_row_values // spec.group_size
    return {"weight": (0, w), "scales": (w, w + 2 * g), "biases": (w + 2 * g, w + 4 * g)}


def ngram_row_bytes_of(spec) -> int:
    w = spec.ngram_row_values * spec.ngram_bits // 8
    g = spec.ngram_row_values // spec.group_size
    row = w + 4 * g
    if row != qwen4.ngram_row_bytes(spec.ngram_bits, spec.group_size):
        raise ValueError(f"row bytes {row} disagree with the spec's "
                         f"{qwen4.ngram_row_bytes(spec.ngram_bits, spec.group_size)}")
    return row


def ngram_total_bytes(spec) -> int:
    return spec.ngram_rows * ngram_row_bytes_of(spec)


def encode_ngram_rows(spec, q, scales, biases) -> np.ndarray:
    """uint8 [n, values], uint16 [n, groups], uint16 [n, groups] -> uint8 [n, row_bytes]:
    packed codes in the weight field, scales and biases as little-endian bf16."""
    fields = ngram_fields(spec)
    row = ngram_row_bytes_of(spec)
    q, s, b = np.asarray(q), np.asarray(scales), np.asarray(biases)
    n, v = q.shape
    g = spec.ngram_row_values // spec.group_size
    if q.dtype != np.uint8 or v != spec.ngram_row_values:
        raise ValueError(f"codes must be uint8 [n, {spec.ngram_row_values}], got {q.shape} {q.dtype}")
    if q.size and int(q.max()) >= 2 ** spec.ngram_bits:
        raise ValueError(f"codes must be < 2**{spec.ngram_bits}")
    for name, arr in (("scales", s), ("biases", b)):
        if arr.dtype != np.uint16 or arr.shape != (n, g):
            raise ValueError(f"{name} must be uint16 {(n, g)}, got {arr.shape} {arr.dtype}")
    out = np.zeros((n, row), dtype=np.uint8)
    wb = pack_codes(q, spec.ngram_bits).view("<u4").tobytes()
    out[:, fields["weight"][0]:fields["weight"][1]] = (
        np.frombuffer(wb, dtype=np.uint8).reshape(n, fields["weight"][1] - fields["weight"][0])
        if wb else 0)
    out[:, fields["scales"][0]:fields["scales"][1]] = (
        np.ascontiguousarray(s, dtype="<u2").view(np.uint8))
    out[:, fields["biases"][0]:fields["biases"][1]] = (
        np.ascontiguousarray(b, dtype="<u2").view(np.uint8))
    return out


def decode_ngram_rows(spec, rows: np.ndarray) -> tuple:
    """uint8 [n, row_bytes] -> (codes uint8 [n, values], scales uint16, biases uint16)."""
    rows = np.asarray(rows)
    row = ngram_row_bytes_of(spec)
    if rows.ndim != 2 or rows.dtype != np.uint8 or rows.shape[1] != row:
        raise ValueError(f"rows must be uint8 [n, {row}], got {rows.shape} {rows.dtype}")
    fields = ngram_fields(spec)
    n = rows.shape[0]
    q = unpack_codes(np.ascontiguousarray(rows[:, fields["weight"][0]:fields["weight"][1]])
                     .view("<i4"), spec.ngram_bits)
    scales = np.ascontiguousarray(rows[:, fields["scales"][0]:fields["scales"][1]]).view("<u2")
    biases = np.ascontiguousarray(rows[:, fields["biases"][0]:fields["biases"][1]]).view("<u2")
    return q, scales, biases


def ngram_shard_of(spec, row_id: int) -> tuple[int, int]:
    if not 0 <= row_id < spec.ngram_rows:
        raise ValueError(f"row id {row_id} outside [0, {spec.ngram_rows})")
    return divmod(row_id, spec.ngram_rows_per_shard)


def ngram_row_offset(spec, row_id: int) -> int:
    if not 0 <= row_id < spec.ngram_rows:
        raise ValueError(f"row id {row_id} outside [0, {spec.ngram_rows})")
    return row_id * ngram_row_bytes_of(spec)


def ngram_shard_name(spec, shard: int) -> str:
    if not 0 <= shard < spec.ngram_parts:
        raise ValueError(f"shard {shard} outside [0, {spec.ngram_parts})")
    return f"{PREFIX}layers.{spec.ple_layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"


# --- resident set ---------------------------------------------------------------
def resident_layout(spec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Every checkpoint tensor the artifact keeps as a resident: name -> (kind, shape).

    Kinds: "affine" (quantized at `spec.residents_bits`), "raw_bf16" and "ngram_buffers".
    The enumeration is derived from `spec` fields only, never from `qwen4` module constants,
    and in file order: the embedding first, then the tensors of each layer, the
    hyper-connection mixer and `lm_head` last. The header of `residents.safetensors` must
    equal this set exactly (names, dtypes, shapes) via `check_residents_header`.
    """
    h = spec.hidden_size
    s = spec.hc_count * h
    r = spec.hc_lowrank
    kd = spec.gdn_key_heads * spec.gdn_key_dim
    vd = spec.gdn_value_heads * spec.gdn_value_dim
    c = 2 * kd + vd
    d = spec.head_dim
    p = spec.ple_embed_dim
    si = spec.shared_expert_intermediate
    v = spec.vocab_size
    e = spec.num_experts
    hc4 = (("attn_hyper_connection.hc_norm.weight", "raw_bf16", (s,)),
           ("attn_hyper_connection.block_inject_weight.weight", "raw_bf16",
            (spec.hc_count, s)),
           ("attn_hyper_connection.input_mix_weight_down.weight", "affine", (r, s)),
           ("attn_hyper_connection.input_mix_weight_up.weight", "affine", (s, r)))
    mlp_hc4 = tuple((n.replace("attn_hyper_connection", "mlp_hyper_connection"), k, sh)
                    for n, k, sh in hc4)
    layout: dict[str, tuple[str, tuple[int, ...]]] = {EMBED_NAME: ("raw_bf16", (v, h))}
    for layer in range(spec.num_layers):
        pre = f"{PREFIX}layers.{layer}."
        entries: list[tuple[str, str, tuple[int, ...]]] = list(hc4)
        if layer in spec.gdn_layers:
            entries += [
                ("linear_attn.A_log", "raw_bf16", (spec.gdn_value_heads,)),
                ("linear_attn.dt_bias", "raw_bf16", (spec.gdn_value_heads,)),
                ("linear_attn.norm.weight", "raw_bf16", (spec.gdn_value_dim,)),
                ("linear_attn.conv1d.weight", "raw_bf16", (c, 1, spec.conv_kernel)),
                ("linear_attn.in_proj_a.weight", "raw_bf16", (spec.gdn_value_heads, h)),
                ("linear_attn.in_proj_b.weight", "raw_bf16", (spec.gdn_value_heads, h)),
                ("linear_attn.in_proj_qkv.weight", "affine", (c, h)),
                ("linear_attn.in_proj_z.weight", "affine", (vd, h)),
                ("linear_attn.out_proj.weight", "affine", (h, vd)),
            ]
        if layer in spec.attn_layers:
            entries += [
                ("self_attn.q_proj.weight", "affine", (2 * spec.num_attention_heads * d, h)),
                ("self_attn.k_proj.weight", "affine", (spec.num_key_value_heads * d, h)),
                ("self_attn.v_proj.weight", "affine", (spec.num_key_value_heads * d, h)),
                ("self_attn.o_proj.weight", "affine", (h, spec.num_attention_heads * d)),
                ("self_attn.q_norm.weight", "raw_bf16", (d,)),
                ("self_attn.k_norm.weight", "raw_bf16", (d,)),
                ("self_attn.indexer.index_qk_proj.weight", "raw_bf16",
                 ((spec.indexer_heads + spec.indexer_kv_heads) * spec.indexer_head_dim, h)),
                ("self_attn.indexer.q_layernorm.weight", "raw_bf16", (spec.indexer_head_dim,)),
                ("self_attn.indexer.k_layernorm.weight", "raw_bf16", (spec.indexer_head_dim,)),
            ]
        if layer == spec.ple_layer:
            entries += [
                ("ple.key_proj.weight", "affine", (s, p)),
                ("ple.value_proj.weight", "affine", (h, p)),
                ("ple.conv1d.weight", "raw_bf16", (s, 1, spec.ple_conv_kernel)),
                ("ple.norm_conv.weight", "raw_bf16", (s,)),
                ("ple.norm_key.weight", "raw_bf16", (s,)),
                ("ple.norm_query.weight", "raw_bf16", (s,)),
                ("ple.ple_embedding.layer_multipliers", "ngram_buffers", (spec.ngram_size,)),
                ("ple.ple_embedding.ngram_heads_offsets", "ngram_buffers", (spec.ngram_heads,)),
                ("ple.ple_embedding.ngram_heads_vocab_sizes", "ngram_buffers",
                 (spec.ngram_heads,)),
            ]
        entries += mlp_hc4
        entries += [
            ("mlp.gate.weight", "raw_bf16", (e, h)),
            ("mlp.shared_expert_gate.weight", "raw_bf16", (1, h)),
            ("mlp.shared_expert.gate_proj.weight", "affine", (si, h)),
            ("mlp.shared_expert.up_proj.weight", "affine", (si, h)),
            ("mlp.shared_expert.down_proj.weight", "affine", (h, si)),
        ]
        for suffix, kind, shape in entries:
            layout[pre + suffix] = (kind, shape)
    layout[f"{PREFIX}hyper_connection_mixer.hc_norm.weight"] = ("raw_bf16", (s,))
    layout[f"{PREFIX}hyper_connection_mixer.input_mix_weight_down.weight"] = ("affine", (r, s))
    layout[f"{PREFIX}hyper_connection_mixer.input_mix_weight_up.weight"] = ("affine", (s, r))
    layout["lm_head.weight"] = ("affine", (v, h))
    return layout


def affine_base(name: str) -> str:
    if not name.endswith(".weight"):
        raise ValueError(f"affine tensor names end in .weight: {name!r}")
    return name[:-len(".weight")]


def resident_file_keys(spec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The (dtype, shape) of every key of `residents.safetensors`, in layout order.

    An affine tensor `X.weight` becomes `X.qwords` (I32) and `X.qscales`/`X.qbiases` (BF16);
    raw bf16 tensors and the int64 hash buffers keep their exact checkpoint name, dtype and
    shape. `__metadata__` is ignored by the reader and the file order is the layout order.
    """
    keys: dict[str, tuple[str, tuple[int, ...]]] = {}
    gs = spec.group_size
    for name, (kind, shape) in resident_layout(spec).items():
        if kind == "affine":
            base = affine_base(name)
            rows, k = shape
            if k % gs:
                raise ValueError(f"{name}: k {k} is not a multiple of the group {gs}")
            keys[f"{base}.qwords"] = ("I32", (rows, k * spec.residents_bits // 32))
            keys[f"{base}.qscales"] = ("BF16", (rows, k // gs))
            keys[f"{base}.qbiases"] = ("BF16", (rows, k // gs))
        elif kind == "raw_bf16":
            keys[name] = ("BF16", shape)
        else:
            keys[name] = ("I64", shape)
    return keys


def resident_data_bytes(spec) -> int:
    """Sum of the element bytes of every key of `residents.safetensors`."""
    sizes = {"I32": 4, "BF16": 2, "I64": 8}
    return sum(sizes[dtype] * int(np.prod(shape, dtype=np.int64))
               for dtype, shape in resident_file_keys(spec).values())


def resident_counts(spec) -> dict:
    layout = resident_layout(spec)
    counts = {"affine": 0, "raw_bf16": 0, "ngram_buffers": 0}
    for kind, _ in layout.values():
        counts[kind] += 1
    counts["keys"] = len(resident_file_keys(spec))
    return counts


def check_residents_header(header: dict[str, tuple[str, tuple[int, ...]]], spec) -> None:
    """Fail closed unless the file header equals `resident_file_keys(spec)` exactly.

    `header` maps each key to its (dtype, shape) as read from the safetensors header; tensor
    byte counts are not compared (safetensors offsets are self-consistent and the loader reads
    through its own accessors). The ValueError gives the count and the first five names of
    missing keys, unexpected keys and keys with another dtype or shape.
    """
    expected = resident_file_keys(spec)
    norm = {k: (str(dt), tuple(sh)) for k, (dt, sh) in header.items()}
    missing = [k for k in expected if k not in norm]
    unexpected = [k for k in norm if k not in expected]
    changed = [k for k in expected if k in norm and norm[k] != expected[k]]
    if missing or unexpected or changed:
        parts = []
        if missing:
            parts.append(f"{len(missing)} missing keys, first five: {missing[:5]}")
        if unexpected:
            parts.append(f"{len(unexpected)} unexpected keys, first five: {unexpected[:5]}")
        if changed:
            first = [(k, norm[k], expected[k]) for k in changed[:5]]
            parts.append(f"{len(changed)} keys with another dtype or shape, first five: {first}")
        raise ValueError("residents header does not match the spec: " + "; ".join(parts))


# --- manifest -------------------------------------------------------------------
def manifest_template(spec, chunk_bytes: int = CHUNK_BYTES) -> dict:
    """The exact manifest of a `qwen4-mixb-v1` artifact, built only from JSON types.

    The packer fills the `PACKER_FIELDS` on top of this template; anything else it wants to
    record goes under a top-level `info` object, the only place extra keys are tolerated.
    """
    geo = chunk_geometry(spec, chunk_bytes)
    counts = resident_counts(spec)
    return {
        "format": FORMAT,
        "family": spec.family,
        "checkpoint_revision": spec.checkpoint_revision,
        "rmsnorm_convention": spec.rmsnorm_convention,
        "norm_weight_folded": spec.norm_weight_folded,
        "excluded_prefixes": list(spec.excluded_prefixes),
        "experts": {
            "file": EXPERTS_FILE,
            "bits": spec.experts_bits,
            "group_size": spec.group_size,
            "alignment": spec.expert_record.alignment,
            "record_bytes": spec.expert_record.bytes_total,
            "record_layout": [{"piece": name, "offset": off, "bytes": ln}
                              for name, off, ln in spec.expert_record.pieces],
            "pool_layer_map": list(spec.pool_layer_map),
            "experts_per_layer": spec.num_experts,
            "records": num_records(spec),
            "record_order": "pool_layer * experts_per_layer + expert",
            "chunk_bytes": chunk_bytes,
            "records_per_chunk": geo["records_per_chunk"],
            "chunks": geo["chunks"],
            "total_bytes": geo["records"] * spec.expert_record.bytes_total,
        },
        "residents": {
            "file": RESIDENTS_FILE,
            "bits": spec.residents_bits,
            "group_size": spec.group_size,
            "affine": counts["affine"],
            "raw_bf16": counts["raw_bf16"],
            "ngram_buffers": counts["ngram_buffers"],
            "keys": counts["keys"],
            "data_bytes": resident_data_bytes(spec),
        },
        "ngram": {
            "file": NGRAM_FILE,
            "bits": spec.ngram_bits,
            "group_size": spec.group_size,
            "row_values": spec.ngram_row_values,
            "row_bytes": ngram_row_bytes_of(spec),
            "fields": [list(v) for v in ngram_fields(spec).values()],
            "rows": spec.ngram_rows,
            "rows_per_shard": spec.ngram_rows_per_shard,
            "shards": spec.ngram_parts,
            "row_order": "id; shard s holds ids s * rows_per_shard to "
                         "(s + 1) * rows_per_shard - 1",
            "total_bytes": ngram_total_bytes(spec),
        },
    }


# Packer-owned manifest fields, filled after verification:
# - `source_index_sha256`: sha256 of the checkpoint's `model.safetensors.index.json` bytes;
# - `verify_failures`: the int count of verification failures (0 means the pack passed);
# - `experts.layer_sha256`: sha256 of each pool layer's byte range of `experts.bin`;
# - `residents.sha256`: sha256 of the whole residents file;
# - `ngram.shard_sha256`: sha256 of each shard's byte range of `ngram.bin`.
PACKER_FIELDS = ("source_index_sha256", "verify_failures", "experts.layer_sha256",
                 "residents.sha256", "ngram.shard_sha256")


def _hash_field(manifest: dict, path: str) -> None:
    node: object = manifest
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"manifest is missing {path}")
        node = node[part]
    if not isinstance(node, str) or not _HEX64.fullmatch(node):
        raise ValueError(f"manifest {path} must be 64 lowercase hex characters")


def _hash_list(manifest: dict, path: str, count: int) -> None:
    node: object = manifest
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"manifest is missing {path}")
        node = node[part]
    if not isinstance(node, list) or len(node) != count \
            or not all(isinstance(x, str) and _HEX64.fullmatch(x) for x in node):
        raise ValueError(f"manifest {path} must be a list of {count} 64-hex strings")


def check_manifest(manifest: dict, spec, chunk_bytes: int = CHUNK_BYTES) -> None:
    """Fail closed unless the manifest is exactly one spelling of the format's manifest.

    Every template key must be present and equal (values compared as sorted JSON, so `False`
    is not `0` and `420.0` is not `420`); `verify_failures` must be the int 0 (a bool `False`
    is refused); the packer hashes must be well formed; any other key is refused at every
    level except a top-level `info` object. Offsets and lengths are BYTES: a manifest written
    in int32 words is refused (no legacy here, unlike step37-mixb-v1).
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    template = manifest_template(spec, chunk_bytes)
    for key, want in template.items():
        if not isinstance(want, dict):
            if key not in manifest:
                raise ValueError(f"manifest is missing {key}")
            if json.dumps(manifest[key], sort_keys=True) != json.dumps(want, sort_keys=True):
                raise ValueError(f"manifest {key} does not match the spec")
    section_extras: dict[str, set[str]] = {}
    for path in PACKER_FIELDS:
        if "." in path:
            section, key = path.split(".", 1)
            section_extras.setdefault(section, set()).add(key)
    for section in ("experts", "residents", "ngram"):
        if not isinstance(manifest.get(section), dict):
            raise ValueError(f"manifest {section} must be an object")
        for key in manifest[section]:
            if key not in template[section] and key not in section_extras.get(section, ()):
                raise ValueError(f"manifest {section}.{key} is not part of the format")
        for key, want in template[section].items():
            if key not in manifest[section]:
                raise ValueError(f"manifest {section} is missing {key}")
            if json.dumps(manifest[section][key], sort_keys=True) != \
                    json.dumps(want, sort_keys=True):
                raise ValueError(f"manifest {section}.{key} does not match the spec")
    top_extras = {p.split(".", 1)[0] for p in PACKER_FIELDS}
    for key in manifest:
        if key not in template and key != "info" and key not in top_extras:
            raise ValueError(f"manifest {key} is not part of the format")
    if "info" in manifest and not isinstance(manifest["info"], dict):
        raise ValueError("manifest info must be an object")
    if "verify_failures" not in manifest:
        raise ValueError("manifest is missing verify_failures")
    failures = manifest["verify_failures"]
    if type(failures) is not int or failures != 0:
        raise ValueError(f"verify_failures must be the int 0, got {failures!r}")
    _hash_field(manifest, "source_index_sha256")
    _hash_field(manifest, "residents.sha256")
    _hash_list(manifest, "experts.layer_sha256", len(spec.pool_layer_map))
    _hash_list(manifest, "ngram.shard_sha256", spec.ngram_parts)


# --- checkpoint source names ---------------------------------------------------
def expert_source_names(spec, layer: int) -> tuple[str, str]:
    """Checkpoint names of the fused expert tensors of one layer."""
    if layer not in spec.pool_layer_map:
        raise ValueError(f"layer {layer} is outside the pool map {spec.pool_layer_map}")
    return (f"{PREFIX}layers.{layer}.mlp.experts.gate_up_proj",
            f"{PREFIX}layers.{layer}.mlp.experts.down_proj")


def split_gate_up(spec, w: np.ndarray) -> tuple:
    """[2I, H] fused gate_up -> (gate [I, H], up [I, H]): gate rows first, up rows after."""
    w = np.asarray(w)
    i, h = spec.moe_intermediate, spec.hidden_size
    if w.ndim != 2 or w.shape != (2 * i, h):
        raise ValueError(f"fused gate_up must be [{2 * i}, {h}], got shape {w.shape}")
    return w[:i], w[i:2 * i]

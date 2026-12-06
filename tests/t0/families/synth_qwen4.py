"""Synthetic Qwen4 checkpoint and artifact for the t0 tests (numpy only, no torch).

The tiny spec keeps the real expert record (2,555,904 B, `QWEN4.expert_record`) and the real
row format, so the loader tests exercise byte-for-byte the code that reads the real artifact.
Every file is written under a pytest tmp_path; weights and packed artifacts never enter git.
`quantize_groups_np` mirrors `quantize.py` in float32 and exists for FIXTURES ONLY: production
quantizes with `quantize_affine_groups` (the torch-gated test in `test_qwen4_artifact.py`
cross-checks the two wherever torch exists).
"""
import dataclasses
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4

TINY_PRIMES = (11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)  # sum 622


def tiny_spec():
    """A `dataclasses.replace` of QWEN4 with small widths and counts.

    `hidden_size` stays at the real 2048 so the record pieces and the spec agree: the loader
    treats a record as an opaque `QWEN4.expert_record.bytes_total` unit and has no
    `num_experts` override. The result: 6 records of the real 2,555,904 B record, 640 table
    rows in 4 shards of 160, 110 resident keys, and every affine K (64, 128, 2048 or 8192) a
    multiple of the group size 64.
    """
    return dataclasses.replace(
        QWEN4, num_layers=2, moe_layers=(0, 1), pool_layer_map=(0, 1), attn_layers=(1,),
        gdn_layers=(0,), ple_layer=0, num_experts=3, vocab_size=96, hc_lowrank=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64, indexer_heads=1,
        indexer_head_dim=64, gdn_key_heads=1, gdn_key_dim=64, gdn_value_heads=2,
        gdn_value_dim=64, shared_expert_intermediate=64, ple_embed_dim=64,
        ngram_head_sizes=TINY_PRIMES, ngram_divisor=64, ngram_parts=4)


TINY_CHUNK_BYTES = 4 * QWEN4.expert_record.bytes_total  # chunks of records 0 to 3 and 4 to 5


def bf16_bits(a) -> np.ndarray:
    """float32 array -> raw bf16 bits (round to nearest even)."""
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + r) >> 16).astype(np.uint16)


def bf16_to_f32(u16) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def quantize_groups_np(w_f32, bits, gs):
    """float32 [R, K] -> (q uint8 [R, K], scale bits uint16 [R, K // gs], bias bits uint16).

    Mirrors `quantize.py` in float32: per group min and max, `scale = (max - min) / levels`
    with a PYTHON float divisor (a numpy float64 scalar would promote the quotient to float64
    under NEP 50), a zero scale replaced by 1.0, codes clipped and rounded half to even.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    r, k = w.shape
    groups = w.reshape(r, k // gs, gs)
    w_min = groups.min(axis=-1, keepdims=True)
    w_max = groups.max(axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    scale = (w_max - w_min) / levels
    scale = np.where(scale == 0, np.float32(1.0), scale)
    q = np.clip(np.rint((groups - w_min) / scale), 0, levels).astype(np.uint8).reshape(r, k)
    return q, bf16_bits(scale.reshape(r, k // gs)), bf16_bits(w_min.reshape(r, k // gs))


def encode_rows_np(rows_u16, spec) -> np.ndarray:
    """bf16 row bits [n, values] -> encoded rows uint8 [n, row_bytes] via the contract."""
    q, s, b = quantize_groups_np(bf16_to_f32(rows_u16), spec.ngram_bits, spec.group_size)
    return qwen4_artifact.encode_ngram_rows(spec, q, s, b)


_ST = {np.dtype(np.uint16): "BF16", np.dtype(np.int32): "I32", np.dtype(np.int64): "I64",
       np.dtype(np.uint32): "U32", np.dtype(np.float32): "F32"}


def write_safetensors(path, tensors):
    """Ordered dict name -> numpy array (uint16 bf16 bits / int32 / int64 / uint32 / float32)."""
    header, off = {}, 0
    for name, a in tensors.items():
        n = a.nbytes
        header[name] = {"dtype": _ST[a.dtype], "shape": list(a.shape),
                        "data_offsets": [off, off + n]}
        off += n
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for a in tensors.values():
            f.write(np.ascontiguousarray(a).tobytes())


def write_tiny_checkpoint(root, spec, seed=0) -> dict:
    """Two safetensors files + index: the raw embedding and the four table shards.

    Values are `bf16_bits` of normal * 0.05 for the embedding and normal * 0.02 for the
    rows, except shard 1 row 0, all 0.5 (the zero-scale path of the quantizer). Returns
    {"tensors", "index_sha256"}.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors = {
        qwen4_artifact.EMBED_NAME: bf16_bits(
            rng.standard_normal((spec.vocab_size, spec.hidden_size)) * 0.05)}
    for s in range(spec.ngram_parts):
        block = bf16_bits(
            rng.standard_normal((spec.ngram_rows_per_shard, spec.ngram_row_values)) * 0.02)
        if s == 1:
            block[0] = bf16_bits(np.full(spec.ngram_row_values, 0.5, dtype=np.float32))
        tensors[qwen4_artifact.ngram_shard_name(spec, s)] = block
    shards = {
        "model-00001-of-00002.safetensors": [qwen4_artifact.EMBED_NAME,
                                             qwen4_artifact.ngram_shard_name(spec, 0),
                                             qwen4_artifact.ngram_shard_name(spec, 1)],
        "model-00002-of-00002.safetensors": [qwen4_artifact.ngram_shard_name(spec, 2),
                                             qwen4_artifact.ngram_shard_name(spec, 3)],
    }
    wm, total = {}, 0
    for fn, names in shards.items():
        write_safetensors(root / fn, {n: tensors[n] for n in names})
        for n in names:
            wm[n] = fn
            total += tensors[n].nbytes
    index = {"metadata": {"total_size": total}, "weight_map": wm}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return {"tensors": tensors,
            "index_sha256": hashlib.sha256(
                (root / "model.safetensors.index.json").read_bytes()).hexdigest()}


def _buffer_for(spec, name) -> np.ndarray:
    if name.endswith("layer_multipliers"):
        return np.array(spec.ngram_multipliers, dtype=np.int64)
    if name.endswith("ngram_heads_offsets"):
        return np.array(spec.ngram_head_offsets, dtype=np.int64)
    if name.endswith("ngram_heads_vocab_sizes"):
        return np.array(spec.ngram_head_sizes, dtype=np.int64)
    raise ValueError(f"not a hash buffer: {name}")


def write_tiny_artifact(root, spec, checkpoint, chunk_bytes=TINY_CHUNK_BYTES, seed=1) -> dict:
    """experts.bin + residents.safetensors + ngram.bin + manifest.json from the contract.

    Records are `encode_record(QWEN4, parts)` of codes 0 to 63 with scales
    `bf16_bits(abs(normal) * 0.02)` and biases `bf16_bits(normal * 0.02)`; record 0's gate
    carries codes 63 and 16 forced at `16g + 5` and `16g + 10`. Residents follow
    `resident_file_keys` order (affine: codes 0 to 255 packed at `residents_bits`; raw: bf16
    bits, the embedding copied from the checkpoint; buffers: the spec's int64 tuples).
    `ngram.bin` holds shards 0 to `ngram_parts - 1` in shard order, encoded with
    `encode_rows_np`. Returns {"records", "parts", "residents", "codes", "ngram", "manifest"}.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    record_bytes = QWEN4.expert_record.bytes_total
    blob = bytearray()
    records, parts_all = [], []
    for rid in range(qwen4_artifact.num_records(spec)):
        parts = {}
        for proj, (rows, k) in qwen4_artifact.record_shapes(QWEN4).items():
            groups = k // QWEN4.group_size
            q = rng.integers(0, 64, size=(rows, k), dtype=np.uint8)
            s = bf16_bits(np.abs(rng.standard_normal((rows, groups))) * 0.02)
            b = bf16_bits(rng.standard_normal((rows, groups)) * 0.02)
            parts[proj] = (q, s, b)
        if rid == 0:
            g = parts["gate"][0]
            for gg in range(g.shape[1] // 16):
                g[:, 16 * gg + 5] = 63
                g[:, 16 * gg + 10] = 16
        rec = qwen4_artifact.encode_record(QWEN4, parts)
        raw = rec.tobytes()
        records.append(raw)
        parts_all.append(parts)
        blob += raw
    (root / qwen4_artifact.EXPERTS_FILE).write_bytes(bytes(blob))

    residents, codes = {}, {}
    for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
        if kind == "affine":
            rows, k = shape
            groups = k // spec.group_size
            base = qwen4_artifact.affine_base(name)
            q = rng.integers(0, 256, size=(rows, k), dtype=np.uint8)
            codes[name] = q
            residents[f"{base}.qwords"] = qwen4_artifact.pack_codes(q, spec.residents_bits)
            residents[f"{base}.qscales"] = bf16_bits(
                rng.standard_normal((rows, groups)) * 0.02)
            residents[f"{base}.qbiases"] = bf16_bits(
                rng.standard_normal((rows, groups)) * 0.02)
        elif kind == "raw_bf16" and name == qwen4_artifact.EMBED_NAME:
            residents[name] = checkpoint["tensors"][name]
        elif kind == "raw_bf16":
            residents[name] = bf16_bits(rng.standard_normal(shape) * 0.05)
        else:
            residents[name] = _buffer_for(spec, name)
    ordered = {k: residents[k] for k in qwen4_artifact.resident_file_keys(spec)}
    residents_path = root / qwen4_artifact.RESIDENTS_FILE
    write_safetensors(residents_path, ordered)

    rows = [encode_rows_np(checkpoint["tensors"][qwen4_artifact.ngram_shard_name(spec, s)], spec)
            for s in range(spec.ngram_parts)]
    table = np.concatenate(rows, axis=0)
    ngram_path = root / qwen4_artifact.NGRAM_FILE
    ngram_path.write_bytes(table.tobytes())

    manifest = qwen4_artifact.manifest_template(spec, chunk_bytes)
    manifest["source_index_sha256"] = checkpoint["index_sha256"]
    manifest["verify_failures"] = 0
    record_bytes_total = qwen4_artifact.num_records(spec) * record_bytes
    layer_bytes = record_bytes_total // len(spec.pool_layer_map)
    manifest["experts"]["layer_sha256"] = [
        hashlib.sha256(blob[p * layer_bytes:(p + 1) * layer_bytes]).hexdigest()
        for p in range(len(spec.pool_layer_map))]
    manifest["residents"]["sha256"] = hashlib.sha256(residents_path.read_bytes()).hexdigest()
    shard_bytes = spec.ngram_rows_per_shard * table.shape[1]
    manifest["ngram"]["shard_sha256"] = [
        hashlib.sha256(table.tobytes()[s * shard_bytes:(s + 1) * shard_bytes]).hexdigest()
        for s in range(spec.ngram_parts)]
    (root / qwen4_artifact.MANIFEST_FILE).write_text(json.dumps(manifest))
    return {"records": records, "parts": parts_all, "residents": residents, "codes": codes,
            "ngram": table.tobytes(), "manifest": manifest}

"""Synthetic Qwen4 MODEL artifact for the point 3 reference-engine tests (numpy only, no torch).

A three-layer sibling of point 1's `tiny_spec()` that can run a forward: it keeps the real
`hidden_size` 2048, `moe_intermediate` 512, group 64 and the real 2,555,904 B expert record,
with the shape ratios that exercise distinct code paths (GQA repeat factor 2, two value heads
per key head, RoPE on a quarter of the attention head and half of the indexer head, PLE on a
linear-attention layer followed by an attention layer, 4 hyper-connection streams). Several
literal real proportions are intentionally abandoned (shared expert 64 against intermediate
512, `ple_embed_dim` 512 against hidden 2048, 2 GDN layers plus 1 attention layer,
hyper-connection rank 64) and the fixture is not tuned to recover them. It imports point 1's
fixture helpers (`bf16_bits`, `bf16_to_f32`, `quantize_groups_np`, `write_safetensors`,
`TINY_CHUNK_BYTES`) so there is one bf16 rounding and one safetensors writer in the repo, and
writes through point 1's contract only (`encode_record`, `pack_codes`, `encode_ngram_rows`,
`manifest_template`). Weights never enter git: everything is written under the pytest tmp
dirs.
"""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from synth_qwen4 import TINY_CHUNK_BYTES, bf16_bits, bf16_to_f32, quantize_groups_np, write_safetensors

MODEL_CHUNK_BYTES = TINY_CHUNK_BYTES   # 4 records per chunk, 12 records -> 3 chunks
MODEL_PROMPT = [7, 3, 41, 12, 88, 5, 95, 7, 3, 60, 22, 9, 31, 64]  # 14 ids, hash EOS 95 at index 6

_NORM_SUFFIXES = ("hc_norm.weight", "q_norm.weight", "k_norm.weight", "q_layernorm.weight",
                  "k_layernorm.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight")
_FIXED_NORM_VALUES = np.array([2.0 ** -9, -(2.0 ** -10), 3.0 * 2.0 ** -12, 0.0], dtype=np.float32)

_MODEL_CACHE: dict[int, dict] = {}


def tiny_model_spec():
    """The tiny model spec: a `dataclasses.replace` of QWEN4 that can run all its layers.

    `hidden_size`, `moe_intermediate`, `group_size`, `residents_bits`, `experts_bits`,
    `ngram_bits`, `conv_kernel`, `ple_conv_kernel`, `ngram_size`, `hc_count`, `hc_norm_group_size`,
    `rope_theta`, `indexer_ratio`, `ngram_row_values`, `ngram_seed` and `rms_norm_eps` stay at the
    real values; the counts and widths shrink as the plan freezes them.
    """
    return dataclasses.replace(
        QWEN4, num_layers=3, moe_layers=(0, 1, 2), pool_layer_map=(0, 1, 2),
        gdn_layers=(0, 1), attn_layers=(2,), ple_layer=1, num_experts=4, top_k=2,
        vocab_size=96, eos_ids=(94, 95), ngram_eos=95, bos_token=95, hc_lowrank=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, rotary_dim=32,
        indexer_heads=2, indexer_kv_heads=1, indexer_head_dim=64, indexer_budget=8,
        gdn_key_heads=2, gdn_key_dim=32, gdn_value_heads=4, gdn_value_dim=32,
        shared_expert_intermediate=64, heads_per_ngram=2, ple_embed_dim=512,
        ngram_vocab_size_base=10, ngram_head_sizes=(11, 13, 17, 19), ngram_divisor=64,
        ngram_parts=4, max_positions=64, serving_window=64)


def _buffer_arrays(spec) -> dict[str, np.ndarray]:
    return {"layer_multipliers": np.array(spec.ngram_multipliers, dtype=np.int64),
            "ngram_heads_offsets": np.array(spec.ngram_head_offsets, dtype=np.int64),
            "ngram_heads_vocab_sizes": np.array(spec.ngram_head_sizes, dtype=np.int64)}


def model_floats(spec, seed=0) -> dict:
    """float32 values of every resident, expert projection and table row of the fixture.

    Every value is rounded through bf16 (`bf16_to_f32(bf16_bits(x))`) so the stored bits carry
    no information the floats lack. Ordinary norms draw N(0, 0.05) and get their first four
    values set to the fixed bf16-exact tuple (2^-9, -2^-10, 3 * 2^-12, 0.0); the GDN gated norm
    draws 1 + N(0, 0.05) instead (it multiplies by `w` as stored, no fold). Draw order follows
    `resident_layout`, then the experts in record order, then the table, so the seeded stream is
    reproducible across processes.

    Every expert's gate, up and down draws are multiplied by a uniform gain of 2 before the
    bf16 rounding. Without it the four experts are interchangeable and swapping two barely
    moves the MoE contribution, which left the parity harness's swap control non-separable on
    the DR1 real run (c ~ 0.0526 against the 2L ~ 0.0552 limit, s ~ 0.0088). Two earlier
    recalibrations failed for measured reasons: per-expert gains of 1 + 0.25 e separated the
    first layers but tripled the attention layer's bf16-vs-fp32 spread (uneven expert scales
    distorted its internal activations), and antipodal experts left c unchanged because the
    swap signal saturates at the MoE's share of the residual stream. A uniform gain raises
    that share, and with it the control signal c, while the relative rounding noise s stays
    put.
    """
    rng = np.random.default_rng(seed)
    h = spec.hidden_size
    floats: dict = {}
    for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
        if kind == "ngram_buffers":
            continue
        if kind == "affine":
            w = rng.standard_normal(shape) / np.sqrt(shape[1])
        elif name == qwen4_artifact.EMBED_NAME:
            w = rng.standard_normal(shape)
        elif name.endswith(_NORM_SUFFIXES):
            w = rng.standard_normal(shape) * np.float32(0.05)
        elif name.endswith("linear_attn.norm.weight"):
            w = 1.0 + rng.standard_normal(shape) * np.float32(0.05)
        elif name.endswith("linear_attn.A_log"):
            w = np.log(rng.uniform(1.0, 16.0, size=shape))
        elif name.endswith("linear_attn.dt_bias"):
            w = 1.0 + rng.standard_normal(shape) * np.float32(0.1)
        elif name.endswith("conv1d.weight"):
            w = rng.standard_normal(shape) * np.float32(0.5)
        elif name.endswith(("mlp.gate.weight", "mlp.shared_expert_gate.weight",
                            "in_proj_a.weight", "in_proj_b.weight",
                            "indexer.index_qk_proj.weight")):
            w = rng.standard_normal(shape) / np.sqrt(h)
        elif name.endswith("block_inject_weight.weight"):
            w = rng.standard_normal(shape) / np.sqrt(4 * h)
        else:
            raise ValueError(f"model_floats: unclassified raw resident {name!r}")
        floats[name] = bf16_to_f32(bf16_bits(w)).astype(np.float32)
    for name in floats:
        if name.endswith(_NORM_SUFFIXES):
            floats[name][:4] = _FIXED_NORM_VALUES
    for layer in range(spec.num_layers):
        for e in range(spec.num_experts):
            # Uniform expert gain (see the docstring): raises the MoE share of the stream,
            # and with it the swap signal, without distorting any layer's internal scales.
            gain = 2.0
            parts = {}
            for proj, (rows, k) in qwen4_artifact.record_shapes(QWEN4).items():
                scale = np.sqrt(h) if proj in ("gate", "up") else np.sqrt(spec.moe_intermediate)
                parts[proj] = bf16_to_f32(
                    bf16_bits(gain * rng.standard_normal((rows, k)) / scale)).astype(np.float32)
            floats[("expert", layer, e)] = parts
    floats["table"] = bf16_to_f32(
        bf16_bits(rng.standard_normal((spec.ngram_rows, spec.ngram_row_values)))).astype(np.float32)
    return floats


def write_model_artifact(root, spec, seed=0, chunk_bytes=MODEL_CHUNK_BYTES) -> dict:
    """experts.bin + residents.safetensors + ngram.bin + manifest.json through point 1's contract.

    Experts: `encode_record(QWEN4, parts)` of `quantize_groups_np(w, spec.experts_bits,
    spec.group_size)` per projection in record-id order. Residents follow `resident_file_keys`
    order (affine: `pack_codes` plus the scale and bias bits of the same quantization; raw: bf16
    bits; buffers: the spec int64 tuples). The table is `encode_ngram_rows` of the quantized
    rows. The manifest is `manifest_template` plus the five packer fields, hashed over the bytes
    actually written. Returns {"dir", "spec", "floats"}.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    floats = model_floats(spec, seed=seed)
    blob = bytearray()
    for layer in range(spec.num_layers):
        for e in range(spec.num_experts):
            fl = floats[("expert", layer, e)]
            parts = {proj: quantize_groups_np(fl[proj], spec.experts_bits, spec.group_size)
                     for proj in qwen4_artifact.record_shapes(QWEN4)}
            blob += qwen4_artifact.encode_record(QWEN4, parts).tobytes()
    (root / qwen4_artifact.EXPERTS_FILE).write_bytes(bytes(blob))

    residents = {}
    for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
        if kind == "affine":
            base = qwen4_artifact.affine_base(name)
            q, s, b = quantize_groups_np(floats[name], spec.residents_bits, spec.group_size)
            residents[f"{base}.qwords"] = qwen4_artifact.pack_codes(q, spec.residents_bits)
            residents[f"{base}.qscales"] = s
            residents[f"{base}.qbiases"] = b
        elif kind == "raw_bf16":
            residents[name] = bf16_bits(floats[name])
        else:
            residents[name] = _buffer_arrays(spec)[name.rsplit(".", 1)[-1]]
    ordered = {k: residents[k] for k in qwen4_artifact.resident_file_keys(spec)}
    residents_path = root / qwen4_artifact.RESIDENTS_FILE
    write_safetensors(residents_path, ordered)

    q, s, b = quantize_groups_np(floats["table"], spec.ngram_bits, spec.group_size)
    rows = qwen4_artifact.encode_ngram_rows(spec, q, s, b)
    (root / qwen4_artifact.NGRAM_FILE).write_bytes(rows.tobytes())

    manifest = qwen4_artifact.manifest_template(spec, chunk_bytes)
    manifest["source_index_sha256"] = hashlib.sha256(f"qwen4-tiny-model-{seed}".encode()).hexdigest()
    manifest["verify_failures"] = 0
    total = qwen4_artifact.num_records(spec) * QWEN4.expert_record.bytes_total
    layer_bytes = total // len(spec.pool_layer_map)
    manifest["experts"]["layer_sha256"] = [
        hashlib.sha256(blob[p * layer_bytes:(p + 1) * layer_bytes]).hexdigest()
        for p in range(len(spec.pool_layer_map))]
    manifest["residents"]["sha256"] = hashlib.sha256(residents_path.read_bytes()).hexdigest()
    shard_bytes = spec.ngram_rows_per_shard * rows.shape[1]
    manifest["ngram"]["shard_sha256"] = [
        hashlib.sha256(rows.tobytes()[sh * shard_bytes:(sh + 1) * shard_bytes]).hexdigest()
        for sh in range(spec.ngram_parts)]
    (root / qwen4_artifact.MANIFEST_FILE).write_text(json.dumps(manifest))
    return {"dir": str(root), "spec": spec, "floats": floats}


def model_artifact(tmp_path_factory, seed=0) -> dict:
    """The fixture built once per pytest session under the session tmp root, memoized.

    Every test module of this point shares one write: the module dict remembers the result for
    the process, and a directory already present under the session tmp root (a rerun on the same
    basetemp) is reused without rewriting, its floats recomputed from the seed.
    """
    key = int(seed)
    if key not in _MODEL_CACHE:
        root = Path(tmp_path_factory.getbasetemp()) / f"qwen4-model-{seed}"
        spec = tiny_model_spec()
        if (root / qwen4_artifact.MANIFEST_FILE).exists():
            out = {"dir": str(root), "spec": spec, "floats": model_floats(spec, seed=seed)}
        else:
            out = write_model_artifact(root, spec, seed=seed)
        _MODEL_CACHE[key] = out
    return _MODEL_CACHE[key]

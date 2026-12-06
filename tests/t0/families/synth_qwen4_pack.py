"""Synthetic Qwen4 checkpoint for the packer tests (numpy only, no torch).

A tiny bf16 stand-in of the real checkpoint: 2 MoE layers of 3 experts, a 12-shard table of
3 rows each, 3 affine, 5 raw and 2 excluded tensors. It reuses point 1's fixture helpers
(`bf16_bits`, `quantize_groups_np`, `write_safetensors` from `synth_qwen4`) so there is one
bf16 rounding, one safetensors writer and one test quantizer in the repo. The table shards are
STORED in name order (shard_0, shard_1, shard_10, shard_11, shard_2, ...) exactly like the
vendored checkpoint, so the index-order inventory and the anchors are exercised against the
real trap. Weights never enter git: everything is written under the pytest tmp_path.
"""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.pack_qwen4 import PackGeometry
from synth_qwen4 import bf16_bits, quantize_groups_np, write_safetensors


class NpQuantizer:
    """Test quantizer mirroring `quantize_affine_groups` through `quantize_groups_np`.

    Exists ONLY for fixtures: production quantizes with the canonical torch quantizer
    (`torch_quantizer`), and pack and verify must report the same quantizer identity.
    """

    identity = {"impl": "tests.synth_qwen4_pack.NpQuantizer", "device": "cpu"}

    def __call__(self, w_u16, bits, gs):
        from synth_qwen4 import bf16_to_f32
        q, s, b = quantize_groups_np(bf16_to_f32(w_u16), bits, gs)
        return q, s, b


def _shard_name(s: int) -> str:
    return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"


_BUFFER_NAMES = ("model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                 "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                 "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")


def write_synth_qwen4(root, layers=2, experts=3, shards=12, rows_per_shard=3, seed=0) -> dict:
    """The fixture checkpoint: three safetensors files, index, SHA256SUMS and tensors.csv.

    Files: `model-00001-of-00003.safetensors` (experts), `model-00002-of-00003.safetensors`
    (the table shards INSERTED IN NAME ORDER: shard_0, shard_1, shard_10, shard_11, shard_2
    and so on) and `model-00003-of-00003.safetensors` (residents, buffers, excluded). Returns
    {"geometry", "tensors", "sums", "table"}: the pack geometry bound to the fixture, every
    tensor in memory, the sha256 of the SHA256SUMS bytes and the fixture tensor table in the
    vendored CSV format.
    """
    if layers < 2:
        raise ValueError("the fixture places shards and buffers in layer 1; layers must be >= 2")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {}

    for layer in range(layers):
        # gate rows (512 per expert) around -1.0, up rows around +1.0: a gate/up swap changes
        # every bias and the anchor and stage tests catch it
        gate_up = np.concatenate([
            bf16_bits(rng.standard_normal((experts, 512, 2048)) * 0.02 - 1.0),
            bf16_bits(rng.standard_normal((experts, 512, 2048)) * 0.02 + 1.0),
        ], axis=1)
        tensors[f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"] = gate_up
        tensors[f"model.language_model.layers.{layer}.mlp.experts.down_proj"] = \
            bf16_bits(rng.standard_normal((experts, 2048, 512)) * 0.02)
    for s in range(shards):
        rows = np.stack([
            bf16_bits(np.random.default_rng((s * 100_003 + r) ^ seed)
                      .standard_normal(128) * 0.02)
            for r in range(rows_per_shard)])
        tensors[_shard_name(s)] = rows.astype(np.uint16)
    tensors["lm_head.weight"] = bf16_bits(rng.standard_normal((64, 128)) * 0.02)
    tensors["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] = \
        bf16_bits(rng.standard_normal((128, 128)) * 0.02)
    tensors["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"] = \
        bf16_bits(rng.standard_normal((128, 512)) * 0.02)
    tensors["model.language_model.embed_tokens.weight"] = \
        bf16_bits(rng.standard_normal((64, 128)) * 0.05)
    tensors["model.language_model.layers.0.linear_attn.norm.weight"] = \
        bf16_bits(rng.standard_normal((128,)) * 0.02)
    tensors["model.language_model.layers.0.linear_attn.conv1d.weight"] = \
        bf16_bits(rng.standard_normal((64, 1, 4)) * 0.02)
    tensors["model.language_model.layers.0.mlp.gate.weight"] = \
        bf16_bits(rng.standard_normal((experts, 128)) * 0.02)
    tensors["model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"] = \
        bf16_bits(rng.standard_normal((4, 128)) * 0.02)
    tensors[_BUFFER_NAMES[0]] = np.array(QWEN4.ngram_multipliers, dtype=np.int64)
    tensors[_BUFFER_NAMES[1]] = np.array(QWEN4.ngram_head_sizes, dtype=np.int64)
    tensors[_BUFFER_NAMES[2]] = np.array(QWEN4.ngram_head_offsets, dtype=np.int64)
    tensors["model.visual.blocks.0.norm1.weight"] = bf16_bits(rng.standard_normal((8,)) * 0.02)
    tensors["mtp.layers.0.mlp.experts.down_proj"] = bf16_bits(
        rng.standard_normal((2, 16, 8)) * 0.02)

    shard_files = {
        "model-00001-of-00003.safetensors":
            [n for n in tensors if ".mlp.experts." in n],
        "model-00002-of-00003.safetensors":
            sorted(n for n in tensors if ".ngram_embedding." in n),
        "model-00003-of-00003.safetensors":
            [n for n in tensors
             if not (".mlp.experts." in n or ".ngram_embedding." in n)],
    }
    wm, total = {}, 0
    for fn, names in shard_files.items():
        write_safetensors(root / fn, {n: tensors[n] for n in names})
        for n in names:
            wm[n] = fn
            total += int(np.prod(tensors[n].shape)) * tensors[n].dtype.itemsize
    index = {"metadata": {"total_size": total}, "weight_map": wm}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))

    sums_lines = []
    for fn in sorted(shard_files) + ["model.safetensors.index.json"]:
        digest = hashlib.sha256((root / fn).read_bytes()).hexdigest()
        sums_lines.append(f"{digest}  {fn}")
    (root / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n")

    def category(name):
        return qwen4.storage_class(name)

    csv_lines = ["name,shard,dtype,shape,numel,bytes,data_begin,data_end,file_offset,category,layer"]
    for fn, names in shard_files.items():
        off = 8
        for n in names:
            a = tensors[n]
            shape = "x".join(str(d) for d in a.shape)
            nbytes = a.nbytes
            layer = ""
            if ".layers." in n:
                layer = n.split(".layers.")[1].split(".")[0]
            csv_lines.append(f"{n},{fn},{('I64' if a.dtype == np.int64 else 'BF16')},{shape},"
                             f"{a.size},{nbytes},0,{nbytes},{off},{category(n)},{layer}")
            off += nbytes
    (root / "tensors.csv").write_text("\n".join(csv_lines) + "\n")

    geometry = PackGeometry(
        layers=layers, experts=experts, moe_intermediate=512, hidden=2048, group_size=64,
        experts_bits=6, residents_bits=8, ngram_bits=6, ngram_parts=shards,
        ngram_rows_per_shard=rows_per_shard, ngram_row_values=128, chunk_bytes=1 << 30,
        record=QWEN4.expert_record,
        buffer_values=(("layer_multipliers", QWEN4.ngram_multipliers),
                       ("ngram_heads_vocab_sizes", QWEN4.ngram_head_sizes),
                       ("ngram_heads_offsets", QWEN4.ngram_head_offsets)),
        expect_affine=3, expect_raw_bf16=5, expect_buffers=3, expect_chunks=1,
        expect_resident_bytes=None)
    # a spec whose expert and n-gram geometry matches the fixture: 2 pool layers, `shards` *
    # rows_per_shard table rows in `shards` parts, so the point-1 verifiers and the manifest
    # template read the fixture sizes
    spec = dataclasses.replace(QWEN4, num_layers=2, moe_layers=(0, 1), pool_layer_map=(0, 1),
                               num_experts=experts,
                               ngram_head_sizes=(shards * rows_per_shard,),
                               ngram_divisor=shards * rows_per_shard, ngram_parts=shards,
                               ple_layer=1)
    assert spec.ngram_rows == shards * rows_per_shard
    assert spec.ngram_rows_per_shard == rows_per_shard
    assert qwen4_artifact.num_records(spec) == layers * experts
    from slotstream_spark.model.families.pack_qwen4 import read_tensor_table
    return {"geometry": geometry, "tensors": tensors, "spec": spec,
            "sums": hashlib.sha256((root / "SHA256SUMS").read_bytes()).hexdigest(),
            "table": read_tensor_table(root / "tensors.csv")}

"""Pack plan tests (steps 2 and 5): inventory and planned sizes of the real tensor table,
refusal of malformed tables, the geometry digest, and the synthetic checkpoint fixture with
its numpy quantizer.

Pure-python per the families convention: no torch, no GPU, no weights; the vendored CSV and
`third_party` metadata are the only real inputs.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families.pack_qwen4 import (
    PackGeometry, PackInputError, inventory, planned_sizes, read_tensor_table,
)
from synth_qwen4 import bf16_bits
from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"


def test_inventory_of_the_vendored_table():
    table = read_tensor_table(META / "tensors.csv")
    geom = PackGeometry.qwen4()
    inv = inventory(table, geom)
    assert inv.counts() == {"affine": 415, "raw_bf16": 476, "buffers": 3, "ngram_shards": 128,
                            "expert_tensors": 80, "excluded": 364}
    for i, name in enumerate(inv.ngram_shards):
        assert name.endswith(f".ngram_embedding.shard_{i}.weight")
    assert sorted(inv.experts) == list(range(40))
    gate_up, down = inv.experts[0]
    assert gate_up == "model.language_model.layers.0.mlp.experts.gate_up_proj"
    assert down == "model.language_model.layers.0.mlp.experts.down_proj"


def test_planned_sizes_match_the_record():
    table = read_tensor_table(META / "tensors.csv")
    geom = PackGeometry.qwen4()
    inv = inventory(table, geom)
    sizes = planned_sizes(inv, table, geom)
    assert sizes["experts_bytes"] == 26_172_456_960
    assert sizes["layer_bytes"] == 654_311_424
    assert sizes["records"] == 10_240
    assert sizes["records_per_chunk"] == 420
    assert sizes["pool_chunks"] == 25
    assert sizes["ngram_rows"] == 160_003_584
    assert sizes["ngram_row_bytes"] == 104
    assert sizes["ngram_shard_bytes"] == 130_002_912
    assert sizes["ngram_bytes"] == 16_640_372_736
    assert sizes["resident_affine_bytes"] == 2_416_508_928
    assert sizes["resident_raw_bytes"] == 1_101_981_952
    assert sizes["resident_buffer_bytes"] == 280
    assert sizes["resident_affine_bytes"] + sizes["resident_raw_bytes"] == qwen4.resident_bytes()
    assert sizes["record_bytes"] == 2_555_904


def test_shards_are_ordered_by_index():
    table = read_tensor_table(META / "tensors.csv")
    csv_names = [line.split(",")[0] for line in (META / "tensors.csv").read_text().splitlines()
                 if ".ngram_embedding.shard_" in line]
    three = csv_names[:3]
    assert [n.rsplit("shard_", 1)[1].split(".")[0] for n in three] == ["0", "1", "10"]
    inv = inventory(table, PackGeometry.qwen4())
    got = [int(name.rsplit("shard_", 1)[1].split(".")[0]) for name in inv.ngram_shards]
    assert got == list(range(128))


def _fixture_table():
    table = read_tensor_table(META / "tensors.csv")
    geom = PackGeometry.qwen4()
    inv = inventory(table, geom)
    return table, geom, inv


def _mutate(**kw):
    table, geom, inv = _fixture_table()
    table = dict(table)
    if "drop" in kw:
        table.pop(kw["drop"])
    if "shape3d" in kw:
        name = kw["shape3d"]
        table[name] = ("BF16", table[name][1] + (2,))
    if "k100" in kw:
        name = kw["k100"]
        table[name] = ("BF16", (table[name][1][0], 100))
    if "expert40" in kw:
        table["model.language_model.layers.40.mlp.experts.gate_up_proj"] = \
            ("BF16", (256, 1024, 2048))
    if "i32buffer" in kw:
        name = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        table[name] = ("I32", (3,))
    if "count" in kw:
        geom = dataclasses.replace(geom, expect_affine=kw["count"])
    return table, geom


@pytest.mark.parametrize("kw", [
    {"drop": "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"},
    {"shape3d": "lm_head.weight"},
    {"k100": "lm_head.weight"},
    {"expert40": True},
    {"i32buffer": True},
    {"count": 414},
])
def test_inventory_refuses_bad_tables(kw):
    table, geom = _mutate(**kw)
    with pytest.raises(PackInputError):
        inventory(table, geom)


def test_geometry_digest():
    g = PackGeometry.qwen4()
    assert g.digest() == g.digest()
    assert g.digest() != dataclasses.replace(g, ngram_bits=4).digest()


# --- step 5: synthetic checkpoint fixture ---------------------------------------
def test_synthetic_checkpoint_inventory(tmp_path):
    fx = write_synth_qwen4(tmp_path)
    table, geom = fx["table"], fx["geometry"]
    inv = inventory(table, geom)
    assert inv.counts() == {"affine": 3, "raw_bf16": 5, "buffers": 3, "ngram_shards": 12,
                            "expert_tensors": 4, "excluded": 2}
    sizes = planned_sizes(inv, table, geom)
    assert sizes["pool_chunks"] == 1
    got = [int(n.rsplit("shard_", 1)[1].split(".")[0]) for n in inv.ngram_shards]
    assert got == list(range(12))
    csv_names = [line.split(",")[0] for line in (tmp_path / "tensors.csv").read_text().splitlines()
                 if ".ngram_embedding.shard_" in line]
    assert [n.rsplit("shard_", 1)[1].split(".")[0] for n in csv_names[:3]] == ["0", "1", "10"]


def test_np_quantizer_constant_group():
    w = bf16_bits(np.full((4, 128), -1.25, dtype=np.float32))
    q, s, b = NpQuantizer()(w, 6, 64)
    assert int(q.max()) == 0
    assert s[0, 0] == 0x3F80
    assert np.array_equal(b[:, 0], w[0, :4])          # the bias is the value itself
    assert np.array_equal(b, np.repeat(w[:, 0:1], 2, axis=1))


def test_np_quantizer_matches_the_canonical_quantizer():
    pytest.importorskip("torch")
    import torch
    from slotstream_spark.model.families.quantize import quantize_affine_groups
    rng = np.random.default_rng(7)
    w = bf16_bits(rng.standard_normal((64, 256)) * 0.05)
    w[0, :64] = bf16_bits(np.full(64, 0.5, dtype=np.float32))
    # the canonical signature: a bf16 tensor, bits and gs positional, no device argument
    t = torch.from_numpy(np.ascontiguousarray(w).view(np.int16)).view(torch.bfloat16)
    q_ref, s_ref, b_ref = quantize_affine_groups(t, 6, 64)
    q_np, s_np, b_np = NpQuantizer()(w, 6, 64)
    assert np.array_equal(q_np, q_ref.numpy())
    # the bf16 scales and biases come back as uint16 views, the way torch_quantizer converts
    assert np.array_equal(s_np, s_ref.view(torch.int16).numpy().view(np.uint16))
    assert np.array_equal(b_np, b_ref.view(torch.int16).numpy().view(np.uint16))

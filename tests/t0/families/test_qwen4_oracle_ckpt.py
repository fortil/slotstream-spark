"""The oracle checkpoint contract: the name map and its refusals, memmaps, table addressing,
the three payload formats and the memory plans, all on the tiny bf16 checkpoint."""
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_artifact, qwen4_oracle_map
from slotstream_spark.model.mlx_ckpt import Checkpoint
from slotstream_spark.runtime import qwen4_runtime as rt
from synth_qwen4_ckpt import (model_checkpoint, tiny_free_prompts, tiny_quality_sequences,
                              tiny_tf_sequences, write_model_checkpoint)
from synth_qwen4_model import tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))

import qwen4_oracle_ckpt as oc_mod  # noqa: E402

SPEC = tiny_model_spec()


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return model_checkpoint(tmp_path_factory)


def _open(path):
    return Checkpoint(path, allow_buffered=True)


def _mapped(ckpt):
    return oc_mod.map_checkpoint(_open(ckpt["dir"]), SPEC)


def _write(tmp_path, drop=(), extra=None, rename=None):
    """A copy of the checkpoint with some names removed or renamed (rewrites the index)."""
    full = write_model_checkpoint(tmp_path / "full", SPEC, extra=extra)
    ck = _open(full["dir"])
    from synth_qwen4 import write_safetensors
    import json
    out = tmp_path / "mod"
    out.mkdir()
    tensors = {}
    for name, info in ck.tensors().items():
        if name in drop:
            continue
        arr = oc_mod.memmap(full["dir"], info)
        tensors[(rename or {}).get(name, name)] = np.array(arr)
    write_safetensors(out / "model-00001-of-00001.safetensors", tensors)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {n: "model-00001-of-00001.safetensors" for n in tensors}}))
    return str(out)


def test_tiny_map_covers_exactly_the_expected_names(ckpt):
    oc = _mapped(ckpt)
    expected = dict(qwen4_oracle_map.oracle_param_shapes(SPEC))
    del expected[qwen4_oracle_map.table_oracle_name(SPEC)]
    assert set(oc.tensors) == set(expected)
    assert all(tuple(oc.tensors[n].shape) == tuple(s) for n, s in expected.items())
    assert len(oc.shards) == SPEC.ngram_parts and oc.excluded == 0
    assert oc.index_sha256 == ckpt["index_sha256"]
    buffers = [n for n in oc.tensors if n.rsplit(".", 1)[-1] in oc_mod.HASH_BUFFERS]
    assert len(buffers) == 3 and all(oc.tensors[n].dtype == "I64" for n in buffers)


def test_one_tensor_removed_is_refused(tmp_path):
    drop = qwen4_artifact.PREFIX + "layers.1.mlp.gate.weight"
    with pytest.raises(oc_mod.CheckpointMismatch, match="missing tensor model.layers.1.mlp.gate.weight"):
        oc_mod.map_checkpoint(_open(_write(tmp_path, drop={drop})), SPEC)


def test_unknown_name_is_refused(tmp_path):
    extra = {qwen4_artifact.PREFIX + "layers.0.mystery.weight": np.zeros((2, 2), dtype=np.uint16)}
    with pytest.raises(oc_mod.CheckpointMismatch, match="unexpected tensor model.layers.0.mystery.weight"):
        oc_mod.map_checkpoint(_open(_write(tmp_path, extra=extra)), SPEC)


def test_wrong_shape_is_refused(tmp_path):
    name = qwen4_artifact.PREFIX + "layers.0.mlp.gate.weight"
    path = _write(tmp_path, drop={name})
    # rewrite the dropped tensor with one row too few, in an extra file
    import json
    from synth_qwen4 import write_safetensors
    shape = qwen4_artifact.resident_layout(SPEC)[name][1]
    write_safetensors(Path(path) / "model-extra.safetensors",
                      {name: np.zeros((shape[0] - 1, shape[1]), dtype=np.uint16)})
    idx = Path(path) / "model.safetensors.index.json"
    wm = json.loads(idx.read_text())["weight_map"]
    wm[name] = "model-extra.safetensors"
    idx.write_text(json.dumps({"weight_map": wm}))
    with pytest.raises(oc_mod.CheckpointMismatch, match="has shape"):
        oc_mod.map_checkpoint(_open(path), SPEC)


def test_missing_shard_is_refused(tmp_path):
    shard = qwen4_artifact.ngram_shard_name(SPEC, 2)
    with pytest.raises(oc_mod.CheckpointMismatch, match="missing table shard 2"):
        oc_mod.map_checkpoint(_open(_write(tmp_path, drop={shard})), SPEC)


def test_excluded_towers_are_skipped_and_counted(tmp_path):
    extra = {"model.visual.x": np.zeros((2,), dtype=np.uint16),
             "mtp.y": np.zeros((3,), dtype=np.uint16)}
    oc = oc_mod.map_checkpoint(_open(_write(tmp_path, extra=extra)), SPEC)
    assert oc.excluded == 2
    assert not any(n.startswith(("model.visual", "mtp.")) for n in oc.tensors)


def test_memmap_bits_equal_fixture_bits(ckpt):
    oc = _mapped(ckpt)
    from synth_qwen4 import bf16_bits
    name = "model.layers.1.mlp.gate.weight"
    got = oc_mod.memmap(oc.root, oc.tensors[name])
    assert got.dtype == np.uint16 and not got.flags.writeable
    assert np.array_equal(got, bf16_bits(ckpt["floats"][qwen4_artifact.PREFIX + "layers.1.mlp.gate.weight"]))
    fused = oc_mod.memmap(oc.root, oc.tensors["model.layers.0.mlp.experts.gate_up_proj"])
    part = ckpt["floats"][("expert", 0, 3)]
    assert np.array_equal(fused[3], bf16_bits(np.concatenate([part["gate"], part["up"]])))
    buf = oc_mod.memmap(oc.root, oc.tensors["model.layers.1.ple.ple_embedding.layer_multipliers"])
    assert buf.dtype == np.int64 and list(buf) == list(SPEC.ngram_multipliers)


def test_table_rows_cross_the_shard_edge(ckpt):
    from synth_qwen4 import bf16_bits
    oc = _mapped(ckpt)
    shards = [oc_mod.memmap(oc.root, s) for s in oc.shards]
    table = bf16_bits(ckpt["floats"]["table"])
    per = SPEC.ngram_rows_per_shard
    rows = oc_mod.table_rows(shards, [per - 1, per, per + 1, SPEC.ngram_rows - 1], SPEC)
    assert np.array_equal(rows, table[[per - 1, per, per + 1, SPEC.ngram_rows - 1]])
    assert np.array_equal(rows[0], np.asarray(shards[0][per - 1]))
    assert np.array_equal(rows[1], np.asarray(shards[1][0]))
    assert not np.array_equal(rows[1], rows[0])
    for bad in (-1, SPEC.ngram_rows):
        with pytest.raises(ValueError):
            oc_mod.table_rows(shards, [bad], SPEC)


def test_layer_oracle_names_cover_the_layer(ckpt):
    oc = _mapped(ckpt)
    names = oc_mod.layer_oracle_names(SPEC, 1)
    assert "model.layers.1.mlp.experts.down_proj" in names
    assert all(n.startswith("model.layers.1.") and n in oc.tensors for n in names)
    assert not any("ngram_embedding" in n for n in names)


def test_sequences_round_trip_and_tamper(tmp_path):
    path = tmp_path / "seq.json"
    payload = tiny_quality_sequences(path)
    assert payload["format"] == oc_mod.SEQUENCES_FORMAT and len(payload["sequences"]) == 3
    assert payload["sha256"] == oc_mod.sequences_sha256(payload["sequences"])
    import json
    raw = json.loads(path.read_text())
    raw["sequences"][0]["ids"][0] = (raw["sequences"][0]["ids"][0] + 1) % 90
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="sha256"):
        oc_mod.read_sequences(path, SPEC)
    raw = {**raw, "format": "other"}
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="not qwen4-gate-sequences-v1"):
        oc_mod.read_sequences(path, SPEC)


@pytest.mark.parametrize("seqs", [
    {"a": [1, 2, 3], "b": [1]},                                  # too short
    {"a": [1] * (SPEC.serving_window + 1)},                      # too long
    {"a": [1, SPEC.vocab_size]},                                 # id out of range
])
def test_sequences_validation(tmp_path, seqs):
    path = tmp_path / "s.json"
    oc_mod.write_sequences(path, "quality", seqs, {})
    with pytest.raises(ValueError):
        oc_mod.read_sequences(path, SPEC)


def test_sequences_duplicate_ids_refused(tmp_path):
    import json
    path = tmp_path / "s.json"
    oc_mod.write_sequences(path, "quality", {"a": [1, 2], "b": [3, 4]}, {})
    raw = json.loads(path.read_text())
    raw["sequences"][1]["id"] = "a"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="unique"):
        oc_mod.read_sequences(path, SPEC)


def test_score_round_trip_and_tamper(tmp_path):
    payload = tiny_quality_sequences(tmp_path / "s.json")
    rng = np.random.default_rng(0)
    rows = [(rng.random(len(ids) - 1), rng.integers(0, 90, len(ids) - 1))
            for ids in payload["sequences"].values()]
    out = tmp_path / "out"
    d = oc_mod.write_score(out, payload["sha256"], rows, {"k": 1})
    assert d.name == f"score-{payload['sha256'][:12]}"
    got = oc_mod.read_score(out, payload)
    for (n0, a0), (n1, a1) in zip(rows, got):
        assert np.array_equal(n0.astype(np.float32), n1) and np.array_equal(a0.astype(np.int32), a1)
    with pytest.raises(FileExistsError):
        oc_mod.write_score(out, payload["sha256"], rows, {})
    # a payload with one more id in a sequence is refused (length mismatch)
    bad = {**payload, "sequences": {**payload["sequences"], "code-00": payload["sequences"]["code-00"][:-1]}}
    with pytest.raises(ValueError):
        oc_mod.read_score(out, bad)
    other = {**payload, "sha256": "0" * 64}
    with pytest.raises(ValueError):
        oc_mod.read_score(out, other)


def test_failed_score_write_leaves_no_score_directory(tmp_path):
    out = tmp_path / "out"
    rows = [(np.zeros(3), np.zeros(3)), (np.zeros(3), np.zeros(4))]   # second row is inconsistent
    with pytest.raises(ValueError):
        oc_mod.write_score(out, "ab" * 32, rows, {})
    assert not list(out.glob("score-*"))
    (out / ".tmp-score-xyz").mkdir()
    assert oc_mod.clean_stale(out) == 1 and not list(out.glob(".tmp-*"))


def test_generation_round_trip_and_resume(tmp_path):
    payload = tiny_free_prompts(tmp_path / "f.json")
    out = tmp_path / "gen"
    (sid, ids), (sid2, ids2) = list(payload["sequences"].items())
    assert not oc_mod.generation_done(out, payload["sha256"], (sid, ids))
    oc_mod.write_generation(out, payload["sha256"], (sid, ids), [5, 6, 94], 94)
    assert oc_mod.generation_done(out, payload["sha256"], (sid, ids))
    assert not oc_mod.generation_done(out, payload["sha256"], (sid, ids[:-1]))
    with pytest.raises(ValueError):
        oc_mod.read_generations(out, payload)           # the second one is missing
    oc_mod.write_generation(out, payload["sha256"], (sid2, ids2), [7], "max_new")
    got = oc_mod.read_generations(out, payload)
    assert got[sid]["gen_ids"] == [5, 6, 94] and got[sid2]["stopped_on"] == "max_new"


def test_tf_payload_carries_block_meta(tmp_path):
    payload = tiny_tf_sequences(tmp_path / "t.json")
    per = payload["meta"]["per_sequence"]
    assert per["tf-p00-high"]["block"] == [20, 38]


def test_score_plan_equals_hand_sum_and_keeps_host_apart(ckpt):
    oc = _mapped(ckpt)
    lengths = [64, 33]
    plan = oc_mod.score_plan(oc, SPEC, lengths)
    sizes = {}
    for layer in range(SPEC.num_layers):
        tensors = [t.nbytes for n, t in oc.tensors.items() if n.startswith(f"model.layers.{layer}.")]
        sizes[layer] = sum(tensors) + max(tensors)
    t, hc, h = 64, SPEC.hc_count, SPEC.hidden_size
    in_flight = t * hc * h * 2
    head = sum(oc.tensors[n].nbytes for n in oc.tensors
               if n == "lm_head.weight" or n.startswith("model.hyper_connection_mixer."))
    layer_phase = (max(sizes.values()) + 2 * in_flight + 2 * t * t * 4
                   + SPEC.num_attention_heads * t * t * 4 + oc_mod.ACT_ALLOWANCE_BYTES)
    head_phase = 2 * head + in_flight + 256 * SPEC.vocab_size * 11
    assert plan["layer_bytes_max"] == max(sizes.values()) and plan["head_bytes"] == head
    assert plan["layer_phase"] == layer_phase and plan["head_phase"] == head_phase
    assert plan["device_bytes"] == max(layer_phase, head_phase) + oc_mod.SLACK_BYTES
    assert plan["host_bytes"] == plan["hidden_store_bytes"] == (64 + 33) * hc * h * 2
    assert plan["need_bytes"] == plan["host_bytes"] + plan["device_bytes"]
    more = oc_mod.score_plan(oc, SPEC, lengths + [20, 20, 20])
    assert more["device_bytes"] == plan["device_bytes"]
    assert more["host_bytes"] > plan["host_bytes"]


def test_generate_plan(ckpt):
    oc = _mapped(ckpt)
    plan = oc_mod.generate_plan(oc, SPEC)
    total = sum(t.nbytes for t in oc.tensors.values()) + sum(s.nbytes for s in oc.shards)
    assert plan == {"mapped_bytes": total, "anonymous_budget_bytes": rt.RUNTIME_ALLOWANCE_BYTES}

"""Oracle map tests (contract C-C): config against config.json, the 975-name tensor map,
the tiny state order, raw norms, gate-before-up and the swap.

The real-scale checks run against the vendored metadata only: config.json text_config and
tensors.csv. The tiny-scale checks run against the step 1 fixture through the adapter.
"""
import collections
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_oracle_map import (
    hf_text_config, iter_oracle_state, iter_oracle_state_pieces, oracle_name,
    oracle_param_shapes, table_oracle_name)
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from synth_qwen4 import bf16_to_f32
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec
from test_qwen4_ref_ops import _code_text

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def test_hf_text_config_matches_config_json_at_real_scale():
    text_config = json.loads((META / "config.json").read_text())["text_config"]
    got = hf_text_config(QWEN4)
    for key, want in text_config.items():
        if key not in got:
            continue
        assert got[key] == want, f"{key}: {got[key]!r} != {want!r}"
    assert got["seed"] == 1234
    assert got["layer_types"] == text_config["layer_types"]
    assert got["eos_token_id"] == text_config["eos_token_id"] == QWEN4.ngram_eos
    assert got["rope_parameters"] == text_config["rope_parameters"]
    assert got["partial_rotary_factor"] == 0.25
    assert set(got["layer_types"]) == {"linear_attention", "full_attention"}


def test_every_emitted_config_key_exists_upstream():
    source = (ROOT / "third_party" / "transformers-5.26.0-qwen4_moe"
              / "transformers-v5.26.0-configuration_qwen4_moe.py").read_text()
    text_config = json.loads((META / "config.json").read_text())["text_config"]
    for key in hf_text_config(QWEN4):
        in_class = f"\n    {key}:" in source
        in_json = key in text_config or key in ("seed",)
        assert in_class or in_json, f"{key} is neither a configuration field nor a json key"


def test_tiny_config_satisfies_the_configuration_validation_rules():
    spec = tiny_model_spec()
    ngram_heads = (spec.ngram_size - 1) * spec.heads_per_ngram
    assert 0 < spec.top_k <= spec.num_experts
    assert spec.indexer_kv_heads == 1
    assert spec.indexer_budget % spec.indexer_ratio == 0
    assert int(spec.head_dim * spec.rotary_dim / spec.head_dim) <= spec.indexer_head_dim
    assert spec.ple_embed_dim % ngram_heads == 0
    assert spec.ple_embed_dim > 0
    layer_types = hf_text_config(spec)["layer_types"]
    for one_based in hf_text_config(spec)["ple_layer_ids"]:
        assert layer_types[one_based - 1] == "linear_attention"


def test_oracle_param_shapes_agree_with_the_vendored_tensor_table():
    shapes = oracle_param_shapes(QWEN4)
    assert len(shapes) == 975
    rows = {}
    for line in (META / "tensors.csv").read_text().splitlines()[1:]:
        parts = line.split(",")
        if parts[0]:
            rows[parts[0]] = parts[3]
    mapped = 0
    for name, shape in shapes.items():
        if name == table_oracle_name(QWEN4):
            continue
        if name == "lm_head.weight":
            checkpoint = name
        else:
            checkpoint = qwen4_artifact.PREFIX + name[len("model."):]
        assert checkpoint in rows, f"{checkpoint} is not a tensors.csv row"
        want = tuple(int(x) for x in rows[checkpoint].split("x"))
        assert want == tuple(shape), f"{checkpoint}: {want} != {tuple(shape)}"
        mapped += 1
    assert mapped == 974
    assert shapes[table_oracle_name(QWEN4)] == (160_003_584, 128)


def test_table_row_count_equals_the_sum_of_the_shard_rows():
    shards = [line.split(",") for line in (META / "tensors.csv").read_text().splitlines()[1:]]
    shard_rows = sum(int(p[4]) // 128 for p in shards if "ngram_embedding.shard_" in p[0])
    assert shard_rows == 128 * 1_250_028 == 160_003_584
    assert oracle_param_shapes(QWEN4)[table_oracle_name(QWEN4)][0] == shard_rows


def test_oracle_name_rules():
    assert oracle_name("model.language_model.layers.3.self_attn.q_proj.weight") == \
        "model.layers.3.self_attn.q_proj.weight"
    assert oracle_name("lm_head.weight") == "lm_head.weight"
    with_map = qwen4_artifact.ngram_shard_name(QWEN4, 0)
    try:
        oracle_name(with_map)
        raise AssertionError("the shard name must be refused")
    except ValueError:
        pass
    for bad in ("model.visual.blocks.0.weight", "mtp.layer.0.weight"):
        try:
            oracle_name(bad)
            raise AssertionError(f"{bad} must be refused")
        except ValueError:
            pass


def _open_weights(art):
    return Qwen4RefWeights.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                                allow_buffered=True, cache_residents=True)


def test_iter_oracle_state_matches_the_param_map_on_the_fixture(art):
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        shapes = oracle_param_shapes(spec)
        names = list(shapes)
        got = list(iter_oracle_state(weights))
        assert [n for n, _ in got] == names
        for name, arr in got:
            assert tuple(arr.shape) == shapes[name], name
        seen_norms = {}
        for name, arr in got:
            if name.endswith("hc_norm.weight") and "layers.0.attn" in name:
                seen_norms[name] = arr
        assert seen_norms
        for name, arr in seen_norms.items():
            checkpoint = qwen4_artifact.PREFIX + name[len("model."):]
            raw = bf16_to_f32(weights.loader.resident_bf16(checkpoint)).astype(np.float32)
            assert np.array_equal(arr, raw), f"{name} must carry the RAW norm"
            assert not np.allclose(arr[:4], 1.0, atol=1e-3), f"{name} looks folded"
    finally:
        weights.close()


def test_expert_stack_splits_back_gate_first(art):
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        got = dict(iter_oracle_state(weights, table=False))
        for layer in range(spec.num_layers):
            gate_up_name, down_name = (qwen4_artifact.expert_source_names(spec, layer))
            gate_up = got[oracle_name(gate_up_name)]
            down = got[oracle_name(down_name)]
            assert gate_up.shape == (spec.num_experts, 2 * spec.moe_intermediate,
                                     spec.hidden_size)
            assert down.shape == (spec.num_experts, spec.hidden_size, spec.moe_intermediate)
            for e in range(spec.num_experts):
                rec = weights.expert(layer, e)
                gate, up = qwen4_artifact.split_gate_up(spec, gate_up[e])
                assert np.array_equal(gate, rec["gate"])
                assert np.array_equal(up, rec["up"])
                assert np.array_equal(down[e], rec["down"])
    finally:
        weights.close()


def test_swap_exchanges_exactly_two_experts(art):
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        base = dict(iter_oracle_state(weights, table=False))
        swapped = dict(iter_oracle_state(weights, table=False, swap=(2, 0, 1)))
        gate_up_name, down_name = (oracle_name(n)
                                   for n in qwen4_artifact.expert_source_names(spec, 2))
        for name in (gate_up_name, down_name):
            for e in range(spec.num_experts):
                if e in (0, 1):
                    assert np.array_equal(base[name][e], swapped[name][1 - e]), (name, e)
                else:
                    assert np.array_equal(base[name][e], swapped[name][e]), (name, e)
        other = [oracle_name(n) for n in qwen4_artifact.expert_source_names(spec, 0)]
        for name in other:
            assert np.array_equal(base[name], swapped[name]), name
    finally:
        weights.close()


def test_buffers_yield_the_spec_tuples(art):
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        got = dict(iter_oracle_state(weights))
        buffers = {n: a for n, a in got.items() if "ple_embedding" in n
                   and "ngram_embedding" not in n}
        assert buffers[f"model.layers.{spec.ple_layer}.ple.ple_embedding.layer_multipliers"] \
            .tolist() == list(spec.ngram_multipliers)
        assert buffers[f"model.layers.{spec.ple_layer}.ple.ple_embedding.ngram_heads_offsets"] \
            .tolist() == list(spec.ngram_head_offsets)
        assert buffers[f"model.layers.{spec.ple_layer}.ple.ple_embedding.ngram_heads_vocab_sizes"] \
            .tolist() == list(spec.ngram_head_sizes)
        for arr in buffers.values():
            assert arr.dtype == np.int64
    finally:
        weights.close()


def test_oracle_map_module_imports_with_torch_blocked_and_passes_the_guard():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_oracle_map"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    text = _code_text(ROOT / "slotstream_spark" / "model" / "families" / "qwen4_oracle_map.py")
    for token in ("fromfile", "pread", "os.open", "<<", ">>", "piece(", "struct", "1e-5",
                  "ref_cpu.rms_norm", "import torch", "step37_engine"):
        assert token not in text, token


def test_iter_oracle_state_pieces_match_the_aggregate(art):
    """The per-expert pieces generator yields the same names in the same order as the
    aggregate, with expert pieces sliced one expert at a time and everything else whole."""
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        agg = dict(iter_oracle_state(weights))
        pieces = list(iter_oracle_state_pieces(weights))
        names = [name for name, _, _ in pieces]
        # Same name set, but neither the same sequence nor the same counts: the
        # pieces generator yields gate_up and down once per expert (interleaved
        # gu_e0, dn_e0, gu_e1, ... by design, so the dump consumer copies each
        # expert slice as it arrives), while the aggregate yields each name once
        # per layer with the expert rows stacked.
        assert set(names) == {n for n, _ in iter_oracle_state(weights)}
        counts = collections.Counter(names)
        expert_names = set()
        for layer in range(spec.num_layers):
            g, d = qwen4_artifact.expert_source_names(spec, layer)
            expert_names.update((oracle_name(g), oracle_name(d)))
        assert all(counts[n] == (spec.num_experts if n in expert_names else 1) for n in counts)
        experts = qwen4_artifact.expert_source_names(spec, 1)
        gu_name, dn_name = oracle_name(experts[0]), oracle_name(experts[1])
        layer_seq = [n for n in names if n in (gu_name, dn_name)]
        assert layer_seq == [gu_name, dn_name] * spec.num_experts
        gu = [a for n, e, a in pieces if n == gu_name]
        dn = [a for n, e, a in pieces if n == dn_name]
        assert [e for n, e, _ in pieces if n == gu_name] == list(range(spec.num_experts))
        assert np.stack(gu).shape == agg[gu_name].shape
        assert np.stack(dn).shape == agg[dn_name].shape
        swap = list(iter_oracle_state_pieces(weights, swap=(1, 0, 1)))
        gu_swap = [a for n, e, a in swap if n == gu_name]
        assert not np.array_equal(gu_swap[0], gu[0])
        assert np.array_equal(gu_swap[0], gu[1]) and np.array_equal(gu_swap[1], gu[0])
        assert all(a is not None for _, e, a in pieces if e is None)
    finally:
        weights.close()

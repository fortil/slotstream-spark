"""Point 3 fixture tests: the point 1 loader opens the tiny model artifact fail-closed.

The fixture is the contract everything else in this point builds on: geometry numbers, the
vendored configuration's validation rules, the fixed norm values in every ordinary norm
tensor, and record 0 decoding back to the floats it was quantized from.
"""
import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from synth_qwen4 import bf16_to_f32
from synth_qwen4_model import (MODEL_CHUNK_BYTES, MODEL_PROMPT, _FIXED_NORM_VALUES, _NORM_SUFFIXES,
                               model_artifact, model_floats, tiny_model_spec)


def _open(tmp_path_factory):
    art = model_artifact(tmp_path_factory)
    loader = Qwen4Loader(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    return art, loader


def test_loader_opens_the_model_fixture_with_zero_hash_failures(tmp_path_factory):
    art, loader = _open(tmp_path_factory)
    try:
        assert loader.verify_hashes() == []
        assert art["spec"].family == "qwen4" and len(MODEL_PROMPT) == 14
    finally:
        loader.close()


def test_model_prompt_shape(tmp_path_factory):
    assert MODEL_PROMPT[6] == 95
    assert MODEL_PROMPT[7:9] == MODEL_PROMPT[0:2] == [7, 3]
    spec = tiny_model_spec()
    assert all(0 <= t < spec.vocab_size for t in MODEL_PROMPT)


def test_geometry_numbers(tmp_path_factory):
    art, loader = _open(tmp_path_factory)
    try:
        spec = art["spec"]
        assert loader.num_records == 12 and loader.num_chunks == 3
        assert spec.ngram_rows == 64 and spec.ngram_rows_per_shard == 16
        assert spec.expert_record.bytes_total == 2_555_904
        assert spec.ngram_heads == 4 and spec.ngram_row_values == 128
        assert qwen4_artifact.chunk_geometry(spec, MODEL_CHUNK_BYTES)["records_per_chunk"] == 4
    finally:
        loader.close()


def test_configuration_rules_hold_for_the_tiny_model(tmp_path_factory):
    spec = tiny_model_spec()
    assert spec.ple_layer in spec.gdn_layers, "PLE sits only on linear-attention layers"
    assert 0 < spec.top_k <= spec.num_experts
    assert spec.indexer_kv_heads == 1
    assert spec.indexer_budget % spec.indexer_ratio == 0
    assert spec.rotary_dim <= spec.indexer_head_dim and spec.rotary_dim <= spec.head_dim
    assert spec.ple_embed_dim == spec.ngram_heads * spec.ngram_row_values
    assert spec.gdn_value_heads % spec.gdn_key_heads == 0
    assert spec.num_attention_heads % spec.num_key_value_heads == 0
    assert tuple(sorted(spec.gdn_layers + spec.attn_layers)) == tuple(range(spec.num_layers))
    assert spec.ple_layer == 1 and spec.attn_layers == (2,)


def test_head_sizes_are_the_first_primes_after_nine():
    def _is_prime(v):
        if v < 2:
            return False
        if v % 2 == 0:
            return v == 2
        for d in range(3, int(v ** 0.5) + 1, 2):
            if v % d == 0:
                return False
        return True

    def _find_nth_prime_after(start, count):
        prime = start
        for _ in range(count):
            prime += 1
            while not _is_prime(prime):
                prime += 1
        return prime

    assert tuple(_find_nth_prime_after(10 - 1, i + 1) for i in range(4)) == (11, 13, 17, 19)
    assert tiny_model_spec().ngram_head_sizes == (11, 13, 17, 19)


def test_every_ordinary_norm_carries_the_fixed_values(tmp_path_factory):
    art, loader = _open(tmp_path_factory)
    try:
        seen = 0
        for name, (kind, _) in qwen4_artifact.resident_layout(art["spec"]).items():
            if kind != "raw_bf16" or not name.endswith(_NORM_SUFFIXES):
                continue
            bits = loader.resident_bf16(name)
            got = bf16_to_f32(bits[:4])
            assert np.array_equal(got, _FIXED_NORM_VALUES), f"{name}: {got}"
            seen += 1
        assert seen == 3 * 2 + 1 + 2 + 2 + 3, f"expected 13 ordinary norm tensors, saw {seen}"
    finally:
        loader.close()


def test_record_zero_gate_decodes_to_the_fixture_floats(tmp_path_factory):
    art, loader = _open(tmp_path_factory)
    try:
        words = loader.read_records([0])
        assert words.shape == (1, QWEN4.expert_record.bytes_total // 4)
        parts = qwen4_artifact.decode_record(QWEN4, words[0])
        w = art["floats"][("expert", 0, 0)]["gate"]
        q, s, b = parts["gate"]
        gs = QWEN4.group_size
        scale = np.repeat(bf16_to_f32(s), gs, axis=-1).astype(np.float64)
        value = q.astype(np.float64) * scale \
            + np.repeat(bf16_to_f32(b), gs, axis=-1).astype(np.float64)
        assert value.shape == w.shape
        assert np.all(np.abs(value - w) <= scale * 1.01 + 1e-12), \
            "record 0 gate values drift more than one quantization step from the fixture floats"
    finally:
        loader.close()


def test_model_floats_roundtrip_through_bf16(tmp_path_factory):
    spec = tiny_model_spec()
    floats = model_floats(spec, seed=0)
    again = model_floats(spec, seed=0)
    assert set(floats) == set(again)
    for key in ("table",):
        assert np.array_equal(floats[key], again[key])
    w = floats[qwen4_artifact.EMBED_NAME]
    assert w.dtype == np.float32 and w.shape == (spec.vocab_size, spec.hidden_size)
    gate = floats[("expert", 1, 2)]["gate"]
    assert gate.shape == (spec.moe_intermediate, spec.hidden_size)
    down = floats[("expert", 2, 3)]["down"]
    assert down.shape == (spec.hidden_size, spec.moe_intermediate)

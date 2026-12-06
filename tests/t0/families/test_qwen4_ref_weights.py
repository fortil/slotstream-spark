"""Weights adapter tests (contract C-A): bit-exact decoders, fold classes, fail-closed open.

Every dequantized value is compared with an existing independent decoder (the 8-bit fp32
`mlx_ckpt.dequant_affine`, the 6-bit fp64 `ref_cpu.dequant_record`), every ordinary norm
class is checked against the fixed fixture values, and every loader or hash refusal reaches
the caller unchanged with the loader closed behind it.
"""
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model import mlx_ckpt
from slotstream_spark.model.families import qwen4_artifact, ref_cpu
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from synth_qwen4 import bf16_to_f32, quantize_groups_np
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact
from test_qwen4_ref_ops import _code_text

ROOT = Path(__file__).resolve().parents[3]
FIXED = [1.0 + 2.0 ** -9, 1.0 - 2.0 ** -10, 1.0 + 3.0 * 2.0 ** -12]
NORM_CLASSES = {
    "attn hc_norm": (0, "attn_hyper_connection.hc_norm.weight"),
    "mlp hc_norm": (0, "mlp_hyper_connection.hc_norm.weight"),
    "mixer hc_norm": (None, "hyper_connection_mixer.hc_norm.weight"),
    "q_norm": (2, "self_attn.q_norm.weight"),
    "k_norm": (2, "self_attn.k_norm.weight"),
    "indexer q_layernorm": (2, "self_attn.indexer.q_layernorm.weight"),
    "indexer k_layernorm": (2, "self_attn.indexer.k_layernorm.weight"),
    "ple norm_key": (1, "ple.norm_key.weight"),
    "ple norm_query": (1, "ple.norm_query.weight"),
    "ple norm_conv": (1, "ple.norm_conv.weight"),
}


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture()
def weights(art):
    w = Qwen4RefWeights.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                             allow_buffered=True)
    yield w
    w.close()


def _flip_byte(path: Path, offset: int = 0) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))


def _copy_artifact(art, tmp_path, *, flip=None, truncate_ngram=False):
    d = tmp_path / "copy"
    shutil.copytree(art["dir"], d)
    if flip == "experts":
        _flip_byte(d / "experts.bin")
    elif flip == "ngram":
        _flip_byte(d / "ngram.bin")
    if truncate_ngram:
        raw = (d / "ngram.bin").read_bytes()
        (d / "ngram.bin").write_bytes(raw[:-16])
    return d


def test_affine_matches_the_8bit_decoder_bit_exactly(art, weights):
    spec = art["spec"]
    checked = 0
    for name, (kind, _) in qwen4_artifact.resident_layout(spec).items():
        if kind != "affine":
            continue
        if not (".layers.0." in name or name == "lm_head.weight"):
            continue
        got = weights.affine(name).astype(np.float32)
        ra = weights.loader.resident_affine(name)
        want = mlx_ckpt.dequant_affine(ra.qwords.view(np.uint32), ra.qscales, ra.qbiases, bits=8)
        assert np.array_equal(got, want), name
        checked += 1
    assert checked == 11, f"expected the 10 affine residents of GDN layer 0 plus lm_head, got {checked}"


def test_expert_matches_the_6bit_fp64_decoder_bit_exactly(art, weights):
    spec = art["spec"]
    for layer in range(spec.num_layers):
        for e in range(spec.num_experts):
            got = weights.expert(layer, e)
            words = weights.loader.read_records([weights.loader.record_id(layer, e)])
            want = ref_cpu.dequant_record(words[0], spec)
            for proj in ("gate", "up", "down"):
                assert np.array_equal(got[proj], want[proj][1]), (layer, e, proj)
    assert len(weights._expert_cache) <= 8


def test_ngram_rows_match_the_fixture_quantization(art, weights):
    spec = art["spec"]
    table = art["floats"]["table"]
    q, s, b = quantize_groups_np(table, spec.ngram_bits, spec.group_size)
    want = q.astype(np.float64) * np.repeat(bf16_to_f32(s), spec.group_size, axis=-1) \
        + np.repeat(bf16_to_f32(b), spec.group_size, axis=-1)
    got = weights.ngram_rows(range(spec.ngram_rows))
    assert np.array_equal(got, want)


def test_every_ordinary_norm_class_folds_the_fixed_values_exactly(art, weights):
    spec = art["spec"]
    checked = 0
    for label, (layer, suffix) in NORM_CLASSES.items():
        name = weights.name(layer, suffix)
        got = weights.norm(name)[:3]
        assert np.array_equal(got, np.array(FIXED)), label
        assert np.all(got != 1.0), f"{label}: the fp32 fold collapsed to 1"
        assert not np.array_equal(got, weights.raw(name)[:3]), f"{label}: equals the raw weight"
        checked += 1
    assert checked == len(NORM_CLASSES)


def test_gated_gdn_norm_is_refused_and_raw_is_stored(art, weights):
    name = weights.name(0, "linear_attn.norm.weight")
    with pytest.raises(ValueError, match="as stored"):
        weights.norm(name)
    raw = weights.raw(name)
    bits = weights.loader.resident_bf16(name)
    assert np.array_equal(raw, bf16_to_f32(bits).astype(np.float64))
    assert not np.array_equal(raw[:4], np.array([1.0, 1.0, 1.0, 1.0]))


def test_matvec_uncached_equals_cached(art, tmp_path):
    spec = art["spec"]
    cached = Qwen4RefWeights.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES,
                                  allow_buffered=True, cache_residents=True)
    plain = Qwen4RefWeights.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES,
                                 allow_buffered=True, row_block=100)
    try:
        rng = np.random.default_rng(0)
        for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
            if kind != "affine" or ".layers.0." not in name:
                continue
            x = rng.standard_normal((3, shape[1]))
            a = cached.matvec(name, x)
            b = plain.matvec(name, x)
            denom = np.linalg.norm(a)
            assert np.linalg.norm(a - b) <= 1e-14 * max(denom, 1.0), name
    finally:
        cached.close()
        plain.close()


def test_verify_failures_one_refuses(art, tmp_path):
    d = _copy_artifact(art, tmp_path)
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["verify_failures"] = 1
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="verify_failures must be the int 0, got 1"):
        Qwen4RefWeights.open(d, art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)


def test_flipped_expert_byte_refuses_and_closes(art, tmp_path, monkeypatch):
    d = _copy_artifact(art, tmp_path, flip="experts")
    calls = []
    original = Qwen4Loader.close

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(Qwen4Loader, "close", counting)
    with pytest.raises(ValueError, match="artifact hashes differ: experts layer 0"):
        Qwen4RefWeights.open(d, art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert calls, "the loader was not closed after the hash refusal"
    opened = Qwen4RefWeights.open(d, art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                                  allow_buffered=True, verify_hashes=False)
    opened.close()


def test_flipped_table_byte_refuses_and_closes(art, tmp_path, monkeypatch):
    d = _copy_artifact(art, tmp_path, flip="ngram")
    calls = []
    original = Qwen4Loader.close

    def counting(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(Qwen4Loader, "close", counting)
    with pytest.raises(ValueError, match="ngram shard"):
        Qwen4RefWeights.open(d, art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert calls, "the loader was not closed after the hash refusal"


def test_truncated_table_refuses_with_the_loader_message(art, tmp_path):
    d = _copy_artifact(art, tmp_path, truncate_ngram=True)
    with pytest.raises(ValueError, match=r"is \d+ B, expected \d+ B"):
        Qwen4RefWeights.open(d, art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)


def test_static_guard_tokens_and_imports():
    path = ROOT / "slotstream_spark" / "model" / "families" / "qwen4_ref_weights.py"
    text = _code_text(path)
    for token in ("fromfile", "pread", "os.open", "<<", ">>", "piece(", "struct", ".view(",
                  "1e-5"):
        assert token not in text, token
    tree = ast.parse(path.read_text())
    families = {"qwen4", "qwen4_artifact", "qwen4_loader", "qwen4_ref_ops"}
    plain = {"numpy", "collections", "functools", "typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] in plain, f"import {a.name} is outside the allowlist"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "slotstream_spark.model.families":
                for a in node.names:
                    assert a.name in families, f"import {a.name} is outside the allowlist"
            elif node.module.startswith("slotstream_spark.model.families."):
                assert node.module.split(".")[-1] in families, \
                    f"import {node.module} is outside the allowlist"
            else:
                assert node.module in plain, f"import {node.module} is outside the allowlist"


def test_weights_module_imports_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_ref_weights"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

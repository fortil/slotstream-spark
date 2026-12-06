"""Qwen4Loader against a tiny synthetic qwen4-mixb-v1 artifact (numpy only, no torch).

The artifact is written once per module and copied per corruption case, so every refusal is
raised inside `__init__` against a pristine directory except the one byte under test.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_artifact import decode_ngram_rows, decode_record
from slotstream_spark.model.families.qwen4_artifact import unpack_codes
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4 import TINY_CHUNK_BYTES, bf16_bits, bf16_to_f32, tiny_spec, write_safetensors
from synth_qwen4 import write_tiny_artifact, write_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[3]
TINY = tiny_spec()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4tiny")
    ckpt = write_tiny_checkpoint(root / "ckpt", TINY, seed=0)
    made = write_tiny_artifact(root / "art", TINY, ckpt)
    return {"dir": root / "art", "ckpt": root / "ckpt", "made": made}


def _rec_words(made, rid) -> np.ndarray:
    return np.frombuffer(made["records"][rid], dtype=np.uint8).view(np.int32)


def _loader(art):
    return Qwen4Loader(art["dir"], TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)


_copy_n = 0


def _copy(art_dir, tmp_path):
    global _copy_n
    _copy_n += 1
    dst = tmp_path / f"art{_copy_n}"
    shutil.copytree(art_dir, dst)
    return dst


def _rewrite_residents(dst, drop=None, edit=None):
    """Rewrite residents.safetensors without `drop` or with `edit(name, array) -> array`."""
    with Checkpoint(dst / "residents.safetensors", allow_buffered=True) as res:
        names = list(res.tensors())
        tensors = {n: res.read_array(n).copy() for n in names}
    if drop is not None:
        del tensors[drop]
    if edit is not None:
        for n in list(tensors):
            out = edit(n, tensors[n])
            if out is not None:
                tensors[n] = out
    write_safetensors(dst / "residents.safetensors",
                      {n: tensors[n] for n in tensors if drop != n})


def _rewrite_manifest(dst, **changes):
    m = json.loads((dst / "manifest.json").read_text())
    for key, value in changes.items():
        section, _, sub = key.partition(".")
        if sub:
            m[section][sub] = value
        else:
            m[section] = value
    (dst / "manifest.json").write_text(json.dumps(m))


# --- step 6: fail-closed open -----------------------------------------------------
def test_open_succeeds(art):
    with Qwen4Loader(art["dir"], TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True) as ld:
        assert ld.num_records == 6
        assert ld.records_per_chunk == 4
        assert ld.num_chunks == 2
        assert ld.row_bytes == 104
        assert ld.record_words == 638_976


def test_open_refuses_wrong_spec_or_chunk(art):
    with pytest.raises(ValueError):
        Qwen4Loader(art["dir"], QWEN4, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)
    with pytest.raises(ValueError):
        Qwen4Loader(art["dir"], TINY, chunk_bytes=qwen4_artifact.CHUNK_BYTES, allow_buffered=True)


def test_open_refuses_manifest_changes(art, tmp_path):
    dst = _copy(art["dir"], tmp_path)
    _rewrite_manifest(dst, format="step37-mixb-v1")
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)
    dst = _copy(art["dir"], tmp_path)
    _rewrite_manifest(dst, verify_failures=1)
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)


def test_open_refuses_file_sizes(art, tmp_path):
    dst = _copy(art["dir"], tmp_path)
    raw = (dst / "experts.bin").read_bytes()
    (dst / "experts.bin").write_bytes(raw[:-4096])
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)
    dst = _copy(art["dir"], tmp_path)
    (dst / "ngram.bin").write_bytes((dst / "ngram.bin").read_bytes() + b"\x00")
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)


def test_open_refuses_residents_and_buffers(art, tmp_path):
    dst = _copy(art["dir"], tmp_path)
    _rewrite_residents(dst, drop="lm_head.qwords")
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)
    dst = _copy(art["dir"], tmp_path)

    def bump(name, arr):
        if name.endswith("layer_multipliers"):
            arr[0] += 1
            return arr
        return None

    _rewrite_residents(dst, edit=bump)
    with pytest.raises(ValueError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)


def test_open_missing_manifest(art, tmp_path):
    dst = _copy(art["dir"], tmp_path)
    (dst / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True)


def test_open_has_no_router_bias_accessor():
    assert not hasattr(Qwen4Loader, "router_bias")


def test_open_import_without_torch():
    code = ("import sys; sys.modules['torch'] = None; "
            "import slotstream_spark.model.families.qwen4_loader")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --- step 7: expert reads -----------------------------------------------------------
def test_experts_read_records_bit_exact(art):
    made = art["made"]
    with _loader(art) as ld:
        got = ld.read_records([5, 0])
        assert got.shape == (2, 638_976) and got.dtype == np.int32
        assert np.array_equal(got[0], _rec_words(made, 5))
        assert np.array_equal(got[1], _rec_words(made, 0))
        dec = decode_record(QWEN4, ld.read_records([0])[0])
        parts0 = made["parts"][0]
        for proj in ("gate", "up", "down"):
            q, s, b = dec[proj]
            assert np.array_equal(q, parts0[proj][0]), proj
            assert np.array_equal(s, parts0[proj][1]), proj
            assert np.array_equal(b, parts0[proj][2]), proj
        gate_codes = dec["gate"][0]
        assert np.all(gate_codes[:, 5::16] == 63) and np.all(gate_codes[:, 10::16] == 16)


def test_experts_layer_chunk_reads(art):
    made = art["made"]
    want_layer1 = np.stack([_rec_words(made, r) for r in (3, 4, 5)])
    want_chunk0 = np.stack([_rec_words(made, r) for r in (0, 1, 2, 3)])
    want_chunk1 = np.stack([_rec_words(made, r) for r in (4, 5)])
    with _loader(art) as ld:
        assert np.array_equal(ld.read_layer(1), want_layer1)
        assert np.array_equal(ld.read_chunk(0), want_chunk0)
        chunk1 = ld.read_chunk(1)
        assert chunk1.shape == (2, 638_976) and np.array_equal(chunk1, want_chunk1)
        assert ld.chunk_of(4) == (1, 0)
        assert ld.record_id(1, 2) == 5
        with pytest.raises(ValueError):
            ld.read_records([6])
        with pytest.raises(ValueError):
            ld.read_chunk(2)
        with pytest.raises(ValueError):
            ld.read_layer(2)
        with pytest.raises(ValueError):
            ld.record_id(0, 3)
        assert ld.read_records([]).shape == (0, 638_976)


# --- step 8: resident accessors ------------------------------------------------------
def test_residents_affine_accessor(art):
    made = art["made"]
    name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    with _loader(art) as ld:
        w = ld.resident_affine(name)
        assert w.qwords.dtype == np.int32 and tuple(w.qwords.shape) == (256, 512)
        base = name[:-len(".weight")]
        assert np.array_equal(w.qscales, made["residents"][base + ".qscales"])
        assert np.array_equal(w.qbiases, made["residents"][base + ".qbiases"])
        assert w.rows == 256 and w.k == 2048 and w.bits == 8 and w.group_size == 64
        assert np.array_equal(unpack_codes(w.qwords, 8), made["codes"][name])


def test_residents_bf16_accessors(art):
    made = art["made"]
    with _loader(art) as ld:
        name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"
        w = ld.resident_bf16(name)
        assert np.array_equal(w, made["residents"][name])
        folded = bf16_bits(1.0 + bf16_to_f32(w))
        assert not np.array_equal(w, folded)
        conv = ld.resident_bf16("model.language_model.layers.0.linear_attn.conv1d.weight")
        assert conv.shape == (256, 1, 4)
        names = ld.resident_names()
        assert names["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] == "affine"
        assert names[qwen4_artifact.EMBED_NAME] == "raw_bf16"
        assert names["model.language_model.layers.0.ple.ple_embedding.layer_multipliers"] \
            == "ngram_buffers"


def test_residents_embedding_rows_and_bytes(art):
    made = art["made"]
    with _loader(art) as ld, Checkpoint(art["ckpt"], allow_buffered=True) as src:
        got = ld.embedding_rows([5, 0, 5])
        assert got.dtype == np.uint16 and got.shape == (3, TINY.hidden_size)
        want = src.read_rows(qwen4_artifact.EMBED_NAME, [5, 0, 5])
        assert np.array_equal(got, want)
        assert np.array_equal(got, made["residents"][qwen4_artifact.EMBED_NAME][[5, 0, 5]])
        assert ld.tensor_bytes(qwen4_artifact.EMBED_NAME, 128, 256) == \
            src.read_bytes(qwen4_artifact.EMBED_NAME, 128, 256)
        bufs = ld.hash_buffers()
        assert np.array_equal(bufs["layer_multipliers"], np.array(TINY.ngram_multipliers))
        assert np.array_equal(bufs["ngram_heads_offsets"], np.array(TINY.ngram_head_offsets))
        assert np.array_equal(bufs["ngram_heads_vocab_sizes"], np.array(TINY.ngram_head_sizes))
        assert all(b.dtype == np.int64 for b in bufs.values())
        assert ld.tensor_bytes(qwen4_artifact.EMBED_NAME, 0, 4) == \
            src.read_bytes(qwen4_artifact.EMBED_NAME, 0, 4)


def test_residents_accessors_fail_closed(art):
    with _loader(art) as ld:
        with pytest.raises(ValueError):
            ld.resident_affine(qwen4_artifact.EMBED_NAME)
        with pytest.raises(ValueError):
            ld.resident_bf16("lm_head.weight")
        with pytest.raises(ValueError):
            ld.resident_affine("nope.weight")
        with pytest.raises(ValueError):
            ld.embedding_rows([96])
        with pytest.raises(ValueError):
            ld.tensor_bytes("model.language_model.layers.0.linear_attn.A_log.nope")


# --- step 9: n-gram reads ------------------------------------------------------------
def test_ngram_reads_in_shard_order(art):
    made = art["made"]
    table = np.frombuffer(made["ngram"], dtype=np.uint8).reshape(TINY.ngram_rows, 104)
    with _loader(art) as ld:
        got = ld.ngram_rows([0, 159, 160, 639])
        assert got.dtype == np.uint8 and got.shape == (4, 104)
        for i, rid in enumerate((0, 159, 160, 639)):
            assert np.array_equal(got[i], table[rid]), rid
        assert ld.ngram_shard_of(160) == (1, 0)
        q, s, b = decode_ngram_rows(TINY, got[2:3])
        assert np.all(q == 0)
        assert s.tolist() == [[0x3F80] * (128 // 64)]
        assert b.tolist() == [[0x3F00] * (128 // 64)]
        whole = ld.load_ngram_table()
        assert whole.shape == (640, 104) and np.array_equal(whole, table)
        assert ld.ngram_rows([]).shape == (0, 104)
        with pytest.raises(ValueError):
            ld.ngram_rows([640])
        with pytest.raises(ValueError):
            ld.ngram_rows([-1])


# --- step 10: hash recomputation ------------------------------------------------------
def _flip(dst, rel, pos):
    raw = bytearray((dst / rel).read_bytes())
    raw[pos] ^= 0xFF
    (dst / rel).write_bytes(bytes(raw))


def test_hashes_clean_artifact(art):
    with _loader(art) as ld:
        assert ld.verify_hashes() == []


def test_hashes_report_single_corruptions(art, tmp_path):
    cases = [("experts.bin", 4 * TINY.expert_record.bytes_total + 1000, ["experts layer 1"]),
             ("ngram.bin", 330 * 104 + 5, ["ngram shard 2"])]
    for rel, pos, want in cases:
        dst = _copy(art["dir"], tmp_path)
        _flip(dst, rel, pos)
        with Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True) as ld:
            assert ld.verify_hashes() == want
            assert ld.verify_hashes(block_bytes=1000) == want
    dst = _copy(art["dir"], tmp_path)
    _flip(dst, "residents.safetensors",
          (dst / "residents.safetensors").stat().st_size - 1)
    # the loader still opens: the last tensor in file order is lm_head.qbiases, not a buffer
    with Qwen4Loader(dst, TINY, chunk_bytes=TINY_CHUNK_BYTES, allow_buffered=True) as ld:
        assert ld.verify_hashes() == ["residents"]
        assert ld.verify_hashes(block_bytes=1000) == ["residents"]

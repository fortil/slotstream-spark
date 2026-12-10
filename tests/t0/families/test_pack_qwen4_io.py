"""Transactional writer tests (step 7): the streaming safetensors writer read back through the
repo's reader (and, in the container, the official parser), the header rules, the slab and the
progress/resume rules.

Every write happens under pytest tmp_path; weights and artifacts never enter git.
"""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families.pack_qwen4 import (
    ArtifactPaths, Progress, SafetensorsStreamWriter, Slab, atomic_write_json, rehash_done,
)
from slotstream_spark.model.mlx_ckpt import Checkpoint


ENTRIES = [("model.language_model.embed_tokens.weight", "BF16", (64, 128)),
           ("lm_head.qwords", "I32", (64, 32)),
           ("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", "I64", (3,))]
META = {"format": "qwen4-mixb-v1", "layout_version": "1"}


def _write_stream(path, chunks_per_entry=3):
    rng = np.random.default_rng(21)
    blobs = [rng.integers(0, 2 ** 16, size=(64, 128), dtype=np.uint16).view(np.uint8).reshape(-1),
             rng.integers(0, 2 ** 31, size=(64, 32), dtype=np.int32).view(np.uint8).reshape(-1),
             np.array([5, 7, 9], np.int64).view(np.uint8).reshape(-1)]
    w = SafetensorsStreamWriter(path, ENTRIES, META)
    for (key, _dtype, _shape), blob in zip(ENTRIES, blobs):
        step = -(-blob.nbytes // chunks_per_entry)
        for off in range(0, blob.nbytes, step):
            w.write(key, blob[off:off + step])
    size = w.close()
    return blobs, size


def test_stream_writer_reads_back_through_mlx_ckpt(tmp_path):
    path = tmp_path / "residents.safetensors"
    blobs, size = _write_stream(path)
    ck = Checkpoint(path, allow_buffered=True)
    try:
        assert sorted(ck.tensors()) == sorted(k for k, _d, _s in ENTRIES)
        for (key, dtype, shape), blob in zip(ENTRIES, blobs):
            info = ck.info(key)
            assert info.dtype == dtype and tuple(info.shape) == shape
            got = np.frombuffer(ck.read_bytes(key), dtype=blob.dtype)
            assert np.array_equal(got.reshape(blob.shape), blob.view(blob.dtype))
        assert path.stat().st_size == size
    finally:
        ck.close()


def test_header_rules(tmp_path):
    path = tmp_path / "residents.safetensors"
    _write_stream(path)
    (n,) = struct.unpack("<Q", path.read_bytes()[:8])
    hb = path.read_bytes()[8:8 + n]
    assert hb.startswith(b"{")
    assert (8 + n) % 8 == 0
    header = json.loads(hb)
    assert header["__metadata__"] == META
    offsets = []
    for key, _dtype, _shape in ENTRIES:
        b, e = header[key]["data_offsets"]
        offsets.append((b, e))
    assert offsets[0][0] == 0
    assert offsets[-1][1] == sum(e - b for b, e in offsets)
    for (b1, e1), (b2, _e2) in zip(offsets, offsets[1:]):
        assert b2 == e1                            # tiles the buffer with no hole


def test_out_of_order_key_refused(tmp_path):
    w = SafetensorsStreamWriter(tmp_path / "f", ENTRIES, META)
    with pytest.raises(ValueError):
        w.write(ENTRIES[1][0], b"\x00" * 8)
    try:                                       # the file stays incomplete; close is best effort
        w.close()
    except ValueError:
        pass


def test_incomplete_close_refused(tmp_path):
    w = SafetensorsStreamWriter(tmp_path / "f", ENTRIES, META)
    w.write(ENTRIES[0][0], b"\x00" * 8)
    with pytest.raises(ValueError):
        w.close()


def test_duplicate_key_refused(tmp_path):
    with pytest.raises(ValueError):
        SafetensorsStreamWriter(tmp_path / "f",
                                ENTRIES + [ENTRIES[0]], META)


def test_alignment_refused(tmp_path):
    # an I32 entry after a 2-byte BF16 entry: offset 2 is not a multiple of 4
    entries = [("small", "BF16", (1, 1)), ("words", "I32", (4,))]
    with pytest.raises(ValueError):
        SafetensorsStreamWriter(tmp_path / "f", entries, META)


def test_overflow_refused(tmp_path):
    w = SafetensorsStreamWriter(tmp_path / "f", ENTRIES, META)
    with pytest.raises(ValueError):
        w.write(ENTRIES[0][0], b"\x00" * (2 * 64 * 128 + 2))
    try:
        w.close()
    except ValueError:
        pass


def test_official_parser_reads_it(tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    import torch
    from safetensors.torch import safe_open
    path = tmp_path / "residents.safetensors"
    blobs, _size = _write_stream(path)
    with safe_open(str(path), framework="pt") as f:
        assert sorted(f.keys()) == sorted(k for k, _d, _s in ENTRIES)
        assert f.metadata() == META
        emb = f.get_tensor(ENTRIES[0][0])
        assert emb.dtype == torch.bfloat16
        # one BF16 tensor viewed as int16 equals the written bytes
        assert emb.view(torch.int16).numpy().tobytes() == blobs[0].tobytes()


def test_slab_size_rules(tmp_path):
    right = tmp_path / "right.bin"
    s = Slab(right, 1024)
    s.close()
    s2 = Slab(right, 1024)
    assert s2.fresh is False
    s2.close()
    s3 = Slab(right, 2048)
    assert s3.fresh is True
    assert right.stat().st_size == 2048
    s3.close()


def test_slab_write_read_sync(tmp_path):
    s = Slab(tmp_path / "slab.bin", 4096)
    s.write_at(100, b"hello world")
    assert s.read_at(100, 11) == b"hello world"
    s.sync(100, 11)
    s.close()


def test_progress_identity(tmp_path):
    p = tmp_path / "pack-progress.json"
    pr = Progress(p, {"geometry": "g1", "quantizer": "q1"})
    pr.record("experts", 0, "a" * 64)
    pr.record("experts", 1, "b" * 64)
    assert pr.done("experts") == {0: "a" * 64, 1: "b" * 64}
    other = Progress(p, {"geometry": "g2", "quantizer": "q1"})
    assert other.done("experts") == {}
    same = Progress(p, {"geometry": "g1", "quantizer": "q1"})
    assert same.done("experts") == {0: "a" * 64, 1: "b" * 64}
    same.drop("experts", 1)
    assert Progress(p, pr.identity).done("experts") == {0: "a" * 64}
    same.reset("experts")
    assert Progress(p, pr.identity).done("experts") == {}
    pr.remove()
    assert not p.exists()


def test_atomic_write_json_leaves_no_part(tmp_path):
    p = tmp_path / "x.json"
    atomic_write_json(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not (tmp_path / "x.json.part").exists()


def test_atomic_write_json_creates_the_parent_directory(tmp_path):
    p = tmp_path / "deep" / "nested" / "seq" / "decode.json"
    atomic_write_json(p, {"b": 2})
    assert json.loads(p.read_text()) == {"b": 2}
    assert not list(p.parent.glob("*.part"))


def test_rehash_done_drops_a_tampered_unit(tmp_path):
    slab_path = tmp_path / "slab.bin"
    unit = 64
    s = Slab(slab_path, unit * 3)
    p = tmp_path / "pack-progress.json"
    pr = Progress(p, {"run": 1})
    for i in range(3):
        blob = bytes([i] * unit)
        s.write_at(i * unit, blob)
        s.sync(i * unit, unit)
        pr.record("stage", i, hashlib.sha256(blob).hexdigest())
    assert rehash_done(s, pr, "stage", lambda i: i * unit, unit) == {0, 1, 2}
    blob = bytearray(s.read_at(1 * unit, unit))
    blob[7] ^= 0xFF
    s.write_at(1 * unit, bytes(blob))
    assert rehash_done(s, pr, "stage", lambda i: i * unit, unit) == {0, 2}
    assert pr.done("stage") == {0: pr.done("stage")[0], 2: pr.done("stage")[2]}
    s.close()


def test_artifact_paths(tmp_path):
    paths = ArtifactPaths(tmp_path)
    assert paths.final("experts.bin") == tmp_path / "experts.bin"
    assert paths.tmp("experts.bin") == tmp_path / "experts.bin.tmp"
    assert paths.progress == tmp_path / "pack-progress.json"
    assert paths.pack_json == tmp_path / "pack.json"
    assert paths.manifest == tmp_path / "manifest.json"
    assert paths.report == tmp_path / "verify-report.json"

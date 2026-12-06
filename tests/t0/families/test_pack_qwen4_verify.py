"""Verify tests (step 10): the accepted manifest, a read-only artifact, one flipped byte in
each of the three files, in the embedding and in a non-anchor table row, and the refusals
before opening.

The fixture is packed once per module; every negative test corrupts its own copy. All verify
calls in this process pass `allow_same_process=True`, because the module fixture packed in
this same process; test_same_process_refuses pins the refusal itself.
"""
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.pack_qwen4 import (
    PackError, PackInputError, PackGeometry, pack,
)
from slotstream_spark.model.families.pack_qwen4_verify import verify
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

ROOT = Path(__file__).resolve().parents[3]
RECORD_BYTES = 2_555_904
ROW_BYTES = 104
FREE_KB = 67_108_864


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4-pack-verify")
    ckpt = root / "ckpt"
    out = root / "out"
    fx = write_synth_qwen4(ckpt)
    meminfo = root / "meminfo"
    meminfo.write_text(f"MemAvailable:    {FREE_KB} kB\n")
    pack(ckpt, out, NpQuantizer(), geom=fx["geometry"], sums_path=ckpt / "SHA256SUMS",
         table_path=ckpt / "tensors.csv", meminfo_path=meminfo, allow_buffered=True,
         sums_pin=fx["sums"], spec=fx["spec"])
    assert not (out / "manifest.json").exists()
    return {"fx": fx, "ckpt": ckpt, "out": out, "meminfo": meminfo, "root": root}


def _verify(env, out=None, **kw):
    fx = env["fx"]
    args = dict(geom=fx["geometry"], sums_path=env["ckpt"] / "SHA256SUMS",
                table_path=env["ckpt"] / "tensors.csv", meminfo_path=env["meminfo"],
                allow_buffered=True, allow_same_process=True, sums_pin=fx["sums"],
                spec=fx["spec"])
    args.update(kw)
    quantizer = args.pop("quantizer", NpQuantizer())
    return verify(env["ckpt"], out if out is not None else env["out"], quantizer, **args)


def _copy(env, tmp_path):
    dst = tmp_path / "out"
    shutil.copytree(env["out"], dst)
    return dst


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_writes_an_accepted_manifest(packed, tmp_path):
    out = _copy(packed, tmp_path)
    (out / "verify-report.json").write_text("{}")          # a stale report
    before = {n: _file_hash(out / n) for n in
              ("experts.bin", "residents.safetensors", "ngram.bin")}
    result = _verify(packed, out=out)
    assert result["ok"] is True and result["mismatches"] == 0
    assert result["coverage"] == {"expert_projections": 18, "residents_affine": 3,
                                  "residents_raw": 5, "buffers": 3, "ngram_rows": 36,
                                  "anchors": 24}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["verify_failures"] == 0
    assert not (out / "verify-report.json").exists()       # the stale report is gone
    qwen4_artifact.check_manifest(manifest, packed["fx"]["spec"], 1 << 30)
    after = {n: _file_hash(out / n) for n in before}
    assert before == after


def test_verify_reads_a_read_only_artifact(packed, tmp_path):
    out = _copy(packed, tmp_path)
    for name in ("experts.bin", "residents.safetensors", "ngram.bin"):
        (out / name).chmod(0o444)
    result = _verify(packed, out=out)
    assert result["ok"] is True
    assert (out / "manifest.json").exists()


def test_header_order_is_free(packed, tmp_path):
    # point 1's check itself: the same (dtype, shape) set in another key order still passes
    expected = dict(qwen4_artifact.resident_file_keys(QWEN4))
    qwen4_artifact.check_residents_header(expected, QWEN4)
    reordered = {k: expected[k] for k in reversed(list(expected))}
    qwen4_artifact.check_residents_header(reordered, QWEN4)
    with pytest.raises(ValueError):
        qwen4_artifact.check_residents_header(
            {k: v for k, v in list(reordered.items())[:-1]}, QWEN4)
    # the verify path: a residents file whose header lists the same tensors in another order
    # verifies clean (the offsets and the recorded size move with the order)
    from slotstream_spark.model.families.pack_qwen4 import SafetensorsStreamWriter
    out = _copy(packed, tmp_path)
    path = out / "residents.safetensors"
    (n,) = struct.unpack("<Q", path.read_bytes()[:8])
    header = json.loads(path.read_bytes()[8:8 + n])
    meta = header["__metadata__"]
    keys = [k for k in header if k != "__metadata__"]
    entries = [(k, header[k]["dtype"], tuple(header[k]["shape"])) for k in reversed(keys)]
    tmp2 = out / "residents-reordered.safetensors"
    w = SafetensorsStreamWriter(tmp2, entries, meta)
    src = Checkpoint(path, allow_buffered=True)
    try:
        for k, _dt, _sh in entries:
            w.write(k, src.read_bytes(k))
        w.close()
    finally:
        src.close()
    tmp2.replace(path)
    pj = json.loads((out / "pack.json").read_text())
    pj["sizes"]["residents.safetensors"] = path.stat().st_size
    (out / "pack.json").write_text(json.dumps(pj))
    result = _verify(packed, out=out)
    assert result["ok"] is True


def test_same_process_refuses(packed):
    with pytest.raises(PackError):
        verify(packed["ckpt"], packed["out"], NpQuantizer(),
               geom=packed["fx"]["geometry"], sums_path=packed["ckpt"] / "SHA256SUMS",
               table_path=packed["ckpt"] / "tensors.csv", meminfo_path=packed["meminfo"],
               allow_buffered=True, sums_pin=packed["fx"]["sums"],
               spec=packed["fx"]["spec"])


def _flip(path, offset):
    blob = bytearray(path.read_bytes())
    blob[offset] ^= 0x01
    path.write_bytes(bytes(blob))


@pytest.mark.parametrize("target", ["expert_down_scales", "embedding", "lm_head_qscales",
                                    "row16"])
def test_one_flipped_byte_is_found(packed, tmp_path, target):
    out = _copy(packed, tmp_path)
    if target == "expert_down_scales":
        off = (1 * 3 + 2) * RECORD_BYTES + packed["fx"]["geometry"].record.piece("down",
                                                                                 "scales")[0]
        _flip(out / "experts.bin", off)
    elif target == "embedding":
        path = out / "residents.safetensors"
        (n,) = struct.unpack("<Q", path.read_bytes()[:8])
        header = json.loads(path.read_bytes()[8:8 + n])
        b0 = header["model.language_model.embed_tokens.weight"]["data_offsets"][0]
        _flip(path, 8 + n + b0)
    elif target == "lm_head_qscales":
        path = out / "residents.safetensors"
        (n,) = struct.unpack("<Q", path.read_bytes()[:8])
        header = json.loads(path.read_bytes()[8:8 + n])
        b0 = header["lm_head.qscales"]["data_offsets"][0]
        _flip(path, 8 + n + b0)
    else:
        _flip(out / "ngram.bin", 16 * ROW_BYTES)           # shard 5, row 1, not an anchor
    result = _verify(packed, out=out)
    assert result["ok"] is False
    assert result["mismatches"] >= 1
    first = result["first"][0]
    if target == "expert_down_scales":
        assert first["unit"] == "experts" and first["layer"] == 1 and first["expert"] == 2
        assert first["proj"] == "down" and first["field"] == "scales"
    elif target == "embedding":
        assert first["unit"] == "residents"
        assert "embed_tokens" in first["key"]
    elif target == "lm_head_qscales":
        assert first["key"] == "lm_head.qscales"
    else:
        assert first["unit"] == "ngram" and first["id"] == 16
    assert (out / "verify-report.json").exists()
    assert not (out / "manifest.json").exists()


def test_existing_manifest_refuses(packed, tmp_path):
    out = _copy(packed, tmp_path)
    (out / "manifest.json").write_text("{}")
    with pytest.raises(PackInputError):
        _verify(packed, out=out)


def test_quantizer_identity_mismatch_refuses(packed, tmp_path):
    out = _copy(packed, tmp_path)

    class OtherQuantizer(NpQuantizer):
        identity = {"impl": "other", "device": "cpu"}

    with pytest.raises(PackInputError):
        _verify(packed, out=out, quantizer=OtherQuantizer())


def test_size_mismatch_refuses_before_opening(packed, tmp_path):
    out = _copy(packed, tmp_path)
    path = out / "ngram.bin"
    path.write_bytes(path.read_bytes()[:-1])               # one byte short
    with pytest.raises(PackInputError):
        _verify(packed, out=out)


def test_verify_module_does_not_import_torch():
    r = subprocess.run([sys.executable, "-c",
                        "import sys, slotstream_spark.model.families.pack_qwen4_verify; "
                        "assert 'torch' not in sys.modules"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

"""Packer-side verifiers (qwen4_verify) against the tiny synthetic pack (numpy only).

The verifiers never read a manifest: every case below runs against a copy whose
`manifest.json` has been deleted, and the checks still hold.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4_verify import verify_embedding_bytes
from slotstream_spark.model.families.qwen4_verify import verify_ngram_shard_edges
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4 import encode_rows_np, tiny_spec
from synth_qwen4 import write_safetensors, write_tiny_artifact, write_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[3]
TINY = tiny_spec()

_copy_n = 0


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4verify")
    ckpt = write_tiny_checkpoint(root / "ckpt", TINY, seed=0)
    write_tiny_artifact(root / "art", TINY, ckpt)
    return root / "ckpt", root / "art"


def _copy(pack, tmp_path, drop_manifest=True):
    global _copy_n
    _copy_n += 1
    dst = tmp_path / f"art{_copy_n}"
    shutil.copytree(pack[1], dst)
    if drop_manifest:
        (dst / "manifest.json").unlink()
    return dst


def _encode(rows):
    return encode_rows_np(rows, TINY)


# --- step 11: embedding bytes -----------------------------------------------------
def test_embedding_bytes_match(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_embedding_bytes(dst / "residents.safetensors", src,
                                        allow_buffered=True)
    assert report.ok and report.failures == []
    assert report.checked == 393_216  # 96 x 2048 x 2


def test_embedding_bytes_report_one_flipped_byte(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    with Checkpoint(dst / "residents.safetensors", allow_buffered=True) as res:
        offset = res.info(qwen4_artifact.EMBED_NAME).offset
    raw = bytearray((dst / "residents.safetensors").read_bytes())
    raw[offset + 1000] ^= 0xFF
    (dst / "residents.safetensors").write_bytes(bytes(raw))
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_embedding_bytes(dst / "residents.safetensors", src,
                                        allow_buffered=True)
        assert report.failures == ["embedding byte 1000 differs"]
        assert report.checked == 393_216
        narrow = verify_embedding_bytes(dst / "residents.safetensors", src,
                                        block_bytes=1000, allow_buffered=True)
    assert narrow.failures == ["embedding byte 1000 differs"]


def test_embedding_bytes_shape_mismatch(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    with Checkpoint(dst / "residents.safetensors", allow_buffered=True) as res:
        names = list(res.tensors())
        tensors = {n: res.read_array(n) for n in names}
    tensors[qwen4_artifact.EMBED_NAME] = tensors[qwen4_artifact.EMBED_NAME][:95]
    write_safetensors(dst / "residents.safetensors",
                      {n: tensors[n] for n in names})
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_embedding_bytes(dst / "residents.safetensors", src,
                                        allow_buffered=True)
    assert len(report.failures) == 1
    assert "(95, 2048)" in report.failures[0] and "(96, 2048)" in report.failures[0]


def test_embedding_import_without_torch():
    code = ("import sys; sys.modules['torch'] = None; "
            "import slotstream_spark.model.families.qwen4_verify")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# --- step 12: n-gram shard edges ---------------------------------------------------
def test_ngram_edges_consistent(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_ngram_shard_edges(dst / "ngram.bin", src, _encode, spec=TINY)
    assert report.ok and report.failures == [] and report.checked == 8


def _swap_shard_blocks(dst, a, b):
    rows, row_bytes = TINY.ngram_rows_per_shard, 104
    block = rows * row_bytes
    raw = bytearray((dst / "ngram.bin").read_bytes())
    ba, bb = bytes(raw[a * block:(a + 1) * block]), bytes(raw[b * block:(b + 1) * block])
    raw[a * block:(a + 1) * block] = bb
    raw[b * block:(b + 1) * block] = ba
    (dst / "ngram.bin").write_bytes(bytes(raw))


def test_ngram_edges_report_swapped_shards(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    _swap_shard_blocks(dst, 1, 2)
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_ngram_shard_edges(dst / "ngram.bin", src, _encode, spec=TINY)
    assert report.checked == 8 and len(report.failures) == 4
    shards = sorted({int(f.split()[1]) for f in report.failures})
    assert shards == [1, 2]


def test_ngram_edges_report_wrong_last_row(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    raw = bytearray((dst / "ngram.bin").read_bytes())
    pos = (3 * TINY.ngram_rows_per_shard + TINY.ngram_rows_per_shard - 1) * 104 + 7
    raw[pos] ^= 0xFF
    (dst / "ngram.bin").write_bytes(bytes(raw))
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_ngram_shard_edges(dst / "ngram.bin", src, _encode, spec=TINY)
    assert report.failures == ["shard 3 row 159 (id 639)"]


def test_ngram_edges_report_truncated_file(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    raw = (dst / "ngram.bin").read_bytes()
    (dst / "ngram.bin").write_bytes(raw[:-104])
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        report = verify_ngram_shard_edges(dst / "ngram.bin", src, _encode, spec=TINY)
    assert not report.ok and report.checked == 0 and len(report.failures) == 1


def test_ngram_edges_refuse_bad_encoder(pack, tmp_path):
    ckpt_dir, _ = pack
    dst = _copy(pack, tmp_path)
    with Checkpoint(ckpt_dir, allow_buffered=True) as src:
        with pytest.raises(ValueError):
            verify_ngram_shard_edges(dst / "ngram.bin", src,
                                     lambda rows: np.zeros((2, 100), dtype=np.uint8),
                                     spec=TINY)

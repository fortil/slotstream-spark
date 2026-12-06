"""Packer-side verification of a fresh Qwen4 pack, before any manifest exists.

The packer of point 2 runs these checks BEFORE it writes `manifest.json`, so they read raw
files and never need one; they return a `VerifyReport` and never raise on a mismatch - the
packer writes the manifest's `verify_failures` from the number of failures. Two conditions
raise instead of becoming report failures: a missing file raises `FileNotFoundError`, and an
open without O_DIRECT where the platform requires it raises `RuntimeError`.

`verify_ngram_shard_edges` takes the row encoder as an argument: pass the packer's own
quantizer wrapped with `qwen4_artifact.encode_ngram_rows`, run on the device it packed with,
so the edge check compares like with like (the fp32 division differs by one ulp between CPU
and GPU on rare values, see `model/families/quantize.py`).
"""
import os
from dataclasses import dataclass

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.mlx_ckpt import Checkpoint


@dataclass
class VerifyReport:
    """Outcome of one packer-side check: `failures` empty means the check passed."""

    what: str
    checked: int
    failures: list[str]

    @property
    def ok(self) -> bool:
        return not self.failures


def verify_embedding_bytes(residents_path, source, *, name=qwen4_artifact.EMBED_NAME,
                           block_bytes: int = 64 << 20,
                           allow_buffered=False) -> VerifyReport:
    """Raw bf16 embedding, byte for byte, against the checkpoint tensor of the same name.

    `source` is any object with `info(name)` and `read_bytes(name, start, length)` - for
    example a `Checkpoint` over the checkpoint directory. Each differing block contributes
    one failure, `embedding byte {offset} differs`, at the first differing offset of the
    block counted from the start of the tensor; `checked` counts the bytes compared.
    """
    residents = Checkpoint(residents_path, allow_buffered=allow_buffered)
    try:
        try:
            art_info = residents.info(name)
        except KeyError:
            return VerifyReport("embedding bytes", 0, [f"{name} missing from residents"])
        try:
            src_info = source.info(name)
        except KeyError:
            return VerifyReport("embedding bytes", 0, [f"{name} missing from source"])
        if art_info.dtype != "BF16" or src_info.dtype != "BF16":
            return VerifyReport("embedding bytes", 0,
                                [f"{name} dtype is residents {art_info.dtype} / source "
                                 f"{src_info.dtype}, want BF16 on both sides"])
        if tuple(art_info.shape) != tuple(src_info.shape):
            return VerifyReport("embedding bytes", 0,
                                [f"{name} shape differs: residents {tuple(art_info.shape)} "
                                 f"vs source {tuple(src_info.shape)}"])
        if art_info.nbytes != src_info.nbytes:
            return VerifyReport("embedding bytes", 0,
                                [f"{name} byte count differs: residents {art_info.nbytes} "
                                 f"vs source {src_info.nbytes}"])
        total = art_info.nbytes
        failures: list[str] = []
        checked = 0
        for off in range(0, total, block_bytes):
            length = min(block_bytes, total - off)
            a = residents.read_bytes(name, off, length)
            b = source.read_bytes(name, off, length)
            checked += length
            if a != b:
                first = next(i for i in range(length) if a[i] != b[i])
                failures.append(f"embedding byte {off + first} differs")
        return VerifyReport("embedding bytes", checked, failures)
    finally:
        residents.close()


def verify_ngram_shard_edges(ngram_path, source, encode_rows, spec=QWEN4) -> VerifyReport:
    """First and last row of every shard of `ngram.bin`, against the checkpoint shards.

    For shard s the check reads rows 0 and `rows_per_shard - 1` of the checkpoint tensor
    `ngram_shard_name(spec, s)`, encodes them with `encode_rows` (the packer's own quantizer
    wrapped with `qwen4_artifact.encode_ngram_rows`, run on the device it packed with), and
    compares the result with the rows at ids `s * rows_per_shard` and
    `s * rows_per_shard + rows_per_shard - 1`. One failure per differing row,
    `shard {s} row {r} (id {g})`; `checked` counts the rows compared (2 per shard). A file
    whose size is not `ngram_total_bytes(spec)` is one failure with `checked == 0`.
    """
    row_bytes = qwen4_artifact.ngram_row_bytes_of(spec)
    total = qwen4_artifact.ngram_total_bytes(spec)
    size = os.path.getsize(ngram_path)
    if size != total:
        return VerifyReport("n-gram shard edges", 0,
                            [f"ngram.bin is {size} B, expected {total} B"])
    rows_per_shard = spec.ngram_rows_per_shard
    values = spec.ngram_row_values
    failures: list[str] = []
    checked = 0
    fd = os.open(ngram_path, os.O_RDONLY)
    try:
        for shard in range(spec.ngram_parts):
            name = qwen4_artifact.ngram_shard_name(spec, shard)
            try:
                info = source.info(name)
            except KeyError:
                failures.append(f"shard {shard}: {name} missing from source")
                continue
            if info.dtype != "BF16" or tuple(info.shape) != (rows_per_shard, values):
                failures.append(f"shard {shard}: {name} is {info.dtype} "
                                f"{tuple(info.shape)}, want BF16 "
                                f"{(rows_per_shard, values)}")
                continue
            src = source.read_rows(name, [0, rows_per_shard - 1])
            want = encode_rows(src)
            if (not isinstance(want, np.ndarray) or want.dtype != np.uint8
                    or want.shape != (2, row_bytes)):
                raise ValueError(f"encode_rows must return uint8 [2, {row_bytes}], got "
                                 f"{getattr(want, 'shape', None)} "
                                 f"{getattr(want, 'dtype', None)}")
            for r, rid in ((0, shard * rows_per_shard),
                           (rows_per_shard - 1,
                            shard * rows_per_shard + rows_per_shard - 1)):
                buf = os.pread(fd, row_bytes, rid * row_bytes)
                if buf is None or len(buf) != row_bytes:
                    raise IOError(f"short read of n-gram row {rid}")
                checked += 1
                if buf != want[0 if r == 0 else 1].tobytes():
                    failures.append(f"shard {shard} row {r} (id {rid})")
    finally:
        os.close(fd)
    return VerifyReport("n-gram shard edges", checked, failures)

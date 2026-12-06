"""Qwen4 loader for the `qwen4-mixb-v1` artifact: expert pool + lazy residents, bounded RSS.

RSS discipline on the host: `experts.bin` is never read whole and never kept mapped - one
record list, chunk or layer per call moves through a transient buffer; residents go one
tensor or one byte range at a time through `mlx_ckpt.Checkpoint`; table rows are read by
pread, or the whole table at once for the resident policy. Everything is validated against
the manifest and the spec before the first read. Raw bf16 tensors, norms included, are
returned as stored (the consumer computes `1.0 + w` in fp32; the decision's section 3).
There is no router bias accessor: the Qwen4 router has none.

The byte rules live in `qwen4_artifact.py`; this reader and the packer of point 2 call the
same codecs, addressing and checks.
"""
import hashlib
import json
import os
from typing import NamedTuple

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.mlx_ckpt import Checkpoint


def _sha256_range(path, start: int | None, length: int | None, block_bytes: int) -> str:
    """Streaming sha256 of `[start, start + length)` of a file, in blocks of `block_bytes`;
    the whole file when both are None."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if start is not None:
            f.seek(start)
        remaining = length
        while remaining is None or remaining > 0:
            want = block_bytes if remaining is None else min(block_bytes, remaining)
            buf = f.read(want)
            if not buf:
                if remaining is None:
                    break
                raise IOError(f"short read of {path}")
            h.update(buf)
            if remaining is not None:
                remaining -= len(buf)
    return h.hexdigest()


class ResidentAffine(NamedTuple):
    """An 8-bit g64 resident projection: `AffineWeight(qw, qs, qb, bits, gs, rows, k)` order."""
    qwords: np.ndarray
    qscales: np.ndarray
    qbiases: np.ndarray
    bits: int
    group_size: int
    rows: int
    k: int


class Qwen4Loader:
    """Read-only view of <directory>/experts.bin + residents.safetensors + ngram.bin +
    manifest.json, fail-closed on open."""

    def __init__(self, directory, spec=QWEN4, *, chunk_bytes=qwen4_artifact.CHUNK_BYTES,
                 allow_buffered=False):
        self.dir = directory
        self.spec = spec
        self.chunk_bytes = chunk_bytes
        manifest_path = os.path.join(directory, qwen4_artifact.MANIFEST_FILE)
        with open(manifest_path) as f:
            self.manifest = json.load(f)
        qwen4_artifact.check_manifest(self.manifest, spec, chunk_bytes)
        experts_path = os.path.join(directory, qwen4_artifact.EXPERTS_FILE)
        ngram_path = os.path.join(directory, qwen4_artifact.NGRAM_FILE)
        self._experts_path = experts_path
        self._ngram_path = ngram_path
        for path, total in ((experts_path, self.manifest["experts"]["total_bytes"]),
                            (ngram_path, self.manifest["ngram"]["total_bytes"])):
            size = os.path.getsize(path)
            if size != total:
                raise ValueError(f"{path} is {size} B, expected {total} B")
        self._residents = Checkpoint(os.path.join(directory, qwen4_artifact.RESIDENTS_FILE),
                                     allow_buffered=allow_buffered)
        try:
            header = {name: (info.dtype, tuple(info.shape))
                      for name, info in self._residents.tensors().items()}
            qwen4_artifact.check_residents_header(header, spec)
            self._hash_buffers = {
                "layer_multipliers": self._residents.read_array(
                    self._buffer_name("layer_multipliers")),
                "ngram_heads_offsets": self._residents.read_array(
                    self._buffer_name("ngram_heads_offsets")),
                "ngram_heads_vocab_sizes": self._residents.read_array(
                    self._buffer_name("ngram_heads_vocab_sizes")),
            }
            for key, want in (("layer_multipliers", spec.ngram_multipliers),
                              ("ngram_heads_vocab_sizes", spec.ngram_head_sizes),
                              ("ngram_heads_offsets", spec.ngram_head_offsets)):
                got = self._hash_buffers[key]
                if got.dtype != np.int64 or got.shape != (len(want),) \
                        or not np.array_equal(got, np.array(want, dtype=np.int64)):
                    raise ValueError(f"residents buffer {key} {got.tolist()} does not match "
                                     f"the spec {list(want)}")
        except BaseException:
            self._residents.close()
            raise
        self.record_bytes = spec.expert_record.bytes_total
        self.record_words = self.record_bytes // 4
        self.num_records = qwen4_artifact.num_records(spec)
        geo = qwen4_artifact.chunk_geometry(spec, chunk_bytes)
        self.records_per_chunk = geo["records_per_chunk"]
        self.num_chunks = geo["chunks"]
        self.row_bytes = qwen4_artifact.ngram_row_bytes_of(spec)

    def _buffer_name(self, suffix: str) -> str:
        return (f"{qwen4_artifact.PREFIX}layers.{self.spec.ple_layer}"
                f".ple.ple_embedding.{suffix}")

    # --- experts -----------------------------------------------------------------
    def record_id(self, layer: int, expert: int) -> int:
        return qwen4_artifact.record_id(self.spec, layer, expert)

    def chunk_of(self, rid: int) -> tuple[int, int]:
        return qwen4_artifact.chunk_of(self.spec, rid, self.chunk_bytes)

    def chunk_records(self, chunk: int) -> range:
        return qwen4_artifact.chunk_records(self.spec, chunk, self.chunk_bytes)

    def read_records(self, record_ids) -> np.ndarray:
        """int32 [n, record_words]: one transient `np.fromfile` per record id, in order."""
        ids = [int(r) for r in record_ids]
        rows = []
        for rid in ids:
            qwen4_artifact.record_offset(self.spec, rid)  # ValueError out of range
            data = np.fromfile(self._experts_path, dtype=np.uint8,
                               count=self.record_bytes, offset=rid * self.record_bytes)
            if data.size != self.record_bytes:
                raise IOError(f"short read of record {rid}")
            rows.append(data)
        if not rows:
            return np.zeros((0, self.record_words), dtype=np.int32)
        return np.stack(rows).view(np.int32).reshape(len(rows), self.record_words)

    def read_chunk(self, chunk: int) -> np.ndarray:
        """int32 [records_per_chunk (or fewer in the last one), record_words], one read."""
        rids = self.chunk_records(chunk)
        n = len(rids)
        if n == 0:
            return np.zeros((0, self.record_words), dtype=np.int32)
        data = np.fromfile(self._experts_path, dtype=np.uint8, count=n * self.record_bytes,
                           offset=rids[0] * self.record_bytes)
        if data.size != n * self.record_bytes:
            raise IOError(f"short read of chunk {chunk}")
        return data.view(np.int32).reshape(n, self.record_words)

    def read_layer(self, layer: int) -> np.ndarray:
        """int32 [num_experts, record_words]: one contiguous read at `record_id(layer, 0)`."""
        start = self.record_id(layer, 0)
        n = self.spec.num_experts
        data = np.fromfile(self._experts_path, dtype=np.uint8, count=n * self.record_bytes,
                           offset=start * self.record_bytes)
        if data.size != n * self.record_bytes:
            raise IOError(f"short read of layer {layer}")
        return data.view(np.int32).reshape(n, self.record_words)

    # --- residents ----------------------------------------------------------------
    def resident_names(self) -> dict[str, str]:
        """Checkpoint name -> kind for every resident of the spec."""
        return {name: kind for name, (kind, _) in
                qwen4_artifact.resident_layout(self.spec).items()}

    def resident_affine(self, name: str) -> ResidentAffine:
        """8-bit g64 resident projection; `name` is the checkpoint name ending in .weight."""
        layout = qwen4_artifact.resident_layout(self.spec)
        if name not in layout:
            raise ValueError(f"unknown resident {name!r}")
        kind, shape = layout[name]
        if kind != "affine":
            raise ValueError(f"{name} is a {kind} resident, not affine")
        rows, k = shape
        base = qwen4_artifact.affine_base(name)
        return ResidentAffine(
            self._residents.read_array(f"{base}.qwords"),
            self._residents.read_array(f"{base}.qscales"),
            self._residents.read_array(f"{base}.qbiases"),
            self.spec.residents_bits, self.spec.group_size, rows, k)

    def resident_bf16(self, name: str) -> np.ndarray:
        """Raw stored bf16 bits in the checkpoint shape; norms come back UNFOLDED, as stored
        (the consumer computes `1.0 + w` in fp32). Reading the embedding whole through this
        accessor is legal but the expensive path: use `embedding_rows` or `tensor_bytes`."""
        layout = qwen4_artifact.resident_layout(self.spec)
        if name not in layout:
            raise ValueError(f"unknown resident {name!r}")
        kind, _ = layout[name]
        if kind != "raw_bf16":
            raise ValueError(f"{name} is a {kind} resident, not raw bf16")
        return self._residents.read_array(name)

    def embedding_rows(self, token_ids) -> np.ndarray:
        """uint16 [n, hidden_size] bf16 bits of the given tokens, in the order given."""
        ids = [int(t) for t in token_ids]
        for t in ids:
            if not 0 <= t < self.spec.vocab_size:
                raise ValueError(f"token {t} outside [0, {self.spec.vocab_size})")
        return self._residents.read_rows(qwen4_artifact.EMBED_NAME, ids)

    def hash_buffers(self) -> dict[str, np.ndarray]:
        """Copies of the three int64 buffers, keyed by their name suffix."""
        return {k: v.copy() for k, v in self._hash_buffers.items()}

    def tensor_bytes(self, key: str, start: int = 0, length: int | None = None) -> bytes:
        """Byte range of one residents tensor, for block uploads of the large raw tensors."""
        try:
            return self._residents.read_bytes(key, start, length)
        except KeyError as e:
            raise ValueError(f"unknown residents key {key!r}") from e

    # --- n-gram table ----------------------------------------------------------------
    def ngram_shard_of(self, row_id: int) -> tuple[int, int]:
        return qwen4_artifact.ngram_shard_of(self.spec, row_id)

    def ngram_rows(self, row_ids) -> np.ndarray:
        """uint8 [n, row_bytes]: one os.pread per row id, on a descriptor opened once per
        call. Id order is shard order (`ngram_shard_of`)."""
        ids = [int(r) for r in row_ids]
        for rid in ids:
            qwen4_artifact.ngram_row_offset(self.spec, rid)  # ValueError out of range
        out = np.zeros((len(ids), self.row_bytes), dtype=np.uint8)
        if not ids:
            return out
        fd = os.open(self._ngram_path, os.O_RDONLY)
        try:
            for i, rid in enumerate(ids):
                offset = rid * self.row_bytes
                buf = os.pread(fd, self.row_bytes, offset)
                if buf is None or len(buf) != self.row_bytes:
                    raise IOError(f"short read of n-gram row {rid}")
                out[i] = np.frombuffer(buf, dtype=np.uint8)
        finally:
            os.close(fd)
        return out

    def load_ngram_table(self) -> np.ndarray:
        """uint8 [ngram_rows, row_bytes] in one `np.fromfile`: the resident policy
        (16,640,372,736 B on the real artifact)."""
        total = qwen4_artifact.ngram_total_bytes(self.spec)
        data = np.fromfile(self._ngram_path, dtype=np.uint8, count=total)
        if data.size != total:
            raise IOError(f"short read of the n-gram table: {data.size} of {total} B")
        return data.reshape(self.spec.ngram_rows, self.row_bytes)

    # --- hashes ----------------------------------------------------------------------
    def verify_hashes(self, block_bytes: int = 64 << 20) -> list[str]:
        """Recompute, streaming in blocks of `block_bytes`, the sha256 of each pool layer's
        byte range of `experts.bin`, of the whole residents file and of each shard's byte
        range of `ngram.bin`, and compare them with the manifest's packer fields. One message
        per mismatch - `experts layer {l}`, `residents` or `ngram shard {s}` - or `[]`."""
        failures: list[str] = []
        layer_bytes = self.num_records * self.record_bytes // len(self.spec.pool_layer_map)
        for layer, want in enumerate(self.manifest["experts"]["layer_sha256"]):
            got = _sha256_range(self._experts_path, layer * layer_bytes, layer_bytes,
                                block_bytes)
            if got != want:
                failures.append(f"experts layer {layer}")
        residents_path = os.path.join(self.dir, qwen4_artifact.RESIDENTS_FILE)
        if _sha256_range(residents_path, None, None, block_bytes) \
                != self.manifest["residents"]["sha256"]:
            failures.append("residents")
        shard_bytes = self.spec.ngram_rows_per_shard * self.row_bytes
        for shard, want in enumerate(self.manifest["ngram"]["shard_sha256"]):
            got = _sha256_range(self._ngram_path, shard * shard_bytes, shard_bytes,
                                block_bytes)
            if got != want:
                failures.append(f"ngram shard {shard}")
        return failures

    def close(self) -> None:
        if getattr(self, "_residents", None) is not None:
            self._residents.close()
            self._residents = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

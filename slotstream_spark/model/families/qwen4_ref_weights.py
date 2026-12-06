# SPDX-License-Identifier: Apache-2.0
# Derived from the Apache-2.0 Qwen4 modeling of transformers v5.26.0 vendored in
# third_party/transformers-5.26.0-qwen4_moe/ (The Qwen Team and The HuggingFace Inc. team);
# original repo code otherwise.
"""The weights adapter (contract C-A): every value the reference engine reads, through the loader.

`Qwen4RefWeights` is the ONLY consumer of `Qwen4Loader` on the reference side: float64 values
dequantized through `qwen4_ref_ops` from the codes and bf16 bits point 1 unpacks, expert
records read one at a time through the loader with a small LRU, and the ordinary norms folded
exactly once in float32 (`1.0 + w.float()`) while the gated GDN norm is refused to `norm()`
because it multiplies by `w` as stored. It owns no byte rule: the bit layout, addressing and
hashes stay in `qwen4_artifact` and the loader. `cache_residents=False` keeps the RSS bounded
by dequantizing each resident on every call; a Mac test or a small host run can turn it on.
"""
from collections import OrderedDict

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader

GATED_NORM_SUFFIX = "linear_attn.norm.weight"


class Qwen4RefWeights:
    """Float64 view of one artifact: residents, experts, table rows, buffers."""

    def __init__(self, loader: Qwen4Loader, *, cache_residents: bool = False,
                 expert_cache_records: int = 8, row_block: int = 4096):
        self.loader = loader
        self._cache_residents = bool(cache_residents)
        self._affine_cache: dict[str, np.ndarray] = {}
        self._expert_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._expert_cache_records = int(expert_cache_records)
        self._row_block = int(row_block)

    @classmethod
    def open(cls, directory, spec=QWEN4, *, chunk_bytes=qwen4_artifact.CHUNK_BYTES,
             allow_buffered: bool = False, verify_hashes: bool = True,
             cache_residents: bool = False, expert_cache_records: int = 8,
             row_block: int = 4096) -> "Qwen4RefWeights":
        """Open the loader, verify the manifest hashes when asked, and wrap it. Any error
        closes the loader before propagating; the loader's own exceptions are never caught."""
        loader = Qwen4Loader(directory, spec, chunk_bytes=chunk_bytes,
                             allow_buffered=allow_buffered)
        try:
            failures = loader.verify_hashes() if verify_hashes else []
            if failures:
                raise ValueError("artifact hashes differ: " + "; ".join(failures))
        except BaseException:
            loader.close()
            raise
        return cls(loader, cache_residents=cache_residents,
                   expert_cache_records=expert_cache_records, row_block=row_block)

    @property
    def spec(self):
        return self.loader.spec

    def name(self, layer, suffix: str) -> str:
        """The checkpoint name of a resident: layer-prefixed, `PREFIX + suffix` at the top
        level (layer None), or the bare head name."""
        if suffix == "lm_head.weight":
            return "lm_head.weight"
        if layer is None:
            return qwen4_artifact.PREFIX + suffix
        return qwen4_artifact.PREFIX + f"layers.{layer}." + suffix

    def affine(self, name: str) -> np.ndarray:
        """float64 [rows, k] of an affine resident; cached only when `cache_residents`."""
        if self._cache_residents and name in self._affine_cache:
            return self._affine_cache[name]
        ra = self.loader.resident_affine(name)
        values = ops.affine_values(qwen4_artifact.unpack_codes(ra.qwords, ra.bits),
                                   ra.qscales, ra.qbiases, ra.group_size)
        if self._cache_residents:
            self._affine_cache[name] = values
        return values

    def matvec(self, name: str, x: np.ndarray) -> np.ndarray:
        """x [T, k] @ W.T -> [T, rows], dequantizing `row_block` rows at a time when the
        resident is not cached."""
        x = np.asarray(x, dtype=np.float64)
        if self._cache_residents:
            return x @ self.affine(name).T
        ra = self.loader.resident_affine(name)
        out = np.empty((x.shape[0], ra.rows), dtype=np.float64)
        for start in range(0, ra.rows, self._row_block):
            stop = min(start + self._row_block, ra.rows)
            block = ops.affine_values(
                qwen4_artifact.unpack_codes(ra.qwords[start:stop], ra.bits),
                ra.qscales[start:stop], ra.qbiases[start:stop], ra.group_size)
            out[:, start:stop] = x @ block.T
        return out

    def raw(self, name: str) -> np.ndarray:
        """float64 of a raw bf16 resident, as stored (norms UNFOLDED)."""
        return ops.bf16_values(self.loader.resident_bf16(name))

    def norm(self, name: str) -> np.ndarray:
        """The ordinary norm folded once in float32 (`ops.fold_norm`). The gated GDN norm is
        refused: it multiplies by `w` as stored, use `raw()`."""
        if name.endswith(GATED_NORM_SUFFIX):
            raise ValueError("the gated GDN norm multiplies by w as stored: use raw()")
        return ops.fold_norm(self.loader.resident_bf16(name))

    def embedding(self, token_ids) -> np.ndarray:
        """float64 [n, hidden] embedding rows of the given token ids."""
        return ops.bf16_values(self.loader.embedding_rows(token_ids))

    def expert(self, layer: int, e: int) -> dict:
        """float64 gate/up/down of one expert record, through the loader one record at a
        time, with an LRU of `expert_cache_records` entries."""
        key = (int(layer), int(e))
        if key in self._expert_cache:
            self._expert_cache.move_to_end(key)
            return self._expert_cache[key]
        words = self.loader.read_records([self.loader.record_id(layer, e)])[0]
        parts = qwen4_artifact.decode_record(self.spec, words)
        out = {}
        for proj, (q, s, b) in parts.items():
            out[proj] = ops.affine_values(q, s, b, self.spec.group_size)
        self._expert_cache[key] = out
        while len(self._expert_cache) > self._expert_cache_records:
            self._expert_cache.popitem(last=False)
        return out

    def ngram_rows(self, row_ids) -> np.ndarray:
        """float64 [n, row_values] table rows of the given row ids, through the loader's
        row reads and point 1's row decoder."""
        q, s, b = qwen4_artifact.decode_ngram_rows(self.spec, self.loader.ngram_rows(row_ids))
        return ops.affine_values(q, s, b, self.spec.group_size)

    def hash_buffers(self) -> dict:
        """The three int64 n-gram hash buffers of the loader."""
        return self.loader.hash_buffers()

    def close(self) -> None:
        loader = getattr(self, "loader", None)
        if loader is not None:
            loader.close()
            self.loader = None

    def __enter__(self) -> "Qwen4RefWeights":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

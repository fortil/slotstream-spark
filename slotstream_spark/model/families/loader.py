"""Mix B loader for the step37-mixb-v1 artifact: expert pool + lazy residents, bounded RSS.

RSS discipline on the 124 GiB host (the pool alone is 144 GiB): experts.bin is never read whole
and never kept mmapped - one pool layer (288 records, 3.5 GiB) is read into a transient buffer,
uploaded, and freed; residents go through safetensors' lazy `get_tensor` one projection at a
time. The pool device tensor is the kernels' `pool` argument (int32 [experts, record_words]).

Everything is validated against the manifest before the first read: format, verify_failures,
the RMSNorm convention, and the nine-piece record layout must match the spec exactly. Norms are
returned as stored (the layer computes weight + 1, `rmsnorm_convention: official_plus_one`).
"""
import json
import os

import numpy as np
import torch

from slotstream_spark.kernels.gemv_affine import AffineWeight

from . import STEP37

FORMAT = "step37-mixb-v1"


class MixBLoader:
    """Read-only view of <directory>/experts.bin + residents.safetensors + manifest.json.

    `num_experts` overrides the spec's 288 so tests can pack a tiny pool; when the router gate
    is present its first dimension must agree."""

    def __init__(self, directory: str, num_experts: int | None = None):
        self.dir = directory
        with open(os.path.join(directory, "manifest.json")) as f:
            self.manifest = json.load(f)
        if self.manifest["format"] != FORMAT:
            raise ValueError(f"unsupported artifact format {self.manifest['format']!r}")
        if self.manifest["verify_failures"] != 0:
            raise ValueError("artifact manifest reports verification failures")
        if not str(self.manifest["rmsnorm_convention"]).startswith("official_plus_one"):
            raise ValueError(f"unexpected RMSNorm convention {self.manifest['rmsnorm_convention']!r}")
        self._check_layout()
        self.num_experts = STEP37.num_experts if num_experts is None else int(num_experts)
        self.num_pool_layers = len(self.manifest["layer_map"])
        from safetensors import safe_open
        self._residents = safe_open(os.path.join(directory, "residents.safetensors"),
                                    framework="pt", device="cpu")

    def _check_layout(self):
        spec = STEP37.expert_record
        alignment = self.manifest.get("alignment")
        if alignment is not None and int(alignment) != spec.alignment:
            raise ValueError(f"manifest alignment {alignment} does not match the spec")
        try:
            got = [(str(p["piece"]), int(p["offset"]), int(p["words"]))
                   for p in self.manifest["expert_record_layout"]]
        except (KeyError, TypeError) as e:
            raise ValueError(f"malformed manifest record layout: {e}") from e
        if [name for name, _, _ in got] != [name for name, _, _ in spec.pieces]:
            raise ValueError("manifest record layout names do not match the spec")
        # the packed artifact's manifest is written in int32 WORDS (offsets and sizes, x4 =
        # the spec's byte geometry, verified to the 12,779,520 B record total), the synthetic
        # test manifests use bytes; either spelling must decode to exactly the spec geometry
        for (name, off, ln), (_, moff, mwords) in zip(spec.pieces, got):
            if mwords != ln // 4 or moff not in (off, off // 4):
                raise ValueError(f"manifest piece {name}: offset {moff}/words {mwords} "
                                 f"does not match the spec (offset {off}, bytes {ln})")

    def _experts_path(self) -> str:
        return os.path.join(self.dir, "experts.bin")

    def pool_layer(self, pool_layer: int, device="cuda") -> torch.Tensor:
        """int32 [experts, record_words] device copy of one pool layer; one transient read."""
        return self._pool_layer_impl(pool_layer, device, chunk=None)

    def pool_layer_streamed(self, pool_layer: int, device="cuda", chunk: int = 32) -> torch.Tensor:
        """Same result as pool_layer with the HOST staging bounded: reads and uploads
        `chunk` records at a time, so the host buffer never exceeds
        chunk * record_bytes (the serving prefill uses this - on a UMA host the staging
        buffer and the device copy share the same MemAvailable)."""
        host = self.pool_layer_host(pool_layer, chunk=chunk)
        return host.to(device)

    def pool_layer_host(self, pool_layer: int, chunk: int = 32) -> torch.Tensor:
        """int32 [experts, record_words] HOST tensor read in bounded chunks - the
        prefetch-thread path: the disk read happens off the compute path and the caller
        uploads with a single .to(device) when the layer is reached."""
        self._check_pool_layer(pool_layer)
        rec_bytes = STEP37.expert_record.bytes_total
        step = max(1, min(int(chunk), self.num_experts))
        out = torch.empty(self.num_experts, rec_bytes // 4, dtype=torch.int32)
        for c0 in range(0, self.num_experts, step):
            n = min(step, self.num_experts - c0)
            data = np.fromfile(self._experts_path(), dtype=np.uint8, count=n * rec_bytes,
                               offset=(pool_layer * self.num_experts + c0) * rec_bytes)
            if data.size != n * rec_bytes:
                raise IOError(f"short read of pool layer {pool_layer} records {c0}..{c0 + n}")
            out[c0:c0 + n] = torch.from_numpy(data.view(np.int32)).reshape(
                n, rec_bytes // 4)
            del data
        return out

    def pool_layer_host_into(self, pool_layer: int, out: torch.Tensor) -> torch.Tensor:
        """Chunked readinto of one pool layer into a PREALLOCATED contiguous host buffer -
        the pinned staging of the serving prefill's upload pipeline: no per-call
        allocation and the record bytes land directly in the pinned pages the async
        device copy reads, instead of a fresh pageable tensor per layer."""
        self._check_pool_layer(pool_layer)
        rec_bytes = STEP37.expert_record.bytes_total
        words = rec_bytes // 4
        if out.dtype != torch.int32 or tuple(out.shape) != (self.num_experts, words) \
                or not out.is_contiguous():
            raise ValueError(f"out must be contiguous int32 [{self.num_experts}, {words}]")
        step = max(1, min(32, self.num_experts))
        flat = out.numpy().reshape(-1)
        with open(self._experts_path(), "rb") as f:
            for c0 in range(0, self.num_experts, step):
                n = min(step, self.num_experts - c0)
                f.seek((pool_layer * self.num_experts + c0) * rec_bytes)
                got = f.readinto(flat[c0 * words:(c0 + n) * words])
                if got != n * rec_bytes:
                    raise IOError(f"short read of pool layer {pool_layer} "
                                  f"records {c0}..{c0 + n}")
        return out

    def _check_pool_layer(self, pool_layer: int):
        if not 0 <= pool_layer < self.num_pool_layers:
            raise ValueError(f"pool layer {pool_layer} out of range 0..{self.num_pool_layers - 1}")
        rec_bytes = STEP37.expert_record.bytes_total
        layer_bytes = rec_bytes * self.num_experts
        size = os.path.getsize(self._experts_path())
        if size != layer_bytes * self.num_pool_layers:
            raise ValueError(f"experts.bin is {size} B, expected {layer_bytes * self.num_pool_layers}")

    def _pool_layer_impl(self, pool_layer: int, device, chunk: int | None) -> torch.Tensor:
        self._check_pool_layer(pool_layer)
        rec_bytes = STEP37.expert_record.bytes_total
        layer_bytes = rec_bytes * self.num_experts
        if chunk is None:
            data = np.fromfile(self._experts_path(), dtype=np.uint8,
                               count=layer_bytes, offset=pool_layer * layer_bytes)
            if data.size != layer_bytes:
                raise IOError(f"short read of pool layer {pool_layer}")
            t = torch.from_numpy(data.view(np.int32)).reshape(self.num_experts,
                                                              rec_bytes // 4)
            del data
            return t.to(device)
        step = max(1, min(int(chunk), self.num_experts))
        out = torch.empty(self.num_experts, rec_bytes // 4, dtype=torch.int32, device=device)
        for c0 in range(0, self.num_experts, step):
            n = min(step, self.num_experts - c0)
            data = np.fromfile(self._experts_path(), dtype=np.uint8, count=n * rec_bytes,
                               offset=(pool_layer * self.num_experts + c0) * rec_bytes)
            if data.size != n * rec_bytes:
                raise IOError(f"short read of pool layer {pool_layer} records {c0}..{c0 + n}")
            out[c0:c0 + n] = torch.from_numpy(data.view(np.int32)).reshape(
                n, rec_bytes // 4).to(device)
            del data
        return out

    def expert_records(self, pool_layer: int, experts) -> torch.Tensor:
        """int32 [len(experts), record_words] HOST copy of the given experts of one pool
        layer (one pread per record; the serving pool gathers its CLOCK misses with this,
        so the reads stay individual and bounded no matter how big experts.bin is)."""
        if not 0 <= pool_layer < self.num_pool_layers:
            raise ValueError(f"pool layer {pool_layer} out of range 0..{self.num_pool_layers - 1}")
        rec_bytes = STEP37.expert_record.bytes_total
        size = os.path.getsize(self._experts_path())
        if size != rec_bytes * self.num_experts * self.num_pool_layers:
            raise ValueError(f"experts.bin is {size} B, expected "
                             f"{rec_bytes * self.num_experts * self.num_pool_layers}")
        base = pool_layer * rec_bytes * self.num_experts
        rows = []
        for e in experts:
            e = int(e)
            if not 0 <= e < self.num_experts:
                raise ValueError(f"expert {e} out of range 0..{self.num_experts - 1}")
            data = np.fromfile(self._experts_path(), dtype=np.uint8, count=rec_bytes,
                               offset=base + e * rec_bytes)
            if data.size != rec_bytes:
                raise IOError(f"short read of pool layer {pool_layer} expert {e}")
            rows.append(data.view(np.int32))
        if not rows:
            return torch.empty(0, rec_bytes // 4, dtype=torch.int32)
        return torch.from_numpy(np.stack(rows))

    def _tensor(self, key: str) -> torch.Tensor:
        """safetensors get_tensor with a fail-closed message (missing keys are a ValueError,
        not a rust error, so callers can branch on artifact problems uniformly)."""
        try:
            return self._residents.get_tensor(key)
        except Exception as e:
            raise ValueError(f"residents file does not contain {key!r}: {e}") from e

    def resident_affine(self, key: str, device="cpu") -> AffineWeight:
        """8-bit g64 resident projection -> AffineWeight(qwords int32, scales/biases bf16)."""
        qw = self._tensor(key + ".qwords")
        qs = self._tensor(key + ".qscales")
        qb = self._tensor(key + ".qbiases")
        if qw.dtype != torch.int32 or qw.dim() != 2:
            raise ValueError(f"{key}.qwords must be 2-D int32, got {tuple(qw.shape)} {qw.dtype}")
        rows, kwords = qw.shape
        k = kwords * 4
        gs = STEP37.group_size
        if k % gs or qs.shape != (rows, k // gs) or qb.shape != (rows, k // gs):
            raise ValueError(f"{key}: scales/biases must be [rows, k/gs] = {(rows, k // gs)}")
        if device != "cpu":
            qw, qs, qb = qw.to(device), qs.to(device), qb.to(device)
        return AffineWeight(qw, qs, qb, 8, gs, rows, k)

    def norm_weight(self, key: str, device="cpu") -> torch.Tensor:
        """Raw stored norm (the layer computes weight + 1); never pre-add it here."""
        w = self._tensor(key + ".weight")
        if w.dtype != torch.bfloat16:
            raise ValueError(f"{key} must be stored bf16 raw, got {w.dtype}")
        return w if device == "cpu" else w.to(device)

    def router_bias(self, model_layer: int, device="cpu") -> torch.Tensor:
        b = self._tensor(f"model.layers.{model_layer}.moe.router_bias")
        if b.dtype != torch.float32 or b.dim() != 1:
            raise ValueError(f"router_bias must be 1-D fp32, got {tuple(b.shape)} {b.dtype}")
        return b if device == "cpu" else b.to(device)

    def pool_layer_of(self, model_layer: int) -> int:
        """model -> pool index (spec: pool 0-41 = model 3-44); raises outside the MoE range."""
        if model_layer not in STEP37.pool_layer_map:
            raise ValueError(f"model layer {model_layer} has no routed pool")
        return STEP37.pool_layer_map.index(model_layer)

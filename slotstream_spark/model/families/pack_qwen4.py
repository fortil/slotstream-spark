"""Qwen4 packer: bf16 checkpoint -> experts.bin, residents.safetensors and ngram.bin.

Packs the Qwen4-35B-A3B checkpoint into the `qwen4-mixb-v1` artifact (record
`familias-qwen4-spec.md`, sections 6, 7 and 12): one 6-bit g64 expert record per (layer,
expert), the 8-bit g64 residents and raw bf16 tensors in one safetensors file, and the
6-bit g64 n-gram table rows in shard-id order. numpy only; torch is imported lazily inside
`torch_quantizer`, so the module imports (and its tests run) on the Mac and in CI without
torch. The byte layouts are never derived here: the codecs are point 1's
(`slotstream_spark.model.families.qwen4_artifact`), called through thin wrappers.

`pack()` writes the three files, checks them, renames them and writes `pack.json`, never
`manifest.json`; `verify` (pack_qwen4_verify) runs later in a fresh read-only process and is
the only writer of `manifest.json`. No real artifact has been produced with this module yet:
the first pack runs in the first host window.
"""
import csv
import dataclasses
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families import qwen4_verify
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.mlx_ckpt import Checkpoint
from slotstream_spark.model.spec import ExpertRecordLayout

LAYOUT_VERSION = 1
# Record `familias-qwen4-spec.md` sections 6 and 7: the residents split (415 affine tensors at
# 8-bit g64, 476 bf16 tensors, 3 int64 hash buffers), the experts (10,240 records of 2,555,904 B
# in 25 pool chunks of 1 GiB) and the table (128 shards) are pinned against the vendored table.
QWEN4_AFFINE_TENSORS = 415
QWEN4_RAW_BF16_TENSORS = 476
QWEN4_BUFFER_TENSORS = 3
QWEN4_POOL_CHUNKS = 25
SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")
EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
BUFFER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.(layer_multipliers"
                       r"|ngram_heads_offsets|ngram_heads_vocab_sizes)$")
DTYPE_BYTES = {"BF16": 2, "I32": 4, "I64": 8, "U8": 1}


class PackError(Exception):
    """Base of the packer errors; `exit_code` is the CLI exit code (deploy/guard.sh style)."""

    exit_code = 1


class PackIntegrityError(PackError):
    """Verification mismatch or integrity failure: no manifest is written."""

    exit_code = 1


class PackInputError(PackError):
    """Usage or input error: a bad argument, table, sums file or checkpoint."""

    exit_code = 2


class PackRefused(PackError):
    """Refused by the memory guard or the oom_score_adj check."""

    exit_code = 75


class PackCut(PackError):
    """Cut by the memory guard while a unit was in flight; the progress file stays valid."""

    exit_code = 76


# --- geometry ------------------------------------------------------------------
@dataclass(frozen=True)
class PackGeometry:
    """The checkpoint and policy numbers one pack run is bound to.

    `record` is the expert record layout the artifact uses (point 1's), `buffer_values` the
    expected (name suffix, int64 values) of the three n-gram hash buffers, and the `expect_*`
    fields the tensor counts and pool chunks pinned by the decision record. `digest()` is the
    identity a resume and a later verify must reproduce exactly.
    """

    layers: int
    experts: int
    moe_intermediate: int
    hidden: int
    group_size: int
    experts_bits: int
    residents_bits: int
    ngram_bits: int
    ngram_parts: int
    ngram_rows_per_shard: int
    ngram_row_values: int
    chunk_bytes: int
    record: ExpertRecordLayout
    buffer_values: tuple[tuple[str, tuple[int, ...]], ...]
    expect_affine: int
    expect_raw_bf16: int
    expect_buffers: int
    expect_chunks: int
    expect_resident_bytes: int | None

    @classmethod
    def qwen4(cls) -> "PackGeometry":
        return cls(
            layers=QWEN4.num_layers,
            experts=QWEN4.num_experts,
            moe_intermediate=QWEN4.moe_intermediate,
            hidden=QWEN4.hidden_size,
            group_size=QWEN4.group_size,
            experts_bits=QWEN4.experts_bits,
            residents_bits=QWEN4.residents_bits,
            ngram_bits=QWEN4.ngram_bits,
            ngram_parts=QWEN4.ngram_parts,
            ngram_rows_per_shard=QWEN4.ngram_rows_per_shard,
            ngram_row_values=QWEN4.ngram_row_values,
            chunk_bytes=qwen4._CHUNK_BYTES,
            record=QWEN4.expert_record,
            buffer_values=(("layer_multipliers", QWEN4.ngram_multipliers),
                           ("ngram_heads_vocab_sizes", QWEN4.ngram_head_sizes),
                           ("ngram_heads_offsets", QWEN4.ngram_head_offsets)),
            expect_affine=QWEN4_AFFINE_TENSORS,
            expect_raw_bf16=QWEN4_RAW_BF16_TENSORS,
            expect_buffers=QWEN4_BUFFER_TENSORS,
            expect_chunks=QWEN4_POOL_CHUNKS,
            expect_resident_bytes=qwen4.resident_bytes(),
        )

    def digest(self) -> str:
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


def read_tensor_table(csv_path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The vendored tensor table -> {name: (dtype, shape)}; shapes are written `AxB`.

    The CSV has eleven columns (name, shard, dtype, shape, numel, bytes, data_begin, data_end,
    file_offset, category, layer); the header is parsed and every value read by column name, so
    a fixture CSV with the same header works.
    """
    table: dict[str, tuple[str, tuple[int, ...]]] = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            shape = tuple(int(x) for x in row["shape"].split("x"))
            table[row["name"]] = (row["dtype"], shape)
    return table


def table_of(ck) -> dict[str, tuple[str, tuple[int, ...]]]:
    """The same mapping from an open `mlx_ckpt.Checkpoint`."""
    return {name: (info.dtype, tuple(info.shape)) for name, info in ck.tensors().items()}


# --- inventory -----------------------------------------------------------------
@dataclass
class Inventory:
    """Classification of every checkpoint tensor by `qwen4.storage_class`.

    `ngram_shards` holds the shard names in index order (never the CSV's name order), and
    `experts` maps a layer to its (gate_up_proj, down_proj) checkpoint names.
    """

    affine: list[str]
    raw_bf16: list[str]
    buffers: list[str]
    ngram_shards: list[str]
    experts: dict[int, tuple[str, str]]
    excluded: list[str]

    def counts(self) -> dict:
        return {"affine": len(self.affine), "raw_bf16": len(self.raw_bf16),
                "buffers": len(self.buffers), "ngram_shards": len(self.ngram_shards),
                "expert_tensors": sum(len(v) for v in self.experts.values()),
                "excluded": len(self.excluded)}


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def inventory(table, geom: PackGeometry) -> Inventory:
    """Classify the table and fail closed on anything the pack cannot consume."""
    inv = Inventory(affine=[], raw_bf16=[], buffers=[], ngram_shards=[], experts={}, excluded=[])
    want_buffers = {suffix for suffix, _ in geom.buffer_values}
    seen_buffers: dict[str, str] = {}
    for name, (dtype, shape) in sorted(table.items()):
        klass = qwen4.storage_class(name)
        if klass == "excluded":
            inv.excluded.append(name)
        elif klass == "routed_experts":
            m = EXPERT_RE.match(name)
            if not m:
                raise PackInputError(f"{name}: not a routed expert tensor of the text model")
            layer, proj = int(m.group(1)), m.group(2)
            pair = inv.experts.setdefault(layer, [None, None])
            pair[0 if proj == "gate_up_proj" else 1] = name
        elif klass == "ngram_table":
            m = SHARD_RE.search(name)
            if not m:
                raise PackInputError(f"{name}: not an n-gram shard tensor")
            inv.ngram_shards.append((int(m.group(1)), name))
        elif klass == "ngram_buffers":
            m = BUFFER_RE.match(name)
            if not m:
                raise PackInputError(f"{name}: not an n-gram hash buffer")
            if dtype != "I64" or len(shape) != 1:
                raise PackInputError(f"{name}: buffer must be 1-D I64, got {dtype} {shape}")
            if m.group(2) in seen_buffers:
                raise PackInputError(f"{name}: duplicate buffer suffix {m.group(2)}")
            seen_buffers[m.group(2)] = name
        elif klass == "raw_bf16":
            if dtype != "BF16":
                raise PackInputError(f"{name}: raw tensor must be BF16, got {dtype}")
            inv.raw_bf16.append(name)
        else:  # affine
            if dtype != "BF16" or len(shape) != 2:
                raise PackInputError(f"{name}: affine tensor must be 2-D BF16, "
                                     f"got {dtype} {shape}")
            if shape[1] % geom.group_size:
                raise PackInputError(f"{name}: K {shape[1]} is not a multiple of the group "
                                     f"{geom.group_size}")
            inv.affine.append(name)
    inv.ngram_shards = [name for _, name in sorted(inv.ngram_shards)]
    shard_idx = [SHARD_RE.search(n).group(1) for n in inv.ngram_shards]
    if [int(i) for i in shard_idx] != list(range(geom.ngram_parts)):
        raise PackInputError(f"n-gram shard indices {[int(i) for i in shard_idx]} are not "
                             f"range({geom.ngram_parts})")
    for name in inv.ngram_shards:
        dtype, shape = table[name]
        if dtype != "BF16" or shape != (geom.ngram_rows_per_shard, geom.ngram_row_values):
            raise PackInputError(f"{name}: shard must be BF16 "
                                 f"{(geom.ngram_rows_per_shard, geom.ngram_row_values)}, "
                                 f"got {dtype} {shape}")
    if set(seen_buffers) != want_buffers:
        raise PackInputError(f"n-gram buffers {sorted(seen_buffers)} are not {sorted(want_buffers)}")
    inv.buffers = [seen_buffers[suffix] for suffix, _ in geom.buffer_values]
    for layer, pair in inv.experts.items():
        gate_up, down = pair
        if gate_up is None or down is None:
            raise PackInputError(f"layer {layer}: gate_up_proj or down_proj missing")
        dtype, shape = table[gate_up]
        want = (geom.experts, 2 * geom.moe_intermediate, geom.hidden)
        if dtype != "BF16" or shape != want:
            raise PackInputError(f"{gate_up}: must be BF16 {want}, got {dtype} {shape}")
        dtype, shape = table[down]
        want = (geom.experts, geom.hidden, geom.moe_intermediate)
        if dtype != "BF16" or shape != want:
            raise PackInputError(f"{down}: must be BF16 {want}, got {dtype} {shape}")
    if sorted(inv.experts) != list(range(geom.layers)):
        raise PackInputError(f"expert layers {sorted(inv.experts)} are not range({geom.layers})")
    if len(inv.affine) != geom.expect_affine:
        raise PackInputError(f"{len(inv.affine)} affine tensors, expected {geom.expect_affine}")
    if len(inv.raw_bf16) != geom.expect_raw_bf16:
        raise PackInputError(f"{len(inv.raw_bf16)} raw bf16 tensors, expected "
                             f"{geom.expect_raw_bf16}")
    if len(inv.buffers) != geom.expect_buffers:
        raise PackInputError(f"{len(inv.buffers)} hash buffers, expected {geom.expect_buffers}")
    return inv


# --- planned sizes ---------------------------------------------------------------
def planned_sizes(inv: Inventory, table, geom: PackGeometry) -> dict:
    """Every byte count and record count the pack and the verify are held to."""
    record_bytes = geom.record.bytes_total
    records = geom.layers * geom.experts
    layer_bytes = records * record_bytes // geom.layers
    records_per_chunk = geom.chunk_bytes // record_bytes
    if records_per_chunk == 0:
        raise PackInputError(f"chunk_bytes {geom.chunk_bytes} holds no record of {record_bytes} B")
    pool_chunks = -(-records // records_per_chunk)
    if pool_chunks != geom.expect_chunks:
        raise PackInputError(f"{pool_chunks} pool chunks for {records} records, expected "
                             f"{geom.expect_chunks}")
    ngram_rows = geom.ngram_parts * geom.ngram_rows_per_shard
    ngram_row_bytes = qwen4.ngram_row_bytes(geom.ngram_bits, geom.group_size)
    ngram_shard_bytes = geom.ngram_rows_per_shard * ngram_row_bytes
    ngram_bytes = ngram_rows * ngram_row_bytes
    resident_affine_bytes = sum(qwen4.affine_bytes(_numel(table[n][1]), geom.residents_bits,
                                                   geom.group_size) for n in inv.affine)
    resident_raw_bytes = sum(2 * _numel(table[n][1]) for n in inv.raw_bf16)
    resident_buffer_bytes = sum(8 * _numel(table[n][1]) for n in inv.buffers)
    resident_tensor_bytes = resident_affine_bytes + resident_raw_bytes + resident_buffer_bytes
    if geom.expect_resident_bytes is not None \
            and resident_affine_bytes + resident_raw_bytes != geom.expect_resident_bytes:
        raise PackInputError(f"residents hold {resident_affine_bytes + resident_raw_bytes} B, "
                             f"expected {geom.expect_resident_bytes}")
    return {"records": records, "record_bytes": record_bytes, "layer_bytes": layer_bytes,
            "experts_bytes": records * record_bytes,
            "records_per_chunk": records_per_chunk, "pool_chunks": pool_chunks,
            "ngram_rows": ngram_rows, "ngram_row_bytes": ngram_row_bytes,
            "ngram_shard_bytes": ngram_shard_bytes, "ngram_bytes": ngram_bytes,
            "resident_affine_bytes": resident_affine_bytes,
            "resident_raw_bytes": resident_raw_bytes,
            "resident_buffer_bytes": resident_buffer_bytes,
            "resident_tensor_bytes": resident_tensor_bytes}


# --- encode wrappers (M1: the packer owns no byte layout) ------------------------
def encode_expert_record(parts: dict, geom: PackGeometry) -> np.ndarray:
    """The three quantized projections of one expert -> its 2,555,904 B record, through
    point 1's `encode_record`. A geometry whose record is not the artifact's own is refused:
    a wrong geometry can never silently re-derive a layout."""
    if geom.record != QWEN4.expert_record:
        raise PackIntegrityError(f"geometry record {geom.record.bytes_total} B is not the "
                                 f"artifact's {QWEN4.expert_record.bytes_total} B record")
    return qwen4_artifact.encode_record(QWEN4, parts)


def encode_rows(q: np.ndarray, scales: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Quantized table rows -> uint8 [n, 104] rows, through point 1's `encode_ngram_rows`."""
    return qwen4_artifact.encode_ngram_rows(QWEN4, q, scales, biases)


# --- memory guard, oom_score_adj, output placement -------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
# The 12,288 MiB DM12_FLOOR_MIB of runtime/step37_engine.py, which imports torch, and
# db/records/measurements/familias-dm6-dm12-coexistence.md.
DM12_FLOOR_BYTES = 12 << 30
# Declared, not measured: one expert layer buffer of 654,311,424 B, the per-projection inputs
# and their fp32 quantization transients, 32 MiB table row blocks, 64 MiB copy blocks and the
# GPU runtime. The first host window measures the peak and may change this.
PACK_BUDGET_BYTES = 4 << 30
# pack.json, the progress file and the residents header, on top of the planned artifact bytes
# the disk preflight of pack() demands before anything is created.
_PACK_SLACK_BYTES = 2 << 20


def read_mem_available(path) -> int:
    """Bytes of the `MemAvailable:` line of a meminfo file, kB times 1024."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    raise PackRefused("cannot read MemAvailable - refusing to run blind")


def memory_decide(free: int, floor: int, budget: int) -> bool:
    """True when `free` covers the floor plus the declared budget."""
    return free - floor >= budget


class MemoryGuard:
    """Preflight against floor plus budget, and a per-unit cut under the floor.

    `preflight` refuses (exit 75) when MemAvailable minus the DM12 floor does not cover the
    declared budget; `checkpoint` cuts (exit 76) when MemAvailable falls under the floor. A cut
    leaves the progress file valid, so the next run resumes. Exit codes mirror deploy/guard.sh.
    """

    def __init__(self, meminfo_path, floor: int = DM12_FLOOR_BYTES,
                 budget: int = PACK_BUDGET_BYTES):
        self.meminfo_path = meminfo_path
        self.floor = floor
        self.budget = budget
        self.events: list[dict] = []

    def preflight(self) -> int:
        free = read_mem_available(self.meminfo_path)
        ok = memory_decide(free, self.floor, self.budget)
        self.events.append({"stage": "preflight", "free_bytes": free, "ok": ok})
        if not ok:
            raise PackRefused(f"MemAvailable {free} B does not cover the {self.floor} B floor "
                              f"plus the {self.budget} B pack budget")
        return free

    def checkpoint(self, stage: str) -> int:
        free = read_mem_available(self.meminfo_path)
        ok = free >= self.floor
        self.events.append({"stage": stage, "free_bytes": free, "ok": ok})
        if not ok:
            raise PackCut(f"cut at {stage}: MemAvailable {free} B is under the {self.floor} B "
                          f"floor; the progress file is valid, resume in a new run")
        return free


def ensure_oom_score_adj(path) -> str:
    """Set `/proc/self/oom_score_adj` to 1000 and return the value read back.

    AGENTS.md requires the knob on every process the project starts. On Linux a missing path
    raises PackRefused: the pack never runs blind. Only on a platform without procfs (darwin)
    a missing path returns "absent".
    """
    if not os.path.exists(path):
        if sys.platform == "darwin":
            return "absent"
        raise PackRefused(f"{path} is missing: AGENTS.md requires oom_score_adj 1000 on every "
                          f"process the project starts")
    try:
        with open(path, "w") as f:
            f.write("1000")
        with open(path) as f:
            value = f.read().strip()
    except OSError as e:
        raise PackRefused(f"cannot set oom_score_adj: {e}") from e
    if value != "1000":
        raise PackRefused(f"oom_score_adj is {value!r}, expected 1000")
    return value


def check_out_dir(out, checkpoint_dir, repo_root=REPO_ROOT) -> Path:
    """Refuse an output inside the repository, inside the checkpoint directory, or containing
    it. Weights and artifacts never enter git; nothing is created here."""
    out = Path(out).resolve()
    repo_root = Path(repo_root).resolve()
    checkpoint_dir = Path(checkpoint_dir).resolve()
    if out == repo_root or out.is_relative_to(repo_root):
        raise PackInputError(f"output {out} is inside the repository {repo_root}; weights and "
                             f"artifacts never enter git")
    if out == checkpoint_dir or out.is_relative_to(checkpoint_dir):
        raise PackInputError(f"output {out} is inside the checkpoint directory {checkpoint_dir}")
    if checkpoint_dir.is_relative_to(out):
        raise PackInputError(f"output {out} contains the checkpoint directory {checkpoint_dir}")
    return out


_VENDORED_META = REPO_ROOT / "third_party" / "qwen4-35b-a3b-metadata"
# The sha256 of the pinned `SHA256SUMS` bytes themselves, so the file the CLI passes by default
# (--sums third_party/qwen4-35b-a3b-metadata/SHA256SUMS) is exactly the pinned one: verify_sha256sums
# refuses a sums file whose own digest differs from it.
SUMS_SHA256 = hashlib.sha256((_VENDORED_META / "SHA256SUMS").read_bytes()).hexdigest()


def check_sums_pin(sums_pin: str = SUMS_SHA256, vendored_path=None) -> str:
    """Double anti-tamper check of the vendored pin.

    `SHA256SUMS.vendored` records the sha256 of `SHA256SUMS`; the pin must equal that entry, so
    an edited `SHA256SUMS` or an edited vendored list is caught even before any weight is read.
    `vendored_path` exists for the tests. Returns the pin.
    """
    path = Path(vendored_path) if vendored_path is not None \
        else _VENDORED_META / "SHA256SUMS.vendored"
    listed = _parse_sums(path.read_bytes(), path)
    entry = listed.get("SHA256SUMS")
    if entry is None:
        raise PackIntegrityError(f"{path}: does not record a SHA256SUMS entry")
    if entry != sums_pin:
        raise PackIntegrityError(f"{path}: records sha256 {entry} for SHA256SUMS but the pin is "
                                 f"{sums_pin}; the vendored metadata does not match the pin")
    return sums_pin


# --- input integrity and quantization -------------------------------------------
HASH_BLOCK = 64 << 20
QUANT_BLOCK_ROWS = 8192
COPY_BLOCK = 64 << 20
NGRAM_BLOCK_ROWS = 131072

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def required_inputs(checkpoint_dir) -> list[str]:
    """`model.safetensors.index.json` plus the sorted shard files of its weight_map."""
    checkpoint_dir = Path(checkpoint_dir)
    index = checkpoint_dir / "model.safetensors.index.json"
    raw = index.read_bytes()
    files = sorted(set(json.loads(raw)["weight_map"].values()))
    return ["model.safetensors.index.json"] + files


def _hash_file(path, block=HASH_BLOCK) -> str:
    fd = os.open(path, os.O_RDONLY)
    try:
        h = hashlib.sha256()
        off = 0
        while True:
            chunk = os.pread(fd, block, off)
            if not chunk:
                break
            h.update(chunk)
            off += len(chunk)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return h.hexdigest()
    finally:
        os.close(fd)


def _parse_sums(sums_bytes: bytes, sums_path) -> dict[str, str]:
    """`<64 hex>  <name>` lines -> {name: digest}; a malformed line is a PackInputError."""
    listed: dict[str, str] = {}
    for line in sums_bytes.decode().splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or not _HEX64_RE.match(parts[0]):
            raise PackInputError(f"{sums_path}: malformed line {line[:72]!r}")
        listed[parts[1].strip()] = parts[0]
    return listed


def verify_sha256sums(checkpoint_dir, sums_path, required, sums_pin: str = SUMS_SHA256) -> str:
    """Every required file must be listed with its exact sha256 in `sums_path`.

    A sums file whose own sha256 differs from `sums_pin` (default: the pinned `SHA256SUMS`) is
    refused: a hand-made sums file cannot bless other weights. A run blessed by the vendored pin
    is checked twice: the pin must also equal the `SHA256SUMS` entry recorded inside
    `SHA256SUMS.vendored` (check_sums_pin), so an edited sums file or an edited vendored list is
    caught before any weight is read. Tests pass the fixture's own sums digest. Returns the
    sha256 of the sums file bytes.
    """
    checkpoint_dir = Path(checkpoint_dir)
    sums_path = Path(sums_path)
    sums_bytes = sums_path.read_bytes()
    sums_sha = hashlib.sha256(sums_bytes).hexdigest()
    if sums_sha != sums_pin:
        raise PackInputError(f"{sums_path}: its sha256 {sums_sha} differs from the pinned "
                             f"{sums_pin}; only the pinned SHA256SUMS blesses these weights")
    if sums_pin == SUMS_SHA256:
        check_sums_pin(sums_pin)
    listed = _parse_sums(sums_bytes, sums_path)
    for name in required:
        if name not in listed:
            raise PackInputError(f"{sums_path}: required file {name} is not listed")
        path = checkpoint_dir / name
        if not path.is_file():
            raise PackInputError(f"{name}: file missing from {checkpoint_dir}")
        got = _hash_file(path)
        if got != listed[name]:
            raise PackInputError(f"{name}: sha256 {got} differs from the sums file "
                                 f"({listed[name]}); the checkpoint is not the pinned revision")
    shard_files = sorted(n for n in listed if n.endswith(".safetensors"))
    index_files = sorted(n for n in required if n.endswith(".safetensors"))
    if shard_files != index_files:
        raise PackInputError(f"{sums_path}: lists {len(shard_files)} .safetensors files, the "
                             f"index has {len(index_files)}")
    return sums_sha


def check_table(ck_table, vendored_table) -> None:
    """The open checkpoint's tensor table must match the vendored CSV exactly."""
    missing = [n for n in vendored_table if n not in ck_table]
    extra = [n for n in ck_table if n not in vendored_table]
    changed = [n for n in vendored_table if n in ck_table and ck_table[n] != vendored_table[n]]
    parts = []
    if missing:
        parts.append(f"{len(missing)} missing from the checkpoint, first five: {missing[:5]}")
    if extra:
        parts.append(f"{len(extra)} not in the vendored table, first five: {extra[:5]}")
    if changed:
        detail = [f"{n}: checkpoint {ck_table[n]} vs table {vendored_table[n]}"
                  for n in changed[:5]]
        parts.append(f"{len(changed)} with another dtype or shape, first five: {detail}")
    if parts:
        raise PackInputError("checkpoint table differs from the vendored CSV: " + "; ".join(parts))


def quantize_rows(quantizer, w_u16: np.ndarray, bits: int, gs: int,
                  block_rows: int = QUANT_BLOCK_ROWS) -> tuple:
    """Quantize a uint16 bf16 matrix in row blocks and concatenate the parts.

    Each block must come back as uint8 [r, K] codes and two uint16 [r, K // gs] tensors;
    anything else is a PackIntegrityError, so a broken quantizer cannot silently write an
    artifact.
    """
    w_u16 = np.asarray(w_u16)
    if w_u16.ndim != 2 or w_u16.shape[1] % gs:
        raise PackInputError(f"quantize_rows: need 2-D with K a multiple of {gs}, "
                             f"got {w_u16.shape}")
    r_total, k = w_u16.shape
    groups = k // gs
    if r_total == 0:
        raise PackInputError("quantize_rows: empty input")
    qs, ss, bs = [], [], []
    for start in range(0, r_total, max(block_rows, 1)):
        block = w_u16[start:start + block_rows]
        r = block.shape[0]
        q, s, b = quantizer(block, bits, gs)
        q, s, b = np.asarray(q), np.asarray(s), np.asarray(b)
        if q.dtype != np.uint8 or q.shape != (r, k):
            raise PackIntegrityError(f"quantizer returned codes {q.dtype} {q.shape}, want "
                                     f"uint8 {(r, k)}")
        if s.dtype != np.uint16 or s.shape != (r, groups) \
                or b.dtype != np.uint16 or b.shape != (r, groups):
            raise PackIntegrityError(f"quantizer returned scales/biases {s.dtype} {s.shape} / "
                                     f"{b.dtype} {b.shape}, want uint16 {(r, groups)} twice")
        qs.append(q)
        ss.append(s)
        bs.append(b)
    return (np.concatenate(qs, axis=0), np.concatenate(ss, axis=0), np.concatenate(bs, axis=0))


def torch_quantizer(device="cuda"):
    """The canonical `quantize_affine_groups` on `device`, wrapped for `quantize_rows`.

    Imports torch lazily: this is the production quantizer of the AMD container, never the
    Mac's. The identity reports the device, the torch and HIP versions; pack and verify must
    report the same identity or verify refuses.
    """
    import torch

    from slotstream_spark.model.families.quantize import quantize_affine_groups

    def quantize(w_u16, bits, gs):
        t = torch.from_numpy(np.ascontiguousarray(w_u16).view(np.int16)) \
            .view(torch.bfloat16).to(device)
        q, sc, bi = quantize_affine_groups(t, bits, gs)
        return (q.cpu().numpy(),
                sc.view(torch.int16).cpu().numpy().view(np.uint16),
                bi.view(torch.int16).cpu().numpy().view(np.uint16))

    if str(device).startswith("cuda") and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name()
    else:
        device_name = "cpu"
    quantize.identity = {
        "impl": "slotstream_spark.model.families.quantize.quantize_affine_groups",
        "device": str(device), "device_name": device_name,
        "torch": torch.__version__, "hip": torch.version.hip,
    }
    return quantize


# --- transactional writers -------------------------------------------------------
ARTIFACT_FILES = ("experts.bin", "residents.safetensors", "ngram.bin")


class ArtifactPaths:
    """Where one artifact lives inside `out_dir`: finals, their `.tmp` slabs and the JSONs."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)

    def final(self, name) -> Path:
        return self.out_dir / name

    def tmp(self, name) -> Path:
        return self.out_dir / (name + ".tmp")

    @property
    def progress(self) -> Path:
        return self.out_dir / "pack-progress.json"

    @property
    def pack_json(self) -> Path:
        return self.out_dir / "pack.json"

    @property
    def manifest(self) -> Path:
        return self.out_dir / "manifest.json"

    @property
    def report(self) -> Path:
        return self.out_dir / "verify-report.json"


def atomic_write_json(path, obj) -> None:
    """Write `obj` as JSON by atomic replace: `.part`, flush, fsync, replace, fsync of the dir.

    The parent directory is created when missing, so one helper owns every JSON output's
    durability: the writers never need their own mkdir."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Slab:
    """A preallocated `.tmp` file written at fixed offsets: pwrite, fsync, fadvise DONTNEED.

    A file whose size differs from `size` is truncated to 0 and reallocated (`fresh` True); a
    correctly sized one is kept (`fresh` False) and the recorded units are re-hashed on resume.
    """

    def __init__(self, path, size: int):
        self.path = Path(path)
        self.size = size
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        if os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, 0)
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(self.fd, 0, size)
            else:
                os.ftruncate(self.fd, size)
            self.fresh = True
        else:
            self.fresh = False
        self._closed = False

    def write_at(self, off: int, data) -> None:
        mv = memoryview(data).cast("B") if not isinstance(data, (bytes, bytearray)) \
            else memoryview(data)
        done = 0
        while done < len(mv):
            done += os.pwrite(self.fd, mv[done:], off + done)

    def read_at(self, off: int, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = os.pread(self.fd, n - len(out), off + len(out))
            if not chunk:
                raise EOFError(f"short read of {self.path}: wanted {n} B, got {len(out)} B")
            out += chunk
        return bytes(out)

    def sync(self, off: int, n: int) -> None:
        os.fsync(self.fd)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(self.fd, off, n, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        """Close the descriptor; a second close is a no-op, so a finally block is safe."""
        if self._closed:
            return
        os.close(self.fd)
        self._closed = True


class Progress:
    """Per-unit sha256 state in `pack-progress.json`, rewritten by atomic replace.

    Units are kept only when the saved identity equals the current one: any change of
    geometry, quantizer, sums or index restarts the stage from scratch.
    """

    def __init__(self, path, identity):
        self.path = Path(path)
        self.identity = identity
        self.units: dict[str, dict[int, str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_bytes())
        except (ValueError, OSError):
            return
        if not isinstance(data, dict) or data.get("identity") != self.identity \
                or not isinstance(data.get("units"), dict):
            return
        self.units = {stage: {int(i): sha for i, sha in units.items()}
                      for stage, units in data["units"].items()}

    def _save(self) -> None:
        atomic_write_json(self.path, {"identity": self.identity, "units": {
            stage: {str(i): sha for i, sha in units.items()}
            for stage, units in self.units.items()}})

    def done(self, stage: str) -> dict[int, str]:
        return dict(self.units.get(stage, {}))

    def record(self, stage: str, index: int, sha: str) -> None:
        self.units.setdefault(stage, {})[int(index)] = sha
        self._save()

    def drop(self, stage: str, index: int) -> None:
        self.units.get(stage, {}).pop(int(index), None)
        self._save()

    def reset(self, stage: str) -> None:
        self.units.pop(stage, None)
        self._save()

    def remove(self) -> None:
        self.path.unlink(missing_ok=True)


def rehash_done(slab: Slab, progress: Progress, stage: str, unit_offset, unit_bytes: int) -> set:
    """Re-read every recorded unit and drop the ones whose bytes no longer hash to the sha."""
    keep = set()
    for index, sha in progress.done(stage).items():
        try:
            blob = slab.read_at(unit_offset(index), unit_bytes)
        except EOFError:
            progress.drop(stage, index)
            continue
        if hashlib.sha256(blob).hexdigest() == sha:
            keep.add(index)
        else:
            progress.drop(stage, index)
    return keep


class SafetensorsStreamWriter:
    """Streaming safetensors writer: header first, tensors in a fixed order, no holes.

    Entries are [(key, dtype, shape)] in write order; a duplicate key, an unknown dtype or an
    offset that is not a multiple of the element size is refused at construction. Chunks are
    accepted for the current key only. The header is padded with spaces to an 8-byte multiple
    and written after its u64 little-endian length, per the official format.
    """

    _ELEMENT = {"BF16": 2, "I32": 4, "I64": 8, "U8": 1}

    def __init__(self, path, entries, metadata):
        self.path = Path(path)
        seen = set()
        for key, dtype, _shape in entries:
            if key in seen:
                raise ValueError(f"duplicate key {key!r}")
            if dtype not in self._ELEMENT:
                raise ValueError(f"unknown dtype {dtype!r}")
            seen.add(key)
        self.entries = [(key, dtype, tuple(shape)) for key, dtype, shape in entries]
        header: dict = {"__metadata__": dict(metadata)}
        off = 0
        self._entry_bytes = []
        for key, dtype, shape in self.entries:
            esize = self._ELEMENT[dtype]
            if off % esize:
                raise ValueError(f"key {key!r}: offset {off} is not a multiple of {esize}")
            n = esize * int(np.prod(shape, dtype=np.int64))
            header[key] = {"dtype": dtype, "shape": list(shape),
                           "data_offsets": [off, off + n]}
            self._entry_bytes.append(n)
            off += n
        self._data_bytes = off
        hb = json.dumps(header, separators=(",", ":")).encode()
        hb += b" " * ((8 - len(hb) % 8) % 8)
        self._header = hb
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.pwrite(self._fd, struct.pack("<Q", len(hb)), 0)
        os.pwrite(self._fd, hb, 8)
        self._pos = 8 + len(hb)
        self._idx = 0
        self._entry_off = 0
        self._data_off = 0          # absolute offset of the current entry inside the data area
        self._closed = False

    @property
    def header_bytes(self) -> bytes:
        return self._header

    def write(self, key: str, chunk) -> None:
        if self._closed:
            raise ValueError("write on a closed writer")
        if self._idx >= len(self.entries):
            raise ValueError("write past the last entry")
        ckey, dtype, _shape = self.entries[self._idx]
        if key != ckey:
            raise ValueError(f"out-of-order key {key!r}, expected {ckey!r}")
        left = self._entry_bytes[self._idx] - self._entry_off
        mv = memoryview(chunk).cast("B") if not isinstance(chunk, (bytes, bytearray)) \
            else memoryview(chunk)
        if len(mv) > left:
            raise ValueError(f"chunk overflows {ckey!r}: {len(mv)} B past the {left} B left")
        done = 0
        while done < len(mv):
            done += os.pwrite(self._fd, mv[done:],
                              self._pos + self._data_off + self._entry_off + done)
        self._entry_off += len(mv)
        if self._entry_off == self._entry_bytes[self._idx]:
            self._idx += 1
            self._data_off += self._entry_off
            self._entry_off = 0

    def close(self) -> int:
        if self._closed:
            raise ValueError("writer is closed")
        if self._idx != len(self.entries) or self._entry_off:
            raise ValueError(f"incomplete file: entry {self._idx} holds {self._entry_off} of "
                             f"{self._entry_bytes[self._idx] if self._idx < len(self.entries)
                                                else 0} B")
        os.fsync(self._fd)
        os.close(self._fd)
        self._closed = True
        return self._pos + self._data_bytes

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if not self._closed:       # exception path: release the descriptor, no completeness check
            self._closed = True
            try:
                os.close(self._fd)
            except OSError:
                pass


# --- pack stages -----------------------------------------------------------------
def read_anchors(ck, inv: Inventory, geom: PackGeometry, quantizer) -> dict[int, tuple]:
    """First and last row of every table shard, quantized, keyed by their n-gram row id.

    The anchors are the record's check (section 7): the first and last row of every shard are
    compared against the checkpoint before `ngram.bin` exists.
    """
    anchors: dict[int, tuple] = {}
    rows_per_shard = geom.ngram_rows_per_shard
    for s, name in enumerate(inv.ngram_shards):
        rows = ck.read_rows(name, [0, rows_per_shard - 1])
        q, sc, bi = quantize_rows(quantizer, rows, geom.ngram_bits, geom.group_size)
        base = s * rows_per_shard
        anchors[base] = (q[0], sc[0], bi[0])
        anchors[base + rows_per_shard - 1] = (q[1], sc[1], bi[1])
    return anchors


def pack_ngram(ck, inv: Inventory, sizes: dict, geom: PackGeometry, quantizer, paths,
               progress: Progress, guard: MemoryGuard, on_unit=None) -> list[str]:
    """Write `ngram.bin.tmp` shard by shard: pwrite, fsync, the shard sha into the progress.

    Shards run in index order, in blocks of NGRAM_BLOCK_ROWS rows. A resume re-hashes every
    recorded shard from the file and redoes the ones that no longer match.
    """
    slab = Slab(paths.tmp("ngram.bin"), sizes["ngram_bytes"])
    try:
        if slab.fresh:
            progress.reset("ngram")
        else:
            rehash_done(slab, progress, "ngram", lambda s: s * sizes["ngram_shard_bytes"],
                        sizes["ngram_shard_bytes"])
        done = progress.done("ngram")
        row_bytes = sizes["ngram_row_bytes"]
        values_bytes = geom.ngram_row_values * 2
        hashes: dict[int, str] = dict(done)
        for s, name in enumerate(inv.ngram_shards):
            if s in done:
                continue
            guard.checkpoint(f"ngram:{s}")
            h = hashlib.sha256()
            shard_off = s * sizes["ngram_shard_bytes"]
            for r0 in range(0, geom.ngram_rows_per_shard, NGRAM_BLOCK_ROWS):
                r1 = min(r0 + NGRAM_BLOCK_ROWS, geom.ngram_rows_per_shard)
                blob = ck.read_bytes(name, start=r0 * values_bytes,
                                     length=(r1 - r0) * values_bytes)
                rows = np.frombuffer(blob, dtype=np.uint16).reshape(r1 - r0, geom.ngram_row_values)
                q, sc, bi = quantize_rows(quantizer, rows, geom.ngram_bits, geom.group_size)
                encoded = encode_rows(q, sc, bi)
                slab.write_at(shard_off + r0 * row_bytes, encoded)
                h.update(encoded)          # uint8 C-order array: hashlib reads the buffer
            slab.sync(shard_off, sizes["ngram_shard_bytes"])
            sha = h.hexdigest()
            progress.record("ngram", s, sha)
            hashes[s] = sha
            if on_unit is not None:
                on_unit("ngram", s, paths)
        return [hashes[s] for s in range(len(inv.ngram_shards))]
    finally:
        slab.close()


def pack_experts(ck, inv: Inventory, sizes: dict, geom: PackGeometry, quantizer, paths,
                 progress: Progress, guard: MemoryGuard, on_unit=None) -> list[str]:
    """Write `experts.bin.tmp` layer by layer: one 654,311,424 B buffer per layer, pwrite,
    fsync, the layer sha into the progress. Record id `layer * experts + expert`."""
    slab = Slab(paths.tmp("experts.bin"), sizes["experts_bytes"])
    try:
        if slab.fresh:
            progress.reset("experts")
        else:
            rehash_done(slab, progress, "experts", lambda l: l * sizes["layer_bytes"],
                        sizes["layer_bytes"])
        done = progress.done("experts")
        record_bytes = sizes["record_bytes"]
        inter, hidden, experts = geom.moe_intermediate, geom.hidden, geom.experts
        buffer = np.empty(sizes["layer_bytes"], dtype=np.uint8)
        hashes: dict[int, str] = dict(done)
        for layer in range(geom.layers):
            if layer in done:
                continue
            guard.checkpoint(f"experts:{layer}")
            gate_up, down = inv.experts[layer]
            for e in range(experts):
                gu = np.frombuffer(ck.read_bytes(gate_up, start=e * 2 * inter * hidden * 2,
                                                 length=2 * inter * hidden * 2), np.uint16)
                gu = gu.reshape(2 * inter, hidden)
                gate = gu[:inter]
                up = gu[inter:]
                dn = np.frombuffer(ck.read_bytes(down, start=e * hidden * inter * 2,
                                                 length=hidden * inter * 2), np.uint16)
                parts = {}
                for proj, w in (("gate", gate), ("up", up), ("down", dn.reshape(hidden, inter))):
                    q, sc, bi = quantize_rows(quantizer, w, geom.experts_bits, geom.group_size)
                    parts[proj] = (q, sc, bi)
                rec = encode_expert_record(parts, geom)
                buffer[e * record_bytes:(e + 1) * record_bytes] = rec
            slab.write_at(layer * sizes["layer_bytes"], buffer)
            slab.sync(layer * sizes["layer_bytes"], sizes["layer_bytes"])
            sha = hashlib.sha256(buffer).hexdigest()      # uint8 buffer, no copy
            progress.record("experts", layer, sha)
            hashes[layer] = sha
            if on_unit is not None:
                on_unit("experts", layer, paths)
        return [hashes[layer] for layer in range(geom.layers)]
    finally:
        slab.close()


def check_anchors(paths: ArtifactPaths, anchors: dict[int, tuple], sizes: dict,
                  spec=QWEN4) -> int:
    """Read every anchor back from `ngram.bin.tmp`, decode with C5 through `spec` and compare.

    Any differing id is a PackIntegrityError naming every one of them; nothing has been
    renamed and the experts stage has not run. Returns the number of anchors checked.
    """
    row_bytes = sizes["ngram_row_bytes"]
    fd = os.open(paths.tmp("ngram.bin"), os.O_RDONLY)
    try:
        bad: list[int] = []
        for rid in sorted(anchors):
            q, sc, bi = anchors[rid]
            buf = os.pread(fd, row_bytes, rid * row_bytes)
            if len(buf) != row_bytes:
                raise PackIntegrityError(f"anchor id {rid}: short read of {len(buf)} B")
            qg, sg, bg = qwen4_artifact.decode_ngram_rows(
                spec, np.frombuffer(buf, dtype=np.uint8).reshape(1, row_bytes))
            if not (np.array_equal(qg[0], q) and np.array_equal(sg[0], sc)
                    and np.array_equal(bg[0], bi)):
                bad.append(rid)
        if bad:
            raise PackIntegrityError(f"table rows differ from the checkpoint at anchor ids "
                                     f"{bad}; the shard order or placement is wrong")
        return len(anchors)
    finally:
        os.close(fd)


def resident_entries(inv: Inventory, table, geom: PackGeometry) -> list[tuple]:
    """The residents manifest against the spec, before anything is written.

    Returns (source name, part, file key, dtype, shape): the three hash buffers first as
    stored in I64, then every affine and raw tensor sorted by name. An affine tensor becomes
    the `qwords`/`qscales`/`qbiases` keys of C3's naming rule; a raw tensor keeps its name.
    The key count and the byte sums are checked here, so a wrong layout cannot reach the
    writer.
    """
    entries: list[tuple] = []
    affine_set = set(inv.affine)
    for name in inv.buffers:
        entries.append((name, "", name, "I64", tuple(table[name][1])))
    for name in sorted(inv.affine + inv.raw_bf16):
        dtype, shape = table[name]
        if name in affine_set:
            rows, k = shape
            base = qwen4_artifact.affine_base(name)
            gs = geom.group_size
            if k % gs:
                raise PackIntegrityError(f"{name}: K {k} is not a multiple of the group {gs}")
            entries.append((name, "qwords", f"{base}.qwords", "I32", (rows, k * geom.residents_bits // 32)))
            entries.append((name, "qscales", f"{base}.qscales", "BF16", (rows, k // gs)))
            entries.append((name, "qbiases", f"{base}.qbiases", "BF16", (rows, k // gs)))
        else:
            entries.append((name, "", name, "BF16", tuple(shape)))
    keys = [key for _n, _p, key, _dt, _sh in entries]
    want_keys = 3 * len(inv.affine) + len(inv.raw_bf16) + len(inv.buffers)
    if len(keys) != want_keys or len(set(keys)) != len(keys):
        raise PackIntegrityError(f"residents entries give {len(set(keys))} distinct keys, "
                                 f"expected {want_keys} (3 * affine + raw + buffers)")
    affine_sum = raw_sum = buffer_sum = 0
    for _name, _part, _key, dtype, shape in entries:
        n = DTYPE_BYTES[dtype] * int(np.prod(shape, dtype=np.int64))
        if _part == "qscales" or _part == "qbiases" or _part == "qwords":
            affine_sum += n
        elif dtype == "I64":
            buffer_sum += n
        else:
            raw_sum += n
    want_affine = sum(qwen4.affine_bytes(_numel(table[n][1]), geom.residents_bits, geom.group_size)
                      for n in inv.affine)
    want_raw = sum(2 * _numel(table[n][1]) for n in inv.raw_bf16)
    want_buffer = sum(8 * _numel(table[n][1]) for n in inv.buffers)
    if (affine_sum, raw_sum, buffer_sum) != (want_affine, want_raw, want_buffer):
        raise PackIntegrityError(f"residents byte sums {(affine_sum, raw_sum, buffer_sum)} "
                                 f"differ from the spec {(want_affine, want_raw, want_buffer)}")
    return entries


def _buffer_values_for(name, geom: PackGeometry) -> tuple[int, ...]:
    for suffix, values in geom.buffer_values:
        if name.endswith(suffix):
            return values
    raise PackIntegrityError(f"{name}: not a hash buffer of this geometry")


def pack_residents(ck, inv: Inventory, entries: list[tuple], geom: PackGeometry, quantizer,
                   paths: ArtifactPaths, guard: MemoryGuard) -> dict[str, str]:
    """Write `residents.safetensors.tmp` in one pass: buffers, affine, raw, in entry order.

    Affine tensors are quantized at `residents_bits` in row blocks; the qwords go through
    point 1's `pack_codes(q, 8)` (no private codec) and the scale and bias blocks are written
    after them as little-endian uint16. Returns the sha256 of every raw tensor and buffer.
    """
    guard.checkpoint("residents")
    writer_entries = [(key, dtype, shape) for _n, _p, key, dtype, shape in entries]
    try:
        writer = SafetensorsStreamWriter(paths.tmp("residents.safetensors"), writer_entries,
                                         {"format": qwen4_artifact.FORMAT,
                                          "layout_version": str(LAYOUT_VERSION),
                                          "checkpoint_revision": QWEN4.checkpoint_revision})
    except ValueError as e:
        raise PackIntegrityError(f"residents layout refused: {e}") from e
    raw_sha: dict[str, str] = {}
    try:
        # the writer is a context manager: any failure inside the loop releases the descriptor,
        # and close() still refuses an incomplete file before the descriptor is marked closed
        with writer:
            i = 0
            while i < len(entries):
                name, part, key, dtype, shape = entries[i]
                if part == "" and dtype == "I64":
                    blob = ck.read_bytes(name)
                    values = np.frombuffer(blob, dtype=np.int64)
                    if not np.array_equal(values, np.array(_buffer_values_for(name, geom),
                                                           np.int64)):
                        raise PackIntegrityError(f"{name}: buffer values differ from the spec")
                    writer.write(key, blob)
                    raw_sha[name] = hashlib.sha256(blob).hexdigest()
                    i += 1
                elif part == "qwords":
                    _, _, q_key, _dt, q_shape = entries[i]
                    _n1, _p2, s_key, _dt2, s_shape = entries[i + 1]
                    _n3, _p3, b_key, _dt3, b_shape = entries[i + 2]
                    rows = q_shape[0]
                    k = q_shape[1] * 32 // geom.residents_bits        # the source tensor's K
                    row_bytes = k * 2
                    gs = geom.group_size
                    scale_parts, bias_parts = [], []
                    for r0 in range(0, rows, QUANT_BLOCK_ROWS):
                        r1 = min(r0 + QUANT_BLOCK_ROWS, rows)
                        blob = ck.read_bytes(name, start=r0 * row_bytes,
                                             length=(r1 - r0) * row_bytes)
                        w = np.frombuffer(blob, dtype=np.uint16).reshape(r1 - r0, k)
                        q, sc, bi = quantize_rows(quantizer, w, geom.residents_bits, gs)
                        writer.write(q_key, qwen4_artifact.pack_codes(q, geom.residents_bits))
                        if sc.shape != (r1 - r0, k // gs) or bi.shape != (r1 - r0, k // gs):
                            raise PackIntegrityError(f"{name}: scale or bias block is not 2-D "
                                                     f"{(r1 - r0, k // gs)}")
                        scale_parts.append(np.ascontiguousarray(sc, dtype="<u2"))
                        bias_parts.append(np.ascontiguousarray(bi, dtype="<u2"))
                    writer.write(s_key, b"".join(a.tobytes() for a in scale_parts))
                    writer.write(b_key, b"".join(a.tobytes() for a in bias_parts))
                    i += 3
                else:
                    total = DTYPE_BYTES[dtype] * int(np.prod(shape, dtype=np.int64))
                    h = hashlib.sha256()
                    for off in range(0, total, COPY_BLOCK):
                        chunk = ck.read_bytes(name, start=off, length=min(COPY_BLOCK, total - off))
                        writer.write(key, chunk)
                        h.update(chunk)
                    raw_sha[name] = h.hexdigest()
                    i += 1
            writer.close()
    except ValueError as e:
        raise PackIntegrityError(f"residents write failed: {e}") from e
    return raw_sha


def compare_raw(ck, inv: Inventory, paths: ArtifactPaths, entries: list[tuple]) -> None:
    """Reopen the residents tmp and compare every raw tensor and buffer with the checkpoint."""
    residents = Checkpoint(paths.tmp("residents.safetensors"), allow_buffered=True)
    try:
        for name, part, key, dtype, shape in entries:
            info = residents.info(key)
            if info.dtype != dtype or tuple(info.shape) != tuple(shape):
                raise PackIntegrityError(f"residents key {key} is {info.dtype} "
                                         f"{tuple(info.shape)}, expected {dtype} {tuple(shape)}")
            if part == "":                     # raw tensors and buffers, the embedding included
                total = DTYPE_BYTES[dtype] * int(np.prod(shape, dtype=np.int64))
                for off in range(0, total, COPY_BLOCK):
                    length = min(COPY_BLOCK, total - off)
                    if residents.read_bytes(key, off, length) != ck.read_bytes(name, off, length):
                        raise PackIntegrityError(f"{name}: residents bytes differ from the "
                                                 f"checkpoint at offset {off}")
    finally:
        residents.close()


PACK_RAN = False   # module mark: verify() refuses to run in a process that has packed (m5)


def pack(checkpoint_dir, out_dir, quantizer, geom: PackGeometry | None = None, *,
         sums_path, table_path, meminfo_path="/proc/meminfo", allow_buffered=False,
         on_unit=None, sums_pin: str = SUMS_SHA256, spec=QWEN4) -> dict:
    """Pack the checkpoint into the three artifact files plus `pack.json`, never a manifest.

    Order: the memory preflight and the refusals, the input integrity, the inventory, the
    anchors and the disk preflight (nothing created so far), then the n-gram stage, the anchor
    check, the experts stage, the residents stage and the raw compare, the two point-1
    verifiers, the three renames and `pack.json`. A crash between the renames leaves finals
    without `pack.json`, which the loader refuses: the recovery is to delete the finals and
    repack. `sums_pin` defaults to the vendored pin and `spec` is the artifact spec (QWEN4);
    only the fixture tests pass another pin or spec.
    """
    global PACK_RAN
    PACK_RAN = True
    geom = PackGeometry.qwen4() if geom is None else geom
    checkpoint_dir = Path(checkpoint_dir)
    out_dir = check_out_dir(out_dir, checkpoint_dir)
    guard = MemoryGuard(meminfo_path)
    guard.preflight()
    paths = ArtifactPaths(out_dir)
    for name in ARTIFACT_FILES:
        if paths.final(name).exists():
            raise PackInputError(f"{paths.final(name)} already exists; the pack never "
                                 f"overwrites an artifact")
    if paths.pack_json.exists():
        raise PackInputError(f"{paths.pack_json} already exists")
    if paths.manifest.exists():
        raise PackInputError(f"{paths.manifest} already exists; verify owns the manifest")
    sums_sha = verify_sha256sums(checkpoint_dir, sums_path, required_inputs(checkpoint_dir),
                                 sums_pin=sums_pin)
    ck = Checkpoint(checkpoint_dir, allow_buffered=allow_buffered)
    try:
        table = read_tensor_table(table_path)
        ck_table = table_of(ck)
        check_table(ck_table, table)
        inv = inventory(ck_table, geom)
        sizes = planned_sizes(inv, ck_table, geom)
        entries = resident_entries(inv, ck_table, geom)
        anchors = read_anchors(ck, inv, geom, quantizer)
        # disk preflight before anything is created: the three slabs need the planned bytes
        planned_total = sizes["experts_bytes"] + sizes["ngram_bytes"] \
            + sizes["resident_tensor_bytes"]
        probe = out_dir
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        st = os.statvfs(probe)
        free_bytes = st.f_bavail * st.f_frsize
        if free_bytes < planned_total + _PACK_SLACK_BYTES:
            raise PackRefused(f"the output filesystem holds {free_bytes} B free, the planned "
                              f"artifact is {planned_total} B plus the pack slack")
        out_dir.mkdir(parents=True, exist_ok=True)
        progress = Progress(paths.progress, {"geometry": geom.digest(),
                                             "quantizer": quantizer.identity,
                                             "sums_sha256": sums_sha,
                                             "index_sha256": ck.index_sha256})
        shard_hashes = pack_ngram(ck, inv, sizes, geom, quantizer, paths, progress, guard,
                                  on_unit=on_unit)
        anchors_checked = check_anchors(paths, anchors, sizes, spec=spec)
        layer_hashes = pack_experts(ck, inv, sizes, geom, quantizer, paths, progress, guard,
                                    on_unit=on_unit)
        raw_sha = pack_residents(ck, inv, entries, geom, quantizer, paths, guard)
        compare_raw(ck, inv, paths, entries)
        emb = qwen4_verify.verify_embedding_bytes(paths.tmp("residents.safetensors"), ck,
                                                  allow_buffered=allow_buffered)
        edges = qwen4_verify.verify_ngram_shard_edges(
            paths.tmp("ngram.bin"), ck,
            lambda rows: qwen4_artifact.encode_ngram_rows(
                spec, *quantize_rows(quantizer, rows, spec.ngram_bits, spec.group_size)),
            spec)
        verify_failures = len(emb.failures) + len(edges.failures)
        if verify_failures:
            raise PackIntegrityError(f"the pack's own checks found {verify_failures} failures "
                                     f"({len(emb.failures)} embedding bytes, "
                                     f"{len(edges.failures)} shard edges); the tmp files are "
                                     f"kept for inspection and nothing is renamed")
        for name, want in (("experts.bin", sizes["experts_bytes"]),
                           ("ngram.bin", sizes["ngram_bytes"])):
            got = paths.tmp(name).stat().st_size
            if got != want:
                raise PackIntegrityError(f"{name}.tmp is {got} B, expected {want} B")
        (n,) = struct.unpack("<Q", paths.tmp("residents.safetensors").read_bytes()[:8])
        want_residents = 8 + n + sizes["resident_tensor_bytes"]
        got_residents = paths.tmp("residents.safetensors").stat().st_size
        if got_residents != want_residents:
            raise PackIntegrityError(f"residents.safetensors.tmp is {got_residents} B, "
                                     f"expected {want_residents} B")
        for name in ARTIFACT_FILES:
            os.replace(paths.tmp(name), paths.final(name))
        fd = os.open(out_dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        pack_json = {
            "stage": "packed",
            "layout_version": LAYOUT_VERSION,
            "format": qwen4_artifact.FORMAT,
            "geometry_digest": geom.digest(),
            "quantizer": dict(quantizer.identity),
            "source": {"revision": QWEN4.checkpoint_revision, "sums_sha256": sums_sha,
                       "index_sha256": ck.index_sha256},
            "inventory": inv.counts(),
            "sizes": {"experts.bin": sizes["experts_bytes"],
                      "residents.safetensors": want_residents,
                      "ngram.bin": sizes["ngram_bytes"],
                      "records": sizes["records"],
                      "records_per_chunk": sizes["records_per_chunk"],
                      "pool_chunks": sizes["pool_chunks"],
                      "ngram_rows": sizes["ngram_rows"],
                      "resident_keys": len(entries)},
            "experts_layer_sha256": layer_hashes,
            "ngram_shard_sha256": shard_hashes,
            "raw_sha256": raw_sha,
            "anchors_checked": anchors_checked,
            "guard_events": guard.events,
        }
        atomic_write_json(paths.pack_json, pack_json)
        progress.remove()
        return pack_json
    finally:
        ck.close()

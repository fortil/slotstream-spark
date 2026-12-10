"""Bookkeeping of the Qwen4 serving loop: geometry sizes, the expert pool, the read ledger,
the memory arithmetic and the guards.

This module is the one place where byte and size arithmetic lives, so the glue
(`qwen4_engine`) and the backends do none. numpy and the standard library only, no torch.
Nothing here times anything: the ledger counts reads and bytes, never seconds.
"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import pack_qwen4, qwen4_artifact
from slotstream_spark.model.families.qwen4_ref_engine import Trace

# Spec section 5.2: context, prefill transients, MoE workspaces and slack.
RUNTIME_ALLOWANCE_BYTES = 6 << 30

# The defaults of `kernels/vendored.py` (QSAShapes page, comp_page, ring and QSACache.MIN_COLUMNS).
QSA_PAGE = 64
QSA_COMP_PAGE = 64
QSA_RING = 8
QSA_MIN_COLUMNS = 512

# The neighbor GTT guard of tools/amd/q7_qsa_tile.py, re-anchored in db/log.md (line 51).
NEIGHBOR_BASELINE_GTT_MIB = 35_074
NEIGHBOR_SLACK_MIB = 4_538
DRM_ROOT = "/sys/class/drm"

BACKEND_OPS = (
    "load", "new_state", "reset_state", "pool_alloc", "pool_write",
    "embed", "streams", "add", "cat",
    "linear", "logits", "rms_norm", "rms_norm_gated",
    "hc_mix", "hc_residual", "ple_rows", "ple_gated",
    "causal_conv_silu", "gdn_gates", "gdn",
    "qsa_store", "qsa_attend", "resolve_block_m",
    "route", "ids_to_host", "routed", "shared_expert", "argmax", "to_host",
)

# The `qwen4_ops` entries the engine must consume (the spy of the GPU battery and `--spy-ops`).
QWEN4_OPS_USED = (
    "linear", "rms_norm", "rms_norm_gated", "route", "routed_decode", "routed_prefill",
    "shared_expert", "ple_embedding", "qsa_cache", "qsa_store", "qsa_attend", "hc_mix",
    "hc_residual", "gdn_decode", "gdn_prefill", "causal_conv_silu", "gdn_gates", "ple_gated",
)


# The qsa_attend refusal text of qwen4_ops while the Q7 tile is undecided (pinned by AST in the tests).
Q7_MESSAGE = ("Q7 undecided: no block_m argument and QSA_BLOCK_M is not set "
              "(db/records/decisions/familias-qwen4-q7-tile.md)")


# --- tile failures ---------------------------------------------------------------
class TileError(RuntimeError):
    """A Triton or HIP compile, shared-memory or launch failure inside `qsa_attend`."""


_TILE_MARKERS = ("compil", "out of resource", "shared memory", "invalid configuration",
                 "invalid launch", "launch failure", "invalid device function")


def classify_tile_failure(exc) -> bool:
    """True only for a Triton or HIP compile, shared-memory or launch failure. Never for a
    ValueError, TypeError, AssertionError, the Q7 RuntimeError or an out-of-memory error."""
    if isinstance(exc, (ValueError, TypeError, AssertionError)):
        return False
    if any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__):
        return False
    text = str(exc)
    if text.startswith("Q7 undecided"):
        return False
    if type(exc).__module__.startswith("triton"):
        return True
    if isinstance(exc, RuntimeError):
        low = text.lower()
        return any(marker in low for marker in _TILE_MARKERS)
    return False


def resident_name(layer, suffix: str) -> str:
    """The checkpoint name of a resident, the rule of `Qwen4RefWeights.name`."""
    if suffix == "lm_head.weight":
        return "lm_head.weight"
    if layer is None:
        return qwen4_artifact.PREFIX + suffix
    return qwen4_artifact.PREFIX + f"layers.{layer}." + suffix


# --- geometry ---------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    """Every derived size of the spec, computed once so the glue does no arithmetic."""
    hidden: int
    hc: int
    hc_width: int
    kd: int
    vd: int
    gdn_key_heads: int
    gdn_key_dim: int
    gdn_value_heads: int
    gdn_value_dim: int
    heads: int
    kv_heads: int
    head_dim: int
    index_heads: int
    index_dim: int
    q_width: int
    kv_width: int
    iq_width: int
    ple_width: int
    top_k: int
    two_kd: int
    qkv_width: int
    gdn_conv_len: int
    ple_conv_len: int
    qsa_scale: float
    ple_init_ctx: tuple
    gqa_group: int
    ngram_size: int
    embed_row_bytes: int

    @classmethod
    def from_spec(cls, spec) -> "Geometry":
        kd = spec.gdn_key_heads * spec.gdn_key_dim
        vd = spec.gdn_value_heads * spec.gdn_value_dim
        return cls(
            hidden=spec.hidden_size, hc=spec.hc_count, hc_width=spec.hc_count * spec.hidden_size,
            kd=kd, vd=vd, gdn_key_heads=spec.gdn_key_heads, gdn_key_dim=spec.gdn_key_dim,
            gdn_value_heads=spec.gdn_value_heads, gdn_value_dim=spec.gdn_value_dim,
            heads=spec.num_attention_heads, kv_heads=spec.num_key_value_heads,
            head_dim=spec.head_dim, index_heads=spec.indexer_heads,
            index_dim=spec.indexer_head_dim,
            q_width=2 * spec.num_attention_heads * spec.head_dim,
            kv_width=spec.num_key_value_heads * spec.head_dim,
            iq_width=spec.indexer_heads * spec.indexer_head_dim,
            ple_width=spec.ple_embed_dim, top_k=spec.top_k,
            two_kd=2 * kd, qkv_width=2 * kd + vd,
            gdn_conv_len=spec.conv_kernel - 1,
            ple_conv_len=(spec.ple_conv_kernel - 1) * spec.ngram_size,
            qsa_scale=spec.head_dim ** -0.5,
            ple_init_ctx=(spec.ngram_eos,) * (spec.ngram_size - 1),
            gqa_group=spec.num_attention_heads // spec.num_key_value_heads,
            ngram_size=spec.ngram_size, embed_row_bytes=2 * spec.hidden_size)


# --- the loader proxy -----------------------------------------------------------------
class CountingLoader:
    """A delegating proxy of a `Qwen4Loader` that counts the reads the engine must not make."""

    def __init__(self, loader):
        self._loader = loader
        self.counts = {"read_records": 0, "read_layer": 0, "read_chunk": 0,
                       "load_ngram_table": 0, "embedding_rows": 0}
        self.ids_per_call: list[int] = []
        self.record_bytes_seen = 0
        self.embedding_row_count = 0
        self._unique_ids: set[int] = set()

    def read_records(self, record_ids):
        ids = list(record_ids)
        self.counts["read_records"] += 1
        self.ids_per_call.append(len(ids))
        self._unique_ids.update(int(i) for i in ids)
        rows = self._loader.read_records(ids)
        self.record_bytes_seen += int(np.asarray(rows).nbytes)
        return rows

    def read_layer(self, layer):
        self.counts["read_layer"] += 1
        return self._loader.read_layer(layer)

    def read_chunk(self, chunk):
        self.counts["read_chunk"] += 1
        return self._loader.read_chunk(chunk)

    def load_ngram_table(self):
        self.counts["load_ngram_table"] += 1
        return self._loader.load_ngram_table()

    def embedding_rows(self, token_ids):
        ids = list(token_ids)
        self.counts["embedding_rows"] += 1
        self.embedding_row_count += len(ids)
        return self._loader.embedding_rows(ids)

    def summary(self) -> dict:
        return {"calls": dict(self.counts), "read_records_ids_per_call": list(self.ids_per_call),
                "read_records_bytes": self.record_bytes_seen,
                "unique_records": len(self._unique_ids),
                "embedding_row_count": self.embedding_row_count}

    def unique_records(self) -> int:
        """The number of distinct record ids this process read from the artifact."""
        return len(self._unique_ids)

    def chunks_touched(self, chunk_bytes=qwen4_artifact.CHUNK_BYTES) -> int:
        """The number of distinct `experts.bin` chunks the read record ids span."""
        return len({qwen4_artifact.chunk_of(self._loader.spec, rid, chunk_bytes)[0]
                    for rid in self._unique_ids})

    def __getattr__(self, name):
        return getattr(self._loader, name)


# --- the expert pool ------------------------------------------------------------------
class ExpertPool:
    """A bounded LRU of expert records over one int32 `[records, record_words]` buffer.

    `top_k <= group_experts <= num_experts` and `group_experts <= records <=
    qwen4_artifact.num_records(spec)`: a layer can hold all its experts resident and every
    record of the artifact is reachable. Every miss is exactly one
    `loader.read_records([rid])` call."""

    def __init__(self, loader, spec, *, records: int, group_experts: int, alloc, write):
        limit = qwen4_artifact.num_records(spec)
        if not spec.top_k <= group_experts <= spec.num_experts:
            raise ValueError(f"pool bounds: need top_k {spec.top_k} <= group_experts "
                             f"{group_experts} <= num_experts {spec.num_experts}")
        if not group_experts <= records <= limit:
            raise ValueError(f"pool bounds: need group_experts {group_experts} <= records "
                             f"{records} <= num_records {limit}")
        self.loader = loader
        self.spec = spec
        self.records = int(records)
        self.group_experts = int(group_experts)
        self._write = write
        self.buffer = alloc(self.records, spec.expert_record.bytes_total // 4)
        self._lru: OrderedDict = OrderedDict()
        self._free = list(range(self.records))
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._record_reads = 0
        self._layer_resident: dict[int, int] = {}
        self._max_layer_resident = 0
        self._max_call_experts = 0

    def ensure(self, layer: int, experts) -> dict:
        wanted = sorted({int(e) for e in experts})
        self._max_call_experts = max(self._max_call_experts, len(wanted))
        if len(wanted) > self.group_experts:
            raise ValueError(f"{len(wanted)} distinct experts in one call, "
                             f"group_experts is {self.group_experts}")
        layer = int(layer)
        for e in wanted:
            key = (layer, e)
            if key in self._lru:
                self._lru.move_to_end(key)
                self._hits += 1
        for e in wanted:
            key = (layer, e)
            if key in self._lru:
                continue
            if self._free:
                slot = self._free.pop()
            else:
                (ev_layer, _ev_expert), slot = self._lru.popitem(last=False)
                self._layer_resident[ev_layer] = self._layer_resident.get(ev_layer, 0) - 1
                self._evictions += 1
            words = self.loader.read_records([self.loader.record_id(layer, e)])[0]
            self._write(self.buffer, slot, words)
            self._lru[key] = slot
            self._layer_resident[layer] = self._layer_resident.get(layer, 0) + 1
            self._misses += 1
            self._record_reads += 1
        self._max_layer_resident = max(self._max_layer_resident,
                                       self._layer_resident.get(layer, 0))
        return {e: self._lru[(layer, e)] for e in wanted}

    def observed(self) -> dict:
        """The per-layer distinct-expert evidence the judge checks against `group_experts`:
        the most distinct experts any one layer call asked for, recorded before the bound is
        enforced so that dropping the bound shows up here."""
        return {"max_call_experts": self._max_call_experts, "group_experts": self.group_experts,
                "records": self.records}

    def counters(self) -> dict:
        return {"hits": self._hits, "misses": self._misses, "evictions": self._evictions,
                "record_reads": self._record_reads,
                "record_bytes": self._record_reads * self.spec.expert_record.bytes_total,
                "max_layer_resident": self._max_layer_resident}


def row_groups(ids_host, max_experts: int) -> list:
    """Consecutive rows `(start, end, experts)` whose expert union is at most `max_experts`."""
    ids_host = np.asarray(ids_host)
    groups = []
    start = 0
    union: set = set()
    for row in range(ids_host.shape[0]):
        experts = {int(e) for e in ids_host[row]}
        if row > start and len(union | experts) > max_experts:
            groups.append((start, row, tuple(sorted(union))))
            start = row
            union = set()
        union |= experts
    if ids_host.shape[0]:
        groups.append((start, ids_host.shape[0], tuple(sorted(union))))
    return groups


def slot_matrix(ids_host, mapping: dict, start: int, end: int) -> np.ndarray:
    """int32 `[end - start, top_k]`: the pool slot of every routed expert of rows `[start, end)`."""
    ids_host = np.asarray(ids_host)
    rows = [[mapping[int(e)] for e in row] for row in ids_host[start:end]]
    return np.ascontiguousarray(np.array(rows, dtype=np.int32).reshape(end - start,
                                                                       ids_host.shape[1]))


# --- ledger and trace ---------------------------------------------------------------------
_DELTA_KEYS = ("hits", "misses", "evictions", "record_reads", "record_bytes")


class ReadLedger:
    """What the loop read: the load, then one entry per forward chunk. No time field."""

    def __init__(self):
        self.load = None
        self.entries: list[dict] = []

    def add_load(self, table_bytes: int, resident_bytes: int) -> None:
        self.load = {"table_bytes": int(table_bytes), "resident_bytes": int(resident_bytes)}

    def add_forward(self, kind: str, pos: int, tokens: int, before: dict, after: dict,
                    embed_rows: int, embed_row_bytes: int) -> None:
        entry = {"kind": kind, "pos": int(pos), "tokens": int(tokens)}
        for key in _DELTA_KEYS:
            entry[key] = int(after[key]) - int(before[key])
        entry["max_layer_resident"] = int(after["max_layer_resident"])
        entry["embed_rows"] = int(embed_rows)
        entry["embed_bytes"] = int(embed_rows) * int(embed_row_bytes)
        self.entries.append(entry)

    def to_json(self) -> dict:
        return {"load": self.load, "entries": [dict(e) for e in self.entries]}


class TraceBuffer:
    """Per-chunk host arrays of a capture, joined into a point 3 `Trace`."""

    def __init__(self):
        self._hidden: list[list] = []
        self._mixer: list = []
        self._logits: list = []
        self._router: list[list] = []

    def add_chunk(self, hidden_layers, mixer, logits, router_layers) -> None:
        self._hidden.append([np.array(h, dtype=np.float64) for h in hidden_layers])
        self._mixer.append(np.array(mixer, dtype=np.float64))
        self._logits.append(np.array(logits, dtype=np.float64))
        self._router.append([np.array(r, dtype=np.int64) for r in router_layers])

    def build(self, ids) -> Trace:
        if not self._mixer:
            raise ValueError("no chunk was captured")
        layers = len(self._hidden[0])
        hidden = [np.concatenate([chunk[l] for chunk in self._hidden], axis=0)
                  for l in range(layers)]
        router = [np.sort(np.concatenate([chunk[l] for chunk in self._router], axis=0), axis=1)
                  for l in range(layers)]
        return Trace(ids=[int(t) for t in ids], hidden=hidden,
                     mixer=np.concatenate(self._mixer, axis=0),
                     logits=np.concatenate(self._logits, axis=0), router=router)


# --- memory arithmetic -------------------------------------------------------------------------
def cache_bytes(spec, window: int) -> int:
    """QSA caches of every attention layer at `window` positions: main K/V pages, the
    compressed indexer pages, the raw-key ring and the rotary table."""
    layers = len(spec.attn_layers)
    pages = -(-window // QSA_PAGE)
    main = pages * QSA_PAGE * spec.num_key_value_heads * 2 * spec.head_dim * 2
    comp_rows = max(-(-window // spec.indexer_ratio), QSA_MIN_COLUMNS)
    comp = -(-comp_rows // QSA_COMP_PAGE) * QSA_COMP_PAGE * spec.indexer_head_dim * 2
    ring = 2 * QSA_RING * spec.indexer_head_dim * 2
    cos_sin = window * spec.rotary_dim * 2
    return layers * (main + comp + ring + cos_sin)


def state_bytes(spec) -> int:
    """GDN recurrent states in fp32 plus the GDN and PLE conv states in bf16."""
    gdn = len(spec.gdn_layers) * spec.gdn_value_heads * spec.gdn_key_dim * spec.gdn_value_dim * 4
    channels = 2 * spec.gdn_key_heads * spec.gdn_key_dim + spec.gdn_value_heads * spec.gdn_value_dim
    conv = 2 * (len(spec.gdn_layers) * (spec.conv_kernel - 1) * channels
                + (spec.ple_conv_kernel - 1) * spec.ngram_size * spec.hc_count * spec.hidden_size)
    return gdn + conv


def need_bytes(spec, *, window: int, pool_records: int, prefill_chunk: int,
               runtime_bytes: int = RUNTIME_ALLOWANCE_BYTES) -> dict:
    """The declared memory of one run. `load_phase` holds the table twice (host image plus
    device copy). `serve_phase` is an upper bound: it keeps `embed_tokens.weight` inside the
    residents and counts its `transient`, although the engine reads embedding rows per call and
    never loads that tensor whole (about 2.03 GiB over); `peak_bytes` is the load phase either
    way."""
    sizes = {"I32": 4, "BF16": 2, "I64": 8}
    table = qwen4_artifact.ngram_total_bytes(spec)
    residents = qwen4_artifact.resident_data_bytes(spec)
    transient = max(sizes[dtype] * int(np.prod(shape, dtype=np.int64))
                    for dtype, shape in qwen4_artifact.resident_file_keys(spec).values())
    pool = pool_records * spec.expert_record.bytes_total
    caches = cache_bytes(spec, window)
    states = state_bytes(spec)
    workspace = prefill_chunk * spec.top_k * (spec.moe_intermediate * 2 + spec.hidden_size * 4)
    load_phase = 2 * table + runtime_bytes
    serve_phase = (table + residents + transient + pool + caches + states + workspace
                   + runtime_bytes)
    return {"table": table, "residents": residents, "transient": transient, "pool": pool,
            "caches": caches, "states": states, "workspace": workspace,
            "runtime": runtime_bytes, "load_phase": load_phase, "serve_phase": serve_phase,
            "peak_bytes": max(load_phase, serve_phase)}


# --- guards ---------------------------------------------------------------------------------
def gtt_used_mib(drm_root=DRM_ROOT) -> int:
    """Sum of `card*/device/mem_info_gtt_used` in MiB; an unreadable card counts 0."""
    total = 0
    root = Path(drm_root)
    try:
        cards = sorted(root.glob("card*"))
    except OSError:
        return 0
    for card in cards:
        try:
            total += int((card / "device" / "mem_info_gtt_used").read_text().strip()) >> 20
        except (OSError, ValueError):
            pass
    return total


class NeighborGuard(pack_qwen4.MemoryGuard):
    """The packer's `MemoryGuard` plus the neighbor GTT limit of the Q7 tool: the GTT used by
    all cards must stay at or under baseline plus slack."""

    def __init__(self, meminfo_path, floor: int = pack_qwen4.DM12_FLOOR_BYTES,
                 budget: int = pack_qwen4.PACK_BUDGET_BYTES, *, drm_root=DRM_ROOT,
                 baseline_mib: int = NEIGHBOR_BASELINE_GTT_MIB,
                 slack_mib: int = NEIGHBOR_SLACK_MIB, own_device_mib: int = 0):
        super().__init__(meminfo_path, floor, budget)
        self.drm_root = drm_root
        self.baseline_mib = baseline_mib
        self.slack_mib = slack_mib
        # The engine's own device-side footprint (table, residents, caches,
        # states, pool) lives in the same GTT accounting the neighbor uses, so
        # the limit covers baseline + slack + this declared footprint. The Q7
        # tool keeps the default 0: its workload holds no engine table.
        self.own_device_mib = own_device_mib

    @property
    def gtt_limit_mib(self) -> int:
        return self.baseline_mib + self.slack_mib + self.own_device_mib

    def preflight(self) -> int:
        free = pack_qwen4.read_mem_available(self.meminfo_path)
        gtt = gtt_used_mib(self.drm_root)
        ok_mem = pack_qwen4.memory_decide(free, self.floor, self.budget)
        ok_gtt = gtt <= self.gtt_limit_mib
        self.events.append({"stage": "preflight", "free_bytes": free, "gtt_mib": gtt,
                            "ok": ok_mem and ok_gtt})
        if not ok_mem:
            raise pack_qwen4.PackRefused(
                f"MemAvailable {free} B does not cover the {self.floor} B floor plus the "
                f"{self.budget} B budget")
        if not ok_gtt:
            raise pack_qwen4.PackRefused(
                f"neighbor GTT {gtt} MiB is over the {self.gtt_limit_mib} MiB limit")
        return free

    def checkpoint(self, stage: str) -> int:
        free = pack_qwen4.read_mem_available(self.meminfo_path)
        gtt = gtt_used_mib(self.drm_root)
        ok_mem = free >= self.floor
        ok_gtt = gtt <= self.gtt_limit_mib
        self.events.append({"stage": stage, "free_bytes": free, "gtt_mib": gtt,
                            "ok": ok_mem and ok_gtt})
        if not ok_mem:
            raise pack_qwen4.PackCut(
                f"cut at {stage}: MemAvailable {free} B is under the {self.floor} B floor")
        if not ok_gtt:
            raise pack_qwen4.PackCut(
                f"cut at {stage}: neighbor GTT {gtt} MiB is over the {self.gtt_limit_mib} MiB limit")
        return free


def engine_guard(meminfo_path, need: dict, *, drm_root=DRM_ROOT) -> NeighborGuard:
    """The engine's guard: floor `DM12_FLOOR_BYTES`, budget the declared peak, and a GTT
    limit that covers the engine's own declared device footprint on top of the neighbor."""
    own = (need["table"] + need["residents"] + need["pool"] + need["caches"]
           + need["states"]) >> 20
    return NeighborGuard(meminfo_path, pack_qwen4.DM12_FLOOR_BYTES, need["peak_bytes"],
                         drm_root=drm_root, own_device_mib=own)

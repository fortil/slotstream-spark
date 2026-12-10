"""Bookkeeping of the Qwen4 serving loop: geometry, pool, ledger, memory arithmetic, guards.

numpy only. The pool tests run on a fake loader with the real record size, so a miss moves
a real-sized record and the counters are checked against an independent replay.
"""
import ast
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import pack_qwen4, qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from slotstream_spark.runtime import qwen4_runtime as rt

ROOT = Path(__file__).resolve().parents[3]
WORDS = QWEN4.expert_record.bytes_total // 4


class FakeLoader:
    """Records the calls and fills each record with its id."""

    spec = QWEN4

    def __init__(self):
        self.calls = []
        self.seen = []

    def record_id(self, layer, expert):
        return layer * QWEN4.num_experts + expert

    def read_records(self, ids):
        ids = list(ids)
        self.calls.append(len(ids))
        out = np.zeros((len(ids), WORDS), dtype=np.int32)
        for i, rid in enumerate(ids):
            out[i, :] = rid
        return out

    def read_layer(self, layer):
        self.seen.append("read_layer")
        return np.zeros((1, 1))

    def read_chunk(self, chunk):
        self.seen.append("read_chunk")
        return np.zeros((1, 1))

    def load_ngram_table(self):
        self.seen.append("load_ngram_table")
        return np.zeros((1, 1))

    def embedding_rows(self, ids):
        self.seen.append("embedding_rows")
        return np.zeros((len(list(ids)), 2), dtype=np.uint16)

    def resident_affine(self, name):
        self.seen.append("resident_affine")
        return "ra"

    def resident_bf16(self, name):
        self.seen.append("resident_bf16")
        return "bf"

    def hash_buffers(self):
        self.seen.append("hash_buffers")
        return {}

    def close(self):
        self.seen.append("close")


def _alloc(records, words):
    return np.zeros((records, words), dtype=np.int32)


def _write(buffer, slot, words):
    buffer[slot, :] = words


def _pool(loader, records=12, group=9):
    return rt.ExpertPool(loader, QWEN4, records=records, group_experts=group, alloc=_alloc,
                         write=_write)


def test_geometry_of_qwen4():
    g = rt.Geometry.from_spec(QWEN4)
    assert (g.hc_width, g.kd, g.vd, g.q_width, g.kv_width, g.iq_width, g.ple_width) == \
        (8192, 2048, 4096, 8192, 512, 512, 2048)
    assert g.two_kd == 4096 and g.qkv_width == 8192
    assert g.gdn_conv_len == QWEN4.conv_kernel - 1
    assert g.ple_conv_len == (QWEN4.ple_conv_kernel - 1) * QWEN4.ngram_size
    assert g.qsa_scale == QWEN4.head_dim ** -0.5
    assert g.ple_init_ctx == (QWEN4.ngram_eos,) * (QWEN4.ngram_size - 1)
    assert g.gqa_group == QWEN4.num_attention_heads // QWEN4.num_key_value_heads


def test_backend_ops_and_ops_used_shape():
    assert len(rt.BACKEND_OPS) == 29 and len(set(rt.BACKEND_OPS)) == 29
    assert len(rt.QWEN4_OPS_USED) == 18 and len(set(rt.QWEN4_OPS_USED)) == 18


@pytest.mark.parametrize("records, group", [(12, 7), (8, 9), (10241, 256), (256, 257), (300, 301)])
def test_pool_bound_refusals(records, group):
    # top_k 8, num_experts 256, num_records 10,240: need 8 <= group <= 256 and
    # group <= records <= 10,240.
    with pytest.raises(ValueError):
        rt.ExpertPool(FakeLoader(), QWEN4, records=records, group_experts=group, alloc=_alloc,
                      write=_write)


def test_pool_accepts_the_bounds():
    pool = rt.ExpertPool(FakeLoader(), QWEN4, records=8, group_experts=8, alloc=_alloc,
                         write=_write)
    assert pool.buffer.shape == (8, WORDS)
    full = rt.ExpertPool(FakeLoader(), QWEN4, records=10240, group_experts=256, alloc=_alloc,
                         write=_write)
    assert full.buffer.shape == (10240, WORDS)
    with pytest.raises(ValueError):
        rt.ExpertPool(FakeLoader(), QWEN4, records=10241, group_experts=256, alloc=_alloc,
                      write=_write)
    with pytest.raises(ValueError):
        rt.ExpertPool(FakeLoader(), QWEN4, records=10240, group_experts=257, alloc=_alloc,
                      write=_write)


def test_pool_group_limit():
    pool = rt.ExpertPool(FakeLoader(), QWEN4, records=12, group_experts=9, alloc=_alloc,
                         write=_write)
    with pytest.raises(ValueError):
        pool.ensure(0, range(10))


def test_every_requested_expert_resident_with_distinct_slots():
    loader = FakeLoader()
    pool = rt.ExpertPool(loader, QWEN4, records=12, group_experts=9, alloc=_alloc, write=_write)
    mapping = pool.ensure(3, [200, 4, 77, 9, 10, 11, 12, 13])
    assert sorted(mapping) == sorted({200, 4, 77, 9, 10, 11, 12, 13})
    assert len(set(mapping.values())) == len(mapping)
    for e, slot in mapping.items():
        assert pool.buffer[slot, 0] == loader.record_id(3, e)


def _replay(trace, records):
    lru = OrderedDict()
    free = list(range(records))
    hits = misses = evictions = 0
    best = 0
    for layer, experts in trace:
        wanted = sorted(set(experts))
        for e in wanted:
            if (layer, e) in lru:
                lru.move_to_end((layer, e))
                hits += 1
        for e in wanted:
            if (layer, e) in lru:
                continue
            if free:
                slot = free.pop()
            else:
                _, slot = lru.popitem(last=False)
                evictions += 1
            lru[(layer, e)] = slot
            misses += 1
        best = max(best, sum(1 for (l, _) in lru if l == layer))
    return {"hits": hits, "misses": misses, "evictions": evictions, "record_reads": misses,
            "record_bytes": misses * QWEN4.expert_record.bytes_total, "max_layer_resident": best}


def test_lru_counters_match_an_independent_replay():
    rng = np.random.default_rng(7)
    trace = []
    for _ in range(80):
        layer = int(rng.integers(0, 4))
        count = int(rng.integers(1, 6))
        trace.append((layer, [int(e) for e in rng.integers(0, 14, size=count)]))
    loader = FakeLoader()
    pool = _pool(loader, records=12, group=9)
    for layer, experts in trace:
        pool.ensure(layer, experts)
    assert pool.counters() == _replay(trace, 12)
    assert all(n == 1 for n in loader.calls)
    assert len(loader.calls) == pool.counters()["record_reads"]


def _replay_layer_resident(trace, records):
    lru = OrderedDict()
    free = list(range(records))
    resident = {}
    for layer, experts in trace:
        for e in sorted(set(experts)):
            if (layer, e) in lru:
                lru.move_to_end((layer, e))
        for e in sorted(set(experts)):
            if (layer, e) in lru:
                continue
            if free:
                slot = free.pop()
            else:
                (ev_layer, _ev_expert), slot = lru.popitem(last=False)
                resident[ev_layer] = resident.get(ev_layer, 0) - 1
            lru[(layer, e)] = slot
            resident[layer] = resident.get(layer, 0) + 1
    return resident


@pytest.mark.parametrize("records, group, layers, span", [
    (12, 9, 4, 14),          # partial pool with evictions
    (256, 256, 1, 256),      # one full layer resident: max_layer_resident reaches 256
])
def test_layer_resident_counter_matches_an_independent_replay(records, group, layers, span):
    rng = np.random.default_rng(11)
    trace = []
    for _ in range(120):
        layer = int(rng.integers(0, layers))
        count = int(rng.integers(1, 6))
        trace.append((layer, [int(e) for e in rng.integers(0, span, size=count)]))
    pool = _pool(FakeLoader(), records=records, group=group)
    for layer, experts in trace:
        pool.ensure(layer, experts)
    assert pool._layer_resident == _replay_layer_resident(trace, records)
    assert pool.counters()["max_layer_resident"] == _replay(trace, records)["max_layer_resident"]


def test_counting_loader_unique_records_and_chunks_touched():
    from slotstream_spark.model.families import qwen4_artifact
    spy = FakeLoader()
    counting = rt.CountingLoader(spy)
    per_chunk = QWEN4.records_per_chunk(qwen4_artifact.CHUNK_BYTES)
    ids = [c * per_chunk for c in range(25)]
    ids += [0, ids[-1]]     # duplicates change nothing
    counting.read_records(ids)
    assert counting.unique_records() == 25
    assert counting.chunks_touched() == 25
    expected = {qwen4_artifact.chunk_of(QWEN4, rid)[0] for rid in ids}
    assert counting.chunks_touched() == len(expected)
    assert counting.summary()["unique_records"] == 25
    assert counting.record_bytes_seen == 27 * QWEN4.expert_record.bytes_total


def test_counting_loader_one_id_per_call_and_delegation():
    spy = FakeLoader()
    counting = rt.CountingLoader(spy)
    pool = rt.ExpertPool(counting, QWEN4, records=12, group_experts=9, alloc=_alloc,
                         write=_write)
    pool.ensure(1, [1, 2, 3, 4])
    pool.ensure(1, [3, 4, 5])
    assert counting.counts["read_records"] == 5
    assert set(counting.ids_per_call) == {1}
    assert counting.counts["read_layer"] == 0 and counting.counts["read_chunk"] == 0
    counting.resident_affine("a")
    counting.resident_bf16("b")
    counting.hash_buffers()
    counting.close()
    assert counting.spec is QWEN4
    assert counting.record_id(1, 2) == spy.record_id(1, 2)
    assert spy.seen == ["resident_affine", "resident_bf16", "hash_buffers", "close"]
    counting.embedding_rows([1, 2, 3])
    counting.read_layer(0)
    counting.read_chunk(0)
    counting.load_ngram_table()
    assert counting.counts["embedding_rows"] == 1 and counting.embedding_row_count == 3
    assert counting.counts["read_layer"] == 1 and counting.counts["read_chunk"] == 1
    assert counting.counts["load_ngram_table"] == 1
    assert counting.summary()["calls"]["read_records"] == 5


def test_row_groups_and_slot_matrix():
    rng = np.random.default_rng(3)
    ids = np.array([sorted(rng.choice(10, size=3, replace=False)) for _ in range(20)],
                   dtype=np.int64)
    groups = rt.row_groups(ids, 5)
    assert groups[0][0] == 0 and groups[-1][1] == 20
    for (s, e, experts), nxt in zip(groups, groups[1:] + [None]):
        assert e > s
        assert len(experts) <= 5
        assert experts == tuple(sorted({int(x) for x in ids[s:e].reshape(-1)}))
        if nxt is not None:
            assert nxt[0] == e
            union = {int(x) for x in ids[s:e + 1].reshape(-1)}
            assert len(union) > 5
    start, end, experts = groups[0]
    mapping = {e: 100 + i for i, e in enumerate(experts)}
    m = rt.slot_matrix(ids, mapping, start, end)
    assert m.dtype == np.int32 and m.flags["C_CONTIGUOUS"] and m.shape == (end - start, 3)
    for r in range(end - start):
        assert [int(x) for x in m[r]] == [mapping[int(e)] for e in ids[start + r]]


def test_classify_tile_failure():
    for exc in (ValueError("x"), TypeError("x"), AssertionError("x"),
                RuntimeError("Q7 undecided: no block_m argument"),
                type("OutOfMemoryError", (RuntimeError,), {})("HIP out of memory")):
        assert rt.classify_tile_failure(exc) is False
    for name in ("CompilationError", "OutOfResources"):
        cls = type(name, (Exception,), {"__module__": "triton.compiler.errors"})
        assert rt.classify_tile_failure(cls("boom")) is True
    assert rt.classify_tile_failure(RuntimeError("HIP error: invalid configuration argument"))
    assert not rt.classify_tile_failure(RuntimeError("something else"))


def test_ledger_invariants_and_no_time_keys():
    pool = _pool(FakeLoader())
    before = pool.counters()
    pool.ensure(0, [1, 2, 3])
    after = pool.counters()
    ledger = rt.ReadLedger()
    ledger.add_load(10, 20)
    ledger.add_forward("prefill", 0, 3, before, after, 3, 4096)
    entry = ledger.to_json()["entries"][0]
    assert entry["record_bytes"] == entry["record_reads"] * 2_555_904
    assert entry["misses"] == entry["record_reads"] == 3
    text = repr(ledger.to_json()).lower()
    keys = set(entry) | set(ledger.to_json()["load"])
    for bad in ("time", "second", "_ms", "_us", "latency", "throughput"):
        assert not any(bad in k for k in keys), bad
    assert "second" not in text


def test_need_bytes_exact_figures():
    need = rt.need_bytes(QWEN4, window=32768, pool_records=128, prefill_chunk=256)
    assert need == {
        "table": 16_640_372_736, "residents": 3_518_491_160, "transient": 1_017_118_720,
        "pool": 327_155_712, "caches": 734_044_160, "states": 64_536_576,
        "workspace": 18_874_368, "runtime": 6_442_450_944, "load_phase": 39_723_196_416,
        "serve_phase": 28_763_044_376, "peak_bytes": 39_723_196_416}
    assert need["caches"] == (qwen4.kv_bytes_per_position() * 32768 + qwen4.indexer_bytes(32768)
                              + 10 * (32768 * 64 * 2 + 2 * 8 * 128 * 2))
    assert need["states"] == qwen4.gdn_state_bytes() + qwen4.conv_state_bytes()
    assert rt.RUNTIME_ALLOWANCE_BYTES == qwen4._RUNTIME_BYTES


def test_qsa_constants_equal_vendored_defaults():
    tree = ast.parse((ROOT / "slotstream_spark/kernels/vendored.py").read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id in ("page", "comp_page", "ring") \
                and isinstance(node.value, ast.Constant):
            found[node.target.id] = node.value.value
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "MIN_COLUMNS":
            found["MIN_COLUMNS"] = node.value.value
    assert found == {"page": rt.QSA_PAGE, "comp_page": rt.QSA_COMP_PAGE, "ring": rt.QSA_RING,
                     "MIN_COLUMNS": rt.QSA_MIN_COLUMNS}


def _meminfo(tmp_path, nbytes, name="meminfo"):
    path = tmp_path / name
    path.write_text(f"MemTotal: 1 kB\nMemAvailable: {nbytes // 1024} kB\n")
    return path


def _drm(tmp_path, *mib, name="drm"):
    root = tmp_path / name
    for i, value in enumerate(mib):
        dev = root / f"card{i}" / "device"
        dev.mkdir(parents=True)
        (dev / "mem_info_gtt_used").write_text(str(value << 20))
    return root


def test_engine_guard_memavailable(tmp_path):
    need = rt.need_bytes(QWEN4, window=32768, pool_records=128, prefill_chunk=256)
    floor, peak = pack_qwen4.DM12_FLOOR_BYTES, need["peak_bytes"]
    drm = _drm(tmp_path, 100)
    low = rt.engine_guard(_meminfo(tmp_path, floor + peak - 1024, "low"), need, drm_root=drm)
    with pytest.raises(pack_qwen4.PackRefused) as e:
        low.preflight()
    assert e.value.exit_code == 75
    ok = rt.engine_guard(_meminfo(tmp_path, floor + peak, "ok"), need, drm_root=drm)
    assert ok.preflight() == floor + peak
    assert ok.events[-1]["gtt_mib"] == 100
    cut = rt.engine_guard(_meminfo(tmp_path, floor - 1024, "cut"), need, drm_root=drm)
    with pytest.raises(pack_qwen4.PackCut) as e:
        cut.checkpoint("table")
    assert e.value.exit_code == 76


def test_neighbor_gtt_guard(tmp_path):
    limit = rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB
    ample = _meminfo(tmp_path, 200 << 30)
    at = rt.NeighborGuard(ample, pack_qwen4.DM12_FLOOR_BYTES, 4 << 30,
                          drm_root=_drm(tmp_path, limit - 10, 10, name="at"))
    at.preflight()
    at.checkpoint("x")
    over = rt.NeighborGuard(ample, pack_qwen4.DM12_FLOOR_BYTES, 4 << 30,
                            drm_root=_drm(tmp_path, limit - 10, 11, name="over"))
    with pytest.raises(pack_qwen4.PackRefused) as e:
        over.preflight()
    assert e.value.exit_code == 75
    with pytest.raises(pack_qwen4.PackCut) as e:
        over.checkpoint("forward@0")
    assert e.value.exit_code == 76
    assert rt.gtt_used_mib(tmp_path / "missing") == 0
    missing = rt.NeighborGuard(ample, pack_qwen4.DM12_FLOOR_BYTES, 4 << 30,
                               drm_root=tmp_path / "missing")
    assert missing.preflight() > 0


def test_engine_guard_covers_own_device_gtt(tmp_path):
    need = rt.need_bytes(QWEN4, window=32768, pool_records=128, prefill_chunk=256)
    own = (need["table"] + need["residents"] + need["pool"] + need["caches"]
           + need["states"]) >> 20
    drm = _drm(tmp_path / "cool", rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB + 100)
    guard = rt.engine_guard(_meminfo(tmp_path, 200 << 30), need, drm_root=drm)
    assert guard.gtt_limit_mib == rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB + own
    # between the neighbor-only limit and the own-footprint limit the run proceeds:
    # the engine's own table lives in this accounting and must not trip the guard.
    guard.preflight()
    guard.checkpoint("table")
    hot = rt.engine_guard(_meminfo(tmp_path, 200 << 30), need,
                          drm_root=_drm(tmp_path / "hot", guard.gtt_limit_mib + 1))
    with pytest.raises(pack_qwen4.PackRefused) as e:
        hot.preflight()
    assert e.value.exit_code == 75


def test_resident_name_equals_weights_name():
    weights = Qwen4RefWeights.__new__(Qwen4RefWeights)
    for layer, suffix in ((None, "embed_tokens.weight"), (3, "self_attn.q_proj.weight"),
                          (None, "lm_head.weight"), (39, "mlp.gate.weight")):
        assert rt.resident_name(layer, suffix) == weights.name(layer, suffix)


def test_trace_buffer_sorts_router_and_joins_chunks():
    buf = rt.TraceBuffer()
    for n in (2, 3):
        buf.add_chunk([np.ones((n, 4))] * 2, np.ones((n, 2)), np.ones((n, 5)),
                      [np.array([[3, 1]] * n)] * 2)
    trace = buf.build([1, 2, 3, 4, 5])
    assert trace.logits.shape == (5, 5) and len(trace.hidden) == 2
    assert trace.router[0].tolist() == [[1, 3]] * 5

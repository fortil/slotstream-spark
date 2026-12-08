"""The shared gate helpers: scoring maths, the engine configuration, the gate's own GTT numbers
against the shipped guard, the explicit neighbor preflight, sub-block scoring against one-shot
logits, greedy generation against `engine.generate`, and the tiny twin engine opening."""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import pack_qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.runtime import qwen4_backend_np as bnp
from slotstream_spark.runtime import qwen4_runtime as rt
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import qwen4_gate_common as gc  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30


@pytest.fixture(scope="module", autouse=True)
def _env():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def _meminfo(tmp_path, gib, name="meminfo"):
    path = tmp_path / name
    path.write_text(f"MemTotal: 1 kB\nMemAvailable: {int(gib * GIB) // 1024} kB\n")
    return str(path)


def _drm(tmp_path, mib, name="drm"):
    dev = tmp_path / name / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(mib << 20))
    return str(tmp_path / name)


def _engine(art, backend=None, *, pool=3, group=3, chunk=64):
    loader = Qwen4Loader(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    return Qwen4Engine(backend or bnp.Ref64Backend(), loader, pool_records=pool,
                       group_experts=group, prefill_chunk=chunk, block_m=8), loader


def test_score_rows_against_a_naive_float64_reference_across_a_chunk_boundary():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((7, 50)).astype(np.float32) * 5
    targets = rng.integers(0, 50, 7)
    nll, arg = gc.score_rows(logits, targets, chunk=3)
    x = logits.astype(np.float64)
    want = np.array([np.log(np.exp(r).sum()) - r[t] for r, t in zip(x, targets)])
    assert np.allclose(nll, want, atol=1e-12) and arg.tolist() == x.argmax(axis=1).tolist()
    assert nll.dtype == np.float64 and arg.dtype == np.int64


def test_score_rows_ties_go_to_the_lower_id():
    logits = np.zeros((2, 6), dtype=np.float32)
    logits[0, [2, 4]] = 1.0
    logits[1, :] = 3.0
    _, arg = gc.score_rows(logits, [0, 0])
    assert arg.tolist() == [2, 0]


def test_engine_config():
    assert gc.engine_config(QWEN4) == {"pool_records": 255, "group_experts": 255,
                                       "prefill_chunk": 1024}
    cfg = gc.engine_config(SPEC)
    assert (cfg["pool_records"], cfg["group_experts"], cfg["prefill_chunk"]) == (3, 3, 64)


def test_gate_footprint_and_limit_differ_from_the_shipped_guard(tmp_path):
    need = gc.need_for(QWEN4)
    assert need["peak_bytes"] == 39_723_196_416 and need["serve_phase"] == 29_144_267_288
    assert gc.gate_own_device_mib(QWEN4, need) == 23_644
    guard = gc.gate_guard(_meminfo(tmp_path, 64), need, QWEN4, _drm(tmp_path, 1000))
    assert guard.gtt_limit_mib == 35_074 + 4_538 + 23_644 == 63_256
    shipped = rt.need_bytes(QWEN4, window=32768, pool_records=255, prefill_chunk=2048)
    assert rt.engine_guard("/dev/null", shipped).gtt_limit_mib == 60_220 != guard.gtt_limit_mib
    assert guard.floor == pack_qwen4.DM12_FLOOR_BYTES and guard.budget == need["peak_bytes"]


def test_neighbor_preflight_accepts_39612_and_refuses_39613(tmp_path):
    assert gc.NEIGHBOR_LIMIT_MIB == 39_612
    events = []
    assert gc.neighbor_preflight(_drm(tmp_path, 39_612, "a"), events) == 39_612
    assert events == [{"stage": "neighbor-preflight", "gtt_mib": 39_612, "ok": True}]
    with pytest.raises(pack_qwen4.PackRefused) as e:
        gc.neighbor_preflight(_drm(tmp_path, 39_613, "b"), events)
    assert e.value.exit_code == 75 and events[-1]["ok"] is False


def test_plan_blocks():
    assert gc.plan_blocks(2048, 1024) == [1024, 1024]
    assert gc.plan_blocks(1025, 1024) == [1023, 2]
    assert gc.plan_blocks(1, 1024) == [1] and gc.plan_blocks(2, 1024) == [2]
    for n in range(2, 2101):
        blocks = gc.plan_blocks(n, 1024)
        assert sum(blocks) == n and 1 not in blocks and max(blocks) <= 1024
    with pytest.raises(ValueError):
        gc.plan_blocks(5, 2)


@pytest.mark.parametrize("n,sub", [(40, 16), (33, 16), (17, 16), (64, 64), (9, 16)])
def test_score_sequence_equals_one_shot_prefill_logits(art, n, sub):
    rng = np.random.default_rng(n)
    ids = [int(t) for t in rng.integers(0, 94, n)]
    engine, loader = _engine(art)
    try:
        want_logits = engine.prefill(ids)
        want_nll, want_arg = gc.score_rows(want_logits[:-1], ids[1:])
        released = []
        nll, arg = gc.score_sequence(engine, ids, sub=sub, release=lambda: released.append(1))
        assert released == [1] and nll.shape == (n - 1,)
        assert np.allclose(nll, want_nll, rtol=1e-9, atol=1e-9)
        assert arg.tolist() == want_arg.tolist()
        if n > sub:                           # the cross-block row keeps its target
            assert np.isclose(nll[sub - 1 - (1 if n % sub == 1 else 0)],
                              want_nll[sub - 1 - (1 if n % sub == 1 else 0)], rtol=1e-9)
        with pytest.raises(ValueError):
            gc.score_sequence(engine, ids, sub=65)
    finally:
        loader.close()


@pytest.mark.parametrize("stop", [None, (), (94, 95)])
def test_greedy_generate_equals_engine_generate(art, stop):
    ids = [7, 3, 41, 12, 88, 5, 60, 22, 9, 31, 64, 17, 2, 5, 33, 8, 9]
    engine, loader = _engine(art)
    try:
        want_tokens, want_info = engine.generate(ids, 6, stop_ids=stop)
        tokens, info = gc.greedy_generate(engine, ids, 6, stop, sub=5)
        assert tokens == want_tokens and info == want_info
        with pytest.raises(ValueError):
            gc.greedy_generate(engine, ids, 0, stop, sub=5)
    finally:
        loader.close()


def test_decided_block_m_equals_the_qwen4_ops_literal():
    text = (ROOT / "slotstream_spark/kernels/qwen4_ops.py").read_text()
    match = re.search(r"^QSA_BLOCK_M: int \| None = (\d+)", text, re.MULTILINE)
    assert match and gc.DECIDED_BLOCK_M == int(match.group(1)) == 8


def test_read_status(tmp_path):
    path = tmp_path / "status"
    path.write_text("Name:\tx\nVmHWM:\t 2000 kB\nVmRSS:\t 1500 kB\nRssAnon:\t 100 kB\n"
                    "RssFile:\t 1300 kB\nRssShmem:\t 100 kB\n")
    assert gc.read_status(path) == {"vm_hwm": 2000 * 1024, "vm_rss": 1500 * 1024,
                                    "rss_anon": 100 * 1024, "rss_file": 1300 * 1024,
                                    "rss_shmem": 100 * 1024}
    with pytest.raises(gc.Refused):
        gc.read_status(tmp_path / "missing")
    path.write_text("VmHWM: 1 kB\n")
    with pytest.raises(gc.Refused, match="lacks"):
        gc.read_status(path)


def _args(tmp_path, art, drm_mib=1000):
    status = tmp_path / "status"
    status.write_text("VmHWM: 10 kB\nVmRSS: 8 kB\nRssAnon: 1 kB\nRssFile: 6 kB\nRssShmem: 1 kB\n")
    oom = tmp_path / "oom"
    oom.write_text("0")
    return argparse.Namespace(
        artifact=art["dir"], out=str(tmp_path / "out"), backend="twin",
        meminfo=_meminfo(tmp_path, 64), drm_root=_drm(tmp_path, drm_mib), oom_path=str(oom),
        status_path=str(status), allow_buffered=True, no_verify=False)


def test_open_engine_builds_the_tiny_twin_with_torch_blocked(tmp_path, art):
    args = _args(tmp_path, art)
    engine, raw, counting, guard, need, env = gc.open_engine(args, SPEC, MODEL_CHUNK_BYTES, {})
    try:
        assert env["mode"] == "twin" and env["block_m"] == 8
        assert (tmp_path / "out" / "env.json").exists()
        assert engine.prefill_chunk == 64 and engine.pool.records == 3
        assert [e["stage"] for e in guard.events][:2] == ["neighbor-preflight", "preflight"]
        ids = [7, 3, 41, 12, 88, 5, 60, 22, 9, 31, 64, 17]
        nll, arg = gc.score_sequence(engine, ids, sub=5)
        assert np.isfinite(nll).all() and nll.shape == (len(ids) - 1,)
        load = gc.mark_load_done(args.status_path, "twin")
        assert load == {"host_hwm_bytes": 10 * 1024, "device_max_reserved_bytes": 0}
        sample = gc.host_sample(guard, args.status_path, "twin")
        assert set(sample) == {"free_bytes", "gtt_mib", "vm_rss_bytes", "device_reserved_bytes"}
        block = gc.memory_block(args, need, guard, "twin", load)
        assert block["gtt_limit_mib"] == guard.gtt_limit_mib and block["guard"]["all_ok"]
        assert block["guard"]["preflight_gtt_mib"] == 1000
        assert block["declared"]["allowance"] == need["runtime"]
        led = gc.ledger_summary(engine, counting)
        assert led["ledger_equals_loader"] and led["record_reads"] > 0
    finally:
        engine.close()
        raw.close()


def test_open_engine_refuses_with_75_before_opening_the_loader(tmp_path, art, monkeypatch):
    args = _args(tmp_path, art, drm_mib=39_613)

    def boom(*a, **k):
        raise AssertionError("the loader was opened")
    monkeypatch.setattr(gc, "Qwen4Loader", boom)
    with pytest.raises(pack_qwen4.PackRefused) as e:
        gc.open_engine(args, SPEC, MODEL_CHUNK_BYTES, {})
    assert e.value.exit_code == 75
    assert e.value.guard_events[0]['stage'] == 'neighbor-preflight'


def test_open_engine_refuses_torch_without_torch(tmp_path, art):
    args = _args(tmp_path, art)
    args.backend = "torch"
    with pytest.raises(gc.Refused, match="torch is not importable"):
        gc.open_engine(args, SPEC, MODEL_CHUNK_BYTES, {})

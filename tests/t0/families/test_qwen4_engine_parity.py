"""The serving loop against the point 3 fp64 reference engine (tiny fixture, numpy backends).

`Ref64Backend` must equal `Qwen4RefEngine` to 1e-12 at every layer, the mixer and the logits,
across chunk splits, incremental runs, pool sizes and greedy decoding; `TwinBackend` is judged
by the point 3 tiers. The fail-closed Q7 and tile checks pin that nothing mutates before a
refusal.
"""
import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_parity
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.runtime import qwen4_backend_np as bnp
from slotstream_spark.runtime import qwen4_runtime as rt
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine, TileError
from stub_qwen4_oracle import stub_dump
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact

LIMIT = 1e-12


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module", autouse=True)
def _gfx_key():
    mp = pytest.MonkeyPatch()
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def reference(art):
    engine = Qwen4RefEngine.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                                 allow_buffered=True, verify_hashes=False,
                                 cache_residents=True)
    yield engine
    engine.close()


_OPEN = []


def make_engine(art, backend=None, *, pool=3, group=2, block_m=8, **kw):
    spec = art["spec"]
    loader = Qwen4Loader(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    _OPEN.append(loader)
    return Qwen4Engine(backend or bnp.Ref64Backend(), loader, pool_records=pool,
                       group_experts=group, block_m=block_m, **kw)


@pytest.fixture(scope="module", autouse=True)
def _close_loaders():
    yield
    for loader in _OPEN:
        loader.close()


@pytest.fixture(scope="module")
def engine(art):
    return make_engine(art)


def _assert_trace_equal(got, want, limit=LIMIT):
    assert len(got.hidden) == len(want.hidden)
    for l, (a, b) in enumerate(zip(got.hidden, want.hidden)):
        assert _rel(a, b) <= limit, f"layer {l}"
    assert _rel(got.mixer, want.mixer) <= limit
    assert _rel(got.logits, want.logits) <= limit
    for a, b in zip(got.router, want.router):
        assert np.array_equal(a, b)


def test_teacher_forced_trace_equals_the_reference(engine, reference):
    logits, trace = engine.prefill(MODEL_PROMPT, capture=True)
    _, want = reference.prefill(MODEL_PROMPT, capture=True)
    _assert_trace_equal(trace, want)
    assert _rel(logits, want.logits) <= LIMIT
    assert engine.pos == len(MODEL_PROMPT)


@pytest.fixture(scope="module")
def stub_pair(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("engine-stub")
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16")
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32")
    spec = art["spec"]
    bf = qwen4_parity.load_dump(bf16, spec, dtype="bfloat16", artifact_dir=art["dir"])
    fp = qwen4_parity.load_dump(fp32, spec, dtype="float32", artifact_dir=art["dir"])
    return {"bf16": bf, "fp32": fp, "limits": qwen4_parity.derive_limits(bf, fp)}


def _trace_dict(trace):
    return {"logits": trace.logits, "hidden": trace.hidden, "mixer": trace.mixer,
            "router": trace.router}


def test_ref64_passes_the_point3_tiers(engine, stub_pair):
    _, trace = engine.prefill(MODEL_PROMPT, capture=True)
    report = qwen4_parity.compare(_trace_dict(trace), stub_pair["fp32"], stub_pair["limits"])
    assert report["verdict"] == "PASS", report
    strict = qwen4_parity.compare(_trace_dict(trace), stub_pair["fp32"], stub_pair["limits"],
                                  strict_fp32=1e-4)
    assert strict["verdict"] == "PASS" and strict["strict"]["pass"] is True


@pytest.mark.parametrize("chunk", [1, 3, 4, 5, 13])
def test_prefill_chunks_equal_one_chunk(art, reference, chunk):
    eng = make_engine(art, prefill_chunk=chunk)
    _, trace = eng.prefill(MODEL_PROMPT, capture=True)
    _, want = reference.prefill(MODEL_PROMPT, capture=True)
    _assert_trace_equal(trace, want)
    assert eng.pos == len(MODEL_PROMPT)
    kinds = [e["kind"] for e in eng.ledger.entries]
    assert len(kinds) == -(-len(MODEL_PROMPT) // chunk)


@pytest.mark.parametrize("prefix", [5, 6, 7])
def test_incremental_equals_the_reference(engine, reference, prefix):
    engine.prefill(MODEL_PROMPT[:prefix])
    reference.prefill(MODEL_PROMPT[:prefix])
    for token in MODEL_PROMPT[prefix:]:
        got = engine.decode_step(token)
        want = reference.decode_step(token)
        assert _rel(got, want) <= LIMIT
    assert engine.pos == len(MODEL_PROMPT)


def _reference_greedy(reference, prompt, max_new):
    """Greedy decoding from the reference's own `prefill` and `decode_step`.

    `Qwen4RefEngine.generate` takes `np.argmax(logits[-1])` on the 1-D row `decode_step`
    returns, which is a scalar, so every decode token comes out 0 (a point 3 defect outside
    this point's allowlist). The loop here applies the argmax to the row itself."""
    logits = reference.prefill(list(prompt))
    tokens = [int(np.argmax(logits[-1]))]
    while len(tokens) < max_new:
        tokens.append(int(np.argmax(reference.decode_step(tokens[-1]))))
    return tokens


def test_generate_equals_the_reference(engine, reference):
    tokens, info = engine.generate(MODEL_PROMPT, 6, stop_ids=())
    assert tokens == _reference_greedy(reference, MODEL_PROMPT, 6)
    assert info == {"prompt_tokens": len(MODEL_PROMPT), "new_tokens": 6, "stopped_on": None}
    first, _ = reference.generate(MODEL_PROMPT, 1)
    assert tokens[:1] == first
    # the default stop ids are the spec's eos ids, as in the reference
    spec = engine.spec
    stopped, stop_info = engine.generate(MODEL_PROMPT, 6)
    if stop_info["stopped_on"] is not None:
        assert stop_info["stopped_on"] in spec.eos_ids and stopped[-1] == stop_info["stopped_on"]


def test_generate_fixed_length_ignores_eos(engine):
    seen = []
    tokens, info = engine.generate(MODEL_PROMPT, 6, stop_ids=(), on_logits=seen.append)
    assert len(tokens) == 6 and info["stopped_on"] is None and len(seen) == 6


def test_pool_sizes_give_identical_logits_with_different_misses(art):
    a = make_engine(art, pool=3, group=2)
    b = make_engine(art, pool=3, group=3)
    la = a.prefill(MODEL_PROMPT)
    lb = b.prefill(MODEL_PROMPT)
    assert _rel(la, lb) <= LIMIT
    assert a.pool.counters()["misses"] != b.pool.counters()["misses"]
    assert a.pool.counters()["max_layer_resident"] < art["spec"].num_experts


def _fresh(eng):
    st = eng.state
    assert eng.pos == 0
    assert all(not a.any() for a in st.gdn_conv.values())
    assert all(not a.any() for a in st.gdn_state.values())
    assert not st.ple_conv.any()
    assert all(c.k.shape[1] == 0 and c.pooled.shape[0] == 0 and c.raw.shape[0] == 0
               for c in st.qsa.values())
    assert eng.ledger.entries == []


def test_block_m_none_refuses_before_any_change(art, reference):
    eng = make_engine(art, block_m=None)
    with pytest.raises(RuntimeError, match="Q7 undecided"):
        eng.forward(MODEL_PROMPT)
    _fresh(eng)


@pytest.mark.parametrize("bad", [0, 7, 128])
def test_invalid_tile_refuses_before_any_change(art, reference, bad):
    eng = make_engine(art, block_m=bad)
    with pytest.raises(ValueError, match="block_m must be a power of two"):
        eng.forward(MODEL_PROMPT)
    _fresh(eng)
    eng.block_m = 8
    eng.prefill_chunk = 5
    _, trace = eng.prefill(MODEL_PROMPT, capture=True)
    _, want = reference.prefill(MODEL_PROMPT, capture=True)
    _assert_trace_equal(trace, want)


class _Raising(bnp.Ref64Backend):
    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def qsa_attend(self, *args, **kw):
        raise self.exc


@pytest.mark.parametrize("exc", [TileError("compile failed"), ValueError("v"), TypeError("t"),
                                 AssertionError("a"), RuntimeError("Q7 undecided: x")])
def test_backend_exceptions_pass_through_unchanged(art, exc):
    eng = make_engine(art, _Raising(exc))
    with pytest.raises(type(exc)) as e:
        eng.forward(MODEL_PROMPT)
    assert e.value is exc
    assert isinstance(e.value, TileError) == isinstance(exc, TileError)


def test_single_token_prefill_at_pos_zero_is_prefill(art):
    eng = make_engine(art)
    eng.prefill(MODEL_PROMPT[:1])
    assert [e["kind"] for e in eng.ledger.entries] == ["prefill"]
    eng.decode_step(MODEL_PROMPT[1])
    assert [e["kind"] for e in eng.ledger.entries] == ["prefill", "decode"]


def test_window_and_vocab_refusals_leave_state_untouched(art):
    eng = make_engine(art, window=8)
    with pytest.raises(ValueError, match="window"):
        eng.forward(MODEL_PROMPT)
    _fresh(eng)
    with pytest.raises(ValueError, match="outside"):
        eng.forward([1, 2, art["spec"].vocab_size])
    _fresh(eng)
    with pytest.raises(ValueError):
        eng.forward([])
    _fresh(eng)


def test_pool_bounds_are_enforced_by_the_engine(art):
    with pytest.raises(ValueError):
        make_engine(art, pool=13, group=4)
    with pytest.raises(ValueError):
        make_engine(art, pool=6, group=5)


def test_full_pool_matches_bounded_pool_bit_for_bit(art):
    spec = art["spec"]
    bounded = make_engine(art, pool=3, group=2)
    want = bounded.prefill(MODEL_PROMPT)
    loader = Qwen4Loader(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    _OPEN.append(loader)
    counting = rt.CountingLoader(loader)
    full = Qwen4Engine(bnp.Ref64Backend(), counting, pool_records=12, group_experts=4,
                       block_m=8)
    got = full.prefill(MODEL_PROMPT)
    assert _rel(got, want) <= LIMIT
    counters = full.pool.counters()
    assert counters["evictions"] == 0
    assert counters["misses"] == counters["record_reads"] == counting.unique_records()
    full.prefill(MODEL_PROMPT)
    again = full.pool.counters()
    assert again["misses"] == counters["misses"]
    assert again["record_reads"] == counters["record_reads"]
    assert again["hits"] > counters["hits"]
    assert full.pool.counters()["max_layer_resident"] == spec.num_experts
    twin_full = make_engine(art, bnp.TwinBackend(), pool=12, group=4)
    twin_bounded = make_engine(art, bnp.TwinBackend(), pool=3, group=2)
    assert np.array_equal(twin_full.prefill(MODEL_PROMPT), twin_bounded.prefill(MODEL_PROMPT))


def test_engine_never_reads_whole_layers(art):
    loader = Qwen4Loader(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                         allow_buffered=True)
    _OPEN.append(loader)
    counting = rt.CountingLoader(loader)
    eng = Qwen4Engine(bnp.Ref64Backend(), counting, pool_records=3, group_experts=2, block_m=8)
    eng.prefill(MODEL_PROMPT)
    assert counting.counts["read_layer"] == 0 and counting.counts["read_chunk"] == 0
    assert set(counting.ids_per_call) == {1}
    assert counting.counts["read_records"] == eng.pool.counters()["record_reads"]


# --- the twin backend: the point 3 default tier, strict tier fails ---------------------------------------
@pytest.fixture(scope="module")
def twin_engine(art):
    return make_engine(art, bnp.TwinBackend(), pool=3, group=3)


# Argmax binding of the twin and GPU tiers (plan D7, steps 6a, 6c and 9): ONE engine-independent
# rule. The constant is frozen by this plan from the window-1 measurement record
# (db/records/measurements/familias-qwen4-host-window1.md, the real bf16-vs-fp32 spread of the
# tiny fixture); it is never derived from a run of the engine under test.
FROZEN_SPREAD = 0.0088


def _thresholds(fp32_logits):
    fp = np.asarray(fp32_logits, dtype=np.float64)
    return fp, 2.0 * FROZEN_SPREAD * np.abs(fp).max(axis=1)


def _decisive_positions(fp32_logits):
    """Decisive: the stub fp32 top-1 margin exceeds 2 * FROZEN_SPREAD * max|fp32 row|."""
    fp, thr = _thresholds(fp32_logits)
    top2 = np.sort(fp, axis=1)
    return [int(p) for p in np.nonzero(top2[:, -1] - top2[:, -2] > thr)[0]]


def _bind_argmax(engine_top, fp32_logits):
    """Exact on decisive positions (non-empty set); graded elsewhere: the engine token must be
    one of the oracle candidates within the same threshold of the oracle top-1."""
    fp, thr = _thresholds(fp32_logits)
    engine_top = np.asarray(engine_top)
    decisive = _decisive_positions(fp32_logits)
    assert decisive, "no decisive position"
    oracle_top = np.argmax(fp, axis=1)
    for p in range(fp.shape[0]):
        if p in decisive:
            assert engine_top[p] == oracle_top[p], f"decisive position {p}"
        else:
            gap = fp[p, oracle_top[p]] - fp[p, engine_top[p]]
            assert gap <= thr[p], f"non-decisive position {p}: gap {gap:.4f} over {thr[p]:.4f}"
    return decisive


def test_twin_teacher_forced_default_tier_passes_and_strict_fails(twin_engine, stub_pair):
    _, trace = twin_engine.prefill(MODEL_PROMPT, capture=True)
    fp32 = stub_pair["fp32"].logits
    decisive = _bind_argmax(np.argmax(trace.logits, axis=1), fp32)
    assert decisive == _decisive_positions(fp32)
    # strength pin: the decisive set may not silently shrink below the plan's
    # floor (13 of the 14 MODEL_PROMPT positions); non-emptiness alone would
    # let a one-position set pass every argmax bind.
    assert len(decisive) >= len(MODEL_PROMPT) - 2
    limits = {**stub_pair["limits"], "decisive_positions": decisive}
    report = qwen4_parity.compare(_trace_dict(trace), stub_pair["fp32"], limits)
    assert report["verdict"] == "PASS", report
    strict = qwen4_parity.compare(_trace_dict(trace), stub_pair["fp32"], limits,
                                  strict_fp32=1e-4)
    assert strict["verdict"] == "FAIL" and strict["first_failure"] == "strict", strict


def test_twin_incremental_default_tier(art, twin_engine, tmp_path_factory):
    root = tmp_path_factory.mktemp("twin-incremental")
    spec = art["spec"]
    dumps = {}
    for dtype, name in (("bfloat16", "bf16"), ("float32", "fp32")):
        path = stub_dump(art, MODEL_PROMPT, root / name, dtype=dtype, mode="incremental",
                         prefix=5)
        dumps[name] = qwen4_parity.load_dump(path, spec, dtype=dtype, artifact_dir=art["dir"])
    limits = qwen4_parity.derive_limits(dumps["bf16"], dumps["fp32"])
    twin_engine.prefill(MODEL_PROMPT[:5])
    rows = [twin_engine.decode_step(t)[None, :] for t in MODEL_PROMPT[5:]]
    trace = {"logits": np.vstack(rows), "hidden": None, "mixer": None, "router": None}
    decisive = _bind_argmax(np.argmax(trace["logits"], axis=1), dumps["fp32"].logits)
    limits = {**limits, "decisive_positions": decisive}
    report = qwen4_parity.compare(trace, dumps["fp32"], limits)
    assert report["verdict"] == "PASS", report


def test_twin_decode_greedy_teacher_forced(art, twin_engine, tmp_path_factory):
    """`tokens[i]` is predicted at position `len(MODEL_PROMPT) - 1 + i`.

    The stub pair has `routing_bar == 1.0` and understated noise (the oracle copies the same
    fp64 router into both dumps), so this binds argmax with the engine-independent rule
    (exact on decisive generated positions, graded elsewhere) and does not claim to calibrate
    real bf16 accumulation."""
    tokens, _ = twin_engine.generate(MODEL_PROMPT, 6, stop_ids=())
    assert len(tokens) == 6
    ids = MODEL_PROMPT + tokens[:-1]
    root = tmp_path_factory.mktemp("twin-greedy")
    spec = art["spec"]
    dumps = {}
    for dtype, name in (("bfloat16", "bf16"), ("float32", "fp32")):
        path = stub_dump(art, ids, root / name, dtype=dtype)
        dumps[name] = qwen4_parity.load_dump(path, spec, dtype=dtype, artifact_dir=art["dir"])
    first = len(MODEL_PROMPT) - 1
    oracle = dumps["fp32"].logits[first:first + 6]
    assert oracle.shape[0] == 6
    _bind_argmax(np.array(tokens), oracle)


def test_twin_tile_sizes_give_bitwise_equal_logits(art):
    a = make_engine(art, bnp.TwinBackend(), pool=3, group=3, block_m=8)
    b = make_engine(art, bnp.TwinBackend(), pool=3, group=3, block_m=16)
    la = a.prefill(MODEL_PROMPT[:9])
    lb = b.prefill(MODEL_PROMPT[:9])
    assert np.array_equal(la, lb)


def test_twin_block_m_none_raises_the_q7_error(art):
    eng = make_engine(art, bnp.TwinBackend(), pool=3, group=3, block_m=None)
    with pytest.raises(RuntimeError, match="Q7 undecided"):
        eng.forward(MODEL_PROMPT)
    assert eng.pos == 0

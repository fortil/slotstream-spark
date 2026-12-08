"""The window GPU battery of the Qwen4 serving loop (HIP or CUDA only, never on the Mac).

Part one checks the three torch ops this point appended to `qwen4_ops` at Qwen4 shapes, each
against the fp64 reference with a negative control. Part two runs the engine on the tiny
fixture through `TorchBackend` under ONE binding policy: finite logits; teacher-forced top-1
agreement at `top1_floor`; argmax agreement on a non-empty set of decisive positions; the
ledger and pool invariants. Per-layer `rel_l2`, `e_k <= L_k` and routing agreement are printed
as INFO and never asserted: the stub limits come from an oracle that rounds only its final
arrays, so they are a proxy that real bf16 accumulation does not follow.

The argmax bind is engine-independent (plan D7, steps 6a, 6c, 9): a position is decisive when
the stub fp32 top-1 margin exceeds 2 * 0.0088 * max|fp32 row|, with 0.0088 frozen from the
window-1 measurement record and never taken from a run of the engine under test. The engine
must match the oracle argmax exactly on every decisive position (a non-empty set) and, on
the others, must pick a candidate within the same threshold of the oracle top-1. By the
triangle inequality a margin over twice the largest engine-vs-fp32 difference makes the argmax
match a tautology, which is why the threshold cannot come from the engine.
"""
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from slotstream_spark.kernels import layout, qwen4_ops  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_parity  # noqa: E402
from slotstream_spark.model.families import qwen4_ref_ops as ops  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.runtime import qwen4_backend_torch as bt  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine  # noqa: E402
from stub_qwen4_oracle import stub_dump  # noqa: E402
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = tomllib.loads((ROOT / "slotstream_spark/config/numeric_contract.toml").read_text())
REL_L2_MAX = CONTRACT["ops"]["rel_l2_max"]
CONTROL_MIN = CONTRACT["ops"]["control_min_ratio"]
TOP1_FLOOR = CONTRACT["logits"]["top1_floor"]
DEV = "cuda"


@pytest.fixture(scope="module", autouse=True)
def _neighbor_guard():
    """MemAvailable and the neighbor GTT, before anything touches the device."""
    qwen4_runtime.NeighborGuard("/proc/meminfo", floor=pack_qwen4.DM12_FLOOR_BYTES,
                                budget=4 << 30).preflight()


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _bf16(arr):
    return torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(torch.bfloat16).to(DEV)


def _host64(tensor):
    return tensor.float().cpu().numpy().astype(np.float64)


# --- the three appended torch ops ------------------------------------------------------------
@pytest.mark.parametrize("dilation", [1, 3])
def test_causal_conv_silu_qwen4(dilation):
    rng = np.random.default_rng(10 + dilation)
    c, k = 8192, 4
    taps = _bf16(rng.standard_normal((c, k)) * 0.5)
    state = torch.zeros(((k - 1) * dilation, c), dtype=torch.bfloat16, device=DEV)
    state64 = np.zeros(tuple(state.shape))
    taps64 = _host64(taps)
    for t in (5, 1):
        x = _bf16(rng.standard_normal((t, c)))
        full = torch.cat([state, x], 0)
        y, new = qwen4_ops.causal_conv_silu(x, state, taps, dilation)
        conv64, state64 = ops.causal_conv(_host64(x), state64, taps64, dilation)
        want = ops.silu(conv64)
        assert y.is_contiguous() and tuple(y.shape) == (t, c)
        assert _rel(_host64(y), want) <= REL_L2_MAX
        assert torch.equal(new, full[-((k - 1) * dilation):])
        state = new
    other = 3 if dilation == 1 else 1
    wrong_state = torch.zeros(((k - 1) * other, c), dtype=torch.bfloat16, device=DEV)
    x = _bf16(rng.standard_normal((5, c)))
    zero64 = np.zeros(((k - 1) * dilation, c))
    right, _ = ops.causal_conv(_host64(x), zero64, taps64, dilation)
    y_wrong, _ = qwen4_ops.causal_conv_silu(x, wrong_state, taps, other)
    assert _rel(_host64(y_wrong), ops.silu(right)) > CONTROL_MIN * REL_L2_MAX


def test_gdn_gates_qwen4():
    rng = np.random.default_rng(20)
    b = _bf16(rng.standard_normal((7, 32)))
    a = _bf16(rng.standard_normal((7, 32)))
    a_log = _bf16(np.log(rng.uniform(1.0, 16.0, 32)))
    dt_bias = _bf16(1.0 + 0.1 * rng.standard_normal(32))
    beta, g = qwen4_ops.gdn_gates(b, a, a_log, dt_bias)
    assert _rel(_host64(beta), ops.sigmoid(_host64(b))) <= 1e-6
    want_g = ops.gdn_decay(_host64(a), _host64(a_log), _host64(dt_bias))
    assert _rel(_host64(g), want_g) <= 1e-6
    _, g_no_bias = qwen4_ops.gdn_gates(b, a, a_log, torch.zeros_like(dt_bias))
    assert _rel(_host64(g_no_bias), want_g) > 0.1


def test_ple_gated_qwen4():
    rng = np.random.default_rng(30)
    kn = _bf16(rng.standard_normal((5, 4 * 2048)))
    qn = _bf16(rng.standard_normal((5, 4 * 2048)))
    value = _bf16(rng.standard_normal((5, 2048)))
    got = qwen4_ops.ple_gated(kn, qn, value, spec=QWEN4)
    k64 = _host64(kn).reshape(5, 4, 2048)
    q64 = _host64(qn).reshape(5, 4, 2048)
    v64 = _host64(value)
    want = (ops.sigmoid(ops.ple_gate(k64, q64)) * v64[:, None, :]).reshape(5, -1)
    assert tuple(got.shape) == (5, 4 * 2048)
    assert _rel(_host64(got), want) <= REL_L2_MAX
    dot = (k64 * q64).sum(-1, keepdims=True) / np.sqrt(2048)
    unsigned = (ops.sigmoid(np.sqrt(np.maximum(np.abs(dot), 1e-6))) * v64[:, None, :]).reshape(5, -1)
    assert _rel(unsigned, want) > CONTROL_MIN * REL_L2_MAX


# --- the engine on the tiny fixture ------------------------------------------------------------------
@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def stub(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("gpu-stub")
    spec = art["spec"]
    out = {}
    for dtype, name in (("bfloat16", "bf16"), ("float32", "fp32")):
        path = stub_dump(art, MODEL_PROMPT, root / name, dtype=dtype)
        out[name] = qwen4_parity.load_dump(path, spec, dtype=dtype, artifact_dir=art["dir"])
    out["limits"] = qwen4_parity.derive_limits(out["bf16"], out["fp32"])
    return out


_LOADERS = []


@pytest.fixture(scope="module", autouse=True)
def _close(art):
    yield
    for loader in _LOADERS:
        loader.close()


def _engine(art, *, block_m=8):
    loader = Qwen4Loader(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                         allow_buffered=True)
    _LOADERS.append(loader)
    return Qwen4Engine(bt.TorchBackend(DEV), loader, pool_records=3, group_experts=3,
                       block_m=block_m)


FROZEN_SPREAD = 0.0088  # window-1 measurement record, familias-qwen4-host-window1


def _thresholds(fp32_logits):
    fp = np.asarray(fp32_logits, dtype=np.float64)
    return fp, 2.0 * FROZEN_SPREAD * np.abs(fp).max(axis=1)


def _decisive_positions(fp32_logits):
    fp, thr = _thresholds(fp32_logits)
    top2 = np.sort(fp, axis=1)
    return [int(p) for p in np.nonzero(top2[:, -1] - top2[:, -2] > thr)[0]]


def _bind_argmax(engine_top, fp32_logits):
    """Exact on decisive positions (non-empty set); graded on the rest."""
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


def _bind(logits, fp32, *, top1=True):
    """The one binding policy."""
    logits = np.asarray(logits, dtype=np.float64)
    assert np.isfinite(logits).all()
    engine_top = np.argmax(logits, axis=1)
    _bind_argmax(engine_top, fp32)
    if top1:
        oracle_top = np.argmax(np.asarray(fp32), axis=1)
        agreement = float(np.mean(engine_top == oracle_top))
        assert agreement >= TOP1_FLOOR, f"top-1 agreement {agreement:.3f} under {TOP1_FLOOR}"


def _ledger_invariants(eng):
    counters = eng.pool.counters()
    assert counters["record_bytes"] == counters["record_reads"] * QWEN4.expert_record.bytes_total
    assert counters["misses"] == counters["record_reads"]
    assert counters["max_layer_resident"] < eng.spec.num_experts


@pytest.mark.parametrize("block_m", [8, 16])
def test_engine_tiny_teacher_forced(art, stub, block_m):
    eng = _engine(art, block_m=block_m)
    _, trace = eng.prefill(MODEL_PROMPT, capture=True)
    _bind(trace.logits, stub["fp32"].logits)
    _ledger_invariants(eng)
    report = qwen4_parity.compare(
        {"logits": trace.logits, "hidden": trace.hidden, "mixer": trace.mixer,
         "router": trace.router}, stub["fp32"], stub["limits"])
    print(f"INFO block_m={block_m} stub-tier report: {report}")


def test_engine_tiny_incremental(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("gpu-incremental")
    spec = art["spec"]
    path = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32", mode="incremental",
                     prefix=5)
    fp32 = qwen4_parity.load_dump(path, spec, dtype="float32", artifact_dir=art["dir"])
    eng = _engine(art)
    eng.prefill(MODEL_PROMPT[:5])
    rows = [eng.decode_step(t)[None, :] for t in MODEL_PROMPT[5:]]
    _bind(np.vstack(rows), fp32.logits, top1=False)
    _ledger_invariants(eng)


def test_engine_tiny_greedy_teacher_forced(art, tmp_path_factory):
    """`tokens[i]` is predicted at position `len(MODEL_PROMPT) - 1 + i`."""
    eng = _engine(art)
    rows = []
    tokens, _ = eng.generate(MODEL_PROMPT, 6, stop_ids=(), on_logits=lambda r: rows.append(np.array(r)))
    assert len(tokens) == 6 and len(rows) == 6
    root = tmp_path_factory.mktemp("gpu-greedy")
    path = stub_dump(art, MODEL_PROMPT + tokens[:-1], root / "fp32", dtype="float32")
    fp32 = qwen4_parity.load_dump(path, art["spec"], dtype="float32", artifact_dir=art["dir"])
    first = len(MODEL_PROMPT) - 1
    oracle = fp32.logits[first:first + 6]
    assert oracle.shape[0] == 6
    _bind_argmax(np.array(tokens), oracle)


def test_engine_reads_q7_constant(art, monkeypatch):
    """No vendored kernel runs: both refusals fire before the first layer."""
    eng = _engine(art, block_m=None)
    monkeypatch.setattr(qwen4_ops, "QSA_BLOCK_M", None)
    with pytest.raises(RuntimeError, match="Q7 undecided"):
        eng.forward(MODEL_PROMPT)
    assert eng.pos == 0 and eng.ledger.entries == []
    monkeypatch.setattr(qwen4_ops, "QSA_BLOCK_M", 7)
    with pytest.raises(ValueError, match="block_m must be a power of two"):
        eng.forward(MODEL_PROMPT)
    assert eng.pos == 0 and eng.ledger.entries == []
    assert layout.qsa_block_m(eng.geo.gqa_group, 8) == 8


def test_engine_tiny_q7_tile_forward(art, monkeypatch):
    eng = _engine(art, block_m=None)
    monkeypatch.setattr(qwen4_ops, "QSA_BLOCK_M", 16)
    logits = eng.prefill(MODEL_PROMPT[:6])
    assert np.isfinite(logits).all() and eng.pos == 6


def test_engine_tiny_reset_state_in_place(art):
    eng = _engine(art)
    first = eng.prefill(MODEL_PROMPT)
    st = eng.state
    ids = {l: (id(c.main_kv), id(c.ring), id(c.comp)) for l, c in st.qsa.items()}
    eng.reset()
    assert eng.pos == 0
    assert {l: (id(c.main_kv), id(c.ring), id(c.comp)) for l, c in st.qsa.items()} == ids
    for cache in st.qsa.values():
        assert not cache.main_kv.any() and not cache.ring.any() and not cache.comp.any()
        assert cache.pos == 0 and cache.last is None
    for tensor in list(st.gdn_state.values()) + list(st.gdn_conv.values()) + [st.ple_conv]:
        assert not tensor.any()
    second = eng.prefill(MODEL_PROMPT)
    assert np.array_equal(first, second)


def test_engine_consumes_qwen4_ops(art, monkeypatch):
    counts = {}

    def spy(name, original):
        def wrapped(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return original(*args, **kwargs)
        return wrapped

    for name in qwen4_runtime.QWEN4_OPS_USED:
        monkeypatch.setattr(qwen4_ops, name, spy(name, getattr(qwen4_ops, name)))
    eng = _engine(art)
    eng.prefill(MODEL_PROMPT[:8])
    eng.decode_step(MODEL_PROMPT[8])
    missing = [n for n in qwen4_runtime.QWEN4_OPS_USED if counts.get(n, 0) < 1]
    assert not missing, f"never called: {missing}"

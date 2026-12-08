"""The two numpy backends of the serving loop against the point 3 fp64 engine (tiny fixture).

Ref64 is the independent fp64 composition (1e-12 against the reference engine); Twin runs the
point 5 twins and rounds to bf16, so it is judged by the contract limits. No torch.
"""
import ast
import inspect
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.kernels import qwen4_twin as twin
from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from slotstream_spark.runtime import qwen4_backend_np as bnp
from slotstream_spark.runtime import qwen4_runtime as rt
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = tomllib.loads((ROOT / "slotstream_spark/config/numeric_contract.toml").read_text())
REL_L2_MAX = CONTRACT["ops"]["rel_l2_max"]

EXPECTED_PARAMS = {
    "load": ["loader", "spec", "window", "guard", "ledger"],
    "new_state": [], "reset_state": ["st"],
    "pool_alloc": ["records", "words"], "pool_write": ["buffer", "slot", "words"],
    "embed": ["ids"], "streams": ["x"], "add": ["a", "b"], "cat": ["parts", "axis"],
    "linear": ["x", "layer", "suffix", "prefill"], "logits": ["x", "prefill"],
    "rms_norm": ["x", "layer", "suffix", "group"],
    "rms_norm_gated": ["x", "layer", "suffix", "gate"],
    "hc_mix": ["hyp", "layer", "prefix", "inject"], "hc_residual": ["hyp", "out", "inj"],
    "ple_rows": ["ngram_ids"], "ple_gated": ["key_normed", "query_normed", "value"],
    "causal_conv_silu": ["x", "st", "key", "layer", "suffix", "dilation"],
    "gdn_gates": ["b", "a", "layer"],
    "gdn": ["q", "k", "v", "g", "beta", "st", "layer", "decode"],
    "qsa_store": ["st", "layer", "qkv", "iq", "ik", "pos"],
    "qsa_attend": ["st", "layer", "q_idx", "q", "gate", "decode", "block_m"],
    "resolve_block_m": ["block_m"],
    "route": ["logits"], "ids_to_host": ["ids"],
    "routed": ["x", "slots_host", "weights", "buffer", "start", "end", "decode"],
    "shared_expert": ["x", "layer", "prefill"], "argmax": ["row"], "to_host": ["x"],
}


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
def env(art):
    spec = art["spec"]
    loader = Qwen4Loader(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    ref = bnp.Ref64Backend()
    ref.load(loader, spec, window=64)
    tw = bnp.TwinBackend()
    tw.load(loader, spec, window=64)
    weights = Qwen4RefWeights(loader, cache_residents=True)
    engine = Qwen4RefEngine(weights, window=64)
    yield {"spec": spec, "loader": loader, "ref": ref, "twin": tw, "engine": engine}
    loader.close()


def test_contract_parameter_names():
    for cls in (bnp.Ref64Backend, bnp.TwinBackend):
        for op in rt.BACKEND_OPS:
            params = [p for p in inspect.signature(getattr(cls, op)).parameters if p != "self"]
            assert params == EXPECTED_PARAMS[op], (cls.__name__, op)
    assert set(EXPECTED_PARAMS) == set(rt.BACKEND_OPS)


def test_ref64_linear_matches_the_adapter_exactly(env):
    ref, w = env["ref"], env["ref"].weights
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 2048))
    name = qwen4_artifact.PREFIX + "layers.0.linear_attn.in_proj_qkv.weight"
    assert np.array_equal(ref.linear(x, 0, "linear_attn.in_proj_qkv.weight", prefill=True),
                          w.matvec(name, x))
    raw = w.raw(qwen4_artifact.PREFIX + "layers.0.mlp.gate.weight")
    assert np.array_equal(ref.linear(x, 0, "mlp.gate.weight", prefill=True), x @ raw.T)


def test_twin_act_idempotent_and_bf16_exact(env):
    t = env["twin"]
    x = np.random.default_rng(2).standard_normal((4, 16)).astype(np.float32)
    once = t.act(x)
    assert np.array_equal(t.act(once), once)
    assert not (once.view(np.uint32) & np.uint32(0xFFFF)).any()


def _bf16(x):
    return twin.bf16_to_f32(twin.to_bf16_bits(np.asarray(x, dtype=np.float32)))


@pytest.mark.parametrize("layer, suffix", [(0, "linear_attn.in_proj_qkv.weight"),
                                           (0, "mlp.gate.weight"),
                                           (2, "self_attn.o_proj.weight")])
def test_twin_linear_against_fp64(env, layer, suffix):
    rng = np.random.default_rng(3)
    k = 4096 if suffix.startswith("self_attn.o_proj") else 2048
    kin = env["ref"].geo.heads * env["ref"].geo.head_dim if suffix.startswith("self_attn.o_proj") else 2048
    x = _bf16(rng.standard_normal((3, kin)))
    want = env["ref"].linear(x.astype(np.float64), layer, suffix, prefill=True)
    got = env["twin"].linear(x, layer, suffix, prefill=True)
    assert _rel(got, _bf16(want)) <= 1e-5
    assert _rel(got, want) <= 5e-3


def test_twin_logits_against_ref64(env):
    x = _bf16(np.random.default_rng(4).standard_normal((2, 2048)))
    want = env["ref"].logits(x.astype(np.float64), prefill=True)
    assert _rel(env["twin"].logits(x, prefill=True), want) <= 1e-6


def _filled_pool(env, layer=0):
    spec, loader = env["spec"], env["loader"]
    buf = np.zeros((spec.num_experts, spec.expert_record.bytes_total // 4), dtype=np.int32)
    for e in range(spec.num_experts):
        buf[e] = loader.read_records([loader.record_id(layer, e)])[0]
    return buf


def test_twin_routed_decode_and_group(env):
    spec, ref, tw = env["spec"], env["ref"], env["twin"]
    buf = _filled_pool(env)
    rng = np.random.default_rng(5)
    x = _bf16(rng.standard_normal((2, 2048)))
    logits = rng.standard_normal((2, spec.num_experts)).astype(np.float32)
    ids, weights = tw.route(logits)
    ref._route_ids = np.asarray(ids, dtype=np.int64)
    slots = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
    want = ref.routed(x.astype(np.float64), slots, weights.astype(np.float64), buf, 0, 2,
                      decode=False)
    one = tw.routed(x, slots[:1], weights, buf, 0, 1, decode=True)
    assert one.shape == (1, 2048)
    assert _rel(one, want[:1]) <= 1e-6
    pre1 = tw.routed(x, slots[:1], weights, buf, 0, 1, decode=False)
    assert pre1.shape == (1, 2048) and _rel(pre1, want[:1]) <= 1e-2
    group = tw.routed(x, slots, weights, buf, 0, 2, decode=False)
    assert group.shape == (2, 2048) and _rel(group, want) <= 1e-2
    wrong = np.ascontiguousarray((slots + 1) % spec.num_experts, dtype=np.int32)
    bad = tw.routed(x, wrong, weights, buf, 0, 2, decode=False)
    assert _rel(bad, want) > 0.1


def _qsa_path(backend, spec, x, block_m):
    st = backend.new_state()
    q = backend.linear(x, 2, "self_attn.q_proj.weight", prefill=True)
    k = backend.linear(x, 2, "self_attn.k_proj.weight", prefill=True)
    v = backend.linear(x, 2, "self_attn.v_proj.weight", prefill=True)
    qkv = backend.cat([q, k, v], -1)
    qk = backend.linear(x, 2, "self_attn.indexer.index_qk_proj.weight", prefill=True)
    geo = backend.geo
    q_idx, qq, gate = backend.qsa_store(st, 2, qkv, qk[:, :geo.iq_width], qk[:, geo.iq_width:], 0)
    out = backend.qsa_attend(st, 2, q_idx, qq, gate, decode=False, block_m=block_m)
    assert out.shape == (x.shape[0], geo.heads * geo.head_dim)
    return backend.linear(out, 2, "self_attn.o_proj.weight", prefill=True)


def test_qsa_path_against_the_reference_attention_layer(env):
    spec, engine = env["spec"], env["engine"]
    x = _bf16(np.random.default_rng(6).standard_normal((11, 2048)))
    engine.reset()
    want = engine._attn_layer(2, x.astype(np.float64))
    got_ref = _qsa_path(env["ref"], spec, x.astype(np.float64), 8)
    assert _rel(got_ref, want) <= 1e-12
    got_twin = _qsa_path(env["twin"], spec, x, 8)
    assert _rel(got_twin, want) <= REL_L2_MAX


def test_rms_norm_gated_takes_a_2d_gate_and_returns_2d(env):
    ref = env["ref"]
    rng = np.random.default_rng(7)
    geo = ref.geo
    x = rng.standard_normal((3, geo.gdn_value_heads, geo.gdn_value_dim))
    gate = rng.standard_normal((3, geo.vd))
    got = ref.rms_norm_gated(x, 0, "linear_attn.norm.weight", gate)
    assert got.shape == (3, geo.vd)
    w = ref.weights.raw(qwen4_artifact.PREFIX + "layers.0.linear_attn.norm.weight")
    from slotstream_spark.model.families import qwen4_ref_ops as ops
    want = ops.rms_norm_gated(x, w, gate.reshape(x.shape), env["spec"].rms_norm_eps).reshape(3, -1)
    assert np.array_equal(got, want)
    got_t = env["twin"].rms_norm_gated(_bf16(x), 0, "linear_attn.norm.weight", _bf16(gate))
    assert got_t.shape == (3, geo.vd) and _rel(got_t, want) <= 5e-2


def _q7_literal():
    tree = ast.parse((ROOT / "slotstream_spark/kernels/qwen4_ops.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) \
                and isinstance(node.exc.func, ast.Name) and node.exc.func.id == "RuntimeError":
            return node.exc.args[0].value
    raise AssertionError("no RuntimeError in qwen4_ops")


@pytest.mark.parametrize("name", ["ref", "twin"])
def test_resolve_block_m(env, name):
    backend = env[name]
    with pytest.raises(RuntimeError) as e:
        backend.resolve_block_m(None)
    assert str(e.value) == _q7_literal() == bnp.Q7_MESSAGE
    assert backend.resolve_block_m(8) == 8 and backend.resolve_block_m(16) == 16
    for bad in (0, 7, 128, 1):
        with pytest.raises(ValueError):
            backend.resolve_block_m(bad)


def test_numpy_modules_import_with_torch_blocked():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.modules['torch'] = None\n"
            "from slotstream_spark.runtime import qwen4_runtime, qwen4_backend_np\n"
            "print('ok')\n")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         cwd=ROOT, env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr

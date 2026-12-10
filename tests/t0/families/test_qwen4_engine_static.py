"""Static and fixture proofs that the serving loop consumes the verified pieces.

AST checks pin the import allowlists, the banned formula calls, the operator vetoes, the bulk-read
ban, the live `QSA_BLOCK_M` read and the timing ban. Fixture proofs back them: a spy pins the
per-layer op order and flags, and a poison test per consumed function proves the engine path
calls it (a private copy of a formula would not move).
"""
import ast
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.kernels import qwen4_twin as twin
from slotstream_spark.kernels import qwen4_twin_ops as tops
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.runtime import qwen4_backend_np as bnp
from slotstream_spark.runtime import qwen4_runtime as rt
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
from synth_qwen4 import bf16_bits, bf16_to_f32
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "slotstream_spark" / "runtime"
GLUE = RUNTIME / "qwen4_engine.py"
BNP = RUNTIME / "qwen4_backend_np.py"
BTORCH = RUNTIME / "qwen4_backend_torch.py"
BRT = RUNTIME / "qwen4_runtime.py"
SERVING = RUNTIME / "qwen4_serving.py"
EXECUTION = (GLUE, BNP, BTORCH)
SMOKE = ROOT / "tools" / "amd" / "smoke_qwen4_engine.py"
GPU_TEST = ROOT / "tests" / "t0" / "families" / "test_qwen4_engine_gpu.py"

FAM = "slotstream_spark.model.families."
KER = "slotstream_spark.kernels."
RUN = "slotstream_spark.runtime."

ALLOWED_IMPORTS = {
    GLUE: {"dataclasses", "typing", RUN + "qwen4_runtime", FAM + "qwen4.QWEN4",
           FAM + "qwen4_artifact.CHUNK_BYTES", FAM + "qwen4_loader.Qwen4Loader",
           FAM + "qwen4_ref_engine.check_spec", FAM + "qwen4_ref_engine.Trace",
           "slotstream_spark.model.ngram_hash.NgramHasher"},
    SERVING: {"dataclasses.dataclass", FAM + "qwen4.QWEN4", FAM + "qwen4_artifact", FAM + "pack_qwen4",
              RUN + "qwen4_runtime"},
    BRT: {"numpy", "collections.OrderedDict", "dataclasses.dataclass", "json", "pathlib.Path",
          "typing", FAM + "qwen4", FAM + "qwen4_artifact", FAM + "pack_qwen4",
          FAM + "qwen4_ref_engine.Trace"},
    BNP: {"numpy", KER + "qwen4_ref_ops", KER + "layout", KER + "tuning", KER + "qwen4_twin",
          KER + "qwen4_twin_ops", FAM + "qwen4_ref_ops", FAM + "qwen4_artifact",
          FAM + "qwen4_ref_weights.Qwen4RefWeights", RUN + "qwen4_runtime"},
    BTORCH: {"gc", "numpy", "torch", KER + "layout", KER + "qwen4_ops",
             KER + "gemv_affine.AffineWeight", KER + "gemv_affine.DenseWeight",
             FAM + "qwen4_artifact", RUN + "qwen4_runtime"},
}
COMPUTE_MODULES = ("qwen4_ref_ops", "qwen4_twin", "qwen4_twin_ops", "qwen4_ops")
CONSUMED_RECEIVERS = {"ops", "twin", "tops", "qwen4_ops"}
BANNED_CALLS = {"exp", "sqrt", "rsqrt", "log", "log1p", "tanh", "sigmoid", "silu", "softplus",
                "softmax", "mean", "sum", "matmul", "einsum", "dot", "conv1d", "convolve", "topk",
                "argsort", "clip", "clamp", "clamp_min", "pow", "maximum", "minimum", "where"}
BULK_NAMES = {"read_layer", "read_chunk", "fromfile", "pread", "step37_engine"}
BIT_OPS = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)


def _tree(path):
    return ast.parse(Path(path).read_text())


def _imports(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                out.add(f"{node.module}.{alias.name}")
    return out


def _walk_scoped(tree):
    """Yield (node, class_name, function_name) for every node."""
    def visit(node, cls, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield child, cls, fn
                yield from visit(child, child.name, fn)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child, cls, fn
                yield from visit(child, cls, child.name)
            else:
                yield child, cls, fn
                yield from visit(child, cls, fn)
    yield from visit(tree, None, None)


def _ops_of(tree):
    for node, cls, fn in _walk_scoped(tree):
        if isinstance(node, ast.BinOp):
            yield node.op, node, cls, fn
        elif isinstance(node, ast.AugAssign):
            yield node.op, node, cls, fn


# --- (a) import allowlists --------------------------------------------------------------
@pytest.mark.parametrize("path", [GLUE, BRT, BNP, BTORCH, SERVING], ids=lambda p: p.name)
def test_import_allowlist(path):
    imports = _imports(_tree(path))
    extra = imports - ALLOWED_IMPORTS[path]
    assert not extra, f"{path.name} imports outside its allowlist: {sorted(extra)}"


@pytest.mark.parametrize("path", [GLUE, BRT, BNP, BTORCH], ids=lambda p: p.name)
def test_compute_modules_are_imported_as_modules(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ImportFrom):
            tail = (node.module or "").rsplit(".", 1)[-1]
            assert tail not in COMPUTE_MODULES, f"from {node.module} import ...: import the module"
            for alias in node.names:
                assert alias.name != "QSA_BLOCK_M"


# --- (b) banned formula calls --------------------------------------------------------------
@pytest.mark.parametrize("path", EXECUTION, ids=lambda p: p.name)
def test_no_formula_calls_outside_consumed_modules(path):
    for node in ast.walk(_tree(path)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            assert func.id not in BANNED_CALLS, f"{path.name}:{node.lineno} calls {func.id}"
        elif isinstance(func, ast.Attribute) and func.attr in BANNED_CALLS:
            receiver = func.value
            assert isinstance(receiver, ast.Name) and receiver.id in CONSUMED_RECEIVERS, \
                f"{path.name}:{node.lineno} calls .{func.attr} outside a consumed module"


# --- (c) operator vetoes ----------------------------------------------------------------------
@pytest.mark.parametrize("path", [GLUE, BTORCH], ids=lambda p: p.name)
def test_glue_and_torch_backend_do_no_arithmetic(path):
    bad = (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult) + BIT_OPS
    for op, node, cls, fn in _ops_of(_tree(path)):
        assert not isinstance(op, bad), f"{path.name}:{node.lineno} uses {type(op).__name__}"


def test_numpy_backend_operators_are_pinned():
    allowed_mult = {"_dense", "_gated"}
    banned = (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow) + BIT_OPS
    seen_mult = 0
    for op, node, cls, fn in _ops_of(_tree(BNP)):
        assert not isinstance(op, banned), f"{BNP.name}:{node.lineno} uses {type(op).__name__}"
        if isinstance(op, ast.MatMult):
            assert fn == "_dense", f"@ outside _dense at line {node.lineno}"
        if isinstance(op, ast.Mult):
            seen_mult += 1
            allowed = (fn in allowed_mult or cls == "NumpyQSACache"
                       or (cls == "Ref64Backend" and fn in {"ple_rows", "new_state"}))
            assert allowed, f"* outside the pinned set at line {node.lineno} ({cls}.{fn})"
            for operand in (node.left, node.right):
                assert not (isinstance(operand, ast.Constant) and isinstance(operand.value, float))
    assert seen_mult >= 2


# --- (d) no bulk reads ----------------------------------------------------------------------------
def _identifiers(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id, node
        elif isinstance(node, ast.Attribute):
            yield node.attr, node
        elif isinstance(node, ast.alias):
            yield node.name.rsplit(".", 1)[-1], node
        elif isinstance(node, ast.FunctionDef):
            yield node.name, node


@pytest.mark.parametrize("path", EXECUTION, ids=lambda p: p.name)
def test_no_bulk_reads_or_foreign_engines(path):
    tree = _tree(path)
    for name, node in _identifiers(tree):
        assert name not in BULK_NAMES, f"{path.name} names {name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "expert":
            raise AssertionError(f"{path.name} calls .expert(")
        if isinstance(node, ast.Constant) and node.value == 1e-5:
            raise AssertionError(f"{path.name} carries the Step eps")
        if isinstance(node, ast.Attribute) and node.attr == "open" \
                and isinstance(node.value, ast.Name) and node.value.id == "os":
            raise AssertionError(f"{path.name} calls os.open")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            text = ast.unparse(node)
            assert "model.layers" not in text and "step37_engine" not in text


def test_load_ngram_table_only_inside_backend_load_methods():
    for path in EXECUTION:
        hits = [(cls, fn) for node, cls, fn in _walk_scoped(_tree(path))
                if (isinstance(node, ast.Attribute) and node.attr == "load_ngram_table")
                or (isinstance(node, ast.Name) and node.id == "load_ngram_table")]
        if path == GLUE:
            assert hits == []
        else:
            assert hits and all(fn == "load" for _, fn in hits), hits
    assert {cls for cls, _ in
            [(c, f) for n, c, f in _walk_scoped(_tree(BTORCH))
             if isinstance(n, ast.Attribute) and n.attr == "load_ngram_table"]} == {"TorchBackend"}


def test_runtime_names_bulk_reads_only_in_the_counting_loader():
    tree = _tree(BRT)
    for node, cls, fn in _walk_scoped(tree):
        name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)
        if isinstance(node, ast.FunctionDef):
            name = node.name
        if name in {"read_layer", "read_chunk", "load_ngram_table"}:
            assert cls == "CountingLoader", f"{name} at line {node.lineno} outside CountingLoader"
        assert name not in {"fromfile", "pread", "step37_engine"}
        assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "expert")
    assert not any(isinstance(n, ast.Attribute) and n.attr == "open"
                   and isinstance(n.value, ast.Name) and n.value.id == "os" for n in ast.walk(tree))


# --- (e) the live tile read and the upload helpers --------------------------------------------------
def _method(tree, cls_name, fn_name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == fn_name:
                    return item
    raise AssertionError(f"{cls_name}.{fn_name} not found")


def _calls_attr(node, attr, receiver=None):
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) \
                and sub.func.attr == attr:
            if receiver is None or (isinstance(sub.func.value, ast.Name)
                                    and sub.func.value.id == receiver):
                return True
    return False


def test_resolve_block_m_reads_the_live_constant_and_validates():
    torch_fn = _method(_tree(BTORCH), "TorchBackend", "resolve_block_m")
    assert any(isinstance(n, ast.Attribute) and n.attr == "QSA_BLOCK_M"
               and isinstance(n.value, ast.Name) and n.value.id == "qwen4_ops"
               for n in ast.walk(torch_fn))
    assert _calls_attr(torch_fn, "qsa_block_m", "layout")
    for cls in ("Ref64Backend",):
        assert _calls_attr(_method(_tree(BNP), cls, "resolve_block_m"), "qsa_block_m", "layout")


def test_torch_backend_helpers_and_reset():
    tree = _tree(BTORCH)
    for node, cls, fn in _walk_scoped(tree):
        if isinstance(node, ast.Attribute) and node.attr == "from_numpy":
            assert fn in {"_bf16", "_i32", "_i64"}, f"from_numpy inside {fn}"
    reset = _method(tree, "TorchBackend", "reset_state")
    assert _calls_attr(reset, "zero_")
    targets = {t.attr for n in ast.walk(reset) if isinstance(n, ast.Assign)
               for t in n.targets if isinstance(t, ast.Attribute)}
    assert {"pos", "last"} <= targets
    assert _calls_attr(_method(tree, "TorchBackend", "qsa_attend"), "classify_tile_failure")


# --- (f) the appended qwen4_ops functions -------------------------------------------------------------
def test_qwen4_ops_appended_functions():
    path = ROOT / "slotstream_spark" / "kernels" / "qwen4_ops.py"
    text = path.read_text()
    tree = ast.parse(text)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert [a.arg for a in funcs["causal_conv_silu"].args.args] == ["x", "state", "taps", "dilation"]
    assert [a.arg for a in funcs["gdn_gates"].args.args] == ["b", "a", "a_log", "dt_bias"]
    ple = funcs["ple_gated"]
    assert [a.arg for a in ple.args.args] == ["key_normed", "query_normed", "value"]
    assert [a.arg for a in ple.args.kwonlyargs] == ["spec"]
    for anchor in ("F.conv1d(", "dilation=dilation", "F.silu(", ".contiguous()",
                   "F.softplus(a.float() + dt_bias.float())", "clamp_min(1e-6).sqrt()",
                   "d.sign()"):
        assert anchor in text, anchor
    names = {t.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
             for t in ([n.target] if isinstance(n, ast.AnnAssign) else n.targets)
             if isinstance(t, ast.Name)}
    assert "QSA_BLOCK_M" in names


def test_this_file_pins_no_tile_value():
    """The value pin belongs to the point 5 pins file; a second one would break the Q7 commit."""
    for node in ast.walk(_tree(Path(__file__))):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            assert not any(isinstance(t, ast.Name) and t.id == "QSA_BLOCK_M" for t in targets)


# --- (g) numpy modules import without torch --------------------------------------------------------------
def test_glue_runtime_and_numpy_backends_import_with_torch_blocked():
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.modules['torch'] = None\n"
            "from slotstream_spark.runtime import qwen4_runtime, qwen4_backend_np, qwen4_engine, "
            "qwen4_serving\n"
            "print('ok')\n")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         cwd=ROOT, env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


# --- fixtures for the proofs ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _gfx_key():
    mp = pytest.MonkeyPatch()
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


_LOADERS = []


@pytest.fixture(scope="module", autouse=True)
def _close(art):
    yield
    for loader in _LOADERS:
        loader.close()


def _engine(art, backend, *, group=2, block_m=8):
    loader = Qwen4Loader(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                         allow_buffered=True)
    _LOADERS.append(loader)
    return Qwen4Engine(backend, loader, pool_records=3, group_experts=group, block_m=block_m)


def _reference(art):
    return Qwen4RefEngine.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                               allow_buffered=True, verify_hashes=False, cache_residents=False)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# --- (h) the spy: per-layer op order and flags -----------------------------------------------------------------
TAGGED = {"linear": "suffix", "rms_norm": "suffix", "rms_norm_gated": "suffix",
          "causal_conv_silu": "suffix", "hc_mix": "prefix"}


class Spy:
    def __init__(self, backend):
        self.calls = []
        for op in rt.BACKEND_OPS:
            if op == "load":
                continue
            original = getattr(backend, op)
            setattr(backend, op, self._wrap(op, original, inspect.signature(original)))

    def _wrap(self, op, original, sig):
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs).arguments
            tag = bound.get(TAGGED.get(op, ""), None)
            if tag is not None:
                tag = tag.replace("linear_attn.", "").replace("self_attn.", "").replace(".weight", "")
            self.calls.append((op, tag, bound.get("prefill"), bound.get("decode")))
            return original(*args, **kwargs)
        return wrapper

    def sequence(self):
        seq = []
        for op, tag, _, _ in self.calls:
            if op == "reset_state":
                continue
            entry = op if tag is None else f"{op}:{tag}"
            if entry == "routed" and seq and seq[-1] == "routed":
                continue
            seq.append(entry)
        return seq

    def flags(self):
        return [(op, p, d) for op, _, p, d in self.calls if p is not None or d is not None]


def expected_sequence(spec):
    """The per-layer order of the vendored modeling (line numbers of transformers 5.26.0)."""
    seq = ["resolve_block_m", "embed", "streams"]                      # 1620, 1662
    for layer in range(spec.num_layers):
        if layer == spec.ple_layer:                                     # 977-990, 1548
            seq += ["ple_rows", "linear:ple.key_proj", "rms_norm:ple.norm_key",
                    "linear:ple.value_proj", "rms_norm:ple.norm_query", "ple_gated",
                    "rms_norm:ple.norm_conv", "causal_conv_silu:ple.conv1d", "add", "add"]
        seq.append("hc_mix:attn_hyper_connection")                      # 1552
        if layer in spec.gdn_layers:                                    # 526-647
            seq += ["linear:in_proj_qkv", "linear:in_proj_z", "linear:in_proj_b",
                    "linear:in_proj_a", "causal_conv_silu:conv1d", "gdn_gates", "gdn",
                    "rms_norm_gated:norm", "linear:out_proj"]
        else:                                                           # 1439-1487
            seq += ["linear:q_proj", "linear:k_proj", "linear:v_proj", "cat",
                    "linear:indexer.index_qk_proj", "qsa_store", "qsa_attend", "linear:o_proj"]
        seq += ["hc_residual", "hc_mix:mlp_hyper_connection",           # 1564-1567
                "shared_expert", "linear:mlp.gate", "route", "ids_to_host", "routed",   # 739-745
                "cat", "add", "hc_residual"]                            # 1570-1571
    seq += ["hc_mix:hyper_connection_mixer", "logits", "cat", "to_host"]  # 1675
    return seq


@pytest.mark.parametrize("backend_cls", [bnp.Ref64Backend, bnp.TwinBackend])
def test_spy_order_and_flags(art, backend_cls):
    spec = art["spec"]
    eng = _engine(art, backend_cls(), group=3)
    spy = Spy(eng.backend)
    eng.prefill(MODEL_PROMPT[:9])
    assert spy.sequence() == expected_sequence(spec)
    assert spy.flags() and all(p in (True, None) and d in (False, None) and not (p is None and d is None)
                               for _, p, d in spy.flags())
    assert all(p is True for _, p, d in spy.flags() if p is not None)
    assert all(d is False for _, p, d in spy.flags() if d is not None)
    spy.calls.clear()
    eng.decode_step(MODEL_PROMPT[9])
    assert spy.sequence() == expected_sequence(spec)
    assert all(p is False for _, p, d in spy.flags() if p is not None)
    assert all(d is True for _, p, d in spy.flags() if d is not None)


def test_single_token_prefill_at_pos_zero_is_prefill_on_every_op(art):
    eng = _engine(art, bnp.Ref64Backend())
    spy = Spy(eng.backend)
    eng.prefill(MODEL_PROMPT[:1])
    assert spy.sequence() == expected_sequence(art["spec"])
    assert all(p is True for _, p, d in spy.flags() if p is not None)
    assert all(d is False for _, p, d in spy.flags() if d is not None)


# --- (i) Ref64 poison ----------------------------------------------------------------------------------------------
REF_FUNCS = ["rms_norm", "rms_norm_gated", "causal_conv", "gdn_qk", "gdn_decay", "gdn_recurrent",
             "sigmoid", "silu", "hc_mix", "hc_inject_weights", "hc_inject", "ple_gate",
             "router_topk", "swiglu", "moe_combine", "rope", "compress_group_key",
             "indexer_scores", "select_tokens", "sparse_attention", "affine_values"]
# The pooled keys and the scores only choose WHICH tokens attend, and the tiny budget of 8 keeps
# every group while fewer than 3 are complete: the poison must reorder the choice, and the prompt
# must reach 3 complete groups (position 11 of the prompt), so these two run the whole prompt.
LONG_PROMPT = {"compress_group_key", "indexer_scores"}


def _scale(obj, factor):
    if isinstance(obj, tuple):
        return tuple(_scale(o, factor) for o in obj)
    arr = np.asarray(obj)
    return arr * factor if arr.dtype.kind == "f" else obj


def _poison(name, original, counter):
    def wrapped(*args, **kwargs):
        counter[name] = counter.get(name, 0) + 1
        out = original(*args, **kwargs)
        if name == "select_tokens":
            # position 0 selects exactly [0]: dropping it would leave an empty mask and NaN logits
            return out[1:] if len(out) > 1 else out
        if name in LONG_PROMPT:
            return -np.asarray(out)
        return _scale(out, 1.0 + 1e-6)
    return wrapped


@pytest.fixture(scope="module")
def ref_baseline(art):
    out = {}
    for key, prompt in (("short", MODEL_PROMPT[:9]), ("long", MODEL_PROMPT)):
        eng = _engine(art, bnp.Ref64Backend(cache_residents=False))
        out[key] = eng.prefill(prompt)
    return out


@pytest.mark.parametrize("name", REF_FUNCS)
def test_ref64_engine_consumes_each_reference_function(art, ref_baseline, name, monkeypatch):
    key = "long" if name in LONG_PROMPT else "short"
    prompt = MODEL_PROMPT if key == "long" else MODEL_PROMPT[:9]
    counter = {}
    monkeypatch.setattr(ops, name, _poison(name, getattr(ops, name), counter))
    eng = _engine(art, bnp.Ref64Backend(cache_residents=False))
    got = eng.prefill(prompt)
    calls = counter.get(name, 0)
    reference = _reference(art)
    try:
        want = reference.prefill(prompt)
    finally:
        reference.close()
    assert calls >= 1, f"the engine never called {name}"
    assert np.isfinite(got).all()
    assert _rel(got, ref_baseline[key]) > 1e-9, f"poisoning {name} did not move the logits"
    assert _rel(got, want) <= 1e-12


# --- (j) twin poison ------------------------------------------------------------------------------------------------------
TWIN_FUNCS = [(twin, "gemv8"), (twin, "gemv_dense"), (twin, "moe6_decode"), (twin, "fused_moe6"),
              (twin, "combine_rank_order"), (twin, "ple_rows6"), (tops, "rms_norm"),
              (tops, "rms_norm_gated"), (tops, "route"), (tops, "qsa_tile")]


def _twin_poison(original, counter, name):
    def wrapped(*args, **kwargs):
        counter[name] = counter.get(name, 0) + 1
        out = original(*args, **kwargs)
        if isinstance(out, tuple):
            return tuple(o * np.float32(1.25) if np.asarray(o).dtype.kind == "f" else o
                         for o in out)
        arr = np.asarray(out)
        if arr.dtype == np.uint16:
            return twin.to_bf16_bits(twin.bf16_to_f32(arr) * np.float32(1.25))
        return arr * np.float32(1.25)
    return wrapped


def _twin_run(art):
    eng = _engine(art, bnp.TwinBackend(), group=3)
    first = eng.prefill(MODEL_PROMPT[:8])
    second = eng.decode_step(MODEL_PROMPT[8])
    return first, second


@pytest.fixture(scope="module")
def twin_baseline(art):
    return _twin_run(art)


def test_twin_fixture_reaches_fused_moe_with_a_shared_group(art):
    reference = _reference(art)
    try:
        _, trace = reference.prefill(MODEL_PROMPT[:9], capture=True)
    finally:
        reference.close()
    pairs = [len(set(r[i].tolist()) | set(r[i + 1].tolist()))
             for r in trace.router for i in range(r.shape[0] - 1)]
    assert min(pairs) <= 3


@pytest.mark.parametrize("module, name", TWIN_FUNCS, ids=lambda v: getattr(v, "__name__", v))
def test_twin_engine_consumes_each_twin(art, twin_baseline, module, name, monkeypatch):
    counter = {}
    monkeypatch.setattr(module, name, _twin_poison(getattr(module, name), counter, name))
    first, second = _twin_run(art)
    assert counter.get(name, 0) >= 1, f"the engine never called {name}"
    moved = max(_rel(first, twin_baseline[0]), _rel(second, twin_baseline[1]))
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert moved > 1e-4, f"poisoning {name} did not move the logits"


# --- (k) the GPU battery shape and the timing ban ---------------------------------------------------------------------------
GPU_TESTS = ["test_causal_conv_silu_qwen4", "test_gdn_gates_qwen4", "test_ple_gated_qwen4",
             "test_engine_tiny_teacher_forced", "test_engine_tiny_incremental",
             "test_engine_tiny_greedy_teacher_forced", "test_engine_reads_q7_constant",
             "test_engine_tiny_q7_tile_forward", "test_engine_tiny_reset_state_in_place",
             "test_engine_consumes_qwen4_ops"]


def test_gpu_battery_shape():
    if not GPU_TEST.exists():
        pytest.skip("the GPU battery is not written yet")
    text = GPU_TEST.read_text()
    tree = ast.parse(text)
    assert "pytestmark = pytest.mark.cuda" in text
    assert 'pytest.importorskip("torch")' in text and 'pytest.importorskip("triton")' in text
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert set(GPU_TESTS) <= defined, sorted(set(GPU_TESTS) - defined)


TIMING_NAMES = {"perf_counter", "monotonic", "process_time", "elapsed_time", "Event"}


@pytest.mark.parametrize("path", [GLUE, BRT, BNP, BTORCH, SERVING, SMOKE, GPU_TEST], ids=lambda p: p.name)
def test_no_timing_primitive(path):
    if not path.exists():
        pytest.skip(f"{path.name} does not exist yet")
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] in {"time", "timeit"} for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in {"time", "timeit"}
        elif isinstance(node, ast.Name):
            assert node.id not in TIMING_NAMES, f"{path.name}:{node.lineno} {node.id}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in TIMING_NAMES, f"{path.name}:{node.lineno} {node.attr}"

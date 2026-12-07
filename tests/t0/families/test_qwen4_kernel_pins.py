"""Coexistence and drift pins (AST and text only, no torch).

QSAShapes stays byte-identical (it is part of the persisted prefix-cache identity), the
vendored adapters keep their positional signatures with keyword-only additions whose
defaults reproduce today's calls, the new launcher passes the vendored argument lists,
and the Qwen4 entry module keeps the conventions the decision record froze.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
K = ROOT / "slotstream_spark" / "kernels"


def _tree(rel: str) -> ast.Module:
    return ast.parse((K / rel).read_text())


def _funcs(tree: ast.Module) -> dict:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


# --- (a) QSAShapes is unchanged ---------------------------------------------------
def test_qsa_shapes_fields_and_defaults():
    tree = _tree("vendored.py")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QSAShapes")
    fields = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and isinstance(node.value, ast.Constant):
            fields[node.target.id] = node.value.value
    assert fields == {
        "num_q_heads": 24, "num_kv_heads": 2, "head_dim": 256, "index_heads": 4,
        "index_dim": 128, "ratio": 4, "budget": 2048, "rotary_dim": 64, "rope_theta": 1e7,
        "eps": 1e-6, "page": 64, "comp_page": 64, "ring": 8,
    }


# --- (b) adapter signatures ---------------------------------------------------------
POSITIONAL = {
    "hc_mix": ["hyp", "norm_w", "down", "up", "inject", "hc_count", "eps"],
    "hc_residual_norm": ["hyp", "block_out", "inj_logits", "next_norm_w", "eps", "hc_count"],
    "qsa_store_kv": ["cache", "qkv", "iq", "ik", "positions_start", "q_norm", "k_norm",
                     "iq_norm", "ik_norm"],
    "qsa_decode": ["cache", "q_idx", "q", "gate"],
    "qsa_prefill": ["cache", "q_idx", "q", "gate"],
}
NEW_KEYWORDS = {
    "hc_mix": {"raw_norm": False},
    "hc_residual_norm": {"raw_norm": False},
    "qsa_store_kv": {"raw_norms": False},
    "qsa_decode": {"block_m": None},
    "qsa_prefill": {"block_m": None},
}


@pytest.mark.parametrize("name", sorted(POSITIONAL))
def test_adapter_signature(name):
    f = _funcs(_tree("vendored.py"))[name]
    got = [a.arg for a in f.args.args]
    assert got[:len(POSITIONAL[name])] == POSITIONAL[name] or got == POSITIONAL[name]
    kw = {a.arg: d for a, d in zip(f.args.kwonlyargs, f.args.kw_defaults)}
    assert set(kw) >= set(NEW_KEYWORDS[name])
    for key, want in NEW_KEYWORDS[name].items():
        d = kw[key]
        # an explicit Constant default is required: a bare None means the argument is
        # required, which would break every existing positional call site
        assert isinstance(d, ast.Constant), f"{name}.{key} needs an explicit default"
        assert d.value == want and type(d.value) is type(want)


# --- (c) the vendored attention call survives, no module-level launcher import --------
def test_vendored_attend_unchanged_path():
    src = (K / "vendored.py").read_text()
    tree = _tree("vendored.py")
    f = _funcs(tree)["_attend"]
    seg = ast.get_source_segment(src, f)
    assert "qsa_sparse_paged_attention" in seg
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) \
                else ([node.module or ""] + [a.name for a in node.names])
            assert not any("qsa_tile" in n for n in names), "module-level qsa_tile import"


def test_ops_guard_checks_the_qsa_member_key():
    """The plan's pin on `_ops`: the guard tests membership of the `qsa` key in `_MOD`,
    not the dict's truthiness. A GDN-first call inserts `fla` into the same dict, so a
    `not _MOD` guard would skip the QSA imports and the next HC or QSA call would
    raise KeyError."""
    f = _funcs(_tree("vendored.py"))["_ops"]
    membership = [n for n in ast.walk(f) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
                  and isinstance(n.test.left, ast.Constant) and n.test.left.value == "qsa"
                  and len(n.test.ops) == 1 and isinstance(n.test.ops[0], ast.NotIn)
                  and len(n.test.comparators) == 1 and isinstance(n.test.comparators[0], ast.Name)
                  and n.test.comparators[0].id == "_MOD"]
    assert membership, "the _ops guard must be `'qsa' not in _MOD`"
    truthy = [n for n in ast.walk(f) if isinstance(n, ast.If)
              and isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not)
              and isinstance(n.test.operand, ast.Name) and n.test.operand.id == "_MOD"]
    assert not truthy, "the _ops guard must not test the dict's truthiness"


# --- (d) the launcher passes the vendored argument lists ------------------------------
KERNELS = ("_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_merge_splitk_kernel")


def _kernel_id(func_value):
    """The kernel name behind `kernel[grid](...)`: a bare Name in the vendored module,
    a `qsa.` Attribute in our launcher."""
    if isinstance(func_value, ast.Name):
        return func_value.id
    if isinstance(func_value, ast.Attribute):
        return func_value.attr
    return None


def _launches(tree):
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript) \
                and _kernel_id(node.func.value) in KERNELS:
            kws = tuple(sorted(k.arg for k in node.keywords))
            out.setdefault(_kernel_id(node.func.value), []).append((len(node.args), kws))
    return out


def test_launch_argument_lists_match_vendored():
    theirs = _launches(ast.parse(
        (ROOT / "third_party" / "vendor" / "vllm-187a0eb9" / "qwen4_exp_ops" / "qsa.py").read_text()))
    ours = _launches(_tree("qsa_tile.py"))
    for kernel in KERNELS:
        assert theirs[kernel] == ours[kernel], kernel


# --- (e) BLOCK_M takes the layout-assigned tile ----------------------------------------
def test_block_m_from_layout():
    tree = _tree("qsa_tile.py")
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) \
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "qsa_block_m" \
                and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == "layout":
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    assert names, "no assignment from layout.qsa_block_m"
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript) \
                and _kernel_id(node.func.value) == "_qsa_sparse_paged_gqa_splitk_kernel":
            hits += [k.value.id for k in node.keywords if k.arg == "BLOCK_M"
                     and isinstance(k.value, ast.Name)]
    assert hits and set(hits) <= names


# --- (f) the PLE kernel casts the id to int64 before the row multiply -------------------
def test_ple_rows6_int64_cast_first():
    lines = (K / "ple_rows6.py").read_text().splitlines()
    cast = next(i for i, l in enumerate(lines) if ".to(tl.int64)" in l and "ids_ptr" in l)
    mult = next(i for i, l in enumerate(lines) if "rid * ROW_WORDS" in l)
    assert cast < mult


# --- (g) the moved offsets ------------------------------------------------------------
def test_spec_offsets_moved():
    tree = _tree("moe_gemv_affine.py")
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "_spec_offsets" for n in tree.body)
    assert any(isinstance(n, ast.ImportFrom) and n.module == "layout" and n.level == 1
               and any(a.name == "spec_offsets" and a.asname == "_spec_offsets" for a in n.names)
               for n in tree.body)
    fused = _tree("fused_moe6_affine.py")
    assert any(isinstance(n, ast.ImportFrom) and n.module == "moe_gemv_affine"
               and any(a.name == "_spec_offsets" for a in n.names) for n in fused.body)


# --- (h) the Qwen4 entry module --------------------------------------------------------
def _ops_tree():
    return _tree("qwen4_ops.py")


def test_qsa_block_m_fail_closed():
    tree = _ops_tree()
    assert any(isinstance(n, ast.AnnAssign) and n.target.id == "QSA_BLOCK_M"
               and isinstance(n.value, ast.Constant) and n.value.value is None for n in tree.body)


def _call_kwargs(tree, name):
    def _is_call(node):
        f = node.func
        return (isinstance(f, ast.Name) and f.id == name) \
            or (isinstance(f, ast.Attribute) and f.attr == name)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _is_call(n)]
    assert calls, f"no {name} call"
    return calls


def test_moe_calls_keep_spec_conventions():
    tree = _ops_tree()
    for call in _call_kwargs(tree, "combine_rank_order"):
        assert isinstance(call.args[2], ast.Attribute) and call.args[2].attr == "top_k"
    for call in _call_kwargs(tree, "fused_moe6"):
        lim = {k.arg: k.value for k in call.keywords}["limit"]
        assert isinstance(lim, ast.Attribute) and lim.attr == "swiglu_limit_experts"


def test_linear_gemm_and_8bit_gate():
    tree = _ops_tree()
    f = _funcs(tree)["linear"]
    src = ast.get_source_segment((K / "qwen4_ops.py").read_text(), f)
    assert "gemm(" in src
    assert any(isinstance(n, ast.Compare)
               and any(isinstance(o, ast.NotEq) for o in n.ops)
               and any(isinstance(c, ast.Constant) and c.value == 8 for c in n.comparators)
               for n in ast.walk(f))


def test_rms_norm_fold_text():
    src = (K / "qwen4_ops.py").read_text()
    f = _funcs(_ops_tree())["rms_norm"]
    seg = ast.get_source_segment(src, f)
    assert "1.0 + w_raw.float()" in seg


def test_raw_norm_flags():
    tree = _ops_tree()
    for call in _call_kwargs(tree, "qsa_store_kv"):
        flags = {k.arg: k.value for k in call.keywords}
        assert isinstance(flags["raw_norms"], ast.Constant) and flags["raw_norms"].value is True
    for name in ("hc_mix", "hc_residual_norm"):
        for call in _call_kwargs(tree, name):
            flags = {k.arg: k.value for k in call.keywords}
            assert isinstance(flags["raw_norm"], ast.Constant) and flags["raw_norm"].value is True


def test_no_step_eps_literal():
    assert not any(isinstance(c, ast.Constant) and c.value == 1e-05 for c in ast.walk(_ops_tree()))


# --- (i) no hypothesis anywhere ---------------------------------------------------------
NEW_MODULES = ("layout.py", "qwen4_twin.py", "qwen4_twin_ops.py", "ple_rows6.py", "qsa_tile.py",
               "qwen4_ops.py")
NEW_TESTS = ("test_qwen4_kernel_layout.py", "test_qwen4_kernel_twins.py",
             "test_qwen4_kernel_pins.py", "test_qwen4_kernels_gpu.py", "test_q7_decide.py")


@pytest.mark.parametrize("rel", [*NEW_MODULES, *NEW_TESTS])
def test_no_hypothesis(rel):
    path = (ROOT / "tests" / "t0" / "families" / rel) if rel.startswith("test_") else (K / rel)
    if not path.exists():
        pytest.skip(f"{rel} is written by a later step of this plan")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "hypothesis" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "hypothesis"

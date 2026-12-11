"""The static battery of the Qwen4 front files (source-only, no server started).

Plan section 5 static suite over `slotstream_spark/server/qwen4_front.py` and
`tools/amd/serve_qwen4.py`: the import allowlist (stdlib plus the pure repository
modules, with torch never at module level and no web or tokenizer stack), the
bulk-read and thermal-path bans over the front files, the deploy unit and the
service wrapper, the AST proofs that the serving boundary helpers are called
rather than duplicated, and the timing boundary: clocks are read only in the two
front files, and only the monotonic wall-clock family. `threading.Event` is the
gate's synchronization primitive, not a clock, and stays allowed; what is
forbidden is the benchmark clock family (`perf_counter`, `process_time`,
`cuda.Event`, `elapsed_time`).
"""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
FRONT = ROOT / "slotstream_spark" / "server" / "qwen4_front.py"
SERVE = ROOT / "tools" / "amd" / "serve_qwen4.py"
GATE_COMMON = ROOT / "tools" / "amd" / "qwen4_gate_common.py"
GUARDIAN = ROOT / "tools" / "amd" / "qwen4_guardian.py"
WRAPPER = ROOT / "tools" / "amd" / "qwen4_front_service.sh"
UNIT = ROOT / "deploy" / "slotstream-qwen4-front.service"
GUARDIAN_UNIT = ROOT / "deploy" / "slotstream-qwen4-guardian.service"
REPOSO_UNIT = ROOT / "deploy" / "slotstream-qwen4-reposo.service"
REPOSO_TIMER = ROOT / "deploy" / "slotstream-qwen4-reposo.timer"
QWEN4_UNITS = (UNIT, GUARDIAN_UNIT, REPOSO_UNIT, REPOSO_TIMER)

FRONT_ALLOWED = {
    "collections", "hashlib", "hmac", "importlib.util", "json", "select", "socket",
    "sys", "threading", "time", "uuid", "http.server", "pathlib",
    "slotstream_spark.model.families",
    "slotstream_spark.model.families.qwen4",
    "slotstream_spark.model.families.qwen4_tokenizer",
    "slotstream_spark.runtime",
    "slotstream_spark.runtime.qwen4_serving",
    "slotstream_spark.server.detok",
    "slotstream_spark.server.output",
    "slotstream_spark.server.think",
    "slotstream_spark.server.tool_calls",
}
SERVE_ALLOWED = {
    "argparse", "fcntl", "gc", "json", "os", "signal", "sys", "threading", "time",
    "pathlib",
    "slotstream_spark.model.families",
    "slotstream_spark.model.families.qwen4",
    "slotstream_spark.runtime",
    "slotstream_spark.server",
    "qwen4_gate_common",
}
GUARDIAN_ALLOWED = {
    "argparse", "hmac", "json", "os", "shlex", "signal", "socket", "socketserver",
    "subprocess", "sys", "threading", "time", "pathlib",
}
FORBIDDEN_ROOTS = {"starlette", "uvicorn", "fastapi", "httpx", "jinja2",
                   "tokenizers", "sglang", "step37_engine", "torch"}
BULK_READ_BANS = ("read_layer", "read_chunk", "fromfile", "pread", "os.open")
BENCHMARK_CLOCKS = ("perf_counter", "process_time", "elapsed_time", "timeit",
                    "cuda.Event", "synchronize")


def module_body_imports(tree):
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module)
    return out


def import_roots(tree):
    return {name.split(".")[0] for name in module_body_imports(tree)}


def call_names(tree):
    names, attrs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                attrs.add(func.attr)
    return names, attrs


def top_level_functions(tree):
    return {node.name for node in tree.body if isinstance(node, (ast.FunctionDef,
                                                                 ast.AsyncFunctionDef))}


def test_front_import_allowlist():
    tree = ast.parse(FRONT.read_text())
    got = module_body_imports(tree)
    assert got <= FRONT_ALLOWED, sorted(got - FRONT_ALLOWED)
    assert import_roots(tree).isdisjoint(FORBIDDEN_ROOTS)
    assert not top_level_functions(tree) & {"serving_config", "serving_guard"}


def test_serve_import_allowlist():
    tree = ast.parse(SERVE.read_text())
    got = module_body_imports(tree)
    assert got <= SERVE_ALLOWED, sorted(got - SERVE_ALLOWED)
    assert import_roots(tree).isdisjoint(FORBIDDEN_ROOTS)
    assert not top_level_functions(tree) & {"serving_config", "serving_guard"}


def test_front_imports_succeed_with_torch_blocked():
    """A host driver must be able to import both files with torch blocked: the stub
    path and the front module load numpy-free chains only (numpy itself may load)."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        f"sys.path.insert(0, {str(ROOT / 'tools' / 'amd')!r}); "
        "import slotstream_spark.server.qwen4_front as front; "
        "import serve_qwen4 as serve; "
        "print('front-ok serve-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=180, env={"PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "front-ok serve-ok"


def test_no_bulk_reads_or_thermal_paths():
    for path in (FRONT, SERVE, WRAPPER, GUARDIAN, UNIT):
        text = path.read_text()
        for banned in BULK_READ_BANS + ("/sys/devices/system/cpu/cpufreq",):
            assert banned not in text, (path.name, banned)
    for path in QWEN4_UNITS:
        text = path.read_text()
        for banned in BULK_READ_BANS:
            assert banned not in text, (path.name, banned)


def test_guardian_import_allowlist():
    tree = ast.parse(GUARDIAN.read_text())
    got = module_body_imports(tree)
    assert got <= GUARDIAN_ALLOWED, sorted(got - GUARDIAN_ALLOWED)
    assert import_roots(tree).isdisjoint(FORBIDDEN_ROOTS)


def test_guardian_imports_succeed_with_torch_blocked():
    """The guardian runs on the host's system python with torch absent: the demand
    layer must import as a pure stdlib chain (numpy itself never loads here)."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(ROOT / 'tools' / 'amd')!r}); "
        "import qwen4_guardian as guardian; "
        "print('guardian-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "guardian-ok"


def test_guardian_never_touches_the_benchmark_clock_family():
    for clock in BENCHMARK_CLOCKS:
        assert clock not in GUARDIAN.read_text(), ("qwen4_guardian.py", clock)


def test_wrapper_preflight_container_carries_label_disable():
    """The podman preflight needs the same SELinux flag as the serve container:
    on an enforcing host the mounted tree is unreadable without it, which turns
    every guard measurement into a config refusal (found live on the AMD host,
    2026-12-11)."""
    text = WRAPPER.read_text()
    start = text.index("build_preflight_cmd()")
    end = text.index("preflight_once()")
    body = text[start:end]
    assert "--security-opt label=disable" in body


def _statement_dumps(path, name):
    """ast.dump of every statement of one top-level function, its docstring dropped
    (the prose may differ; the code may not)."""
    tree = ast.parse(path.read_text())
    fn = next(node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name == name)
    body = fn.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return [ast.dump(node) for node in body]


def test_front_calls_the_serving_boundary_helpers():
    front_tree = ast.parse(FRONT.read_text())
    serve_tree = ast.parse(SERVE.read_text())
    front_names, front_attrs = call_names(front_tree)
    serve_names, serve_attrs = call_names(serve_tree)
    assert "validate_toolcall_effort" in front_attrs
    assert "serving_request_transient_bytes" in front_attrs
    # both helpers are reached as sv.<helper> inside serve, so they are attribute calls
    assert {"serving_config", "serving_guard"} <= serve_attrs
    assert "validate_bind_host" in serve_attrs
    assert "neighbor_preflight" in serve_names
    assert "plan_blocks" in top_level_functions(front_tree)


def test_plan_blocks_matches_the_gate_copy_statement_for_statement():
    """The front-owned planner stays in lockstep with
    `tools/amd/qwen4_gate_common.plan_blocks` (Plan section 1); the behavioral sweep
    lives in test_qwen4_front.py, this pins the sources themselves."""
    assert _statement_dumps(FRONT, "plan_blocks") \
        == _statement_dumps(GATE_COMMON, "plan_blocks")


def test_timing_boundary_front_files_only():
    """monotonic, time and sleep appear only in the two front files; the four server
    helper modules never read a clock; the front never touches the benchmark family."""
    helpers = [ROOT / "slotstream_spark" / "server" / name
               for name in ("think.py", "detok.py", "output.py", "tool_calls.py")]
    for path in helpers:
        tree = ast.parse(path.read_text())
        assert "time" not in module_body_imports(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                assert node.value.id != "time", path.name
            if isinstance(node, ast.Name):
                assert node.id not in {"monotonic", "sleep", "perf_counter",
                                       "process_time", "elapsed_time"}, path.name
    for path in (FRONT, SERVE):
        text = path.read_text()
        for clock in BENCHMARK_CLOCKS:
            assert clock not in text, (path.name, clock)
    front_text = FRONT.read_text()
    for allowed in ("time.monotonic", "time.time", "time.sleep"):
        assert allowed in front_text

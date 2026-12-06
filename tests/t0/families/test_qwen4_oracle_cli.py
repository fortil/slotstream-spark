"""Oracle CLI tests on the Mac: the numpy compare path end to end, dump refusing outside
the stack, the pure helpers, and the pins.

The dump side runs nowhere here: torch and transformers 5.26.0 do not exist on the Mac, so
`main(["dump", ...])` must return 2 with the container message and create nothing.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec
from stub_qwen4_oracle import SwappedExperts, ZeroTable, stub_dump

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "amd" / "oracle_qwen4.py"
sys.path.insert(0, str(ROOT / "tools" / "amd"))


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def spec():
    return tiny_model_spec()


def test_help_exits_zero():
    proc = subprocess.run([sys.executable, str(TOOL), "--help"], cwd=ROOT,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_module_imports_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None; "
         "import oracle_qwen4"],
        cwd=ROOT, capture_output=True, text=True,
        env={"PYTHONPATH": str(ROOT / "tools" / "amd"), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr


def test_dump_refuses_outside_the_stack(art, spec, tmp_path, monkeypatch, capsys):
    import oracle_qwen4
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps(MODEL_PROMPT))
    out = tmp_path / "out"
    code = oracle_qwen4.main(["dump", "--artifact", str(art["dir"]), "--ids", str(ids_file),
                              "--dtype", "bfloat16", "--mode", "teacher_forced",
                              "--table", "rows", "--out", str(out)],
                             spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    assert code == 2
    assert "transformers 5.26.0 container" in capsys.readouterr().out
    assert not out.exists()


def test_check_oracle_stack(spec, tmp_path):
    from oracle_qwen4 import check_oracle_stack
    vendored = ROOT / "third_party" / "transformers-5.26.0-qwen4_moe" \
        / "transformers-v5.26.0-modeling_qwen4_moe.py"
    assert check_oracle_stack("5.25.0", vendored) is not None
    other = tmp_path / "other-modeling.py"
    other.write_bytes(vendored.read_bytes() + b"\n# a difference\n")
    assert check_oracle_stack("5.26.0", other) is not None
    assert check_oracle_stack("5.26.0", vendored) is None


def test_parse_control(spec):
    from oracle_qwen4 import parse_control
    assert parse_control("swap:0:0:1", spec) == (0, 0, 1)
    for bad in ("swap", "cut:0:0:1", "swap:9:0:1", "swap:0:4:1", "swap:0:1:1",
                "swap:x:0:1", "swap:0:0:1:2"):
        with pytest.raises(ValueError):
            parse_control(bad, spec)


def test_read_ids(spec, tmp_path):
    from oracle_qwen4 import read_ids
    good = tmp_path / "ids.json"
    good.write_text(json.dumps([1, 2, 3]))
    assert read_ids(good, spec) == [1, 2, 3]
    bad = tmp_path / "bad.json"
    for content in ([96], [0.5], [], [1] * 65, "nope", {"a": 1}):
        bad.write_text(json.dumps(content))
        with pytest.raises(ValueError):
            read_ids(bad, spec)


def _make_dumps(art, root, *, weights_cls=SwappedExperts, swap_pair=(0, 1)):
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16")
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32")
    controls = [stub_dump(art, MODEL_PROMPT, root / f"swap{l}", dtype="bfloat16",
                          weights_cls=type("S", (SwappedExperts,), {"SWAP": (l, *swap_pair)}),
                          control={"kind": "swap", "layer": l, "experts": list(swap_pair)})
                for l in range(art["spec"].num_layers)]
    return bf16, fp32, controls


def test_compare_exits_zero_and_writes_the_report(art, spec, tmp_path_factory):
    import oracle_qwen4
    root = tmp_path_factory.mktemp("cli-pass")
    bf16, fp32, controls = _make_dumps(art, root)
    report = root / "report.json"
    argv = ["compare", "--artifact", str(art["dir"]), "--bf16", str(bf16), "--fp32", str(fp32)]
    for c in controls:
        argv += ["--control", str(c)]
    argv += ["--report", str(report), "--allow-buffered"]
    code = oracle_qwen4.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    assert code == 0
    written = json.loads(report.read_text())
    assert written["verdict"] == "PASS" and written["exit_code"] == 0


def test_compare_exits_one_on_zero_table(art, spec, tmp_path_factory):
    import oracle_qwen4
    root = tmp_path_factory.mktemp("cli-zero")
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16", weights_cls=ZeroTable)
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32", weights_cls=ZeroTable)
    controls = [stub_dump(art, MODEL_PROMPT, root / f"swap{l}", dtype="bfloat16",
                          weights_cls=type("S", (SwappedExperts,), {"SWAP": (l, 0, 1)}),
                          control={"kind": "swap", "layer": l, "experts": [0, 1]})
                for l in range(art["spec"].num_layers)]
    report = root / "report.json"
    argv = ["compare", "--artifact", str(art["dir"]), "--bf16", str(bf16), "--fp32", str(fp32)]
    for c in controls:
        argv += ["--control", str(c)]
    argv += ["--report", str(report), "--allow-buffered"]
    code = oracle_qwen4.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    assert code == 1
    assert json.loads(report.read_text())["verdict"] == "FAIL"


def test_compare_exits_two_on_a_wrong_pin(art, spec, tmp_path_factory):
    import oracle_qwen4
    root = tmp_path_factory.mktemp("cli-pin")
    bf16, fp32, controls = _make_dumps(art, root)
    meta = json.loads((bf16 / "meta.json").read_text())
    meta["transformers_version"] = "5.25.0"
    (bf16 / "meta.json").write_text(json.dumps(meta))
    report = root / "report.json"
    argv = ["compare", "--artifact", str(art["dir"]), "--bf16", str(bf16), "--fp32", str(fp32)]
    for c in controls:
        argv += ["--control", str(c)]
    argv += ["--report", str(report), "--allow-buffered"]
    code = oracle_qwen4.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    assert code == 2
    assert json.loads(report.read_text())["verdict"] == "INPUT_ERROR"

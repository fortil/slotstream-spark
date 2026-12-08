"""CLI branch tests of tools/amd/goldens_qwen4.py on the tiny fixture: every subcommand, the exit
codes 0, 1, 2, 75 and 76, every dump verdict (PASS, FAIL, INFO), the in-process and the
fresh-process paths, the privacy of the outputs and the DR2 ids file. No real artifact."""
import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import pack_qwen4, qwen4_goldens, qwen4_parity
from slotstream_spark.model.families.qwen4 import QWEN4
from stub_qwen4_oracle import SwappedExperts, stub_dump
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec
from test_qwen4_ref_ops import _code_text

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "amd" / "goldens_qwen4.py"
sys.path.insert(0, str(ROOT / "tools" / "amd"))

import goldens_qwen4   # noqa: E402

FAITHFUL = "dump-bf16-faithful"
FORBIDDEN = ("import torch", "import transformers", "read_layer", "read_chunk",
             "load_ngram_table", "iter_oracle_state", "cache_residents=True")


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def spec():
    return tiny_model_spec()


def _swap_cls(layer, a=0, b=1):
    return type("S", (SwappedExperts,), {"SWAP": (layer, a, b)})


def _control(layer, a=0, b=1):
    return {"kind": "swap", "layer": layer, "experts": [a, b]}


def _write_ids(path, ids):
    Path(path).write_text(json.dumps(ids))
    return str(path)


@pytest.fixture(scope="module")
def s1(tmp_path_factory, art):
    """S1: MODEL_PROMPT, the faithful and live swaps at layers 0, 1 and 2."""
    base = tmp_path_factory.mktemp("cli-s1-dumps")
    stub_dump(art, MODEL_PROMPT, base / FAITHFUL, dtype="bfloat16")
    for layer in (0, 1, 2):
        stub_dump(art, MODEL_PROMPT, base / f"dump-bf16-swap-{layer}", dtype="bfloat16",
                  weights_cls=_swap_cls(layer), control=_control(layer))
    return base


@pytest.fixture(scope="module")
def s2(tmp_path_factory, art, spec):
    """S2: a single token; a live swap at layer 0 between a used and an unused expert, and an
    inert swap at layer 1 of the two unused experts."""
    ids = MODEL_PROMPT[:1]
    base = tmp_path_factory.mktemp("cli-s2-dumps")
    faithful_dir = stub_dump(art, ids, base / FAITHFUL, dtype="bfloat16")
    faithful = qwen4_parity.load_dump(faithful_dir, spec, dtype="bfloat16",
                                      artifact_dir=art["dir"])
    used0 = int(faithful.router[0, 0, 0])
    free0 = sorted(set(range(spec.num_experts)) - set(int(e) for e in faithful.router[0, 0]))
    free1 = sorted(set(range(spec.num_experts)) - set(int(e) for e in faithful.router[1, 0]))
    stub_dump(art, ids, base / "dump-bf16-swap-0", dtype="bfloat16",
              weights_cls=_swap_cls(0, used0, free0[0]), control=_control(0, used0, free0[0]))
    stub_dump(art, ids, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=_swap_cls(1, free1[0], free1[1]),
              control=_control(1, free1[0], free1[1]))
    return base, ids


@pytest.fixture
def env(tmp_path, art, spec):
    """meminfo and oom files plus the call helper (in-process, tiny spec)."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable:    67108864 kB\n")
    oom = tmp_path / "oom_score_adj"
    oom.write_text("")

    class Env:
        pass

    e = Env()
    e.tmp = tmp_path
    e.meminfo = meminfo
    e.oom = oom
    e.ids = _write_ids(tmp_path / "ids.json", MODEL_PROMPT)

    def args(command, dumps, out, *extra, ids=None, meminfo_path=None):
        return [command, "--artifact", art["dir"], "--dumps", str(dumps), "--ids", ids or e.ids,
                "--out", str(out), "--allow-buffered", "--meminfo",
                str(meminfo_path or meminfo), "--oom-adj-path", str(oom), *extra]

    e.args = args
    return e


def _call(capsys, argv, spec):
    capsys.readouterr()
    rc = goldens_qwen4.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip()]
    assert len(lines) == 1, out
    payload = json.loads(lines[0])
    assert payload["exit_code"] == rc
    return rc, payload


def _listing(path):
    path = Path(path)
    return set() if not path.exists() else {p.relative_to(path).as_posix()
                                            for p in path.rglob("*")}


def _verdicts(out):
    return {p.name[len("verdict-"):-len(".json")]: json.loads(p.read_text())
            for p in Path(out).glob("verdict-*.json")}


def test_help_exits_zero_in_a_subprocess():
    done = subprocess.run([sys.executable, str(TOOL), "--help"], capture_output=True,
                          text=True, cwd=ROOT)
    assert done.returncode == 0
    for word in ("trace", "compare", "run"):
        assert word in done.stdout


def test_the_source_blocks_torch_before_any_package_import():
    source = TOOL.read_text()
    tree = ast.parse(source)
    block = first_import = None
    for index, node in enumerate(tree.body):
        if (block is None and isinstance(node, ast.If)
                and "__main__" in ast.unparse(node.test)
                and "sys.modules['torch'] = None" in ast.unparse(node)):
            block = index
        if (first_import is None and isinstance(node, ast.ImportFrom)
                and (node.module or "").startswith("slotstream_spark")):
            first_import = index
    assert block is not None and first_import is not None and block < first_import
    text = _code_text(TOOL)
    for token in FORBIDDEN:
        assert token not in text, token


def test_run_on_s1_writes_every_output(env, s1, spec, capsys, tmp_path):
    out = tmp_path / "out-run"
    rc, payload = _call(capsys, env.args("run", s1, out), spec)
    assert rc == 0 and payload["verdict"] == "PASS" and payload["stage"] == "run"
    names = [FAITHFUL] + [f"dump-bf16-swap-{l}" for l in (0, 1, 2)]
    for name in names:
        assert (out / f"trace-{name}" / "trace.json").is_file()
        assert (out / f"verdict-{name}.json").is_file()
    assert (out / "verdict.json").is_file() and (out / "SHA256SUMS").is_file()
    assert hashlib.sha256((out / "verdict.json").read_bytes()).hexdigest() == payload[
        "verdict_sha256"]
    summary = json.loads((out / "verdict.json").read_text())
    assert summary["verdict"] == "PASS" and summary["rc"] == 0
    assert summary["design_gate"]["pass"] is True and len(summary["dumps"]) == 4
    assert "torch_imported" in summary and "torch_blocked" in summary
    verdicts = _verdicts(out)
    for name, v in verdicts.items():
        hidden = v["tensors"]["hidden"]["checkpoints"]
        assert len(hidden) == 3
        for cp in hidden + [v["tensors"]["mixer"], v["tensors"]["logits"]]:
            assert {"shape", "s", "L", "pass", "verdict"} <= set(cp)
            if name == FAITHFUL:
                assert cp["separability"] is None and cp["replay_pass"] is None
            else:
                assert "separability" in cp and "replay_pass" in cp
        for entry in v["tensors"]["router"]["layers"]:
            assert {"layer", "d", "limit", "pass"} <= set(entry)
    assert any(cp["separability"] and cp["separability"]["separable"]
               for cp in verdicts["dump-bf16-swap-0"]["tensors"]["hidden"]["checkpoints"])
    for line in (out / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == sha
    root_text = str(tmp_path.parent)
    for path in out.rglob("*.json"):
        assert root_text not in path.read_text(), path
    assert root_text not in json.dumps(payload)


def _fresh(argv, art_dir):
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        f"sys.path[:0] = [{str(ROOT / 'tools' / 'amd')!r}, "
        f"{str(ROOT / 'tests' / 't0' / 'families')!r}, {str(ROOT)!r}]\n"
        "from synth_qwen4_model import tiny_model_spec, MODEL_CHUNK_BYTES\n"
        "import goldens_qwen4\n"
        "sys.exit(goldens_qwen4.main(sys.argv[1:], spec=tiny_model_spec(), "
        "chunk_bytes=MODEL_CHUNK_BYTES))\n")
    done = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True,
                          cwd=ROOT)
    lines = [l for l in done.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, (done.stdout, done.stderr)
    return done.returncode, json.loads(lines[0])


def test_the_split_path_matches_run(env, s1, art, spec, capsys, tmp_path):
    ran = tmp_path / "out-ran"
    _call(capsys, env.args("run", s1, ran), spec)
    split = tmp_path / "out-split"
    for name in [FAITHFUL] + [f"dump-bf16-swap-{l}" for l in (0, 1, 2)]:
        rc, payload = _fresh(env.args("trace", s1, split, "--dump", name), art["dir"])
        assert rc == 0 and payload["status"] == "written" and payload["dump"] == name
    rc, payload = _fresh(env.args("trace", s1, split, "--dump", FAITHFUL), art["dir"])
    assert rc == 0 and payload["status"] == "present"
    rc, payload = _fresh(env.args("compare", s1, split), art["dir"])
    assert rc == 0 and payload["verdict"] == "PASS"
    a = json.loads((ran / "verdict.json").read_text())
    b = json.loads((split / "verdict.json").read_text())
    assert a["verdict"] == b["verdict"] and a["design_gate"]["pass"] == b["design_gate"]["pass"]
    assert b["torch_blocked"] is True and b["torch_imported"] is False
    va, vb = _verdicts(ran), _verdicts(split)
    assert set(va) == set(vb)
    for name in va:
        cps_a = va[name]["tensors"]["hidden"]["checkpoints"] + [va[name]["tensors"]["mixer"],
                                                                 va[name]["tensors"]["logits"]]
        cps_b = vb[name]["tensors"]["hidden"]["checkpoints"] + [vb[name]["tensors"]["mixer"],
                                                                 vb[name]["tensors"]["logits"]]
        for ca, cb in zip(cps_a, cps_b):
            assert cb["s"] == pytest.approx(ca["s"], rel=1e-9, abs=1e-15)
        assert va[name]["verdict"] == vb[name]["verdict"]


def test_s2_inert_control_is_info_and_the_summary_passes(env, s2, spec, capsys, tmp_path):
    dumps, ids = s2
    out = tmp_path / "out-s2"
    rc, payload = _call(capsys, env.args("run", dumps, out, ids=_write_ids(
        tmp_path / "ids-s2.json", ids)), spec)
    assert rc == 0 and payload["verdict"] == "PASS"
    verdicts = _verdicts(out)
    inert = verdicts["dump-bf16-swap-1"]
    assert inert["verdict"] == "INFO"
    assert inert["live"]["oracle"] is False and inert["live"]["engine"] is False
    assert inert["isolation"]["max_rel"] == 0.0
    assert verdicts["dump-bf16-swap-0"]["verdict"] == "PASS"
    assert verdicts[FAITHFUL]["verdict"] == "PASS"


def test_a_shifted_faithful_exits_one(env, art, s1, spec, capsys, tmp_path):
    base = tmp_path / "dumps-shift"
    stub_dump(art, MODEL_PROMPT, base / FAITHFUL, dtype="bfloat16", shift=(1, 0.5))
    shutil.copytree(s1 / "dump-bf16-swap-0", base / "dump-bf16-swap-0")
    out = tmp_path / "out-shift"
    rc, payload = _call(capsys, env.args("run", base, out), spec)
    assert rc == 1 and payload["verdict"] == "FAIL"
    assert payload["first_failure"] == f"{FAITHFUL}:hidden.1"


def test_an_unreachable_design_gate_exits_one(env, s1, spec, capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4_goldens, "SEP_S", 1e9)
    out = tmp_path / "out-gate"
    rc, payload = _call(capsys, env.args("run", s1, out), spec)
    assert rc == 1 and payload["first_failure"] == "design_gate"
    assert json.loads((out / "verdict.json").read_text())["design_gate"]["pass"] is False


def test_an_inconsistent_control_is_fail_consistency(env, art, s1, spec, capsys, tmp_path):
    base = tmp_path / "dumps-consist"
    shutil.copytree(s1 / FAITHFUL, base / FAITHFUL)
    shutil.copytree(s1 / "dump-bf16-swap-2", base / "dump-bf16-swap-2")
    hidden = np.load(base / "dump-bf16-swap-2" / "hidden.npy")
    hidden[0] *= 1.5
    np.save(base / "dump-bf16-swap-2" / "hidden.npy", hidden)
    out = tmp_path / "out-consist"
    rc, payload = _call(capsys, env.args("run", base, out), spec)
    assert rc == 1
    v = _verdicts(out)["dump-bf16-swap-2"]
    assert v["verdict"] == "FAIL" and v["first_failure"] == "consistency"
    assert v["consistency"]["pass"] is False


def test_scaled_affected_rows_exit_one_with_a_failed_replay(env, s1, spec, capsys, tmp_path):
    base = tmp_path / "dumps-scaled"
    shutil.copytree(s1 / FAITHFUL, base / FAITHFUL)
    shutil.copytree(s1 / "dump-bf16-swap-1", base / "dump-bf16-swap-1")
    router = np.load(base / FAITHFUL / "router.npy")
    rows = sorted(int(t) for t in np.nonzero(np.isin(router[1], (0, 1)).any(axis=1))[0])
    hidden = np.load(base / "dump-bf16-swap-1" / "hidden.npy")
    hidden[1][rows] *= 1.3
    np.save(base / "dump-bf16-swap-1" / "hidden.npy", hidden)
    out = tmp_path / "out-scaled"
    rc, payload = _call(capsys, env.args("run", base, out), spec)
    assert rc == 1
    v = _verdicts(out)["dump-bf16-swap-1"]
    assert v["verdict"] == "FAIL"
    assert v["tensors"]["hidden"]["checkpoints"][1]["replay_pass"] is False


def _mutated_dumps(s1, art, tmp_path, label, mutate):
    base = tmp_path / f"dumps-{label}"
    base.mkdir()
    shutil.copytree(s1 / FAITHFUL, base / FAITHFUL)
    shutil.copytree(s1 / "dump-bf16-swap-0", base / "dump-bf16-swap-0")
    mutate(base)
    return base


def test_input_errors_exit_two_and_leave_nothing_new(env, s1, art, spec, capsys, tmp_path):
    def two_faithful(base):
        shutil.copytree(base / FAITHFUL, base / "dump-bf16-faithful-2")

    def no_faithful(base):
        shutil.rmtree(base / FAITHFUL)

    def no_control(base):
        shutil.rmtree(base / "dump-bf16-swap-0")

    def float32(base):
        shutil.rmtree(base / FAITHFUL)
        stub_dump(art, MODEL_PROMPT, base / FAITHFUL, dtype="float32")

    cases = {"two_faithful": two_faithful, "no_faithful": no_faithful,
             "no_control": no_control, "float32": float32}
    for label, mutate in cases.items():
        base = _mutated_dumps(s1, art, tmp_path, label, mutate)
        out = tmp_path / f"out-{label}"
        before = _listing(out)
        rc, payload = _call(capsys, env.args("run", base, out), spec)
        assert rc == 2 and "error" in payload, label
        assert _listing(out) == before == set(), label
    # ids of a different prompt
    out = tmp_path / "out-ids"
    other = _write_ids(tmp_path / "other-ids.json", MODEL_PROMPT[:-1])
    rc, payload = _call(capsys, env.args("run", s1, out, ids=other), spec)
    assert rc == 2 and _listing(out) == set()
    # an unknown dump name
    out = tmp_path / "out-nope"
    rc, payload = _call(capsys, env.args("trace", s1, out, "--dump", "dump-bf16-nope"), spec)
    assert rc == 2 and _listing(out) == set()
    # compare with a missing trace
    out = tmp_path / "out-missing"
    rc, payload = _call(capsys, env.args("compare", s1, out), spec)
    assert rc == 2 and _listing(out) == set()


def test_compare_refuses_a_flipped_byte_and_an_existing_verdict(env, art, spec, capsys,
                                                                tmp_path):
    base = tmp_path / "dumps-small"
    base.mkdir()
    stub_dump(art, MODEL_PROMPT, base / FAITHFUL, dtype="bfloat16")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=_swap_cls(1), control=_control(1))
    out = tmp_path / "out-small"
    for name in (FAITHFUL, "dump-bf16-swap-1"):
        rc, payload = _call(capsys, env.args("trace", base, out, "--dump", name), spec)
        assert rc == 0 and payload["status"] == "written"
    logits = out / f"trace-{FAITHFUL}" / "logits.npy"
    raw = bytearray(logits.read_bytes())
    raw[-1] ^= 0x01
    logits.write_bytes(bytes(raw))
    before = _listing(out)
    rc, payload = _call(capsys, env.args("compare", base, out), spec)
    assert rc == 2 and "sha256" in payload["error"] and _listing(out) == before
    raw[-1] ^= 0x01
    logits.write_bytes(bytes(raw))
    rc, payload = _call(capsys, env.args("compare", base, out), spec)
    assert rc == 0
    again = _listing(out)
    rc, payload = _call(capsys, env.args("compare", base, out), spec)
    assert rc == 2 and "verdict.json" in payload["error"] and _listing(out) == again
    # run into a non-empty --out
    rc, payload = _call(capsys, env.args("run", base, out), spec)
    assert rc == 2 and _listing(out) == again


def test_the_memory_guard_exits_75_and_76(env, s1, spec, capsys, tmp_path, monkeypatch):
    low = tmp_path / "meminfo-low"
    low.write_text("MemAvailable:     1048576 kB\n")
    out = tmp_path / "out-75"
    rc, payload = _call(capsys, env.args("trace", s1, out, "--dump", FAITHFUL,
                                         meminfo_path=low), spec)
    assert rc == 75 and "error" in payload and _listing(out) == set()

    def cut(self, stage):
        raise pack_qwen4.PackCut(f"cut at {stage}")

    monkeypatch.setattr(pack_qwen4.MemoryGuard, "checkpoint", cut)
    out = tmp_path / "out-76"
    rc, payload = _call(capsys, env.args("trace", s1, out, "--dump", FAITHFUL), spec)
    assert rc == 76 and "error" in payload
    assert not [p for p in _listing(out) if p.startswith("trace-")]


def test_the_dr2_ids_file_is_valid_under_the_real_spec():
    from oracle_qwen4 import read_ids
    ids = read_ids(ROOT / "tools" / "amd" / "qwen4_dr2_ids.json", QWEN4)
    assert len(ids) == 8

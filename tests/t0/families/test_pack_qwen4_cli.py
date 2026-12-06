"""CLI tests (step 11): exit codes 0, 1, 2 and 75, nothing created on a refusal, and a full
synthetic pack and verify in process.

Every subprocess passes `--oom-adj-path` to a temp file and CAP is unset, so nothing is
written outside tmp_path and the runner's oom_score_adj is never touched.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

ROOT = Path(__file__).resolve().parents[3]
CLI = ROOT / "tools" / "amd" / "pack_qwen4.py"
FREE_KB = 67_108_864


def _run(args, ckpt, cwd=ROOT, extra_env=None):
    env = dict(os.environ)
    env.pop("CAP", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, str(CLI)] + args, cwd=cwd, env=env,
                          capture_output=True, text=True)


@pytest.fixture()
def fx(tmp_path):
    ckpt = tmp_path / "ckpt"
    out = write_synth_qwen4(ckpt)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable:    {FREE_KB} kB\n")
    adj = tmp_path / "oom_score_adj"
    adj.touch()
    out_dir = tmp_path / "artifact"
    return {"fx": out, "ckpt": ckpt, "meminfo": meminfo, "adj": adj, "out": out_dir,
            "tmp": tmp_path}


def test_help_exits_zero_without_torch(tmp_path):
    adj = tmp_path / "adj"
    adj.touch()
    r = _run(["pack", "--help"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "usage" in r.stdout


def test_in_repo_output_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    bad = ROOT / "build" / "pack-qwen4-test"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(bad),
              "--oom-adj-path", str(adj)], tmp_path)
    assert r.returncode == 2
    assert not bad.exists()


def test_low_memory_refused_exit_75(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable:    1024 kB\n")
    out = tmp_path / "artifact"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(out), "--meminfo", str(meminfo),
              "--oom-adj-path", str(adj)], tmp_path)
    assert r.returncode == 75
    assert not out.exists()


def test_missing_meminfo_refused_exit_75(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    out = tmp_path / "artifact"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(out),
              "--meminfo", str(tmp_path / "absent"), "--oom-adj-path", str(adj)], tmp_path)
    assert r.returncode == 75
    assert not out.exists()


def test_cap_inside_the_repo_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    cap = ROOT / "build" / "pack-qwen4-cap-test"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(tmp_path / "artifact"),
              "--oom-adj-path", str(adj)], tmp_path, extra_env={"CAP": str(cap)})
    assert r.returncode == 2
    assert not cap.exists()            # a refused CAP never creates a directory, let alone writes


def test_cap_inside_the_checkpoint_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    cap = ckpt / "capture"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(tmp_path / "artifact"),
              "--oom-adj-path", str(adj)], tmp_path, extra_env={"CAP": str(cap)})
    assert r.returncode == 2
    assert not cap.exists()


def test_cap_capture_written_when_the_directory_is_valid(tmp_path):
    ckpt = tmp_path / "ckpt"
    write_synth_qwen4(ckpt)
    adj = tmp_path / "adj"
    adj.touch()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable:    1024 kB\n")   # the run itself is refused with exit 75
    cap = tmp_path / "cap"
    r = _run(["pack", "--checkpoint", str(ckpt), "--out", str(tmp_path / "artifact"),
              "--meminfo", str(meminfo), "--oom-adj-path", str(adj)], tmp_path,
             extra_env={"CAP": str(cap)})
    assert r.returncode == 75
    line = json.loads((cap / "pack_qwen4.json").read_text())
    assert line["exit_code"] == 75 and line["ok"] is False


def _cli_module():
    spec = importlib.util.spec_from_file_location("pack_qwen4_cli", CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cli_args(fx, command, extra=()):
    return [command, "--checkpoint", str(fx["ckpt"]), "--out", str(fx["out"]),
            "--sums", str(fx["ckpt"] / "SHA256SUMS"), "--table", str(fx["ckpt"] / "tensors.csv"),
            "--meminfo", str(fx["meminfo"]), "--oom-adj-path", str(fx["adj"]),
            "--allow-buffered"] + list(extra)


def test_full_pack_and_verify_in_process(fx, monkeypatch, capsys):
    monkeypatch.delenv("CAP", raising=False)
    mod = _cli_module()
    hooks = dict(geom=fx["fx"]["geometry"], spec=fx["fx"]["spec"], sums_pin=fx["fx"]["sums"])
    rc = mod.main(_cli_args(fx, "pack"), quantizer_factory=lambda device: NpQuantizer(), **hooks)
    assert rc == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["ok"] is True and line["exit_code"] == 0
    rc = mod.main(_cli_args(fx, "verify", ["--allow-same-process"]),
                  quantizer_factory=lambda device: NpQuantizer(), **hooks)
    assert rc == 0
    assert (fx["out"] / "manifest.json").exists()

    copy = fx["tmp"] / "copy"
    shutil.copytree(fx["out"], copy)
    (copy / "manifest.json").unlink()
    blob = bytearray((copy / "experts.bin").read_bytes())
    blob[len(blob) // 2] ^= 0x01
    (copy / "experts.bin").write_bytes(bytes(blob))
    fx["out"] = copy
    rc = mod.main(_cli_args(fx, "verify", ["--allow-same-process"]),
                  quantizer_factory=lambda device: NpQuantizer(), **hooks)
    assert rc == 1
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["ok"] is False and line["mismatches"] >= 1
    assert (copy / "verify-report.json").exists()
    assert not (copy / "manifest.json").exists()


def test_corrupt_pack_json_gives_exit_2(fx, monkeypatch, capsys):
    monkeypatch.delenv("CAP", raising=False)
    mod = _cli_module()
    hooks = dict(geom=fx["fx"]["geometry"], spec=fx["fx"]["spec"], sums_pin=fx["fx"]["sums"])
    assert mod.main(_cli_args(fx, "pack"), quantizer_factory=lambda device: NpQuantizer(),
                    **hooks) == 0
    copy = fx["tmp"] / "copy-corrupt"
    shutil.copytree(fx["out"], copy)
    (copy / "manifest.json").unlink(missing_ok=True)  # pack() never writes one; verify must not
    (copy / "pack.json").write_bytes(b"{ not json")   # a corrupt pack.json is a usage error
    fx["out"] = copy
    rc = mod.main(_cli_args(fx, "verify", ["--allow-same-process"]),
                  quantizer_factory=lambda device: NpQuantizer(), **hooks)
    assert rc == 2
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["exit_code"] == 2
    assert line["error"].startswith("JSONDecodeError")


def test_np_quantizer_identity():
    assert NpQuantizer.identity == {"impl": "tests.synth_qwen4_pack.NpQuantizer", "device": "cpu"}

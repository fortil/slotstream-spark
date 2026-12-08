"""Host chain tests of tools/amd/goldens_chain.sh on the Mac: bash 3.2 syntax, the dry-run
container plan, the refusals, and the real-mode flow driven by a fake `podman` that runs the
CLI on the tiny fixture (the abort, the resume and the host-check failure included)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from stub_qwen4_oracle import SwappedExperts, stub_dump
from synth_qwen4_model import MODEL_PROMPT, model_artifact

ROOT = Path(__file__).resolve().parents[3]
CHAIN = ROOT / "tools" / "amd" / "goldens_chain.sh"
DIGEST = "sha256:384aa1fecef6a841832e0d5552949977330308d8c25e212a94f5e8dfcc061cae"

needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is missing")
needs_real = pytest.mark.skipif(
    any(shutil.which(t) is None for t in ("jq", "sha256sum", "timeout")),
    reason="jq, sha256sum or timeout is missing")


def _chain(args, env=None, cwd=None):
    return subprocess.run(["bash", str(CHAIN), *args], capture_output=True, text=True,
                          env=env, cwd=cwd)


def _meta_dumps(base, controls=("swap-0", "swap-20", "swap-39"), faithful=("faithful",)):
    base.mkdir(parents=True, exist_ok=True)
    for name in faithful:
        d = base / f"dump-bf16-{name}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"control": None}))
    for name in controls:
        d = base / f"dump-bf16-{name}"
        d.mkdir()
        (d / "meta.json").write_text(json.dumps(
            {"control": {"kind": "swap", "layer": int(name.split("-")[1]), "experts": [0, 1]}}))
    return base


@pytest.fixture
def layout(tmp_path):
    for name in ("tree", "pydeps", "artifact"):
        (tmp_path / name).mkdir()
    dumps = _meta_dumps(tmp_path / "dumps")
    return {"tree": tmp_path / "tree", "pydeps": tmp_path / "pydeps",
            "artifact": tmp_path / "artifact", "dumps": dumps, "out": tmp_path / "out",
            "cap": tmp_path / "cap", "root": tmp_path}


def _argv(layout, *, dry=True, **over):
    parts = [over.get(k, layout[k]) for k in ("tree", "pydeps", "artifact", "dumps", "out",
                                              "cap")]
    return (["--dry-run"] if dry else []) + [str(p) for p in parts]


def test_the_script_is_syntactically_valid_bash():
    done = subprocess.run(["bash", "-n", str(CHAIN)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@needs_jq
def test_dry_run_prints_the_five_pinned_containers(layout):
    done = _chain(_argv(layout))
    assert done.returncode == 0, done.stderr
    runs = [l for l in done.stdout.splitlines() if "podman run" in l]
    assert len(runs) == 5
    assert "trace --dump dump-bf16-faithful" in runs[0]
    assert "dump-bf16-swap-0" in runs[1] and "dump-bf16-swap-20" in runs[2]
    assert "dump-bf16-swap-39" in runs[3]
    assert runs[4].split("goldens_qwen4.py")[1].split()[0] == "compare-v2"
    assert "--v1-verdict /work/db/sources/runs/2026/12/20261208T160916-qwen4-goldens/" \
        "verdict.json" in runs[4]
    for line in runs:
        for needle in (DIGEST, "--network=none", "--read-only", "--memory=6g", "--cpus=4",
                       "PYTHONPATH=/work:/pydeps", "oom_score_adj"):
            assert needle in line, needle
        words = line.split()
        mounts = [words[i + 1] for i, w in enumerate(words) if w == "-v"]
        assert len(mounts) == 5
        writable = [m for m in mounts if not m.endswith(":ro")]
        assert len(writable) == 1 and writable[0].endswith(":/out")
    assert "sha256sum -c --quiet SHA256SUMS" in done.stdout
    assert not layout["out"].exists() and not layout["cap"].exists()


@needs_jq
def test_refusals_exit_two(layout, tmp_path):
    assert _chain(_argv(layout)[:-1]).returncode == 2          # five arguments
    assert _chain(["--dry-run"] + _argv(layout)).returncode == 2   # seven arguments
    inside = layout["tree"] / "out"
    assert _chain(_argv(layout, out=inside)).returncode == 2   # OUT inside TREE
    assert _chain(_argv(layout, cap=layout["out"])).returncode == 2   # OUT == CAP
    assert _chain(_argv(layout, cap=layout["out"] / "cap")).returncode == 2   # CAP inside OUT
    assert _chain(_argv(layout, out=layout["root"])).returncode == 2   # OUT contains TREE
    assert _chain(_argv(layout, tree=tmp_path / "nope")).returncode == 2   # missing TREE
    layout["out"].mkdir()
    (layout["out"] / "verdict.json").write_text("{}")
    assert _chain(_argv(layout)).returncode == 2               # an existing verdict.json
    (layout["out"] / "verdict.json").unlink()
    env = dict(os.environ, GOLDENS_IMAGE="docker.io/example/image:latest")
    done = _chain(_argv(layout), env=env)
    assert done.returncode == 2 and "sha256" in done.stderr


@needs_jq
def test_dump_refusals_exit_two(layout, tmp_path):
    two = _meta_dumps(tmp_path / "two", controls=("swap-0",), faithful=("faithful", "faithful-2"))
    assert _chain(_argv(layout, dumps=two)).returncode == 2
    none = _meta_dumps(tmp_path / "none", controls=())
    assert _chain(_argv(layout, dumps=none)).returncode == 2
    (tmp_path / "empty").mkdir()
    assert _chain(_argv(layout, dumps=tmp_path / "empty")).returncode == 2
    bad = _meta_dumps(tmp_path / "bad", controls=("swap-0",))
    (bad / "dump-bf16-swap-0" / "meta.json").write_text("not json")
    done = _chain(_argv(layout, dumps=bad))
    assert done.returncode == 2 and "meta.json" in done.stderr


# --- real mode, with a fake podman that runs the CLI on the tiny fixture -------------------

FAKE_PODMAN = '''#!{python}
import os, subprocess, sys
args = sys.argv[1:]
log = os.environ["FAKE_PODMAN_LOG"]
stale_dir = os.environ.get("FAKE_PODMAN_STALE")
if args[0] == "rm":
    with open(log, "a") as f:
        f.write("rm " + " ".join(args[1:]) + "\\n")
    if stale_dir and os.path.exists(os.path.join(stale_dir, args[-1])):
        os.remove(os.path.join(stale_dir, args[-1]))
    sys.exit(0)
mounts, name, i = {{}}, None, 1
while i < len(args):
    if args[i] == "--name":
        name, i = args[i + 1], i + 2
    elif args[i] == "-v":
        src, dst = args[i + 1].split(":")[:2]
        mounts[dst] = src
        i += 2
    else:
        i += 1
step = name[len("q4g-"):]
if stale_dir and os.path.exists(os.path.join(stale_dir, name)):
    sys.stderr.write("Error: the container name is already in use\\n")
    sys.exit(125)
with open(log, "a") as f:
    f.write(step + " " + " ".join(args) + "\\n")
if os.environ.get("FAKE_PODMAN_FAIL") == step:
    sys.exit(7)
rest = args[args.index("tools/amd/goldens_qwen4.py") + 1:]
mapped = []
j = 0
while j < len(rest):
    a = rest[j]
    mapped.append(a)
    if a in ("--artifact", "--dumps", "--out"):
        mapped.append(mounts["/" + a[2:] if a != "--dumps" else "/dumps"])
        if a == "--artifact":
            mapped[-1] = mounts["/artifact"]
        j += 1
    elif a == "--ids":
        mapped.append(os.path.join(mounts["/work"], rest[j + 1]))
        j += 1
    elif a == "--v1-verdict":
        mapped.append(mounts["/work"] + rest[j + 1][len("/work"):])
        j += 1
    j += 1
mapped += ["--allow-buffered", "--meminfo", os.environ["FAKE_MEMINFO"],
           "--oom-adj-path", os.environ["FAKE_OOM"]]
code = (
    "import sys\\n"
    "sys.modules['torch'] = None\\n"
    "sys.path[:0] = [{tools!r}, {fam!r}, {root!r}]\\n"
    "from synth_qwen4_model import tiny_model_spec, MODEL_CHUNK_BYTES\\n"
    "import goldens_qwen4\\n"
    "sys.exit(goldens_qwen4.main(sys.argv[1:], spec=tiny_model_spec(), "
    "chunk_bytes=MODEL_CHUNK_BYTES))\\n")
done = subprocess.run([sys.executable, "-c", code, *mapped])
if step == "compare" and os.environ.get("FAKE_PODMAN_TAMPER"):
    target = os.path.join(mounts["/out"], "trace-dump-bf16-faithful", "logits.npy")
    with open(target, "ab") as f:
        f.write(b"x")
sys.exit(done.returncode)
'''


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    art = model_artifact(tmp_path_factory)
    dumps = tmp_path_factory.mktemp("chain-dumps")
    stub_dump(art, MODEL_PROMPT, dumps / "dump-bf16-faithful", dtype="bfloat16")
    for layer in (0, 1):
        stub_dump(art, MODEL_PROMPT, dumps / f"dump-bf16-swap-{layer}", dtype="bfloat16",
                  weights_cls=type("S", (SwappedExperts,), {"SWAP": (layer, 0, 1)}),
                  control={"kind": "swap", "layer": layer, "experts": [0, 1]})
    return {"art": art["dir"], "dumps": dumps}


@pytest.fixture
def host(tmp_path, tiny):
    """A fake host: tree with run.sh and the ids file, the fake podman on PATH."""
    tree = tmp_path / "tree"
    (tree / "tools" / "amd").mkdir(parents=True)
    (tree / "tools" / "amd" / "run.sh").write_text(
        '#!/usr/bin/env bash\necho "health: mem_avail_mib=65536 load1=0.1"\n')
    (tree / "tools" / "amd" / "qwen4_dr2_ids.json").write_text(json.dumps(MODEL_PROMPT))
    # the first run's verdict: it holds no trace hash, so every free trace is re-traced in compare-v2
    v1 = tree / "db" / "sources" / "runs" / "2026" / "12" / "20261208T160916-qwen4-goldens"
    v1.mkdir(parents=True)
    (v1 / "verdict.json").write_text(json.dumps({"traces": {}}))
    pydeps = tmp_path / "pydeps"
    pydeps.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "podman"
    fake.write_text(FAKE_PODMAN.format(
        python=sys.executable, tools=str(ROOT / "tools" / "amd"),
        fam=str(ROOT / "tests" / "t0" / "families"), root=str(ROOT)))
    fake.chmod(0o755)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable:    67108864 kB\n")
    oom = tmp_path / "oom"
    oom.write_text("")
    log = tmp_path / "podman.log"
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               FAKE_PODMAN_LOG=str(log), FAKE_MEMINFO=str(meminfo), FAKE_OOM=str(oom))
    env.pop("FAKE_PODMAN_FAIL", None)
    return {"tree": tree, "pydeps": pydeps, "artifact": Path(tiny["art"]),
            "dumps": Path(tiny["dumps"]), "out": tmp_path / "out", "env": env, "log": log,
            "root": tmp_path}


def _real(host, cap, **env_over):
    argv = [str(host["tree"]), str(host["pydeps"]), str(host["artifact"]),
            str(host["dumps"]), str(host["out"]), str(cap)]
    env = dict(host["env"], **env_over)
    return _chain(argv, env=env)


@needs_real
def test_real_mode_completes_aborts_resumes_and_catches_tampering(host):
    cap = host["root"] / "cap1"
    done = _real(host, cap, FAKE_PODMAN_FAIL="trace-dump-bf16-swap-0")
    assert done.returncode == 7, done.stderr
    assert (cap / "END").read_text().strip() == "status=aborted step=trace-dump-bf16-swap-0 rc=7"
    assert not (host["out"] / "verdict.json").exists()
    assert (host["out"] / "trace-dump-bf16-faithful").is_dir()
    assert "compare" not in (cap / "rc.txt").read_text()

    cap2 = host["root"] / "cap2"
    done = _real(host, cap2)
    assert done.returncode == 0, done.stderr + (cap2 / "END").read_text()
    end = (cap2 / "END").read_text().strip()
    assert end.startswith("status=complete compare_rc=0 verdict=PASS verdict_sha256=")
    assert end.endswith("host_check=ok")
    rc_lines = (cap2 / "rc.txt").read_text().splitlines()
    assert len(rc_lines) == 4 and all(" rc=0 " in l for l in rc_lines)
    assert json.loads((cap2 / "trace-dump-bf16-faithful.stdout.txt").read_text())[
        "status"] == "present"
    for name in ("verdict.json", "SHA256SUMS", "command.txt", "host-check.txt",
                 "health-before.txt", "health-after.txt", "compare.stdout.txt",
                 "compare.stderr.txt", "trace-dump-bf16-swap-1.json",
                 "verdict-dump-bf16-faithful.json"):
        assert (cap2 / name).is_file(), name
    assert not list(cap2.glob("*.npy"))
    command = (cap2 / "command.txt").read_text()
    assert str(host["root"]) not in command and "<tree>" in command and "<cap-dir>" in command
    summary = json.loads((cap2 / "verdict.json").read_text())
    assert summary["verdict"] == "PASS" and summary["rule"] == "parity31-real-v2"
    assert set(summary["free_trace_source"].values()) == {"retraced"}
    assert set(summary["pinned_traces"]) == set(summary["dumps"])
    sums = (host["out"] / "SHA256SUMS").read_text()
    for name in summary["dumps"]:
        assert f"trace-pinned-{name}/trace.json" in sums
        assert (cap2 / f"trace-pinned-{name}.json").is_file()
        v = json.loads((cap2 / f"verdict-{name}.json").read_text())
        assert v["rule"] == "parity31-real-v2" and v["pin"]["pass"] is True
        assert {"free", "pinned"} <= set(v)
        assert v["free"]["tensors"]["hidden"]["verdict"] == "INFO"
    assert "pinned" in (cap2 / "compare.stderr.txt").read_text()
    logged = host["log"].read_text()
    assert "--network=none" in logged and "compare-v2" in logged

    # a finished OUT refuses a second chain, and a copy of its traces re-judges cleanly
    assert _real(host, host["root"] / "cap3").returncode == 2
    again = host["root"] / "out2"
    again.mkdir()
    for d in host["out"].glob("trace-*"):
        shutil.copytree(d, again / d.name)
    host2 = dict(host, out=again)
    done = _real(host2, host["root"] / "cap4", FAKE_PODMAN_TAMPER="1")
    assert done.returncode == 3, done.stderr
    assert (host["root"] / "cap4" / "END").read_text().strip() == "status=host-check-failed"
    assert "MISMATCH" in (host["root"] / "cap4" / "host-check.txt").read_text()


@needs_real
def test_a_stale_container_of_a_killed_chain_is_removed_before_the_rerun(host):
    stale = host["root"] / "stale"
    stale.mkdir()
    (stale / "q4g-trace-dump-bf16-faithful").write_text("left by a SIGKILL")
    cap = host["root"] / "cap-stale"
    done = _real(host, cap, FAKE_PODMAN_STALE=str(stale))
    assert done.returncode == 0, done.stderr + (cap / "END").read_text()
    assert not list(stale.iterdir())
    assert "status=complete" in (cap / "END").read_text()
    lines = host["log"].read_text().splitlines()
    first_rm = lines.index("rm -f q4g-trace-dump-bf16-faithful")
    first_run = next(i for i, l in enumerate(lines)
                     if l.startswith("trace-dump-bf16-faithful "))
    assert first_rm < first_run
    for step in ("trace-dump-bf16-swap-0", "trace-dump-bf16-swap-1", "compare"):
        assert f"rm -f q4g-{step}" in lines

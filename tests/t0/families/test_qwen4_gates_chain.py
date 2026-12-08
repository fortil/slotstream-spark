"""Host chain tests of tools/amd/gates_chain_qwen4.sh on the Mac: bash syntax, the dry-run plan,
every refusal, the `--from` and `--until` windows, and the real-mode flow over a stub tree whose
`tools/amd/run.sh` fakes the per-step results next to a dummy `podman` on the PATH."""
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CHAIN = ROOT / "tools" / "amd" / "gates_chain_qwen4.sh"
STEPS = ("battery-gpu oracle-deps battery-oracle corpus prompts oracle-score engine-quality "
         "engine-tf engine-free oracle-generate judge-quality judge-toolcall threshold "
         "judge-memory").split()
ORACLE_STEPS = ("battery-oracle", "oracle-score", "oracle-generate")
JUDGES = ("judge-quality", "judge-toolcall", "judge-memory")

needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is missing")


def _chain(args, env=None):
    return subprocess.run(["bash", str(CHAIN), *map(str, args)], capture_output=True, text=True, env=env)


@pytest.fixture
def layout(tmp_path):
    for name in ("tree", "models"):
        (tmp_path / name).mkdir()
    return {"tree": tmp_path / "tree", "models": tmp_path / "models", "window": tmp_path / "window",
            "cap": tmp_path / "cap", "root": tmp_path}


def _argv(layout, *flags, **over):
    parts = [over.get("tree", layout["tree"]), over.get("models", layout["models"]),
             over.get("artifact", "qwen4-mixb-v1"), over.get("checkpoint", "qwen4-bf16"),
             over.get("window", layout["window"]), over.get("cap", layout["cap"])]
    return [*flags, *parts]


def test_the_script_is_syntactically_valid_bash():
    done = subprocess.run(["bash", "-n", str(CHAIN)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def _planned(stdout):
    return {line.split(" [")[0]: line for line in stdout.splitlines() if " [" in line.split(":")[0]}


def test_dry_run_lists_the_fourteen_steps_and_creates_nothing(layout):
    done = _chain(_argv(layout, "--dry-run"))
    assert done.returncode == 0, done.stderr
    planned = _planned(done.stdout)
    assert list(planned) == STEPS
    for step, line in planned.items():
        has_deps = "PYTHONPATH=/work:/cache/triton/oracle-pydeps" in line.replace("\\:", ":")
        has_offline = "HF_HUB_OFFLINE=1" in line and "TRANSFORMERS_OFFLINE=1" in line
        assert has_deps == has_offline == (step in ORACLE_STEPS), step
        assert ("transformers==5.26.0" in line) == (step == "oracle-deps"), step
        assert "bash tools/amd/run.sh slotstream-amd:local env HOME=/cache/triton/home" in line.replace("\\", "")
        assert "/opt/venv/bin/python" in line and "PYTHONDONTWRITEBYTECODE=1" in line
    assert "QWEN4_ORACLE_E2E=1" in planned["battery-oracle"] and "QWEN4_ORACLE_E2E" not in planned["battery-gpu"]
    assert "--no-verify" in planned["engine-tf"] and "--no-verify" in planned["engine-free"]
    assert "--no-verify" not in planned["engine-quality"]
    assert "--leak-from" in planned["judge-memory"]
    assert "--backend torch" in planned["engine-quality"].replace("\\", "")
    assert not layout["window"].exists() and not layout["cap"].exists()


@pytest.mark.parametrize("flags,expected", [
    (("--until", "engine-free"), STEPS[:9]),
    (("--from", "oracle-generate"), STEPS[9:]),
    (("--from", "corpus", "--until", "prompts"), ["corpus", "prompts"]),
    (("--from", "judge-memory"), ["judge-memory"])])
def test_from_and_until_select_the_steps(layout, flags, expected):
    if "--from" in flags:
        (layout["cap"] / "chain").mkdir(parents=True)
        (layout["cap"] / "chain" / "rc.txt").write_text("")
    done = _chain(_argv(layout, "--dry-run", *flags))
    assert done.returncode == 0, done.stderr
    assert list(_planned(done.stdout)) == list(expected)


def test_refusals_exit_two_before_any_container(layout, tmp_path):
    base = _argv(layout)
    assert _chain(base[:-1]).returncode == 2                                   # five arguments
    assert _chain(["--dry-run", *base, "extra"]).returncode == 2               # seven arguments
    assert _chain(_argv(layout, "--until", "nope")).returncode == 2            # unknown step
    assert _chain(_argv(layout, "--from", "nope")).returncode == 2
    assert _chain(_argv(layout, "--from", "judge-memory", "--until", "corpus")).returncode == 2
    assert _chain(_argv(layout, "--bogus")).returncode == 2                    # unknown option
    colon = tmp_path / "a:b"
    colon.mkdir()
    assert _chain(_argv(layout, window=colon)).returncode == 2                 # a colon
    spaced = tmp_path / "a b"
    spaced.mkdir()
    assert _chain(_argv(layout, cap=spaced)).returncode == 2                   # a space
    assert _chain(_argv(layout, window=layout["tree"] / "w")).returncode == 2  # WINDOW inside TREE
    assert _chain(_argv(layout, cap=layout["models"] / "c")).returncode == 2   # CAP_ROOT inside MODELS
    assert _chain(_argv(layout, window=layout["root"])).returncode == 2        # WINDOW contains TREE
    assert _chain(_argv(layout, cap=layout["window"] / "c")).returncode == 2   # CAP_ROOT inside WINDOW
    assert _chain(_argv(layout, tree=tmp_path / "missing")).returncode == 2    # missing TREE
    assert _chain(_argv(layout, artifact="a/b")).returncode == 2               # a model path, not a name
    assert _chain(_argv(layout, checkpoint="")).returncode == 2
    layout["cap"].mkdir()
    (layout["cap"] / "old").write_text("x")
    assert _chain(_argv(layout)).returncode == 2                               # CAP_ROOT not empty
    assert _chain(_argv(layout, "--from", "corpus")).returncode == 2           # no chain/rc.txt
    assert not layout["window"].exists()


def test_real_mode_refuses_without_podman_or_jq(layout):
    env = dict(os.environ, PATH="/usr/bin:/bin")
    if shutil.which("podman", path="/usr/bin:/bin"):
        pytest.skip("podman is installed in the base PATH")
    done = _chain(_argv(layout), env=env)
    assert done.returncode == 2 and "podman is missing" in done.stderr
    assert not layout["window"].exists() and not layout["cap"].exists()


# --- real mode over a stub tree ---------------------------------------------------------------------
FAKE_RUN = r'''#!/bin/bash
# the stub of tools/amd/run.sh: fakes each step's rc, stderr and outputs under $SLOTSTREAM_TRITON_CACHE
if [ "$1" = "status" ]; then echo "health: fake"; exit 0; fi
G="$SLOTSTREAM_TRITON_CACHE/gates"
A="aaaaaaaaaaaa1111111111111111111111111111111111111111111111111111"
B="bbbbbbbbbbbb2222222222222222222222222222222222222222222222222222"
C="cccccccccccc3333333333333333333333333333333333333333333333333333"
args="$*"
step=""
case "$args" in
  *test_qwen4_gates_gpu.py*) step=battery-gpu ;;
  *"pip install"*) step=oracle-deps ;;
  *test_qwen4_oracle_bf16.py*) step=battery-oracle ;;
  *"gate_quality_qwen4.py corpus"*) step=corpus ;;
  *"gate_toolcall_qwen4.py prompts"*) step=prompts ;;
  *"oracle_bf16_qwen4.py score"*) step=oracle-score ;;
  *"gate_quality_qwen4.py engine"*) step=engine-quality ;;
  *"gate_toolcall_qwen4.py engine-tf"*) step=engine-tf ;;
  *"gate_toolcall_qwen4.py engine-free"*) step=engine-free ;;
  *"oracle_bf16_qwen4.py generate"*) step=oracle-generate ;;
  *"gate_quality_qwen4.py judge"*) step=judge-quality ;;
  *"gate_toolcall_qwen4.py judge"*) step=judge-toolcall ;;
  *"gate_memory_qwen4.py threshold"*) step=threshold ;;
  *"gate_memory_qwen4.py judge"*) step=judge-memory ;;
  *) echo "stub: unknown command $args" >&2; exit 99 ;;
esac
echo "$step" >> "$FAKE_LOG"
echo "stderr of $step" >&2
echo "stdout of $step"
if [ "${FAKE_FAIL_STEP:-}" = "$step" ]; then exit "${FAKE_FAIL_RC:-7}"; fi
verdict() {  # verdict DIR NAME
  mkdir -p "$1"
  echo "{\"rc\": 0, \"verdict\": \"$2\"}" > "$1/verdict.json"
  [ "$2" = "PASS" ]
}
case "$step" in
  oracle-deps) mkdir -p "$SLOTSTREAM_TRITON_CACHE/oracle-pydeps"; touch "$SLOTSTREAM_TRITON_CACHE/oracle-pydeps/transformers" ;;
  corpus) mkdir -p "$G/seq"; echo "{\"sha256\": \"$A\"}" > "$G/seq/quality.json"; echo "{}" > "$G/seq/corpus-meta.json" ;;
  prompts) mkdir -p "$G/seq"; echo "{\"sha256\": \"$B\", \"meta\": {\"k\": 1}}" > "$G/seq/tf.json"
           echo "{\"sha256\": \"$C\", \"meta\": {\"max_new\": 4}}" > "$G/seq/free.json" ;;
  oracle-score) mkdir -p "$G/oracle/score-${A:0:12}" "$G/oracle/score-${B:0:12}"
                echo "{}" > "$G/oracle/score-${A:0:12}/score.json"; echo "{}" > "$G/oracle/score-${B:0:12}/score.json"
                touch "$G/oracle/score-${A:0:12}/rows.npz" ;;
  engine-quality) mkdir -p "$G/quality"; echo "{}" > "$G/quality/env.json"; echo "{}" > "$G/quality/engine-quality.json" ;;
  engine-tf) mkdir -p "$G/tf"; echo "{}" > "$G/tf/env.json"; echo "{}" > "$G/tf/engine-tf.json" ;;
  engine-free) mkdir -p "$G/free"; echo "{}" > "$G/free/env.json"; echo "{}" > "$G/free/engine-free.json" ;;
  oracle-generate) mkdir -p "$G/oracle-gen/gen-${C:0:12}"; echo "{}" > "$G/oracle-gen/generate.json"
                   echo "{}" > "$G/oracle-gen/gen-${C:0:12}/free-p00-high.json" ;;
  judge-quality) echo "{}" > /dev/null; mkdir -p "$G/judge-quality"; echo "{}" > "$G/judge-quality/quality-summary.json"
                 verdict "$G/judge-quality" "${FAKE_V_QUALITY:-PASS}" ;;
  judge-toolcall) mkdir -p "$G/judge-toolcall"; echo "{}" > "$G/judge-toolcall/toolcall-summary.json"
                  verdict "$G/judge-toolcall" "${FAKE_V_TOOLCALL:-PASS}" ;;
  threshold) mkdir -p "$G/threshold"; echo "{\"all_ok\": true}" > "$G/threshold/threshold.json" ;;
  judge-memory) mkdir -p "$G/judge-memory"; echo "{}" > "$G/judge-memory/memory-summary.json"
                verdict "$G/judge-memory" "${FAKE_V_MEMORY:-PASS}" ;;
esac
'''


@pytest.fixture
def real(layout, tmp_path, monkeypatch):
    run = layout["tree"] / "tools" / "amd" / "run.sh"
    run.parent.mkdir(parents=True)
    run.write_text(FAKE_RUN)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    podman = bindir / "podman"
    podman.write_text("#!/bin/sh\nexit 0\n")
    podman.chmod(podman.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "fake.log"))
    for key in ("FAKE_FAIL_STEP", "FAKE_FAIL_RC", "FAKE_V_QUALITY", "FAKE_V_TOOLCALL", "FAKE_V_MEMORY"):
        monkeypatch.delenv(key, raising=False)
    return layout


def _rc_lines(layout):
    return (layout["cap"] / "chain" / "rc.txt").read_text().splitlines()


def _captures(layout):
    return {g: next(layout["cap"].glob(f"*-familias-qwen4-gate-{g}")) for g in ("quality", "toolcall", "memory")}


@needs_jq
def test_a_full_run_assembles_three_captures(real):
    done = _chain(_argv(real))
    assert done.returncode == 0, done.stderr
    lines = _rc_lines(real)
    assert [l.split()[0] for l in lines] == STEPS and all("rc=0" in l for l in lines)
    assert all(len(l.split()) == 2 for l in lines)
    assert (real["cap"] / "chain" / "END").read_text().strip() == "status=complete quality=PASS toolcall=PASS memory=PASS"
    for step, gate in (("corpus", "quality"), ("prompts", "toolcall"), ("threshold", "memory")):
        assert (real["cap"] / gate / f"{step}.stdout.txt").read_text().strip() == f"stdout of {step}"
        assert (real["cap"] / gate / f"{step}.stderr.txt").read_text().strip() == f"stderr of {step}"
    caps = _captures(real)
    for gate, d in caps.items():
        assert json.loads((d / "verdict.json").read_text())["verdict"] == "PASS"
        assert (d / "END").read_text() == (real["cap"] / "chain" / "END").read_text()
        assert (d / "rc.txt").read_text() == (real["cap"] / "chain" / "rc.txt").read_text()
        assert not list(d.glob("*.npz")) and not list(d.glob("**/sequences*"))
    assert (caps["toolcall"] / "free-p00-high.json").exists() and (caps["toolcall"] / "generate.json").exists()
    meta = json.loads((caps["toolcall"] / "prompts-meta.json").read_text())
    assert meta["tf"]["sha256"].startswith("bbbbbbbbbbbb") and meta["free"]["meta"] == {"max_new": 4}
    assert (caps["quality"] / "score.json").exists() and (caps["quality"] / "corpus-meta.json").exists()
    assert (caps["quality"] / "corpus.stdout.txt").exists() and (caps["memory"] / "threshold.json").exists()
    for name in ("health-before.txt", "health-after.txt", "command.txt", "memory-summary.json"):
        assert (caps["memory"] / name).exists(), name
    for path in real["cap"].rglob("*"):
        if path.is_file():
            body = path.read_text(errors="replace").lower()
            assert "wall" not in body and "elapsed" not in body, path.name


@needs_jq
def test_a_failing_judge_does_not_abort(real, monkeypatch):
    monkeypatch.setenv("FAKE_V_TOOLCALL", "FAIL")
    done = _chain(_argv(real))
    assert done.returncode == 1
    assert (real["cap"] / "chain" / "END").read_text().strip() == "status=complete quality=PASS toolcall=FAIL memory=PASS"
    assert "judge-toolcall rc=1" in _rc_lines(real) and len(_rc_lines(real)) == 14
    assert all((d / "verdict.json").exists() for d in _captures(real).values())


@needs_jq
def test_an_abort_exits_with_the_step_rc_and_resume_appends(real, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_STEP", "engine-tf")
    monkeypatch.setenv("FAKE_FAIL_RC", "7")
    done = _chain(_argv(real))
    assert done.returncode == 7
    assert (real["cap"] / "chain" / "END").read_text().strip() == "status=aborted step=engine-tf rc=7"
    assert _rc_lines(real)[-1] == "engine-tf rc=7" and len(_rc_lines(real)) == 8
    assert not list(real["cap"].glob("*-familias-qwen4-gate-*"))
    monkeypatch.delenv("FAKE_FAIL_STEP")
    done = _chain(_argv(real, "--from", "engine-tf"))
    assert done.returncode == 0, done.stderr
    lines = _rc_lines(real)
    assert len(lines) == 8 + 7 and lines[8].startswith("engine-tf rc=0") and lines[-1] == "judge-memory rc=0"
    assert (real["cap"] / "chain" / "END").read_text().startswith("status=complete")
    assert len(list(real["cap"].glob("*-familias-qwen4-gate-*"))) == 3


@needs_jq
def test_a_threshold_failure_aborts_because_only_judges_may_return_1(real, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_STEP", "threshold")
    monkeypatch.setenv("FAKE_FAIL_RC", "1")
    assert _chain(_argv(real)).returncode == 1
    assert (real["cap"] / "chain" / "END").read_text().strip() == "status=aborted step=threshold rc=1"


@needs_jq
def test_the_two_window_split_and_the_present_dependency(real, tmp_path):
    done = _chain(_argv(real, "--until", "engine-free"))
    assert done.returncode == 0, done.stderr
    assert (real["cap"] / "chain" / "END").read_text().strip() == "status=partial until=engine-free"
    assert len(_rc_lines(real)) == 9 and not list(real["cap"].glob("*-familias-qwen4-gate-*"))
    done = _chain(_argv(real, "--from", "oracle-generate"))
    assert done.returncode == 0, done.stderr
    assert (real["cap"] / "chain" / "END").read_text().startswith("status=complete")
    assert len(_rc_lines(real)) == 14
    # a second chain finds the dependency directory and does not start a container for it
    cap2 = tmp_path / "cap2"
    log_before = (tmp_path / "fake.log").read_text().count("oracle-deps")
    done = _chain(_argv(real, cap=cap2))
    assert done.returncode == 0, done.stderr
    assert "oracle-deps rc=0 present" in (cap2 / "chain" / "rc.txt").read_text()
    assert (tmp_path / "fake.log").read_text().count("oracle-deps") == log_before

"""The deploy battery of the on-demand Qwen4 service (wrapper idempotency, tree
sync, unit installer, flag parity, privacy).

PLAN-qwen4-service.md step 8. Part (a) drives the service wrapper with fake
preflight and podman fakes: a real start stamps `run/START` with UTC epoch
seconds, `podman rm --ignore` (never -f) clears a dead leftover before every
`podman run`, `--dry-run` and STOP-at-start create nothing, and a clean
stop-then-restart cycle ends with `END status=stopped phase=serve rc=0` twice.
Part (b) exercises `sync_qwen4_tree.sh --local`: the HEAD tar is archived,
hashed and verified, the swap replaces a stale tree without leftovers and
without touching sibling state, a bad ref fails closed. Part (c) drives
`install_qwen4_units.sh` with fake systemctl/systemd-analyze/loginctl on PATH:
all four units linked, only guardian and reposo timer enabled, Linger=no
enables nothing, `--check` passes and fails as expected. Part (d) pins flag
parity between the units and their scripts. Part (e) scans every new script
and unit with the private-terms checker. Torch stays blocked via sys.modules.
"""
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import private_terms_check as ptc  # noqa: E402
import qwen4_guardian as guardian_mod  # noqa: E402
import qwen4_reposo as reposo_mod  # noqa: E402

WRAPPER = ROOT / "tools" / "amd" / "qwen4_front_service.sh"
SYNC = ROOT / "tools" / "amd" / "sync_qwen4_tree.sh"
INSTALL = ROOT / "tools" / "amd" / "install_qwen4_units.sh"
GUARDIAN_PY = ROOT / "tools" / "amd" / "qwen4_guardian.py"
REPOSO_PY = ROOT / "tools" / "amd" / "qwen4_reposo.py"
FRONT_UNIT = ROOT / "deploy" / "slotstream-qwen4-front.service"
GUARDIAN_UNIT = ROOT / "deploy" / "slotstream-qwen4-guardian.service"
REPOSO_UNIT = ROOT / "deploy" / "slotstream-qwen4-reposo.service"
REPOSO_TIMER = ROOT / "deploy" / "slotstream-qwen4-reposo.timer"
ALL_UNITS = (FRONT_UNIT, GUARDIAN_UNIT, REPOSO_UNIT, REPOSO_TIMER)
NEW_FILES = (SYNC, INSTALL, GUARDIAN_PY, REPOSO_PY) + ALL_UNITS
FRONT_NAME = "slotstream-qwen4-front.service"
GUARDIAN_NAME = "slotstream-qwen4-guardian.service"
REPOSO_NAME = "slotstream-qwen4-reposo.service"
TIMER_NAME = "slotstream-qwen4-reposo.timer"

FAKE_OK = '#!/usr/bin/env bash\necho \'{"ok": true, "profile": "streamed", ' \
          '"gtt_used_mib": 1000, "mem_avail_mib": 60000, "floor_bytes": 12884901888}\'\n'
FAKE_PODMAN = '#!/usr/bin/env bash\n' \
              'echo "$*" >> "$FAKE_STATE/podman-calls.log"\n' \
              'case "$1" in\n' \
              '  run)\n' \
              '    shift\n' \
              '    ( trap "exit 0" TERM INT; while :; do sleep 1; done ) &\n' \
              '    child=$!\n' \
              '    echo "$child" > "$FAKE_STATE/fake.pid"\n' \
              '    trap "kill -TERM $child 2>/dev/null; exit 0" TERM INT\n' \
              '    wait "$child"\n' \
              '    ;;\n' \
              '  stop)\n' \
              '    pid=$(cat "$FAKE_STATE/fake.pid" 2>/dev/null || true)\n' \
              '    if [ -n "$pid" ] && ps -p "$pid" -o args= 2>/dev/null ' \
              '| grep -q "fake_podman.sh"; then\n' \
              '      kill -TERM "$pid" 2>/dev/null || true\n' \
              '      for _ in 1 2 3 4 5; do\n' \
              '        kill -0 "$pid" 2>/dev/null || break\n' \
              '        sleep 0.2\n' \
              '      done\n' \
              '    fi\n' \
              '    echo "fake-podman stop"\n' \
              '    ;;\n' \
              'esac\n'


@pytest.fixture(scope="module", autouse=True)
def _no_torch():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    yield
    mp.undo()


def write_fake(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    path.chmod(0o755)
    return path


def wrapper_env(tmp_path, *, podman=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    if podman is not None:
        env["QWEN4_FRONT_PODMAN"] = str(podman)
    return env


def wait_for_serve_pid(state, proc, seconds=60.0):
    pid_file = state / "fake.pid"
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not pid_file.exists():
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    return pid_file


# --- part (a): the wrapper stamps START, clears leftovers, restarts cleanly -------
def test_wrapper_start_stamps_run_start_and_clears_leftovers(tmp_path):
    fake = write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    podman = write_fake(tmp_path, "fake_podman.sh", FAKE_PODMAN)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    env = dict(wrapper_env(tmp_path, podman=podman),
               QWEN4_FRONT_PREFLIGHT_PY=str(fake), FAKE_STATE=str(state))
    proc = subprocess.Popen(
        ["bash", str(WRAPPER), "start", "--wait", "--retry-interval-s", "1",
         "--max-wait-s", "60", str(tree), str(models), "qwen4-35b-a3b-artifact",
         str(state)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        env=env)
    try:
        pid_file = wait_for_serve_pid(state, proc)
        assert pid_file.exists(), "the wrapper never reached the serve phase"
        start = (state / "run" / "START").read_text().strip()
        assert re.match(r"^\d+$", start), start
        assert abs(int(start) - time.time()) < 60  # UTC epoch seconds, just now
        calls = (state / "podman-calls.log").read_text().splitlines()
        assert calls[0] == f"rm --ignore slotstream-qwen4-front"
        assert calls[1].startswith("run ")
        assert not any("rm -f" in line for line in calls)
        assert not (tmp_path / "state" / "run" / "STOP").exists()
        stop = subprocess.run(["bash", str(WRAPPER), "stop", str(state)],
                              capture_output=True, text=True, timeout=60, env=env)
        assert stop.returncode == 0, stop.stderr
        proc.communicate(timeout=60)
        assert proc.returncode == 0
        end = (state / "run" / "END").read_text()
        assert re.match(r"^ts=\S+ status=stopped phase=serve rc=0$", end)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def test_wrapper_dry_run_and_stop_at_start_write_no_start_stamp(tmp_path):
    fake = write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    tree, models, state = tmp_path / "tree", tmp_path / "models", tmp_path / "state"
    tree.mkdir(); models.mkdir()
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", "--wait", "--dry-run", str(tree),
         str(models), "qwen4-35b-a3b-artifact", str(state)],
        capture_output=True, text=True, timeout=60,
        env=dict(wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 0
    assert not state.exists()  # dry-run creates nothing, not even run/START
    run_dir = state / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "STOP").write_text("1")
    proc = subprocess.run(
        ["bash", str(WRAPPER), "start", str(tree), str(models),
         "qwen4-35b-a3b-artifact", str(state)],
        capture_output=True, text=True, timeout=60,
        env=dict(wrapper_env(tmp_path), QWEN4_FRONT_PREFLIGHT_PY=str(fake)))
    assert proc.returncode == 0
    assert "stop trigger present at start: staying down" in proc.stderr
    assert not (run_dir / "START").exists()  # the STOP check precedes the stamp
    end = (run_dir / "END").read_text()
    assert re.match(r"^ts=\S+ status=stopped phase=preflight rc=0$", end)


def test_wrapper_clean_stop_then_restart_cycle(tmp_path):
    fake = write_fake(tmp_path, "fake_preflight.sh", FAKE_OK)
    podman = write_fake(tmp_path, "fake_podman.sh", FAKE_PODMAN)
    tree, models = tmp_path / "tree", tmp_path / "models"
    tree.mkdir(); models.mkdir()
    state = tmp_path / "state"
    env = dict(wrapper_env(tmp_path, podman=podman),
               QWEN4_FRONT_PREFLIGHT_PY=str(fake), FAKE_STATE=str(state))
    first_stamp = None
    for cycle in ("first", "second"):
        # a stale fake.pid from the previous cycle would let the wait return
        # instantly and race the fresh serve with the stop
        (state / "fake.pid").unlink(missing_ok=True)
        proc = subprocess.Popen(
            ["bash", str(WRAPPER), "start", "--wait", "--retry-interval-s", "1",
             "--max-wait-s", "60", str(tree), str(models), "qwen4-35b-a3b-artifact",
             str(state)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=env)
        try:
            pid_file = wait_for_serve_pid(state, proc)
            assert pid_file.exists(), f"{cycle} start never reached serve"
            stamp = int((state / "run" / "START").read_text().strip())
            if first_stamp is None:
                first_stamp = stamp
            else:
                assert stamp >= first_stamp  # every real launch refreshes START
            stop = subprocess.run(["bash", str(WRAPPER), "stop", str(state)],
                                  capture_output=True, text=True, timeout=60, env=env)
            assert stop.returncode == 0, stop.stderr
            proc.communicate(timeout=60)
            assert proc.returncode == 0
            end = (state / "run" / "END").read_text()
            assert re.match(r"^ts=\S+ status=stopped phase=serve rc=0$", end)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
    rc_lines = (state / "run" / "rc.txt").read_text().splitlines()
    assert sum(1 for line in rc_lines if line.endswith("serve rc=0")) == 2
    assert not (state / "run" / "STOP").exists()  # consumed by the first stop


# --- part (b): the durable tree sync --------------------------------------------------------------
def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def sha256_of(path):
    digest = subprocess.run(["shasum", "-a", "256", str(path)], capture_output=True,
                            text=True, check=True).stdout.split()[0]
    return digest


def test_sync_local_archives_swaps_and_stamps(tmp_path):
    dest = tmp_path / "tree"
    dest.mkdir()
    (dest / "stale-file.txt").write_text("old")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "keep.txt").write_text("sibling state")
    proc = subprocess.run(["bash", str(SYNC), "--local", str(dest)],
                          capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    stamp = (dest / ".deployed-commit").read_text()
    commit = re.search(r"^commit=([0-9a-f]{40})$", stamp, re.M).group(1)
    tar_hex = re.search(r"^tar_sha256=([0-9a-f]{64})$", stamp, re.M).group(1)
    assert commit == git("rev-parse", "HEAD")
    expected_hex = sha256_of(_archive_head(tmp_path))
    assert tar_hex == expected_hex
    assert not (dest / "stale-file.txt").exists()      # the swap left no stale files
    # git archive carries tracked files only: pin a tracked one
    assert (dest / "tools" / "amd" / "serve_qwen4.py").exists()
    assert (state_dir / "keep.txt").read_text() == "sibling state"  # never touched
    assert not list(tmp_path.glob(".tree-staging-*"))
    assert not list(tmp_path.glob(".tree-old-*"))


def _archive_head(tmp_path):
    tar_path = tmp_path / "head.tar"
    tar_path.write_bytes(subprocess.run(
        ["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"],
        capture_output=True, check=True).stdout)
    return tar_path


def test_sync_local_fails_closed_on_bad_ref(tmp_path):
    dest = tmp_path / "tree"
    dest.mkdir()
    (dest / "sentinel.txt").write_text("untouched")
    proc = subprocess.run(
        ["bash", str(SYNC), "--local", str(dest), "--ref", "not-a-ref"],
        capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert proc.returncode == 2
    assert "not a commit" in proc.stderr
    assert (dest / "sentinel.txt").read_text() == "untouched"
    assert not (dest / ".deployed-commit").exists()


def test_sync_refuses_without_a_target_and_without_amd_host(tmp_path, monkeypatch):
    monkeypatch.delenv("AMD_HOST", raising=False)
    proc = subprocess.run(["bash", str(SYNC)], capture_output=True, text=True,
                          timeout=120, cwd=str(ROOT))
    assert proc.returncode == 2
    assert "no ssh target" in proc.stderr


# --- part (c): the unit installer ------------------------------------------------------------------
FAKE_SYSTEMCTL = ('#!/usr/bin/env bash\n'
                  'echo "systemctl $*" >> "$FAKE_LOG"\n'
                  'if [ "$1" = "--user" ] && [ "$2" = "disable" ]; then\n'
                  '  rm -f "$FAKE_UNIT_DIR/$3"\n'
                  '  exit 0\n'
                  'fi\n'
                  'if [ "$1" = "--user" ] && [ "$2" = "is-enabled" ]; then\n'
                  '  case " $FAKE_ENABLED " in\n'
                  '    *" $3 "*) echo enabled ;;\n'
                  '    *) echo disabled ; exit 1 ;;\n'
                  '  esac\n'
                  'fi\n'
                  'exit 0\n')
FAKE_ANALYZE = ('#!/usr/bin/env bash\n'
                'echo "systemd-analyze $*" >> "$FAKE_LOG"\n'
                'exit ${FAKE_VERIFY_RC:-0}\n')
FAKE_LOGINCTL = ('#!/usr/bin/env bash\n'
                 'echo "loginctl $*" >> "$FAKE_LOG"\n'
                 'echo "Linger=${FAKE_LINGER:-yes}"\n')


def fake_bin_dir(tmp_path, log):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("systemctl", FAKE_SYSTEMCTL),
                       ("systemd-analyze", FAKE_ANALYZE),
                       ("loginctl", FAKE_LOGINCTL)):
        write_fake(bindir, name, body)
    return bindir


def installer_env(tmp_path, bindir, *, enabled="", linger="yes", verify_rc=0):
    log = tmp_path / "fake-calls.log"
    return {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path),
            "FAKE_LOG": str(log), "FAKE_ENABLED": enabled,
            "FAKE_LINGER": linger, "FAKE_VERIFY_RC": str(verify_rc),
            "FAKE_UNIT_DIR": str(tmp_path / "user-units")}, log


def link_all_units(unit_dir):
    unit_dir.mkdir(parents=True, exist_ok=True)
    for unit in ALL_UNITS:
        os.symlink(str(unit), str(unit_dir / unit.name))


def test_installer_links_and_enables_only_guardian_and_timer(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    env, log = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}")
    unit_dir = tmp_path / "user-units"
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir)],
        capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    for unit in ALL_UNITS:
        assert (unit_dir / unit.name).is_symlink()
        assert os.readlink(unit_dir / unit.name) == str(unit)
    calls = log.read_text()
    assert "systemctl --user daemon-reload" in calls
    assert f"systemctl --user enable {GUARDIAN_NAME} {TIMER_NAME}" in calls
    assert f"systemctl --user disable {FRONT_NAME}" not in calls
    assert f"systemctl --user start {GUARDIAN_NAME} {TIMER_NAME}" in calls
    assert "verify: ok" in proc.stdout


def test_installer_never_disables_the_linked_front(tmp_path):
    """systemd 259 removes a linked unit's symlink on disable (found live during
    the migration): the installer must clean stale enablement by unlinking only
    wants-dir links, so the front unit link survives every install."""
    bindir = fake_bin_dir(tmp_path, None)
    env, log = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}")
    unit_dir = tmp_path / "user-units"
    link_all_units(unit_dir)
    wants = unit_dir / "default.target.wants"
    wants.mkdir()
    (wants / FRONT_UNIT.name).symlink_to(str(FRONT_UNIT))
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir)],
        capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    assert (unit_dir / FRONT_UNIT.name).is_symlink(), "systemd 259 unlink modeled: the front link must survive"
    assert not (wants / FRONT_UNIT.name).exists(), "stale wants link must be cleaned"
    assert f"systemctl --user disable {FRONT_NAME}" not in log.read_text()


def test_installer_with_linger_no_enables_nothing(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    env, log = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}",
                             linger="no")
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir",
         str(tmp_path / "user-units"), "--no-start"],
        capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 2
    calls = log.read_text()
    assert "daemon-reload" in calls  # the link and reload happened
    assert "--user enable" not in calls  # nothing was enabled fail-closed
    assert not (tmp_path / "user-units" / GUARDIAN_NAME).exists() \
        or os.readlink(tmp_path / "user-units" / GUARDIAN_NAME)  # links may exist
    assert "linger is not yes" in proc.stderr


def test_installer_no_start_never_starts(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    env, log = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}")
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir",
         str(tmp_path / "user-units"), "--no-start"],
        capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "--user start" not in log.read_text()


def test_installer_check_passes_when_everything_matches(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    unit_dir = tmp_path / "user-units"
    link_all_units(unit_dir)
    env, _ = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}")
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir),
         "--check"], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "install_qwen4_units: check ok" in proc.stdout
    assert "front at boot: disabled (never enabled)" in proc.stdout


def test_installer_check_fails_when_front_is_enabled(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    unit_dir = tmp_path / "user-units"
    link_all_units(unit_dir)
    env, _ = installer_env(tmp_path, bindir,
                           enabled=f"{GUARDIAN_NAME} {TIMER_NAME} {FRONT_NAME}")
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir),
         "--check"], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 1
    assert "boot persistence belongs to guardian and timer only" in proc.stderr


def test_installer_check_fails_on_a_missing_link(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    unit_dir = tmp_path / "user-units"
    unit_dir.mkdir(parents=True)
    env, _ = installer_env(tmp_path, bindir, enabled=f"{GUARDIAN_NAME} {TIMER_NAME}")
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir),
         "--check"], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 1
    assert "is not linked" in proc.stderr


def test_installer_dry_run_touches_nothing(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    env, log = installer_env(tmp_path, bindir)
    unit_dir = tmp_path / "user-units"
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(ROOT), "--unit-dir", str(unit_dir),
         "--dry-run"], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stderr
    assert not unit_dir.exists()
    assert not log.exists()
    assert "dry-run" in proc.stdout
    assert f"enable {GUARDIAN_NAME} {TIMER_NAME}" in proc.stdout


def test_installer_refuses_a_tree_without_the_units(tmp_path):
    bindir = fake_bin_dir(tmp_path, None)
    env, _ = installer_env(tmp_path, bindir)
    empty_tree = tmp_path / "empty-tree"
    empty_tree.mkdir()
    proc = subprocess.run(
        ["bash", str(INSTALL), "--tree", str(empty_tree), "--unit-dir",
         str(tmp_path / "user-units")], capture_output=True, text=True,
        timeout=120, env=env)
    assert proc.returncode == 2
    assert "missing unit files" in proc.stderr


# --- part (d): flag parity between the units and their scripts ------------------------------------
def argparse_flags(module):
    opts = set()
    for action in module.build_parser()._actions:
        opts.update(action.option_strings)
    return opts


def exec_start_flags(unit_path):
    for line in unit_path.read_text().splitlines():
        if line.startswith("ExecStart="):
            return set(re.findall(r"--[A-Za-z0-9][A-Za-z0-9-]*", line))
    raise AssertionError(f"no ExecStart in {unit_path.name}")


def test_guardian_unit_flags_exist_in_the_guardian():
    flags = exec_start_flags(GUARDIAN_UNIT)
    assert flags, "the guardian unit passes no flags"
    assert flags <= argparse_flags(guardian_mod), flags - argparse_flags(guardian_mod)


def test_reposo_unit_flags_exist_in_the_checker():
    flags = exec_start_flags(REPOSO_UNIT)
    assert flags, "the reposo unit passes no flags"
    assert flags <= argparse_flags(reposo_mod), flags - argparse_flags(reposo_mod)


def test_front_unit_flags_exist_in_the_wrapper():
    flags = exec_start_flags(FRONT_UNIT)
    assert {"--wait", "--profile", "--image"} <= flags
    wrapper = WRAPPER.read_text()
    for flag in flags:
        assert f"{flag})" in wrapper, flag   # the wrapper's case statement handles it
    assert "stop ${STATE_DIR}" in FRONT_UNIT.read_text()
    assert "stop)" in wrapper


# --- part (e): the private-terms scan --------------------------------------------------------------
def test_new_scripts_and_units_pass_private_terms():
    terms = ptc.load_terms(ptc.resolve_terms_path(None))
    for path in NEW_FILES:
        found = list(ptc.scan_name(path.name, terms))
        found += list(ptc.scan_text(path.read_text(), terms))
        assert found == [], (path.name, found)


def test_new_scripts_carry_no_thermal_or_bulk_read_bans():
    for path in NEW_FILES:
        text = path.read_text()
        for banned in ("read_layer", "read_chunk", "fromfile", "pread", "os.open",
                       "scaling_max_freq", "cpufreq", "boost",
                       "/sys/devices/system/cpu/cpufreq"):
            assert banned not in text, (path.name, banned)

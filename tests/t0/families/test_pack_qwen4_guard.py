"""Guard tests (step 4): the memory preflight and cut, the oom_score_adj paths, the output
placement refusals, and the pinned vendored sums digest.

Every meminfo input is a fixture file under tmp_path, so the tests never read the real host
memory and pass on a CI runner that would fall under the 16 GiB preflight.
"""
import sys
from pathlib import Path

import pytest

from slotstream_spark.model.families.pack_qwen4 import (
    DM12_FLOOR_BYTES, PACK_BUDGET_BYTES, REPO_ROOT, SUMS_SHA256, MemoryGuard, PackCut,
    PackInputError, PackIntegrityError, PackRefused, check_out_dir, check_sums_pin,
    ensure_oom_score_adj, memory_decide, read_mem_available, verify_sha256sums,
)

GIB = 1 << 30


def _meminfo(path, free_bytes):
    Path(path).write_text(f"MemTotal:       33000000 kB\n"
                          f"MemAvailable:    {free_bytes // 1024} kB\n"
                          f"SwapFree:              0 kB\n")


def test_exact_fit_is_accepted(tmp_path):
    p = tmp_path / "meminfo"
    _meminfo(p, 16 * GIB)                      # 16,777,216 kB: floor 12 GiB + budget 4 GiB
    guard = MemoryGuard(p)
    assert guard.preflight() == 16 * GIB
    assert memory_decide(16 * GIB, DM12_FLOOR_BYTES, PACK_BUDGET_BYTES)


def test_one_kib_under_is_refused(tmp_path):
    p = tmp_path / "meminfo"
    _meminfo(p, 16 * GIB - 1024)               # 16,777,215 kB
    guard = MemoryGuard(p)
    with pytest.raises(PackRefused) as e:
        guard.preflight()
    assert e.value.exit_code == 75
    assert not memory_decide(16 * GIB - 1024, DM12_FLOOR_BYTES, PACK_BUDGET_BYTES)


def test_checkpoint_cut(tmp_path):
    p = tmp_path / "meminfo"
    _meminfo(p, 12_582_912 * 1024)             # exactly the 12 GiB floor
    guard = MemoryGuard(p)
    assert guard.checkpoint("experts:0") == 12_582_912 * 1024
    _meminfo(p, (12_582_912 - 1) * 1024)       # 1 KiB under the floor
    with pytest.raises(PackCut) as e:
        guard.checkpoint("experts:1")
    assert e.value.exit_code == 76
    assert [ev["stage"] for ev in guard.events] == ["experts:0", "experts:1"]


@pytest.mark.parametrize("content", ["", "MemFree: 100 kB\n"])
def test_blind_refusal(tmp_path, content):
    p = tmp_path / "meminfo"
    p.write_text(content)
    with pytest.raises(PackRefused):
        read_mem_available(p)
    guard = MemoryGuard(p)
    with pytest.raises(PackRefused):
        guard.preflight()


def test_missing_meminfo_refused(tmp_path):
    guard = MemoryGuard(tmp_path / "absent")
    with pytest.raises(PackRefused):
        guard.preflight()


def test_oom_score_adj(tmp_path):
    p = tmp_path / "oom_score_adj"
    p.touch()                                    # the path must exist, as /proc/self does
    assert ensure_oom_score_adj(p) == "1000"
    assert p.read_text() == "1000"
    with pytest.raises(PackRefused):
        ensure_oom_score_adj(tmp_path)                 # a directory: OSError on write
    missing = tmp_path / "not-there"
    if sys.platform == "darwin":
        assert ensure_oom_score_adj(missing) == "absent"
    else:
        with pytest.raises(PackRefused):
            ensure_oom_score_adj(missing)


def test_out_dir_refusals(tmp_path):
    inside_repo = REPO_ROOT / "build" / "pack-qwen4-test"
    with pytest.raises(PackInputError):
        check_out_dir(inside_repo, tmp_path)
    assert not inside_repo.exists()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    with pytest.raises(PackInputError):
        check_out_dir(ckpt / "out", ckpt)
    assert not (ckpt / "out").exists()
    with pytest.raises(PackInputError):
        check_out_dir(tmp_path, ckpt)                  # output containing the checkpoint
    ok = check_out_dir(tmp_path / "out", ckpt)
    assert ok == (tmp_path / "out").resolve()
    assert not ok.exists()


def test_sums_pin_is_the_vendored_file():
    import hashlib
    meta = REPO_ROOT / "third_party" / "qwen4-35b-a3b-metadata"
    sums = meta / "SHA256SUMS"
    vendored = meta / "SHA256SUMS.vendored"
    # the pin is the digest of the SHA256SUMS file the CLI passes by default, not of the
    # vendored list itself
    assert SUMS_SHA256 == hashlib.sha256(sums.read_bytes()).hexdigest()
    # and that digest is the SHA256SUMS entry recorded inside the pinned vendored list
    entry = next(line.split("  ", 1)[0] for line in vendored.read_text().splitlines()
                 if line.split("  ", 1)[1].strip() == "SHA256SUMS")
    assert SUMS_SHA256 == entry
    assert check_sums_pin() == SUMS_SHA256


def test_a_different_sums_file_refused_by_the_default_pin(tmp_path):
    # one altered digest: this sums file no longer hashes to the pin, so it is refused before
    # any checkpoint file is read (the required names below are never consulted)
    text = (REPO_ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "SHA256SUMS").read_text()
    other = tmp_path / "SHA256SUMS"
    other.write_text("0" * 64 + text[64:])
    with pytest.raises(PackInputError):
        verify_sha256sums(tmp_path, other, ["model-00001-of-00033.safetensors"])


def test_sums_pin_refused_when_the_vendored_entry_differs(tmp_path):
    # the second anti-tamper leg: a vendored list whose SHA256SUMS entry disagrees with the pin
    vendored = tmp_path / "SHA256SUMS.vendored"
    vendored.write_text("0" * 64 + "  SHA256SUMS\n")
    with pytest.raises(PackIntegrityError):
        check_sums_pin(vendored_path=vendored)

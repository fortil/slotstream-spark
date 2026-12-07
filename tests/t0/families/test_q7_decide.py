"""Mac tests of the Q7 tool and the window runbook: the decision table, the plan
refusals, the version pins and the runbook's path and character rules (no torch,
no GPU)."""
import json
import re
import statistics
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
TOOL_DIR = ROOT / "tools" / "amd"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(TOOL_DIR))

import q7_qsa_tile as q7  # noqa: E402
import docs_check  # noqa: E402
import runbook_check  # noqa: E402

RUNBOOK = TOOL_DIR / "Q7-WINDOW.md"
FUTURE_RECORDS = (
    "db/records/measurements/familias-qwen4-q7-qsa-tile.md",
    "db/records/decisions/familias-qwen4-q7-tile.md",
)


def _eligible_tile(bm):
    return {"compiled": {str(r): True for r in q7.ROWS},
            "shared": [[8, 32, 1, 32768], [16, 32, 1, 32768]],
            "parity": {str(r): 1e-3 for r in q7.ROWS},
            "deterministic": True}


def _summary(t8=None, t16=None, r1=1.0, r_last=1.0):
    t8 = t8 or _eligible_tile(8)
    t16 = t16 or _eligible_tile(16)
    return {"tiles": {"8": t8, "16": t16},
            "ratios": {"1": [r1], "2048": [r_last]}}


# --- (a) the decision table -----------------------------------------------------------
def test_decide_fast_decode_keeps_8():
    assert q7.decide(_summary(r1=1.05))["block_m"] == 8


def test_decide_slow_decode_keeps_16():
    assert q7.decide(_summary(r1=0.95))["block_m"] == 16


def test_decide_prefill_breaks_tie():
    assert q7.decide(_summary(r1=1.01, r_last=0.97))["block_m"] == 16


def test_decide_full_tie_keeps_8():
    out = q7.decide(_summary(r1=1.01, r_last=0.99))
    assert out["block_m"] == 8
    assert out["decision"] == "QSA_BLOCK_M_8"


def test_decide_compile_error_picks_other_tile():
    t8 = _eligible_tile(8)
    t8["compiled"] = {str(r): (r != 2048) for r in q7.ROWS}
    assert q7.decide(_summary(t8=t8))["block_m"] == 16


def test_decide_parity_failure_picks_other_tile():
    t16 = _eligible_tile(16)
    t16["parity"] = {str(r): 3e-2 for r in q7.ROWS}
    assert q7.decide(_summary(t16=t16))["block_m"] == 8


def test_decide_shared_overflow_picks_other_tile():
    t8 = _eligible_tile(8)
    t8["shared"] = [[8, 32, 1, 65_792], [16, 32, 1, 32_768]]
    assert q7.decide(_summary(t8=t8))["block_m"] == 16


def test_decide_missing_shared_record_picks_other_tile():
    """A tile with no shared-memory record at all (Triton attached no metadata)
    is not eligible: a vacuous max over an empty list must not pass."""
    t8 = _eligible_tile(8)
    t8["shared"] = [[16, 32, 1, 32_768]]          # every record belongs to BLOCK_M 16
    assert q7.decide(_summary(t8=t8))["block_m"] == 16


def test_decide_no_eligible_reopens():
    t8 = _eligible_tile(8)
    t8["compiled"] = {str(r): False for r in q7.ROWS}
    t16 = _eligible_tile(16)
    t16["parity"] = {str(r): 3e-2 for r in q7.ROWS}
    out = q7.decide(_summary(t8=t8, t16=t16))
    assert out["decision"] == "Q7_REOPEN" and out["block_m"] is None and out["rc"] == 1


# --- (b, c) the plan and the torch refusal ----------------------------------------------
def _run_tool(argv, extra=""):
    code = (f"import sys; sys.modules['torch']=None; sys.path.insert(0, sys.argv[1]); "
            f"{extra} import q7_qsa_tile; sys.exit(q7_qsa_tile.main(sys.argv[2:]))")
    return subprocess.run([sys.executable, "-c", code, str(TOOL_DIR), *argv],
                          cwd=ROOT, capture_output=True, text=True)


def test_plan_only_prints_without_torch(tmp_path):
    proc = _run_tool(["--plan-only"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["variants"] == [8, 16]
    assert plan["rows"] == [1, 256, 512, 2048]
    assert plan["selection_width"] == 2051
    assert plan["kv_cache_bytes"] == 67108864


def test_out_refused_without_torch(tmp_path):
    proc = _run_tool(["--out", str(tmp_path)])
    assert proc.returncode == 2


# --- (d) the version pins ----------------------------------------------------------------
def test_expected_versions_from_lock():
    pins = q7.expected_versions((ROOT / "requirements-amd.lock").read_text())
    assert pins["torch"] == "2.14.0a0+rocm7.15.0a20260721"
    assert pins["triton"] == "3.8.0+git4774139f.rocm7.15.0a20260721"


def test_version_check_uses_distribution_metadata(monkeypatch):
    """The comparison goes through a monkeypatched importlib.metadata.version, not the
    raw __version__ strings: a fake torch with a mismatching __version__ still passes
    when the distribution metadata reports the pin."""
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.9.0-wrong-raw-string"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    pins = {"torch": "2.14.0a0+rocm7.15.0a20260721", "triton": "3.8.0+git4774139f.rocm7.15.0a20260721"}
    monkeypatch.setattr("importlib.metadata.version", lambda name: pins[name])
    ok, message = q7.versions_match(pins)
    assert ok, message
    monkeypatch.setattr("importlib.metadata.version",
                        lambda name: "0.0.0-off" if name == "torch" else pins[name])
    ok, message = q7.versions_match(pins)
    assert not ok and "torch" in message


# --- (e) cache_is_cold --------------------------------------------------------------------
def test_cache_is_cold(tmp_path):
    assert q7.cache_is_cold(tmp_path) is True
    with_file = tmp_path / "with-file"
    with_file.mkdir()
    (with_file / "artifact.bin").write_bytes(b"x")
    assert q7.cache_is_cold(with_file) is False
    assert q7.cache_is_cold(tmp_path / "missing") is False


# --- (f) the timing statistics ----------------------------------------------------------
def test_block_medians_one_median_per_abba_quartet():
    """Per-replay times arrive as two legs per quartet; each quartet gets one median
    over both legs, and no quartet's values leak into the next."""
    replays = 3
    q0 = [10.0, 12.0, 11.0, 50.0, 52.0, 51.0]              # quartet 0, legs 1 and 2
    q1 = [20.0, 19.0, 21.0, 30.0, 32.0, 31.0]              # quartet 1, legs 1 and 2
    got = q7._block_medians(q0 + q1, 2, replays)
    assert got == [statistics.median(q0), statistics.median(q1)]


def test_block_medians_yields_exactly_one_median_per_quartet():
    """One quartet of two legs gives exactly one median over both legs, not one per
    replay block."""
    raw = [1.0] * 10 + [9.0] * 10
    assert q7._block_medians(raw, 1, 10) == [5.0]


def test_paired_ratios_pairs_by_replica_index():
    assert q7.paired_ratios([2.0, 4.0, 5.0], [1.0, 8.0, 5.0]) == [0.5, 2.0, 1.0]
    assert q7.paired_ratios([], []) == []


# --- (g) the runbook ------------------------------------------------------------------------
def _span_tokens(text):
    seen = set()
    for span in runbook_check.SPAN.findall(text):
        for tok in span.split():
            tok = tok.strip(",;:()")
            if not tok or tok in seen:
                continue
            seen.add(tok)
    return seen


def _skipped(tok):
    return (any(c in tok for c in "$<>*~=") or "://" in tok
            or tok.startswith("-") or tok.startswith("/"))


def test_runbook_paths_exist():
    text = RUNBOOK.read_text()
    missing = []
    for tok in _span_tokens(text):
        if _skipped(tok):
            continue
        if runbook_check.UNIT.match(tok):
            continue
        looks_path = ("/" in tok and not tok.endswith("/") or tok.endswith(runbook_check.EXTS)) \
            and re.match(r"^[\w./@+-]+$", tok)
        if looks_path and not (ROOT / tok).exists() and tok not in FUTURE_RECORDS:
            missing.append(tok)
    assert missing == []


def test_runbook_characters():
    text = RUNBOOK.read_text()
    bad = [f"{ch!r} ({name})" for ch, name in docs_check.FORBIDDEN.items() if ch in text]
    assert bad == []


def test_runbook_no_local_paths():
    text = RUNBOOK.read_text()
    hits = [name for pattern, name in docs_check.LOCAL if pattern.search(text)]
    assert hits == []

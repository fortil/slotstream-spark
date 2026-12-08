"""The window runbook of the three gates stays consistent with the tools, the chain and the
declared budgets: every repository path exists, every option exists in its tool's parser, every
step has its section and its exact command, and the numbers match what the code computes."""
import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from slotstream_spark.model.families.qwen4 import QWEN4

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import docs_check  # noqa: E402
import gate_memory_qwen4  # noqa: E402
import gate_quality_qwen4  # noqa: E402
import gate_toolcall_qwen4  # noqa: E402
import oracle_bf16_qwen4  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import runbook_check  # noqa: E402

RUNBOOK = ROOT / "tools" / "amd" / "GATES-WINDOW.md"
CHAIN = ROOT / "tools" / "amd" / "gates_chain_qwen4.sh"
FUTURE_RECORDS = ("db/records/measurements/familias-qwen4-gate-quality.md",
                  "db/records/measurements/familias-qwen4-gate-toolcall.md",
                  "db/records/measurements/familias-qwen4-gate-memory.md")
TOOLS = {"gate_quality_qwen4.py": gate_quality_qwen4, "gate_toolcall_qwen4.py": gate_toolcall_qwen4,
         "gate_memory_qwen4.py": gate_memory_qwen4, "oracle_bf16_qwen4.py": oracle_bf16_qwen4}
CHAIN_OPTIONS = {"--dry-run", "--from", "--until"}
ABS_PATH = re.compile(r"(?<![\w.])/(?:tmp|private|var|Users|home|Volumes|opt|mnt)/")


def _text():
    return RUNBOOK.read_text()


def _spans(text):
    return runbook_check.SPAN.findall(text)


def _span_tokens(text):
    seen = []
    for span in _spans(text):
        for tok in span.split():
            tok = tok.strip(",;:()")
            if tok and tok not in seen:
                seen.append(tok)
    return seen


def _skipped(tok):
    return (any(c in tok for c in "$<>*~=") or "://" in tok or tok.startswith("-")
            or tok.startswith("/"))


def _chain_steps():
    line = next(l for l in CHAIN.read_text().splitlines() if l.startswith("STEPS="))
    return line.split('"')[1].split()


def test_every_repository_path_in_a_code_span_exists():
    missing = []
    for tok in _span_tokens(_text()):
        if _skipped(tok) or runbook_check.UNIT.match(tok):
            continue
        looks_path = ("/" in tok and not tok.endswith("/") or tok.endswith(runbook_check.EXTS)) \
            and re.match(r"^[\w./@+-]+$", tok)
        if looks_path and not (ROOT / tok).exists() and tok not in FUTURE_RECORDS:
            missing.append(tok)
    assert missing == []


def test_characters_and_local_paths():
    text = _text()
    assert [f"{ch!r} ({name})" for ch, name in docs_check.FORBIDDEN.items() if ch in text] == []
    assert [name for pattern, name in docs_check.LOCAL if pattern.search(text)] == []
    assert not ABS_PATH.search(text.replace("/cache/", "").replace("/opt/", "").replace("/models/", ""))


def _subparsers(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices
    return {}


def test_every_option_of_a_tool_span_exists_in_its_parser():
    seen = set()
    for span in _spans(_text()):
        tokens = span.split()
        for name, module in TOOLS.items():
            at = next((i for i, t in enumerate(tokens) if t.endswith(name)), None)
            if at is None or at + 1 >= len(tokens):
                continue
            sub = tokens[at + 1]
            choices = _subparsers(module.build_parser())
            assert sub in choices, f"{name} has no subcommand {sub}"
            known = set(choices[sub]._option_string_actions)
            for tok in tokens[at + 2:]:
                if tok.startswith("--"):
                    assert tok in known, f"{name} {sub} has no {tok}"
            seen.add((name, sub))
    assert {("gate_quality_qwen4.py", s) for s in ("corpus", "engine", "judge", "record")} <= seen
    assert {("gate_toolcall_qwen4.py", s) for s in ("prompts", "engine-tf", "engine-free", "judge", "record")} <= seen
    assert {("gate_memory_qwen4.py", s) for s in ("plan", "threshold", "judge", "record")} <= seen
    assert {("oracle_bf16_qwen4.py", s) for s in ("plan", "score", "generate")} <= seen


def test_chain_options_and_step_names_exist():
    steps = _chain_steps()
    assert len(steps) == 14
    used = set()
    for span in _spans(_text()):
        tokens = span.split()
        if not any(t.endswith("gates_chain_qwen4.sh") for t in tokens):
            continue
        for i, tok in enumerate(tokens):
            if tok.startswith("--"):
                assert tok in CHAIN_OPTIONS, tok
                used.add(tok)
                if tok in ("--from", "--until"):
                    assert tokens[i + 1] in steps
    assert used == CHAIN_OPTIONS


def test_every_step_has_a_section_and_its_exact_command():
    steps = _chain_steps()
    text = _text()
    headings = re.findall(r"^### (\S+)$", text, re.MULTILINE)
    assert headings == steps
    done = subprocess.run(
        ["bash", str(CHAIN), "--dry-run", str(ROOT), str(ROOT / "nothing-models"), "<artifact-name>",
         "<checkpoint-name>", str(ROOT.parent / "gates-window-x"), str(ROOT.parent / "gates-cap-x")],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    spans = set(_spans(text))
    for line in done.stdout.splitlines():
        if " [" not in line.split(":")[0]:
            continue
        step = line.split(" [")[0]
        words = shlex.split(line.split(": ", 1)[1])
        py = words.index("/opt/venv/bin/python")
        args = words[py + 1:]
        interpreter = "python" if args[0].startswith("tools/amd/") else "/opt/venv/bin/python"
        expected = f"{interpreter} {' '.join(args)}"
        assert expected in spans, f"{step}: the runbook lacks the span {expected}"


def test_the_numbers_are_in_the_text_and_equal_the_computed_values():
    text = _text()
    for needle in ("39,723,196,416", "52,608,098,304", "19,327,352,832", "39,612", "63,256", "23,644",
                   "2,048", "0.95", "1024", "0.02", "0.01", "60,220", "familias-qwen4-gate-quality",
                   "familias-qwen4-gate-toolcall", "familias-qwen4-gate-memory", "!db/sources/runs/",
                   "evidence_scrub.py --check", "private_terms_check.py --paths", "UMA-PROBE",
                   "--until engine-free", "--from oracle-generate"):
        assert needle in text, needle
    need = gc.need_for(QWEN4)
    assert need["peak_bytes"] == 39_723_196_416
    assert 12 * (1 << 30) + need["peak_bytes"] == 52_608_098_304
    assert 18 * (1 << 30) == 19_327_352_832
    own = gc.gate_own_device_mib(QWEN4, need)
    limit = gc.gate_guard("/dev/null", need, QWEN4, "/dev/null").gtt_limit_mib
    assert (gc.NEIGHBOR_LIMIT_MIB, own, limit) == (39_612, 23_644, 63_256)
    assert gc.NEIGHBOR_LIMIT_MIB + own == limit
    shipped = gc.rt.engine_guard("/dev/null", need).gtt_limit_mib
    assert shipped == 60_220 and shipped != limit
    assert re.search(r"shipped `engine_guard` limit of 60,220 MiB is not the gate's", text)
    assert "5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c" in text
    assert gate_quality_qwen4.WIKITEXT_ROWS_SHA256 in text


@pytest.mark.parametrize("section", ["Scope", "Preconditions", "Image", "Volumes", "Steps",
                                     "Two-window split", "Exit codes", "Retries", "Capture",
                                     "Records produced", "Timing rule"])
def test_the_runbook_has_its_sections(section):
    assert re.search(rf"^## {re.escape(section)}$", _text(), re.MULTILINE)

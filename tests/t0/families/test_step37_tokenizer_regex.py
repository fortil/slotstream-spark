"""Tokenizer regex check diff report (pure python, no torch, no tokenizer files): the two
encoders are stand-ins, so only the comparison and the summary are exercised."""
import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "tokenizer_regex_check_step37",
    Path(__file__).parents[3] / "tools" / "amd" / "tokenizer_regex_check_step37.py")
trc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(trc)


def test_first_diff():
    assert trc.first_diff([1, 2, 3], [1, 2, 3]) is None
    assert trc.first_diff([1, 2, 3], [1, 9, 3]) == 1
    assert trc.first_diff([1, 2], [1, 2, 3]) == 2       # a prefix still differs


def test_diff_report_flags_only_the_prompts_that_tokenize_differently():
    texts = ["same text", "has 's here", "also same"]
    default = lambda t: [ord(c) for c in t]
    # the "fixed" regex merges "'s" into one id on the second prompt only
    fixed = lambda t: [ord(c) for c in t.replace("'s", "\x01")]
    report = trc.diff_report(texts, default, fixed)
    assert report["total"] == 3 and report["differ"] == 1 and report["identical"] == 2
    row = report["rows"][1]
    assert row["differ"] and row["first_diff"] == 4
    assert row["n_default"] == row["n_fixed"] + 1
    assert row["domain"] == "get_weather"
    assert not report["rows"][0]["differ"] and report["rows"][0]["first_diff"] is None

r"""The split of the reference tokenizer: the upstream pattern, its stdlib translation and goldens.

PAT_STR must equal both upstream copies (tokenizer_config.json and the fragments of
tokenization_qwen4.py); the escape set the translation accepts is closed; White_Space is not
the stdlib \s; every corpus string splits into pieces that concatenate back to it and equal,
piece for piece, the Oniguruma split of the same pattern in the installed tokenizers."""
import json
import re
from pathlib import Path

import pytest
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

from slotstream_spark.model.families import qwen4_tokenizer
from slotstream_spark.model.families.qwen4_tokenizer import (
    PAT_STR,
    Qwen4Tokenizer,
    _translate,
)

from qwen4_tok_corpus import HARD, LONG, texts

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"

FRAGMENTS = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
)


def test_pat_str_is_the_upstream_pattern():
    config = json.loads((META / "tokenizer_config.json").read_text())
    assert PAT_STR == config["pretokenize_regex"]
    assert PAT_STR == "".join(FRAGMENTS)
    upstream = (META / "tokenization_qwen4.py").read_text()
    for fragment in FRAGMENTS:
        assert f'r"{fragment}"' in upstream


def test_the_escape_set_is_closed():
    escapes = set(re.findall(r"\\p\{.\}|\\.", PAT_STR))
    assert escapes == {r"\p{L}", r"\p{M}", r"\p{N}", r"\s", r"\S", r"\r", r"\n"}
    with pytest.raises(ValueError, match=r"\\d"):
        _translate(r"a\d")
    with pytest.raises(ValueError, match=r"\\w"):
        _translate(r"\w+")
    with pytest.raises(ValueError, match=r"\\S inside a class"):
        _translate(r"[\s\S]")


def test_white_space_is_not_the_stdlib_s():
    pattern = re.compile(_translate(r"\s"))
    white = [cp for lo, hi in qwen4_tokenizer.WHITE_SPACE for cp in range(lo, hi + 1)]
    assert len(white) == 25
    for cp in white:
        assert pattern.fullmatch(chr(cp)), hex(cp)
    for cp in (0x1C, 0x1D, 0x1E, 0x1F, 0x180E, 0x200B):
        assert not pattern.match(chr(cp)), hex(cp)
    assert re.match(r"\s", "\x1c"), "stdlib \\s matches \\x1c, the reason for the translation"


def _in(ranges, cp):
    return any(lo <= cp <= hi for lo, hi in ranges)


def test_category_ranges_hold_the_golden_characters():
    for char in "e\u00df\u4e2d\u0640":
        assert _in(qwen4_tokenizer._category_ranges("L"), ord(char)), char
    for char in "\u0301\u0903":
        assert _in(qwen4_tokenizer._category_ranges("M"), ord(char)), char
    for char in "\u0663\u2167\u00bd":
        assert _in(qwen4_tokenizer._category_ranges("N"), ord(char)), char
    assert not _in(qwen4_tokenizer._category_ranges("L"), 0x1C)
    assert qwen4_tokenizer.UNICODE_VERSION


def test_split_goldens():
    tok = Qwen4Tokenizer.vendored()
    assert tok.split("Reasoning effort is set to high.") == \
        ["Reasoning", " effort", " is", " set", " to", " high", "."]
    assert tok.split("lists. <think>") == ["lists", ".", " <", "think", ">"]
    assert tok.split("<think>") == ["<think", ">"]
    assert tok.split("<|endoftext|>") == ["<|", "endoftext", "|>"]
    assert tok.split("he's") == ["he", "'s"]
    assert tok.split("HE'S") == ["HE", "'S"]
    assert tok.split("he'st") == ["he", "'s", "t"]
    assert tok.split("x'ſt") == ["x", "'ſ", "t"]
    assert tok.split("2026") == ["2", "0", "2", "6"]
    assert tok.split("a\n\n  b") == ["a", "\n\n", " ", " b"]
    assert tok.split("!\x1c?") == ["!\x1c?"]
    assert tok.split("\xa0\u2028\u3000x") == ["\xa0\u2028", "\u3000x"]


def test_split_covers_every_corpus_string():
    tok = Qwen4Tokenizer.vendored()
    for text in texts(0, 400) + HARD + LONG:
        assert "".join(tok.split(text)) == text


def test_the_split_equals_the_oniguruma_split():
    tok = Qwen4Tokenizer.vendored()
    splitter = Split(Regex(PAT_STR), behavior="isolated")
    for text in texts(0, 400) + HARD + LONG:
        want = [piece for piece, _ in splitter.pre_tokenize_str(text)]
        assert tok.split(text) == want, repr(text)

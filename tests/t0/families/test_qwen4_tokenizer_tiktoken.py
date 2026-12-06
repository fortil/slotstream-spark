r"""The declared tiktoken cross-check: it runs only where the tiktoken package is importable.

tiktoken is not a dependency of this repository (decision D1 of build point 4), so the file
skips on the Mac and in CI; wherever tiktoken exists it builds the upstream Encoding over the
vendored ranks, the same split pattern and the same special table, and encode and decode must
agree id for id, Rust regex split included. The cache dir is emptied so loading writes no copy
of the ranks under the system temp dir."""
import pytest

tiktoken = pytest.importorskip("tiktoken")
from tiktoken.load import load_tiktoken_bpe

import slotstream_spark.model.families.qwen4_tokenizer as qwen4_tokenizer
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer

from qwen4_tok_corpus import HARD, LONG, texts


@pytest.fixture(scope="module")
def enc():
    tok = Qwen4Tokenizer.vendored()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TIKTOKEN_CACHE_DIR", "")
        return tiktoken.Encoding(
            name="tiktoken.model",
            pat_str=qwen4_tokenizer.PAT_STR,
            mergeable_ranks=load_tiktoken_bpe(
                str(qwen4_tokenizer.META_DIR / "tiktoken.model")),
            special_tokens=tok.special_tokens)


def _readme_string(tok) -> str:
    text = (qwen4_tokenizer.META_DIR / "README-tokenizer.md").read_text()
    marker = text.index("The following content should be printed:")
    start = text.index("```", marker) + 3
    end = text.index("```", start)
    ids = [int(line.split(None, 1)[0]) for line in text[start:end].strip().splitlines()]
    return tok.decode(ids)


def test_tiktoken_agrees_id_for_id(enc):
    tok = Qwen4Tokenizer.vendored()
    assert enc.n_vocab == tok.n_vocab
    for text in texts(3, 400) + HARD + LONG + [_readme_string(tok)]:
        ids = tok.encode(text)
        assert enc.encode(text, allowed_special="all") == ids
        assert enc.encode(text, disallowed_special=()) == tok.tokenize_segment(text)
        assert enc.decode(ids) == tok.decode(ids)


def test_the_merge_tie_cases_agree(enc):
    """The HARD tie cases of the merge: upstream must produce the same derived ids, the ones
    the leftmost-on-ties rule of the tiktoken source gives over the vendored ranks."""
    tok = Qwen4Tokenizer.vendored()
    for text in ["]]]", "ttt", "nnn"]:
        ids = tok.encode(text)
        assert enc.encode(text, allowed_special="all") == ids, repr(text)
        assert enc.encode(text, disallowed_special=()) == tok.tokenize_segment(text), repr(text)
        assert enc.decode(ids) == tok.decode(ids), repr(text)


def test_the_unicode_divergence_characters_differ_upstream(enc):
    """On the code points assigned in Unicode 15.1 and 16.0 the port's split follows the
    interpreter's UCD 15.0.0 and upstream's pattern follows UCD 16, so the two encoders
    disagree on these strings by design (the port documents the divergence in the split
    tests); this contrast makes the disagreement visible wherever tiktoken runs."""
    tok = Qwen4Tokenizer.vendored()
    for text in (" \U00010D40", "\t\U0002EBF0"):
        port = tok.encode_ordinary(text)
        upstream = enc.encode(text, disallowed_special=())
        assert port != upstream, (repr(text), port, upstream)
        assert enc.decode(upstream) == tok.decode(port) == text

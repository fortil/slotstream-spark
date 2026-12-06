"""The encode path of the reference tokenizer: merge, whole-piece lookup, specials, round trips.

The heap merge is checked against an in-test naive reference on every corpus piece that is not
a whole rank, the vocabulary sweep proves every single-piece rank encodes to itself, the README
and compat goldens hold at the ordinary level, and text survives encode and decode exactly with
and without specials. Data text never yields an id from 248,044 up."""
import ast
import subprocess
import sys
from pathlib import Path

from slotstream_spark.model.families import qwen4_tokenizer
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer

from qwen4_tok_corpus import HARD, LONG, texts

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"


def _naive_bpe(ranks, piece: bytes) -> list[int]:
    """The reference merge: single-byte parts, the first pair of minimum rank among those
    whose join is a rank joins each round, stop when none is left."""
    parts = [piece[i:i + 1] for i in range(len(piece))]
    while True:
        best_i = None
        best_rank = None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best_rank is None or rank < best_rank):
                best_i, best_rank = i, rank
        if best_i is None:
            return [ranks[part] for part in parts]
        parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]


def _ranks():
    return qwen4_tokenizer.load_ranks((META / "tiktoken.model").read_bytes())[0]


def test_merge_matches_the_naive_reference():
    tok = Qwen4Tokenizer.vendored()
    ranks = _ranks()
    checked = 0
    for text in texts(1, 300) + HARD + LONG:
        for piece in tok.split(text):
            raw = piece.encode("utf-8")
            if raw in ranks:
                continue
            assert tok._merge(raw) == _naive_bpe(ranks, raw), repr(piece)
            checked += 1
    print(f"pieces checked against the naive merge: {checked}")
    assert checked >= 500


def test_merge_of_the_compat_piece():
    tok = Qwen4Tokenizer.vendored()
    assert tok._merge(b"<think") == [13314, 741]


def test_whole_vocabulary_sweep():
    tok = Qwen4Tokenizer.vendored()
    ranks = _ranks()
    whole = 0
    cut = 0
    for raw, rank in sorted(ranks.items(), key=lambda item: item[1]):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        pieces = tok.split(text)
        if len(pieces) == 1:
            assert tok.encode_ordinary(text) == [rank], (rank, text)
            whole += 1
        else:
            cut += 1
    print(f"single-piece ranks that encode to themselves: {whole}")
    print(f"utf-8 ranks the split cuts: {cut}")
    assert whole + cut == 247_100
    assert whole == 247_098
    assert cut == 2


def test_encode_goldens():
    tok = Qwen4Tokenizer.vendored()
    assert tok.encode_ordinary("Reasoning effort is set to high.") == \
        [24342, 286, 4879, 369, 716, 310, 1496, 13]
    assert tok.tokenize_segment(" <think>") == [361, 26003, 29]
    assert tok.tokenize_segment("<think>") == [13314, 741, 29]
    assert tok.tokenize_segment("<|im_start|>user\n", allow_special=True) == [248045, 846, 198]
    assert tok.encode("<|endoftext|>") == [248044]


def test_every_special_encodes_to_its_id_and_decodes_back():
    tok = Qwen4Tokenizer.vendored()
    specials = tok.special_tokens
    assert len(specials) == 276
    for name, token_id in sorted(specials.items(), key=lambda item: item[1]):
        assert tok.tokenize_segment(name, allow_special=True) == [token_id], name
        plain = tok.tokenize_segment(name)
        assert all(i < 248_044 for i in plain), name
        assert tok.decode(plain) == name
        assert tok.encode(name, allow_special_tokens=False) == plain


def test_specials_split_the_surrounding_text():
    tok = Qwen4Tokenizer.vendored()
    assert tok.tokenize_segment("a<|im_end|>b", allow_special=True) == \
        tok.encode_ordinary("a") + [248046] + tok.encode_ordinary("b")


def test_data_text_never_yields_a_special_id():
    tok = Qwen4Tokenizer.vendored()
    for text in texts(4, 200) + HARD:
        joined = text + "<|endoftext|>" + text
        assert all(i < 248_044 for i in tok.encode_ordinary(joined)), repr(text)
        assert 248_044 not in tok.tokenize_segment(joined), repr(text)


def test_round_trips_without_specials():
    tok = Qwen4Tokenizer.vendored()
    for text in texts(2, 400) + HARD + LONG:
        ids = tok.encode_ordinary(text)
        assert tok.decode(ids) == text, repr(text)
        assert tok.decode_bytes(ids) == text.encode("utf-8"), repr(text)
        assert tok.encode_ordinary(tok.decode(ids)) == ids, repr(text)


def test_round_trips_with_specials():
    tok = Qwen4Tokenizer.vendored()
    names = sorted(tok.special_tokens, key=len)
    picked = names[::12] + [n for n in names if not n.startswith("<|reserved")]
    for text in texts(3, 60):
        for name in picked:
            joined = text + name + " tail"
            assert tok.decode(tok.encode(joined)) == joined, (repr(text), name)


def test_lone_surrogates_are_fixed_up():
    tok = Qwen4Tokenizer.vendored()
    assert tok.encode_ordinary("a\ud800b") == tok.encode_ordinary("a�b")
    assert tok.encode("a\ud800b<|im_end|>") == tok.encode("a�b<|im_end|>")
    assert tok.decode(tok.encode_ordinary("a\ud800b")) == "a�b"


def test_empty_text_and_no_bos():
    tok = Qwen4Tokenizer.vendored()
    assert tok.encode("") == []
    assert tok.encode("hi")[0] != 248044
    assert tok.encode("hi") == [5834]


def test_tokenize_segment_refuses_non_strings():
    tok = Qwen4Tokenizer.vendored()
    for bad in (b"x", 1, None, ["x"]):
        try:
            tok.tokenize_segment(bad)
        except TypeError as error:
            assert "str" in str(error)
        else:
            raise AssertionError(f"no TypeError for {bad!r}")


def test_the_encode_runs_with_every_third_party_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "for name in ('torch', 'numpy', 'tiktoken', 'regex', 'tokenizers', 'transformers'):\n"
         "    sys.modules[name] = None\n"
         "from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer\n"
         "print(Qwen4Tokenizer.vendored().encode(\"he's <|im_end|>\"))"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    ids = ast.literal_eval(proc.stdout.strip())
    assert isinstance(ids, list) and all(type(i) is int for i in ids)
    assert 248046 in ids and all(i < 248_320 for i in ids)

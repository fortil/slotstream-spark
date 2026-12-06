"""Contract C-T of the reference tokenizer: the vendored files load, pin and decode.

The ranks and the special table come from the vendored tiktoken.model and tokenizer_config.json
under their pinned hashes; every special, bos, eos and pad id is tied here to the spec fields
and to config.json and generation_config.json; a changed byte in either vendored file is
refused by name, and the module imports with every third-party package blocked."""
import ast
import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slotstream_spark.model.families import qwen4_tokenizer
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_tokenizer import (
    Qwen4Tokenizer,
    TokenizerFileMismatch,
)

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"


def _text_config():
    return json.loads((META / "config.json").read_text())


def test_vendored_loads_and_matches_the_spec():
    tok = Qwen4Tokenizer.vendored()
    config = _text_config()
    assert tok.n_vocab == QWEN4.vocab_size == config["text_config"]["vocab_size"] == 248_320
    assert tok.num_base_tokens == len((META / "tiktoken.model").read_bytes().splitlines())
    assert tok.num_base_tokens == 248_044


def test_base_token_bytes_come_from_the_rank_lines():
    tok = Qwen4Tokenizer.vendored()
    lines = (META / "tiktoken.model").read_bytes().splitlines()
    for rank in (0, 160, 188, 198, 220, 13314, 24342, 248_043):
        want = base64.b64decode(lines[rank].split()[0])
        assert tok.decode_single_token_bytes(rank) == want, rank
    assert tok.decode_single_token_bytes(188) == b"\x00"
    assert tok.decode_single_token_bytes(160) == b"\xe4"


def test_every_byte_value_is_a_single_byte_token():
    tok = Qwen4Tokenizer.vendored()
    ranks, _ = qwen4_tokenizer.load_ranks((META / "tiktoken.model").read_bytes())
    for value in range(256):
        raw = bytes([value])
        assert raw in ranks
        assert tok.decode_single_token_bytes(ranks[raw]) == raw


def test_specials_come_from_the_config_or_the_reserved_name():
    tok = Qwen4Tokenizer.vendored()
    specials = tok.special_tokens
    decoder = json.loads((META / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    assert len(specials) == 276
    assert sorted(specials.values()) == list(range(248_044, 248_320))
    named = set()
    for key, entry in decoder.items():
        assert specials[entry["content"]] == int(key)
        named.add(int(key))
    name_by_id = {token_id: name for name, token_id in specials.items()}
    for token_id in range(248_044, 248_320):
        if token_id not in named:
            assert name_by_id[token_id] == f"<|reserved_token_{token_id}|>"
    for name in specials:
        for other in specials:
            if other != name:
                assert not other.startswith(name), (name, other)


def test_special_tokens_is_a_copy():
    tok = Qwen4Tokenizer.vendored()
    snapped = tok.special_tokens
    assert snapped is not tok.special_tokens
    snapped["<|endoftext|>"] = -1
    assert tok.special_tokens["<|endoftext|>"] == 248_044


def test_the_three_eos_notions_and_the_rest_of_the_special_ids():
    tok = Qwen4Tokenizer.vendored()
    specials = tok.special_tokens
    config = _text_config()
    text = config["text_config"]
    generation = json.loads((META / "generation_config.json").read_text())
    tok_config = json.loads((META / "tokenizer_config.json").read_text())
    assert specials["<|endoftext|>"] == QWEN4.ngram_eos == QWEN4.bos_token \
        == text["bos_token_id"] == text["eos_token_id"] \
        == generation["bos_token_id"] == generation["pad_token_id"] == tok.pad_id
    assert tok.eos_id == specials["<|im_end|>"] == QWEN4.im_end_token
    assert QWEN4.eos_ids == tuple(generation["eos_token_id"]) == (tok.eos_id, tok.pad_id)
    assert tok.bos_id is None
    assert tok_config["bos_token"] is None and tok_config["add_bos_token"] is False
    assert QWEN4.prepend_bos is False
    assert QWEN4.im_start_token == specials["<|im_start|>"]
    assert QWEN4.think_tokens == (specials["<think>"], specials["</think>"])
    assert QWEN4.tool_call_tokens == (specials["<tool_call>"], specials["</tool_call>"])
    assert QWEN4.tool_response_tokens == (specials["<tool_response>"], specials["</tool_response>"])
    assert config["image_token_id"] == specials["<|image_pad|>"]
    assert config["video_token_id"] == specials["<|video_pad|>"]
    assert config["vision_start_token_id"] == specials["<|vision_start|>"]
    assert config["vision_end_token_id"] == specials["<|vision_end|>"]


def test_decode_joins_bytes_and_replaces_broken_utf8():
    tok = Qwen4Tokenizer.vendored()
    assert tok.decode([248_045, 846, 198]) == "<|im_start|>user\n"
    assert tok.decode(198) == "\n"
    assert tok.decode([160]) == "�"
    assert tok.decode_bytes([160]) == b"\xe4"


def test_decode_refuses_ids_that_are_not_ints_in_range():
    tok = Qwen4Tokenizer.vendored()
    for bad in (-1, 248_320, "1", ["1"], 1.5, True):
        with pytest.raises(ValueError, match="token id"):
            tok.decode(bad)


def test_hash_pins_match_both_manifests():
    sums = (META / "SHA256SUMS").read_text().splitlines()
    vendored = (META / "SHA256SUMS.vendored").read_text().splitlines()
    ranks_line = f"{qwen4_tokenizer.TIKTOKEN_MODEL_SHA256}  tiktoken.model"
    config_line = f"{qwen4_tokenizer.TOKENIZER_CONFIG_SHA256}  tokenizer_config.json"
    assert sums[46] == ranks_line
    assert ranks_line in vendored
    assert config_line in vendored


def _copy_meta(tmp_path):
    d = tmp_path / "meta"
    d.mkdir(exist_ok=True)
    for name in ("tiktoken.model", "tokenizer_config.json"):
        shutil.copyfile(META / name, d / name)
    return d


def test_from_dir_refuses_a_changed_byte_in_either_file(tmp_path):
    d = _copy_meta(tmp_path)
    data = bytearray((d / "tiktoken.model").read_bytes())
    data[0] ^= 0xFF
    (d / "tiktoken.model").write_bytes(bytes(data))
    with pytest.raises(TokenizerFileMismatch, match="tiktoken.model"):
        Qwen4Tokenizer.from_dir(d)
    d = _copy_meta(tmp_path)
    data = bytearray((d / "tokenizer_config.json").read_bytes())
    data[0] ^= 0xFF
    (d / "tokenizer_config.json").write_bytes(bytes(data))
    with pytest.raises(TokenizerFileMismatch, match="tokenizer_config.json"):
        Qwen4Tokenizer.from_dir(d)


def test_from_dir_without_hash_checks_still_names_the_bad_rank_line(tmp_path):
    d = _copy_meta(tmp_path)
    lines = (d / "tiktoken.model").read_text().splitlines()
    lines[1] = "Ig== 5"
    (d / "tiktoken.model").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        Qwen4Tokenizer.from_dir(d, check_hashes=False)


def test_load_ranks_refusals_name_their_line():
    refusals = {
        b"IQ== 0\nonlyonefield\nIg== 2\n": "line 2",
        b"IQ== 0\nIg== 5\n": "line 2",
        b"IQ== 0\nIQ== 1\n": "repeat",
        b"IQ== 0\nnot!!base64 1\n": "line 2",
    }
    for data, match in refusals.items():
        with pytest.raises(ValueError, match=match):
            qwen4_tokenizer.load_ranks(data)
    ranks, ordered = qwen4_tokenizer.load_ranks(b"\nIQ== 0\n\nIg== 1\n")
    assert ranks == {b"!": 0, b'"': 1}
    assert ordered == [b"!", b'"']


def test_module_imports_stay_in_the_allowlist():
    path = ROOT / "slotstream_spark" / "model" / "families" / "qwen4_tokenizer.py"
    allowed = {"base64", "collections", "functools", "hashlib", "heapq", "json", "pathlib",
               "re", "typing", "unicodedata", "slotstream_spark.model.families.qwen4"}
    seen = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            seen.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports stay out"
            if node.module:
                seen.add(node.module)
    assert seen <= allowed, sorted(seen - allowed)


def test_the_module_imports_with_every_third_party_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys\n"
         "for name in ('torch', 'numpy', 'tiktoken', 'regex', 'tokenizers', 'transformers'):\n"
         "    sys.modules[name] = None\n"
         "from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer\n"
         "print(Qwen4Tokenizer.vendored().decode([248045]))"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "<|im_start|>"

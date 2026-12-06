"""The upstream README golden through the vendored encoder, and the coherence checks.

The 36 published ids of README-tokenizer.md are the one id sequence upstream publishes for its
reference tokenizer: they must come back exactly through the vendored Qwen4ChatEncoder over
this tokenizer, with the published token texts. `MODEL_PROMPT` and the stub dumps of point 3
are tiny-vocabulary ids, not tokenizer output, and stay as they are; the checks here state the
relation: real ids pass the oracle id reader with the real spec and are refused with the tiny
spec, and the PLE hasher resets at the tokenizer's <|endoftext|>."""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
from slotstream_spark.model.ngram_hash import NgramHasher
from synth_qwen4_model import MODEL_PROMPT, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"

sys.path.insert(0, str(ROOT / "tools" / "amd"))


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location(
        "encoding_qwen4", META / "encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module
    # the vendored folder stays byte-exact: no bytecode cache next to the source
    old_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = old_flag
    return module


@pytest.fixture(scope="module")
def enc(mod):
    return mod.Qwen4ChatEncoder(Qwen4Tokenizer.vendored())


@pytest.fixture(scope="module")
def golden() -> list[tuple[int, str]]:
    text = (META / "README-tokenizer.md").read_text()
    marker = text.index("The following content should be printed:")
    start = text.index("```", marker) + 3
    end = text.index("```", start)
    rows = []
    for line in text[start:end].strip().splitlines():
        id_field, rest = line.split(None, 1)
        rows.append((int(id_field), ast.literal_eval(rest)))
    return rows


def test_the_tokenizer_satisfies_the_vendored_protocol(mod):
    assert isinstance(Qwen4Tokenizer.vendored(), mod.TokenizerProtocol)


def _readme_call(enc, method, messages):
    return method(messages, tools=[], add_generation_prompt=True,
                  reasoning_effort="high", preserve_thinking=True)


def test_the_readme_conversation_encodes_to_the_published_ids(enc, golden):
    tok = Qwen4Tokenizer.vendored()
    messages = [{"role": "user",
                 "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    ids = enc.render_tokens(messages, tools=[], add_generation_prompt=True,
                            reasoning_effort="high", preserve_thinking=True)
    assert len(golden) == 36
    assert ids == [token_id for token_id, _ in golden]
    assert [tok.decode(token_id) for token_id in ids] == [text for _, text in golden]
    assert enc.render_string(messages, tools=[], add_generation_prompt=True,
                             reasoning_effort="high", preserve_thinking=True) == tok.decode(ids)


def test_data_segments_never_inject_control_tokens(enc, golden):
    tok = Qwen4Tokenizer.vendored()
    segments = enc.encode(
        [{"role": "user",
          "content": "Write a Python function to merge two sorted linked lists. <think>"}],
        tools=[], add_generation_prompt=True, reasoning_effort="high",
        preserve_thinking=True)
    user_ids = None
    for segment in segments:
        if not segment.allow_special:
            ids = tok.tokenize_segment(segment.text)
            assert all(i < 248_044 for i in ids), segment.text
            if "Write a Python function" in segment.text:
                user_ids = ids
    assert user_ids is not None
    assert user_ids[-4:] == [13, 361, 26003, 29]
    assert golden[-1] == (248068, "<think>")


def test_the_vendored_parser_reads_a_tool_call_back(enc, mod):
    tok = Qwen4Tokenizer.vendored()
    ids = enc.render_tokens(
        [{"role": "user", "content": "weather?"},
         {"role": "assistant", "content": None, "reasoning_content": "plan",
          "tool_calls": [{"type": "function",
                          "function": {"name": "get_weather",
                                       "arguments": {"city": "Paris", "days": 3}}}]}],
        tools=[], add_generation_prompt=False)
    header = [248045, 74455, 198]
    last = max(i for i in range(len(ids) - 2) if ids[i:i + 3] == header)
    tail = ids[last + 3:]
    assert tail[0] == 248068
    assert mod.parse_assistant_response_ids(tail, tok) == {
        "reasoning_content": "plan",
        "content": None,
        "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}],
    }


def test_ple_resets_at_the_tokenizer_eos():
    tok = Qwen4Tokenizer.vendored()
    text_a = "first document<|endoftext|>second document here"
    text_b = "another text entirely<|endoftext|>second document here"
    a = tok.encode(text_a)
    b = tok.encode(text_b)
    assert a.count(248044) == 1 and b.count(248044) == 1
    pa, pb = a.index(248044), b.index(248044)
    buffers = (QWEN4.ngram_multipliers, QWEN4.ngram_head_sizes, QWEN4.ngram_head_offsets)
    h = NgramHasher.from_buffers(*buffers, QWEN4.ngram_eos)
    rows_a = h.ids([QWEN4.ngram_eos] * 2, a)
    rows_b = h.ids([QWEN4.ngram_eos] * 2, b)
    assert rows_a[pa + 1:].tolist() == rows_b[pb + 1:].tolist()
    assert not np.array_equal(rows_a[pa], rows_b[pb])
    assert all(i != 248_044 for i in tok.encode_ordinary(text_a))
    assert all(i != 248_044 for i in tok.encode_ordinary(text_b))


def test_real_ids_pass_the_oracle_reader_and_the_tiny_spec_refuses_them(golden, tmp_path):
    import oracle_qwen4
    ids_file = tmp_path / "golden_ids.json"
    ids_file.write_text(json.dumps([token_id for token_id, _ in golden]))
    assert oracle_qwen4.read_ids(ids_file, QWEN4) == [token_id for token_id, _ in golden]
    with pytest.raises(ValueError, match=r"outside \[0, 96\)"):
        oracle_qwen4.read_ids(ids_file, tiny_model_spec())


def test_model_prompt_stays_in_the_tiny_vocabulary():
    tok = Qwen4Tokenizer.vendored()
    tiny = tiny_model_spec()
    assert all(0 <= i < 96 for i in MODEL_PROMPT)
    assert MODEL_PROMPT[6] == tiny.ngram_eos == 95
    assert tiny.vocab_size != tok.n_vocab == QWEN4.vocab_size == 248_320

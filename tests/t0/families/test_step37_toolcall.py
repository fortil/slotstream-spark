"""DM7_3 tool-call gate parser/comparator unit tests (pure python, no torch): the block
grammar, the whitespace variants the H3 S0.7 diagnostic classified as the only divergence
form, the one schema-typed comparator shared by check and compare, the gate verdict
aggregation, and the engine free-run loop (turn-end stop, gen_ids, fail-closed preflight)
over stubbed tokenizer/engine modules."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "toolcall_step37", Path(__file__).parents[3] / "tools" / "amd" / "toolcall_step37.py")
tc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tc)

CANONICAL = (
    "<think>\nReasoning about the request.\n</think>\n<tool_call>\n<function=create_event>\n"
    "<parameter=title>\nTeam sync\n</parameter>\n<parameter=duration_minutes>\n45\n"
    "</parameter>\n</function>\n</tool_call>")


def test_parse_canonical_block():
    got = tc.parse_block(CANONICAL)
    assert got == ("create_event", {"title": "Team sync", "duration_minutes": "45"})


def test_parse_survives_the_s07_whitespace_variants():
    """The only divergence form the S0.7b diagnostic found: newline placement between
    tags. Both renderings must parse to the same name and arguments."""
    glued = CANONICAL.replace("</parameter>\n<parameter=", "</parameter><parameter=")
    assert tc.parse_block(glued) == tc.parse_block(CANONICAL)
    spaced = CANONICAL.replace("</parameter>\n<parameter=", "</parameter>\n\n<parameter=")
    assert tc.parse_block(spaced) == tc.parse_block(CANONICAL)


def test_parse_rejects_non_blocks():
    assert tc.parse_block("plain answer, no tool call") is None
    assert tc.parse_block("<tool_call><function=no_close") is None


def _eq(function, key, a, b):
    return tc.args_match(function, {key: a}, {key: b})["ok"]


def test_numeric_kinds_are_exact_and_reject_inner_spaces():
    assert _eq("create_event", "duration_minutes", "45", "45.0")   # formatting is noise
    assert _eq("convert_currency", "amount", "250", "250.00")
    assert not _eq("create_event", "duration_minutes", "45", "54")
    assert not _eq("create_event", "duration_minutes", "4 5", "45")    # no inner spaces
    assert not _eq("convert_currency", "amount", "2 50", "250")
    assert tc.canonical("45.5", "integer")[0] == "invalid"           # integer: integral
    assert not _eq("create_event", "duration_minutes", "45.5", "45.50")
    assert _eq("convert_currency", "amount", "0.1", "0.10")             # exact, not float


def test_math_expression_is_exact_arithmetic_without_eval():
    calc = lambda a, b: _eq("calculator", "expression", a, b)
    assert calc("2450 * 0.17", "0.17*2450")
    assert calc("2450 * 0.17", "17/100*2450")
    assert calc("45 * (128 + 62) / 9", "(62+128)*45/9")
    assert calc("-(2) + 3", "1")
    assert not calc("2450 * 0.17", "2450 * 0.18")
    assert not calc("1 - 2 - 3", "1 - (2 - 3)")              # left associativity
    assert calc("sqrt(8281)", "sqrt( 8281 )")                # outside grammar: text form
    assert not calc("sqrt(8281)", "SQRT(8281)")
    assert not calc("1/0", "2/0") and calc("1/0", "1 / 0")   # no crash on division by 0
    assert tc.eval_expression("__import__('os')") is None


def test_string_kinds_case_quotes_paths_enums():
    assert _eq("search_files", "pattern", "rate limit", " rate   limit ")   # whitespace
    assert not _eq("search_files", "pattern", "ratelimit", "rate limit")
    assert not _eq("search_files", "pattern", "todo", "TODO")              # case kept
    assert not _eq("search_files", "glob", "*.PY", "*.py")
    assert not _eq("send_email", "to", "Alice@Example.com", "alice@example.com")
    assert _eq("query_database", "filters", "created_at > '2026-01-01'",
               "created_at > 2026-01-01")                                    # quotes
    assert _eq("search_files", "path", "src/", "src")                       # path: slash
    assert not _eq("search_files", "path", "docs.", "docs")                 # only slash
    assert _eq("get_weather", "unit", "Celsius", "celsius")                 # enum only
    assert not _eq("get_weather", "city", "paris", "Paris")


def test_args_match_penalizes_invented_and_omitted_keys():
    m = tc.args_match("get_weather", {"city": "Paris", "unit": "celsius", "foo": "1"},
                      {"city": "Paris", "unit": "celsius"})
    assert not m["ok"] and m["extra"] == ["foo"]
    m = tc.args_match("get_weather", {"city": "Paris"}, {"city": "Paris", "unit": "celsius"})
    assert not m["ok"] and m["missing"] == ["unit"]


def _block(name, args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"


def test_check_and_compare_judge_alike():
    """check (vs fixtures) and compare (vs bf16) share args_match: an invented parameter
    fails both, a typed-equal value passes both."""
    fixture = dict(tc.TOOL_DOMAINS[0][2])
    invented = {"text": _block("get_weather", dict(fixture, timezone="CET"))}
    typed_eq = {"text": _block("get_weather", dict(fixture, unit="Celsius"))}
    for blk, want in ((invented, False), (typed_eq, True)):
        assert tc.check_fixtures([blk])["rows"][0]["ok"] is want
        ref = {"text": _block("get_weather", fixture)}
        assert tc.gate_compare([blk], [ref])["rows"][0]["ok"] is want


def test_gate_compare_aggregates():
    block = _block
    eng = [{"text": block("get_weather", {"city": "Paris", "unit": "celsius"})},
           {"text": block("query_database", {"table": "users", "filters": "created_at > 2026-01-01", "limit": "20"})},
           {"text": "the model rambled without a block"}]
    bf = [{"text": block("get_weather", {"city": "Paris", "unit": "celsius"})},
          {"text": block("query_database", {"table": "users", "filters": "created_at > 2026-01-01", "limit": "20.0"})},
          {"text": block("get_weather", {"city": "Paris"})}]
    verdict = tc.gate_compare(eng, bf)
    assert verdict["passed"] == 2 and not verdict["gate_pass"]   # 3 of 21 run: no pass
    assert verdict["rows"][0]["parseable"] and verdict["rows"][0]["name_ok"]
    assert verdict["rows"][1]["args_ok"]            # limit 20 == 20.0
    assert not verdict["rows"][2]["ok"]             # block on one side only = divergence
    assert len(verdict["rows"]) == 3


def test_gate_compare_both_no_block_is_a_third_state_not_a_pass():
    """Both sides declining the call is reported separately and never passes the gate -
    a hard gate that passes with zero tool calls is fail-open."""
    eng = [{"text": "Could you provide the exact date?"} for _ in range(3)]
    bf = [{"text": "Could you tell me the exact date you mean?"} for _ in range(3)]
    verdict = tc.gate_compare(eng, bf)
    assert verdict["no_call"] == 3
    assert verdict["passed"] == 0 and not verdict["gate_pass"]
    assert not any(r["ok"] for r in verdict["rows"])


def test_fixtures_are_canonical():
    assert len(tc.TOOL_DOMAINS) == 21 and len(tc.TOOLS_JSON) == 7
    assert all(name in tc.SCHEMAS for name, _, _ in tc.TOOL_DOMAINS)
    for name, _, params in tc.TOOL_DOMAINS:
        for key, _ in params:
            assert key in tc.SCHEMAS[name]["parameters"]["properties"]


def test_review_fixture_corrections():
    """p03 carries an explicit date, p05 the year, p19 the ORDER BY clause in filters."""
    p03, p05, p19 = tc.TOOL_DOMAINS[3], tc.TOOL_DOMAINS[5], tc.TOOL_DOMAINS[19]
    assert "next Tuesday" not in p03[1] and "2026-12-08" in p03[1]
    assert dict(p03[2])["date"] == "2026-12-08"
    assert "March 3rd, 2027" in p05[1] and dict(p05[2])["date"] == "2027-03-03"
    assert tc.args_match("query_database",
                         {"table": "orders", "filters": "ORDER BY  total_amount DESC",
                          "limit": "5"}, dict(p19[2]))["ok"]


def test_stop_reason():
    assert tc.stop_reason("x</tool_call>", 7, 99) == "tool_call"
    assert tc.stop_reason("Which date?", 99, 99) == "turn_end"         # by id
    assert tc.stop_reason("Which date?<|im_end|>", 7, None) == "turn_end"  # by text
    assert tc.stop_reason("still thinking", 7, 99) is None


class _Logits:
    def __init__(self, i):
        self.i = i

    def argmax(self):
        return self.i


def _stub_modules(monkeypatch, decided, script):
    """tokenizers / transformers / step37_engine stand-ins: each prompt renders to its
    index, the engine emits `script` token by token (id 99 is <|im_end|>)."""
    built = []

    class Tok:
        def apply_chat_template(self, messages, **kw):
            return messages[0]["content"]

        def __call__(self, text, add_special_tokens=False):
            return types.SimpleNamespace(input_ids=[1, 2, 3])

    class Dec:
        def token_to_id(self, t):
            return 99 if t == "<|im_end|>" else None

        def decode(self, ids, skip_special_tokens=True):
            return "".join("<|im_end|>" if i == 99 and not skip_special_tokens
                           else "" if i == 99 else f"t{i} " for i in ids)

    class Engine:
        @classmethod
        def from_artifact(cls, path, pool_records, pos_max):
            built.append((pool_records, pos_max))
            return cls()

        def prefill(self, ids, chunk):
            self.k = 0
            return _Logits(script[0])

        def decode_step(self, last):
            self.k += 1
            return _Logits(script[min(self.k, len(script) - 1)])

        def reset(self):
            pass

    eng_mod = types.ModuleType("slotstream_spark.runtime.step37_engine")
    eng_mod.Step37Engine = Engine
    eng_mod.DM12_FLOOR_MIB = 12_288
    eng_mod.preflight_need_mib = lambda pos_max, pool, prompt, chunk=256: {"need_mib": 1000}
    eng_mod.preflight_decide = lambda need, free, floor: decided
    monkeypatch.setitem(sys.modules, "slotstream_spark", types.ModuleType("slotstream_spark"))
    monkeypatch.setitem(sys.modules, "slotstream_spark.runtime",
                        types.ModuleType("slotstream_spark.runtime"))
    monkeypatch.setitem(sys.modules, "slotstream_spark.runtime.step37_engine", eng_mod)
    tr = types.ModuleType("transformers")
    tr.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: Tok())
    monkeypatch.setitem(sys.modules, "transformers", tr)
    tk = types.ModuleType("tokenizers")
    tk.Tokenizer = types.SimpleNamespace(from_file=lambda p: Dec())
    monkeypatch.setitem(sys.modules, "tokenizers", tk)
    monkeypatch.setattr(tc, "_free_mem_mib", lambda: 64_000)
    return built


def _engine_args(tmp_path, **kw):
    ns = dict(checkpoint="ckpt", artifact="art", out=tmp_path / "blocks.json",
              max_new=1024, chunk=256, pool_records=4300, pos_max=8192)
    ns.update(kw)
    return types.SimpleNamespace(**ns)


def test_run_engine_stops_at_turn_end_and_saves_gen_ids(monkeypatch, tmp_path):
    _stub_modules(monkeypatch, True, [5, 6, 99, 7, 7])
    tc.run_engine(_engine_args(tmp_path))
    rows = json.loads((tmp_path / "blocks.json").read_text())
    assert len(rows) == 21
    assert rows[0]["gen_ids"] == [5, 6, 99] and rows[0]["stop_reason"] == "turn_end"
    assert rows[0]["new_tokens"] == 3 and rows[0]["stopped"]


def test_run_engine_preflight_fails_closed_before_the_engine_is_built(monkeypatch, tmp_path):
    built = _stub_modules(monkeypatch, False, [5])
    with pytest.raises(SystemExit, match="UMA preflight failed"):
        tc.run_engine(_engine_args(tmp_path))
    assert built == [] and not (tmp_path / "blocks.json").exists()


def test_engine_max_new_default_is_1024(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["toolcall_step37.py", "engine", "--out", "x.json"])
    seen = {}
    monkeypatch.setattr(tc, "run_engine", lambda a: seen.update(max_new=a.max_new))
    tc.main()
    assert seen["max_new"] == 1024

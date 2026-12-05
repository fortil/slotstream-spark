"""DM7_3 tool-call gate parser/comparator unit tests (pure python, no torch): the block
grammar, the whitespace variants the H3 S0.7 diagnostic classified as the only divergence
form, numeric-vs-string argument semantics, and the gate verdict aggregation."""
import importlib.util
import json
from pathlib import Path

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


def test_args_equal_semantics():
    assert tc.args_equal("45", "45.0")          # numeric formatting is noise
    assert tc.args_equal("250", "250.00")
    assert tc.args_equal("Team sync", " Team sync ")
    assert not tc.args_equal("45", "54")
    assert not tc.args_equal("celsius", "fahrenheit")
    assert not tc.args_equal("2450 * 0.17", "2450 * 0.18")


def test_gate_compare_aggregates():
    def block(name, args):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"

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

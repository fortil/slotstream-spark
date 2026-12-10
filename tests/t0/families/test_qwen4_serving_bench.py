"""The Mac battery of the Qwen4 serving bench and its window chain (numpy only, no torch).

`serving_config` pins are checked against the pre-registered bytes, the prompts builder is
checked against the pinned WikiText rows and the tool-calling gate's recorded prompt, and an
end-to-end twin rehearsal on the tiny artifact runs threshold, both decode profiles, both
ttft prompts, the judge with the certified-numerics control and the record renderer. The
negative half tampers one field at a time and expects the judge to fail loudly, refuse
non-baseline evidence with exit 2, or write a guard verdict with exit 75 or 76. The runbook
and the chain script are scanned the way the gates runbook is scanned.
"""
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "quality"))

import bench_qwen4 as bench  # noqa: E402
import docs_check  # noqa: E402
import gate_quality_qwen4 as gq  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
import runbook_check  # noqa: E402
import private_terms_check as ptc  # noqa: E402
from slotstream_spark.model.families import qwen4_artifact  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.runtime import qwen4_serving as sv  # noqa: E402
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec  # noqa: E402

SPEC = tiny_model_spec()
RUNBOOK = ROOT / "tools" / "amd" / "SERVING-BENCH-WINDOW.md"
CHAIN = ROOT / "tools" / "amd" / "bench_chain_qwen4.sh"
BENCH = ROOT / "tools" / "amd" / "bench_qwen4.py"
CONTROL_CAPTURE = ROOT / bench.CONTROL_CAPTURE
CONTROL_PROMPT_CAPTURE = ROOT / bench.CONTROL_PROMPT_CAPTURE
DECODE_NEW = 8
REPS = 2
FUTURE_FILES = ("db/records/measurements/familias-qwen4-serving-bench.md",
                "claim-qwen4-decode-full-warm.md", "claim-qwen4-ttft-cold-8k.md",
                "claim-qwen4-pool-full.md")

CAPTURED_PROMPT_SHA256 = "dafdb565defdaa6fed993c89456071be3c0e6093b22500c5502b7799ca822ba1"


@pytest.fixture(scope="module", autouse=True)
def _no_torch():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    yield
    mp.undo()


@pytest.fixture(scope="module", autouse=True)
def _gfx_key():
    mp = pytest.MonkeyPatch()
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


# --- serving configuration ------------------------------------------------------------------------
def test_serving_config_full_pins():
    cfg = sv.serving_config(QWEN4, profile="full")
    assert (cfg.pool_records, cfg.group_experts, cfg.prefill_chunk, cfg.window) == \
        (10240, 256, 1024, 32768)
    assert (cfg.block_m, cfg.weights_bf16, cfg.toolcall_effort, cfg.oom_score_adj) == \
        (8, False, "high", 1000)
    assert cfg.profile == "full" and cfg.bind_host == "127.0.0.1"


def test_serving_config_streamed_pins():
    cfg = sv.serving_config(QWEN4, profile="streamed")
    assert (cfg.pool_records, cfg.group_experts) == (5880, 256)
    tiny = sv.serving_config(SPEC, profile="streamed")
    assert tiny.pool_records == 6       # half of 12, so eviction runs on the fixture
    assert sv.serving_config(SPEC, profile="full").pool_records == 12
    with pytest.raises(ValueError):
        sv.serving_config(QWEN4, profile="wide")


def test_validate_toolcall_effort_accepts_only_high_with_tools():
    sv.ServingConfig.validate_toolcall_effort(has_tools=True, reasoning_effort="high")
    for effort in ("off", "low", "xhigh"):
        with pytest.raises(ValueError, match="familias-qwen4-toolcall-acceptance"):
            sv.ServingConfig.validate_toolcall_effort(has_tools=True, reasoning_effort=effort)
    with pytest.raises(ValueError):
        sv.ServingConfig.validate_toolcall_effort(has_tools=True, reasoning_effort="nope")


def test_validate_bind_host_is_loopback_only():
    sv.ServingConfig.validate_bind_host("127.0.0.1")
    sv.ServingConfig.validate_bind_host("::1")
    sv.ServingConfig.validate_bind_host("localhost")
    for host in ("0.0.0.0", "192.0.2.1", "*"):
        with pytest.raises(ValueError):
            sv.ServingConfig.validate_bind_host(host)
    with pytest.raises(ValueError):
        sv.serving_config(QWEN4, bind_host="0.0.0.0")


# --- plan and threshold -----------------------------------------------------------------------------
def test_plan_prints_the_pre_registered_bytes(capsys):
    assert bench.main(["plan"]) == 0
    doc = json.loads(capsys.readouterr().out)
    full, streamed = doc["profiles"]["full"], doc["profiles"]["streamed"]
    assert full["declared_peak_bytes"] == 54_664_968_728
    assert streamed["declared_peak_bytes"] == 43_521_227_288
    assert full["guard_min_mem_available"] == 67_549_870_616
    assert streamed["guard_min_mem_available"] == 56_406_129_176
    assert (full["own_device_mib"], streamed["own_device_mib"]) == (47_982, 37_355)
    assert (full["gtt_limit_mib"], streamed["gtt_limit_mib"]) == (87_594, 76_967)
    assert full["preflight_mem_available_accept_kb"] == 65_966_671
    assert streamed["preflight_mem_available_accept_kb"] == 55_084_111
    assert full["device_marks_cap_bytes"] == 54_664_968_728
    assert streamed["device_marks_cap_bytes"] == 43_521_227_288


def test_threshold_passes_all_18_cases(tmp_path):
    assert bench.main(["threshold", "--out", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "threshold.json").read_text())
    assert len(doc["cases"]) == 18 and doc["all_ok"]
    assert all(c["ok"] for c in doc["cases"])
    by = {(c["profile"], c["name"]): c for c in doc["cases"]}
    assert by[("full", "preflight_mem_accept")]["value"] == 65_966_671
    assert by[("full", "preflight_mem_refuse")]["observed"] == "refuse(75)"
    assert by[("full", "checkpoint_gtt_cut")]["observed"] == "cut(76)"
    assert by[("full", "neighbor_refuse")]["observed"] == "refuse(75)"
    assert by[("streamed", "checkpoint_gtt_pass")]["value"] == 76_967
    assert by[("full", "checkpoint_gtt_pass")]["value"] == 87_594


# --- prompts ----------------------------------------------------------------------------------------
def _wikitext_fixture(tmp_path, rows=120):
    wiki = tmp_path / "wikitext"
    wiki.mkdir(exist_ok=True)
    text = ("The quick brown fox jumps over the lazy dog. " * 40)
    payload = json.dumps([text + f" Row {i}." for i in range(rows)])
    (wiki / "test_rows.json").write_text(payload)
    return wiki, hashlib.sha256(payload.encode()).hexdigest()


def test_prompts_builds_the_frozen_payloads(capsys, tmp_path):
    from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
    wiki, pin = _wikitext_fixture(tmp_path)
    out_decode, out_ttft = tmp_path / "decode.json", tmp_path / "ttft.json"
    rc = bench.main(["prompts", "--wikitext-dir", str(wiki), "--code-file",
                     str(ROOT / "slotstream_spark/model/families/qwen4.py"),
                     "--out-decode", str(out_decode), "--out-ttft", str(out_ttft)],
                    wikitext_sha256=pin)
    assert rc == 0
    decode = json.loads(out_decode.read_text())
    ttft = json.loads(out_ttft.read_text())
    ids = {e["id"]: e["ids"] for e in decode["sequences"]}
    assert set(ids) == {"prose-512", "code-512", "tool-high"}
    assert len(ids["prose-512"]) == 512 and len(ids["code-512"]) == 512
    assert len(ids["tool-high"]) == 679
    ttft_ids = {e["id"]: e["ids"] for e in ttft["sequences"]}
    assert len(ttft_ids["ttft-2048"]) == 2048
    assert len(ttft_ids["ttft-8192"]) == 8192
    assert bench.ids_sha256(ids["tool-high"]) == CAPTURED_PROMPT_SHA256
    text = Qwen4Tokenizer.vendored().decode(ids["tool-high"])
    assert "Reasoning effort is set to high." in text
    meta = json.loads((tmp_path / "prompts-meta.json").read_text())
    assert meta["toolcall_effort"] == "high"
    assert meta["decode"]["prompts"]["tool-high"]["ids_sha256"] == CAPTURED_PROMPT_SHA256


def test_prompts_refuse_a_wrong_wikitext_sha256(tmp_path):
    wiki, _ = _wikitext_fixture(tmp_path, rows=4)
    rc = bench.main(["prompts", "--wikitext-dir", str(wiki), "--code-file",
                     str(ROOT / "slotstream_spark/model/families/qwen4.py"),
                     "--out-decode", str(tmp_path / "d.json"),
                     "--out-ttft", str(tmp_path / "t.json")],
                    wikitext_sha256="0" * 64)
    assert rc == 2


def test_wikitext_rows_sha256_matches_the_quality_gate():
    assert bench.WIKITEXT_ROWS_SHA256 == gq.WIKITEXT_ROWS_SHA256


# --- the twin rehearsal -----------------------------------------------------------------------------
def _fake_host(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    meminfo = root / "meminfo"
    meminfo.write_text("MemTotal: 4000000000 kB\nMemAvailable: 4000000000 kB\n")
    dev = root / "drm" / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(1000 << 20))
    status = root / "status"
    status.write_text("VmHWM: 2000000 kB\nVmRSS: 1800000 kB\nRssAnon: 1000000 kB\n"
                      "RssFile: 600000 kB\nRssShmem: 200000 kB\n")
    oom = root / "oom_score_adj"
    oom.write_text("0")
    return {"meminfo": str(meminfo), "drm": str(root / "drm"), "status": str(status),
            "oom": str(oom)}


def _tiny_payloads(tmp_path):
    decode_ids = {"prose-512": [1 + i % 23 for i in range(24)],
                  "code-512": [2 + i % 23 for i in range(24)],
                  "tool-high": [3 + i % 23 for i in range(24)]}
    decode = tmp_path / "decode.json"
    ock.write_sequences(decode, "bench-decode", decode_ids, {"label": "twin-rehearsal"})
    ttft_ids = {"ttft-2048": [4 + i % 23 for i in range(24)],
                "ttft-8192": [5 + i % 23 for i in range(24)]}
    ock.write_sequences(tmp_path / "ttft.json", "bench-ttft", ttft_ids,
                        {"label": "twin-rehearsal"})
    return decode, tmp_path / "ttft.json", decode_ids, ttft_ids


def _engine_flags(host, artifact, out, payload, sub, *extra):
    return [sub, "--artifact", str(artifact), "--out", str(out), "--backend", "twin",
            "--meminfo", host["meminfo"], "--drm-root", host["drm"], "--oom-path", host["oom"],
            "--status-path", host["status"], "--prompts", str(payload), "--allow-buffered",
            *extra]


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory, art):
    tmp = tmp_path_factory.mktemp("rehearsal")
    host = _fake_host(tmp / "host")
    decode, ttft, decode_ids, ttft_ids = _tiny_payloads(tmp)
    outs = {}
    for profile in ("streamed", "full"):
        out = tmp / f"decode-{profile}"
        argv = _engine_flags(host, art["dir"], out, decode, "decode", "--profile", profile)
        assert bench.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={},
                          decode_new=DECODE_NEW, reps=REPS) == 0
        outs[profile] = out
    for prompt_id in ("ttft-2048", "ttft-8192"):
        out = tmp / f"ttft-{prompt_id}-full"
        argv = _engine_flags(host, art["dir"], out, ttft, "ttft", "--profile", "full",
                             "--prompt-id", prompt_id)
        assert bench.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={},
                          reps=REPS) == 0
        outs[prompt_id] = out
    thr = tmp / "threshold"
    assert bench.main(["threshold", "--out", str(thr)], spec=SPEC) == 0
    full_doc = json.loads((outs["full"] / "decode-full.json").read_text())
    tool_high = next(p for p in full_doc["prompts"] if p["id"] == "tool-high")
    control = {"status": "ok", "config": dict(bench.CONTROL_CONFIG),
               "block_m": bench.CONTROL_BLOCK_M,
               "rows": [{"id": "free-p00-high",
                         "gen_ids": tool_high["reps"][0]["greedy_ids"][:4],
                         "stopped_on": None}]}
    ctrl_path = tmp / "control-engine-free.json"
    ctrl_path.write_text(json.dumps(control))
    control_prompt = {"format": "qwen4-oracle-gen-v1", "id": "free-p00-high",
                      "prompt_sha256": tool_high["prompt_sha256"],
                      "gen_ids": [0], "stopped_on": None}
    ctrl_prompt_path = tmp / "control-prompt.json"
    ctrl_prompt_path.write_text(json.dumps(control_prompt))
    prompts_meta = {"label": bench.LABEL, "toolcall_effort": sv.SERVING_TOOLCALL_EFFORT,
                    "decode": {"prompts": {sid: {"tokens": len(ids)}
                                           for sid, ids in decode_ids.items()}},
                    "ttft": {"prompts": {sid: {"tokens": len(ids)}
                                         for sid, ids in ttft_ids.items()}}}
    meta_path = tmp / "prompts-meta.json"
    meta_path.write_text(json.dumps(prompts_meta))
    judge = tmp / "judge"
    argv = ["judge", "--threshold", str(thr / "threshold.json"),
            "--decode-full", str(outs["full"] / "decode-full.json"),
            "--decode-streamed", str(outs["streamed"] / "decode-streamed.json"),
            "--ttft-2048", str(outs["ttft-2048"] / "ttft-ttft-2048-full.json"),
            "--ttft-8192", str(outs["ttft-8192"] / "ttft-ttft-8192-full.json"),
            "--control", str(ctrl_path), "--control-prompt", str(ctrl_prompt_path),
            "--out", str(judge)]
    assert bench.main(argv, spec=SPEC, reps=REPS) == 0
    return {"tmp": tmp, "host": host, "outs": outs, "thr": thr, "control": control,
            "ctrl_path": ctrl_path, "control_prompt": control_prompt,
            "ctrl_prompt_path": ctrl_prompt_path, "prompts_meta": meta_path, "judge": judge,
            "decode_ids": decode_ids, "ttft_ids": ttft_ids}


def _go_non_baseline(doc):
    for e in doc["guard_events"]:
        if e.get("stage") == "neighbor-preflight":
            e["gtt_mib"] = 39613
            e["ok"] = False
    doc["memory"]["guard"]["all_ok"] = False
    doc["memory"]["guard"]["preflight_gtt_mib"] = 39613
    doc["memory"]["guard"]["max_gtt_mib"] = 39613


def _judge_argv(reh, root):
    return ["judge", "--threshold", str(reh["thr"] / "threshold.json"),
            "--decode-full", str(root / "decode-full.json"),
            "--decode-streamed", str(root / "decode-streamed.json"),
            "--ttft-2048", str(root / "ttft-ttft-2048-full.json"),
            "--ttft-8192", str(root / "ttft-ttft-8192-full.json"),
            "--control", str(reh["ctrl_path"]),
            "--control-prompt", str(reh["ctrl_prompt_path"]), "--out", str(root / "judge")]


def _gather_results(reh, root):
    root.mkdir(parents=True, exist_ok=True)
    names = {"decode-full.json": reh["outs"]["full"] / "decode-full.json",
             "decode-streamed.json": reh["outs"]["streamed"] / "decode-streamed.json",
             "ttft-ttft-2048-full.json": reh["outs"]["ttft-2048"] / "ttft-ttft-2048-full.json",
             "ttft-ttft-8192-full.json": reh["outs"]["ttft-8192"] / "ttft-ttft-8192-full.json"}
    for name, src in names.items():
        shutil.copyfile(src, root / name)


def _tampered(reh, tmp_path, edit):
    root = tmp_path / "tampered"
    _gather_results(reh, root)
    edit(root)
    return root


def test_twin_rehearsal_judge_passes(rehearsal):
    verdict = json.loads((rehearsal["judge"] / "verdict.json").read_text())
    assert verdict == {"rc": 0, "verdict": "PASS", "first_failure": None}
    summary = json.loads((rehearsal["judge"] / "bench-summary.json").read_text())
    assert all(c["ok"] for c in summary["checks"].values())
    assert (rehearsal["judge"] / "bench-summary.md").exists()
    full = json.loads((rehearsal["outs"]["full"] / "decode-full.json").read_text())
    streamed = json.loads((rehearsal["outs"]["streamed"] / "decode-streamed.json").read_text())
    assert full["pool"]["evictions"] == 0
    assert full["pool"]["record_reads"] == full["unique_records"] <= 12
    assert streamed["pool"]["evictions"] > 0
    assert streamed["pool"]["evictions"] == \
        max(0, streamed["pool"]["misses"] - sv.serving_config(SPEC, profile="streamed").pool_records)
    for p in full["prompts"]:
        other = next(q for q in streamed["prompts"] if q["id"] == p["id"])
        for a, b in zip(p["reps"], other["reps"]):
            assert a["greedy_ids"] == b["greedy_ids"]


def test_judge_refuses_a_tampered_control(rehearsal, tmp_path, capsys):
    root = _tampered(rehearsal, tmp_path, lambda r: None)
    control = json.loads(json.dumps(rehearsal["control"]))
    control["rows"][0]["gen_ids"] = [control["rows"][0]["gen_ids"][0] + 1] \
        + list(control["rows"][0]["gen_ids"][1:])
    (root / "control-engine-free.json").write_text(json.dumps(control))
    argv = _judge_argv(rehearsal, root)
    argv[argv.index("--control") + 1] = str(root / "control-engine-free.json")
    rc = bench.main(argv, spec=SPEC, reps=REPS)
    assert rc == 2
    assert "familias-qwen4-toolcall-acceptance" in capsys.readouterr().err


def test_judge_refuses_a_control_prompt_mismatch(rehearsal, tmp_path, capsys):
    root = _tampered(rehearsal, tmp_path, lambda r: None)
    control_prompt = dict(rehearsal["control_prompt"])
    control_prompt["prompt_sha256"] = "0" * 64
    (root / "control-prompt.json").write_text(json.dumps(control_prompt))
    argv = _judge_argv(rehearsal, root)
    argv[argv.index("--control-prompt") + 1] = str(root / "control-prompt.json")
    rc = bench.main(argv, spec=SPEC, reps=REPS)
    assert rc == 2
    assert "reversal clause" in capsys.readouterr().err


def test_judge_refuses_a_control_with_the_wrong_certified_config(rehearsal, tmp_path, capsys):
    root = _tampered(rehearsal, tmp_path, lambda r: None)
    control = json.loads(json.dumps(rehearsal["control"]))
    control["config"]["pool_records"] = 256
    (root / "control-engine-free.json").write_text(json.dumps(control))
    argv = _judge_argv(rehearsal, root)
    argv[argv.index("--control") + 1] = str(root / "control-engine-free.json")
    rc = bench.main(argv, spec=SPEC, reps=REPS)
    assert rc == 2
    assert "certified gate configuration" in capsys.readouterr().err


@pytest.mark.parametrize("which, mutate, rc, needle", [
    ("decode-full.json", lambda d: d["pool"].__setitem__("record_reads", d["pool"]["record_reads"] + 1), 1, "ledger"),
    ("decode-streamed.json", lambda d: d["pool"].__setitem__("evictions", 0), 1, "lru"),
    ("decode-full.json", lambda d: d["loader_calls"].__setitem__("read_records_bytes", 1), 1, "ledger"),
    ("decode-full.json", lambda d: d["prompts"][0]["reps"][0]["greedy_ids"].__setitem__(0, 99), 1, "warm"),
    ("decode-full.json", lambda d: d["memory"]["guard"].__setitem__("max_gtt_mib", 1), 2, "does not recompute"),
    ("decode-full.json", lambda d: _go_non_baseline(d), 2, "not a baseline"),
])
def test_judge_fails_tampered_evidence(rehearsal, tmp_path, capsys, which, mutate, rc, needle):
    def edit(root):
        path = root / which
        doc = json.loads(path.read_text())
        mutate(doc)
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == rc
    if rc == 1:
        verdict = json.loads((root / "judge" / "verdict.json").read_text())
        assert verdict["verdict"] == "FAIL"
        assert needle in verdict["first_failure"]
    else:
        assert needle in capsys.readouterr().err


# --- the tracked control captures (the real gate files) --------------------------------------------
def test_tracked_control_captures_pin_the_certified_engine_generation():
    """The control is the engine capture, not the bf16 oracle: bench tool-high prompt hash
    equals free-p00-high.json prompt_sha256, the loader accepts the real engine-free.json
    row, and it refuses a wrong-config engine file or a missing row."""
    engine = json.loads(CONTROL_CAPTURE.read_text())
    assert engine["status"] == "ok"
    assert engine["config"] == {"pool_records": 255, "group_experts": 255,
                                "prefill_chunk": 1024}
    assert engine["block_m"] == 8
    row = next(r for r in engine["rows"] if r["id"] == "free-p00-high")
    assert len(row["gen_ids"]) == 40 and row["new_tokens"] == 40
    oracle = json.loads(CONTROL_PROMPT_CAPTURE.read_text())
    assert oracle["prompt_sha256"] == bench.TOOL_HIGH_PROMPT_SHA256
    # the bench tool-high prompt hash of test_prompts_builds_the_frozen_payloads equals it
    assert CAPTURED_PROMPT_SHA256 == oracle["prompt_sha256"]
    gen_ids, prompt_sha256 = bench.load_control(str(CONTROL_CAPTURE),
                                                str(CONTROL_PROMPT_CAPTURE))
    assert gen_ids == row["gen_ids"] and prompt_sha256 == oracle["prompt_sha256"]
    # the oracle generation is the bf16 fork and must not be used as the control bar
    assert oracle["gen_ids"][10] != gen_ids[10]


def test_control_loader_refuses_a_wrong_config_or_a_missing_row(tmp_path):
    engine = json.loads(CONTROL_CAPTURE.read_text())
    bad = json.loads(json.dumps(engine))
    bad["config"]["pool_records"] = 256
    bad_path = tmp_path / "engine-bad.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(bench.Refused, match="certified gate configuration"):
        bench.load_control(str(bad_path), str(CONTROL_PROMPT_CAPTURE))
    missing = json.loads(json.dumps(engine))
    missing["rows"] = [r for r in missing["rows"] if r["id"] != "free-p00-high"]
    missing_path = tmp_path / "engine-missing.json"
    missing_path.write_text(json.dumps(missing))
    with pytest.raises(bench.Refused, match="free-p00-high"):
        bench.load_control(str(missing_path), str(CONTROL_PROMPT_CAPTURE))


# --- judge hardening ----------------------------------------------------------------------------------
def test_judge_fails_a_tampered_ttft_warm_rep(rehearsal, tmp_path, capsys):
    def edit(root):
        path = root / "ttft-ttft-2048-full.json"
        doc = json.loads(path.read_text())
        doc["reps"][1]["pool"]["record_reads"] = 1
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 1
    verdict = json.loads((root / "judge" / "verdict.json").read_text())
    assert "warm:ttft-2048-full" in verdict["first_failure"]


def test_judge_fails_a_threshold_with_a_non_ok_case_despite_all_ok(rehearsal, tmp_path):
    def edit(root):
        path = root / "threshold.json"
        shutil.copyfile(rehearsal["thr"] / "threshold.json", path)
        doc = json.loads(path.read_text())
        doc["all_ok"] = True
        doc["cases"][0]["ok"] = False
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    argv = _judge_argv(rehearsal, root)
    argv[argv.index("--threshold") + 1] = str(root / "threshold.json")
    assert bench.main(argv, spec=SPEC, reps=REPS) == 1
    verdict = json.loads((root / "judge" / "verdict.json").read_text())
    assert verdict["first_failure"].startswith("threshold")


def test_judge_fails_a_threshold_with_a_missing_case(rehearsal, tmp_path):
    def edit(root):
        path = root / "threshold.json"
        shutil.copyfile(rehearsal["thr"] / "threshold.json", path)
        doc = json.loads(path.read_text())
        doc["cases"] = doc["cases"][:-1]
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    argv = _judge_argv(rehearsal, root)
    argv[argv.index("--threshold") + 1] = str(root / "threshold.json")
    assert bench.main(argv, spec=SPEC, reps=REPS) == 1
    verdict = json.loads((root / "judge" / "verdict.json").read_text())
    assert verdict["first_failure"].startswith("threshold")


def test_judge_refuses_an_extra_prompt_id(rehearsal, tmp_path, capsys):
    def edit(root):
        path = root / "decode-full.json"
        doc = json.loads(path.read_text())
        doc["prompts"].append(dict(doc["prompts"][0], id="extra-512"))
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 2
    assert "frozen set" in capsys.readouterr().err


def test_judge_fails_a_non_finite_timing_field(rehearsal, tmp_path):
    def edit(root):
        path = root / "decode-full.json"
        doc = json.loads(path.read_text())
        doc["prompts"][0]["reps"][0]["decode_tok_s"] = float("nan")
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 1
    verdict = json.loads((root / "judge" / "verdict.json").read_text())
    assert verdict["first_failure"].startswith("finite")


def test_judge_refuses_a_capture_with_a_missing_required_field(rehearsal, tmp_path, capsys):
    def edit(root):
        path = root / "decode-full.json"
        doc = json.loads(path.read_text())
        del doc["memory"]["guard"]["preflight_free_bytes"]
        path.write_text(json.dumps(doc))
    root = _tampered(rehearsal, tmp_path, edit)
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 2
    assert "preflight_free_bytes" in capsys.readouterr().err


def test_judge_still_passes_with_partial_layer_saturation(rehearsal, tmp_path):
    # The owner re-anchored the unlock and coverage bars (decision record
    # familias-qwen4-serving-bar-reanchor): per-layer saturation depends on which experts the
    # frozen prompts activate, so a layer below full residency must not fail the judge.
    # Under the pre-reanchor bars this same evidence failed unlock:decode-full.
    root = tmp_path / "partial"
    _gather_results(rehearsal, root)
    path = root / "decode-full.json"
    doc = json.loads(path.read_text())
    doc["pool"]["max_layer_resident"] = SPEC.num_experts - 3
    path.write_text(json.dumps(doc))
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 0
    summary = json.loads((root / "judge" / "bench-summary.json").read_text())
    assert summary["verdict"] == "PASS"
    assert summary["checks"]["unlock:decode-full"]["ok"] is True
    assert str(SPEC.num_experts - 3) in summary["checks"]["routing_coverage:decode-full"]["detail"]


def test_routing_coverage_is_informational_for_every_full_profile_process(rehearsal):
    summary = json.loads((rehearsal["judge"] / "bench-summary.json").read_text())
    for name in ("decode-full", "ttft-2048-full", "ttft-8192-full"):
        check = summary["checks"][f"routing_coverage:{name}"]
        assert check["ok"] is True
        assert "routing coverage" in check["detail"]


@pytest.mark.parametrize("which, mutate, needle", [
    ("decode-full.json",
     lambda d: d["pool_observed"].__setitem__("records", d["pool_observed"]["records"] - 1),
     "unlock:decode-full"),
    ("decode-full.json",
     lambda d: (d["pool_observed"].__setitem__("group_experts",
                                                d["pool_observed"]["group_experts"] - 1),
                d["pool_observed"].__setitem__("max_call_experts",
                                                d["pool_observed"]["group_experts"])),
     "unlock:decode-full"),
    ("decode-full.json",
     lambda d: d.__setitem__("chunks_touched", bench.expected_chunks(SPEC) - 1),
     "coverage:decode-full"),
    ("ttft-ttft-8192-full.json",
     lambda d: d["pool_observed"].__setitem__("records", d["pool_observed"]["records"] - 1),
     "unlock:ttft-8192-full"),
])
def test_reanchored_unlock_and_coverage_bars_still_fail(rehearsal, tmp_path, which, mutate,
                                                        needle):
    # The re-anchor removed per-layer saturation from the binding part, not the pool claims
    # themselves: records, group_experts and chunks_touched keep failing the judge.
    root = tmp_path / "partial-fail"
    _gather_results(rehearsal, root)
    path = root / which
    doc = json.loads(path.read_text())
    mutate(doc)
    path.write_text(json.dumps(doc))
    assert bench.main(_judge_argv(rehearsal, root), spec=SPEC, reps=REPS) == 1
    verdict = json.loads((root / "judge" / "verdict.json").read_text())
    assert verdict["first_failure"].startswith(needle)


def test_decode_refuses_to_overwrite_a_result(rehearsal, art):
    host = rehearsal["host"]
    decode = rehearsal["tmp"] / "decode.json"
    out = rehearsal["outs"]["full"]
    argv = _engine_flags(host, art["dir"], out, decode, "decode", "--profile", "full")
    assert bench.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={},
                      decode_new=DECODE_NEW, reps=REPS) == 2


def test_decode_guard_refusal_writes_verdict_75(rehearsal, art, tmp_path):
    host = dict(rehearsal["host"])
    root = tmp_path / "refuse"
    _fake = _fake_host(root)
    dev = Path(_fake["drm"]) / "card0" / "device"
    dev.joinpath("mem_info_gtt_used").write_text(str(39613 << 20))
    out = root / "decode-full"
    argv = _engine_flags(_fake, art["dir"], out, rehearsal["tmp"] / "decode.json", "decode",
                         "--profile", "full")
    rc = bench.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={},
                    decode_new=DECODE_NEW, reps=REPS)
    assert rc == 75
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["rc"] == 75 and verdict["verdict"] == "GUARD_REFUSED"


def test_decode_guard_cut_writes_verdict_76(rehearsal, art, tmp_path, monkeypatch):
    from slotstream_spark.model.families import pack_qwen4
    from slotstream_spark.runtime import qwen4_serving
    real_guard = qwen4_serving.serving_guard
    calls = [0]

    def cut_guard(*args, **kwargs):
        guard = real_guard(*args, **kwargs)
        real_checkpoint = guard.checkpoint

        def checkpoint(stage):
            calls[0] += 1
            if calls[0] == 2:
                raise pack_qwen4.PackCut("cut at load: the 76 rehearsal")
            return real_checkpoint(stage)
        guard.checkpoint = checkpoint
        return guard

    monkeypatch.setattr(bench.sv, "serving_guard", cut_guard)
    out = tmp_path / "cut" / "decode-full"
    argv = _engine_flags(rehearsal["host"], art["dir"], out, rehearsal["tmp"] / "decode.json",
                         "decode", "--profile", "full")
    rc = bench.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={},
                    decode_new=DECODE_NEW, reps=REPS)
    assert rc == 76
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["rc"] == 76 and verdict["verdict"] == "GUARD_CUT"


# --- record -----------------------------------------------------------------------------------------
def test_record_renders_the_measurement_and_passes_the_checks(rehearsal, tmp_path, capsys):
    cap_id = "20261209T000000-familias-qwen4-serving-bench"
    cap = tmp_path / "cap" / cap_id
    cap.mkdir(parents=True)
    copies = {
        "env.json": rehearsal["outs"]["full"] / "env.json",
        "prompts-meta.json": rehearsal["prompts_meta"],
        "threshold.json": rehearsal["thr"] / "threshold.json",
        "decode-full.json": rehearsal["outs"]["full"] / "decode-full.json",
        "decode-streamed.json": rehearsal["outs"]["streamed"] / "decode-streamed.json",
        "ttft-ttft-2048-full.json": rehearsal["outs"]["ttft-2048"] / "ttft-ttft-2048-full.json",
        "ttft-ttft-8192-full.json": rehearsal["outs"]["ttft-8192"] / "ttft-ttft-8192-full.json",
        "bench-summary.json": rehearsal["judge"] / "bench-summary.json",
        "bench-summary.md": rehearsal["judge"] / "bench-summary.md",
        "verdict.json": rehearsal["judge"] / "verdict.json",
        "control-engine-free.json": rehearsal["ctrl_path"],
        "control-prompt.json": rehearsal["ctrl_prompt_path"],
    }
    for name, src in copies.items():
        shutil.copyfile(src, cap / name)
    assert bench.main(["record", "--capture", str(cap), "--cap-rel", f"cap/{cap_id}",
                       "--date", "2026-12-09", "--image-digest",
                       "sha256:" + "a" * 64], spec=SPEC) == 0
    text = capsys.readouterr().out
    assert "Qwen4 25-chunk warm decode " in text and " tok/s" in text
    assert "Qwen4 cold 8K TTFT " in text and " s (target" in text
    assert "Qwen4 pool 10,240 records across 25 chunks, 0 evictions, 0 warm re-reads" in text
    record = tmp_path / "record.md"
    record.write_text(text)
    import db_check
    assert db_check.check_measurement(record, root=tmp_path) == []
    terms = ptc.load_terms(ptc.resolve_terms_path(None))
    assert list(ptc.scan_text(text, terms)) == []
    capsys.readouterr()
    assert bench.main(["record", "--capture", str(cap), "--cap-rel", f"cap/{cap_id}",
                       "--date", "2026-12-09", "--log-line"], spec=SPEC) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("- 2026-12-09 Qwen4 serving bench: record familias-qwen4-serving-bench")
    assert "verdict PASS" in line


# --- runbook and chain --------------------------------------------------------------------------------
def test_runbook_characters_and_local_paths():
    text = RUNBOOK.read_text()
    assert [f"{ch!r} ({name})" for ch, name in docs_check.FORBIDDEN.items() if ch in text] == []
    assert [name for pattern, name in docs_check.LOCAL if pattern.search(text)] == []
    assert "rc 137" in text and "--from judge" in text and "Timing rule" in text
    assert "reversal clause" in text and "--image-digest" in text


def test_runbook_repository_paths_exist():
    missing = []
    for span in runbook_check.SPAN.findall(RUNBOOK.read_text()):
        for tok in span.split():
            tok = tok.strip(",;:")
            if (any(c in tok for c in "$<>*=") or "://" in tok or tok.startswith("-")
                    or tok.startswith("/") or not re.match(r"^[\w./@+-]+$", tok)):
                continue
            looks_path = (("/" in tok and not tok.endswith("/")) or tok.endswith(runbook_check.EXTS))
            if looks_path and not (ROOT / tok).exists() and tok not in FUTURE_FILES:
                missing.append(tok)
    assert missing == []


def test_runbook_options_match_the_bench_parser():
    import argparse
    seen = set()
    subparsers = next(a for a in bench.build_parser()._actions
                      if isinstance(a, argparse._SubParsersAction)).choices
    for span in runbook_check.SPAN.findall(RUNBOOK.read_text()):
        tokens = span.split()
        at = next((i for i, t in enumerate(tokens) if t.endswith("bench_qwen4.py")), None)
        if at is None or at + 1 >= len(tokens):
            continue
        sub = tokens[at + 1]
        assert sub in subparsers, f"bench_qwen4.py has no subcommand {sub}"
        known = set(subparsers[sub]._option_string_actions)
        for tok in tokens[at + 2:]:
            if tok.startswith("--"):
                assert tok in known, f"bench_qwen4.py {sub} has no {tok}"
        seen.add(sub)
    assert {"prompts", "threshold", "decode", "ttft", "judge", "record"} <= seen


def test_chain_dry_run_lists_the_eight_steps_in_order(tmp_path):
    window, cap = tmp_path / "w", tmp_path / "c"
    out = subprocess.run(["bash", str(CHAIN), "--dry-run", ".", "/models", "qwen4-mixb-v1",
                          str(window), str(cap)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    steps = [line.split(":", 1)[0] for line in out.stdout.splitlines()
             if re.match(r"^[a-z0-9-]+: cd ", line)]
    assert steps == ["battery-gpu", "prompts", "threshold", "decode-streamed", "decode-full",
                     "ttft-2048-full", "ttft-8192-full", "judge"]
    assert not window.exists() and not cap.exists()
    judge = next(l for l in out.stdout.splitlines() if l.startswith("judge:"))
    assert "--control" in judge and "engine-free.json" in judge
    assert "--control-prompt" in judge and "free-p00-high.json" in judge
    streamed = next(l for l in out.stdout.splitlines() if l.startswith("decode-streamed:"))
    full = next(l for l in out.stdout.splitlines() if l.startswith("decode-full:"))
    assert "--no-verify" in streamed and "--no-verify" not in full


# --- timing isolation ---------------------------------------------------------------------------------
def test_only_decode_and_ttft_functions_read_clocks():
    tree = ast.parse(BENCH.read_text())
    clocks = {"perf_counter", "monotonic", "process_time", "synchronize"}
    readers = []
    for node in tree.body:      # module-level functions only; closures live inside them
        if not isinstance(node, ast.FunctionDef):
            continue
        names = ({n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
                 | {a.attr for a in ast.walk(node) if isinstance(a, ast.Attribute)})
        if names & clocks:
            readers.append(node.name)
            assert "decode" in node.name or "ttft" in node.name, \
                f"{node.name} reads a clock"
    assert {r for r in readers if not r.startswith("cmd_")} == \
        {"timed_decode_rep", "timed_ttft_rep"}
    assert "import time" in BENCH.read_text()

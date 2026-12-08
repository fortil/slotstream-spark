"""The tool-calling gate tool: the 42 + 42 prompts on the real tokenizer and the vendored
encoder, the engine halves on the tiny twin, the judge at every pre-registered edge and the
record grammar with the privacy and timing scans (one scoped exception for the model's text)."""
import copy
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import db_check  # noqa: E402
import docs_check  # noqa: E402
import gate_toolcall_qwen4 as gt  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
import toolcall_step37 as tc  # noqa: E402
from synth_qwen4_ckpt import tiny_free_prompts, tiny_tf_sequences  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30
KEY_BANS = ("time", "second", "_ms", "_us", "latency", "throughput", "tok_s", "elapsed",
            "duration", "wall", "t_model", "ttft", "gb_s", "gbs", "tflops", "fps")
UNIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:tok/s|tokens/s|GB/s|MB/s|ms|us|TFLOPS|fps)\b")
WORDS = re.compile(r"TTFT|t_model|latency|throughput|elapsed|duration", re.IGNORECASE)
ABS_PATH = re.compile(r"(?<![\w.])/(?:tmp|private|var|Users|home|Volumes|opt|mnt)/")
BLANKED = ("args", "content", "mismatch")


@pytest.fixture(scope="module", autouse=True)
def _env():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The real 42 + 42 payloads, built once."""
    d = tmp_path_factory.mktemp("real-prompts")
    assert gt.main(["prompts", "--out-tf", str(d / "tf.json"), "--out-free", str(d / "free.json")]) == 0
    from slotstream_spark.model.families.qwen4 import QWEN4
    return {"dir": d, "tf": ock.read_sequences(d / "tf.json", QWEN4),
            "free": ock.read_sequences(d / "free.json", QWEN4)}


def _keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key)
            yield from _keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _keys(item)


def _scan(name, body):
    assert not UNIT.search(body), f"{name}: a time or throughput unit"
    assert not WORDS.search(body), f"{name}: a timing word"
    assert not ABS_PATH.search(body), f"{name}: an absolute path"
    for pattern, label in docs_check.LOCAL:
        assert not pattern.search(body), f"{name}: {label}"


def _blank(doc):
    """The one scoped exception: the model's own text and the fixture's parameter names live
    under rows[].args, rows[].content and rows[].mismatch."""
    doc = copy.deepcopy(doc)
    for row in doc.get("rows", []):
        for key in BLANKED:
            if key in row:
                row[key] = ""
    return doc


def _scan_json(path, scoped=False):
    doc = json.loads(Path(path).read_text())
    for key in _keys(doc):
        assert not any(bad in key.lower() for bad in KEY_BANS), f"{Path(path).name}: key {key}"
    body = json.dumps(_blank(doc)) if scoped else Path(path).read_text()
    _scan(Path(path).name, body)


# --- prompts -----------------------------------------------------------------------------------
def test_prompts_42_and_42_with_the_pinned_special_ids(real):
    assert len(real["tf"]["sequences"]) == 42 and len(real["free"]["sequences"]) == 42
    assert real["free"]["meta"]["stop_ids"] == [248044, 248046, 248059]
    assert real["free"]["meta"]["think_close_id"] == 248069
    assert real["free"]["meta"]["max_new"] == 1024 == gt.MAX_NEW


def test_each_block_decodes_to_the_encoder_call_segments(real):
    encoder, tok = gt.load_encoder(), Qwen4Tokenizer.vendored()
    for i, (name, user, params) in enumerate(tc.TOOL_DOMAINS):
        for effort in gt.EFFORTS:
            sid = f"tf-p{i:02d}-{effort}"
            ids = real["tf"]["sequences"][sid]
            meta = real["tf"]["meta"]["per_sequence"][sid]
            messages = [{"role": "user", "content": user},
                        {"role": "assistant", "reasoning_content": "",
                         "tool_calls": [{"function": {"name": name, "arguments": dict(params)}}]}]
            segments = encoder.encode(messages, tc.TOOLS_JSON, reasoning_effort=effort)
            region = "".join(s.text for s in segments if s.tag in gt.TC_TAGS)
            b0, b1 = meta["block"]
            assert tok.decode_bytes(ids[b0:b1]).decode() == region
            body = next(s.text for s in segments if s.tag == "tc/body")
            assert body == gt._body_text(name, [(k, v) for k, v in params])
            assert body.endswith("</function>\n")
            assert ids == encoder.to_tokens(segments)
            covered = b"".join(tok.decode_single_token_bytes(ids[p]) for p in meta["name_value_positions"])
            assert all(p in range(b0, b1) for p in meta["name_value_positions"])
            assert name.encode() in covered
            assert all(v.encode() in covered for _, v in params)


def test_free_tails_open_the_think_block(real):
    tok = Qwen4Tokenizer.vendored()
    for effort, tail in (("high", "<|im_start|>assistant\n<think>"),
                         ("off", "<|im_start|>assistant\n<think></think>")):
        for i in range(len(tc.TOOL_DOMAINS)):
            ids = real["free"]["sequences"][f"free-p{i:02d}-{effort}"]
            n = len(tok.tokenize_segment(tail, allow_special=True))
            assert tok.decode_bytes(ids[-n:]).decode() == tail
    assert gt.EFFORTS == ("high", "off")


def test_plan_has_no_torch(capsys):
    assert gt.main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stop_ids"] == [248044, 248046, 248059] and plan["tf_agreement_min"] == 0.95
    assert plan["gate_own_device_mib"] == 23_644 and plan["gtt_limit_mib"] == 63_256


# --- engine halves -------------------------------------------------------------------------------
def _host_args(tmp_path, art):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {64 * GIB // 1024} kB\n")
    dev = tmp_path / "drm" / "card0" / "device"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "mem_info_gtt_used").write_text(str(1000 << 20))
    oom, status = tmp_path / "oom", tmp_path / "status"
    oom.write_text("0")
    status.write_text("VmHWM: 100 kB\nVmRSS: 80 kB\nRssAnon: 10 kB\nRssFile: 60 kB\nRssShmem: 10 kB\n")
    return ["--artifact", art["dir"], "--backend", "twin", "--meminfo", str(meminfo),
            "--drm-root", str(tmp_path / "drm"), "--oom-path", str(oom), "--status-path", str(status),
            "--allow-buffered"]


def _tiny_engine(art):
    from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
    from slotstream_spark.runtime import qwen4_backend_np as bnp
    from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
    loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    return Qwen4Engine(bnp.TwinBackend(), loader, pool_records=3, group_experts=3,
                       prefill_chunk=64, block_m=8), loader


def test_engine_tf_on_the_tiny_twin(tmp_path, art):
    payload = tiny_tf_sequences(tmp_path / "tf.json")
    assert gt.main(["engine-tf", *_host_args(tmp_path, art), "--out", str(tmp_path / "out"),
                    "--sequences", str(tmp_path / "tf.json")], spec=SPEC,
                   chunk_bytes=MODEL_CHUNK_BYTES, environ={}) == 0
    doc = json.loads((tmp_path / "out" / "engine-tf.json").read_text())
    assert doc["status"] == "ok" and doc["ledger"]["ledger_equals_loader"]
    engine, loader = _tiny_engine(art)
    try:
        for row, (sid, ids) in zip(doc["rows"], payload["sequences"].items()):
            b0, b1 = payload["meta"]["per_sequence"][sid]["block"]
            _, arg = gc.score_sequence(engine, ids, sub=64)
            assert row["id"] == sid and row["argmax_block"] == arg[b0 - 1:b1 - 1].tolist()
            assert len(row["argmax_block"]) == b1 - b0 and math.isfinite(row["nll_sum"])
    finally:
        loader.close()
    _scan_json(tmp_path / "out" / "engine-tf.json")


def test_engine_free_on_the_tiny_twin(tmp_path, art):
    payload = tiny_free_prompts(tmp_path / "free.json")
    assert gt.main(["engine-free", *_host_args(tmp_path, art), "--out", str(tmp_path / "out"),
                    "--prompts", str(tmp_path / "free.json")], spec=SPEC,
                   chunk_bytes=MODEL_CHUNK_BYTES, environ={}) == 0
    doc = json.loads((tmp_path / "out" / "engine-free.json").read_text())
    engine, loader = _tiny_engine(art)
    try:
        for row, (sid, ids) in zip(doc["rows"], payload["sequences"].items()):
            want, info = engine.generate(ids, 4, stop_ids=(94, 95))
            assert row["gen_ids"] == want and row["stopped_on"] == info["stopped_on"]
            assert row["stopped_on"] in (94, 95) or row["new_tokens"] == 4
    finally:
        loader.close()
    _scan_json(tmp_path / "out" / "engine-free.json")


# --- judge --------------------------------------------------------------------------------------------
def _call_text(index, effort, value_override=None):
    name, user, params = tc.TOOL_DOMAINS[index]
    pairs = [(k, v) for k, v in params]
    if value_override is not None:
        pairs[0] = (pairs[0][0], value_override)
    return "<tool_call>\n" + gt._body_text(name, pairs) + "</tool_call>"


def _gen_ids(index, effort, *, value=None, no_call=False):
    tok = Qwen4Tokenizer.vendored()
    text = "I have nothing to call.<|im_end|>" if no_call else _call_text(index, effort, value)
    ids = tok.tokenize_segment(text, allow_special=True)
    if effort == "high":
        ids = tok.tokenize_segment("let me think</think>", allow_special=True) + ids
    return ids


class Files:
    """Engine and oracle files for the real payloads, correct by default."""

    def __init__(self, tmp_path, real):
        self.tmp, self.real = tmp_path, real
        self.tf, self.free = real["tf"], real["free"]
        self.oracle_arg = {}
        rng = np.random.default_rng(0)
        for sid, ids in self.tf["sequences"].items():
            self.oracle_arg[sid] = (rng.integers(0, 1000, len(ids) - 1)).astype(np.int32)
        self.eng_tf = {sid: self.oracle_arg[sid][b0 - 1:b1 - 1].tolist()
                       for sid, (b0, b1) in ((s, m["block"]) for s, m in self.tf["meta"]["per_sequence"].items())}
        self.oracle_gen, self.eng_gen = {}, {}
        for sid in self.free["sequences"]:
            i, effort = int(sid[6:8]), sid.split("-")[-1]
            self.oracle_gen[sid] = _gen_ids(i, effort)
            self.eng_gen[sid] = _gen_ids(i, effort)

    def write(self):
        t = self.tmp
        rows = [(np.zeros(len(self.tf["sequences"][sid]) - 1), self.oracle_arg[sid])
                for sid in self.tf["sequences"]]
        import shutil
        shutil.rmtree(t / "score", ignore_errors=True)
        shutil.rmtree(t / "gen", ignore_errors=True)
        ock.write_score(t / "score", self.tf["sha256"], rows, {})
        for sid, ids in self.free["sequences"].items():
            ock.write_generation(t / "gen", self.free["sha256"], (sid, ids), self.oracle_gen[sid], None)
        (t / "engine-tf.json").write_text(json.dumps({
            "status": "ok", "rows": [{"id": s, "argmax_block": a, "nll_sum": 0.0, "host": {}}
                                     for s, a in self.eng_tf.items()]}))
        (t / "engine-free.json").write_text(json.dumps({
            "status": "ok", "rows": [{"id": s, "gen_ids": g, "stopped_on": 248059, "new_tokens": len(g),
                                      "host": {}} for s, g in self.eng_gen.items()]}))

    def judge(self, out="judged"):
        self.write()
        t, d = self.tmp, self.real["dir"]
        return gt.main(["judge", "--tf", str(d / "tf.json"), "--free", str(d / "free.json"),
                        "--engine-tf", str(t / "engine-tf.json"), "--engine-free", str(t / "engine-free.json"),
                        "--oracle-score", str(t / "score"), "--oracle-gen", str(t / "gen"),
                        "--out", str(t / out)])


def _verdict(tmp_path, out="judged"):
    return json.loads((tmp_path / out / "verdict.json").read_text())


def test_judge_passes_when_both_sides_are_identical(tmp_path, real):
    f = Files(tmp_path, real)
    assert f.judge() == 0
    assert _verdict(tmp_path) == {"rc": 0, "verdict": "PASS", "first_failure": None}
    summary = json.loads((tmp_path / "judged" / "toolcall-summary.json").read_text())
    for effort in gt.EFFORTS:
        assert summary["tf"][effort]["agreement"] == 1.0 and summary["free"][effort]["passed"] == 21
    assert len(summary["rows"]) == 42 and all(r["ok"] for r in summary["rows"])


def _positions(files, effort, nv):
    out = []
    for sid, m in files.tf["meta"]["per_sequence"].items():
        if sid.endswith(f"-{effort}"):
            b0, b1 = m["block"]
            keep = set(m["name_value_positions"])
            out += [(sid, t) for t in range(b0, b1) if (t in keep) == nv]
    return out


def test_judge_fails_at_094_agreement(tmp_path, real):
    f = Files(tmp_path, real)
    total = sum(m["block"][1] - m["block"][0] for s, m in f.tf["meta"]["per_sequence"].items()
                if s.endswith("-high"))
    flips = _positions(f, "high", nv=False)[:int(0.06 * total) + 1]
    for sid, t in flips:
        b0 = f.tf["meta"]["per_sequence"][sid]["block"][0]
        f.eng_tf[sid][t - b0] += 1
    assert f.judge() == 1
    first = _verdict(tmp_path)["first_failure"]
    assert first.startswith("tf_agreement:high")
    summary = json.loads((tmp_path / "judged" / "toolcall-summary.json").read_text())
    assert 0.93 < summary["tf"]["high"]["agreement"] < 0.95 and summary["tf"]["high"]["name_value_divergences"] == 0


def test_judge_fails_on_one_name_position_divergence_at_099(tmp_path, real):
    f = Files(tmp_path, real)
    sid, t = _positions(f, "off", nv=True)[0]
    f.eng_tf[sid][t - f.tf["meta"]["per_sequence"][sid]["block"][0]] += 1
    assert f.judge() == 1
    assert _verdict(tmp_path)["first_failure"].startswith("tf_name_value:off")
    summary = json.loads((tmp_path / "judged" / "toolcall-summary.json").read_text())
    assert summary["tf"]["off"]["agreement"] > 0.99


def test_judge_fails_on_one_differing_free_argument(tmp_path, real):
    f = Files(tmp_path, real)
    f.eng_gen["free-p00-high"] = _gen_ids(0, "high", value="Rome")
    assert f.judge() == 1
    assert _verdict(tmp_path)["first_failure"].startswith("free_run:high")
    summary = json.loads((tmp_path / "judged" / "toolcall-summary.json").read_text())
    bad = [r for r in summary["rows"] if not r["ok"]]
    assert [r["id"] for r in bad] == ["free-p00-high"] and bad[0]["mismatch"]["kind"] == "value"


def test_judge_fails_when_both_sides_have_no_block(tmp_path, real):
    f = Files(tmp_path, real)
    f.eng_gen["free-p05-off"] = _gen_ids(5, "off", no_call=True)
    f.oracle_gen["free-p05-off"] = _gen_ids(5, "off", no_call=True)
    assert f.judge() == 1
    assert _verdict(tmp_path)["first_failure"].startswith("free_run:off")
    summary = json.loads((tmp_path / "judged" / "toolcall-summary.json").read_text())
    assert summary["free"]["off"]["no_call"] == 1
    row = next(r for r in summary["rows"] if r["id"] == "free-p05-off")
    assert row["mismatch"]["kind"] == "missing_block" and row["function"] is None


def test_judge_refuses_when_an_effort_is_missing(tmp_path, real):
    f = Files(tmp_path, real)
    f.eng_tf = {s: a for s, a in f.eng_tf.items() if not s.endswith("-off")}
    assert f.judge() == 2
    assert not (tmp_path / "judged").exists()


def test_judge_refuses_a_missing_generation(tmp_path, real):
    f = Files(tmp_path, real)
    f.judge()
    next((tmp_path / "gen").glob("gen-*/free-p03-high.json")).unlink()
    d = real["dir"]
    assert gt.main(["judge", "--tf", str(d / "tf.json"), "--free", str(d / "free.json"),
                    "--engine-tf", str(tmp_path / "engine-tf.json"),
                    "--engine-free", str(tmp_path / "engine-free.json"),
                    "--oracle-score", str(tmp_path / "score"), "--oracle-gen", str(tmp_path / "gen"),
                    "--out", str(tmp_path / "again")]) == 2


# --- record and scans --------------------------------------------------------------------------------
def _capture(tmp_path, real, *, fail=False):
    f = Files(tmp_path, real)
    if fail:
        f.eng_gen["free-p00-high"] = _gen_ids(0, "high", value="Rome")
    rc = f.judge()
    cap_rel = "db/sources/runs/2026/12/20261208T120000-familias-qwen4-gate-toolcall"
    cap = tmp_path / cap_rel
    cap.mkdir(parents=True)
    for name in ("toolcall-summary.json", "verdict.json"):
        (cap / name).write_text((tmp_path / "judged" / name).read_text())
    (cap / "env.json").write_text(json.dumps({"mode": "twin", "device_key": "gfx1151", "block_m": 8}))
    return rc, cap, cap_rel


def _record(cap, cap_rel, capsys, *extra):
    capsys.readouterr()
    assert gt.main(["record", "--capture", str(cap), "--cap-rel", cap_rel + "/", "--date",
                    "2026-12-08", *extra]) == 0
    return capsys.readouterr().out


def test_record_passes_db_check_and_the_scans(tmp_path, real, capsys):
    rc, cap, cap_rel = _capture(tmp_path, real)
    assert rc == 0
    text = _record(cap, cap_rel, capsys)
    line = _record(cap, cap_rel, capsys, "--log-line")
    record = tmp_path / "db" / "records" / "measurements" / "familias-qwen4-gate-toolcall.md"
    record.parent.mkdir(parents=True)
    record.write_text(text)
    assert db_check.check_measurement(record, root=tmp_path) == []
    assert len([l for l in text.splitlines() if l.startswith("Verdict:")]) == 1
    assert text.startswith("# familias-qwen4-gate-toolcall: block agreement and free-run tool calls")
    assert "| high |" in text and "| off |" in text and re.match(r"^- 2026-12-08 ", line)
    _scan("record", text)
    _scan("log line", line)
    _scan_json(tmp_path / "judged" / "verdict.json")
    _scan_json(tmp_path / "judged" / "toolcall-summary.json", scoped=True)
    _scan_json(real["dir"] / "tf.json")
    _scan_json(real["dir"] / "free.json")


def test_failing_record_lists_rows_by_kind_only(tmp_path, real, capsys):
    rc, cap, cap_rel = _capture(tmp_path, real, fail=True)
    assert rc == 1
    text = _record(cap, cap_rel, capsys)
    assert "| free-p00-high | get_weather | value |" in text
    assert "Paris" not in text and "Rome" not in text and "city" not in text
    _scan("record", text)


def test_the_scoped_scan_exception_is_exactly_the_model_text(tmp_path, real):
    rc, cap, cap_rel = _capture(tmp_path, real)
    summary_path = tmp_path / "judged" / "toolcall-summary.json"
    doc = json.loads(summary_path.read_text())
    p03 = next(r for r in doc["rows"] if r["id"] == "free-p03-high")
    assert ["duration_minutes", "45"] in p03["args"]
    _scan_json(summary_path, scoped=True)                       # the scoped scan passes on a p03 row
    with pytest.raises(AssertionError):
        _scan_json(summary_path, scoped=False)                  # without the blanking it fails
    # the word anywhere else still fails: every other output, record and log line included
    for name in ("verdict.json", "engine-tf.json", "engine-free.json"):
        body = (tmp_path / name).read_text() if (tmp_path / name).exists() else \
            (tmp_path / "judged" / name).read_text()
        with pytest.raises(AssertionError):
            _scan(name, body + " duration_minutes")
    for body in (json.dumps(real["tf"]["meta"]), "- 2026-12-08 record", "Verdict: PASS"):
        with pytest.raises(AssertionError):
            _scan("other", body + " duration")
    outside = copy.deepcopy(doc)
    outside["tf"]["high"]["note"] = "duration"
    with pytest.raises(AssertionError):
        _scan("summary", json.dumps(_blank(outside)))

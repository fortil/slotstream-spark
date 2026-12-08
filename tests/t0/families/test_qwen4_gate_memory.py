"""The memory and coexistence gate tool: the threshold cases at the byte, the judge on a
realistic-shaped correct run and at every bar edge, the neighbor-only drift told apart from an
engine leak, and the record grammar with the privacy and timing scans."""
import copy
import json
import re
import sys
from pathlib import Path

import pytest

from slotstream_spark.model.families import pack_qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.runtime import qwen4_runtime as rt
from synth_qwen4_model import tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import db_check  # noqa: E402
import docs_check  # noqa: E402
import gate_memory_qwen4 as gm  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402

GIB, MIB = 1 << 30, 1 << 20
KEY_BANS = ("time", "second", "_ms", "_us", "latency", "throughput", "tok_s", "elapsed",
            "duration", "wall", "t_model", "ttft", "gb_s", "gbs", "tflops", "fps")
UNIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:tok/s|tokens/s|GB/s|MB/s|ms|us|TFLOPS|fps)\b")
WORDS = re.compile(r"TTFT|t_model|latency|throughput|elapsed|duration", re.IGNORECASE)
ABS_PATH = re.compile(r"(?<![\w.])/(?:tmp|private|var|Users|home|Volumes|opt|mnt)/")

NEED = gc.need_for(QWEN4)
DECLARED = {("allowance" if k == "runtime" else k): v for k, v in NEED.items()}
LIMIT = gc.gate_guard("/dev/null", NEED, QWEN4, "/dev/null").gtt_limit_mib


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


def _scan_json(path):
    body = Path(path).read_text()
    for key in _keys(json.loads(body)):
        assert not any(bad in key.lower() for bad in KEY_BANS), f"{Path(path).name}: key {key}"
    _scan(Path(path).name, body)


# --- threshold ----------------------------------------------------------------------------------
def test_threshold_on_qwen4_lists_the_byte_values(tmp_path, capsys):
    assert gm.main(["threshold", "--out", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "threshold.json").read_text())
    by = {c["name"]: c for c in doc["cases"]}
    kb = -(-(rt.pack_qwen4.DM12_FLOOR_BYTES + NEED["peak_bytes"]) // 1024)
    own = (NEED["table"] + NEED["residents"] + NEED["pool"] + NEED["caches"] + NEED["states"]
           + NEED["workspace"] + 2 * 1024 * QWEN4.vocab_size * 4 + (1 << 30)) >> 20
    limit = 35_074 + 4_538 + own
    assert (kb, own, limit) == (51_375_096, 23_644, 63_256)
    assert doc["all_ok"] and len(doc["cases"]) == 9
    assert (by["preflight_mem_accept"]["value"], by["preflight_mem_refuse"]["value"]) == (kb, kb - 1)
    assert (by["neighbor_accept"]["value"], by["neighbor_refuse"]["value"]) == (39_612, 39_613)
    assert (by["checkpoint_gtt_pass"]["value"], by["checkpoint_gtt_cut"]["value"]) == (limit, limit + 1)
    assert by["checkpoint_floor_pass"]["value"] == (12 << 30) // 1024
    assert by["guard_preflight_over_neighbor_limit"]["observed"] == "pass"
    assert by["neighbor_refuse"]["observed"] == "refuse(75)" and by["checkpoint_gtt_cut"]["observed"] == "cut(76)"
    _scan_json(tmp_path / "threshold.json")


def test_threshold_on_the_tiny_spec():
    spec = tiny_model_spec()
    doc = gm.build_threshold(spec)
    assert doc["all_ok"] and len(doc["cases"]) == 9
    need = gc.need_for(spec)
    assert doc["declared_peak_bytes"] == need["peak_bytes"]
    assert doc["gtt_limit_mib"] == 35_074 + 4_538 + gc.gate_own_device_mib(spec, need)


def test_plan_prints_the_budget_and_labels_the_shipped_limit(capsys):
    assert gm.main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["declared_peak_bytes"] == 39_723_196_416 and plan["serve_phase"] == 29_144_267_288
    assert plan["guard_min_mem_available"] == 52_608_098_304
    assert (plan["neighbor_preflight_limit_mib"], plan["gate_own_device_mib"], plan["gtt_limit_mib"]) == (
        39_612, 23_644, 63_256)
    assert plan["shipped_engine_guard_gtt_limit_mib_not_used"] == 60_220


# --- judge --------------------------------------------------------------------------------------
class Run:
    """Synthetic memory_block-shaped files of three processes, realistic and correct by default."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.docs = {n: self._doc() for n in ("engine-quality", "engine-tf", "engine-free")}
        self.threshold = {"all_ok": True, "cases": [
            {"name": "preflight_mem_accept", "value": 51375096, "unit": "kB", "expected": "pass",
             "observed": "pass", "ok": True}]}
        self.leak = dict(rss=0, dev=0, mem=0, gtt=0)

    @staticmethod
    def _doc():
        free0 = 100 * GIB
        samples = [{"free_bytes": free0 - (24 * GIB) * i // 3, "gtt_mib": 36_000 + 10 * i,
                    "vm_rss_bytes": 17_500 * MIB, "device_reserved_bytes": 20_000 * MIB}
                   for i in range(4)]
        return {"status": "ok", "rows": [{"id": f"s{i}", "host": s} for i, s in enumerate(samples)],
                "memory": {"declared": copy.deepcopy(DECLARED),
                           "load": {"host_hwm_bytes": 17_920 * MIB, "device_max_reserved_bytes": 16_896 * MIB},
                           "serve": {"device_max_reserved_bytes": 23_040 * MIB},
                           "status": {"vm_hwm": 1, "rss_anon": 1, "rss_file": 1, "rss_shmem": 1},
                           "gtt_limit_mib": LIMIT, "neighbor_limit_mib": 39_612,
                           "guard": {"n": 6, "all_ok": True, "min_free_bytes": free0 - 24 * GIB,
                                     "max_gtt_mib": 36_030, "preflight_free_bytes": free0,
                                     "preflight_gtt_mib": 35_900}}}

    def judge(self, out="judged", leak_from="engine-quality"):
        first, last = self.docs[leak_from]["rows"][0]["host"], self.docs[leak_from]["rows"][-1]["host"]
        last["vm_rss_bytes"] = first["vm_rss_bytes"] + self.leak["rss"] * MIB
        last["device_reserved_bytes"] = first["device_reserved_bytes"] + self.leak["dev"] * MIB
        last["free_bytes"] = first["free_bytes"] - self.leak["mem"] * MIB
        last["gtt_mib"] = first["gtt_mib"] + self.leak["gtt"]
        paths = {}
        for name, doc in self.docs.items():
            paths[name] = self.tmp / f"{name}.json"
            paths[name].write_text(json.dumps(doc))
        (self.tmp / "threshold.json").write_text(json.dumps(self.threshold))
        argv = ["judge", "--threshold", str(self.tmp / "threshold.json"), "--leak-from",
                str(paths[leak_from]), "--out", str(self.tmp / out)]
        for name in ("engine-quality", "engine-tf", "engine-free"):
            argv += ["--engine", str(paths[name])]
        return gm.main(argv)

    def verdict(self, out="judged"):
        return json.loads((self.tmp / out / "verdict.json").read_text())


def test_a_realistic_correct_run_passes_where_the_summed_peak_would_fail(tmp_path):
    run = Run(tmp_path)
    doc = run.docs["engine-quality"]["memory"]
    summed = doc["load"]["host_hwm_bytes"] + doc["serve"]["device_max_reserved_bytes"]
    assert summed > DECLARED["peak_bytes"] and summed >= 39 * GIB       # the rejected sum fails
    assert run.judge() == 0 and run.verdict() == {"rc": 0, "verdict": "PASS", "first_failure": None}
    summary = json.loads((tmp_path / "judged" / "memory-summary.json").read_text())
    assert [p["process"] for p in summary["processes"]] == ["engine-quality", "engine-tf", "engine-free"]
    assert summary["processes"][0]["host_drop_bytes"] == 24 * GIB
    assert summary["leak"]["own_growth_mib"] == 0


def test_host_drop_at_the_declared_peak_passes_and_one_byte_more_fails(tmp_path):
    run = Run(tmp_path)
    doc = run.docs["engine-tf"]
    doc["memory"]["guard"]["min_free_bytes"] = doc["memory"]["guard"]["preflight_free_bytes"] - DECLARED["peak_bytes"]
    for r in doc["rows"]:
        r["host"]["free_bytes"] = doc["memory"]["guard"]["min_free_bytes"]
    assert run.judge() == 0
    for r in doc["rows"]:
        r["host"]["free_bytes"] -= 1
    doc["memory"]["guard"]["min_free_bytes"] -= 1
    assert run.judge("again") == 1 and run.verdict("again")["first_failure"].startswith("peak:engine-tf")


@pytest.mark.parametrize("path,key,limit_key,prefix", [
    (("serve",), "device_max_reserved_bytes", "serve_phase", "serve_device"),
    (("load",), "host_hwm_bytes", "load_phase", "load_host"),
    (("load",), "device_max_reserved_bytes", "load_phase", "load_device")])
def test_phase_marks_fail_one_byte_over_their_declared_phase(tmp_path, path, key, limit_key, prefix):
    run = Run(tmp_path)
    mem = run.docs["engine-free"]["memory"]
    mem[path[0]][key] = DECLARED[limit_key]
    assert run.judge() == 0
    mem[path[0]][key] = DECLARED[limit_key] + 1
    assert run.judge("again") == 1 and run.verdict("again")["first_failure"].startswith(prefix)


@pytest.mark.parametrize("field,prefix", [("rss", "own_growth_rss"), ("dev", "own_growth_device")])
def test_own_growth_over_the_bound_fails(tmp_path, field, prefix):
    run = Run(tmp_path)
    run.leak[field] = 2048
    assert run.judge() == 0
    run.leak[field] = 2049
    assert run.judge("again") == 1 and run.verdict("again")["first_failure"].startswith(prefix)


def test_a_mem_available_drop_equal_to_the_engines_own_growth_is_the_engines(tmp_path):
    run = Run(tmp_path)
    run.leak.update(rss=2049, mem=2049)
    assert run.judge() == 1
    assert run.verdict()["first_failure"].startswith("own_growth_rss")


def test_the_neighbor_alone_moving_1500_passes_and_2500_refuses(tmp_path):
    run = Run(tmp_path)
    run.leak.update(mem=1500, gtt=1500)
    assert run.judge() == 0
    summary = json.loads((tmp_path / "judged" / "memory-summary.json").read_text())
    assert summary["leak"]["external_mem_drift_mib"] == 1500 and summary["leak"]["own_growth_mib"] == 0
    run.leak.update(mem=2500, gtt=0)
    assert run.judge("again") == 2 and not (tmp_path / "again").exists()
    run.leak.update(mem=0, gtt=2500)
    assert run.judge("again2") == 2


def test_own_growth_wins_over_a_neighbor_that_also_moved(tmp_path):
    run = Run(tmp_path)
    run.leak.update(dev=2049, mem=2049 + 2500)
    assert run.judge() == 1 and run.verdict()["first_failure"].startswith("own_growth_device")


def test_host_drift_beyond_the_bound_that_is_not_neighbor_is_the_engines(tmp_path):
    run = Run(tmp_path)
    run.leak.update(rss=1500, mem=3500)       # own 1500, external 2000 <= bound, host drift 3500 > bound
    assert run.judge() == 1
    assert run.verdict()["first_failure"].startswith("host_drift_mem")


def test_one_sample_under_the_floor_or_over_the_gtt_limit_fails(tmp_path):
    run = Run(tmp_path)
    run.docs["engine-tf"]["rows"][1]["host"]["free_bytes"] = gm.FLOOR - 1
    assert run.judge() == 1 and run.verdict()["first_failure"].startswith("floor:engine-tf")
    run = Run(tmp_path)
    run.docs["engine-tf"]["rows"][1]["host"]["gtt_mib"] = LIMIT + 1
    assert run.judge("again") == 1 and run.verdict("again")["first_failure"].startswith("gtt_limit:engine-tf")


def test_one_guard_event_not_ok_fails(tmp_path):
    run = Run(tmp_path)
    run.docs["engine-free"]["memory"]["guard"]["all_ok"] = False
    assert run.judge() == 1 and run.verdict()["first_failure"].startswith("guard_events:engine-free")


def test_a_failed_threshold_fails(tmp_path):
    run = Run(tmp_path)
    run.threshold["all_ok"] = False
    assert run.judge() == 1 and run.verdict()["first_failure"].startswith("threshold")


def test_refusals_are_exit_2(tmp_path):
    run = Run(tmp_path)
    run.docs["engine-tf"]["memory"]["guard"]["preflight_gtt_mib"] = 39_613
    assert run.judge() == 2
    run = Run(tmp_path)
    run.docs["engine-free"]["memory"]["declared"]["peak_bytes"] += 1
    assert run.judge() == 2
    run = Run(tmp_path)
    del run.docs["engine-free"]["rows"][0]["host"]
    assert run.judge() == 2
    run = Run(tmp_path)
    run.docs["engine-tf"]["status"] = "error"
    assert run.judge() == 2
    run = Run(tmp_path)
    run.docs["engine-quality"]["memory"]["gtt_limit_mib"] = 60_220
    assert run.judge() == 2
    run = Run(tmp_path)
    run.judge()
    (tmp_path / "engine-tf.json").unlink()
    assert gm.main(["judge", "--threshold", str(tmp_path / "threshold.json"), "--engine",
                    str(tmp_path / "engine-tf.json"), "--leak-from", str(tmp_path / "engine-quality.json"),
                    "--out", str(tmp_path / "x")]) == 2


# --- record -------------------------------------------------------------------------------------------
def _record(cap, cap_rel, capsys, *extra):
    capsys.readouterr()
    assert gm.main(["record", "--capture", str(cap), "--cap-rel", cap_rel + "/", "--date",
                    "2026-12-08", *extra]) == 0
    return capsys.readouterr().out


def test_record_passes_db_check_and_the_scans(tmp_path, capsys):
    run = Run(tmp_path)
    assert gm.main(["threshold", "--out", str(tmp_path)]) == 0
    run.threshold = json.loads((tmp_path / "threshold.json").read_text())
    assert run.judge() == 0
    cap_rel = "db/sources/runs/2026/12/20261208T120000-familias-qwen4-gate-memory"
    cap = tmp_path / cap_rel
    cap.mkdir(parents=True)
    for name in ("memory-summary.json", "verdict.json"):
        (cap / name).write_text((tmp_path / "judged" / name).read_text())
    text = _record(cap, cap_rel, capsys)
    line = _record(cap, cap_rel, capsys, "--log-line")
    record = tmp_path / "db" / "records" / "measurements" / "familias-qwen4-gate-memory.md"
    record.parent.mkdir(parents=True)
    record.write_text(text)
    assert db_check.check_measurement(record, root=tmp_path) == []
    assert len([l for l in text.splitlines() if l.startswith("Verdict:")]) == 1
    assert text.startswith("# familias-qwen4-gate-memory: declared budget, preflight thresholds, peak and leak")
    assert "| preflight_mem_accept | 51375096 | kB |" in text and re.match(r"^- 2026-12-08 ", line)
    _scan("record", text)
    _scan("log line", line)
    for name in ("memory-summary.json", "verdict.json"):
        _scan_json(tmp_path / "judged" / name)
    _scan_json(tmp_path / "threshold.json")


def test_failing_record_carries_the_first_failure(tmp_path, capsys):
    run = Run(tmp_path)
    run.leak["dev"] = 2049
    assert run.judge() == 1
    cap_rel = "db/sources/runs/2026/12/20261208T120000-familias-qwen4-gate-memory"
    cap = tmp_path / cap_rel
    cap.mkdir(parents=True)
    for name in ("memory-summary.json", "verdict.json"):
        (cap / name).write_text((tmp_path / "judged" / name).read_text())
    text = _record(cap, cap_rel, capsys)
    verdict = [l for l in text.splitlines() if l.startswith("Verdict:")]
    assert len(verdict) == 1 and verdict[0].startswith("Verdict: FAIL") and "own_growth_device" in verdict[0]

"""The quality gate tool: the corpus builder on the real tokenizer, the engine subcommand on the
tiny twin, the judge at every bar edge, and the record grammar with the privacy and timing scans."""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families.qwen4 import QWEN4
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import db_check  # noqa: E402
import docs_check  # noqa: E402
import gate_quality_qwen4 as gq  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
from synth_qwen4_ckpt import tiny_quality_sequences  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30
KEY_BANS = ("time", "second", "_ms", "_us", "latency", "throughput", "tok_s", "elapsed",
            "duration", "wall", "t_model", "ttft", "gb_s", "gbs", "tflops", "fps")
UNIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:tok/s|tokens/s|GB/s|MB/s|ms|us|TFLOPS|fps)\b")
WORDS = re.compile(r"TTFT|t_model|latency|throughput|elapsed|duration", re.IGNORECASE)
ABS_PATH = re.compile(r"(?<![\w.])/(?:tmp|private|var|Users|home|Volumes|opt|mnt)/")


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


# --- corpus ----------------------------------------------------------------------------------
WORDS_POOL = ("alpha beta gamma delta epsilon zeta theta iota kappa lambda sigma omega river stone "
              "forest window garden bridge market lantern harbor meadow copper velvet").split()


def _wikitext_dir(tmp_path, n_chars=70_000):
    rng = np.random.default_rng(0)
    text = " ".join(WORDS_POOL[i] for i in rng.integers(0, len(WORDS_POOL), n_chars // 6))
    rows = [text[i:i + 700] for i in range(0, len(text), 700)]
    d = tmp_path / "wikitext"
    d.mkdir()
    (d / "test_rows.json").write_text(json.dumps(rows))
    sha = hashlib.sha256((d / "test_rows.json").read_bytes()).hexdigest()
    (d / "test_rows.sha256").write_text(sha + "\n")
    return d, sha


def _code_root(tmp_path, py_files=6, json_files=6, json_chars=6000, name="code"):
    root = tmp_path / name
    (root / "pkg").mkdir(parents=True)
    rng = np.random.default_rng(1)
    for i in range(py_files):
        body = "\n".join(f"def f{i}_{j}(x, y):\n    return x * {int(rng.integers(2, 99))} + y - {j}\n"
                         for j in range(40))
        (root / "pkg" / f"mod{i}.py").write_text(body)
    for i in range(json_files):
        items = [{"key": WORDS_POOL[int(rng.integers(0, len(WORDS_POOL)))], "n": int(rng.integers(0, 9999))}
                 for _ in range(json_chars // 30)]
        (root / "pkg" / f"data{i}.json").write_text(json.dumps(items))
    return root


def _corpus(tmp_path, roots, *, counts=(2, 2), pin=None, wiki=None, code_source=None, out="seq/seq.json"):
    wiki_dir, sha = wiki or _wikitext_dir(tmp_path)
    return gq.main(["corpus", "--wikitext-dir", str(wiki_dir), "--code-root", *map(str, roots),
                    "--out", str(tmp_path / out)], rows_pin=pin or sha, counts=counts,
                   code_source=code_source)


def test_corpus_holds_both_python_and_json(tmp_path):
    root = _code_root(tmp_path)
    assert _corpus(tmp_path, [root]) == 0
    meta = json.loads((tmp_path / "seq" / "corpus-meta.json").read_text())
    kinds = meta["code"]["kinds"]
    assert kinds["py"]["files"] > 0 and kinds["json"]["files"] > 0
    assert kinds["py"]["tokens_scored"] > 0 and kinds["json"]["tokens_scored"] > 0
    assert kinds["py"]["tokens_scored"] + kinds["json"]["tokens_scored"] == 2 * 2048
    assert meta["wikitext"]["windows_scored"] == 2 and meta["wikitext"]["windows_available"] >= 2
    payload = ock.read_sequences(tmp_path / "seq" / "seq.json", QWEN4)
    assert list(payload["sequences"]) == ["wikitext-000", "wikitext-001", "code-00", "code-01"]
    assert all(len(v) == 2048 for v in payload["sequences"].values())
    assert meta["sequences_sha256"] == payload["sha256"]
    _scan_json(tmp_path / "seq" / "corpus-meta.json")
    assert str(tmp_path) not in (tmp_path / "seq" / "corpus-meta.json").read_text()
    # the collector is deterministic
    first = gq.collect_code_rows([root], gq.CODE_LIMIT_TOKENS, gq.CODE_SEED)
    assert first == gq.collect_code_rows([root], gq.CODE_LIMIT_TOKENS, gq.CODE_SEED)
    assert {k for k, _ in first} == {"py", "json"} and first[0][0] == "py" and first[1][0] == "json"


def test_corpus_refuses_a_wrong_pin(tmp_path, capsys):
    assert _corpus(tmp_path, [_code_root(tmp_path)], pin="0" * 64) == 2
    assert "pinned" in capsys.readouterr().err


def test_corpus_refuses_too_few_windows(tmp_path, capsys):
    assert _corpus(tmp_path, [_code_root(tmp_path)], counts=(1000, 2)) == 2
    assert "windows" in capsys.readouterr().err


def test_corpus_refuses_a_root_with_no_json(tmp_path, capsys):
    assert _corpus(tmp_path, [_code_root(tmp_path, json_files=0)]) == 2
    assert "no json file" in capsys.readouterr().err


def test_corpus_refuses_json_under_a_quarter_of_the_tokens(tmp_path, capsys):
    root = _code_root(tmp_path, json_files=1, json_chars=60)
    assert _corpus(tmp_path, [root]) == 2
    assert "share" in capsys.readouterr().err


def test_corpus_refuses_a_bad_rows_file(tmp_path, capsys):
    d, sha = _wikitext_dir(tmp_path)
    (d / "test_rows.sha256").write_text("0" * 64)
    assert _corpus(tmp_path, [_code_root(tmp_path)], wiki=(d, sha)) == 2


def test_plan_prints_the_constants_without_torch(capsys):
    assert gq.main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["constants"]["wikitext_windows"] == 145 and plan["constants"]["code_windows"] == 32
    assert plan["engine_config"] == {"pool_records": 255, "group_experts": 255, "prefill_chunk": 1024}
    assert plan["gate_own_device_mib"] == 23_644 and plan["gtt_limit_mib"] == 63_256
    assert plan["neighbor_limit_mib"] == 39_612 and plan["budget"]["peak_bytes"] == 39_723_196_416
    assert plan["guard_min_mem_available"] == (12 << 30) + 39_723_196_416
    assert plan["constants"]["wikitext_rows_sha256"] == gq.WIKITEXT_ROWS_SHA256


# --- engine ----------------------------------------------------------------------------------------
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


def _engine(tmp_path, art, seq_file, out="engine"):
    return gq.main(["engine", *_host_args(tmp_path, art), "--out", str(tmp_path / out),
                    "--sequences", str(seq_file)], spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={})


def test_engine_scores_the_tiny_twin_in_sub_blocks(tmp_path, art, monkeypatch):
    monkeypatch.setattr(gc, "GATE_SUB_BLOCK", 16)
    payload = tiny_quality_sequences(tmp_path / "seq.json")
    assert _engine(tmp_path, art, tmp_path / "seq.json") == 0
    result = json.loads((tmp_path / "engine" / "engine-quality.json").read_text())
    assert result["status"] == "ok" and result["sequences_sha256"] == payload["sha256"]
    assert result["config"] == {"pool_records": 3, "group_experts": 3, "prefill_chunk": 16}
    assert result["block_m"] == 8 and len(result["rows"]) == 3
    assert result["ledger"]["ledger_equals_loader"]
    assert result["memory"]["load"]["host_hwm_bytes"] == 100 * 1024
    # a one-shot reference through the same twin at chunk 64
    from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
    from slotstream_spark.runtime import qwen4_backend_np as bnp
    from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
    loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    try:
        ref = Qwen4Engine(bnp.TwinBackend(), loader, pool_records=3, group_experts=3,
                          prefill_chunk=64, block_m=8)
        for row, ids in zip(result["rows"], payload["sequences"].values()):
            want, _ = gc.score_rows(ref.prefill(ids)[:-1], ids[1:])
            assert row["tokens"] == len(ids) - 1 and math.isfinite(row["nll_sum"])
            assert abs(row["nll_sum"] - float(want.sum())) <= 1e-3 * abs(float(want.sum()))
            assert set(row["host"]) == {"free_bytes", "gtt_mib", "vm_rss_bytes", "device_reserved_bytes"}
    finally:
        loader.close()
    for path in (tmp_path / "engine").glob("*.json"):
        _scan_json(path)
    assert _engine(tmp_path, art, tmp_path / "seq.json") == 2        # never overwritten


def test_engine_neighbor_over_the_limit_writes_a_verdict(tmp_path, art):
    tiny_quality_sequences(tmp_path / "seq.json")
    args = _host_args(tmp_path, art)
    (tmp_path / "drm" / "card0" / "device" / "mem_info_gtt_used").write_text(str(39_613 << 20))
    rc = gq.main(["engine", *args, "--out", str(tmp_path / "engine"), "--sequences",
                  str(tmp_path / "seq.json")], spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES, environ={})
    assert rc == 75
    verdict = json.loads((tmp_path / "engine" / "verdict.json").read_text())
    assert verdict["rc"] == 75 and verdict["guard_events"][0]["stage"] == "neighbor-preflight"


# --- judge ---------------------------------------------------------------------------------------------
N_TOK = 5          # ids per synthetic sequence, so 4 scored tokens


def _synthetic(tmp_path, *, wiki_ratio=None, code_ratio=1.0, spec=SPEC):
    """A 145 + 32 window payload with engine and oracle files whose per-window ratios are given."""
    wiki_ratio = wiki_ratio or [1.0] * 145
    ids = {f"wikitext-{i:03d}": [1 + i % 7, 2, 3, 4, 5] for i in range(145)}
    ids.update({f"code-{i:02d}": [9, 8 - i % 3, 7, 6, 5] for i in range(32)})
    sha = ock.write_sequences(tmp_path / "seq.json", "quality", ids, {})
    payload = ock.read_sequences(tmp_path / "seq.json", spec)
    oracle, rows = [], []
    for k, (sid, seq) in enumerate(ids.items()):
        ratio = wiki_ratio[k] if sid.startswith("wikitext") else code_ratio
        o = np.full(len(seq) - 1, 2.0 + 0.01 * (k % 5), dtype=np.float32)
        oracle.append((o, np.zeros(len(seq) - 1, dtype=np.int32)))
        rows.append({"id": sid, "tokens": len(seq) - 1,
                     "nll_sum": float(o.astype(np.float64).sum() + (len(seq) - 1) * math.log(ratio)),
                     "host": {}})
    ock.write_score(tmp_path / "oracle", sha, oracle, {})
    (tmp_path / "engine.json").write_text(json.dumps({"status": "ok", "sequences_sha256": sha,
                                                      "rows": rows}))
    return payload


def _judge(tmp_path, out="judged"):
    return gq.main(["judge", "--sequences", str(tmp_path / "seq.json"), "--engine",
                    str(tmp_path / "engine.json"), "--oracle", str(tmp_path / "oracle"),
                    "--out", str(tmp_path / out)], spec=SPEC)


def _verdict(tmp_path, out="judged"):
    return json.loads((tmp_path / out / "verdict.json").read_text())


def test_judge_passes_when_the_sums_are_equal(tmp_path):
    _synthetic(tmp_path)
    assert _judge(tmp_path) == 0
    assert _verdict(tmp_path) == {"rc": 0, "verdict": "PASS", "first_failure": None}
    summary = json.loads((tmp_path / "judged" / "quality-summary.json").read_text())
    assert summary["wikitext"]["windows"] == 145 and summary["code"]["windows"] == 32
    assert abs(summary["wikitext"]["ratio"] - 1.0) < 1e-12 and summary["wikitext"]["target_met"]
    assert "no table rung" in summary["claim"]


def test_judge_passes_inside_the_bars(tmp_path):
    _synthetic(tmp_path, wiki_ratio=[1.019] * 145, code_ratio=1.0099)
    assert _judge(tmp_path) == 0
    summary = json.loads((tmp_path / "judged" / "quality-summary.json").read_text())
    assert not summary["wikitext"]["target_met"]


def test_judge_fails_on_the_wikitext_aggregate(tmp_path):
    _synthetic(tmp_path, wiki_ratio=[1.021] * 145)
    assert _judge(tmp_path) == 1
    assert _verdict(tmp_path)["first_failure"].startswith("wikitext_aggregate")


def test_judge_fails_on_one_window_at_1_03(tmp_path):
    ratios = [1.0] * 145
    ratios[77] = 1.03
    _synthetic(tmp_path, wiki_ratio=ratios)
    assert _judge(tmp_path) == 1
    first = _verdict(tmp_path)["first_failure"]
    assert first.startswith("wikitext_window") and "wikitext-077" in first


def test_judge_fails_on_code_at_1_011(tmp_path):
    _synthetic(tmp_path, code_ratio=1.011)
    assert _judge(tmp_path) == 1
    assert _verdict(tmp_path)["first_failure"].startswith("code_aggregate")


def test_judge_fails_on_wrong_counts(tmp_path):
    _synthetic(tmp_path)
    assert gq.main(["judge", "--sequences", str(tmp_path / "seq.json"), "--engine",
                    str(tmp_path / "engine.json"), "--oracle", str(tmp_path / "oracle"),
                    "--out", str(tmp_path / "judged")], spec=SPEC, counts=(144, 32)) == 1
    assert _verdict(tmp_path)["first_failure"].startswith("counts")


def test_judge_refuses_a_sha_mismatch(tmp_path):
    _synthetic(tmp_path)
    eng = json.loads((tmp_path / "engine.json").read_text())
    eng["sequences_sha256"] = "0" * 64
    (tmp_path / "engine.json").write_text(json.dumps(eng))
    assert _judge(tmp_path) == 2


def test_judge_refuses_a_missing_oracle(tmp_path):
    _synthetic(tmp_path)
    for p in (tmp_path / "oracle").glob("score-*"):
        (p / "rows.npz").unlink()
    assert _judge(tmp_path) == 2


# --- record ----------------------------------------------------------------------------------------
def _capture(tmp_path, wiki_ratio=None, code_ratio=1.0):
    _synthetic(tmp_path, wiki_ratio=wiki_ratio, code_ratio=code_ratio)
    rc = _judge(tmp_path)
    cap_rel = "db/sources/runs/2026/12/20261208T120000-familias-qwen4-gate-quality"
    cap = tmp_path / cap_rel
    cap.mkdir(parents=True)
    for name in ("quality-summary.json", "verdict.json"):
        (cap / name).write_text((tmp_path / "judged" / name).read_text())
    (cap / "env.json").write_text(json.dumps({"mode": "twin", "device_key": "gfx1151", "block_m": 8}))
    return rc, cap, cap_rel


def _record(cap, cap_rel, capsys, *extra):
    capsys.readouterr()
    assert gq.main(["record", "--capture", str(cap), "--cap-rel", cap_rel + "/", "--date",
                    "2026-12-08", *extra]) == 0
    return capsys.readouterr().out


def test_record_passes_db_check_with_one_verdict(tmp_path, capsys):
    rc, cap, cap_rel = _capture(tmp_path)
    assert rc == 0
    text = _record(cap, cap_rel, capsys)
    line = _record(cap, cap_rel, capsys, "--log-line")
    record = tmp_path / "db" / "records" / "measurements" / "familias-qwen4-gate-quality.md"
    record.parent.mkdir(parents=True)
    record.write_text(text)
    assert db_check.check_measurement(record, root=tmp_path) == []
    verdicts = [l for l in text.splitlines() if l.startswith("Verdict:")]
    assert len(verdicts) == 1 and verdicts[0].startswith("Verdict: PASS") and verdicts[0].endswith("nothing was timed")
    assert text.startswith("# familias-qwen4-gate-quality: perplexity of the packed engine against the bf16 oracle")
    assert re.match(r"^- 2026-12-08 ", line) and "familias-qwen4-gate-quality" in line
    assert "| wikitext | 145 |" in text and "| code | 32 |" in text
    for name, body in (("record", text), ("log line", line)):
        _scan(name, body)
    for path in (tmp_path / "judged").glob("*.json"):
        _scan_json(path)


def test_failing_record_carries_the_first_failure(tmp_path, capsys):
    rc, cap, cap_rel = _capture(tmp_path, code_ratio=1.011)
    assert rc == 1
    text = _record(cap, cap_rel, capsys)
    verdict = [l for l in text.splitlines() if l.startswith("Verdict:")]
    assert len(verdict) == 1 and verdict[0].startswith("Verdict: FAIL") and "code_aggregate" in verdict[0]

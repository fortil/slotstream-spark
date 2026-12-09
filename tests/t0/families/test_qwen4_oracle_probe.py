"""The top-2 probe of the bf16 oracle. Mac only, numpy fake logits: the record fields, the
margin and `max_abs_z`, the engine logit and its nulls, the id filters, the manifest and the
refusals (exit 2) on inconsistent inputs. The probe records and decides nothing."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from synth_qwen4_ckpt import tiny_free_prompts, tiny_tf_sequences
from synth_qwen4_model import tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import oracle_bf16_qwen4 as tool  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402

SPEC = tiny_model_spec()
V = 17


class FakeTensor:
    """Just the chain `detach().double().cpu().numpy()` the collector calls."""

    def __init__(self, arr):
        self.arr = arr

    def detach(self):
        return self

    def double(self):
        return FakeTensor(self.arr.astype(np.float64))

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def _logits(rng, n):
    z = rng.normal(size=(n, V)) * 3
    z[0, 4] = -40.0  # the largest magnitude is a negative logit
    return z


def _engine_docs(tmp_path, tf, free):
    per = tf["meta"]["per_sequence"]
    rows = [{"id": sid, "argmax_block": [(sid_i + k) % 10 for k in range(per[sid]["block"][1] - per[sid]["block"][0])]}
            for sid_i, sid in enumerate(tf["sequences"])]
    (tmp_path / "engine-tf.json").write_text(json.dumps({"status": "ok", "rows": rows}))
    return rows


def _write_gens(tmp_path, free, gens):
    for sid, toks in gens.items():
        ock.write_generation(tmp_path / "oracle", free["sha256"], (sid, free["sequences"][sid]), toks, None)


def _args(tmp_path, **kw):
    base = ["probe", "--checkpoint", str(tmp_path / "ck"), "--out", str(tmp_path / "out"), "--device", "cpu"]
    for k, v in kw.items():
        base += [f"--{k.replace('_', '-')}"] + (v if isinstance(v, list) else [str(v)])
    return base


# --- position_rows ---------------------------------------------------------------------------
def test_position_rows_fields_and_manual_values():
    z = _logits(np.random.default_rng(1), 3)
    rows = tool.position_rows(z, [5, 6, 7], [None, 3, None])
    assert [r["position"] for r in rows] == [5, 6, 7]
    for r, row in zip(rows, z):
        order = np.argsort(-row)
        assert (r["top1"], r["top2"]) == (int(order[0]), int(order[1]))
        assert r["z1"] == row[order[0]] and r["z2"] == row[order[1]]
        assert r["margin"] == row[order[0]] - row[order[1]]
        assert r["max_abs_z"] == np.abs(row).max()
        assert set(r) == {"position", "top1", "top2", "z1", "z2", "margin", "max_abs_z", "z_engine"}
    assert rows[0]["max_abs_z"] == 40.0
    assert rows[0]["z_engine"] is None and rows[2]["z_engine"] is None
    assert rows[1]["z_engine"] == z[1, 3]


# --- collector -------------------------------------------------------------------------------
def test_collector_tf_covers_t_minus_1_positions_and_engine_only_in_block(tmp_path):
    tf = tiny_tf_sequences(tmp_path / "tf.json")
    docs = _engine_docs(tmp_path, tf, None)
    args = type("A", (), {"tf": str(tmp_path / "tf.json"), "tf_ids": None,
                          "engine_tf": str(tmp_path / "engine-tf.json")})()
    inputs = {}
    jobs = tool._tf_jobs(args, SPEC, inputs)
    assert [j["id"] for j in jobs] == list(tf["sequences"]) and inputs["tf"] == tf["sha256"]
    col = tool.ProbeCollector(jobs)
    rng = np.random.default_rng(2)
    full = []
    for k, job in enumerate(jobs):
        n = len(job["ids"]) - 1
        z = _logits(rng, n)
        full.append(z)
        for s in range(0, n, 16):  # chunked like the head loop
            col(k, s, FakeTensor(z[s:s + 16]))
    for k, (sid, ids) in enumerate(tf["sequences"].items()):
        recs = col.records[k]
        assert len(recs) == len(ids) - 1
        assert [r["position"] for r in recs] == list(range(len(ids) - 1))
        b0, b1 = tf["meta"]["per_sequence"][sid]["block"]
        block = docs[k]["argmax_block"]
        for r in recs:
            p = r["position"]
            if b0 - 1 <= p < b1 - 1:
                assert r["z_engine"] == full[k][p, block[p - (b0 - 1)]]
            else:
                assert r["z_engine"] is None


def test_collector_gen_engine_logit_only_while_prefix_matches(tmp_path):
    free = tiny_free_prompts(tmp_path / "free.json")
    sid = "free-p00-high"
    prompt = free["sequences"][sid]
    oracle = [1, 2, 3, 4]
    _write_gens(tmp_path, free, {sid: oracle, "free-p00-off": [5, 6]})
    (tmp_path / "engine-gen.json").write_text(json.dumps({"rows": [
        {"id": sid, "gen_ids": [1, 2, 9, 4]}, {"id": "free-p00-off", "gen_ids": [5, 6]}]}))
    args = type("A", (), {"gen": str(tmp_path / "oracle"), "prompts": str(tmp_path / "free.json"),
                          "gen_ids": [sid], "engine_gen": str(tmp_path / "engine-gen.json")})()
    jobs = tool._gen_jobs(args, SPEC, {})
    assert len(jobs) == 1 and jobs[0]["ids"] == prompt + oracle[:-1]
    assert jobs[0]["first"] == len(prompt) - 1
    z = _logits(np.random.default_rng(3), len(jobs[0]["ids"]))
    col = tool.ProbeCollector(jobs)
    for s in range(0, z.shape[0], 5):
        col(0, s, FakeTensor(z[s:s + 5]))
    recs = col.records[0]
    assert [r["position"] for r in recs] == list(range(len(prompt) - 1, len(prompt) + 3))
    f = len(prompt) - 1
    # engine matches at j=0,1; diverges at j=2 (its logit is still defined there); null after
    assert recs[0]["z_engine"] == z[f, 1] and recs[1]["z_engine"] == z[f + 1, 2]
    assert recs[2]["z_engine"] == z[f + 2, 9]
    assert recs[3]["z_engine"] is None


# --- filters and manifest --------------------------------------------------------------------
def test_tf_ids_filter_and_manifest(tmp_path):
    tf = tiny_tf_sequences(tmp_path / "tf.json")
    _engine_docs(tmp_path, tf, None)
    args = type("A", (), {"tf": str(tmp_path / "tf.json"), "tf_ids": ["tf-p00-off"],
                          "engine_tf": str(tmp_path / "engine-tf.json")})()
    jobs = tool._tf_jobs(args, SPEC, {})
    assert [j["id"] for j in jobs] == ["tf-p00-off"]
    out = tmp_path / "o"
    out.mkdir()
    col = tool.ProbeCollector(jobs)
    z = _logits(np.random.default_rng(4), len(jobs[0]["ids"]) - 1)
    col(0, 0, FakeTensor(z))
    meta = {"offline_env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}}
    man = tool.write_probe(out, jobs, col.records, meta, {"tf": tf["sha256"]})
    assert man["count"] == 1 and man["format"] == "probe-qwen4-top2-v1"
    f = out / "probe-tf-p00-off.json"
    assert man["shas"] == [hashlib.sha256(f.read_bytes()).hexdigest()]
    doc = json.loads(f.read_text())
    assert doc["format"] == "probe-qwen4-top2-v1" and doc["sequences_sha256"] == tf["sha256"]
    assert len(doc["positions"]) == 35 and doc["meta"]["offline_env"]["HF_HUB_OFFLINE"] == "1"
    assert json.loads((out / "probe.json").read_text()) == man
    assert not (out / "probe-tf-p00-high.json").exists()


# --- refusals --------------------------------------------------------------------------------
def test_refuses_unknown_tf_id(tmp_path, capsys):
    tf = tiny_tf_sequences(tmp_path / "tf.json")
    _engine_docs(tmp_path, tf, None)
    rc = tool.main(_args(tmp_path, tf=tmp_path / "tf.json", engine_tf=tmp_path / "engine-tf.json",
                         tf_ids=["nope"]), spec=SPEC)
    assert rc == 2 and "nope" in capsys.readouterr().err


def test_refuses_short_argmax_block(tmp_path, capsys):
    tf = tiny_tf_sequences(tmp_path / "tf.json")
    rows = _engine_docs(tmp_path, tf, None)
    rows[0]["argmax_block"] = rows[0]["argmax_block"][:-1]
    (tmp_path / "engine-tf.json").write_text(json.dumps({"rows": rows}))
    rc = tool.main(_args(tmp_path, tf=tmp_path / "tf.json", engine_tf=tmp_path / "engine-tf.json"), spec=SPEC)
    assert rc == 2 and "argmax_block" in capsys.readouterr().err


def test_refuses_missing_engine_row_and_missing_inputs(tmp_path, capsys):
    tf = tiny_tf_sequences(tmp_path / "tf.json")
    rows = _engine_docs(tmp_path, tf, None)
    (tmp_path / "engine-tf.json").write_text(json.dumps({"rows": rows[:1]}))
    assert tool.main(_args(tmp_path, tf=tmp_path / "tf.json", engine_tf=tmp_path / "engine-tf.json"),
                     spec=SPEC) == 2
    assert "no engine-tf row" in capsys.readouterr().err
    assert tool.main(_args(tmp_path, tf=tmp_path / "tf.json"), spec=SPEC) == 2
    assert tool.main(_args(tmp_path), spec=SPEC) == 2


def test_refuses_unknown_gen_id(tmp_path, capsys):
    free = tiny_free_prompts(tmp_path / "free.json")
    (tmp_path / "engine-gen.json").write_text(json.dumps({"rows": []}))
    rc = tool.main(_args(tmp_path, gen=tmp_path / "oracle", prompts=tmp_path / "free.json",
                         engine_gen=tmp_path / "engine-gen.json", gen_ids=["zzz"]), spec=SPEC)
    assert rc == 2 and "zzz" in capsys.readouterr().err

"""The v2 judge of the tool-calling gate (db/records/decisions/familias-qwen4-toolcall-gate-v2.md):
every negative the rule demands, on synthetic sequences and generations, plus two end-to-end runs
of `judge --rule v2` over the real payloads. No torch."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import gate_toolcall_qwen4 as gt  # noqa: E402
import toolcall_step37 as tc  # noqa: E402
from test_qwen4_gate_toolcall import Files, _env, real  # noqa: E402,F401  (fixtures)

SHA = "s" * 64
THR_10 = gt.THR_FACTOR * gt.FROZEN_SPREAD * 10.0   # max_abs_z 10 -> 0.176


# --- teacher-forced half, synthetic -----------------------------------------------------------------
def _seq(name="ab", value="VALUE12"):
    text = f"<tool_call>\n<function={name}>\n<parameter=x>\n{value}\n</parameter>\n</function>\n</tool_call>"
    blob = text.encode()
    ids = [1, 2] + list(blob) + [3]
    b0, b1 = 2, 2 + len(blob)
    n0 = blob.index(b"<function=") + len(b"<function=")
    v0 = blob.index(b"<parameter=x>\n") + len(b"<parameter=x>\n")
    nv = list(range(b0 + n0, b0 + n0 + len(name))) + list(range(b0 + v0, b0 + v0 + len(value)))
    return ids, [b0, b1], nv


def _probe_doc(length, margins=None, gaps=None, default_margin=10.0):
    margins, gaps = margins or {}, gaps or {}
    recs = []
    for p in range(length - 1):
        m = margins.get(p, default_margin)
        recs.append({"position": p, "top1": 5, "top2": 6, "z1": 20.0, "z2": 20.0 - m, "margin": m,
                     "max_abs_z": 10.0, "z_engine": 20.0 - gaps.get(p, 5.0)})
    return {"format": gt.PROBE_FORMAT, "id": "x", "sequences_sha256": SHA, "positions": recs}


class Case:
    def __init__(self, name="ab", value="VALUE12", margins=None, gaps=None, cover=True):
        ids, block, nv = _seq(name, value)
        sid = "tf-p00-off"
        self.sid, self.ids, self.block, self.nv = sid, ids, block, nv
        self.payload = {"sha256": SHA, "sequences": {sid: ids},
                        "meta": {"per_sequence": {sid: {"block": block, "name_value_positions": nv}}}}
        self.oracle = {sid: (None, [(t * 7) % 251 for t in ids[1:]])}
        b0, b1 = block
        self.eng = {sid: {"argmax_block": list(self.oracle[sid][1][b0 - 1:b1 - 1])}}
        doc = _probe_doc(len(ids), margins, gaps)
        doc["id"] = sid
        self.probe = gt.Probe({sid: {"doc": doc}} if cover else {})

    def diverge(self, position):
        b0 = self.block[0]
        self.eng[self.sid]["argmax_block"][position - b0] += 1
        return self

    def run(self, effort="off"):
        return gt._tf_half_v2(effort, self.payload, self.eng, self.oracle, self.probe, lambda t: bytes([t]))


def _first_nv(case, kind):
    names = set(gt.name_positions(case.ids, case.block, lambda t: bytes([t])))
    return next(q for q in case.nv if (q in names) == (kind == "name"))


def test_clean_sequence_passes():
    res, failures = Case().run()
    assert failures == [] and res["agreement"] == 1.0 and res["pins"] == []   # no divergence, no pin


def test_nondecisive_divergence_inside_the_band_passes():
    c = Case()
    q = _first_nv(c, "value")
    c = Case(margins={q - 1: 0.05}, gaps={q - 1: 0.04}).diverge(q)
    res, failures = c.run()
    assert failures == []
    d = res["divergence_positions"][0]
    assert d["decisive"] is False and d["in_band"] is True and d["threshold"] == pytest.approx(THR_10)


def test_decisive_divergence_fails():
    q = _first_nv(Case(), "value")
    _, failures = Case().diverge(q).run()
    assert any(f.startswith("tf_decisive:off") for f in failures)


def test_gap_over_threshold_fails():
    q = _first_nv(Case(), "value")
    _, failures = Case(margins={q - 1: 0.05}, gaps={q - 1: THR_10 + 0.05}).diverge(q).run()
    assert [f.split(":")[0] for f in failures] == ["tf_band"]


def test_name_divergence_fails_even_when_nondecisive_and_in_band():
    q = _first_nv(Case(), "name")
    _, failures = Case(margins={q - 1: 0.05}, gaps={q - 1: 0.01}).diverge(q).run()
    assert [f.split(":")[0] for f in failures] == ["tf_name_divergence"]


def test_pin_shrinkage_fails_as_a_rule():
    case = Case()
    q = _first_nv(case, "value")                          # one in-band divergence puts the sequence under the pin
    others = [p for p in case.nv if p != q]
    weak = {p - 1: 0.05 for p in [q] + others[:2]}        # three nv positions lose decisiveness
    _, failures = Case(margins=weak, gaps={q - 1: 0.01}).diverge(q).run()
    assert [f.split(":")[0] for f in failures] == ["tf_pin"]
    weak = {p - 1: 0.05 for p in [q] + others[:1]}        # two is within the pin
    _, failures = Case(margins=weak, gaps={q - 1: 0.01}).diverge(q).run()
    assert failures == []


def test_sequence_without_divergence_absent_from_the_probe_passes_without_refuse():
    res, failures = Case(cover=False).run()               # clause c: nothing for the pin to protect
    assert failures == [] and res["agreement"] == 1.0 and res["pins"] == []
    c = Case()
    c.probe._files[c.sid]["doc"]["sequences_sha256"] = "o" * 64   # no divergence: no probe reading at all
    assert c.run()[1] == []


def test_probe_missing_a_divergent_position_refuses():
    c = Case()
    q = _first_nv(c, "value")
    doc = c.probe._files[c.sid]["doc"]
    doc["positions"] = [r for r in doc["positions"] if r["position"] != q - 1]
    c.diverge(q)
    with pytest.raises(gt.Refused):
        c.run()


def test_probe_that_does_not_cover_a_divergent_sequence_refuses():
    c = Case(cover=False)
    c.diverge(_first_nv(c, "value"))
    with pytest.raises(gt.Refused):
        c.run()


def test_probe_of_other_sequences_refuses():
    c = Case()
    c.probe._files[c.sid]["doc"]["sequences_sha256"] = "o" * 64
    c.diverge(_first_nv(c, "value"))
    with pytest.raises(gt.Refused):
        c.run()


def test_agreement_under_the_bar_fails():
    c = Case()
    arr = c.eng[c.sid]["argmax_block"]
    for k in range(0, len(arr), 8):                      # format noise outside name and value
        if c.block[0] + k not in c.nv:
            arr[k] += 1
    _, failures = c.run()
    assert [f.split(":")[0] for f in failures] == ["tf_agreement"]


# --- free-run half, synthetic -----------------------------------------------------------------------
class Tok:
    def decode(self, ids):
        return "".join(chr(t) for t in ids)


def _text(index, **over):
    name, _user, params = tc.TOOL_DOMAINS[index]
    pairs = [(k, over.get(k, v)) for k, v in params]
    return "<tool_call>\n" + gt._body_text(name, pairs) + "</tool_call>"


def _ids(text):
    return [ord(c) for c in text]


class Free:
    def __init__(self):
        self.payload = {"meta": {"think_close_id": 0},
                        "sequences": {f"free-p{i:02d}-off": [9, 9, 9] for i in range(len(tc.TOOL_DOMAINS))}}
        self.eng = {s: {"gen_ids": _ids(_text(int(s[6:8]))), "stopped_on": 1} for s in self.payload["sequences"]}
        self.ref = {s: {"gen_ids": _ids(_text(int(s[6:8])))} for s in self.payload["sequences"]}
        self.probe = None

    def set(self, index, eng=None, ref=None):
        sid = f"free-p{index:02d}-off"
        if eng is not None:
            self.eng[sid]["gen_ids"] = _ids(eng)
        if ref is not None:
            self.ref[sid]["gen_ids"] = _ids(ref)
        return self

    def with_probe(self, index, margin, gap=0.01):
        sid = f"free-p{index:02d}-off"
        e, r = self.eng[sid]["gen_ids"], self.ref[sid]["gen_ids"]
        j = next(n for n, (a, b) in enumerate(zip(e, r)) if a != b)
        pos = len(self.payload["sequences"][sid]) - 1 + j
        doc = {"format": gt.PROBE_FORMAT, "id": sid, "sequences_sha256": SHA,
               "positions": [{"position": pos, "top1": 1, "top2": 2, "z1": 20.0, "z2": 20.0 - margin,
                              "margin": margin, "max_abs_z": 10.0, "z_engine": 20.0 - gap}]}
        self.probe = gt.Probe({sid: {"doc": doc}})
        return self

    def run(self):
        return gt._free_half_v2("off", self.payload, self.eng, self.ref, Tok(), self.probe)

    def row(self, index):
        return self.run()[1][index]


P19 = 19


def test_identical_free_run_passes_by_identity():
    res, rows = Free().run()
    assert res["gate_pass"] and res["passed"] == 21 and all(r["v2"]["channel"] == "identity" for r in rows)


def test_p19_oracle_degeneration_passes_by_the_authority_channel():
    f = Free().set(P19, ref=_text(P19, filters=""))
    res, rows = f.run()
    assert res["gate_pass"] and rows[P19]["v2"]["channel"] == "authority" and rows[P19]["ok"]


def test_engine_empty_against_oracle_value_fails_unconditionally():
    r = Free().set(P19, eng=_text(P19, filters="")).row(P19)
    assert not r["ok"] and r["v2"]["channel"] is None
    assert r["v2"]["reason"] == "engine_empty_against_oracle_value"


def test_engine_empty_beside_an_authority_key_still_fails():
    r = Free().set(P19, eng=_text(P19, table=""), ref=_text(P19, filters="")).row(P19)
    assert not r["ok"]


def test_non_string_key_cannot_use_the_channel():
    r = Free().set(P19, ref=_text(P19, limit="")).row(P19)
    assert not r["ok"] and r["v2"]["reason"] == "non_string_key"


def test_missing_block_and_no_call_cannot_use_the_channel():
    assert Free().set(P19, ref="nothing to call").row(P19)["v2"]["reason"] == "missing_block"
    assert Free().set(P19, eng="no", ref="neither").row(P19)["v2"]["reason"] == "missing_block"


def test_function_name_change_cannot_use_the_channel():
    ref = _text(P19, filters="").replace("query_database", "other_tool")
    r = Free().set(P19, ref=ref).row(P19)
    assert not r["ok"] and r["v2"]["reason"] == "name"


def test_missing_and_extra_keys_cannot_use_the_channel():
    no_filters = _text(P19).replace("<parameter=filters>\nORDER BY total_amount DESC\n</parameter>\n", "")
    assert Free().set(P19, eng=no_filters, ref=_text(P19, filters="")).row(P19)["v2"]["reason"] == "missing_or_extra"
    assert Free().set(P19, ref=no_filters).row(P19)["v2"]["reason"] == "missing_or_extra"


def test_joint_fixture_divergence_without_oracle_empty_cannot_use_the_channel():
    f = Free().set(20, eng=_text(20, filters="a > 1"), ref=_text(20, filters="b > 2"))
    r = f.row(20)
    assert not r["ok"] and r["v2"]["reason"] == "oracle_value_not_empty"


def test_oracle_empty_but_engine_off_the_fixture_cannot_use_the_channel():
    r = Free().set(P19, eng=_text(P19, filters="ORDER BY x"), ref=_text(P19, filters="")).row(P19)
    assert not r["ok"] and r["v2"]["reason"] == "engine_block_fails_fixture"


def test_cause_precision_on_a_decisive_fork():
    f = Free().set(20, eng=_text(20, filters="a > 1"), ref=_text(20, filters="b > 2")).with_probe(20, margin=5.0)
    assert f.row(20)["v2"]["cause"] == "precision"


def test_cause_precision_on_an_out_of_band_gap():
    f = Free().set(20, eng=_text(20, filters="a > 1"), ref=_text(20, filters="b > 2"))
    assert f.with_probe(20, margin=0.05, gap=THR_10 + 0.1).row(20)["v2"]["cause"] == "precision"


def test_cause_undecidable_reformulation_on_a_nondecisive_joint_fork():
    f = Free().set(20, eng=_text(20, filters="a > 1"), ref=_text(20, filters="b > 2")).with_probe(20, margin=0.05)
    r = f.row(20)
    assert r["v2"]["cause"] == "undecidable-reformulation" and not r["ok"]


def test_cause_structural_without_probe_or_joint_divergence():
    f = Free().set(20, eng=_text(20, filters="a > 1"), ref=_text(20, filters="b > 2"))
    assert f.row(20)["v2"]["cause"] == "structural"
    g = Free().set(P19, ref="nothing to call")
    assert g.row(P19)["v2"]["cause"] == "structural"


# --- end to end over the real payloads --------------------------------------------------------------
def _write_probe(files, directory, margin=10.0, skip=()):
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for sid, ids in files.tf["sequences"].items():
        if sid in skip:
            continue
        doc = {"format": gt.PROBE_FORMAT, "id": sid, "kind": "tf", "sequences_sha256": files.tf["sha256"],
               "positions": [{"position": p, "top1": 1, "top2": 2, "z1": 20.0, "z2": 20.0 - margin,
                              "margin": margin, "max_abs_z": 10.0, "z_engine": 15.0}
                             for p in range(len(ids) - 1)]}
        path = directory / f"probe-{sid}.json"
        path.write_text(json.dumps(doc))
        entries.append({"id": sid, "kind": "tf", "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (directory / "probe.json").write_text(json.dumps({"format": gt.PROBE_FORMAT, "count": len(entries),
                                                       "files": entries}))


def _judge_v2(files, probe, out="judged-v2"):
    files.write()
    t, d = files.tmp, files.real["dir"]
    return gt.main(["judge", "--rule", "v2", "--probe", str(probe), "--tf", str(d / "tf.json"),
                    "--free", str(d / "free.json"), "--engine-tf", str(t / "engine-tf.json"),
                    "--engine-free", str(t / "engine-free.json"), "--oracle-score", str(t / "score"),
                    "--oracle-gen", str(t / "gen"), "--out", str(t / out)])


def test_judge_v2_passes_on_identical_captures(tmp_path, real):
    f = Files(tmp_path, real)
    _write_probe(f, tmp_path / "probe")
    assert _judge_v2(f, tmp_path / "probe") == 0
    verdict = json.loads((tmp_path / "judged-v2" / "verdict.json").read_text())
    assert verdict == {"rc": 0, "verdict": "PASS", "first_failure": None}
    summary = json.loads((tmp_path / "judged-v2" / "toolcall-summary-v2.json").read_text())
    assert summary["rule"] == "v2" and len(summary["rows"]) == 42 and all(r["v2"]["channel"] == "identity" for r in summary["rows"])
    assert _judge_v2(f, tmp_path / "probe") == 2          # a v2 result is never written over


def test_judge_v2_refuses_when_the_probe_lacks_a_sequence(tmp_path, real):
    f = Files(tmp_path, real)
    sid = "tf-p00-high"
    b0 = f.tf["meta"]["per_sequence"][sid]["block"][0]
    q = f.tf["meta"]["per_sequence"][sid]["name_value_positions"][0]
    f.eng_tf[sid][q - b0] += 1                            # a name/value divergence, and no probe for it
    _write_probe(f, tmp_path / "probe", skip=(sid,))
    assert _judge_v2(f, tmp_path / "probe") == 2
    assert not (tmp_path / "judged-v2" / "verdict.json").exists()


def test_judge_v2_sequence_without_divergence_may_be_absent_from_the_probe(tmp_path, real):
    f = Files(tmp_path, real)
    _write_probe(f, tmp_path / "probe", skip=("tf-p00-high",))
    assert _judge_v2(f, tmp_path / "probe") == 0


def test_judge_v2_needs_a_probe(tmp_path, real):
    f = Files(tmp_path, real)
    f.write()
    d, t = real["dir"], tmp_path
    rc = gt.main(["judge", "--rule", "v2", "--tf", str(d / "tf.json"), "--free", str(d / "free.json"),
                  "--engine-tf", str(t / "engine-tf.json"), "--engine-free", str(t / "engine-free.json"),
                  "--oracle-score", str(t / "score"), "--oracle-gen", str(t / "gen"), "--out", str(t / "o")])
    assert rc == 2

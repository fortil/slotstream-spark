"""The ablation tool of the two decisive tool-calling divergences: row records, the in-memory
re-quantization twin, target building and alignment, the prefill and decode drivers, the numpy
reference subcommand on the tiny artifact, the judge, and the proof that the optional
`weights_bf16` switch of the torch backend changes nothing when it is off. No torch."""
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from synth_qwen4_ckpt import tiny_free_prompts, tiny_tf_sequences
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import ablation_toolcall_qwen4 as ab  # noqa: E402
import gate_toolcall_qwen4 as gt  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30
BACKEND = ROOT / "slotstream_spark" / "runtime" / "qwen4_backend_torch.py"
CAPTURE = ROOT / "db" / "sources" / "runs" / "2026" / "12" / "20261208T205513-familias-qwen4-gate-toolcall"
TINY_SPECS = {"tf-p00-off": {"row": 20, "tf": "tf-p00-off", "free": "free-p00-off"},
              "free-p00-off": {"row": 10, "tf": "tf-p00-off", "free": "free-p00-off"}}


@pytest.fixture(scope="module", autouse=True)
def _env():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    mp.setattr(ab, "TARGET_SPECS", TINY_SPECS)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


# --- row_record ----------------------------------------------------------------------------------
def test_row_record_fields_and_ties_to_the_lower_id():
    z = np.array([1.0, 5.0, 5.0, -9.5, 4.0])
    rec = ab.row_record(7, z, {"engine_tf": 3, "engine_free": 4})
    assert rec["position"] == 7 and rec["top1"] == rec["argmax"] == 1 and rec["top2"] == 2
    assert rec["z1"] == 5.0 and rec["z2"] == 5.0 and rec["margin"] == 0.0 and rec["max_abs_z"] == 9.5
    assert rec["path_logits"] == {"engine_free": {"token": 4, "logit": 4.0},
                                  "engine_tf": {"token": 3, "logit": -9.5}}


def test_row_record_without_paths_has_no_path_key_and_casts_float32():
    rec = ab.row_record(0, np.array([0.5, 2.25], dtype=np.float32))
    assert "path_logits" not in rec and rec["margin"] == 1.75 and rec["top2"] == 0


# --- the re-quantization twin --------------------------------------------------------------------
def test_requant_constant_group_is_exact():
    v = np.full((2, 128), 0.37)
    assert np.array_equal(ab.requant_groups(v), v)


def test_requant_error_is_within_half_a_step_and_shrinks_with_bits():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(4, 256))
    out8, out6 = ab.requant_groups(v, bits=8), ab.requant_groups(v, bits=6)
    g = v.reshape(4, 4, 64)
    step8 = (g.max(-1) - g.min(-1)) / 255
    assert np.all(np.abs((out8 - v).reshape(4, 4, 64)).max(-1) <= step8 / 2 + 1e-12)
    assert np.abs(out8 - v).max() < np.abs(out6 - v).max()
    assert out8.shape == v.shape


def test_requant_has_at_most_256_levels_per_group_and_refuses_bad_k():
    v = np.random.default_rng(2).normal(size=(1, 64))
    assert len(np.unique(ab.requant_groups(v))) <= 256
    with pytest.raises(ValueError):
        ab.requant_groups(np.zeros((1, 63)))


def test_requant_of_a_six_bit_record_keeps_the_codes_inside_the_new_grid():
    from slotstream_spark.model.families import qwen4_ref_ops as ops
    rng = np.random.default_rng(3)
    q = rng.integers(0, 64, size=(2, 128)).astype(np.uint8)
    s = rng.integers(0x3c00, 0x3d00, size=(2, 2)).astype(np.uint16)
    b = rng.integers(0xbc00, 0xbd00, size=(2, 2)).astype(np.uint16)
    vals = ops.affine_values(q, s, b, 64)
    out = ab.requant_groups(vals, group=64, bits=8)
    assert np.abs(out - vals).max() <= (vals.max() - vals.min()) / 255 / 2 + 1e-9


# --- targets ------------------------------------------------------------------------------------
def _payloads(tmp_path, art=None):
    tf = tiny_tf_sequences(tmp_path / "tf.json", SPEC)
    free = tiny_free_prompts(tmp_path / "free.json", SPEC)
    n_blk = tf["meta"]["per_sequence"]["tf-p00-off"]["block"]
    b0, b1 = n_blk
    eng_tf = {"tf-p00-off": {"id": "tf-p00-off", "argmax_block": list(range(1, b1 - b0 + 1))}}
    eng_free = {"free-p00-off": {"id": "free-p00-off", "gen_ids": [11, 12, 13, 14]}}
    return tf, free, eng_tf, eng_free


def test_build_targets_shapes_rows_and_paths(tmp_path):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    t = ab.build_targets(tf, free, eng_tf, eng_free, TINY_SPECS)
    a, b = t["tf-p00-off"], t["free-p00-off"]
    assert a["ids"] == tf["sequences"]["tf-p00-off"] and a["row"] == 20
    assert a["prefill_len"] == 18 and a["rec_start"] == 17          # the tf ids do not start with the free prompt
    assert b["ids"] == free["sequences"]["free-p00-off"] + [11, 12, 13, 14]
    assert b["prefill_len"] == 9 and b["rec_start"] == 8
    # engine-tf tokens: row r holds argmax_block[r - (b0 - 1)], valid over the whole tf sequence for the tf target
    assert a["paths"]["engine_tf"][20] == 1 + 20 - 17 and ab.path_tokens(a, 20)["engine_tf"] == 4
    # engine-free tokens of the free target: row prompt_len - 1 + j holds gen[j]
    assert b["paths"]["engine_free"] == {8: 11, 9: 12, 10: 13, 11: 14}
    assert ab.path_tokens(b, 10) == {"engine_free": 13}


def test_build_targets_path_requires_the_same_context(tmp_path):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    t = ab.build_targets(tf, free, eng_tf, eng_free, TINY_SPECS)
    # the free target shares no prefix with the tf sequence: no engine-tf token is claimed for it
    assert t["free-p00-off"]["paths"]["engine_tf"] == {}
    # a free prompt that is a prefix of the tf ids lets the tf path speak up to the common prefix
    ids = tf["sequences"]["tf-p00-off"]
    free2 = dict(free, sequences={"free-p00-off": ids[:18]})
    t2 = ab.build_targets(tf, free2, eng_tf, {"free-p00-off": {"id": "free-p00-off", "gen_ids": [int(ids[18]), 1]}},
                          {"tf-p00-off": TINY_SPECS["tf-p00-off"]})
    assert t2["tf-p00-off"]["prefill_len"] == 18
    assert set(t2["tf-p00-off"]["paths"]["engine_free"]) == {17, 18}


@pytest.mark.parametrize("row", [3, 35, 40])
def test_build_targets_refuses_a_row_outside_the_scored_range(tmp_path, row):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    with pytest.raises(ab.Refused, match="outside the scored rows"):
        ab.build_targets(tf, free, eng_tf, eng_free, {"tf-p00-off": dict(TINY_SPECS["tf-p00-off"], row=row)})


def test_build_targets_refuses_missing_inputs_and_bad_ids(tmp_path):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    with pytest.raises(ab.Refused, match="payloads lack"):
        ab.build_targets(tf, free, eng_tf, eng_free, {"tf-p99-off": {"row": 20, "tf": "tf-p99-off", "free": "free-p00-off"}})
    with pytest.raises(ab.Refused, match="captures lack"):
        ab.build_targets(tf, free, {}, eng_free, TINY_SPECS)
    with pytest.raises(ab.Refused, match="starts with tf- or free-"):
        ab.build_targets(tf, free, eng_tf, eng_free, {"x": TINY_SPECS["tf-p00-off"]})


def test_build_targets_refuses_a_row_no_path_emitted(tmp_path):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    empty_tf = {"tf-p00-off": {"id": "tf-p00-off", "argmax_block": []}}
    with pytest.raises(ab.Refused, match="no engine path"):
        ab.build_targets(tf, free, empty_tf, eng_free, {"tf-p00-off": TINY_SPECS["tf-p00-off"]})


# --- the drivers on a fake engine ----------------------------------------------------------------
class FakeEngine:
    """Logits of a row are a fixed function of the context ids up to it, so prefill and decode agree."""
    prefill_chunk = 1024

    def __init__(self, vocab=11):
        self.vocab, self.ctx, self.calls = vocab, [], []

    def reset(self):
        self.ctx = []
        self.calls.append("reset")

    def _row(self):
        rng = np.random.default_rng(sum((i + 1) * t for i, t in enumerate(self.ctx)))
        return rng.normal(size=self.vocab).astype(np.float32)

    def forward(self, ids):
        rows = []
        for t in ids:
            self.ctx.append(int(t))
            rows.append(self._row())
        self.calls.append(("forward", len(ids)))
        return np.stack(rows)

    def decode_step(self, token):
        self.calls.append(("decode", int(token)))
        return self.forward([token])[0]


def _target(n=30, prefill=20, row=24):
    ids = [int(t) for t in np.random.default_rng(0).integers(0, 11, n)]
    return {"id": "x", "ids": ids, "row": row, "prefill_len": prefill, "rec_start": prefill - 1,
            "paths": {"engine_tf": {row: 3}, "engine_free": {}}}


def test_prefill_and_decode_emit_the_same_rows_with_the_expected_calls():
    t = _target()
    docs = {}
    for mode in ("prefill", "decode"):
        eng = FakeEngine()
        docs[mode] = ab.run_variant(eng, {"x": t}, mode, sub=8)["x"]
        if mode == "prefill":
            assert [c for c in eng.calls if c != "reset"] == [("forward", 8), ("forward", 8), ("forward", 8), ("forward", 6)]
        else:
            assert [c for c in eng.calls if c != "reset"][:3] == [("forward", 8), ("forward", 8), ("forward", 4)]
            assert [c for c in eng.calls if isinstance(c, tuple) and c[0] == "decode"] == \
                [("decode", t["ids"][p]) for p in range(20, 29)]
    for mode in ("prefill", "decode"):
        d = docs[mode]
        assert [r["position"] for r in d["rows"]] == list(range(19, 29))
        assert d["decisive_row"] == 24 and d["length"] == 30 and d["prefill_len"] == 20
    assert docs["prefill"]["rows"] == docs["decode"]["rows"]
    assert docs["prefill"]["sha256_ids"] == hashlib.sha256(json.dumps(t["ids"]).encode()).hexdigest()
    rec24 = next(r for r in docs["decode"]["rows"] if r["position"] == 24)
    assert rec24["path_logits"]["engine_tf"]["token"] == 3
    assert docs["decode"]["path_tokens_at_decisive_row"] == {"engine_tf": 3}


def test_run_variant_calls_release_and_checkpoint_per_target():
    seen = []
    t = _target()
    ab.run_variant(FakeEngine(), {"x": t, "y": dict(t, id="y")}, "prefill", sub=64,
                   release=lambda: seen.append("r"), checkpoint=seen.append)
    assert seen == ["r", "x", "r", "y"]


# --- ref on the tiny artifact ---------------------------------------------------------------------
def _host_args(tmp_path, art, extra=()):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {64 * GIB // 1024} kB\n")
    dev = tmp_path / "drm" / "card0" / "device"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "mem_info_gtt_used").write_text(str(1000 << 20))
    oom = tmp_path / "oom"
    oom.write_text("0")
    return ["--artifact", art["dir"], "--meminfo", str(meminfo), "--drm-root", str(tmp_path / "drm"),
            "--oom-path", str(oom), "--allow-buffered", *extra]


def _input_files(tmp_path):
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    (tmp_path / "engine-tf.json").write_text(json.dumps({"status": "ok", "rows": list(eng_tf.values())}))
    (tmp_path / "engine-free.json").write_text(json.dumps({"status": "ok", "rows": list(eng_free.values())}))
    return ["--tf", str(tmp_path / "tf.json"), "--free", str(tmp_path / "free.json"),
            "--engine-tf", str(tmp_path / "engine-tf.json"), "--engine-free", str(tmp_path / "engine-free.json")]


def test_ref_scores_both_targets_and_never_overwrites(art, tmp_path):
    out = tmp_path / "ref"
    argv = ["ref", *_input_files(tmp_path), *_host_args(tmp_path, art), "--out", str(out)]
    assert ab.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    doc = json.loads((out / "ref-fp64.json").read_text())
    assert doc["format"] == ab.FORMAT and doc["variant"] == "ref-fp64" and doc["kind"] == "ref" and doc["status"] == "ok"
    t = doc["targets"]
    assert [r["position"] for r in t["tf-p00-off"]["rows"]] == list(range(17, 35))
    assert [r["position"] for r in t["free-p00-off"]["rows"]] == list(range(8, 12))
    rec = next(r for r in t["free-p00-off"]["rows"] if r["position"] == 10)
    assert rec["path_logits"]["engine_free"]["token"] == 13 and rec["margin"] >= 0
    assert doc["guard"]["all_ok"]
    assert ab.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 2


def test_ref_rows_equal_a_plain_reference_forward(art, tmp_path):
    from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
    out = tmp_path / "ref"
    assert ab.main(["ref", *_input_files(tmp_path), *_host_args(tmp_path, art), "--out", str(out)],
                   spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    doc = json.loads((out / "ref-fp64.json").read_text())
    ids = tiny_tf_sequences(tmp_path / "tf2.json", SPEC)["sequences"]["tf-p00-off"]
    with Qwen4RefEngine.open(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True) as eng:
        logits = eng.prefill(ids)
    for r in doc["targets"]["tf-p00-off"]["rows"]:
        assert r["top1"] == int(np.argmax(logits[r["position"]]))
        assert r["z1"] == pytest.approx(float(logits[r["position"]].max()), abs=1e-9)


def test_ref_refuses_a_guard_floor_and_a_missing_input(art, tmp_path):
    args = _host_args(tmp_path, art)
    (tmp_path / "meminfo").write_text("MemTotal: 1 kB\nMemAvailable: 1024 kB\n")
    out = tmp_path / "ref"
    assert ab.main(["ref", *_input_files(tmp_path), *args, "--out", str(out)],
                   spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == gc.RC_GUARD
    assert json.loads((out / "verdict.json").read_text())["verdict"] == "GUARD_REFUSED"
    missing = ["ref", "--tf", str(tmp_path / "nope.json"), "--free", str(tmp_path / "free.json"),
               "--engine-tf", str(tmp_path / "engine-tf.json"), "--engine-free", str(tmp_path / "engine-free.json"),
               *args, "--out", str(tmp_path / "ref2")]
    assert ab.main(missing, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 2


@pytest.mark.parametrize("sub", ["gpu", "quant8"])
def test_gpu_subcommands_refuse_without_torch(art, tmp_path, sub):
    argv = [sub, *_input_files(tmp_path), *_host_args(tmp_path, art), "--backend", "torch", "--out", str(tmp_path / sub)]
    assert ab.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 2
    assert not (tmp_path / sub / "gpu-prefill.json").exists()


def test_gpu_subcommand_refuses_the_twin_backend(art, tmp_path):
    argv = ["gpu", *_input_files(tmp_path), *_host_args(tmp_path, art), "--backend", "twin", "--out", str(tmp_path / "g")]
    assert ab.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 2


# --- the twin backend rehearses the drivers on a real engine ---------------------------------------
def test_prefill_and_decode_agree_on_the_twin_engine(art, tmp_path):
    from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
    from slotstream_spark.runtime import qwen4_backend_np as bnp
    from slotstream_spark.runtime.qwen4_engine import Qwen4Engine
    tf, free, eng_tf, eng_free = _payloads(tmp_path)
    targets = ab.build_targets(tf, free, eng_tf, eng_free, TINY_SPECS)
    loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    try:
        engine = Qwen4Engine(bnp.TwinBackend(), loader, pool_records=3, group_experts=3, prefill_chunk=64, block_m=8)
        pre = ab.run_variant(engine, targets, "prefill", sub=32)
        dec = ab.run_variant(engine, targets, "decode", sub=32)
    finally:
        loader.close()
    for sid in targets:
        a, b = pre[sid]["rows"], dec[sid]["rows"]
        assert [r["position"] for r in a] == [r["position"] for r in b]
        # the same numerics down to float32 summation order: the margin moves far less than 1
        assert max(abs(x["z1"] - y["z1"]) for x, y in zip(a, b)) < 0.5


# --- judge ----------------------------------------------------------------------------------------
def _variant(variant, rows_by_target, kind="gpu"):
    return {"format": ab.FORMAT, "kind": kind, "variant": variant, "status": "ok", "targets": {
        sid: {"id": sid, "length": length, "decisive_row": dec, "rows": rows} for sid, (length, dec, rows) in rows_by_target.items()}}


def _probe(sid="tf-p07-off", length=30, decisive=24, top1=5, margin=0.5):
    recs = [{"position": p, "top1": top1, "top2": 6, "z1": 9.0, "z2": 9.0 - margin, "margin": margin,
             "max_abs_z": 10.0, "z_engine": None} for p in range(length - 1)]
    return gt.Probe({sid: {"doc": {"format": gt.PROBE_FORMAT, "id": sid, "length": length, "positions": recs}}})


def _rows(top1_at_decisive, length=30, decisive=24, margin=0.25):
    return [{"position": p, "top1": top1_at_decisive if p == decisive else 5, "top2": 6, "z1": 3.0,
             "z2": 3.0 - margin, "margin": margin, "max_abs_z": 4.0} for p in range(20, length - 1)]


def test_comparison_table_has_threshold_margins_and_argmax_equality():
    probe = _probe()
    docs = [_variant("gpu-decode", {"tf-p07-off": (30, 24, _rows(5))}),
            _variant("ref-fp64", {"tf-p07-off": (30, 24, _rows(6, margin=0.75))}, kind="ref"),
            _variant("gpu-prefill", {"tf-p07-off": (30, 24, _rows(6))})]
    cmp_ = ab.build_comparison(probe, docs)
    e = cmp_["targets"]["tf-p07-off"]
    assert list(e["variants"]) == ["ref-fp64", "gpu-prefill", "gpu-decode"]          # canonical order
    assert e["oracle_bf16"]["margin"] == 0.5 and e["oracle_bf16"]["threshold"] == pytest.approx(2.0 * 0.0088 * 10.0)
    assert e["oracle_bf16"]["top1"] == 5
    assert e["variants"]["gpu-decode"]["argmax_equals_oracle"] is True
    assert e["variants"]["gpu-prefill"]["argmax_equals_oracle"] is False
    assert e["variants"]["ref-fp64"]["margin"] == 0.75
    assert e["variants"]["gpu-prefill"]["rows_compared"] == 9 and e["variants"]["gpu-prefill"]["rows_argmax_equal"] == 8
    assert "verdict" not in json.dumps(cmp_).lower().replace("no verdict", "")
    assert "shared_rows_limit" not in e["variants"]["gpu-decode"]        # equal lengths share the whole run
    table = ab.render_table(cmp_)
    assert "| gpu-decode | 5 | 6 | 0.2500 | yes | 9 of 9 |" in table and "no verdict" in table


@pytest.mark.parametrize("what", ["length", "row", "duplicate", "uncovered", "no_row"])
def test_comparison_refuses_inconsistent_inputs(what):
    probe = _probe()
    doc = _variant("gpu-decode", {"tf-p07-off": (30, 24, _rows(5))})
    if what == "length":
        doc["targets"]["tf-p07-off"]["length"] = 31
    elif what == "row":
        doc["targets"]["tf-p07-off"]["decisive_row"] = 23
    elif what == "uncovered":
        doc = _variant("gpu-decode", {"free-p20-off": (30, 24, _rows(5))})
    elif what == "no_row":
        doc["targets"]["tf-p07-off"]["rows"] = _rows(5)[:2]
    docs = [doc, doc] if what == "duplicate" else [doc]
    if what == "row":
        # a decisive row the probe holds but another variant disagrees with is a length/row mismatch only when scored alone
        docs = [doc, _variant("ref-fp64", {"tf-p07-off": (30, 24, _rows(5))})]
    with pytest.raises(ab.Refused):
        ab.build_comparison(probe, docs)


def _free_probe(length=12):
    """A probe over free-p20-off whose top1 at row p is 100 + p, so the shared run is controlled per row."""
    recs = [{"position": p, "top1": 100 + p, "top2": 6, "z1": 9.0, "z2": 8.5, "margin": 0.5,
             "max_abs_z": 10.0} for p in range(length - 1)]
    return gt.Probe({"free-p20-off": {"doc": {"format": gt.PROBE_FORMAT, "id": "free-p20-off",
                                              "length": length, "positions": recs}}})


def _free_variant(length=14, decisive=6, prefill=5, fed=None, top1_at=None, variant="gpu-decode"):
    """A free target longer than the probe: rows prefill - 1 .. length - 2, each holding the engine-free
    token the variant fed next. `fed` maps a row to that token; `top1_at` overrides the variant top1."""
    fed = fed or {}
    rows = [{"position": p, "top1": (top1_at or {}).get(p, 100 + p), "top2": 6, "z1": 3.0, "z2": 2.75,
             "margin": 0.25, "max_abs_z": 4.0,
             "path_logits": {"engine_free": {"token": fed.get(p, 100 + p), "logit": 1.0}}}
            for p in range(prefill - 1, length - 1)]
    doc = _variant(variant, {"free-p20-off": (length, decisive, rows)})
    doc["targets"]["free-p20-off"]["prefill_len"] = prefill
    return doc


def test_comparison_counts_a_free_target_only_within_the_shared_run():
    probe = _free_probe()
    # prefill 5: rows 4..7 feed the oracle tokens (100 + p), so rows 4..8 share the probe context and
    # row 8 is the first divergence (999 != 108): the limit is 8
    doc = _free_variant(fed={4: 104, 5: 105, 6: 106, 7: 107, 8: 999}, top1_at={5: 7})
    cmp_ = ab.build_comparison(probe, [doc])
    v = cmp_["targets"]["free-p20-off"]["variants"]["gpu-decode"]
    assert v["shared_rows_limit"] == 8 and v["probe_length"] == 12 and v["variant_length"] == 14
    assert v["rows_beyond_shared"] == 4                      # rows 9..12 sit past the shared context
    assert v["rows_compared"] == 5 and v["rows_argmax_equal"] == 4   # rows 4..8 only, row 5 disagrees
    assert v["argmax_equals_oracle"] is True                 # row 6: the variant top1 106 equals the probe
    table = ab.render_table(cmp_)
    assert "scored a different continuation than the probe" in table and "up to row 8" in table
    assert "excluding 4 rows beyond it" in table


def test_comparison_accepts_a_free_target_at_the_walk_limit():
    probe = _free_probe()
    # rows 4..7 feed the oracle tokens and row 8 feeds 999: the shared run ends at row 8, and the decisive
    # row equals that limit. The acceptance check is >, not >=, so the comparison must stand; a flipped
    # comparison would refuse here.
    doc = _free_variant(decisive=8, fed={4: 104, 5: 105, 6: 106, 7: 107, 8: 999})
    cmp_ = ab.build_comparison(probe, [doc])
    v = cmp_["targets"]["free-p20-off"]["variants"]["gpu-decode"]
    assert v["shared_rows_limit"] == 8 and v["rows_compared"] == 5 and v["rows_beyond_shared"] == 4
    assert v["argmax_equals_oracle"] is True                 # the row-8 top1 108 matches the probe oracle


def test_render_table_keeps_every_variant_row_inside_the_markdown_table():
    probe = _free_probe()
    docs = [_free_variant(fed={4: 104, 5: 105, 6: 106, 7: 107, 8: 999}),
            _free_variant(variant="gpu-prefill", fed={4: 104, 5: 105, 6: 106, 7: 107, 8: 999})]
    table = ab.render_table(ab.build_comparison(probe, docs))
    lines = table.splitlines()
    row_idx = [i for i, line in enumerate(lines) if line.startswith("|")]
    assert len(row_idx) >= 4                                # header, separator and one row per variant
    assert row_idx == list(range(row_idx[0], row_idx[0] + len(row_idx))), "table rows are not consecutive"
    first_note = next(i for i, line in enumerate(lines) if "scored a different continuation than the probe" in line)
    assert lines[first_note - 1] == ""                       # a blank line separates the table from its notes
    assert first_note > row_idx[-1], "a note line breaks the table"
    assert all(not lines[i].startswith("|") for i in range(row_idx[-1] + 1, first_note + 2))


def test_comparison_refuses_a_free_target_that_leaves_the_probe_run_before_the_decisive_row():
    probe = _free_probe()
    doc = _free_variant(decisive=6, fed={4: 999})
    with pytest.raises(ab.Refused, match=r"gpu-decode.*left the probe sequence before the decisive row "
                                         r"\(shared context up to row 4\)"):
        ab.build_comparison(probe, [doc])


def test_comparison_refuses_a_length_mismatch_outside_free_targets():
    probe = _probe()
    doc = _variant("gpu-decode", {"tf-p07-off": (31, 24, _rows(5))})
    with pytest.raises(ab.Refused, match="scored another sequence than the probe"):
        ab.build_comparison(probe, [doc])


def _write_probe_dir(path, sid="tf-p07-off", length=30, decisive=24):
    path.mkdir()
    probe = _probe(sid, length, decisive)
    doc = probe._files[sid]["doc"]
    raw = json.dumps(doc).encode()
    (path / f"probe-{sid}.json").write_bytes(raw)
    (path / "probe.json").write_text(json.dumps({"format": gt.PROBE_FORMAT, "count": 1, "files": [
        {"id": sid, "kind": "tf", "file": f"probe-{sid}.json", "sha256": hashlib.sha256(raw).hexdigest()}]}))


def test_judge_cli_reads_files_prints_the_table_and_never_overwrites(tmp_path, capsys):
    _write_probe_dir(tmp_path / "probe")
    out = tmp_path / "judge"
    files = []
    for i, doc in enumerate([_variant("gpu-decode", {"tf-p07-off": (30, 24, _rows(5))}),
                             _variant("ref-fp64", {"tf-p07-off": (30, 24, _rows(5))}, kind="ref")]):
        (tmp_path / f"v{i}.json").write_text(json.dumps(doc))
        files.append(str(tmp_path / f"v{i}.json"))
    argv = ["judge", *files, "--probe", str(tmp_path / "probe"), "--out", str(out)]
    assert ab.main(argv, spec=SPEC) == 0
    printed = capsys.readouterr().out
    assert "tf-p07-off (logits row 24)" in printed
    assert json.loads((out / "ablation-comparison.json").read_text())["targets"]["tf-p07-off"]["variants"]
    assert (out / "ablation-comparison.md").read_text().strip() == printed.strip()
    assert ab.main(argv, spec=SPEC) == 2
    (tmp_path / "bad.json").write_text(json.dumps({"format": "other"}))
    assert ab.main(["judge", str(tmp_path / "bad.json"), "--probe", str(tmp_path / "probe"),
                    "--out", str(tmp_path / "j2")], spec=SPEC) == 2


@pytest.mark.skipif(not (CAPTURE / "probe" / "probe.json").exists(), reason="the v2 capture is not in this tree")
def test_judge_on_the_real_probe_with_a_variant_copied_from_it(tmp_path):
    probe = gt.Probe.from_dir(CAPTURE / "probe")
    docs = []
    for sid, row in (("tf-p07-off", 692), ("free-p20-off", 703)):
        pdoc = probe._load(sid)
        rows = [{"position": r["position"], "top1": r["top1"], "top2": r["top2"], "margin": r["margin"],
                 "max_abs_z": r["max_abs_z"]} for r in pdoc["positions"]]
        docs.append((sid, pdoc["length"], row, rows))
    variant = _variant("ref-fp64", {sid: (n, row, rows) for sid, n, row, rows in docs}, kind="ref")
    cmp_ = ab.build_comparison(probe, [variant])
    e = cmp_["targets"]["tf-p07-off"]
    assert e["decisive_row"] == 692 and e["oracle_bf16"]["margin"] == pytest.approx(0.5)
    assert e["oracle_bf16"]["threshold"] == pytest.approx(0.451, abs=1e-3)
    assert cmp_["targets"]["free-p20-off"]["oracle_bf16"]["margin"] == pytest.approx(1.0)
    assert all(v["argmax_equals_oracle"] and v["rows_compared"] == v["rows_argmax_equal"]
               for t in cmp_["targets"].values() for v in t["variants"].values())


# --- plan -----------------------------------------------------------------------------------------
def test_plan_declares_variants_budgets_and_the_two_decisive_rows(capsys, monkeypatch):
    monkeypatch.setattr(ab, "TARGET_SPECS", {"tf-p07-off": {"row": 692, "tf": "tf-p07-off", "free": "free-p07-off"},
                                             "free-p20-off": {"row": 703, "tf": "tf-p20-off", "free": "free-p20-off"}})
    assert ab.main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["variants"]["gpu"] == ["gpu-prefill", "gpu-decode", "gpu-prefill-bf16w", "gpu-decode-bf16w"]
    assert plan["variants"]["quant8"] == ["quant8-prefill", "quant8-decode"]
    assert plan["requant"] == {"bits": 8, "group": 64}
    assert plan["targets"]["tf-p07-off"]["row"] == 692 and plan["targets"]["free-p20-off"]["row"] == 703
    assert plan["gpu"]["engine_config"]["pool_records"] == 255 and plan["quant8"]["pool_records"] == 64
    assert plan["quant8"]["dense_pool_mib"] == 768
    assert plan["gpu"]["guard_min_mem_available"] == 52608098304


def test_constants_are_the_archived_rows():
    src = Path(ab.__file__).read_text()
    assert '"tf-p07-off": {"row": 692' in src and '"free-p20-off": {"row": 703' in src


# --- the weights_bf16 switch: off means untouched ------------------------------------------------
def _backend_module(monkeypatch):
    """The real backend source over stub torch, kernels and ops, so it imports without a device."""
    calls = []

    class Ops(types.ModuleType):
        def route(self, logits, top_k, **kw):
            calls.append((logits, top_k, kw))
            return "ids", "weights"

    ops = Ops("qwen4_ops")
    ops.QSA_BLOCK_M = 8
    stubs = {"torch": types.ModuleType("torch"),
             "slotstream_spark.kernels.qwen4_ops": ops,
             "slotstream_spark.kernels.layout": types.ModuleType("layout"),
             "slotstream_spark.kernels.gemv_affine": types.SimpleNamespace(AffineWeight=object, DenseWeight=object)}
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    import slotstream_spark.kernels as kernels
    monkeypatch.setattr(kernels, "qwen4_ops", ops, raising=False)
    monkeypatch.setattr(kernels, "layout", stubs["slotstream_spark.kernels.layout"], raising=False)
    spec = importlib.util.spec_from_file_location("backend_under_test", BACKEND)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, calls


def test_route_without_the_flag_calls_the_op_exactly_as_before(monkeypatch):
    mod, calls = _backend_module(monkeypatch)
    for backend in (mod.TorchBackend(), mod.TorchBackend("cuda"), mod.TorchBackend(weights_bf16=False)):
        backend.spec = types.SimpleNamespace(top_k=8)
        assert backend.route("L") == ("ids", "weights")
    assert calls == [("L", 8, {})] * 3                           # two positional arguments, no keyword at all


def test_route_with_the_flag_passes_weights_bf16_to_the_op(monkeypatch):
    mod, calls = _backend_module(monkeypatch)
    backend = mod.TorchBackend(weights_bf16=True)
    backend.spec = types.SimpleNamespace(top_k=8)
    backend.route("L")
    assert calls == [("L", 8, {"weights_bf16": True})]
    backend.weights_bf16 = False                                 # the ablation flips it between variants
    backend.route("L")
    assert calls[-1] == ("L", 8, {})


def test_backend_default_and_the_default_call_are_pinned_in_the_source():
    tree = ast.parse(BACKEND.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TorchBackend")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert [a.arg for a in init.args.args] == ["self", "device"] and init.args.defaults[0].value == "cuda"
    assert [a.arg for a in init.args.kwonlyargs] == ["weights_bf16"] and init.args.kw_defaults[0].value is False
    route = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "route")
    plain = [c for c in ast.walk(route) if isinstance(c, ast.Call) and not c.keywords
             and ast.unparse(c.func) == "qwen4_ops.route"]
    assert [ast.unparse(a) for a in plain[0].args] == ["logits", "self.spec.top_k"]
    flagged = [c for c in ast.walk(route) if isinstance(c, ast.Call) and c.keywords]
    assert len(flagged) == 1 and flagged[0].keywords[0].arg == "weights_bf16"


def test_the_tool_sets_no_threshold_of_its_own():
    tree = ast.parse(Path(ab.__file__).read_text())
    names = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not {n for n in names if "THR" in n or "SPREAD" in n or "MARGIN" in n}


# --- the runbook stays consistent with the tool ----------------------------------------------------
RUNBOOK = ROOT / "tools" / "amd" / "ABLATION-WINDOW.md"


def test_runbook_paths_exist_and_options_belong_to_the_tool():
    import re
    text = RUNBOOK.read_text()
    spans = re.findall(r"`([^`\n]+)`", text)
    for span in spans:
        for tok in span.split():
            tok = tok.strip(",;:()")
            if tok.startswith(("tools/", "tests/", "audit/", "db/")) and not any(c in tok for c in "$<*~") \
                    and "..." not in tok:
                assert (ROOT / tok).exists(), tok
    parser = ab.build_parser()
    known = {opt for action in parser._subparsers._group_actions[0].choices.values() for a in action._actions
             for opt in a.option_strings}
    used = {tok for span in spans for tok in span.split() if tok.startswith("--")}
    assert used and all(o in known | {"--out-tf", "--out-free", "--paths", "--check"} for o in used), used - known


def test_runbook_numbers_match_the_plan(capsys, monkeypatch):
    assert ab.main(["plan"], spec=__import__("slotstream_spark.model.families.qwen4", fromlist=["QWEN4"]).QWEN4) == 0
    plan = json.loads(capsys.readouterr().out)
    text = RUNBOOK.read_text()
    fmt = lambda n: f"{n:,}"
    for n in (plan["gpu"]["budget"]["peak_bytes"], plan["gpu"]["guard_min_mem_available"],
              plan["ref"]["budget_bytes"], plan["ref"]["guard_min_mem_available"]):
        assert fmt(n) in text, n
    assert fmt(plan["gpu"]["gate_own_device_mib"] + gc.NEIGHBOR_LIMIT_MIB) in text
    assert fmt(plan["quant8"]["own_device_mib"] + gc.NEIGHBOR_LIMIT_MIB) in text
    assert f"{plan['quant8']['dense_pool_mib']} MiB" in text
    for name in ab.VARIANT_ORDER:
        assert f"`{name}`" in text

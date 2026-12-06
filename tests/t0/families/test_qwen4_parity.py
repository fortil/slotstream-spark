"""Dump format tests (contract C-B): round trip, one refusal per field, pins.

The spec here is point 1's `tiny_spec()`, used for SHAPES ONLY (its top_k 8 over 3 experts
never runs a forward): the meta carries its fields and the arrays carry its shapes. The
artifact is a tmp directory holding only a manifest.json, enough for the manifest pin.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_parity
from synth_qwen4 import tiny_spec

ROOT = Path(__file__).resolve().parents[3]
IDS = [1, 2, 3, 4]
PREFIX = 1


@pytest.fixture()
def spec():
    return tiny_spec()


@pytest.fixture()
def artifact_dir(tmp_path):
    d = tmp_path / "artifact"
    d.mkdir()
    (d / "manifest.json").write_text("{}")
    return d


def _meta(spec, artifact_dir, *, mode="teacher_forced", dtype="float32", prefix=0,
          control=None, ids=IDS, **over):
    meta = {
        "format": qwen4_parity.DUMP_FORMAT,
        "dtype": dtype,
        "mode": mode,
        "ids": list(ids),
        "prefix": prefix,
        "transformers_version": qwen4_parity.TRANSFORMERS_VERSION,
        "modeling_sha256": qwen4_parity.modeling_sha256(),
        "artifact_manifest_sha256": qwen4_parity.manifest_sha256(artifact_dir),
        "checkpoint_revision": spec.checkpoint_revision,
        "family": spec.family,
        "num_layers": spec.num_layers,
        "hidden_width": spec.hc_count * spec.hidden_size,
        "mixer_width": spec.hidden_size,
        "vocab_size": spec.vocab_size,
        "top_k": spec.top_k,
        "num_experts": spec.num_experts,
        "control": control,
        "table": "rows",
    }
    meta.update(over)
    return meta


def _arrays(spec, ids=IDS, swap_two=False):
    rng = np.random.default_rng(0)
    t = len(ids)
    logits = rng.standard_normal((t, spec.vocab_size)).astype(np.float32)
    hidden = rng.standard_normal((spec.num_layers, t, spec.hc_count * spec.hidden_size)).astype(np.float32)
    mixer = rng.standard_normal((t, spec.hidden_size)).astype(np.float32)
    router = rng.integers(0, spec.num_experts,
                          size=(spec.num_layers, t, spec.top_k)).astype(np.int32)
    if swap_two:
        logits = logits + np.float32(1.0)
    return logits, hidden, mixer, router


def test_write_then_load_round_trip_teacher_forced(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    out = qwen4_parity.write_dump(tmp_path / "tf", _meta(spec, artifact_dir),
                                  logits=logits, hidden=hidden, mixer=mixer, router=router)
    dump = qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)
    assert np.array_equal(dump.logits, logits)
    assert np.array_equal(dump.hidden, hidden)
    assert np.array_equal(dump.mixer, mixer)
    assert np.array_equal(dump.router, router)
    assert dump.ids == IDS and dump.meta["mode"] == "teacher_forced"


def test_write_then_load_round_trip_incremental(tmp_path, spec, artifact_dir):
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((len(IDS) - PREFIX, spec.vocab_size)).astype(np.float32)
    out = qwen4_parity.write_dump(tmp_path / "inc",
                                  _meta(spec, artifact_dir, mode="incremental", prefix=PREFIX),
                                  logits=logits)
    dump = qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)
    assert np.array_equal(dump.logits, logits)
    assert dump.hidden is None and dump.mixer is None and dump.router is None


def test_bfloat16_meta_loads_only_when_expected(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    out = qwen4_parity.write_dump(tmp_path / "bf", _meta(spec, artifact_dir, dtype="bfloat16"),
                                  logits=logits, hidden=hidden, mixer=mixer, router=router)
    dump = qwen4_parity.load_dump(out, spec, dtype="bfloat16", artifact_dir=artifact_dir)
    assert np.array_equal(dump.logits, logits)
    with pytest.raises(ValueError, match="dtype"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def _write(tmp_path, spec, artifact_dir, **kwargs):
    meta = _meta(spec, artifact_dir, **kwargs.pop("meta", {}))
    arrays = kwargs.pop("arrays", None)
    logits, hidden, mixer, router = arrays or _arrays(spec)
    call = {"logits": logits}
    mode = meta.get("mode", "teacher_forced")
    if mode == "teacher_forced":
        call.update(hidden=hidden, mixer=mixer, router=router)
    return qwen4_parity.write_dump(tmp_path / "d", meta, **call)


_REFUSALS = [
    ("format", {"format": "qwen4-parity-dump-v0"}),
    ("mode", {"mode": "prefill"}),
    ("ids", {"ids": []}),
    ("ids", {"ids": [96]}),
    ("ids", {"ids": [1.5]}),
    ("transformers_version", {"transformers_version": "5.25.0"}),
    ("modeling_sha256", {"modeling_sha256": "0" * 64}),
    ("checkpoint_revision", {"checkpoint_revision": "0" * 40}),
    ("family", {"family": "step37"}),
    ("num_layers", {"num_layers": 3}),
    ("hidden_width", {"hidden_width": 2048}),
    ("mixer_width", {"mixer_width": 8192}),
    ("vocab_size", {"vocab_size": 95}),
    ("top_k", {"top_k": 4}),
    ("num_experts", {"num_experts": 2}),
    ("control", {"control": {"kind": "swap", "layer": 0, "experts": [1, 1]}}),
    ("control", {"control": {"kind": "swap", "layer": 0, "experts": [1, 7]}}),
    ("control", {"control": {"kind": "other", "layer": 0, "experts": [0, 1]}}),
    ("control", {"control": {"kind": "swap", "layer": 9, "experts": [0, 1]}}),
    ("table", {"table": "resident-table"}),
]


@pytest.mark.parametrize("field,over", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_meta_field_refusal(tmp_path, spec, artifact_dir, field, over):
    out = _write(tmp_path, spec, artifact_dir, meta=over)
    with pytest.raises(ValueError, match=field):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_prefix_refusals(tmp_path, spec, artifact_dir):
    out = _write(tmp_path, spec, artifact_dir, meta={"prefix": 1})
    with pytest.raises(ValueError, match="prefix"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)
    rng = np.random.default_rng(3)
    inc_logits = rng.standard_normal((len(IDS) - PREFIX, spec.vocab_size)).astype(np.float32)
    for bad_prefix in (0, len(IDS)):
        out = qwen4_parity.write_dump(
            tmp_path / f"inc{bad_prefix}",
            _meta(spec, artifact_dir, mode="incremental", prefix=bad_prefix), logits=inc_logits)
        with pytest.raises(ValueError, match="prefix"):
            qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_artifact_manifest_pin_refusal(tmp_path, spec, artifact_dir, tmp_path_factory):
    other = tmp_path_factory.mktemp("other-artifact") / "manifest.json"
    other.write_text('{"other": true}')
    meta = _meta(spec, artifact_dir)
    meta["artifact_manifest_sha256"] = hashlib.sha256(other.read_bytes()).hexdigest()
    logits, hidden, mixer, router = _arrays(spec)
    out = qwen4_parity.write_dump(tmp_path / "d", meta, logits=logits, hidden=hidden,
                                  mixer=mixer, router=router)
    with pytest.raises(ValueError, match="artifact_manifest_sha256"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_array_refusals(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    cases = {
        "logits": logits[:, :10],
        "hidden": hidden[1:],
        "mixer": mixer[:, :10],
        "router": router[..., :2],
    }
    for name, bad in cases.items():
        call = {"logits": logits, "hidden": hidden, "mixer": mixer, "router": router}
        call[name] = np.asarray(bad)
        out = qwen4_parity.write_dump(tmp_path / f"arr-{name}", _meta(spec, artifact_dir), **call)
        with pytest.raises(ValueError, match=name):
            qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_router_id_out_of_range_refusal(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    router[..., 0] = spec.num_experts
    out = qwen4_parity.write_dump(tmp_path / "d", _meta(spec, artifact_dir), logits=logits,
                                  hidden=hidden, mixer=mixer, router=router)
    with pytest.raises(ValueError, match="router"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_non_finite_refusal(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    logits[0, 0] = np.nan
    out = qwen4_parity.write_dump(tmp_path / "d", _meta(spec, artifact_dir), logits=logits,
                                  hidden=hidden, mixer=mixer, router=router)
    with pytest.raises(ValueError, match="logits"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_incremental_dump_with_extra_arrays_refused(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    out = qwen4_parity.write_dump(tmp_path / "d", _meta(spec, artifact_dir, mode="incremental",
                                                       prefix=PREFIX),
                                  logits=logits[:-PREFIX], hidden=hidden, mixer=mixer,
                                  router=router)
    with pytest.raises(ValueError, match="hidden"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_missing_meta_key_and_extra_key_refused(tmp_path, spec, artifact_dir):
    logits, hidden, mixer, router = _arrays(spec)
    out = qwen4_parity.write_dump(tmp_path / "d", _meta(spec, artifact_dir), logits=logits,
                                  hidden=hidden, mixer=mixer, router=router)
    meta = (out / "meta.json").read_text()
    import json
    parsed = json.loads(meta)
    del parsed["family"]
    (out / "meta.json").write_text(json.dumps(parsed))
    with pytest.raises(ValueError, match="family"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)
    parsed["family"] = spec.family
    parsed["extra_field"] = 1
    (out / "meta.json").write_text(json.dumps(parsed))
    with pytest.raises(ValueError, match="keys"):
        qwen4_parity.load_dump(out, spec, dtype="float32", artifact_dir=artifact_dir)


def test_object_array_is_refused_by_allow_pickle_false(tmp_path):
    arr = np.empty((2, 2), dtype=object)
    arr[0, 0] = {"evil": True}
    np.save(tmp_path / "logits.npy", arr)
    with pytest.raises(Exception):
        np.load(tmp_path / "logits.npy", allow_pickle=False)


def test_existing_non_empty_out_dir_refused(tmp_path, spec, artifact_dir):
    out_dir = tmp_path / "d"
    out_dir.mkdir()
    (out_dir / "somefile").write_text("x")
    logits, hidden, mixer, router = _arrays(spec)
    with pytest.raises(ValueError, match="not empty"):
        qwen4_parity.write_dump(out_dir, _meta(spec, artifact_dir), logits=logits,
                                hidden=hidden, mixer=mixer, router=router)


def test_modeling_sha256_matches_a_recomputation():
    want = hashlib.sha256(qwen4_parity.MODELING_FILE.read_bytes()).hexdigest()
    assert qwen4_parity.modeling_sha256() == want


def test_rel_l2_and_zero_reference():
    a = np.array([1.0, 2.0, 3.0])
    assert qwen4_parity.rel_l2(a, a) == 0.0
    assert abs(qwen4_parity.rel_l2(a * 1.1, a) - 0.1) <= 1e-12
    with pytest.raises(ValueError):
        qwen4_parity.rel_l2(a, np.zeros(3))


def test_parity_module_imports_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_parity"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

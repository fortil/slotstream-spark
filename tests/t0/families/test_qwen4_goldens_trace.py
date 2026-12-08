"""Trace tests of qwen4_goldens on the tiny fixture: the swap view against the oracle map and
against the stub's swapped experts, the trace round trip, the tamper and binding refusals,
atomicity, and that the weights are closed after a run."""
import json
from pathlib import Path

import numpy as np
import pytest

import slotstream_spark.model.families.qwen4_goldens as qwen4_goldens
from slotstream_spark.model.families import qwen4_oracle_map, qwen4_parity
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from stub_qwen4_oracle import SwappedExperts, _bf16_round, stub_dump
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec

SWAP = (1, 0, 1)


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def spec():
    return tiny_model_spec()


@pytest.fixture(scope="module")
def dumps_dir(tmp_path_factory, art):
    base = tmp_path_factory.mktemp("goldens-trace-dumps")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-faithful", dtype="bfloat16")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=type("S", (SwappedExperts,), {"SWAP": SWAP}),
              control={"kind": "swap", "layer": 1, "experts": [0, 1]})
    return base


@pytest.fixture(scope="module")
def dumps(dumps_dir, art, spec):
    return qwen4_goldens.discover_dumps(dumps_dir, spec, artifact_dir=art["dir"],
                                        ids=MODEL_PROMPT)


@pytest.fixture(scope="module")
def traced(tmp_path_factory, dumps_dir, dumps, art, spec):
    """One real `trace_dumps` run over both dumps, written under a module out dir."""
    out = tmp_path_factory.mktemp("goldens-trace-out")
    faithful, by_name = dumps
    infos = qwen4_goldens.trace_dumps(
        art["dir"], by_name, list(by_name), spec, out, dumps_dir=dumps_dir,
        chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    return out, infos


def _view_source(spec, layer, e, swap):
    class _Probe(qwen4_goldens.SwapView):
        def __init__(self):
            self.swap = swap

    probe = _Probe()
    return probe._source(layer, e)


def test_swap_view_mapping_equals_the_oracle_map(spec):
    expected = dict(qwen4_oracle_map._expert_source(spec, 1, SWAP))
    got = {e: _view_source(spec, 1, e, SWAP) for e in range(spec.num_experts)}
    assert got == expected
    # other layers and the faithful view never swap
    assert {e: _view_source(spec, 0, e, SWAP) for e in range(spec.num_experts)} == {
        e: e for e in range(spec.num_experts)}
    assert {e: _view_source(spec, 1, e, None) for e in range(spec.num_experts)} == {
        e: e for e in range(spec.num_experts)}


def test_swap_view_trace_equals_the_stub_swapped_experts(dumps, art, spec):
    _, by_name = dumps
    stub = by_name["dump-bf16-swap-1"]
    view = qwen4_goldens.SwapView.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES,
                                       allow_buffered=True, cache_residents=True)
    engine = Qwen4RefEngine(view)
    try:
        view.swap = SWAP
        _, trace = engine.prefill(list(MODEL_PROMPT), capture=True)
    finally:
        engine.close()
    assert np.array_equal(_bf16_round(trace.logits), stub.logits)
    assert np.array_equal(_bf16_round(np.stack(trace.hidden)), stub.hidden)
    assert np.array_equal(_bf16_round(trace.mixer), stub.mixer)
    assert np.array_equal(np.stack(trace.router), stub.router.astype(np.int64))


def test_trace_dumps_writes_one_trace_per_dump(traced, dumps):
    out, infos = traced
    _, by_name = dumps
    assert list(infos) == list(by_name)
    for name in by_name:
        assert (Path(out) / f"trace-{name}" / "trace.json").is_file()
        assert set(infos[name]) == {"path", "manifest_sha256", "timings"}
        assert infos[name]["timings"]["forward_s"] >= 0.0
    assert not list(Path(out).glob("*.part"))


def test_write_then_read_round_trips_bit_exact(traced, dumps, dumps_dir, art, spec):
    out, infos = traced
    _, by_name = dumps
    for name, dump in by_name.items():
        got = qwen4_goldens.read_trace(out, name, dumps_dir / name, ids=MODEL_PROMPT,
                                       artifact_dir=art["dir"], spec=spec)
        assert got["manifest_sha256"] == infos[name]["manifest_sha256"]
        assert got["logits"].dtype == np.float64 and got["router"].dtype == np.int64
        # the trace is the engine's fp64 forward: rounded through bf16 it is the stub dump
        assert np.array_equal(_bf16_round(got["logits"]), dump.logits)
        assert np.array_equal(_bf16_round(got["hidden"]), dump.hidden)
        assert np.array_equal(got["router"], dump.router.astype(np.int64))
    again = qwen4_goldens.read_trace(out, "dump-bf16-faithful",
                                     dumps_dir / "dump-bf16-faithful", ids=MODEL_PROMPT,
                                     artifact_dir=art["dir"], spec=spec)
    first = np.load(Path(out) / "trace-dump-bf16-faithful" / "logits.npy")
    assert np.array_equal(again["logits"], first)


def _copy_trace(src: Path, dst_root: Path, name: str) -> Path:
    target = dst_root / f"trace-{name}"
    target.mkdir(parents=True)
    for f in (src / f"trace-{name}").iterdir():
        (target / f.name).write_bytes(f.read_bytes())
    return target


def test_a_flipped_byte_is_refused_with_sha256(traced, dumps_dir, art, spec, tmp_path):
    out, _ = traced
    target = _copy_trace(Path(out), tmp_path, "dump-bf16-faithful")
    raw = bytearray((target / "logits.npy").read_bytes())
    raw[-1] ^= 0x01
    (target / "logits.npy").write_bytes(bytes(raw))
    with pytest.raises(qwen4_goldens.GoldensInputError, match="sha256"):
        qwen4_goldens.read_trace(tmp_path, "dump-bf16-faithful",
                                 dumps_dir / "dump-bf16-faithful", ids=MODEL_PROMPT,
                                 artifact_dir=art["dir"], spec=spec)


def test_reading_against_another_dump_is_refused(traced, dumps_dir, art, spec):
    out, _ = traced
    with pytest.raises(qwen4_goldens.GoldensInputError, match="dump_meta_sha256"):
        qwen4_goldens.read_trace(out, "dump-bf16-faithful", dumps_dir / "dump-bf16-swap-1",
                                 ids=MODEL_PROMPT, artifact_dir=art["dir"], spec=spec)


def test_a_missing_trace_is_refused(traced, dumps_dir, art, spec, tmp_path):
    with pytest.raises(qwen4_goldens.GoldensInputError, match="missing"):
        qwen4_goldens.read_trace(tmp_path, "dump-bf16-faithful",
                                 dumps_dir / "dump-bf16-faithful", ids=MODEL_PROMPT,
                                 artifact_dir=art["dir"], spec=spec)


def test_other_ids_are_refused(traced, dumps_dir, art, spec):
    out, _ = traced
    with pytest.raises(qwen4_goldens.GoldensInputError, match="ids"):
        qwen4_goldens.read_trace(out, "dump-bf16-faithful", dumps_dir / "dump-bf16-faithful",
                                 ids=MODEL_PROMPT[:-1], artifact_dir=art["dir"], spec=spec)


def test_the_manifest_records_the_run(traced):
    out, _ = traced
    manifest = json.loads((Path(out) / "trace-dump-bf16-swap-1" / "trace.json").read_text())
    assert manifest["format"] == qwen4_goldens.TRACE_FORMAT
    assert manifest["control"]["layer"] == 1
    assert set(manifest["files"]) == {"logits", "hidden", "mixer", "router"}
    assert manifest["engine"]["cache_residents"] is False
    assert manifest["engine"]["expert_cache_records"] == len(MODEL_PROMPT) * 2
    assert isinstance(manifest["torch_blocked"], bool)
    assert all(len(v["sha256"]) == 64 for v in manifest["files"].values())


def test_no_part_directory_remains_and_an_existing_trace_is_refused(traced, dumps_dir, tmp_path):
    out, _ = traced
    arrays = {k: np.zeros((1, 1)) for k in ("logits", "hidden", "mixer")}
    arrays["router"] = np.zeros((1, 1), dtype=np.int64)
    with pytest.raises(qwen4_goldens.GoldensInputError, match="already exists"):
        qwen4_goldens.write_trace(out, "dump-bf16-faithful", dumps_dir / "dump-bf16-faithful",
                                  arrays, {"ids": MODEL_PROMPT, "control": None})
    assert not list(Path(out).glob("*.part"))


def test_a_failed_write_removes_its_part_tree_and_a_stale_one_is_replaced(dumps_dir, art,
                                                                        tmp_path):
    stale = tmp_path / "trace-dump-bf16-faithful.part"
    stale.mkdir()
    (stale / "junk").write_text("stale")
    arrays = {"logits": np.zeros((1, 1)), "hidden": np.zeros((1, 1)),
              "mixer": np.zeros((1, 1)), "router": np.zeros((1, 1), dtype=np.int64)}
    # info lacks "engine": the manifest build raises after the arrays were written
    with pytest.raises(KeyError):
        qwen4_goldens.write_trace(tmp_path, "dump-bf16-faithful",
                                  dumps_dir / "dump-bf16-faithful", arrays,
                                  {"ids": MODEL_PROMPT, "control": None,
                                   "artifact_dir": art["dir"]})
    assert not stale.exists()
    assert not (tmp_path / "trace-dump-bf16-faithful").exists()


def test_the_weights_are_closed_and_the_artifact_opens_again(traced, art, spec):
    weights = Qwen4RefWeights.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES,
                                   allow_buffered=True)
    try:
        assert weights.spec.num_layers == spec.num_layers
    finally:
        weights.close()
    assert qwen4_parity.manifest_sha256(art["dir"])

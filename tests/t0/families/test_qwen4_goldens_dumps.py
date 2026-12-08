"""Dump discovery and Tier-0 consistency tests of qwen4_goldens on the tiny fixture: the
faithful-first ordering, the six refusals with their fields named, and the three consistency
outcomes (a live control, an inert control, an inconsistent control)."""
import json
from pathlib import Path

import numpy as np
import pytest

import slotstream_spark.model.families.qwen4_goldens as qwen4_goldens
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec
from stub_qwen4_oracle import SwappedExperts, stub_dump


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def spec():
    return tiny_model_spec()


@pytest.fixture(scope="module")
def root(tmp_path_factory, art, spec):
    """The module dumps root: faithful plus live swap controls at layers 0 and 2."""
    base = tmp_path_factory.mktemp("goldens-dumps")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-faithful", dtype="bfloat16")
    for layer in (0, 2):
        stub_dump(art, MODEL_PROMPT, base / f"dump-bf16-swap-{layer}", dtype="bfloat16",
                  weights_cls=type("S", (SwappedExperts,), {"SWAP": (layer, 0, 1)}),
                  control={"kind": "swap", "layer": layer, "experts": [0, 1]})
    return base


def test_discovery_returns_the_faithful_first(root, art, spec):
    faithful, dumps = qwen4_goldens.discover_dumps(root, spec, artifact_dir=art["dir"],
                                                   ids=MODEL_PROMPT)
    assert faithful == "dump-bf16-faithful"
    assert list(dumps) == ["dump-bf16-faithful", "dump-bf16-swap-0", "dump-bf16-swap-2"]
    assert all(d.meta["control"] is None for n, d in dumps.items()
               if n == faithful)


def _refused(root, art, spec, ids, mutate=None, tmp_path=None):
    """A fresh dumps dir copied from `root` (optionally mutated) that must be refused."""
    work = (tmp_path or Path(root).parent / "refused")
    work.mkdir(parents=True, exist_ok=True)
    for name in ("dump-bf16-faithful", "dump-bf16-swap-0"):
        target = work / name
        target.mkdir(exist_ok=True)
        for f in (Path(root) / name).iterdir():
            (target / f.name).write_bytes(f.read_bytes())
    if mutate is not None:
        mutate(work)
    return qwen4_goldens.discover_dumps(work, spec, artifact_dir=art["dir"], ids=ids)


def test_refusal_float32_dump(root, art, spec, tmp_path):
    def mutate(work):
        path = work / "dump-bf16-faithful"
        arr = np.load(path / "logits.npy")
        np.save(path / "logits.npy", arr.astype(np.float32))
        meta = json.loads((path / "meta.json").read_text())
        meta["dtype"] = "float32"
        (path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(qwen4_goldens.GoldensInputError, match="dump-bf16-faithful.*dtype"):
        _refused(root, art, spec, MODEL_PROMPT, mutate, tmp_path)


def test_refusal_ids_of_a_different_prompt(root, art, spec, tmp_path):
    with pytest.raises(qwen4_goldens.GoldensInputError, match="dump-bf16-faithful.*ids"):
        _refused(root, art, spec, MODEL_PROMPT[:-1], None, tmp_path)


def test_refusal_two_faithful_dumps(root, art, spec, tmp_path):
    def mutate(work):
        src = work / "dump-bf16-swap-0"
        dst = work / "dump-bf16-faithful-2"
        dst.mkdir()
        for f in src.iterdir():
            (dst / f.name).write_bytes(f.read_bytes())
        meta = json.loads((dst / "meta.json").read_text())
        meta["control"] = None
        (dst / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(qwen4_goldens.GoldensInputError, match="control"):
        _refused(root, art, spec, MODEL_PROMPT, mutate, tmp_path)


def test_refusal_no_control(root, art, spec, tmp_path):
    def mutate(work):
        import shutil
        shutil.rmtree(work / "dump-bf16-swap-0")
    with pytest.raises(qwen4_goldens.GoldensInputError, match="no control dump"):
        _refused(root, art, spec, MODEL_PROMPT, mutate, tmp_path)


def test_refusal_missing_meta(root, art, spec, tmp_path):
    def mutate(work):
        (work / "dump-x").mkdir()
    with pytest.raises(qwen4_goldens.GoldensInputError, match="dump-x.*meta.json"):
        _refused(root, art, spec, MODEL_PROMPT, mutate, tmp_path)


def test_refusal_incremental_dump(root, art, spec, tmp_path):
    def mutate(work):
        stub_dump(art, MODEL_PROMPT, work / "dump-bf16-incr", dtype="bfloat16",
                  mode="incremental", prefix=1)
    with pytest.raises(qwen4_goldens.GoldensInputError, match="dump-bf16-incr.*mode"):
        _refused(root, art, spec, MODEL_PROMPT, mutate, tmp_path)


def test_live_control_consistency(root, art, spec):
    faithful, dumps = qwen4_goldens.discover_dumps(root, spec, artifact_dir=art["dir"],
                                                   ids=MODEL_PROMPT)
    # the module root holds swaps 0 and 2; the layer-1 control is built below
    assert list(dumps) == ["dump-bf16-faithful", "dump-bf16-swap-0", "dump-bf16-swap-2"]
    assert [dumps[n].meta["control"]["layer"] for n in list(dumps)[1:]] == [0, 2]
    live_dir = Path(root).parent / "goldens-dumps-live"
    live_dir.mkdir(parents=True, exist_ok=True)
    stub_dump(art, MODEL_PROMPT, live_dir / "dump-bf16-faithful", dtype="bfloat16")
    stub_dump(art, MODEL_PROMPT, live_dir / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=type("S", (SwappedExperts,), {"SWAP": (1, 0, 1)}),
              control={"kind": "swap", "layer": 1, "experts": [0, 1]})
    faithful2, dumps2 = qwen4_goldens.discover_dumps(live_dir, spec,
                                                     artifact_dir=art["dir"], ids=MODEL_PROMPT)
    report = qwen4_goldens.control_consistency(dumps2[faithful2], dumps2["dump-bf16-swap-1"])
    expected = sorted(int(t) for t in np.nonzero(
        np.isin(dumps2[faithful2].router[1], (0, 1)).any(axis=1))[0].tolist())
    assert report["layer"] == 1 and report["experts"] == [0, 1]
    assert report["affected"] == expected
    assert report["live_oracle"] is True
    assert report["pass"] is True and report["error"] is None


def test_inert_control_consistency(root, art, spec):
    from slotstream_spark.model.families import qwen4_parity
    ids = MODEL_PROMPT[:1]
    base = Path(root).parent / "goldens-dumps-inert"
    base.mkdir(parents=True, exist_ok=True)
    faithful_dir = stub_dump(art, ids, base / "dump-bf16-faithful", dtype="bfloat16")
    faithful = qwen4_parity.load_dump(faithful_dir, spec, dtype="bfloat16",
                                      artifact_dir=art["dir"])
    used = set(int(e) for e in faithful.router[1, 0])
    free = sorted(set(range(spec.num_experts)) - used)
    stub_dump(art, ids, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=type("S", (SwappedExperts,), {"SWAP": (1, free[0], free[1])}),
              control={"kind": "swap", "layer": 1, "experts": [free[0], free[1]]})
    faithful_name, dumps = qwen4_goldens.discover_dumps(base, spec, artifact_dir=art["dir"],
                                                        ids=ids)
    report = qwen4_goldens.control_consistency(dumps[faithful_name],
                                               dumps["dump-bf16-swap-1"])
    assert report["affected"] == [] and report["live_oracle"] is False
    assert report["pass"] is True and report["error"] is None


def test_inconsistent_control_hidden_prefix(root, art, spec):
    base = Path(root).parent / "goldens-dumps-bad"
    base.mkdir(parents=True, exist_ok=True)
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-faithful", dtype="bfloat16")
    control_dir = stub_dump(art, MODEL_PROMPT, base / "dump-bf16-swap-2", dtype="bfloat16",
                            weights_cls=type("S", (SwappedExperts,), {"SWAP": (2, 0, 1)}),
                            control={"kind": "swap", "layer": 2, "experts": [0, 1]})
    hidden = np.load(control_dir / "hidden.npy")
    hidden[0] *= 1.5
    np.save(control_dir / "hidden.npy", hidden)
    faithful_name, dumps = qwen4_goldens.discover_dumps(base, spec,
                                                        artifact_dir=art["dir"],
                                                        ids=MODEL_PROMPT)
    report = qwen4_goldens.control_consistency(dumps[faithful_name],
                                               dumps["dump-bf16-swap-2"])
    assert report["pass"] is False
    assert "hidden layer 0" in report["error"]

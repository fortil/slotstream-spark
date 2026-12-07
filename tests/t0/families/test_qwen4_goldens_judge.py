"""Judge, summary and output-writer tests of qwen4_goldens on the tiny fixture: every dump
verdict branch (PASS, FAIL, INFO), the design gate, the first_failure order, strict JSON and
SHA256SUMS. The engine traces come from the real `trace_dumps` path, read back from disk."""
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import slotstream_spark.model.families.qwen4_goldens as qwen4_goldens
from slotstream_spark.model.families import qwen4_parity
from stub_qwen4_oracle import SwappedExperts, stub_dump
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec

LAYERS = (0, 1, 2)


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def spec():
    return tiny_model_spec()


def _swap_cls(layer, a=0, b=1):
    return type("S", (SwappedExperts,), {"SWAP": (layer, a, b)})


def _control(layer, a=0, b=1):
    return {"kind": "swap", "layer": layer, "experts": [a, b]}


def _traces(art, spec, root, ids, tmp_path_factory, label):
    """Discover the dumps of `root`, run the engine over all of them (the real trace path), and
    read every trace back from disk."""
    faithful, dumps = qwen4_goldens.discover_dumps(root, spec, artifact_dir=art["dir"], ids=ids)
    out = tmp_path_factory.mktemp(f"goldens-judge-{label}")
    qwen4_goldens.trace_dumps(art["dir"], dumps, list(dumps), spec, out, dumps_dir=root,
                              chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    traces = {n: qwen4_goldens.read_trace(out, n, Path(root) / n, ids=ids,
                                          artifact_dir=art["dir"], spec=spec) for n in dumps}
    return faithful, dumps, traces


def _judge_all(spec, faithful, dumps, traces):
    verdicts = {}
    for name, dump in dumps.items():
        consistency = (None if name == faithful else
                       qwen4_goldens.control_consistency(dumps[faithful], dump))
        verdicts[name] = qwen4_goldens.judge_dump(name, dump, dumps[faithful], traces[name],
                                                  traces[faithful], consistency, spec)
    return verdicts


def _summary(art, faithful, dumps, traces, verdicts):
    return qwen4_goldens.summarize(
        verdicts, faithful, ids=MODEL_PROMPT,
        artifact_manifest_sha256=qwen4_parity.manifest_sha256(art["dir"]),
        traces={n: {"manifest_sha256": t["manifest_sha256"],
                    "torch_blocked": t["manifest"]["torch_blocked"]} for n, t in traces.items()},
        runtime={"torch_blocked": True, "wall_s": 1.0})


@pytest.fixture(scope="module")
def live_root(tmp_path_factory, art):
    base = tmp_path_factory.mktemp("goldens-judge-live-dumps")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-faithful", dtype="bfloat16")
    for layer in LAYERS:
        stub_dump(art, MODEL_PROMPT, base / f"dump-bf16-swap-{layer}", dtype="bfloat16",
                  weights_cls=_swap_cls(layer), control=_control(layer))
    return base


@pytest.fixture(scope="module")
def live(art, spec, live_root, tmp_path_factory):
    faithful, dumps, traces = _traces(art, spec, live_root, MODEL_PROMPT, tmp_path_factory,
                                      "live")
    verdicts = _judge_all(spec, faithful, dumps, traces)
    return faithful, dumps, traces, verdicts


def test_the_faithful_passes_with_every_s_at_bf16_noise(live):
    faithful, dumps, traces, verdicts = live
    v = verdicts[faithful]
    assert v["verdict"] == "PASS" and v["first_failure"] is None and v["role"] == "faithful"
    assert v["consistency"] is None and v["isolation"] is None
    values = [cp["s"] for cp in v["tensors"]["hidden"]["checkpoints"]]
    values += [v["tensors"]["mixer"]["s"], v["tensors"]["logits"]["s"]]
    assert max(values) <= 2e-3
    for cp in v["tensors"]["hidden"]["checkpoints"]:
        assert cp["separability"] is None and cp["replay_pass"] is None and cp["c"] is None
        assert cp["verdict"] == "PASS" and cp["L"] > cp["s"]
    assert [e["layer"] for e in v["tensors"]["router"]["layers"]] == [0, 1, 2]
    assert all(e["d"] == 0.0 and e["c"] is None for e in v["tensors"]["router"]["layers"])


def test_live_controls_pass_with_a_separable_checkpoint(live):
    faithful, dumps, traces, verdicts = live
    for layer in LAYERS:
        v = verdicts[f"dump-bf16-swap-{layer}"]
        assert v["verdict"] == "PASS", (layer, v["first_failure"])
        assert v["role"] == "control" and v["live"]["engine"] and v["live"]["oracle"]
        assert v["consistency"]["pass"] and v["isolation"]["pass"]
        cps = v["tensors"]["hidden"]["checkpoints"] + [v["tensors"]["mixer"],
                                                        v["tensors"]["logits"]]
        separable = [cp for cp in cps if cp["separability"] and cp["separability"]["separable"]]
        assert separable
        for cp in separable:
            assert cp["replay_pass"] is True
            assert cp["replay"] <= cp["separability"]["L_star"]
        # before the swap layer the checkpoints carry no design-gate fields
        for cp in v["tensors"]["hidden"]["checkpoints"][:layer]:
            assert cp["separability"] is None and cp["verdict"] == "INFO"
        assert v["isolation"]["max_rel"] <= qwen4_goldens.ISOLATION_REL
        assert all(e["c"] is not None for e in v["tensors"]["router"]["layers"])


def test_the_summary_passes_with_its_design_gate(live, art):
    faithful, dumps, traces, verdicts = live
    rc, summary = _summary(art, faithful, dumps, traces, verdicts)
    assert rc == 0 and summary["verdict"] == "PASS" and summary["first_failure"] is None
    assert summary["design_gate"]["pass"] is True and summary["design_gate"]["separable"]
    assert list(summary["dumps"]) == [faithful] + [f"dump-bf16-swap-{l}" for l in LAYERS]
    assert summary["dumps"][faithful]["role"] == "faithful"
    assert isinstance(summary["torch_blocked"], bool) and "torch_imported" in summary
    assert set(summary["traces"]) == set(dumps)
    assert summary["exit_code"] == 0 and summary["rc"] == 0


def test_the_inert_control_is_info_with_zero_isolation(art, spec, tmp_path_factory):
    ids = MODEL_PROMPT[:1]
    base = tmp_path_factory.mktemp("goldens-judge-inert-dumps")
    faithful_dir = stub_dump(art, ids, base / "dump-bf16-faithful", dtype="bfloat16")
    faithful_dump = qwen4_parity.load_dump(faithful_dir, spec, dtype="bfloat16",
                                           artifact_dir=art["dir"])
    free = sorted(set(range(spec.num_experts)) - set(int(e) for e in faithful_dump.router[1, 0]))
    stub_dump(art, ids, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=_swap_cls(1, free[0], free[1]), control=_control(1, free[0], free[1]))
    stub_dump(art, ids, base / "dump-bf16-swap-0", dtype="bfloat16",
              weights_cls=_swap_cls(0, int(faithful_dump.router[0, 0, 0]), free[0]),
              control=_control(0, int(faithful_dump.router[0, 0, 0]), free[0]))
    faithful, dumps, traces = _traces(art, spec, base, ids, tmp_path_factory, "inert")
    verdicts = _judge_all(spec, faithful, dumps, traces)
    inert = verdicts["dump-bf16-swap-1"]
    assert inert["verdict"] == "INFO" and inert["first_failure"] is None
    assert inert["live"]["oracle"] is False and inert["live"]["engine"] is False
    assert inert["isolation"]["max_rel"] == 0.0 and inert["isolation"]["router_equal"]
    assert all(cp["verdict"] != "PASS" for cp in inert["tensors"]["hidden"]["checkpoints"])
    rc, summary = qwen4_goldens.summarize(
        verdicts, faithful, ids=ids, artifact_manifest_sha256="x",
        traces={n: {"manifest_sha256": t["manifest_sha256"], "torch_blocked": True}
                for n, t in traces.items()},
        runtime={"torch_blocked": True, "wall_s": 0.0})
    assert rc == 0 and summary["verdict"] == "PASS", (summary["first_failure"],
                                                      {n: v["verdict"] for n, v in
                                                       verdicts.items()})
    assert summary["dumps"]["dump-bf16-swap-1"]["verdict"] == "INFO"


def _copy_dumps(src_root, dst_root, names):
    for name in names:
        shutil.copytree(Path(src_root) / name, Path(dst_root) / name)


def test_a_shifted_faithful_fails_at_hidden_1_and_leads_the_summary(art, spec, live,
                                                                    live_root,
                                                                    tmp_path_factory):
    faithful, dumps, traces, verdicts = live
    base = tmp_path_factory.mktemp("goldens-judge-shift-dumps")
    stub_dump(art, MODEL_PROMPT, base / "dump-bf16-faithful", dtype="bfloat16", shift=(1, 0.5))
    _copy_dumps(live_root, base, ["dump-bf16-swap-0", "dump-bf16-swap-1"])
    # a failing control as well: its layer-1 affected rows scaled by 1.3 (see the next test)
    sdumps = qwen4_goldens.discover_dumps(base, spec, artifact_dir=art["dir"],
                                          ids=MODEL_PROMPT)[1]
    strace = {n: traces[n] for n in sdumps}
    v = _judge_all(spec, faithful, sdumps, strace)
    assert v[faithful]["verdict"] == "FAIL" and v[faithful]["first_failure"] == "hidden.1"
    rc, summary = _summary(art, faithful, sdumps, strace, v)
    assert rc == 1 and summary["verdict"] == "FAIL"
    assert summary["first_failure"] == f"{faithful}:hidden.1"


def _scale_affected_rows(root, name, layer, scale):
    path = Path(root) / name
    faithful_router = np.load(Path(root) / "dump-bf16-faithful" / "router.npy")
    rows = sorted(int(t) for t in np.nonzero(
        np.isin(faithful_router[layer], (0, 1)).any(axis=1))[0])
    hidden = np.load(path / "hidden.npy")
    hidden[layer][rows] *= scale
    np.save(path / "hidden.npy", hidden)


def test_scaled_affected_rows_fail_the_replay(art, spec, live, live_root, tmp_path_factory):
    faithful, dumps, traces, verdicts = live
    base = tmp_path_factory.mktemp("goldens-judge-scaled-dumps")
    _copy_dumps(live_root, base, ["dump-bf16-faithful", "dump-bf16-swap-1"])
    _scale_affected_rows(base, "dump-bf16-swap-1", 1, 1.3)
    sdumps = qwen4_goldens.discover_dumps(base, spec, artifact_dir=art["dir"],
                                          ids=MODEL_PROMPT)[1]
    strace = {n: traces[n] for n in sdumps}
    v = _judge_all(spec, faithful, sdumps, strace)["dump-bf16-swap-1"]
    assert v["verdict"] == "FAIL" and v["first_failure"] == "hidden.1"
    cp = v["tensors"]["hidden"]["checkpoints"][1]
    assert cp["replay_pass"] is False and cp["separability"]["separable"] is True
    assert cp["verdict"] == "FAIL"


def test_a_rolled_engine_router_fails_at_router_0(live, spec):
    faithful, dumps, traces, verdicts = live
    rolled = dict(traces[faithful])
    router = np.array(rolled["router"], copy=True)
    router[0] = np.roll(router[0], 3, axis=0)
    rolled["router"] = router
    v = qwen4_goldens.judge_dump(faithful, dumps[faithful], dumps[faithful], rolled,
                                 traces[faithful], None, spec)
    assert v["verdict"] == "FAIL" and v["first_failure"] == "router.0"
    assert v["tensors"]["router"]["layers"][0]["pass"] is False


def test_a_kl_failure_is_named_and_argmax_never_fails(live, spec):
    faithful, dumps, traces, verdicts = live
    broken = dict(traces[faithful])
    logits = np.array(broken["logits"], copy=True)
    logits[0] = logits[0][::-1] * 5.0
    broken["logits"] = logits
    v = qwen4_goldens.judge_dump(faithful, dumps[faithful], dumps[faithful], broken,
                                 traces[faithful], None, spec)
    assert v["verdict"] == "FAIL"
    assert v["first_failure"] in ("logits", "logits.kl")
    assert v["tensors"]["logits"]["stats"]["kl_max"] > qwen4_goldens.KL_MAX_CEILING


def test_a_swap_replay_that_leaks_outside_the_affected_rows_fails_isolation(live, spec):
    faithful, dumps, traces, verdicts = live
    name = "dump-bf16-swap-1"
    layer = 1
    clean = verdicts[name]["isolation"]
    assert clean["pass"] is True and clean["router_equal"] is True
    engine_affected = set(verdicts[name]["live"]["engine_affected"])
    outside = [t for t in range(traces[name]["hidden"][layer].shape[0])
               if t not in engine_affected]
    assert outside and engine_affected
    leaky = dict(traces[name])
    hidden = np.array(traces[name]["hidden"], copy=True)
    hidden[layer][outside[0]] *= 1.0 + 1e-9
    leaky["hidden"] = hidden
    consistency = qwen4_goldens.control_consistency(dumps[faithful], dumps[name])
    v = qwen4_goldens.judge_dump(name, dumps[name], dumps[faithful], leaky,
                                 traces[faithful], consistency, spec)
    assert v["verdict"] == "FAIL" and v["first_failure"] == "isolation"
    assert v["isolation"]["pass"] is False and v["isolation"]["router_equal"] is True
    assert qwen4_goldens.ISOLATION_REL < v["isolation"]["max_rel"] < 1e-6


def test_a_kl_only_failure_with_the_envelope_passing_is_named_logits_kl(live, spec):
    faithful, dumps, traces, verdicts = live
    vocab = dumps[faithful].logits.shape[1]
    oracle_logits = np.full(dumps[faithful].logits.shape, 1000.0)
    oracle_logits[0] = 0.0
    oracle_logits[0, 0] = 10.0  # one peaked row: the engine flattens it, the others agree
    oracle = dataclasses.replace(dumps[faithful], logits=oracle_logits.astype(np.float32))
    broken = dict(traces[faithful])
    logits = np.array(oracle_logits, copy=True)
    logits[0] = 0.0
    broken["logits"] = logits
    v = qwen4_goldens.judge_dump(faithful, oracle, oracle, broken, traces[faithful], None, spec)
    cp = v["tensors"]["logits"]
    assert vocab > 2 and cp["pass"] is True and cp["replay_pass"] is None
    assert cp["stats"]["kl_pass"] is False
    assert cp["stats"]["kl_max"] > qwen4_goldens.KL_MAX_CEILING
    assert v["tensors"]["hidden"]["first_failure"] is None
    assert v["tensors"]["mixer"]["first_failure"] is None
    assert v["tensors"]["router"]["verdict"] == "PASS"
    assert v["verdict"] == "FAIL" and v["first_failure"] == "logits.kl"
    assert v["tensors"]["logits"]["first_failure"] == "logits.kl"


def test_an_unreachable_design_gate_turns_every_control_info(live, art, monkeypatch):
    faithful, dumps, traces, _ = live
    monkeypatch.setattr(qwen4_goldens, "SEP_S", 1e9)
    verdicts = _judge_all(tiny_model_spec(), faithful, dumps, traces)
    for layer in LAYERS:
        assert verdicts[f"dump-bf16-swap-{layer}"]["verdict"] == "INFO"
    rc, summary = _summary(art, faithful, dumps, traces, verdicts)
    assert rc == 1 and summary["verdict"] == "FAIL"
    assert summary["first_failure"] == "design_gate"
    assert summary["design_gate"]["pass"] is False and summary["design_gate"]["separable"] == []


def test_the_outputs_are_strict_json_and_sha256sums_verify(live, art, tmp_path):
    faithful, dumps, traces, verdicts = live
    rc, summary = _summary(art, faithful, dumps, traces, verdicts)
    (tmp_path / "trace-note.txt").write_text("a file the manifest must also list")
    digest = qwen4_goldens.write_outputs(tmp_path, verdicts, summary)
    verdict_file = tmp_path / "verdict.json"
    assert hashlib.sha256(verdict_file.read_bytes()).hexdigest() == digest

    def forbid(constant):
        raise AssertionError(f"non-strict JSON constant {constant}")

    root = json.loads(verdict_file.read_text(), parse_constant=forbid)
    for name in verdicts:
        per_dump = tmp_path / f"verdict-{name}.json"
        json.loads(per_dump.read_text(), parse_constant=forbid)
        assert root["dumps"][name]["verdict_sha256"] == hashlib.sha256(
            per_dump.read_bytes()).hexdigest()
    lines = (tmp_path / "SHA256SUMS").read_text().splitlines()
    listed = {}
    for line in lines:
        sha, rel = line.split("  ", 1)
        listed[rel] = sha
    assert "SHA256SUMS" not in listed and "trace-note.txt" in listed
    assert "verdict.json" in listed
    assert [l.split("  ", 1)[1] for l in lines] == sorted(listed)
    for rel, sha in listed.items():
        assert hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest() == sha
    assert not list(tmp_path.glob("*.part"))


def test_a_nan_or_a_residual_part_directory_is_refused(live, art, tmp_path):
    faithful, dumps, traces, verdicts = live
    rc, summary = _summary(art, faithful, dumps, traces, verdicts)
    bad = json.loads(json.dumps(verdicts))
    bad[faithful]["tensors"]["mixer"]["s"] = float("nan")
    with pytest.raises(qwen4_goldens.GoldensInputError, match="strict JSON"):
        qwen4_goldens.write_outputs(tmp_path, bad, summary)
    (tmp_path / "trace-dump-bf16-x.part").mkdir()
    with pytest.raises(qwen4_goldens.GoldensInputError, match=r"\.part"):
        qwen4_goldens.write_outputs(tmp_path, verdicts, summary)


@pytest.mark.parametrize("leftover", ["verdict.json.part", "verdict-dump-bf16-x.json.part",
                                      "SHA256SUMS.part", "sub/trace-x.part"])
def test_any_residual_part_entry_is_refused_and_nothing_is_written(live, art, tmp_path,
                                                                    leftover):
    faithful, dumps, traces, verdicts = live
    rc, summary = _summary(art, faithful, dumps, traces, verdicts)
    path = tmp_path / leftover
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("orphan")
    with pytest.raises(qwen4_goldens.GoldensInputError, match=r"\.part"):
        qwen4_goldens.write_outputs(tmp_path, verdicts, summary)
    assert not (tmp_path / "verdict.json").exists() and not (tmp_path / "SHA256SUMS").exists()

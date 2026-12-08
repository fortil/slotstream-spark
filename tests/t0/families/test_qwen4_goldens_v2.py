"""Tests of the parity31-real-v2 amendment on the tiny fixture: the pinned-router view (step 1),
the dual-track judge (step 2) and the `compare-v2` CLI (step 3)."""
import json
from pathlib import Path

import numpy as np
import pytest

import slotstream_spark.model.families.qwen4_goldens as qwen4_goldens
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from stub_qwen4_oracle import SwappedExperts, stub_dump
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec

FAITHFUL = "dump-bf16-faithful"
SWAP1 = "dump-bf16-swap-1"
IDENTITY_BOUND = 1e-12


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


def _open_view(art, spec, cls=qwen4_goldens.SwapView):
    return cls.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True,
                    cache_residents=False, expert_cache_records=len(MODEL_PROMPT) * spec.top_k)


def _free_trace(art, spec, swap=None):
    """The engine's own free forward over MODEL_PROMPT, with every router logits row recorded
    (layer-major, token-minor, the order `_mlp_layer` calls `ops.router_topk`)."""
    view = _open_view(art, spec)
    view.swap = swap
    engine = Qwen4RefEngine(view)
    seen: list = []
    real = ops.router_topk

    def spy(logits, k):
        seen.append(np.array(logits, dtype=np.float64))
        return real(logits, k)

    ops.router_topk = spy
    try:
        _, trace = engine.prefill(list(MODEL_PROMPT), capture=True)
    finally:
        ops.router_topk = real
        engine.close()
    return trace, seen


def _pinned_trace(art, spec, pins, *, swap=None, cls=qwen4_goldens.SwapView):
    view = _open_view(art, spec, cls)
    view.swap = swap
    engine = qwen4_goldens.PinnedRouterView(view, pins)
    try:
        _, trace = engine.prefill(list(MODEL_PROMPT), capture=True)
    finally:
        engine.close()
    return trace


def _worst(a, b):
    return float(qwen4_goldens.row_rel(np.asarray(a), np.asarray(b)).max())


@pytest.fixture(scope="module")
def free(art, spec):
    trace, seen = _free_trace(art, spec)
    return trace, seen, np.stack(trace.router)


@pytest.fixture(scope="module")
def dumps_dir(tmp_path_factory, art):
    base = tmp_path_factory.mktemp("v2-dumps")
    stub_dump(art, MODEL_PROMPT, base / FAITHFUL, dtype="bfloat16")
    stub_dump(art, MODEL_PROMPT, base / SWAP1, dtype="bfloat16", weights_cls=_swap_cls(1),
              control=_control(1))
    return base


@pytest.fixture(scope="module")
def dumps(dumps_dir, art, spec):
    return qwen4_goldens.discover_dumps(dumps_dir, spec, artifact_dir=art["dir"],
                                        ids=MODEL_PROMPT)


# --- step 1: the pinned router view ------------------------------------------------------------

def test_pinning_the_engines_own_selection_reproduces_the_free_trace(art, spec, free):
    trace, _, pins = free
    pinned = _pinned_trace(art, spec, pins)
    for l in range(spec.num_layers):
        assert _worst(pinned.hidden[l], trace.hidden[l]) <= IDENTITY_BOUND
    assert _worst(pinned.mixer, trace.mixer) <= IDENTITY_BOUND
    assert _worst(pinned.logits, trace.logits) <= IDENTITY_BOUND
    assert np.array_equal(np.stack(pinned.router), pins)


def test_a_flipped_pin_is_renormalized_over_the_pinned_ids(art, spec, free, monkeypatch):
    trace, seen, pins = free
    layer, token = 1, 4
    row = seen[layer * len(MODEL_PROMPT) + token]
    order = np.argsort(-(np.exp(row - row.max()) / np.exp(row - row.max()).sum()),
                       kind="stable")
    outside = int(order[spec.top_k])
    flipped = pins.copy()
    victim = int(order[spec.top_k - 1])
    ids = flipped[layer, token].tolist()
    assert victim in ids and outside not in ids
    ids[ids.index(victim)] = outside
    flipped[layer, token] = np.sort(np.array(ids))

    calls: list = []
    real = ops.moe_combine

    def spy(outputs, ids_k, weights_k):
        calls.append((np.array(ids_k), np.array(weights_k)))
        return real(outputs, ids_k, weights_k)

    monkeypatch.setattr(ops, "moe_combine", spy)
    pinned = _pinned_trace(art, spec, flipped)
    monkeypatch.undo()

    assert len(calls) == spec.num_layers * len(MODEL_PROMPT)
    for index, (ids_k, weights_k) in enumerate(calls):
        l, t = divmod(index, len(MODEL_PROMPT))
        if l > layer:
            continue   # past the flip the inputs of the router differ from the free run
        logits = seen[index]
        e = np.exp(logits[ids_k] - logits.max())
        hand = e / e.sum()
        assert np.array_equal(np.sort(ids_k), flipped[l, t])
        assert np.max(np.abs(weights_k - hand)) <= 1e-12, (l, t)
    # earlier layers equal the free trace; the flipped layer differs only at the flipped token
    assert _worst(pinned.hidden[0], trace.hidden[0]) <= IDENTITY_BOUND
    rows = [t for t in range(len(MODEL_PROMPT)) if t != token]
    assert _worst(np.asarray(pinned.hidden[layer])[rows],
                  np.asarray(trace.hidden[layer])[rows]) <= IDENTITY_BOUND
    flipped_row = qwen4_goldens.row_rel(np.asarray(pinned.hidden[layer]),
                                        np.asarray(trace.hidden[layer]))[token]
    assert flipped_row > 1e-6


def test_the_constructor_refuses_bad_pins(art, spec, free):
    _, _, pins = free
    view = _open_view(art, spec)
    try:
        refuse = qwen4_goldens.GoldensInputError
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, pins[:, :, :1])
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, pins[:-1])
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, pins.astype(np.float64))
        too_big = pins.copy()
        too_big[0, 0, 0] = spec.num_experts
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, too_big)
        negative = pins.copy()
        negative[0, 0, 0] = -1
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, negative)
        repeated = pins.copy()
        repeated[1, 2, :] = repeated[1, 2, 0]
        with pytest.raises(refuse):
            qwen4_goldens.PinnedRouterView(view, repeated)
        short = qwen4_goldens.PinnedRouterView(view, pins[:, :3])
        with pytest.raises(refuse):
            short.prefill(list(MODEL_PROMPT))
    finally:
        view.close()


def test_a_poisoned_expert_weight_moves_the_pinned_logits(art, spec, free):
    trace, _, pins = free
    used = int(pins[0, 0, 0])

    class Poisoned(qwen4_goldens.SwapView):
        def expert(self, layer, e):
            rec = dict(super().expert(layer, e))
            if int(layer) == 0 and int(e) == used:
                rec["down"] = np.asarray(rec["down"]) * 1.5
            return rec

    pinned = _pinned_trace(art, spec, pins, cls=Poisoned)
    assert _worst(pinned.logits, trace.logits) > 1e-6


def test_trace_dumps_pins_mode_records_the_pins_and_sets_the_swap(tmp_path, art, spec, dumps,
                                                                    dumps_dir):
    faithful, by_name = dumps
    names = list(by_name)
    pins = {n: np.asarray(by_name[n].router).astype(np.int64) for n in names}
    out = tmp_path / "out"
    infos = qwen4_goldens.trace_dumps(
        art["dir"], by_name, names, spec, out, dumps_dir=dumps_dir,
        chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True, pins=pins)
    assert set(infos) == set(names)
    seen_labels = []
    for name in names:
        got = qwen4_goldens.read_trace(out, f"pinned-{name}", dumps_dir / name,
                                       ids=MODEL_PROMPT, artifact_dir=art["dir"], spec=spec)
        assert np.array_equal(got["router"], pins[name])
        assert got["manifest"]["pinned_router_sha256"]
        seen_labels.append(got["manifest"]["dump"])
    assert seen_labels == [f"pinned-{n}" for n in names]
    # the control's pinned forward equals the pinned forward of a stub swapping the same pair,
    # and differs from the no-swap pinned forward
    got = qwen4_goldens.read_trace(out, f"pinned-{SWAP1}", dumps_dir / SWAP1, ids=MODEL_PROMPT,
                                   artifact_dir=art["dir"], spec=spec)
    stub_pinned = _pinned_trace(art, spec, pins[SWAP1], cls=_swap_cls(1))
    assert _worst(got["logits"], stub_pinned.logits) <= IDENTITY_BOUND
    assert _worst(got["hidden"][1], stub_pinned.hidden[1]) <= IDENTITY_BOUND
    no_swap = _pinned_trace(art, spec, pins[SWAP1])
    assert _worst(got["logits"], no_swap.logits) > 1e-6


def test_the_free_mode_is_unchanged_and_writes_no_pin_key(tmp_path, art, spec, dumps,
                                                           dumps_dir, free):
    faithful, by_name = dumps
    out = tmp_path / "out"
    qwen4_goldens.trace_dumps(art["dir"], by_name, [faithful], spec, out, dumps_dir=dumps_dir,
                              chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    got = qwen4_goldens.read_trace(out, faithful, dumps_dir / faithful, ids=MODEL_PROMPT,
                                   artifact_dir=art["dir"], spec=spec)
    trace = free[0]
    assert "pinned_router_sha256" not in got["manifest"]
    assert np.array_equal(got["logits"], trace.logits)
    assert np.array_equal(got["hidden"], np.stack(trace.hidden))
    assert np.array_equal(got["router"], np.stack(trace.router))
    with pytest.raises(qwen4_goldens.GoldensInputError):
        qwen4_goldens.trace_dumps(art["dir"], by_name, [faithful], spec, tmp_path / "o2",
                                  dumps_dir=dumps_dir, chunk_bytes=MODEL_CHUNK_BYTES,
                                  allow_buffered=True, pins={})


# --- step 2: the dual-track judge, the v2 constants and `summarize_v2` ---------------------------

import contextlib   # noqa: E402
import copy   # noqa: E402
import types   # noqa: E402

FLIP_IDS = [22, 88, 12]   # layer 0 routes every token to experts (2, 3) in the engine


def _flip_patch(layer, token, n_tokens):
    """A `stub_dump` patch: at one (layer, token) the oracle takes the (k+1)-th ranked expert in
    place of its k-th, weights renormalized over the new ids (a routing selection flip)."""
    @contextlib.contextmanager
    def patch():
        real = ops.router_topk
        calls = [0]

        def flipped(logits, k):
            index = calls[0]
            calls[0] += 1
            ids, weights = real(logits, k)
            if index == layer * n_tokens + token:
                lg = np.asarray(logits, dtype=np.float64)
                p = np.exp(lg - lg.max())
                p /= p.sum()
                order = np.argsort(-p, kind="stable")
                ids = ids.copy()
                ids[k - 1] = order[k]
                weights = p[ids] / p[ids].sum()
            return ids, weights

        ops.router_topk = flipped
        try:
            yield
        finally:
            ops.router_topk = real
    return patch


@pytest.fixture(scope="module")
def flip_root(tmp_path_factory, art):
    """The failure mode of the first DR2 run on the tiny fixture: the oracle flips one routing
    selection at (layer 0, token 0) in every dump; the swap control (layer 0, experts 0 and 1)
    is live in the oracle only at that token and inert in the engine's own free routing."""
    base = tmp_path_factory.mktemp("v2-flip-dumps")
    patch = _flip_patch(0, 0, len(FLIP_IDS))
    stub_dump(art, FLIP_IDS, base / FAITHFUL, dtype="bfloat16", patch=patch)
    stub_dump(art, FLIP_IDS, base / "dump-bf16-swap-0", dtype="bfloat16",
              weights_cls=_swap_cls(0), control=_control(0), patch=patch)
    return base


def _arrays(trace, router=None):
    return {"logits": np.asarray(trace.logits), "hidden": np.stack(trace.hidden),
            "mixer": np.asarray(trace.mixer),
            "router": np.stack(trace.router) if router is None else router}


def _tracks(art, spec, dumps, ids, cls=qwen4_goldens.SwapView, pins=None):
    """In-memory free and pinned traces of every dump (the engine of `cls`)."""
    free_traces, pinned_traces = {}, {}
    for name, dump in dumps.items():
        swap = qwen4_goldens._swap_of(dump.meta["control"])
        view = _open_view(art, spec, cls)
        view.swap = swap
        engine = Qwen4RefEngine(view)
        try:
            _, trace = engine.prefill(list(ids), capture=True)
        finally:
            engine.close()
        free_traces[name] = _arrays(trace)
        pin = np.asarray(dump.router).astype(np.int64) if pins is None else pins[name]
        view = _open_view(art, spec, cls)
        view.swap = swap
        engine = qwen4_goldens.PinnedRouterView(view, pin)
        try:
            _, trace = engine.prefill(list(ids), capture=True)
        finally:
            engine.close()
        pinned_traces[name] = _arrays(trace, router=pin)
    return free_traces, pinned_traces


def _judge_v2(spec, faithful, dumps, free_traces, pinned_traces):
    verdicts = {}
    for name, dump in dumps.items():
        consistency = (None if name == faithful else
                       qwen4_goldens.control_consistency(dumps[faithful], dump))
        verdicts[name] = qwen4_goldens.judge_dump_v2(
            name, dump, dumps[faithful], free_traces[name], free_traces[faithful],
            pinned_traces[name], pinned_traces[faithful], consistency, spec)
    return verdicts


@pytest.fixture(scope="module")
def flip(art, spec, flip_root):
    faithful, dumps = qwen4_goldens.discover_dumps(flip_root, spec, artifact_dir=art["dir"],
                                                   ids=FLIP_IDS)
    free_traces, pinned_traces = _tracks(art, spec, dumps, FLIP_IDS)
    verdicts = _judge_v2(spec, faithful, dumps, free_traces, pinned_traces)
    return faithful, dumps, free_traces, pinned_traces, verdicts


def test_the_v2_constants_are_new_and_the_v1_ones_are_unchanged():
    assert qwen4_goldens.RULE_ID_V2 == "parity31-real-v2"
    assert qwen4_goldens.VERDICT_FORMAT_V2 == "qwen4-goldens-verdict-v2"
    assert qwen4_goldens.SUMMARY_FORMAT_V2 == "qwen4-goldens-summary-v2"
    assert qwen4_goldens.RULE_ID == "parity31-real-v1"
    assert qwen4_goldens.VERDICT_FORMAT == "qwen4-goldens-verdict-v1"
    assert qwen4_goldens.SUMMARY_FORMAT == "qwen4-goldens-summary-v1"
    assert qwen4_goldens.constants_v2() == {**qwen4_goldens.constants(),
                                            "rule": "parity31-real-v2"}
    assert "pin" in qwen4_goldens.RULE_V2 and "INFO" in qwen4_goldens.RULE_V2


def test_a_routing_flip_passes_the_free_track_and_the_pinned_envelope(flip):
    faithful, dumps, free_traces, pinned_traces, verdicts = flip
    # the oracle really flipped: the engine's free route differs from the dump's at token 0
    assert not np.array_equal(free_traces[faithful]["router"], dumps[faithful].router)
    for name, v in verdicts.items():
        assert v["format"] == qwen4_goldens.VERDICT_FORMAT_V2
        assert v["rule"] == "parity31-real-v2" and v["pin"]["pass"], (name, v["first_failure"])
        assert v["free"]["verdict"] == "PASS" and v["pinned"]["verdict"] == "PASS", \
            (name, v["first_failure"])
        assert v["verdict"] in ("PASS", "INFO") and v["first_failure"] is None
        # the free track keeps the hidden measurements as INFO
        for cp in v["free"]["tensors"]["hidden"]["checkpoints"]:
            assert cp["verdict"] == "INFO" and cp["binding"] is False
        assert v["free"]["tensors"]["mixer"]["verdict"] == "INFO"
        assert "router" not in v["pinned"]["tensors"]
        for e in v["free"]["tensors"]["router"]["layers"]:
            assert e["pass"], (name, e)
    assert verdicts[faithful]["verdict"] == "PASS"
    control = verdicts["dump-bf16-swap-0"]
    assert control["verdict"] == "PASS"
    assert any(cp["separability"] and cp["separability"]["separable"]
               for cp in control["pinned"]["tensors"]["hidden"]["checkpoints"])
    assert control["pinned"]["tensors"]["hidden"]["checkpoints"][0]["replay_pass"] is True


def test_the_oracle_live_engine_inert_control_takes_the_swap_reach_branch(flip, spec):
    faithful, dumps, free_traces, pinned_traces, verdicts = flip
    v = verdicts["dump-bf16-swap-0"]
    assert v["live"]["oracle"] is True and v["live"]["affected"] == [0]
    assert v["live"]["free_engine"] is False and v["live"]["free_engine_affected"] == []
    assert v["live"]["engine"] is True and v["live"]["engine_affected"] == [0]
    # free track: the inert branch (every checkpoint equal), pinned track: the swap-reach branch
    assert v["free"]["isolation"]["pass"] and v["free"]["isolation"]["max_rel"] == 0.0
    assert v["pinned"]["isolation"]["pass"]
    assert v["pinned"]["isolation"]["checked_rows"] < v["free"]["isolation"]["checked_rows"]
    # a pinned trace whose router is the engine's own top-k, not the pins, fails `pin`
    wrong = dict(pinned_traces["dump-bf16-swap-0"], router=free_traces["dump-bf16-swap-0"]["router"])
    bad = qwen4_goldens.judge_dump_v2(
        "dump-bf16-swap-0", dumps["dump-bf16-swap-0"], dumps[faithful],
        free_traces["dump-bf16-swap-0"], free_traces[faithful], wrong, pinned_traces[faithful],
        qwen4_goldens.control_consistency(dumps[faithful], dumps["dump-bf16-swap-0"]), spec)
    assert bad["verdict"] == "FAIL" and bad["first_failure"] == "pin"
    assert bad["pin"]["trace_equal"] is False


def test_a_control_pinned_with_the_faithfuls_route_fails_pin(flip, spec):
    faithful, dumps, free_traces, pinned_traces, verdicts = flip
    name = "dump-bf16-swap-0"
    assert not np.array_equal(dumps[name].router, dumps[faithful].router)
    wrong = dict(pinned_traces[name], router=np.asarray(dumps[faithful].router).astype(np.int64))
    bad = qwen4_goldens.judge_dump_v2(
        name, dumps[name], dumps[faithful], free_traces[name], free_traces[faithful], wrong,
        pinned_traces[faithful], qwen4_goldens.control_consistency(dumps[faithful], dumps[name]),
        spec)
    assert bad["verdict"] == "FAIL" and bad["first_failure"] == "pin"


def test_a_poisoned_expert_is_caught_by_the_pinned_envelope(art, spec, flip):
    faithful, dumps, _, _, _ = flip
    used = int(np.asarray(dumps[faithful].router)[0, 1, 0])

    class Poisoned(qwen4_goldens.SwapView):
        def expert(self, layer, e):
            rec = dict(super().expert(layer, e))
            if int(layer) == 0 and int(e) == used:
                rec["down"] = np.zeros_like(np.asarray(rec["down"]))
            return rec

    free_traces, pinned_traces = _tracks(art, spec, dumps, FLIP_IDS, cls=Poisoned)
    verdicts = _judge_v2(spec, faithful, dumps, free_traces, pinned_traces)
    v = verdicts[faithful]
    assert v["verdict"] == "FAIL"
    assert v["pinned"]["verdict"] == "FAIL"
    assert v["pinned"]["first_failure"].startswith("hidden.")
    # the free INFO label did not hide it: the pinned track carries the failure
    assert v["free"]["tensors"]["hidden"]["verdict"] == "INFO"
    assert v["first_failure"] in (f"pinned.{v['pinned']['first_failure']}",) or \
        v["first_failure"].startswith("free.")


def test_an_inert_control_is_info_with_its_isolation_proof(art, spec, tmp_path):
    ids = MODEL_PROMPT[:1]
    base = tmp_path / "inert-dumps"
    faithful_dir = stub_dump(art, ids, base / FAITHFUL, dtype="bfloat16")
    from slotstream_spark.model.families import qwen4_parity
    f = qwen4_parity.load_dump(faithful_dir, spec, dtype="bfloat16", artifact_dir=art["dir"])
    free1 = sorted(set(range(spec.num_experts)) - set(int(e) for e in f.router[1, 0]))
    stub_dump(art, ids, base / "dump-bf16-swap-1", dtype="bfloat16",
              weights_cls=_swap_cls(1, free1[0], free1[1]),
              control=_control(1, free1[0], free1[1]))
    faithful, dumps = qwen4_goldens.discover_dumps(base, spec, artifact_dir=art["dir"], ids=ids)
    free_traces, pinned_traces = _tracks(art, spec, dumps, ids)
    verdicts = _judge_v2(spec, faithful, dumps, free_traces, pinned_traces)
    v = verdicts["dump-bf16-swap-1"]
    assert v["verdict"] == "INFO" and v["first_failure"] is None
    assert v["live"]["oracle"] is False
    assert v["free"]["isolation"]["pass"] and v["pinned"]["isolation"]["pass"]
    assert v["free"]["isolation"]["router_equal"] and v["pinned"]["isolation"]["router_equal"]


def test_the_design_gate_passes_and_an_inflated_bar_turns_it_into_design_gate(
        flip, art, monkeypatch):
    faithful, dumps, free_traces, pinned_traces, verdicts = flip
    rc, summary = qwen4_goldens.summarize_v2(
        verdicts, faithful, ids=FLIP_IDS, artifact_manifest_sha256="0" * 64,
        traces={n: {"manifest_sha256": "a" * 64, "torch_blocked": True} for n in verdicts},
        pinned_traces={n: {"manifest_sha256": "b" * 64, "torch_blocked": True} for n in verdicts},
        free_trace_source={n: "as-given" for n in verdicts},
        runtime={"torch_blocked": True, "wall_s": 1.0})
    assert rc == 0 and summary["verdict"] == "PASS" and summary["design_gate"]["pass"]
    assert summary["design_gate"]["separable"]
    # an inflated separability bar leaves no separable checkpoint: the control is INFO
    monkeypatch.setattr(qwen4_goldens, "SEP_S", 1e9)
    spec_ = tiny_model_spec()
    inflated = _judge_v2(spec_, faithful, dumps, free_traces, pinned_traces)
    rc, summary = qwen4_goldens.summarize_v2(
        inflated, faithful, ids=FLIP_IDS, artifact_manifest_sha256="0" * 64,
        traces={n: {"manifest_sha256": "a" * 64, "torch_blocked": True} for n in inflated},
        pinned_traces={n: {"manifest_sha256": "b" * 64, "torch_blocked": True} for n in inflated},
        free_trace_source={}, runtime={"torch_blocked": True, "wall_s": 1.0})
    assert rc == 1 and summary["first_failure"] == "design_gate"
    assert summary["design_gate"]["pass"] is False


def _checkpoint(verdict="PASS"):
    return {"s": 0.0, "pass": True, "verdict": verdict, "separability": None, "c": None,
            "c_token": None, "replay": None, "replay_pass": None}


def _fake_judge(fails_by_track):
    """A stand-in for `judge_dump`: the verdict of one track with exactly the failures listed
    for it ({"isolation", "hidden.1", "mixer", "logits", "logits.kl", "router.2"})."""
    def fake(name, dump, faithful, trace, faithful_trace, consistency, spec):
        fails = fails_by_track[trace["track"]]
        hidden = [_checkpoint() for _ in range(3)]
        hidden_first = next((f for f in fails if f.startswith("hidden.")), None)
        kl_pass = "logits.kl" not in fails
        logits = {**_checkpoint(), "s": 10.0 if "logits" in fails else 0.0,
                  "stats": {"kl_pass": kl_pass},
                  "first_failure": ("logits" if "logits" in fails
                                    else (None if kl_pass else "logits.kl"))}
        if "logits" in fails or not kl_pass:
            logits["pass"] = "logits" not in fails
        router_layers = [{"layer": l, "d": 0.0, "limit": 1.0,
                          "pass": f"router.{l}" not in fails, "min_overlap": 2, "c": None}
                         for l in range(3)]
        return {"role": "control", "isolation": {"pass": "isolation" not in fails,
                                                  "max_rel": 0.0, "checked_rows": 1,
                                                  "router_equal": True, "limit": 1e-12},
                "live": {"oracle": True, "engine": True, "affected": [0],
                         "engine_affected": [0]},
                "tensors": {"hidden": {"checkpoints": hidden, "verdict": "PASS",
                                       "first_failure": hidden_first},
                            "mixer": {**_checkpoint(),
                                      "first_failure": "mixer" if "mixer" in fails else None},
                            "logits": logits,
                            "router": {"layers": router_layers, "verdict": "PASS"}}}
    return fake


def test_the_first_failure_precedence_order(monkeypatch):
    order = [("consistency", None, None), ("pin", None, None),
             ("free.isolation", "free", "isolation"), ("free.router.2", "free", "router.2"),
             ("free.logits.kl", "free", "logits.kl"), ("free.logits", "free", "logits"),
             ("pinned.isolation", "pinned", "isolation"),
             ("pinned.hidden.1", "pinned", "hidden.1"), ("pinned.mixer", "pinned", "mixer"),
             ("pinned.logits", "pinned", "logits"), ("pinned.logits.kl", "pinned", "logits.kl")]
    dump = types.SimpleNamespace(meta={"control": {"layer": 0, "experts": [0, 1]}},
                                 router=np.zeros((3, 1, 2), dtype=np.int64))
    faithful = types.SimpleNamespace(router=dump.router)

    def run(active):
        fails = {"free": set(), "pinned": set()}
        for label, track, item in order:
            if label in active and track:
                fails[track].add(item)
        monkeypatch.setattr(qwen4_goldens, "judge_dump", _fake_judge(fails))
        ok = np.zeros((3, 1, 2), dtype=np.int64)
        bad = ok + 1 if "pin" in active else ok
        cons = {"pass": "consistency" not in active}
        return qwen4_goldens.judge_dump_v2(
            "d", dump, faithful, {"track": "free", "router": ok}, {"track": "free", "router": ok},
            {"track": "pinned", "router": bad}, {"track": "pinned", "router": ok}, cons, None)

    labels = [label for label, _, _ in order]
    for i in range(len(labels)):
        v = run(set(labels[i:]))
        assert v["verdict"] == "FAIL" and v["first_failure"] == labels[i], (i, v["first_failure"])
    # `logits` (envelope) before `logits.kl` inside one track, in both tracks
    assert run({"free.logits.kl", "free.logits"})["first_failure"] == "free.logits.kl"
    assert run({"pinned.logits", "pinned.logits.kl"})["first_failure"] == "pinned.logits"
    assert run(set())["first_failure"] is None


def test_summarize_v2_keys_labels_and_strict_json(flip, tmp_path, art):
    faithful, dumps, free_traces, pinned_traces, verdicts = flip
    rc, summary = qwen4_goldens.summarize_v2(
        verdicts, faithful, ids=FLIP_IDS, artifact_manifest_sha256="0" * 64,
        traces={n: {"manifest_sha256": "a" * 64, "torch_blocked": True} for n in verdicts},
        pinned_traces={n: {"manifest_sha256": "b" * 64, "torch_blocked": True} for n in verdicts},
        free_trace_source={n: "reused-v1" for n in verdicts},
        runtime={"torch_blocked": True, "wall_s": 1.5})
    for key in ("format", "rule", "constants", "verdict", "rc", "exit_code", "first_failure",
                "design_gate", "dumps", "faithful", "ids", "artifact_manifest_sha256", "traces",
                "pinned_traces", "free_trace_source", "torch_blocked", "torch_imported", "numpy",
                "python", "wall_s"):
        assert key in summary, key
    assert summary["format"] == qwen4_goldens.SUMMARY_FORMAT_V2
    assert summary["rule"] == "parity31-real-v2" and summary["torch_blocked"] is True
    assert set(summary["free_trace_source"].values()) == {"reused-v1"}
    for entry in summary["dumps"].values():
        assert {"role", "verdict", "first_failure"} <= set(entry)
    assert list(summary["dumps"]) == [faithful, "dump-bf16-swap-0"]
    out = tmp_path / "out"
    out.mkdir()
    digest = qwen4_goldens.write_outputs(out, verdicts, summary)
    assert len(digest) == 64
    json.loads((out / "verdict.json").read_text())
    for name in verdicts:
        json.loads((out / f"verdict-{name}.json").read_text())
    assert "SHA256SUMS" in {p.name for p in out.iterdir()}
    # a failing dump is labeled with its track
    bad = copy.deepcopy(verdicts)
    bad["dump-bf16-swap-0"]["verdict"] = "FAIL"
    bad["dump-bf16-swap-0"]["first_failure"] = "pinned.hidden.0"
    rc, summary = qwen4_goldens.summarize_v2(
        bad, faithful, ids=FLIP_IDS, artifact_manifest_sha256="0" * 64, traces={},
        pinned_traces={}, free_trace_source={}, runtime={"torch_blocked": True, "wall_s": 0.0})
    assert rc == 1 and summary["first_failure"] == "dump-bf16-swap-0:pinned.hidden.0"


# --- step 3: the `compare-v2` subcommand ------------------------------------------------------

import hashlib   # noqa: E402
import shutil   # noqa: E402
import sys   # noqa: E402

from slotstream_spark.model.families import pack_qwen4   # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))

import goldens_qwen4   # noqa: E402

FLIP_NAMES = [FAITHFUL, "dump-bf16-swap-0"]


@pytest.fixture
def cli(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemAvailable:    67108864 kB\n")
    oom = tmp_path / "oom_score_adj"
    oom.write_text("")
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(FLIP_IDS))

    class Cli:
        pass

    c = Cli()
    c.tmp, c.meminfo, c.oom, c.ids = tmp_path, meminfo, oom, ids

    def args(command, art, dumps, out, *extra, meminfo_path=None):
        return [command, "--artifact", art["dir"], "--dumps", str(dumps), "--ids", str(ids),
                "--out", str(out), "--allow-buffered", "--meminfo",
                str(meminfo_path or meminfo), "--oom-adj-path", str(oom), *extra]

    c.args = args
    return c


def _call(capsys, argv, spec):
    capsys.readouterr()
    rc = goldens_qwen4.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
    lines = [l for l in capsys.readouterr().out.splitlines() if l.strip()]
    assert len(lines) == 1, lines
    payload = json.loads(lines[0])
    assert payload["exit_code"] == rc
    return rc, payload


@pytest.fixture(scope="module")
def flip_free(tmp_path_factory, art, spec, flip_root):
    """The v1-style free traces of the flip dumps, written once through the real trace path."""
    out = tmp_path_factory.mktemp("v2-flip-free")
    faithful, dumps = qwen4_goldens.discover_dumps(flip_root, spec, artifact_dir=art["dir"],
                                                   ids=FLIP_IDS)
    qwen4_goldens.trace_dumps(art["dir"], dumps, list(dumps), spec, out, dumps_dir=flip_root,
                              chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    return out


def _copy_free(flip_free, dest):
    dest.mkdir()
    for d in flip_free.glob("trace-*"):
        shutil.copytree(d, dest / d.name)
    return dest


def _v1_verdict(path, out, names=FLIP_NAMES, wrong=()):
    traces = {n: hashlib.sha256((out / f"trace-{n}" / "trace.json").read_bytes()).hexdigest()
              for n in names}
    for n in wrong:
        traces[n] = "0" * 64
    path.write_text(json.dumps({"traces": traces}))
    return path


def _spy_trace_dumps(monkeypatch):
    calls = []
    real = qwen4_goldens.trace_dumps

    def spy(artifact_dir, dumps, names, *a, **kw):
        calls.append({"names": list(names), "pinned": kw.get("pins") is not None})
        return real(artifact_dir, dumps, names, *a, **kw)

    monkeypatch.setattr(qwen4_goldens, "trace_dumps", spy)
    return calls


def test_compare_v2_rescues_the_flip_that_v1_compare_fails(cli, art, spec, flip_root,
                                                            flip_free, capsys, tmp_path):
    v1_out = _copy_free(flip_free, tmp_path / "out-v1")
    rc, payload = _call(capsys, cli.args("compare", art, flip_root, v1_out), spec)
    assert rc == 1 and payload["verdict"] == "FAIL", payload   # the failure mode is real
    assert payload["first_failure"] == f"{FAITHFUL}:hidden.0"
    v2_out = _copy_free(flip_free, tmp_path / "out-v2")
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, v2_out), spec)
    assert rc == 0 and payload["verdict"] == "PASS", payload
    summary = json.loads((v2_out / "verdict.json").read_text())
    assert summary["rule"] == "parity31-real-v2" and summary["design_gate"]["pass"] is True
    assert "torch_blocked" in summary and "torch_imported" in summary
    assert set(summary["free_trace_source"].values()) == {"as-given"}
    for name in FLIP_NAMES:
        assert (v2_out / f"trace-pinned-{name}" / "trace.json").is_file()
    for line in (v2_out / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        assert hashlib.sha256((v2_out / rel).read_bytes()).hexdigest() == sha
    assert any("trace-pinned-" in l for l in (v2_out / "SHA256SUMS").read_text().splitlines())


def test_reuse_with_the_right_hash_and_retrace_with_the_wrong_one(
        cli, art, spec, flip_root, flip_free, capsys, tmp_path, monkeypatch):
    calls = _spy_trace_dumps(monkeypatch)
    out = _copy_free(flip_free, tmp_path / "out-reuse")
    v1 = _v1_verdict(tmp_path / "v1.json", out)
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out,
                                         "--v1-verdict", str(v1)), spec)
    assert rc == 0, payload
    assert all(c["pinned"] for c in calls) and len(calls) == 1   # no free forward ran
    summary = json.loads((out / "verdict.json").read_text())
    assert set(summary["free_trace_source"].values()) == {"reused-v1"}

    calls.clear()
    out = _copy_free(flip_free, tmp_path / "out-retrace")
    v1 = _v1_verdict(tmp_path / "v1-wrong.json", out, wrong=("dump-bf16-swap-0",))
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out,
                                         "--v1-verdict", str(v1)), spec)
    assert rc == 0, payload
    assert [c["names"] for c in calls if not c["pinned"]] == [["dump-bf16-swap-0"]]
    summary = json.loads((out / "verdict.json").read_text())
    assert summary["free_trace_source"] == {FAITHFUL: "reused-v1",
                                            "dump-bf16-swap-0": "retraced"}


def test_a_run_cut_by_the_guard_resumes_with_the_written_pinned_traces(
        cli, art, spec, flip_root, flip_free, capsys, tmp_path, monkeypatch):
    out = _copy_free(flip_free, tmp_path / "out-resume")
    real = pack_qwen4.MemoryGuard.checkpoint
    seen = []

    def cut(self, stage):
        seen.append(stage)
        if stage.startswith("forward pinned-"):
            raise pack_qwen4.PackCut(f"cut at {stage}")
        return real(self, stage)

    monkeypatch.setattr(pack_qwen4.MemoryGuard, "checkpoint", cut)
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out), spec)
    assert rc == 76 and "error" in payload
    written = sorted(p.name for p in out.glob("trace-pinned-*"))
    assert written == [f"trace-pinned-{FAITHFUL}"]
    assert not (out / "verdict.json").exists() and not list(out.rglob("*.part"))
    monkeypatch.setattr(pack_qwen4.MemoryGuard, "checkpoint", real)
    calls = _spy_trace_dumps(monkeypatch)
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out), spec)
    assert rc == 0, payload
    assert calls == [{"names": ["dump-bf16-swap-0"], "pinned": True}]
    assert (out / "verdict.json").is_file()


def test_the_memory_guard_exits_75_and_76_on_compare_v2(cli, art, spec, flip_root, capsys,
                                                         tmp_path, monkeypatch):
    low = tmp_path / "meminfo-low"
    low.write_text("MemAvailable:     1048576 kB\n")
    out = tmp_path / "out-75"
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out,
                                         meminfo_path=low), spec)
    assert rc == 75 and "error" in payload and not out.exists()

    def cut(self, stage):
        raise pack_qwen4.PackCut(f"cut at {stage}")

    monkeypatch.setattr(pack_qwen4.MemoryGuard, "checkpoint", cut)
    out = tmp_path / "out-76"
    out.mkdir()
    v1 = tmp_path / "v1-empty.json"
    v1.write_text(json.dumps({"traces": {}}))   # nothing to reuse: the free forward runs and is cut
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out,
                                         "--v1-verdict", str(v1)), spec)
    assert rc == 76 and "error" in payload
    assert not list(out.glob("trace-*")) and not (out / "verdict.json").exists()


def test_compare_v2_refuses_an_existing_verdict_and_a_missing_trace(
        cli, art, spec, flip_root, flip_free, capsys, tmp_path):
    out = _copy_free(flip_free, tmp_path / "out-twice")
    rc, _ = _call(capsys, cli.args("compare-v2", art, flip_root, out), spec)
    assert rc == 0
    before = {p.relative_to(out).as_posix() for p in out.rglob("*")}
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out), spec)
    assert rc == 2 and "verdict.json" in payload["error"]
    assert {p.relative_to(out).as_posix() for p in out.rglob("*")} == before
    empty = tmp_path / "out-empty"
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, empty), spec)
    assert rc == 2 and "missing" in payload["error"]


def test_no_tmp_path_appears_in_any_v2_output(cli, art, spec, flip_root, flip_free, capsys,
                                               tmp_path):
    out = _copy_free(flip_free, tmp_path / "out-private")
    v1 = _v1_verdict(tmp_path / "v1-private.json", out)
    rc, payload = _call(capsys, cli.args("compare-v2", art, flip_root, out,
                                         "--v1-verdict", str(v1)), spec)
    assert rc == 0
    root_text = str(tmp_path.parent)
    assert root_text not in json.dumps(payload)
    for path in out.rglob("*.json"):
        if path.parent.name.startswith("trace-") and not path.parent.name.startswith(
                "trace-pinned-"):
            continue   # the free traces are written by the first run, unchanged here
        assert root_text not in path.read_text(), path
    assert root_text not in (out / "SHA256SUMS").read_text()

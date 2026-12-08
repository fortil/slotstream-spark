# SPDX-License-Identifier: Apache-2.0
# Original repo code. The tolerance rule transliterates the repo's pre-registered parity31 rule
# (tools/parity31_limits.py) onto the real-scale goldens comparison; see db/records/decisions/numeric-contract.md.
"""DR2 goldens: the numpy fp64 reference engine replayed against the four real bf16 oracle dumps of the qwen4-mixb-v1 artifact under the pre-registered rule parity31-real-v1, with no fp32 oracle at this scale.

The oracle dumped the artifact's own dequantized weights: its tool opens `Qwen4RefWeights` over
the artifact and copies `iter_oracle_state` into bf16 parameters, so both sides of this
comparison read the same 6-bit g64 expert codes and the quantization error (about 2.2 percent
rms per weight, roughly 20x one bf16 store) cancels exactly; what separates a correct engine
from one that reads a wrong record, piece or scale is bf16 arithmetic alone, which the
predicted envelope `L_k = min(FACTOR * (ALPHA * s_prev + SIGMA1) + MARGIN, CAP)` keeps apart.
Nothing here streams a whole layer: experts go through `Qwen4RefWeights.expert` one record at
a time and residents through the block-wise `matvec`, and no code path calls the layer or chunk
bulk readers or turns the resident cache on. The library is numpy only and never imports a
`tools/` module, because the package must stay importable without `tools/` on the path.
"""
import hashlib
import json
import os
import platform
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_parity
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.pack_qwen4 import atomic_write_json
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights

RULE_ID = "parity31-real-v1"
MARGIN = qwen4_parity.MARGIN
FACTOR = 2.0
ALPHA = 2.0
# The largest one-layer oracle bf16-vs-fp32 spread measured in the repo (sibling layer 0,
# numeric_contract.toml [layer].spread[0]).
SIGMA1 = 0.01144218405171329
# The largest calibrated layer limit the repo has granted (numeric_contract.toml [layer].limits).
CAP = 0.4766341255347895
# The largest calibrated routing limit the repo has granted (numeric_contract.toml [routing].limits).
ROUTER_CAP = 0.27842105263157896
# The logits KL ceiling set for this same 248,320-token vocabulary (numeric_contract.toml).
KL_MAX_CEILING = 1.5
SEP_S = 4.0
SEP_L = 2.0
ISOLATION_REL = 1e-12
RULE = ("envelope L_k = min(FACTOR*(ALPHA*s_prev + SIGMA1) + MARGIN, CAP), PASS iff s_k <= L_k "
        "with s_prev the previous checkpoint's s (0 before layer 0, the last hidden layer before "
        "the mixer, the mixer before the logits); controls: c = max_t r_t(control, faithful) at "
        "token t*, s* = r_t*(faithful engine, faithful), L* = FACTOR*s* + MARGIN, separable iff "
        "c >= SEP_S*s* and c >= SEP_L*L*, binding replay r_t*(engine, control) <= L*; router "
        "d_l = 1 - mean_t |S_engine & S_dump|/top_k <= ROUTER_CAP; logits KL(dump -> engine) max "
        "<= KL_MAX_CEILING nats; engine isolation <= ISOLATION_REL")
TRACE_FORMAT = "qwen4-goldens-trace-v1"
VERDICT_FORMAT = "qwen4-goldens-verdict-v1"
SUMMARY_FORMAT = "qwen4-goldens-summary-v1"
# The dual-track amendment (v2): the same numeric constants, a different rule text and judge.
RULE_ID_V2 = "parity31-real-v2"
VERDICT_FORMAT_V2 = "qwen4-goldens-verdict-v2"
SUMMARY_FORMAT_V2 = "qwen4-goldens-summary-v2"
RULE_V2 = ("dual track. FREE track (the engine's own routing) binds: router d_l <= ROUTER_CAP at "
           "every layer, logits KL max <= KL_MAX_CEILING, logits s <= CAP, engine isolation <= "
           "ISOLATION_REL and the control consistency; its hidden, mixer and separability are "
           "INFO. PINNED track (the oracle's expert ids injected, fp64 weights over those ids) "
           "binds the full parity31-real-v1 verdict except the router item: the envelope "
           "L_k = min(FACTOR*(ALPHA*s_prev + SIGMA1) + MARGIN, CAP) at every hidden layer, the "
           "mixer and the logits, logits KL, isolation, the control replay r_t*(engine, control) "
           "<= L* and the design gate, plus the item pin: the pinned trace's router equals the "
           "oracle's")


class GoldensInputError(ValueError):
    """A dump, trace or output input is unusable; the CLI maps it to exit 2."""


def constants() -> dict:
    """The rule constants as one dict, read at call time (a test can monkeypatch the module)."""
    return {"rule": RULE_ID, "margin": MARGIN, "factor": FACTOR, "alpha": ALPHA,
            "sigma1": SIGMA1, "cap": CAP, "router_cap": ROUTER_CAP,
            "kl_max_ceiling": KL_MAX_CEILING, "sep_s": SEP_S, "sep_l": SEP_L,
            "isolation_rel": ISOLATION_REL}


def constants_v2() -> dict:
    """The v2 rule constants: the v1 numbers under the v2 rule id."""
    return {**constants(), "rule": RULE_ID_V2}


def row_rel(a, b) -> np.ndarray:
    """Per-token relative L2 in float64: the norm of `a - b` over every axis but the first,
    divided by the same norm of `b`. ValueError naming the row on a zero reference row."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"row_rel: shapes differ {a.shape} vs {b.shape}")
    denom = np.linalg.norm(b.reshape(b.shape[0], -1), axis=1)
    zero = np.nonzero(denom == 0.0)[0]
    if zero.size:
        raise ValueError(f"row_rel: reference row {int(zero[0])} has zero norm")
    num = np.linalg.norm((a - b).reshape(a.shape[0], -1), axis=1)
    return num / denom


def envelope_limit(s_prev: float | None) -> float:
    """The binding bar of the next checkpoint: the parity31 formula fed the predicted spread
    `ALPHA * s_prev + SIGMA1`, at most doubled, plus one fresh layer of bf16 noise, capped."""
    return min(FACTOR * (ALPHA * (s_prev or 0.0) + SIGMA1) + MARGIN, CAP)


def separability(c: float, s: float) -> dict:
    """The parity31 design gate per token: `c >= SEP_S * s and c >= SEP_L * (FACTOR*s + MARGIN)`."""
    limit = FACTOR * s + MARGIN
    return {"c": float(c), "s": float(s), "L": float(limit),
            "separable": bool(c >= SEP_S * s and c >= SEP_L * limit)}


def router_stats(engine_ids, oracle_ids) -> dict:
    """The routing tier of one layer: per-token set overlaps of the sorted top-k ids, the
    disagreement `d = 1 - mean(overlaps) / top_k` against `ROUTER_CAP`, and the smallest
    per-token overlap (INFO). Both arrays are int [T, top_k]."""
    engine_ids = np.asarray(engine_ids, dtype=np.int64)
    oracle_ids = np.asarray(oracle_ids, dtype=np.int64)
    if engine_ids.ndim != 2 or engine_ids.shape != oracle_ids.shape:
        raise ValueError(f"router_stats: shapes must be equal [T, top_k], got "
                         f"{engine_ids.shape} vs {oracle_ids.shape}")
    rows, k = engine_ids.shape
    overlaps = [len(set(engine_ids[i].tolist()) & set(oracle_ids[i].tolist()))
                for i in range(rows)]
    mean_overlap = (sum(overlaps) / rows) if rows else 0.0
    d = 1.0 - mean_overlap / k
    return {"overlaps": overlaps, "d": float(d),
            "min_overlap": int(min(overlaps)) if overlaps else 0,
            "pass": bool(d <= ROUTER_CAP)}


def _logsumexp(x: np.ndarray) -> np.ndarray:
    """Row-wise log-sum-exp in float64, shifted by the row maximum."""
    top = x.max(axis=1)
    return top + np.log(np.exp(x - top[:, None]).sum(axis=1))


def logits_stats(engine, oracle) -> dict:
    """The logits tier, all float64: per-row KL(softmax(oracle) || softmax(engine)) in nats via
    log-sum-exp, its max against `KL_MAX_CEILING` (binding), the mean (INFO), the decisive rows
    whose engine top1-minus-top2 margin exceeds twice the row's max |engine - oracle| (the
    parity31 decisiveness rule), the argmax agreement over those rows and over all rows. The
    argmax figures are INFO only: when the argmaxes differ, the margin cannot exceed twice the
    max difference, so a flipped row can never be decisive (decision D2) and there is no
    argmax_pass field."""
    engine = np.asarray(engine, dtype=np.float64)
    oracle = np.asarray(oracle, dtype=np.float64)
    if engine.shape != oracle.shape or engine.ndim != 2:
        raise ValueError(f"logits_stats: shapes must be equal [T, vocab], got "
                         f"{engine.shape} vs {oracle.shape}")
    log_p = oracle - _logsumexp(oracle)[:, None]
    log_q = engine - _logsumexp(engine)[:, None]
    kl = (np.exp(log_p) * (log_p - log_q)).sum(axis=1)
    kl_max = float(kl.max()) if kl.size else 0.0
    top2 = np.sort(engine, axis=1)
    margin = top2[:, -1] - top2[:, -2]
    noise = np.abs(engine - oracle).max(axis=1)
    decisive = np.nonzero(margin > 2.0 * noise)[0]
    agree = np.argmax(engine, axis=1) == np.argmax(oracle, axis=1)
    return {"kl": [float(v) for v in kl], "kl_max": kl_max,
            "kl_mean": float(kl.mean()) if kl.size else 0.0,
            "kl_pass": bool(kl_max <= KL_MAX_CEILING), "decisive": [int(v) for v in decisive],
            "argmax_decisive": (float(agree[decisive].mean()) if decisive.size else None),
            "top1_all": float(agree.mean()) if agree.size else None}


# --- dump discovery and Tier-0 consistency (step 3) ------------------------------------------

def dump_meta_sha256(dump_dir) -> str:
    """sha256 of the raw `meta.json` bytes of one dump directory."""
    return hashlib.sha256((Path(dump_dir) / "meta.json").read_bytes()).hexdigest()


def discover_dumps(dumps_dir, spec, *, artifact_dir, ids) -> tuple:
    """Load every immediate `dump-*` subdirectory of `dumps_dir` fail-closed through
    `qwen4_parity.load_dump` (bfloat16, teacher_forced, pinned to the artifact and to `ids`),
    then refuse unless exactly one dump carries a null control (the faithful) and at least one
    carries a swap control. Returns (faithful_name, {name: OracleDump}) with the faithful first
    and the controls sorted by name. Every refusal is a `GoldensInputError` naming the dump
    and the offending field."""
    dumps_dir = Path(dumps_dir)
    names = sorted(p.name for p in dumps_dir.iterdir()
                   if p.is_dir() and p.name.startswith("dump-"))
    if not names:
        raise GoldensInputError(f"no dump-* directory found under {dumps_dir.name}")
    dumps: dict = {}
    for name in names:
        path = dumps_dir / name
        if not (path / "meta.json").is_file():
            raise GoldensInputError(f"dump {name}: meta.json is missing")
        try:
            dumps[name] = qwen4_parity.load_dump(path, spec, dtype="bfloat16",
                                                 artifact_dir=artifact_dir)
        except ValueError as e:
            raise GoldensInputError(f"dump {name}: {e}") from e
        if dumps[name].meta["mode"] != "teacher_forced":
            raise GoldensInputError(f"dump {name}: mode must be teacher_forced, "
                                    f"got {dumps[name].meta['mode']!r}")
        if dumps[name].ids != list(ids):
            raise GoldensInputError(f"dump {name}: ids differ from the requested id list")
    faithful = [n for n, d in dumps.items() if d.meta["control"] is None]
    if len(faithful) != 1:
        raise GoldensInputError(f"exactly one dump must carry a null control (the faithful), "
                                f"found {len(faithful)}: {sorted(faithful)}")
    controls = [n for n in names if n not in faithful]
    if not controls:
        raise GoldensInputError("no control dump: DR2 needs at least one swap control")
    ordered = {n: dumps[n] for n in faithful + sorted(controls)}
    return faithful[0], ordered


def control_consistency(faithful, control) -> dict:
    """Tier-0 oracle-only consistency of one control dump against the faithful dump: the
    router must be identical at every layer up to and including the swap layer, the hidden
    identical at every layer before it, and at the swap layer every row outside the tokens
    whose faithful router holds a swapped expert identical too. A control the oracle proves
    inert (no affected token) must instead equal the faithful array for array. Returns
    {"layer", "experts", "affected", "live_oracle", "pass", "error"} with `error` naming the
    first failing item."""
    info = control.meta["control"]
    layer = int(info["layer"])
    a, b = (int(e) for e in info["experts"])
    affected = sorted(int(t) for t in np.nonzero(
        np.isin(faithful.router[layer], (a, b)).any(axis=1))[0].tolist())
    out = {"layer": layer, "experts": [a, b], "affected": affected,
           "live_oracle": bool(affected), "pass": True, "error": None}

    def fail(message):
        out["pass"] = False
        out["error"] = message

    for l in range(layer + 1):
        if not np.array_equal(control.router[l], faithful.router[l]):
            fail(f"router layer {l}")
            return out
    for l in range(layer):
        if not np.array_equal(control.hidden[l], faithful.hidden[l]):
            fail(f"hidden layer {l}")
            return out
    if not affected:
        for name, other, base in (("hidden", control.hidden, faithful.hidden),
                                  ("mixer", control.mixer, faithful.mixer),
                                  ("logits", control.logits, faithful.logits),
                                  ("router", control.router, faithful.router)):
            if not np.array_equal(other, base):
                fail(f"inert control differs at {name}")
                return out
        return out
    rows = [t for t in range(faithful.hidden[layer].shape[0]) if t not in set(affected)]
    for t in rows:
        if not np.array_equal(control.hidden[layer][t], faithful.hidden[layer][t]):
            fail(f"hidden layer {layer} token {t}")
            return out
    return out


# --- the swap replay, the trace writer and the trace reader (step 4) --------------------------

class SwapView(Qwen4RefWeights):
    """The engine-side replay of the oracle's swapped-expert control: on the swap layer,
    `expert(layer, e)` reads the slot's source record exactly as `qwen4_oracle_map` maps it,
    so the LRU stays keyed by the source record. `swap = (layer, a, b)`, or None for the
    faithful forward."""

    swap: tuple | None = None

    def _source(self, layer, e) -> int:
        e = int(e)
        if self.swap is not None and int(layer) == int(self.swap[0]):
            a, b = int(self.swap[1]), int(self.swap[2])
            return b if e == a else (a if e == b else e)
        return e

    def expert(self, layer: int, e: int) -> dict:
        return super().expert(layer, self._source(layer, e))


def _sha256_path(path, block_bytes: int = 64 << 20) -> str:
    """Streaming sha256 of one file, in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(block_bytes)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def _peak_rss_mib() -> float:
    """The process peak RSS in MiB (`ru_maxrss` is KiB on Linux, bytes on darwin)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value) / (1024 * 1024 if sys.platform == "darwin" else 1024)


class PinnedRouterView(Qwen4RefEngine):
    """The engine with the expert selection injected: `pins[layer, pos]` are the ids the MoE of
    that layer and token uses, and the routing weights are the fp64 softmax of the engine's own
    router weights over the full expert set, taken at those ids and renormalized over them (the
    recipe of `ops.router_topk`, with the oracle's ids in place of the engine's own top-k). The
    base `_mlp_layer` has no router hook, so this method copies its shared-expert logic; the
    identity test of the v2 suite is the guard against a drift between the two."""

    def __init__(self, weights, pins, *, window=None):
        spec = weights.spec
        pins = np.asarray(pins)
        if pins.ndim != 3 or pins.shape[0] != spec.num_layers or pins.shape[2] != spec.top_k:
            raise GoldensInputError(
                f"pins must have shape [{spec.num_layers}, T, {spec.top_k}], "
                f"got {tuple(pins.shape)}")
        if not np.issubdtype(pins.dtype, np.integer):
            raise GoldensInputError(f"pins must be an integer array, got {pins.dtype}")
        if pins.size and (pins.min() < 0 or pins.max() >= spec.num_experts):
            raise GoldensInputError(f"pins must be inside [0, {spec.num_experts})")
        for l in range(pins.shape[0]):
            for t in range(pins.shape[1]):
                if len(set(pins[l, t].tolist())) != spec.top_k:
                    raise GoldensInputError(f"pins layer {l} token {t} repeats an expert id")
        self.pins = pins.astype(np.int64)
        super().__init__(weights, window=window)

    def _mlp_layer(self, layer, x):
        spec, w = self.spec, self.weights
        t, h = x.shape
        if self.pos + t > self.pins.shape[1]:
            raise GoldensInputError(f"pins cover {self.pins.shape[1]} tokens, the forward "
                                    f"reaches {self.pos + t}")
        router = w.raw(w.name(layer, "mlp.gate.weight"))
        shared_gate_w = w.affine(w.name(layer, "mlp.shared_expert.gate_proj.weight"))
        shared_up_w = w.affine(w.name(layer, "mlp.shared_expert.up_proj.weight"))
        shared_down_w = w.affine(w.name(layer, "mlp.shared_expert.down_proj.weight"))
        shared_write = w.raw(w.name(layer, "mlp.shared_expert_gate.weight"))
        router_ids = np.zeros((t, spec.top_k), dtype=np.int64)
        out = np.zeros((t, h))
        for i in range(t):
            ids_k = self.pins[layer, self.pos + i]
            logits = np.asarray(router @ x[i], dtype=np.float64)
            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum()
            weights_k = probs[ids_k]
            weights_k = weights_k / weights_k.sum()
            router_ids[i] = np.sort(ids_k)
            outputs = {}
            for e in ids_k:
                rec = w.expert(layer, int(e))
                outputs[int(e)] = ops.swiglu(x[i][None, :], rec["gate"], rec["up"],
                                             rec["down"])[0]
            routed = ops.moe_combine(outputs, ids_k, weights_k)
            shared = ops.swiglu(x[i][None, :], shared_gate_w, shared_up_w, shared_down_w)[0]
            gate = ops.sigmoid(shared_write @ x[i])
            out[i] = routed + gate[0] * shared
        return out, router_ids


def _swap_of(control):
    return ((int(control["layer"]), int(control["experts"][0]), int(control["experts"][1]))
            if control else None)


def trace_dumps(artifact_dir, dumps, names, spec, out_dir, *, dumps_dir, chunk_bytes,
                allow_buffered, checkpoint=None, pins=None) -> dict:
    """One open of the artifact (`verify_hashes` on, residents never cached, an expert LRU of
    `len(ids) * top_k` records) and one captured fp64 prefill per dump name, the swap view set
    from the dump's control meta (None for the faithful), each trace written at once by
    `write_trace`. `checkpoint` (the memory guard's) runs after every forward (before its write in
    the free mode, after it with `pins`, so a cut pinned forward is kept). With `pins` (a
    dict `{dump name: int array [num_layers, T, top_k]}` covering `names`) every forward runs
    through a `PinnedRouterView` that injects `pins[name]` as the expert selection and the trace
    is written as `pinned-<name>` with `router = pins[name]`. Returns
    {name: {"path", "manifest_sha256", "timings"}}; the view is closed in `finally`."""
    ids = dumps[names[0]].ids
    started = time.perf_counter()
    if pins is not None:
        missing = [n for n in names if n not in pins]
        if missing:
            raise GoldensInputError(f"pins do not cover {missing}")
    view = SwapView.open(artifact_dir, spec, chunk_bytes=chunk_bytes,
                         allow_buffered=allow_buffered, verify_hashes=True,
                         cache_residents=False, expert_cache_records=len(ids) * spec.top_k)
    infos: dict = {}
    try:
        engine = Qwen4RefEngine(view) if pins is None else None
        for name in names:
            control = dumps[name].meta["control"]
            view.swap = _swap_of(control)
            label = name if pins is None else f"pinned-{name}"
            if pins is not None:
                engine = PinnedRouterView(view, pins[name])
            t0 = time.perf_counter()
            _, trace = engine.prefill(ids, capture=True)
            forward_s = time.perf_counter() - t0
            if checkpoint is not None and pins is None:
                checkpoint(f"forward {label}")
            arrays = {"logits": trace.logits, "hidden": np.stack(trace.hidden),
                      "mixer": trace.mixer, "router": np.stack(trace.router)}
            info = {"ids": list(ids), "control": control, "artifact_dir": artifact_dir,
                    "engine": {"expert_cache_records": len(ids) * spec.top_k,
                               "cache_residents": False, "verify_hashes": True,
                               "allow_buffered": bool(allow_buffered),
                               "chunk_bytes": chunk_bytes},
                    "timings": {"open_s": round(t0 - started, 6),
                                "forward_s": round(forward_s, 6),
                                "peak_rss_mib": round(_peak_rss_mib(), 3)}}
            if pins is not None:
                pinned = np.ascontiguousarray(np.asarray(pins[name]).astype(np.int64))
                arrays["router"] = pinned
                info["pinned_router_sha256"] = hashlib.sha256(pinned.tobytes()).hexdigest()
            path = write_trace(out_dir, label, Path(dumps_dir) / name, arrays, info)
            infos[name] = {"path": str(path),
                           "manifest_sha256": _sha256_path(path / "trace.json"),
                           "timings": info["timings"]}
            if checkpoint is not None and pins is not None:
                checkpoint(f"forward {label}")   # after the write: a cut forward is kept
            print(f"[goldens] trace {label}: forward {forward_s:.1f} s, "
                  f"peak {_peak_rss_mib():.0f} MiB", file=sys.stderr)
    finally:
        view.close()
    return infos


def write_trace(out_dir, name, dump_dir, arrays, info) -> Path:
    """Write `trace-<name>.part/` under `out_dir` (the four fp64/int64 `.npy` arrays, each
    `np.save`d into an open file and fsynced, then `trace.json` atomically), and rename it to
    `trace-<name>/` with a final fsync of `out_dir`. `info` carries `ids`, `control`,
    `artifact_dir`, `engine` (the settings) and `timings`. A stale `.part` tree of a killed
    process is removed first; any exception removes the `.part` tree before propagating; an
    existing final directory is refused."""
    out_dir = Path(out_dir)
    final = out_dir / f"trace-{name}"
    if final.exists():
        raise GoldensInputError(f"trace directory {final.name} already exists")
    part = out_dir / f"trace-{name}.part"
    if part.exists():
        shutil.rmtree(part)
    out_dir.mkdir(parents=True, exist_ok=True)
    part.mkdir()
    try:
        files = {}
        for fname, arr in arrays.items():
            arr = np.ascontiguousarray(arr)
            path = part / f"{fname}.npy"
            with open(path, "wb") as f:
                np.save(f, arr)
                f.flush()
                os.fsync(f.fileno())
            files[fname] = {"sha256": _sha256_path(path), "bytes": path.stat().st_size}
        manifest = {
            "format": TRACE_FORMAT,
            "dump": name,
            "dump_meta_sha256": dump_meta_sha256(dump_dir),
            "ids": [int(t) for t in info["ids"]],
            "control": info["control"],
            "artifact_manifest_sha256": qwen4_parity.manifest_sha256(info["artifact_dir"]),
            "files": files,
            "engine": info["engine"],
            "timings": info["timings"],
            "numpy": np.__version__,
            "python": platform.python_version(),
            "torch_blocked": sys.modules.get("torch", 0) is None,
        }
        if info.get("pinned_router_sha256") is not None:
            manifest["pinned_router_sha256"] = info["pinned_router_sha256"]
        atomic_write_json(part / "trace.json", manifest)
        os.replace(part, final)
        fd = os.open(out_dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return final
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise


_TRACE_DTYPES = ("logits", "hidden", "mixer", "router")


def read_trace(out_dir, name, dump_dir, *, ids, artifact_dir, spec) -> dict:
    """Re-hash every trace file against `trace.json` and validate format, name, ids, the dump
    meta sha256, the artifact manifest sha256, dtypes and shapes, finiteness of every fp64
    array and the router id range - the integrity bar `load_dump` applies. Loads with
    `allow_pickle=False`; every refusal is a `GoldensInputError` naming the first mismatch.
    Returns {"name", "manifest", "manifest_sha256", "logits", "hidden", "mixer", "router"}."""
    final = Path(out_dir) / f"trace-{name}"

    def refuse(why: str) -> None:
        raise GoldensInputError(f"trace {name}: {why}")

    if not final.is_dir():
        refuse(f"trace-{name} is missing under {Path(out_dir).name}")
    manifest = json.loads((final / "trace.json").read_text())
    if manifest.get("format") != TRACE_FORMAT:
        refuse(f"format must be {TRACE_FORMAT}, got {manifest.get('format')!r}")
    if manifest.get("dump") != name:
        refuse(f"dump name must be {name}, got {manifest.get('dump')!r}")
    if list(manifest.get("ids", [])) != [int(t) for t in ids]:
        refuse("ids differ from the requested id list")
    if manifest.get("dump_meta_sha256") != dump_meta_sha256(dump_dir):
        refuse("dump_meta_sha256 does not match the dump's meta.json")
    if manifest.get("artifact_manifest_sha256") != qwen4_parity.manifest_sha256(artifact_dir):
        refuse("artifact_manifest_sha256 does not match the artifact")
    shapes = {"logits": (len(ids), spec.vocab_size),
              "hidden": (spec.num_layers, len(ids), spec.hc_count * spec.hidden_size),
              "mixer": (len(ids), spec.hidden_size),
              "router": (spec.num_layers, len(ids), spec.top_k)}
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(_TRACE_DTYPES):
        refuse(f"files entries must be {sorted(_TRACE_DTYPES)}, got {sorted(files or {})}")
    for fname, entry in files.items():
        path = final / f"{fname}.npy"
        if not path.is_file():
            refuse(f"file {fname}.npy is missing")
        if path.stat().st_size != entry.get("bytes") or _sha256_path(path) != entry.get("sha256"):
            refuse(f"file {fname}.npy does not match its sha256/bytes entry")
    arrays = {}
    for fname in _TRACE_DTYPES:
        want = np.dtype(np.float64) if fname != "router" else np.dtype(np.int64)
        arr = np.load(final / f"{fname}.npy", allow_pickle=False)
        if arr.dtype != want or tuple(arr.shape) != shapes[fname]:
            refuse(f"{fname} must be {want} {shapes[fname]}, got {arr.dtype} {tuple(arr.shape)}")
        if want == np.dtype(np.float64) and not np.isfinite(arr).all():
            refuse(f"{fname} holds a non-finite value")
        if fname == "router" and arr.size and (arr.min() < 0 or arr.max() >= spec.num_experts):
            refuse("router ids must be inside [0, num_experts)")
        arrays[fname] = arr
    return {"name": name, "manifest": manifest,
            "manifest_sha256": _sha256_path(final / "trace.json"), **arrays}


# --- the judge, the summary and the output writer (step 5) ------------------------------------

def _tolist(values) -> list:
    return [float(v) for v in values]


def _checkpoint(engine_arr, dump_arr, s_prev, control_info) -> dict:
    """One envelope checkpoint of the engine trace against one dump array. `control_info` is
    None for the faithful, else `(control_arr, faithful_arr, faithful_engine_arr, at_or_after)`:
    the control's design-gate fields are computed only at or after the swap layer."""
    engine_arr = np.asarray(engine_arr, dtype=np.float64)
    dump_arr = np.asarray(dump_arr, dtype=np.float64)
    s_tok = row_rel(engine_arr, dump_arr)
    s = qwen4_parity.rel_l2(engine_arr, dump_arr)
    limit = envelope_limit(s_prev)
    out = {"shape": list(dump_arr.shape), "s": float(s), "s_prev": (None if s_prev is None
                                                                      else float(s_prev)),
           "L": float(limit), "pass": bool(s <= limit), "s_tok": _tolist(s_tok),
           "c": None, "separability": None, "c_token": None, "replay": None,
           "replay_pass": None}
    if control_info is not None:
        control_arr, faithful_arr, faithful_engine_arr, active = control_info
        if active:
            per_token = row_rel(control_arr, faithful_arr)
            t_star = int(np.argmax(per_token))
            c = float(per_token[t_star])
            s_star = float(row_rel(faithful_engine_arr, faithful_arr)[t_star])
            sep = separability(c, s_star)
            separable = bool(sep["separable"] and c > 0.0)
            out["c"] = c
            out["c_token"] = t_star
            out["separability"] = {"c": c, "s_star": s_star, "L_star": float(sep["L"]),
                                   "separable": separable}
            replay = float(s_tok[t_star])
            out["replay"] = replay
            if separable:
                out["replay_pass"] = bool(replay <= sep["L"])
    out["verdict"] = _checkpoint_verdict(out, control_info is None)
    return out


def _checkpoint_verdict(cp: dict, is_faithful: bool) -> str:
    if not cp["pass"] or cp["replay_pass"] is False:
        return "FAIL"
    if is_faithful:
        return "PASS"
    sep = cp["separability"]
    return "PASS" if (sep is not None and sep["separable"]) else "INFO"


def _fold(checkpoints: list, names: list) -> tuple:
    """(verdict, first_failure) of a list of checkpoints with their item names."""
    for cp, name in zip(checkpoints, names):
        if cp["verdict"] == "FAIL":
            return "FAIL", name
    if any(cp["verdict"] == "PASS" for cp in checkpoints):
        return "PASS", None
    return "INFO", None


def judge_dump(name, dump, faithful, trace, faithful_trace, consistency, spec) -> dict:
    """The verdict of one dump: the engine `trace` (and the faithful engine trace) against the
    oracle `dump` (and the faithful oracle dump) under the rule `parity31-real-v1`. `consistency`
    is None for the faithful dump, else `control_consistency(faithful, dump)`. Every field of
    the per-dump verdict file is built here; nothing in it is a path."""
    is_faithful = dump.meta["control"] is None
    role = "faithful" if is_faithful else "control"
    swap_layer = None if is_faithful else int(dump.meta["control"]["layer"])
    pair = None if is_faithful else [int(e) for e in dump.meta["control"]["experts"]]

    def info_for(k_dump, k_faithful, k_engine_faithful, active):
        return None if is_faithful else (k_dump, k_faithful, k_engine_faithful, active)

    hidden_cps: list = []
    s_prev = None
    for k in range(spec.num_layers):
        cp = _checkpoint(trace["hidden"][k], dump.hidden[k], s_prev,
                         info_for(dump.hidden[k], faithful.hidden[k],
                                  faithful_trace["hidden"][k],
                                  (not is_faithful) and k >= swap_layer))
        hidden_cps.append(cp)
        s_prev = cp["s"]
    mixer_cp = _checkpoint(trace["mixer"], dump.mixer, s_prev,
                           info_for(dump.mixer, faithful.mixer, faithful_trace["mixer"],
                                    not is_faithful))
    logits_cp = _checkpoint(trace["logits"], dump.logits, mixer_cp["s"],
                            info_for(dump.logits, faithful.logits, faithful_trace["logits"],
                                     not is_faithful))
    stats = logits_stats(trace["logits"], dump.logits)
    logits_cp["stats"] = stats
    if not stats["kl_pass"]:
        logits_cp["verdict"] = "FAIL"

    hidden_verdict, hidden_first = _fold(hidden_cps, [f"hidden.{k}" for k in range(len(hidden_cps))])
    mixer_verdict = mixer_cp["verdict"]
    logits_envelope_fail = (not logits_cp["pass"]) or logits_cp["replay_pass"] is False

    router_layers = []
    for l in range(spec.num_layers):
        rs = router_stats(trace["router"][l], dump.router[l])
        entry = {"layer": l, "d": rs["d"], "limit": ROUTER_CAP, "pass": rs["pass"],
                 "min_overlap": rs["min_overlap"], "c": None}
        if not is_faithful:
            entry["c"] = router_stats(dump.router[l], faithful.router[l])["d"]
        router_layers.append(entry)
    router_first = next((f"router.{e['layer']}" for e in router_layers if not e["pass"]), None)
    router_verdict = "FAIL" if router_first else "PASS"

    live = {"oracle": None, "engine": None, "affected": None, "engine_affected": None}
    isolation = None
    if not is_faithful:
        engine_affected = sorted(int(t) for t in np.nonzero(
            np.isin(faithful_trace["router"][swap_layer], pair).any(axis=1))[0].tolist())
        live = {"oracle": bool(consistency["live_oracle"]),
                "engine": bool(engine_affected),
                "affected": list(consistency["affected"]),
                "engine_affected": engine_affected}
        isolation = _isolation(trace, faithful_trace, swap_layer, engine_affected)

    first_failure = None
    if consistency is not None and not consistency["pass"]:
        first_failure = "consistency"
    elif isolation is not None and not isolation["pass"]:
        first_failure = "isolation"
    elif hidden_first is not None:
        first_failure = hidden_first
    elif mixer_verdict == "FAIL":
        first_failure = "mixer"
    elif logits_envelope_fail:
        first_failure = "logits"
    elif not stats["kl_pass"]:
        first_failure = "logits.kl"
    elif router_first is not None:
        first_failure = router_first

    if first_failure is not None:
        verdict = "FAIL"
    elif is_faithful:
        verdict = "PASS"
    else:
        separable_any = any(cp["separability"] is not None and cp["separability"]["separable"]
                            for cp in hidden_cps + [mixer_cp, logits_cp])
        verdict = "PASS" if separable_any else "INFO"

    return {
        "format": VERDICT_FORMAT, "rule": RULE_ID, "rule_text": RULE, "constants": constants(),
        "dump": name, "role": role, "control": dump.meta["control"],
        "consistency": consistency, "live": live, "isolation": isolation,
        "tensors": {
            "hidden": {"shape": list(dump.hidden.shape), "checkpoints": hidden_cps,
                       "verdict": hidden_verdict, "first_failure": hidden_first},
            "mixer": {**mixer_cp, "first_failure": ("mixer" if mixer_verdict == "FAIL"
                                                      else None)},
            "logits": {**logits_cp,
                       "first_failure": ("logits" if logits_envelope_fail
                                         else ("logits.kl" if not stats["kl_pass"] else None))},
            "router": {"shape": list(dump.router.shape), "layers": router_layers,
                       "verdict": router_verdict},
        },
        "verdict": verdict, "first_failure": first_failure,
    }


def _isolation(trace, faithful_trace, swap_layer, engine_affected) -> dict:
    """The engine isolation proof of a swap replay: the replay must equal the faithful engine
    trace within `ISOLATION_REL` where the swap cannot reach (the layers before the swap layer
    and, at the swap layer, the rows the engine's router keeps away from the swapped pair);
    every checkpoint when the swap is inert in the engine, with the router equal at every
    layer. `max_rel` is the largest per-row relative difference over the checked rows."""
    vals: list = []
    checked = 0
    router_equal = True
    if engine_affected:
        for l in range(swap_layer):
            vals.extend(row_rel(trace["hidden"][l], faithful_trace["hidden"][l]).tolist())
            checked += trace["hidden"][l].shape[0]
        rows = [t for t in range(trace["hidden"][swap_layer].shape[0])
                if t not in set(engine_affected)]
        if rows:
            vals.extend(row_rel(trace["hidden"][swap_layer][rows],
                                faithful_trace["hidden"][swap_layer][rows]).tolist())
            checked += len(rows)
        router_equal = all(np.array_equal(trace["router"][l], faithful_trace["router"][l])
                           for l in range(swap_layer + 1))
    else:
        for key in ("hidden",):
            for l in range(trace[key].shape[0]):
                vals.extend(row_rel(trace[key][l], faithful_trace[key][l]).tolist())
                checked += trace[key][l].shape[0]
        for key in ("mixer", "logits"):
            vals.extend(row_rel(trace[key], faithful_trace[key]).tolist())
            checked += trace[key].shape[0]
        router_equal = bool(np.array_equal(trace["router"], faithful_trace["router"]))
    worst = float(max(vals, default=0.0))
    return {"max_rel": worst, "checked_rows": int(checked), "router_equal": bool(router_equal),
            "limit": ISOLATION_REL, "pass": bool(worst <= ISOLATION_REL and router_equal)}


def summarize(verdicts, faithful_name, *, ids, artifact_manifest_sha256, traces, runtime) -> tuple:
    """The summary and its return code from the per-dump verdicts (`{name: verdict}`, the
    faithful first). FAIL names the first failing dump and its item (`<dump>:<item>`), then
    the design gate (no control reached PASS), else PASS. `traces` maps a dump name to
    `{"manifest_sha256", "torch_blocked"}`; `runtime` holds `torch_blocked` (the CLI's own
    block) and `wall_s`."""
    order = [faithful_name] + sorted(n for n in verdicts if n != faithful_name)
    first_failure = None
    for name in order:
        if verdicts[name]["verdict"] == "FAIL":
            first_failure = f"{name}:{verdicts[name]['first_failure']}"
            break
    separable = []
    for name in order:
        v = verdicts[name]
        if v["role"] != "control":
            continue
        cps = [(f"hidden.{k}", cp) for k, cp in enumerate(v["tensors"]["hidden"]["checkpoints"])]
        cps += [("mixer", v["tensors"]["mixer"]), ("logits", v["tensors"]["logits"])]
        for label, cp in cps:
            sep = cp["separability"]
            if sep is not None and sep["separable"]:
                separable.append({"dump": name, "checkpoint": label, "token": cp["c_token"],
                                  "c": sep["c"], "s": sep["s_star"], "L": sep["L_star"]})
    gate_pass = any(verdicts[n]["verdict"] == "PASS" for n in order
                    if verdicts[n]["role"] == "control")
    if first_failure is None and not gate_pass:
        first_failure = "design_gate"
    verdict = "PASS" if first_failure is None else "FAIL"
    rc = 0 if verdict == "PASS" else 1
    torch_blocked = bool(runtime.get("torch_blocked")) and all(
        bool(t.get("torch_blocked")) for t in traces.values())
    summary = {
        "format": SUMMARY_FORMAT, "rule": RULE_ID, "constants": constants(),
        "verdict": verdict, "rc": rc, "exit_code": rc, "first_failure": first_failure,
        "design_gate": {"pass": bool(gate_pass), "separable": separable},
        "dumps": {n: {"role": verdicts[n]["role"], "verdict": verdicts[n]["verdict"],
                      "first_failure": verdicts[n]["first_failure"]} for n in order},
        "faithful": faithful_name, "ids": [int(t) for t in ids],
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "traces": {n: traces[n]["manifest_sha256"] for n in order if n in traces},
        "torch_blocked": torch_blocked,
        "torch_imported": sys.modules.get("torch") is not None,
        "numpy": np.__version__, "python": platform.python_version(),
        "wall_s": float(runtime.get("wall_s", 0.0)),
    }
    return rc, summary


# --- the dual-track rule parity31-real-v2 -----------------------------------------------------

def _info_checkpoints(cps: list) -> list:
    """Copies of checkpoints labeled INFO: measured and kept, but outside the verdict."""
    out = []
    for cp in cps:
        cp = dict(cp)
        cp["verdict"] = "INFO"
        cp["binding"] = False
        out.append(cp)
    return out


def judge_dump_v2(name, dump, faithful, free_trace, faithful_free, pinned_trace,
                  faithful_pinned, consistency, spec) -> dict:
    """The verdict of one dump under `parity31-real-v2`, two `judge_dump` calls on two tracks.

    FREE track (the engine's own routing) binds the router item (`router.<l>`), `logits.kl`,
    the logits `s <= CAP`, isolation and, shared by both tracks, the consistency; its hidden,
    mixer and separability are measured and labeled INFO. PINNED track (the oracle's expert ids
    injected) binds everything `judge_dump` binds except the router item (hidden envelope,
    mixer, logits envelope, `logits.kl`, isolation, replay and separability) plus `pin`:
    `np.array_equal(pinned_trace["router"], dump.router)`, and the same for the faithful pins.

    First-failure precedence: `consistency`, `pin`, `free.isolation`, `free.router.<l>`,
    `free.logits.kl`, `free.logits`, `pinned.isolation`, `pinned.hidden.<k>`, `pinned.mixer`,
    `pinned.logits`, `pinned.logits.kl`. The verdict is FAIL on any binding failure; else PASS
    for the faithful; a control is PASS iff the pinned track has a separable checkpoint, else
    INFO. Nothing in the returned object is a path."""
    fj = judge_dump(name, dump, faithful, free_trace, faithful_free, consistency, spec)
    pj = judge_dump(name, dump, faithful, pinned_trace, faithful_pinned, consistency, spec)

    pin = {"trace_equal": bool(np.array_equal(pinned_trace["router"], dump.router)),
           "faithful_equal": bool(np.array_equal(faithful_pinned["router"], faithful.router))}
    pin["pass"] = bool(pin["trace_equal"] and pin["faithful_equal"])

    # free track: the binding items, the rest INFO
    f_tensors = fj["tensors"]
    f_logits = dict(f_tensors["logits"])
    f_logits_stats = f_logits["stats"]
    f_logits_s_ok = bool(f_logits["s"] <= CAP)
    f_logits["binding"] = {"s_cap": CAP, "s_cap_pass": f_logits_s_ok,
                           "kl_pass": bool(f_logits_stats["kl_pass"])}
    f_logits["verdict"] = "PASS" if (f_logits_s_ok and f_logits_stats["kl_pass"]) else "FAIL"
    f_logits["first_failure"] = ("logits.kl" if not f_logits_stats["kl_pass"]
                                 else ("logits" if not f_logits_s_ok else None))
    free_hidden = {**f_tensors["hidden"], "checkpoints": _info_checkpoints(
        f_tensors["hidden"]["checkpoints"]), "verdict": "INFO", "first_failure": None,
        "binding": False}
    free_mixer = {**_info_checkpoints([f_tensors["mixer"]])[0], "first_failure": None}
    router_first = next((f"router.{e['layer']}" for e in f_tensors["router"]["layers"]
                         if not e["pass"]), None)
    free_isolation = fj["isolation"]
    free_first = None
    if free_isolation is not None and not free_isolation["pass"]:
        free_first = "isolation"
    elif router_first is not None:
        free_first = router_first
    elif not f_logits_stats["kl_pass"]:
        free_first = "logits.kl"
    elif not f_logits_s_ok:
        free_first = "logits"
    free = {"binding": ["router", "logits.kl", "logits", "isolation"],
            "info": ["hidden", "mixer", "separability"],
            "live": fj["live"], "isolation": free_isolation,
            "tensors": {"hidden": free_hidden, "mixer": free_mixer, "logits": f_logits,
                        "router": f_tensors["router"]},
            "verdict": "FAIL" if free_first else "PASS", "first_failure": free_first}

    # pinned track: the full envelope without the router item
    p_tensors = {k: v for k, v in pj["tensors"].items() if k != "router"}
    pinned_isolation = pj["isolation"]
    pinned_first = None
    if pinned_isolation is not None and not pinned_isolation["pass"]:
        pinned_first = "isolation"
    elif p_tensors["hidden"]["first_failure"] is not None:
        pinned_first = p_tensors["hidden"]["first_failure"]
    elif p_tensors["mixer"]["first_failure"] is not None:
        pinned_first = p_tensors["mixer"]["first_failure"]
    elif p_tensors["logits"]["first_failure"] is not None:
        pinned_first = p_tensors["logits"]["first_failure"]
    pinned = {"binding": ["hidden", "mixer", "logits", "logits.kl", "isolation", "replay",
                          "separability"],
              "live": pj["live"], "isolation": pinned_isolation, "tensors": p_tensors,
              "verdict": "FAIL" if pinned_first else "PASS", "first_failure": pinned_first}

    if consistency is not None and not consistency["pass"]:
        first_failure = "consistency"
    elif not pin["pass"]:
        first_failure = "pin"
    elif free_first is not None:
        first_failure = f"free.{free_first}"
    elif pinned_first is not None:
        first_failure = f"pinned.{pinned_first}"
    else:
        first_failure = None

    is_faithful = dump.meta["control"] is None
    if first_failure is not None:
        verdict = "FAIL"
    elif is_faithful:
        verdict = "PASS"
    else:
        cps = p_tensors["hidden"]["checkpoints"] + [p_tensors["mixer"], p_tensors["logits"]]
        separable_any = any(cp["separability"] is not None and cp["separability"]["separable"]
                            for cp in cps)
        verdict = "PASS" if separable_any else "INFO"

    live = {"oracle": pj["live"]["oracle"], "affected": pj["live"]["affected"],
            "engine": pj["live"]["engine"], "engine_affected": pj["live"]["engine_affected"],
            "free_engine": fj["live"]["engine"],
            "free_engine_affected": fj["live"]["engine_affected"]}
    return {
        "format": VERDICT_FORMAT_V2, "rule": RULE_ID_V2, "rule_text": RULE_V2,
        "constants": constants_v2(), "dump": name, "role": pj["role"],
        "control": dump.meta["control"], "consistency": consistency, "live": live,
        "pin": pin, "free": free, "pinned": pinned,
        "verdict": verdict, "first_failure": first_failure,
    }


def summarize_v2(verdicts, faithful_name, *, ids, artifact_manifest_sha256, traces,
                 pinned_traces, free_trace_source, runtime) -> tuple:
    """The v2 summary and its return code from the per-dump v2 verdicts (the faithful first).
    FAIL names the first failing dump and its item (`<dump>:<item>`, with the `free.` or
    `pinned.` prefix of the track), then the design gate (no control reached PASS), else PASS.
    The gate reads the controls' pinned-track separability and the controls whose verdict is
    PASS. `traces` and `pinned_traces` map a dump name to `{"manifest_sha256",
    "torch_blocked"}`; `free_trace_source` maps a dump name to `reused-v1`, `retraced` or
    `as-given`; `runtime` holds `torch_blocked` and `wall_s`."""
    order = [faithful_name] + sorted(n for n in verdicts if n != faithful_name)
    first_failure = None
    for name in order:
        if verdicts[name]["verdict"] == "FAIL":
            first_failure = f"{name}:{verdicts[name]['first_failure']}"
            break
    separable = []
    for name in order:
        v = verdicts[name]
        if v["role"] != "control":
            continue
        tensors = v["pinned"]["tensors"]
        cps = [(f"hidden.{k}", cp) for k, cp in enumerate(tensors["hidden"]["checkpoints"])]
        cps += [("mixer", tensors["mixer"]), ("logits", tensors["logits"])]
        for label, cp in cps:
            sep = cp["separability"]
            if sep is not None and sep["separable"]:
                separable.append({"dump": name, "checkpoint": label, "token": cp["c_token"],
                                  "c": sep["c"], "s": sep["s_star"], "L": sep["L_star"]})
    gate_pass = any(verdicts[n]["verdict"] == "PASS" for n in order
                    if verdicts[n]["role"] == "control")
    if first_failure is None and not gate_pass:
        first_failure = "design_gate"
    verdict = "PASS" if first_failure is None else "FAIL"
    rc = 0 if verdict == "PASS" else 1
    torch_blocked = bool(runtime.get("torch_blocked")) and all(
        bool(t.get("torch_blocked")) for t in list(traces.values()) + list(pinned_traces.values()))
    summary = {
        "format": SUMMARY_FORMAT_V2, "rule": RULE_ID_V2, "constants": constants_v2(),
        "verdict": verdict, "rc": rc, "exit_code": rc, "first_failure": first_failure,
        "design_gate": {"pass": bool(gate_pass), "separable": separable},
        "dumps": {n: {"role": verdicts[n]["role"], "verdict": verdicts[n]["verdict"],
                      "first_failure": verdicts[n]["first_failure"]} for n in order},
        "faithful": faithful_name, "ids": [int(t) for t in ids],
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "traces": {n: traces[n]["manifest_sha256"] for n in order if n in traces},
        "pinned_traces": {n: pinned_traces[n]["manifest_sha256"] for n in order
                          if n in pinned_traces},
        "free_trace_source": {n: free_trace_source[n] for n in order if n in free_trace_source},
        "torch_blocked": torch_blocked,
        "torch_imported": sys.modules.get("torch") is not None,
        "numpy": np.__version__, "python": platform.python_version(),
        "wall_s": float(runtime.get("wall_s", 0.0)),
    }
    return rc, summary


def _strict(obj, label: str) -> None:
    try:
        json.dumps(obj, allow_nan=False)
    except ValueError as e:
        raise GoldensInputError(f"{label} is not strict JSON: {e}") from e


def write_outputs(out_dir, verdicts, summary) -> str:
    """Write `verdict-<dump>.json` for every dump, then `verdict.json` (each dump's file sha256
    under `dumps[name].verdict_sha256`), then `SHA256SUMS` (every file under `out_dir` but
    itself, sorted, computed before the manifest part file exists). Every object must be
    strict JSON; any residual `*.part` entry (file or directory, at any depth) is
    refused. Returns the sha256 of
    `verdict.json`."""
    out_dir = Path(out_dir)
    leftover = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.part"))
    if leftover:
        raise GoldensInputError(f"a .part entry is left under the output directory: "
                                f"{leftover[0]}")
    for name, verdict in verdicts.items():
        _strict(verdict, f"verdict {name}")
    summary = json.loads(json.dumps(summary))
    _strict(summary, "summary")
    for name, verdict in verdicts.items():
        path = out_dir / f"verdict-{name}.json"
        atomic_write_json(path, verdict)
        summary["dumps"][name]["verdict_sha256"] = _sha256_path(path)
    atomic_write_json(out_dir / "verdict.json", summary)
    entries = []
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(out_dir).as_posix()
        if rel in ("SHA256SUMS", "SHA256SUMS.part"):
            continue
        entries.append(f"{_sha256_path(path)}  {rel}\n")
    part = out_dir / "SHA256SUMS.part"
    with open(part, "w") as f:
        f.write("".join(entries))
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, out_dir / "SHA256SUMS")
    fd = os.open(out_dir, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return _sha256_path(out_dir / "verdict.json")

# SPDX-License-Identifier: Apache-2.0
# The tolerance rule transliterates the pre-registered parity31 rule of this repository
# (tools/parity31_limits.py, MIT-owned repo code); the dump format and checks are original repo code.
"""The Qwen4 parity dump format (contract C-B) and the tolerance rule of the harness.

The oracle (transformers 5.26.0, container only) and the numpy reference engine exchange
dumps of `qwen4-parity-dump-v1`: a `meta.json` of pinned fields plus float32 `.npy` arrays
(int32 for router ids) the Mac reads without torch (`allow_pickle=False` everywhere). Every
field of the meta is validated fail-closed against the spec, the vendored modeling file and
the artifact, so a dump from another revision cannot masquerade as this one. The tolerance
rule is the repo's parity31 rule: per checkpoint k the oracle's own bf16-vs-fp32 spread
`s_k = rel_l2(bf16_k, fp32_k)` sets the limit `L_k = 2 * s_k + 0.01`, and a control is
separable iff `c_k >= 4*s_k and c_k >= 2*L_k` (`tools/parity31_limits.py:6-7,14-15`).
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine

DUMP_FORMAT = "qwen4-parity-dump-v1"
TRANSFORMERS_VERSION = "5.26.0"
MODELING_FILE = (Path(__file__).resolve().parents[3] / "third_party"
                 / "transformers-5.26.0-qwen4_moe" / "transformers-v5.26.0-modeling_qwen4_moe.py")
MARGIN = 0.01
# parity31 rule, pre-registered in tools/parity31_limits.py (MARGIN and the separability gate)
RULE = "L_k = 2*s_k + 0.01; separable iff c_k >= 4*s_k and c_k >= 2*L_k"
META_KEYS = ("format", "dtype", "mode", "ids", "prefix", "transformers_version",
             "modeling_sha256", "artifact_manifest_sha256", "checkpoint_revision", "family",
             "num_layers", "hidden_width", "mixer_width", "vocab_size", "top_k", "num_experts",
             "control", "table")
MODES = ("teacher_forced", "incremental")
DTYPES = ("bfloat16", "float32")
TABLES = ("rows", "resident")


def modeling_sha256() -> str:
    """sha256 of the vendored 5.26.0 modeling file the oracle must be running."""
    return hashlib.sha256(MODELING_FILE.read_bytes()).hexdigest()


def manifest_sha256(artifact_dir) -> str:
    """sha256 of the artifact's `manifest.json` bytes: the dump pins the exact artifact."""
    return hashlib.sha256((Path(artifact_dir) / "manifest.json").read_bytes()).hexdigest()


@dataclass
class OracleDump:
    """One loaded dump: the validated meta, the ids, and the captured arrays."""
    meta: dict
    ids: list
    logits: np.ndarray
    hidden: np.ndarray | None
    mixer: np.ndarray | None
    router: np.ndarray | None


def write_dump(out_dir, meta: dict, *, logits, hidden=None, mixer=None, router=None) -> Path:
    """Write `meta.json`, `logits.npy` float32 and, for teacher_forced, `hidden.npy` float32
    [L, T, hidden_width], `mixer.npy` float32 [T, mixer_width] and `router.npy` int32
    [L, T, top_k]. An existing non-empty `out_dir` is refused."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"write_dump: {out_dir} exists and is not empty")
    if set(meta) != set(META_KEYS):
        missing = [k for k in META_KEYS if k not in meta]
        extra = [k for k in meta if k not in META_KEYS]
        raise ValueError(f"write_dump: meta keys wrong (missing {missing}, extra {extra})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta))
    np.save(out_dir / "logits.npy", np.asarray(logits, dtype=np.float32))
    if hidden is not None:
        np.save(out_dir / "hidden.npy", np.asarray(hidden, dtype=np.float32))
    if mixer is not None:
        np.save(out_dir / "mixer.npy", np.asarray(mixer, dtype=np.float32))
    if router is not None:
        np.save(out_dir / "router.npy", np.asarray(router, dtype=np.int32))
    return out_dir


def _bad(field: str, why: str) -> ValueError:
    return ValueError(f"dump meta {field}: {why}")


def _check_control(control, spec) -> None:
    if control is None:
        return
    if not isinstance(control, dict) or set(control) != {"kind", "layer", "experts"}:
        raise _bad("control", "must be null or {kind, layer, experts}")
    if control["kind"] != "swap":
        raise _bad("control", f"kind must be swap, got {control['kind']!r}")
    layer = control["layer"]
    if type(layer) is not int or not 0 <= layer < spec.num_layers:
        raise _bad("control", f"layer must be an int in [0, {spec.num_layers})")
    experts = control["experts"]
    if not isinstance(experts, list) or len(experts) != 2 \
            or not all(type(e) is int for e in experts):
        raise _bad("control", "experts must be a list of two ints")
    a, b = experts
    if not (0 <= a < spec.num_experts and 0 <= b < spec.num_experts):
        raise _bad("control", f"experts must be inside [0, {spec.num_experts})")
    if a == b:
        raise _bad("control", "experts must differ")


def load_dump(dump_dir, spec, *, dtype: str, artifact_dir) -> OracleDump:
    """Load and fail-closed-validate one dump against the spec, the vendored modeling file
    and the artifact at `artifact_dir`; `dtype` is the expected oracle dtype. Every refusal
    is a ValueError that names the offending field."""
    dump_dir = Path(dump_dir)
    meta = json.loads((dump_dir / "meta.json").read_text())
    missing = [k for k in META_KEYS if k not in meta]
    if missing:
        raise _bad("keys", f"missing {missing}")
    extra = [k for k in meta if k not in META_KEYS]
    if extra:
        raise _bad("keys", f"extra {extra}")
    if meta["format"] != DUMP_FORMAT:
        raise _bad("format", f"must be {DUMP_FORMAT}, got {meta['format']!r}")
    if dtype not in DTYPES:
        raise _bad("dtype", f"caller expects one of {DTYPES}, got {dtype!r}")
    if meta["dtype"] != dtype:
        raise _bad("dtype", f"must be {dtype}, got {meta['dtype']!r}")
    if meta["mode"] not in MODES:
        raise _bad("mode", f"must be one of {MODES}, got {meta['mode']!r}")
    ids = meta["ids"]
    if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
        raise _bad("ids", "must be a non-empty list of ints")
    if any(not 0 <= i < spec.vocab_size for i in ids):
        raise _bad("ids", f"every id must be inside [0, {spec.vocab_size})")
    prefix = meta["prefix"]
    if type(prefix) is not int:
        raise _bad("prefix", "must be an int")
    if meta["mode"] == "teacher_forced":
        if prefix != 0:
            raise _bad("prefix", f"teacher_forced needs prefix 0, got {prefix}")
    elif not 1 <= prefix < len(ids):
        raise _bad("prefix", f"incremental needs prefix in [1, {len(ids)}), got {prefix}")
    if meta["transformers_version"] != TRANSFORMERS_VERSION:
        raise _bad("transformers_version",
                   f"must be {TRANSFORMERS_VERSION}, got {meta['transformers_version']!r}")
    if meta["modeling_sha256"] != modeling_sha256():
        raise _bad("modeling_sha256", "does not match the vendored modeling file")
    if meta["artifact_manifest_sha256"] != manifest_sha256(artifact_dir):
        raise _bad("artifact_manifest_sha256", "does not match the artifact's manifest.json")
    if meta["checkpoint_revision"] != spec.checkpoint_revision:
        raise _bad("checkpoint_revision", "does not match the spec")
    if meta["family"] != spec.family:
        raise _bad("family", f"must be {spec.family!r}, got {meta['family']!r}")
    if meta["num_layers"] != spec.num_layers:
        raise _bad("num_layers", f"must be {spec.num_layers}, got {meta['num_layers']!r}")
    if meta["hidden_width"] != spec.hc_count * spec.hidden_size:
        raise _bad("hidden_width", f"must be {spec.hc_count * spec.hidden_size}, "
                                   f"got {meta['hidden_width']!r}")
    if meta["mixer_width"] != spec.hidden_size:
        raise _bad("mixer_width", f"must be {spec.hidden_size}, got {meta['mixer_width']!r}")
    if meta["vocab_size"] != spec.vocab_size:
        raise _bad("vocab_size", f"must be {spec.vocab_size}, got {meta['vocab_size']!r}")
    if meta["top_k"] != spec.top_k:
        raise _bad("top_k", f"must be {spec.top_k}, got {meta['top_k']!r}")
    if meta["num_experts"] != spec.num_experts:
        raise _bad("num_experts", f"must be {spec.num_experts}, got {meta['num_experts']!r}")
    _check_control(meta["control"], spec)
    if meta["table"] not in TABLES:
        raise _bad("table", f"must be one of {TABLES}, got {meta['table']!r}")

    def _load(name, want_dtype, shape):
        path = dump_dir / f"{name}.npy"
        if not path.exists():
            raise ValueError(f"dump array {name}: {path} is missing")
        arr = np.load(path, allow_pickle=False)
        if arr.dtype != np.dtype(want_dtype):
            raise ValueError(f"dump array {name}: dtype must be {want_dtype}, got {arr.dtype}")
        if tuple(arr.shape) != tuple(shape):
            raise ValueError(f"dump array {name}: shape must be {tuple(shape)}, "
                             f"got {tuple(arr.shape)}")
        if not np.isfinite(arr).all():
            raise ValueError(f"dump array {name}: holds a non-finite value")
        return arr

    layers, tokens = spec.num_layers, len(ids)
    width = spec.hc_count * spec.hidden_size
    if meta["mode"] == "teacher_forced":
        logits = _load("logits", np.float32, (tokens, spec.vocab_size))
        hidden = _load("hidden", np.float32, (layers, tokens, width))
        mixer = _load("mixer", np.float32, (tokens, spec.hidden_size))
        router = _load("router", np.int32, (layers, tokens, spec.top_k))
        if router.size and router.max() >= spec.num_experts or router.size and router.min() < 0:
            raise ValueError(f"dump array router: ids must be inside [0, {spec.num_experts})")
    else:
        for name in ("hidden", "mixer", "router"):
            if (dump_dir / f"{name}.npy").exists():
                raise ValueError(f"dump array {name}: an incremental dump carries logits only")
        logits = _load("logits", np.float32, (tokens - prefix, spec.vocab_size))
        hidden = mixer = router = None
    return OracleDump(meta=meta, ids=list(ids), logits=logits, hidden=hidden,
                      mixer=mixer, router=router)


def rel_l2(a, b) -> float:
    """`norm(a - b) / norm(b)` in float64; ValueError on a zero reference."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(b)
    if denom == 0.0:
        raise ValueError("rel_l2: the reference has zero norm")
    return float(np.linalg.norm(a - b) / denom)


# --- the tolerance rule and the comparison (step 9) ------------------------------------------

def derive_limits(bf16: OracleDump, fp32: OracleDump) -> dict:
    """The parity31 rule over the oracle's own bf16-vs-fp32 spread: per checkpoint k
    (each decoder layer, the mixer, the logits) `s_k = rel_l2(bf16_k, fp32_k)` sets
    `L_k = 2 * s_k + MARGIN`; the decisive positions are the rows where the fp32 top-1
    minus top-2 margin exceeds twice the max |bf16 - fp32| of that row; the routing bar
    per layer is the fraction of positions whose sorted top-k ids agree between the two
    oracles (the official path's own agreement). Incremental dumps carry logits only."""
    limits = {"rule": RULE, "margin": MARGIN, "checkpoints": {}, "routing_bar": {},
              "decisive_positions": []}
    pairs = []
    if bf16.hidden is not None:
        for l in range(fp32.hidden.shape[0]):
            pairs.append((str(l), bf16.hidden[l], fp32.hidden[l]))
        pairs.append(("mixer", bf16.mixer, fp32.mixer))
    pairs.append(("logits", bf16.logits, fp32.logits))
    for key, a, b in pairs:
        spread = rel_l2(a, b)
        limits["checkpoints"][key] = {"spread": spread, "limit": 2.0 * spread + MARGIN}
    noise = np.abs(bf16.logits.astype(np.float64) - fp32.logits.astype(np.float64)).max(axis=1)
    top2 = np.sort(fp32.logits.astype(np.float64), axis=1)
    margin = top2[:, -1] - top2[:, -2]
    limits["decisive_positions"] = [int(p) for p in np.nonzero(margin > 2.0 * noise)[0]]
    if bf16.router is not None:
        for l in range(bf16.router.shape[0]):
            agree = [np.array_equal(np.sort(bf16.router[l, t]), np.sort(fp32.router[l, t]))
                     for t in range(bf16.router.shape[1])]
            limits["routing_bar"][str(l)] = float(np.mean(agree))
    return limits


def check_controls(limits: dict, fp32: OracleDump, controls) -> list:
    """Per control: `c = rel_l2(control.hidden[L], fp32.hidden[L])` at the control's swapped
    layer L, separable iff `c >= 4 * s_L and c >= 2 * L_L` (the parity31 design gate)."""
    out = []
    for control in controls:
        info = control.meta["control"]
        layer = int(info["layer"])
        s = limits["checkpoints"][str(layer)]["spread"]
        limit = limits["checkpoints"][str(layer)]["limit"]
        c = rel_l2(control.hidden[layer], fp32.hidden[layer])
        out.append({"layer": layer, "experts": list(info["experts"]), "c": c, "spread": s,
                    "limit": limit, "separable": bool(c >= 4.0 * s and c >= 2.0 * limit)})
    return out


def engine_trace(engine: Qwen4RefEngine, dump: OracleDump) -> dict:
    """Run the engine over a dump's ids: teacher_forced captures everything; incremental
    prefills the prefix then decodes the rest, logits only."""
    if dump.meta["mode"] == "teacher_forced":
        _, trace = engine.prefill(dump.ids, capture=True)
        return {"logits": trace.logits, "hidden": trace.hidden, "mixer": trace.mixer,
                "router": trace.router}
    rows = []
    engine.prefill(dump.ids[:dump.meta["prefix"]])
    for token in dump.ids[dump.meta["prefix"]:]:
        rows.append(engine.decode_step(token)[None, :])
    return {"logits": np.vstack(rows), "hidden": None, "mixer": None, "router": None}


def compare(trace: dict, fp32: OracleDump, limits: dict, *, strict_fp32=None) -> dict:
    """The engine trace against the fp32 oracle under the derived limits. Checkpoints pass
    iff `e_k <= L_k`; argmax must agree on every decisive position; routing agreement per
    layer must reach the oracle's own bar; the strict tier (when `strict_fp32` is given)
    demands every `e_k <= strict_fp32`. `first_failure` is evaluated in exactly this order:
    the layer checkpoints in index order, then mixer, logits, argmax, routing, strict."""
    report = {"verdict": "PASS", "first_failure": None, "checkpoints": {}, "argmax": None,
              "routing": {}, "strict": None}
    order = []

    def _check(key, e, index=None):
        limit = limits["checkpoints"][key]["limit"]
        ok = e <= limit
        report["checkpoints"][key] = {"e": e, "limit": limit, "pass": bool(ok)}
        if not ok:
            order.append(index if index is not None else key)

    if trace["hidden"] is not None:
        for l, hidden in enumerate(trace["hidden"]):
            _check(str(l), rel_l2(hidden, fp32.hidden[l]), index=l)
        _check("mixer", rel_l2(trace["mixer"], fp32.mixer))
    _check("logits", rel_l2(trace["logits"], fp32.logits))
    if limits["decisive_positions"]:
        pos = np.array(limits["decisive_positions"], dtype=np.int64)
        engine_top = np.argmax(trace["logits"][pos], axis=1)
        oracle_top = np.argmax(fp32.logits[pos], axis=1)
        report["argmax"] = float(np.mean(engine_top == oracle_top))
        if report["argmax"] != 1.0:
            order.append("argmax")
    if trace["router"] is not None and limits["routing_bar"]:
        for l, router in enumerate(trace["router"]):
            agree = [np.array_equal(np.sort(router[t]), np.sort(fp32.router[l, t]))
                     for t in range(router.shape[0])]
            got = float(np.mean(agree))
            report["routing"][str(l)] = got
            if got < limits["routing_bar"][str(l)]:
                order.append("routing")
                break
    if strict_fp32 is not None:
        worst = max(v["e"] for v in report["checkpoints"].values())
        report["strict"] = {"limit": float(strict_fp32), "worst_e": worst,
                            "pass": bool(worst <= strict_fp32)}
        if not report["strict"]["pass"]:
            order.append("strict")
    if order:
        report["verdict"] = "FAIL"
        report["first_failure"] = order[0]
    return report


def run_compare(artifact_dir, bf16_dir, fp32_dir, control_dirs, *, spec, chunk_bytes,
                allow_buffered: bool = False, strict_fp32=None,
                cache_residents: bool = False) -> tuple:
    """Load the dumps fail-closed, derive the limits, gate the design on the controls, run
    the engine and compare. Returns (exit_code, report): 0 PASS, 1 FAIL or design gate,
    2 input error."""
    def _input_error(msg):
        return 2, {"verdict": "INPUT_ERROR", "exit_code": 2, "error": msg}

    try:
        bf16 = load_dump(bf16_dir, spec, dtype="bfloat16", artifact_dir=artifact_dir)
        fp32 = load_dump(fp32_dir, spec, dtype="float32", artifact_dir=artifact_dir)
        controls = [load_dump(d, spec, dtype="bfloat16", artifact_dir=artifact_dir)
                    for d in control_dirs]
    except ValueError as e:
        return _input_error(str(e))
    heads = [bf16, fp32] + controls
    if bf16.meta["mode"] == "incremental" and controls:
        return _input_error("an incremental comparison takes no control dumps")
    if bf16.meta["mode"] == "teacher_forced" and not controls:
        return _input_error("teacher_forced needs at least one control dump")
    for other in heads[1:]:
        if other.ids != bf16.ids or other.meta["mode"] != bf16.meta["mode"] \
                or other.meta["prefix"] != bf16.meta["prefix"]:
            return _input_error("the dumps must share ids, mode and prefix")
    for control in controls:
        if control.meta["control"] is None:
            return _input_error("a control dump must carry control meta")
    limits = derive_limits(bf16, fp32)
    checked = check_controls(limits, fp32, controls)
    bad = [c for c in checked if not c["separable"]]
    if bad:
        return 1, {"verdict": "DESIGN_GATE_FAILED", "exit_code": 1, "controls": checked,
                   "limits": limits,
                   "error": "per-layer rel_l2 cannot separate noise from a wrong expert at "
                            f"layer {bad[0]['layer']}: stop and ask"}
    engine = Qwen4RefEngine.open(artifact_dir, spec, chunk_bytes=chunk_bytes,
                                 allow_buffered=allow_buffered, verify_hashes=True,
                                 cache_residents=cache_residents)
    try:
        trace = engine_trace(engine, fp32)
    finally:
        engine.close()
    report = compare(trace, fp32, limits, strict_fp32=strict_fp32)
    code = 0 if report["verdict"] == "PASS" else 1
    report["exit_code"] = code
    report["limits"] = limits
    report["controls"] = checked
    return code, report

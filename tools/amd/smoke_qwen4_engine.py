#!/usr/bin/env python3
"""Window smoke of the Qwen4 serving loop: the first verified tokens of the real artifact.

The procedure, the exit codes and the records are written in tools/amd/ENGINE-SMOKE-WINDOW.md.
The argmax checks are an exact binomial-tail rule and the generated positions also carry a
shift-first KL ceiling (see `judge_tile`). Five subcommands: `plan` (the declared budget, no artifact, no torch), `engine` (one QSA tile of
the GPU engine, or the numpy twin rehearsal), `reference` (the fp64 reference engine over the
tile's own greedy sequence, torch blocked), `judge` (the binding bars) and `record` (the
measurement record and its log line). Nothing here takes a time or a throughput.

Exit codes: 0 ok or PASS, 1 FAIL or an unexpected error, 2 an input or environment refusal,
3 a tile error, 75 the memory guard refused, 76 the memory guard cut.

Top-level imports are the standard library and numpy plus the pure repository modules: torch
loads only inside the torch path.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import calibrate_contract  # noqa: E402
import q7_qsa_tile as q7  # noqa: E402
from slotstream_spark.kernels import layout, tuning  # noqa: E402
from slotstream_spark.model.families import QWEN4, pack_qwen4, qwen4_artifact, qwen4_parity  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine  # noqa: E402
from slotstream_spark.model.families.qwen4_tokenizer import Qwen4Tokenizer  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine, TileError  # noqa: E402

SMOKE_TEXT = "A short sentence for the engine smoke test: the cat sat on the mat and looked out."
NEW_TOKENS = 8
POOL_RECORDS = 128
GROUP_EXPERTS = 64
PREFILL_CHUNK = 256
REFERENCE_BUDGET_BYTES = 4 << 30
REFERENCE_EXPERT_CACHE = 64
REFERENCE_CHUNK = 8
LABEL = "familias-qwen4-engine-smoke"
_LOGITS = tomllib.loads((ROOT / "slotstream_spark/config/numeric_contract.toml").read_text())["logits"]
# top1_min is the calibrated approval bar; top1_floor is only the validity floor of that limit.
TOP1_MIN = _LOGITS["top1_min"]
P0 = 1.0 - TOP1_MIN
KL_MAX = _LOGITS["kl_max_ceiling_nats"]
TAIL_MIN = 0.01
RC_OK, RC_FAIL, RC_REFUSED, RC_TILE, RC_GUARD, RC_CUT = 0, 1, 2, 3, 75, 76
TILE_FILE = re.compile(r"^engine-m(\d+)\.json$")


class Refused(Exception):
    """An input or environment refusal (exit 2)."""


# --- helpers -------------------------------------------------------------------------------
def prompt_sha256(ids) -> str:
    return hashlib.sha256(",".join(str(int(t)) for t in ids).encode()).hexdigest()


def smoke_prompt() -> list:
    return [int(t) for t in Qwen4Tokenizer.vendored().encode_ordinary(SMOKE_TEXT)]


def load_prompt(path):
    if path is None:
        return smoke_prompt()
    try:
        ids = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"--prompt-ids is unreadable: {e}") from e
    if not isinstance(ids, list) or not ids or not all(isinstance(t, int) for t in ids):
        raise Refused("--prompt-ids must hold a JSON list of ints")
    return ids


def env_dir_problems(environ) -> list:
    """HOME and TRITON_CACHE_DIR must each name an existing writable directory."""
    return [f"{key} must name an existing writable directory"
            for key in ("HOME", "TRITON_CACHE_DIR") if not q7._writable_dir(environ.get(key))]


def torch_refusals(environ) -> list:
    """Every reason the torch path cannot run here (empty when it can)."""
    try:
        import torch
    except ImportError:
        return ["torch is not importable: the torch path runs in the AMD container only"]
    problems = []
    if not getattr(torch.version, "hip", None):
        problems.append("the runtime is not HIP")
    elif not torch.cuda.is_available():
        problems.append("no HIP device")
    else:
        arch = torch.cuda.get_device_properties(0).gcnArchName
        if not str(arch).startswith("gfx1151"):
            problems.append(f"device {arch} is not gfx1151")
    ok, message = q7.versions_match(q7.expected_versions((ROOT / "requirements-amd.lock").read_text()))
    if not ok:
        problems.append(message)
    return problems + env_dir_problems(environ)


def tile_group(spec) -> int:
    return spec.num_attention_heads // spec.num_key_value_heads


def discover_tiles(out, spec) -> list:
    """The `engine-m<N>.json` files of `out`, validated against the GQA group and ordered
    numerically. Under the real spec both Q7 variants must be present."""
    found = {}
    try:
        entries = list(Path(out).iterdir())
    except OSError as e:
        raise Refused(f"the output directory is unreadable: {e}") from e
    for path in entries:
        match = TILE_FILE.match(path.name)
        if match:
            found[int(match.group(1))] = path
    for n in found:
        try:
            layout.qsa_block_m(tile_group(spec), n)
        except ValueError as e:
            raise Refused(f"engine-m{n}.json: {e}") from e
    if spec == QWEN4:
        missing = [n for n in layout.q7_variants(spec) if n not in found]
        if missing:
            raise Refused(f"the Q7 tiles {missing} have no engine file in the output directory")
    if not found:
        raise Refused("no engine-m<N>.json in the output directory")
    return [(n, found[n]) for n in sorted(found)]


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"{Path(path).name} is unreadable: {e}") from e


def write_json(path, obj) -> None:
    pack_qwen4.atomic_write_json(path, obj)


def load_arrays(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def rel_l2(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(b)
    return float("nan") if denom == 0.0 else float(np.linalg.norm(a - b) / denom)


def top1_agreement(a, b) -> float:
    return float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))


def binomial_tail(fails, n, p0) -> float:
    """Exact P(X >= fails) for X ~ Binomial(n, p0)."""
    return float(sum(math.comb(n, k) * p0 ** k * (1.0 - p0) ** (n - k)
                     for k in range(max(fails, 0), n + 1)))


def argmax_tail(a, b, p0=P0):
    """(rate, fails, n, tail): the argmax disagreements of `a` against `b` and their exact
    binomial tail under the per-position failure rate `p0`."""
    agree = np.argmax(a, axis=1) == np.argmax(b, axis=1)
    n = int(agree.shape[0])
    fails = n - int(agree.sum())
    return float(agree.mean()), fails, n, binomial_tail(fails, n, p0)


def kl_shift_first(ref, other):
    """Per-position KL(ref -> other) exactly as tools/calibrate_contract.py defines it."""
    return calibrate_contract.logits_metrics(ref, other)[0]


def guard_verdict(out, exc, guard_events) -> int:
    rc = exc.exit_code
    write_json(Path(out) / "verdict.json",
               {"rc": rc, "verdict": "GUARD_REFUSED" if rc == RC_GUARD else "GUARD_CUT",
                "detail": str(exc), "guard_events": guard_events})
    print(f"smoke: {exc}", file=sys.stderr)
    return rc


def budget_for_capture(need) -> dict:
    """The declared budget with the allowance key renamed, so no capture key names a clock."""
    return {("allowance" if key == "runtime" else key): value for key, value in need.items()}


# --- plan -------------------------------------------------------------------------------------
def cmd_plan(args, spec, chunk_bytes) -> int:
    need = rt.need_bytes(spec, window=spec.serving_window, pool_records=POOL_RECORDS,
                         prefill_chunk=PREFILL_CHUNK)
    ids = smoke_prompt()
    plan = {"budget": need,
            "guard_min_mem_available": pack_qwen4.DM12_FLOOR_BYTES + need["peak_bytes"],
            "own_device_gtt_mib": (need["table"] + need["residents"] + need["pool"]
                                   + need["caches"] + need["states"]) >> 20,
            "neighbor_gtt_limit_mib": (rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB
                                       + ((need["table"] + need["residents"] + need["pool"]
                                           + need["caches"] + need["states"]) >> 20)),
            "q7_variants": list(layout.q7_variants(spec)),
            "top1_min": TOP1_MIN,
            "new_tokens": NEW_TOKENS, "pool_records": POOL_RECORDS,
            "group_experts": GROUP_EXPERTS, "prefill_chunk": PREFILL_CHUNK,
            "prompt": {"count": len(ids), "ids": ids, "sha256": prompt_sha256(ids)}}
    print(json.dumps(plan, sort_keys=True))
    return RC_OK


# --- engine -----------------------------------------------------------------------------------
def build_env(args, spec) -> dict:
    env = {"device_key": tuning.device_key(),
           "manifest_sha256": qwen4_parity.manifest_sha256(args.artifact),
           "modeling_sha256": qwen4_parity.modeling_sha256()}
    if args.backend == "twin":
        env["mode"] = "twin"
        return env
    import importlib.metadata
    import torch
    env.update({"mode": "torch", "torch": torch.__version__,
                "triton": importlib.metadata.version("triton"), "hip": str(torch.version.hip),
                "gcn_arch": str(torch.cuda.get_device_properties(0).gcnArchName)})
    return env


def write_env(out, env) -> None:
    path = Path(out) / "env.json"
    if path.exists():
        if read_json(path) != env:
            raise Refused("env.json differs from this environment: a capture cannot mix two")
        return
    write_json(path, env)


class OpsSpy:
    """Counts the calls of the `qwen4_ops` entries the engine must consume (torch path)."""

    def __init__(self, names):
        from slotstream_spark.kernels import qwen4_ops
        self.module = qwen4_ops
        self.counts = {name: 0 for name in names}
        self.originals = {name: getattr(qwen4_ops, name) for name in names}
        for name in names:
            setattr(qwen4_ops, name, self._wrap(name))

    def _wrap(self, name):
        original = self.originals[name]

        def wrapped(*args, **kwargs):
            self.counts[name] += 1
            return original(*args, **kwargs)
        return wrapped

    def restore(self):
        for name, original in self.originals.items():
            setattr(self.module, name, original)


def make_backend(kind):
    if kind == "twin":
        from slotstream_spark.runtime.qwen4_backend_np import TwinBackend
        return TwinBackend()
    from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend
    return TorchBackend("cuda")


def cmd_engine(args, spec, chunk_bytes, environ) -> int:
    out, arrays = Path(args.out), Path(args.arrays)
    n = args.block_m
    try:
        layout.qsa_block_m(tile_group(spec), n)
    except ValueError as e:
        raise Refused(str(e)) from e
    if (out / f"engine-m{n}.json").exists():
        raise Refused(f"{out.name}/engine-m{n}.json exists: a tile result is never overwritten")
    if args.spy_ops and args.backend != "torch":
        raise Refused("--spy-ops needs --backend torch")
    if not spec.top_k <= args.group_experts <= args.pool_records < spec.num_experts:
        raise Refused("pool bounds: need top_k <= group_experts <= pool_records < num_experts")
    prompt = load_prompt(args.prompt_ids)
    sha = prompt_sha256(prompt)
    teacher = None
    if args.teacher_from:
        teacher = read_json(args.teacher_from)
        if teacher.get("status") != "ok":
            raise Refused("--teacher-from names a tile that did not finish ok")
        if teacher.get("prompt_sha256") != sha:
            raise Refused("--teacher-from was made over another prompt")
    if args.backend == "torch":
        problems = torch_refusals(environ)
        if problems:
            raise Refused("; ".join(problems))
    elif tuning.device_key() != "gfx1151":
        raise Refused("the twin rehearsal needs the gfx1151 tuning key")
    out.mkdir(parents=True, exist_ok=True)
    arrays.mkdir(parents=True, exist_ok=True)
    write_env(out, build_env(args, spec))
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    need = rt.need_bytes(spec, window=spec.serving_window, pool_records=args.pool_records,
                         prefill_chunk=args.prefill_chunk)
    guard = rt.engine_guard(args.meminfo, need, drm_root=args.drm_root)
    try:
        raw = Qwen4Loader(args.artifact, spec, chunk_bytes=chunk_bytes,
                          allow_buffered=args.allow_buffered)
    except (OSError, ValueError, KeyError) as e:
        raise Refused(f"cannot open the artifact: {type(e).__name__}") from e
    counting = rt.CountingLoader(raw)
    spy = OpsSpy(rt.QWEN4_OPS_USED) if args.spy_ops else None
    base = {"block_m": n, "backend": args.backend, "prompt_ids": prompt, "prompt_sha256": sha,
            "new_tokens": args.new_tokens}
    try:
        if not args.no_verify:
            failures = raw.verify_hashes()
            if failures:
                raise Refused("artifact hashes differ: " + "; ".join(failures))
        engine = Qwen4Engine(make_backend(args.backend), counting, pool_records=args.pool_records,
                             group_experts=args.group_experts, prefill_chunk=args.prefill_chunk,
                             block_m=n, guard=guard)
        tf_logits, trace = engine.prefill(prompt, capture=True)
        engine.reset()
        rows = []
        tokens, info = engine.generate(prompt, args.new_tokens, stop_ids=(),
                                       on_logits=lambda row: rows.append(np.array(row)))
        saved = {"tf_logits": tf_logits, "tf_hidden": np.stack(trace.hidden),
                 "tf_mixer": trace.mixer, "tf_router": np.stack(trace.router),
                 "gen_logits": np.stack(rows)}
        if teacher is not None:
            seq = prompt + [int(t) for t in teacher["greedy"][:-1]]
            forced = engine.prefill(seq)
            first = len(prompt) - 1
            saved["tf_gen_logits"] = forced[first:first + args.new_tokens]
        np.savez(arrays / f"engine-m{n}.npz",
                 **{k: np.asarray(v, dtype=np.float32 if np.asarray(v).dtype.kind == "f"
                                  else np.asarray(v).dtype) for k, v in saved.items()})
        result = dict(base, status="ok", greedy=tokens, info=info,
                      ledger=engine.ledger.to_json(), pool=engine.pool.counters(), pool_observed=engine.pool.observed(),
                      loader_calls=counting.summary(), guard_events=guard.events,
                      budget=budget_for_capture(need), arrays=f"engine-m{n}.npz",
                      teacher_from=bool(teacher is not None))
        if spy is not None:
            result["ops_calls"] = dict(spy.counts)
        write_json(out / f"engine-m{n}.json", result)
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return guard_verdict(out, e, guard.events)
    except TileError as e:
        write_json(out / f"engine-m{n}.json", dict(base, status="tile_error",
                                                    detail=str(e), guard_events=guard.events))
        print(f"smoke: tile {n} failed to compile or launch: {e}", file=sys.stderr)
        return RC_TILE
    except Refused:
        raise
    except Exception as e:
        write_json(out / f"engine-m{n}.json", dict(base, status="error",
                                                    error_class=type(e).__name__,
                                                    guard_events=guard.events))
        print(f"smoke: tile {n} stopped on {type(e).__name__}", file=sys.stderr)
        return RC_FAIL
    finally:
        if spy is not None:
            spy.restore()
        raw.close()


# --- reference -----------------------------------------------------------------------------------
def run_sequence(engine, seq, guard) -> dict:
    """The fp64 reference over `seq` in chunks of 8, the point 3 engine keeping its caches."""
    engine.reset()
    buffer = rt.TraceBuffer()
    start = 0
    while start < len(seq):
        chunk = seq[start:start + REFERENCE_CHUNK]
        _, trace = engine.forward(chunk, capture=True)
        buffer.add_chunk(trace.hidden, trace.mixer, trace.logits, trace.router)
        guard.checkpoint(f"reference@{engine.pos}")
        start = start + len(chunk)
    trace = buffer.build(seq)
    return {"logits": trace.logits.astype(np.float32),
            "hidden": np.stack(trace.hidden).astype(np.float32),
            "mixer": trace.mixer.astype(np.float32),
            "router": np.stack(trace.router).astype(np.int32)}


def cmd_reference(args, spec, chunk_bytes, environ) -> int:
    out, arrays = Path(args.out), Path(args.arrays)
    tiles = discover_tiles(out, spec)
    infos = {n: read_json(path) for n, path in tiles}
    ok = [n for n, _ in tiles if infos[n].get("status") == "ok"]
    if not ok:
        raise Refused("no tile finished ok: nothing to compare against")
    prompt = infos[ok[0]]["prompt_ids"]
    if any(infos[n]["prompt_sha256"] != prompt_sha256(prompt) for n in ok):
        raise Refused("the ok tiles were run over different prompts")
    arrays.mkdir(parents=True, exist_ok=True)
    guard = rt.NeighborGuard(args.meminfo, pack_qwen4.DM12_FLOOR_BYTES, REFERENCE_BUDGET_BYTES,
                             own_device_mib=0,
                             drm_root=args.drm_root)
    missing = object()
    saved_torch = sys.modules.get("torch", missing)
    sys.modules["torch"] = None
    engine = None
    try:
        guard.preflight()
        try:
            engine = Qwen4RefEngine.open(args.artifact, spec, chunk_bytes=chunk_bytes,
                                         allow_buffered=args.allow_buffered,
                                         verify_hashes=not args.no_verify,
                                         cache_residents=False,
                                         expert_cache_records=REFERENCE_EXPERT_CACHE)
        except (OSError, KeyError) as e:
            raise Refused(f"cannot open the artifact: {type(e).__name__}") from e
        guard.checkpoint("open")
        first = infos[ok[0]]["greedy"]
        sequences = {"reference.npz": prompt + [int(t) for t in first[:-1]]}
        tile_arrays = {str(ok[0]): "reference.npz"}
        np.savez(arrays / "reference.npz", **run_sequence(engine, sequences["reference.npz"], guard))
        for n in ok[1:]:
            greedy = infos[n]["greedy"]
            if greedy == first:
                tile_arrays[str(n)] = "reference.npz"
                continue
            name = f"reference-m{n}.npz"
            sequences[name] = prompt + [int(t) for t in greedy[:-1]]
            np.savez(arrays / name, **run_sequence(engine, sequences[name], guard))
            tile_arrays[str(n)] = name
        write_json(out / "reference.json", {"status": "ok", "sequences": sequences,
                                            "tile_arrays": tile_arrays,
                                            "guard_events": guard.events})
        return RC_OK
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return guard_verdict(out, e, guard.events)
    finally:
        if engine is not None:
            engine.close()
        if saved_torch is missing:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch


# --- judge ---------------------------------------------------------------------------------------------
def judge_tile(n, info, mine, ref_arrays, spec) -> dict:
    """The binding checks of one ok tile over the full denominator of `new_tokens` positions."""
    new = info["new_tokens"]
    count = len(info["prompt_ids"])
    first = count - 1
    checks = {}

    def check(name, ok, value=None):
        checks[name] = {"ok": bool(ok), "value": None if value is None else float(value)}

    finite = all(np.isfinite(mine[k]).all() for k in ("tf_logits", "gen_logits", "tf_hidden", "tf_gen_logits", "tf_mixer")
                  if k in mine)
    check("finite", finite)
    check("g0", info["greedy"][0] == int(np.argmax(mine["tf_logits"][-1])))
    ref_logits = ref_arrays["tile"]["logits"]
    def argmax_check(name, a, b):
        rate, fails, n, tail = argmax_tail(a, b)
        checks[name] = {"ok": bool(tail >= TAIL_MIN), "value": float(rate), "fails": fails,
                        "n": n, "tail": tail}

    argmax_check("tf_top1", mine["tf_logits"], ref_logits[:count])
    argmax_check("greedy_top1", mine["gen_logits"], ref_logits[first:first + new])
    if "tf_gen_logits" in mine:
        argmax_check("tf_gen_top1", mine["tf_gen_logits"], ref_arrays["first"]["logits"][first:first + new])
    kl = kl_shift_first(ref_logits[first:first + new], mine["gen_logits"])
    check("kl_gen", bool(np.isfinite(kl).all()) and float(kl.max()) <= KL_MAX, float(kl.max()))
    ledger = info["ledger"]["entries"]
    reads = sum(e["record_reads"] for e in ledger)
    size = spec.expert_record.bytes_total
    ledger_bytes = sum(e["record_bytes"] for e in ledger)
    seen = info["loader_calls"].get("read_records_bytes")
    check("ledger_bytes", seen is not None and ledger_bytes == seen and ledger_bytes == reads * size)
    cap = spec.num_layers * spec.top_k
    check("decode_reads", all(e["record_reads"] <= cap for e in ledger if e["kind"] == "decode"))
    seen_pool = info.get("pool_observed") or {}
    check("pool_bound", bool(seen_pool)
          and seen_pool["max_call_experts"] <= seen_pool["group_experts"]
          and info["pool"]["max_layer_resident"] <= seen_pool["records"] < spec.num_experts)
    calls = info["loader_calls"]
    check("no_bulk_reads", calls["calls"]["read_layer"] == 0 and calls["calls"]["read_chunk"] == 0)
    check("one_id_per_read", all(c == 1 for c in calls["read_records_ids_per_call"])
          and calls["calls"]["read_records"] == info["pool"]["record_reads"])
    if "ops_calls" in info:
        check("ops_consumed", all(info["ops_calls"].get(name, 0) >= 1
                                  for name in rt.QWEN4_OPS_USED))
    hidden = [rel_l2(mine["tf_hidden"][l], ref_arrays["tile"]["hidden"][l][:count])
              for l in range(mine["tf_hidden"].shape[0])]
    agree = [float(np.mean([np.array_equal(mine["tf_router"][l][t],
                                           ref_arrays["tile"]["router"][l][t])
                            for t in range(count)]))
             for l in range(mine["tf_router"].shape[0])]
    text = None
    if spec == QWEN4:
        try:
            text = Qwen4Tokenizer.vendored().decode(info["greedy"])
        except ValueError:
            pass
    return {"block_m": n, "status": "ok", "greedy": info["greedy"], "checks": checks,
            "info": {"layer_rel_l2": hidden, "mixer_rel_l2": rel_l2(mine["tf_mixer"],
                                                                     ref_arrays["tile"]["mixer"][:count]),
                     "logits_rel_l2": rel_l2(mine["tf_logits"], ref_logits[:count]),
                     "kl_gen_mean_nats": float(kl.mean()),
                     "routing_agreement": agree, "greedy_text": text},
            "pool": info["pool"]}


def cmd_judge(args, spec, chunk_bytes, environ) -> int:
    out, arrays = Path(args.out), Path(args.arrays)
    tiles = discover_tiles(out, spec)
    infos = {n: read_json(path) for n, path in tiles}
    results = []
    failures = []
    ok_tiles = [n for n, _ in tiles if infos[n].get("status") == "ok"]
    ref = read_json(out / "reference.json") if ok_tiles else None
    if ok_tiles and ref is None:
        raise Refused("reference.json is missing")
    cache = {}

    def ref_arrays_of(name):
        if name not in cache:
            cache[name] = load_arrays(arrays / name)
        return cache[name]

    for n, _ in tiles:
        info = infos[n]
        if info.get("status") != "ok":
            results.append({"block_m": n, "status": info.get("status"),
                            "error_class": info.get("error_class")})
            if info.get("status") == "error":
                failures.append(f"tile {n}: status error")
            continue
        mine = load_arrays(arrays / info["arrays"])
        tile_ref = ref_arrays_of(ref["tile_arrays"][str(n)])
        first_ref = ref_arrays_of(ref["tile_arrays"][str(ok_tiles[0])])
        result = judge_tile(n, info, mine, {"tile": tile_ref, "first": first_ref}, spec)
        results.append(result)
        bad = [name for name, c in result["checks"].items() if not c["ok"]]
        if bad:
            failures.append(f"tile {n}: {', '.join(bad)}")
    if not ok_tiles:
        failures.append("no tile finished ok")
    if spec == QWEN4 and not any("ops_calls" in infos[n] for n in ok_tiles):
        failures.append("no ok tile carries ops_calls")
    verdict = "PASS" if not failures else "FAIL"
    first_failure = failures[0] if failures else None
    summary = {"label": LABEL, "verdict": verdict, "first_failure": first_failure,
               "new_tokens": infos[tiles[0][0]].get("new_tokens"),
               "prompt_count": len(infos[tiles[0][0]].get("prompt_ids", [])),
               "prompt_sha256": infos[tiles[0][0]].get("prompt_sha256"),
               "top1_min": TOP1_MIN, "p0": P0, "tail_min": TAIL_MIN,
               "kl_max_ceiling_nats": KL_MAX, "tiles": results}
    write_json(out / "smoke-summary.json", summary)
    rc = RC_OK if verdict == "PASS" else RC_FAIL
    write_json(out / "verdict.json", {"rc": rc, "verdict": verdict, "first_failure": first_failure})
    print(f"smoke: {verdict}" + (f" ({first_failure})" if first_failure else ""))
    return rc


# --- record --------------------------------------------------------------------------------------------------
def backend_line(env) -> str:
    if env.get("mode") == "twin":
        return f"Backend: numpy twin rehearsal, tuning key {env['device_key']}"
    return (f"Backend: torch {env['torch']}, triton {env['triton']}, HIP {env['hip']}, "
            f"device {env['gcn_arch']}, tuning key {env['device_key']}")


def cmd_record(args, spec, chunk_bytes, environ) -> int:
    capture = Path(args.capture)
    summary = read_json(capture / "smoke-summary.json")
    verdict = read_json(capture / "verdict.json")
    env = read_json(capture / "env.json")
    cap_id = Path(args.cap_rel.rstrip("/")).name
    if args.log_line:
        print(f"- {args.date} Qwen4 engine smoke: record {LABEL}, verdict {summary['verdict']}, "
              f"capture {cap_id}; {len(summary['tiles'])} tiles judged over "
              f"{summary['new_tokens']} greedy positions by the binomial-tail argmax rule "
              f"(per-position failure rate {summary['p0']:.3f}, tail at least {summary['tail_min']}) "
              f"and a KL ceiling of {summary['kl_max_ceiling_nats']} nats; no timing was taken.")
        return RC_OK
    backend = backend_line(env) + (f", image {args.image_digest}" if args.image_digest else "")
    tiles = [t for t in summary["tiles"]]
    lines = [f"# {LABEL}: the Qwen4 serving loop generates {summary['new_tokens']} greedy tokens "
             f"and the fp64 reference agrees",
             f"Date: {args.date}",
             f"Capture: {args.cap_rel.rstrip('/')}/",
             "Command: python tools/amd/smoke_qwen4_engine.py engine, reference and judge, in the "
             "order of tools/amd/ENGINE-SMOKE-WINDOW.md",
             backend,
             f"Prompt: {summary['prompt_count']} ids, sha256 {summary['prompt_sha256']}",
             "",
             "| tile | status | g0 | tf_top1 | greedy_top1 | tf_gen_top1 | kl_gen max | record reads | misses |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in tiles:
        if t["status"] != "ok":
            lines.append(f"| {t['block_m']} | {t['status']} | | | | | | | |")
            continue
        c = t["checks"]

        def cell(name):
            return "" if name not in c else (f"{c[name]['value']:.3f}" if c[name]["value"] is not None
                                             else str(c[name]["ok"]))
        lines.append(f"| {t['block_m']} | ok | {c['g0']['ok']} | {cell('tf_top1')} | "
                     f"{cell('greedy_top1')} | {cell('tf_gen_top1')} | {cell('kl_gen')} | "
                     f"{t['pool']['record_reads']} | {t['pool']['misses']} |")
    ok_tiles = [t for t in tiles if t["status"] == "ok"]
    if ok_tiles:
        t = ok_tiles[0]
        lines += ["", f"INFO per-layer relative L2 of tile {t['block_m']} against the reference "
                      f"(not a bar):", "", "| layer | rel_l2 | routing agreement |", "|---|---|---|"]
        for l, (r, a) in enumerate(zip(t["info"]["layer_rel_l2"], t["info"]["routing_agreement"])):
            lines.append(f"| {l} | {r:.4f} | {a:.3f} |")
        lines.append(f"| mixer | {t['info']['mixer_rel_l2']:.4f} | |")
        lines.append(f"| logits | {t['info']['logits_rel_l2']:.4f} | |")
    if verdict["verdict"] == "PASS":
        reason = (f"every ok tile passes the binomial-tail argmax rule against the fp64 reference "
                  f"(top1_min {summary['top1_min']:.3f}, tail at least {summary['tail_min']}) and the "
                  f"KL ceiling of {summary['kl_max_ceiling_nats']} nats over {summary['new_tokens']} "
                  f"positions, and the ledger and pool invariants hold; nothing was timed")
    else:
        reason = f"first failure {summary['first_failure']}; nothing was timed"
    lines += ["", f"Verdict: {verdict['verdict']} — {reason}"]
    print("\n".join(lines))
    return RC_OK


# --- main ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    eng = sub.add_parser("engine")
    eng.add_argument("--artifact", required=True)
    eng.add_argument("--out", required=True)
    eng.add_argument("--arrays", required=True)
    eng.add_argument("--backend", choices=("torch", "twin"), required=True)
    eng.add_argument("--block-m", type=int, required=True)
    eng.add_argument("--new-tokens", type=int, default=NEW_TOKENS)
    eng.add_argument("--pool-records", type=int, default=POOL_RECORDS)
    eng.add_argument("--group-experts", type=int, default=GROUP_EXPERTS)
    eng.add_argument("--prefill-chunk", type=int, default=PREFILL_CHUNK)
    eng.add_argument("--prompt-ids", default=None)
    eng.add_argument("--meminfo", default="/proc/meminfo")
    eng.add_argument("--drm-root", default=rt.DRM_ROOT)
    eng.add_argument("--oom-path", default="/proc/self/oom_score_adj")
    eng.add_argument("--allow-buffered", action="store_true")
    eng.add_argument("--no-verify", action="store_true")
    eng.add_argument("--teacher-from", default=None)
    eng.add_argument("--spy-ops", action="store_true")
    ref = sub.add_parser("reference")
    ref.add_argument("--artifact", required=True)
    ref.add_argument("--out", required=True)
    ref.add_argument("--arrays", required=True)
    ref.add_argument("--meminfo", default="/proc/meminfo")
    ref.add_argument("--drm-root", default=rt.DRM_ROOT)
    ref.add_argument("--allow-buffered", action="store_true")
    ref.add_argument("--no-verify", action="store_true")
    judge = sub.add_parser("judge")
    judge.add_argument("--out", required=True)
    judge.add_argument("--arrays", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--capture", required=True)
    rec.add_argument("--cap-rel", required=True)
    rec.add_argument("--date", required=True)
    rec.add_argument("--image-digest", default=None)
    rec.add_argument("--log-line", action="store_true")
    return parser


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES, environ=None) -> int:
    import os
    environ = os.environ if environ is None else environ
    try:
        args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else RC_REFUSED
    commands = {"plan": cmd_plan, "engine": cmd_engine, "reference": cmd_reference,
                "judge": cmd_judge, "record": cmd_record}
    try:
        if args.command == "plan":
            return cmd_plan(args, spec, chunk_bytes)
        return commands[args.command](args, spec, chunk_bytes, environ)
    except Refused as e:
        print(f"smoke: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())

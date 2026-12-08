#!/usr/bin/env python3
"""DR2 goldens CLI: the numpy fp64 reference engine on the real qwen4-mixb-v1 artifact against
the bf16 oracle dumps, under the pre-registered rule parity31-real-v1. Torch free: when run as
a script it blocks the torch import before anything else, and the summary records that.

Usage (placeholders only):

  PYTHONPATH=<repo> python tools/amd/goldens_qwen4.py trace   --artifact <artifact-dir> \
      --dumps <dumps-dir> --ids <ids.json> --out <out-dir> --dump <dump-name>
  PYTHONPATH=<repo> python tools/amd/goldens_qwen4.py compare --artifact <artifact-dir> \
      --dumps <dumps-dir> --ids <ids.json> --out <out-dir>
  PYTHONPATH=<repo> python tools/amd/goldens_qwen4.py compare-v2 --artifact <artifact-dir> \
      --dumps <dumps-dir> --ids <ids.json> --out <out-dir> [--v1-verdict <verdict.json>]
  PYTHONPATH=<repo> python tools/amd/goldens_qwen4.py run     --artifact <artifact-dir> \
      --dumps <dumps-dir> --ids <ids.json> --out <out-dir>

`trace` runs the engine once for one dump and writes a hashed trace directory (an existing,
valid one is kept). `compare` re-hashes every trace, judges every dump and writes the verdict
files and SHA256SUMS. `compare-v2` judges under the dual-track rule parity31-real-v2: it keeps
the free traces (with `--v1-verdict`, only those whose manifest sha256 matches the first run's
verdict, else it re-traces them), runs one pinned forward per dump with the oracle's expert
ids, and writes the v2 verdict files. `run` does both in one process, reading the traces back from disk.

Every invocation prints exactly one JSON line on stdout; progress goes to stderr.

Exit codes: 0 PASS (or a trace written or already present), 1 FAIL or design gate, 2 usage,
input or integrity error, 75 refused by the memory guard, 76 cut by the memory guard.
"""
import sys

if __name__ == "__main__":
    sys.modules["torch"] = None   # nothing on the comparison path may import torch

sys.dont_write_bytecode = True   # no __pycache__ in a read-only tree

import argparse   # noqa: E402
import json   # noqa: E402
import shutil   # noqa: E402
import time   # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from oracle_qwen4 import read_ids   # noqa: E402

from slotstream_spark.model.families import qwen4_artifact, qwen4_goldens, qwen4_parity   # noqa: E402
from slotstream_spark.model.families.pack_qwen4 import (   # noqa: E402
    MemoryGuard, PackError, check_out_dir, ensure_oom_score_adj)
from slotstream_spark.model.families.qwen4 import QWEN4   # noqa: E402

GOLDENS_BUDGET_BYTES = 4 << 30


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="goldens_qwen4", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("trace", "compare", "compare-v2", "run"):
        s = sub.add_parser(name)
        s.add_argument("--artifact", required=True, help="the qwen4-mixb-v1 artifact directory")
        s.add_argument("--dumps", required=True, help="the directory holding the dump-* dirs")
        s.add_argument("--ids", required=True, help="JSON file holding the list of token ids")
        s.add_argument("--out", required=True, help="the output directory")
        s.add_argument("--allow-buffered", action="store_true")
        s.add_argument("--meminfo", default="/proc/meminfo")
        s.add_argument("--oom-adj-path", default="/proc/self/oom_score_adj")
        if name == "trace":
            s.add_argument("--dump", required=True, help="the dump name to trace")
        if name == "compare-v2":
            s.add_argument("--v1-verdict", default=None,
                           help="verdict.json of the first run: its trace sha256 gate the reuse "
                                "of the free traces")
    return p


def _log(message: str) -> None:
    print(f"[goldens] {message}", file=sys.stderr)


def _emit(payload: dict) -> None:
    print(json.dumps(payload, allow_nan=False), flush=True)


def _compare_path(args, spec, faithful, dumps, started) -> int:
    """Read every trace back from disk, judge, summarize and write the outputs."""
    out = Path(args.out)
    dumps_dir = Path(args.dumps)
    ids = list(dumps[faithful].ids)
    traces = {}
    for name in dumps:
        traces[name] = qwen4_goldens.read_trace(out, name, dumps_dir / name, ids=ids,
                                                artifact_dir=args.artifact, spec=spec)
    _log(f"read {len(traces)} traces; judging")
    verdicts = {}
    for name, dump in dumps.items():
        consistency = (None if name == faithful else
                       qwen4_goldens.control_consistency(dumps[faithful], dump))
        verdicts[name] = qwen4_goldens.judge_dump(name, dump, dumps[faithful], traces[name],
                                                  traces[faithful], consistency, spec)
        _log(f"{name}: {verdicts[name]['verdict']}")
    rc, summary = qwen4_goldens.summarize(
        verdicts, faithful, ids=ids,
        artifact_manifest_sha256=qwen4_parity.manifest_sha256(args.artifact),
        traces={n: {"manifest_sha256": t["manifest_sha256"],
                    "torch_blocked": t["manifest"].get("torch_blocked", False)}
                for n, t in traces.items()},
        runtime={"torch_blocked": sys.modules.get("torch", 0) is None,
                 "wall_s": round(time.perf_counter() - started, 3)})
    digest = qwen4_goldens.write_outputs(out, verdicts, summary)
    _emit({"stage": args.command, "exit_code": rc, "verdict": summary["verdict"],
           "first_failure": summary["first_failure"], "verdict_sha256": digest})
    return rc


def _compare_v2_path(args, spec, faithful, dumps, started, guard, chunk_bytes) -> int:
    """The dual-track compare: free traces (kept when they match the first run's verdict, else
    re-traced), one pinned forward per dump, the v2 judge, the v2 summary and the outputs."""
    out = Path(args.out)
    dumps_dir = Path(args.dumps)
    ids = list(dumps[faithful].ids)
    names = list(dumps)
    source = {}
    v1_traces = None
    if args.v1_verdict:
        v1_traces = json.loads(Path(args.v1_verdict).read_text()).get("traces") or {}
    retrace = []
    for name in names:
        if v1_traces is None:
            source[name] = "as-given"
            continue
        manifest = out / f"trace-{name}" / "trace.json"
        if manifest.is_file() and qwen4_goldens._sha256_path(manifest) == v1_traces.get(name):
            source[name] = "reused-v1"
            continue
        if (out / f"trace-{name}").exists():
            shutil.rmtree(out / f"trace-{name}")
        source[name] = "retraced"
        retrace.append(name)
    if retrace:
        _log(f"re-tracing {len(retrace)} free forwards that do not match the first run")
        qwen4_goldens.trace_dumps(
            args.artifact, dumps, retrace, spec, out, dumps_dir=args.dumps,
            chunk_bytes=chunk_bytes, allow_buffered=args.allow_buffered,
            checkpoint=guard.checkpoint)
    traces = {}
    for name in names:
        traces[name] = qwen4_goldens.read_trace(out, name, dumps_dir / name, ids=ids,
                                                artifact_dir=args.artifact, spec=spec)
    missing = [n for n in names if not (out / f"trace-pinned-{n}").exists()]
    if missing:
        _log(f"pinned forwards for {len(missing)} of {len(names)} dumps")
        pins = {n: np.asarray(dumps[n].router).astype(np.int64) for n in missing}
        qwen4_goldens.trace_dumps(
            args.artifact, dumps, missing, spec, out, dumps_dir=args.dumps,
            chunk_bytes=chunk_bytes, allow_buffered=args.allow_buffered,
            checkpoint=guard.checkpoint, pins=pins)
    pinned = {}
    for name in names:
        pinned[name] = qwen4_goldens.read_trace(out, f"pinned-{name}", dumps_dir / name,
                                                ids=ids, artifact_dir=args.artifact, spec=spec)
    _log(f"read {len(traces)} free and {len(pinned)} pinned traces; judging")
    verdicts = {}
    for name, dump in dumps.items():
        consistency = (None if name == faithful else
                       qwen4_goldens.control_consistency(dumps[faithful], dump))
        verdicts[name] = qwen4_goldens.judge_dump_v2(
            name, dump, dumps[faithful], traces[name], traces[faithful], pinned[name],
            pinned[faithful], consistency, spec)
        _log(f"{name}: {verdicts[name]['verdict']}")

    def info(t):
        return {"manifest_sha256": t["manifest_sha256"],
                "torch_blocked": t["manifest"].get("torch_blocked", False)}

    rc, summary = qwen4_goldens.summarize_v2(
        verdicts, faithful, ids=ids,
        artifact_manifest_sha256=qwen4_parity.manifest_sha256(args.artifact),
        traces={n: info(t) for n, t in traces.items()},
        pinned_traces={n: info(t) for n, t in pinned.items()},
        free_trace_source=source,
        runtime={"torch_blocked": sys.modules.get("torch", 0) is None,
                 "wall_s": round(time.perf_counter() - started, 3)})
    digest = qwen4_goldens.write_outputs(out, verdicts, summary)
    _emit({"stage": args.command, "exit_code": rc, "verdict": summary["verdict"],
           "first_failure": summary["first_failure"], "verdict_sha256": digest})
    return rc


def _run(args, spec, chunk_bytes) -> int:
    started = time.perf_counter()
    ensure_oom_score_adj(args.oom_adj_path)
    check_out_dir(args.out, args.artifact)
    check_out_dir(args.out, args.dumps)
    guard = MemoryGuard(args.meminfo, budget=GOLDENS_BUDGET_BYTES)
    guard.preflight()
    ids = read_ids(args.ids, spec)
    faithful, dumps = qwen4_goldens.discover_dumps(args.dumps, spec,
                                                   artifact_dir=args.artifact, ids=ids)
    out = Path(args.out)
    if args.command == "trace":
        name = args.dump
        if name not in dumps:
            raise qwen4_goldens.GoldensInputError(f"unknown dump {name!r}; known: {list(dumps)}")
        if (out / f"trace-{name}").exists():
            got = qwen4_goldens.read_trace(out, name, Path(args.dumps) / name, ids=ids,
                                           artifact_dir=args.artifact, spec=spec)
            _emit({"stage": "trace", "exit_code": 0, "dump": name, "status": "present",
                   "manifest_sha256": got["manifest_sha256"]})
            return 0
        infos = qwen4_goldens.trace_dumps(
            args.artifact, dumps, [name], spec, out, dumps_dir=args.dumps,
            chunk_bytes=chunk_bytes, allow_buffered=args.allow_buffered,
            checkpoint=guard.checkpoint)
        _emit({"stage": "trace", "exit_code": 0, "dump": name, "status": "written",
               "manifest_sha256": infos[name]["manifest_sha256"]})
        return 0
    if args.command == "compare":
        if (out / "verdict.json").exists():
            raise qwen4_goldens.GoldensInputError("verdict.json already exists under --out")
        return _compare_path(args, spec, faithful, dumps, started)
    if args.command == "compare-v2":
        if (out / "verdict.json").exists():
            raise qwen4_goldens.GoldensInputError("verdict.json already exists under --out")
        return _compare_v2_path(args, spec, faithful, dumps, started, guard, chunk_bytes)
    # run
    if out.exists() and any(out.iterdir()):
        raise qwen4_goldens.GoldensInputError("--out is not empty")
    qwen4_goldens.trace_dumps(
        args.artifact, dumps, list(dumps), spec, out, dumps_dir=args.dumps,
        chunk_bytes=chunk_bytes, allow_buffered=args.allow_buffered,
        checkpoint=guard.checkpoint)
    return _compare_path(args, spec, faithful, dumps, started)


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES) -> int:
    """Run one subcommand; `spec` and `chunk_bytes` are test hooks for the synthetic fixture,
    the host always runs with the defaults."""
    args = _parser().parse_args(argv)
    try:
        return _run(args, spec, chunk_bytes)
    except PackError as e:
        _emit({"stage": args.command, "exit_code": e.exit_code, "error": str(e)})
        return e.exit_code
    except (qwen4_goldens.GoldensInputError, ValueError, OSError, RuntimeError) as e:
        _emit({"stage": args.command, "exit_code": 2, "error": f"{type(e).__name__}: {e}"})
        return 2


if __name__ == "__main__":
    sys.exit(main())

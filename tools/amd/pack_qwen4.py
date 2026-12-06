#!/usr/bin/env python3
"""Pack and verify a Qwen4 artifact inside the AMD container (host entry, no artifact yet).

Host use, placeholders only; no real artifact has been produced with this tool yet. Inside the
container, with the GPU, the checkpoint mounted read-only and an output directory a writable
mount (`tools/amd/run.sh` has no writable artifact mount yet):

  PYTHONPATH=<repo> python tools/amd/pack_qwen4.py pack --checkpoint <checkpoint-dir> --out <out-dir>
  PYTHONPATH=<repo> python tools/amd/pack_qwen4.py verify --checkpoint <checkpoint-dir> --out <out-dir>

`verify` runs in a FRESH process after the pack process has exited: the manifest is written
only by verify, only on zero mismatches. Exit codes: 0 ok, 1 verification mismatch or
integrity failure (no manifest), 2 usage or input error, 75 refused by the memory guard or
the oom_score_adj check, 76 cut by the memory guard. If a crash lands between the three
renames, the finals exist without `pack.json`; the loader refuses that directory, and the
recovery is to delete the finals and repack.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # no __pycache__ in a writable tree
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slotstream_spark.model.families.pack_qwen4 import (   # noqa: E402
    MemoryGuard, PackError, check_out_dir, ensure_oom_score_adj, pack, torch_quantizer,
)
from slotstream_spark.model.families.pack_qwen4_verify import verify       # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4                    # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMS = REPO_ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "SHA256SUMS"
DEFAULT_TABLE = REPO_ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "tensors.csv"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pack_qwen4", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("pack", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--checkpoint", required=True, help="the bf16 checkpoint directory")
        s.add_argument("--out", required=True, help="output directory for the artifact")
        s.add_argument("--sums", default=str(DEFAULT_SUMS), help="the pinned SHA256SUMS file")
        s.add_argument("--table", default=str(DEFAULT_TABLE), help="the vendored tensors.csv")
        s.add_argument("--device", default="cuda", help="quantizer device (default cuda)")
        s.add_argument("--allow-buffered", action="store_true",
                       help="read through the page cache where O_DIRECT is missing")
        s.add_argument("--meminfo", default="/proc/meminfo", help="meminfo for the guard")
        s.add_argument("--oom-adj-path", default="/proc/self/oom_score_adj")
        if name == "verify":
            s.add_argument("--allow-same-process", action="store_true",
                           help="tests only: allow verify after pack in one process")
    return p


def main(argv=None, quantizer_factory=None, *, geom=None, spec=QWEN4, sums_pin=None) -> int:
    """Run one pack or verify; print one JSON line and return the exit code.

    `geom`, `spec` and `sums_pin` are test hooks for the synthetic checkpoint: the host always
    runs with the defaults (the real geometry, QWEN4, the vendored pin).
    """
    args = _parser().parse_args(argv)
    result = {"stage": args.command, "ok": False, "exit_code": None}
    cap = os.environ.get("CAP")
    cap_ok = False
    try:
        if cap:
            # the capture directory is validated before every other check: a CAP inside the
            # repository or the checkpoint refuses the run, and nothing is ever written there
            check_out_dir(cap, args.checkpoint)
            cap_ok = True
        ensure_oom_score_adj(args.oom_adj_path)
        out_dir = check_out_dir(args.out, args.checkpoint)
        MemoryGuard(args.meminfo).preflight()
        if quantizer_factory is not None:
            quantizer = quantizer_factory(args.device)
        else:
            quantizer = torch_quantizer(args.device)
        kwargs = dict(sums_path=args.sums, table_path=args.table,
                      meminfo_path=args.meminfo, allow_buffered=args.allow_buffered)
        if sums_pin is not None:
            kwargs["sums_pin"] = sums_pin
        if args.command == "pack":
            pack_json = pack(args.checkpoint, args.out, quantizer, geom=geom, spec=spec,
                             **kwargs)
            result.update(ok=True, exit_code=0, sizes=pack_json["sizes"])
        else:
            checked = verify(args.checkpoint, args.out, quantizer, geom=geom, spec=spec,
                             allow_same_process=getattr(args, "allow_same_process", False),
                             **kwargs)
            result.update(ok=bool(checked["ok"]), exit_code=0 if checked["ok"] else 1,
                          mismatches=checked["mismatches"])
    except PackError as e:
        result.update(ok=False, exit_code=e.exit_code, error=str(e))
    except ImportError as e:      # the GPU quantizer needs torch, the Mac does not have it
        result.update(ok=False, exit_code=2, error=f"torch is required on the host: {e}")
    except (OSError, RuntimeError, ValueError) as e:
        # ValueError covers a pack.json that is not valid JSON, refused before anything else
        result.update(ok=False, exit_code=2, error=f"{type(e).__name__}: {e}")
    line = json.dumps(result, default=str)
    print(line)
    if cap and cap_ok:             # only a validated capture directory is ever written to
        try:                       # best effort: a capture failure never changes the exit code
            cap_dir = Path(cap)
            cap_dir.mkdir(parents=True, exist_ok=True)
            (cap_dir / "pack_qwen4.json").write_text(line)
        except OSError as e:
            print(f"warning: could not write the capture file: {e}", file=sys.stderr)
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())

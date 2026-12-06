#!/usr/bin/env python3
"""Oracle dumps of the transformers 5.26.0 model and the Mac-side parity comparison.

`dump` runs only inside a container with torch and the pinned transformers 5.26.0 (the
image is not built yet; the serving image pins an older release): it writes a
`qwen4-parity-dump-v1` directory of the official model's per-layer hidden, mixer, router
ids and logits over a given id list, in bfloat16 or float32, teacher-forced or incremental,
with an optional swapped-expert control. `compare` is numpy and runs wherever the artifact
is: it loads the bf16 and fp32 dumps plus the control dumps, derives the parity31 limits
from the oracle's own spread, gates the design on the controls, runs the numpy reference
engine and writes a JSON report.

Exit codes: 0 PASS, 1 FAIL or design gate, 2 usage, input or stack error. A real-model
`dump` is a heavy run that goes through `deploy/guard.sh` and needs the generation-mode
memory conditions of the Qwen4 spec decision (section 10): it builds the text model on the
meta device, replaces the PLE embedding with a row gather that reads the table from disk
(default) or loads it resident, and copies the artifact state tensor by tensor, never
materializing the whole model. Host use below is placeholder only, no real dump has been
produced with this tool yet:

  PYTHONPATH=<repo> python tools/amd/oracle_qwen4.py dump --artifact <artifact-dir> \
      --ids <ids.json> --dtype bfloat16 --mode teacher_forced --out <out-dir>
  PYTHONPATH=<repo> python tools/amd/oracle_qwen4.py compare --artifact <artifact-dir> \
      --bf16 <dump> --fp32 <dump> --control <dump> --report <report.json>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # no __pycache__ in a writable tree
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np   # noqa: E402

from slotstream_spark.model.families import qwen4_artifact   # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4   # noqa: E402
from slotstream_spark.model.families.qwen4_oracle_map import (   # noqa: E402
    hf_text_config, iter_oracle_state)
from slotstream_spark.model.families.qwen4_parity import (   # noqa: E402
    TRANSFORMERS_VERSION, modeling_sha256, run_compare)
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights   # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="oracle_qwen4", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--artifact", required=True, help="the qwen4-mixb-v1 artifact directory")
    d.add_argument("--ids", required=True, help="JSON file holding the list of token ids")
    d.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    d.add_argument("--mode", choices=("teacher_forced", "incremental"), default="teacher_forced")
    d.add_argument("--prefix", type=int, default=0, help="incremental prefill length")
    d.add_argument("--control", default=None, help="swap:LAYER:A:B, a dumped control")
    d.add_argument("--table", choices=("rows", "resident"), default="rows")
    d.add_argument("--out", required=True, help="output dump directory")
    d.add_argument("--allow-buffered", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--artifact", required=True)
    c.add_argument("--bf16", required=True, help="the bfloat16 oracle dump")
    c.add_argument("--fp32", required=True, help="the float32 oracle dump")
    c.add_argument("--control", action="append", default=[],
                   help="a control dump directory, repeatable")
    c.add_argument("--strict-fp32", type=float, default=None)
    c.add_argument("--report", required=True, help="where to write the JSON report")
    c.add_argument("--allow-buffered", action="store_true")
    c.add_argument("--cache-residents", action="store_true")
    return p


def parse_control(text: str, spec) -> tuple:
    """`swap:LAYER:A:B` -> (layer, a, b); ValueError on a malformed text, a layer outside
    `pool_layer_map`, an expert outside the spec, or a == b."""
    parts = text.split(":")
    if len(parts) != 4 or parts[0] != "swap":
        raise ValueError(f"control must be swap:LAYER:A:B, got {text!r}")
    try:
        layer, a, b = int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError:
        raise ValueError(f"control fields must be ints, got {text!r}") from None
    if layer not in spec.pool_layer_map:
        raise ValueError(f"control layer {layer} is outside the pool map {spec.pool_layer_map}")
    for expert in (a, b):
        if not 0 <= expert < spec.num_experts:
            raise ValueError(f"control expert {expert} is outside [0, {spec.num_experts})")
    if a == b:
        raise ValueError("control experts must differ")
    return layer, a, b


def read_ids(path, spec) -> list:
    """The JSON id list of `path`: ints inside [0, vocab), 1 to `serving_window` of them."""
    ids = json.loads(Path(path).read_text())
    if not isinstance(ids, list) or not all(type(t) is int for t in ids):
        raise ValueError(f"{path} must hold a JSON list of ints")
    if not 1 <= len(ids) <= spec.serving_window:
        raise ValueError(f"{len(ids)} ids is outside [1, {spec.serving_window}]")
    for t in ids:
        if not 0 <= t < spec.vocab_size:
            raise ValueError(f"token {t} outside [0, {spec.vocab_size})")
    return ids


def check_oracle_stack(version: str, modeling_file) -> str | None:
    """An error message unless the installed transformers is the pinned 5.26.0 running the
    vendored modeling file, else None."""
    if version != TRANSFORMERS_VERSION:
        return (f"transformers {version} is not the pinned oracle version "
                f"{TRANSFORMERS_VERSION}")
    if hashlib.sha256(Path(modeling_file).read_bytes()).hexdigest() != modeling_sha256():
        return f"{modeling_file} does not match the vendored modeling file"
    return None


def _compare(args, spec, chunk_bytes) -> int:
    code, report = run_compare(args.artifact, args.bf16, args.fp32, args.control,
                               spec=spec, chunk_bytes=chunk_bytes,
                               allow_buffered=args.allow_buffered,
                               strict_fp32=args.strict_fp32,
                               cache_residents=args.cache_residents)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"verdict": report["verdict"], "exit_code": code,
                      "first_failure": report.get("first_failure")}))
    return code


def _dump(args, spec, chunk_bytes) -> int:
    try:
        import inspect

        import torch
        import transformers
        from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
        from transformers.models.qwen4_moe import modeling_qwen4_moe
    except ImportError:
        print("the oracle runs in the transformers 5.26.0 container")
        return 2
    error = check_oracle_stack(transformers.__version__,
                               inspect.getsourcefile(modeling_qwen4_moe))
    if error:
        print(error)
        return 2
    if Path(args.out).exists() and any(Path(args.out).iterdir()):
        print(f"--out {args.out} exists and is not empty")
        return 2
    try:
        ids = read_ids(args.ids, spec)
        control = parse_control(args.control, spec) if args.control else None
    except ValueError as e:
        print(str(e))
        return 2
    if args.mode == "incremental":
        if not 1 <= args.prefix < len(ids):
            print(f"--prefix must be inside [1, {len(ids)}) for incremental")
            return 2
    elif args.prefix:
        print("--prefix must be 0 for teacher_forced")
        return 2
    weights = Qwen4RefWeights.open(args.artifact, spec, chunk_bytes=chunk_bytes,
                                   allow_buffered=args.allow_buffered, verify_hashes=True)

    class RowGather(torch.nn.Module):
        """The plan-B table: ids in, rows read from disk through the adapter, so the 40 GB
        bf16 table never sits in memory; the placeholder buffer stays out of the state dict."""

        def __init__(self, adapter, torch_dtype):
            super().__init__()
            self._weights = adapter
            self._dtype = torch_dtype
            self.register_buffer("weight",
                                 torch.zeros((1, adapter.spec.ngram_row_values),
                                             dtype=torch_dtype),
                                 persistent=False)

        def forward(self, ids):
            rows = self._weights.ngram_rows(ids.detach().reshape(-1).tolist())
            rows = torch.from_numpy(np.ascontiguousarray(rows))
            return rows.to(self._dtype).reshape(*ids.shape, -1)

    try:
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        config = Qwen4MoeTextConfig(**hf_text_config(spec))
        config._attn_implementation = "eager"
        # the meta parameters must already carry the requested float dtype: to_empty
        # materializes at the params' own dtype, and an fp32 meta model would spike to
        # 130.5 GiB on a 65.26 GiB bf16 model before the later cast could halve it
        # (found by the first real dump: the container died with SIGKILL at the build)
        build_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
        with torch.device("meta"):
            # set_default_dtype returns None: it is a global set and restore, not a
            # context manager (the second real-run defect; the Mac cannot build a model)
            previous = torch.get_default_dtype()
            torch.set_default_dtype(build_dtype)
            try:
                model = Qwen4MoeForCausalLM(config)
            finally:
                torch.set_default_dtype(previous)
        if args.table == "rows":
            gather = RowGather(weights, dtype)
            # only the inner embedding module swaps: the whole ple_embedding owns the
            # three persistent hasher buffers and its forward takes ids plus cache
            model.model.layers[spec.ple_layer].ple.ple_embedding.ngram_embedding = gather
        model.to_empty(device="cpu")
        model.to(dtype)   # a no-op after the typed build; copy_ casts the state below
        # to_empty materializes non-persistent buffers as uninitialized memory: rebuild
        # inv_freq/original_inv_freq of every rotary module exactly as its class __init__
        # does (modeling:1054-1055 and :1721-1722), so RoPE does not run on garbage.
        for module in model.modules():
            compute = (getattr(module, "compute_default_rope_parameters", None)
                       or getattr(module, "compute_axial_rope_parameters", None))
            if compute is None or not hasattr(module, "inv_freq"):
                continue
            inv_freq, attention_scaling = compute(module.config)
            module.attention_scaling = attention_scaling
            with torch.no_grad():
                module.inv_freq.copy_(inv_freq)
                module.original_inv_freq.copy_(inv_freq)
        model.eval()
        state = dict(model.state_dict())
        seen = set()
        for name, array in iter_oracle_state(weights, table=(args.table == "resident"),
                                             swap=control):
            if name not in state:
                print(f"the model holds no tensor {name}")
                return 2
            with torch.no_grad():
                state[name].copy_(torch.from_numpy(np.ascontiguousarray(array)))
            seen.add(name)
        missing = [n for n in state if n not in seen]
        if missing:
            print(f"{len(missing)} model tensors were not filled, first five: {missing[:5]}")
            return 2
        captured = {}

        def layer_hook(module, inputs, output):
            captured.setdefault("hidden", []).append(
                output.detach().to(torch.float32).numpy())

        def mixer_hook(module, inputs, output):
            captured["mixer"] = output.detach().to(torch.float32).numpy()

        def gate_hook(module, inputs, output):
            captured.setdefault("router", []).append(
                np.sort(output[2].detach().numpy(), axis=-1).astype(np.int32))

        if args.mode == "teacher_forced":
            for m in model.model.layers:
                m.register_forward_hook(layer_hook)
                m.mlp.gate.register_forward_hook(gate_hook)
            model.model.hyper_connection_mixer.register_forward_hook(mixer_hook)
        with torch.no_grad():
            if args.mode == "teacher_forced":
                out = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
                logits = out.logits.detach().to(torch.float32).numpy()[0]
            else:
                # incremental: no hooks; keep the logits of every step after the prefix,
                # concatenated to (len(ids) - prefix, V)
                steps = []
                out = model(input_ids=torch.tensor([ids[:args.prefix]], dtype=torch.long),
                            use_cache=True)
                cache = out.cache
                for token in ids[args.prefix:]:
                    out = model(input_ids=torch.tensor([[token]], dtype=torch.long),
                                cache=cache, use_cache=True)
                    steps.append(out.logits.detach().to(torch.float32).numpy()[0])
                logits = np.concatenate(steps, axis=0)
        meta = {
            "format": "qwen4-parity-dump-v1",
            "dtype": args.dtype,
            "mode": args.mode,
            "ids": ids,
            "prefix": int(args.prefix if args.mode == "incremental" else 0),
            "transformers_version": TRANSFORMERS_VERSION,
            "modeling_sha256": modeling_sha256(),
            "artifact_manifest_sha256": hashlib.sha256(
                (Path(args.artifact) / "manifest.json").read_bytes()).hexdigest(),
            "checkpoint_revision": spec.checkpoint_revision,
            "family": spec.family,
            "num_layers": spec.num_layers,
            "hidden_width": spec.hc_count * spec.hidden_size,
            "mixer_width": spec.hidden_size,
            "vocab_size": spec.vocab_size,
            "top_k": spec.top_k,
            "num_experts": spec.num_experts,
            "control": ({"kind": "swap", "layer": control[0], "experts": [control[1],
                                                                           control[2]]}
                        if control else None),
            "table": args.table,
        }
        from slotstream_spark.model.families.qwen4_parity import write_dump
        if args.mode == "teacher_forced":
            hidden = np.stack([h[0] for h in captured["hidden"]], axis=0)  # (L, T, hc*H)
            write_dump(args.out, meta, logits=logits,
                       hidden=hidden.astype(np.float32),
                       mixer=captured["mixer"][0].astype(np.float32),   # (T, H)
                       router=np.stack(captured["router"]) if captured.get("router") else None)
        else:
            # incremental carries logits only: load_dump refuses the other arrays
            write_dump(args.out, meta, logits=logits)
    finally:
        weights.close()
    return 0


def main(argv=None, *, spec=QWEN4, chunk_bytes=qwen4_artifact.CHUNK_BYTES) -> int:
    """Run one dump or compare; `spec` and `chunk_bytes` are test hooks for the synthetic
    fixture, the host always runs with the defaults."""
    args = _parser().parse_args(argv)
    if args.command == "dump":
        return _dump(args, spec, chunk_bytes)
    return _compare(args, spec, chunk_bytes)


if __name__ == "__main__":
    sys.exit(main())

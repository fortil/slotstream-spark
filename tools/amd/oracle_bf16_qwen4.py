#!/usr/bin/env python3
"""The bf16 oracle of the Qwen4 gates: layer-streamed scoring and greedy generation.

Both modes run the official transformers 5.26.0 modules on the pinned checkpoint weights,
inside the AMD container with the oracle's extra package on `PYTHONPATH`. Three subcommands:

  plan      memory plans of both modes from the tensor index (no torch, no weight read)
  score     per-position NLL and argmax of every sequence, one decoder layer resident at a time
  generate  greedy continuations on CPU, the checkpoint mapped read-only

`score` runs the layers major: for each layer, every sequence goes through it, so every weight
is read once. It replicates the model forward line by line (masks, rotary, stream repeat, layer
loop, final mixer, `lm_head`) and calls the official modules. `generate` binds every tensor from
a read-only memmap and runs the model as is. Nothing here reads a clock.

Exit codes: 0 ok, 2 an input, stack or environment refusal, 75 the memory guard refused, 76 the
memory guard cut. Top-level imports are the standard library, numpy and pure repository
modules: torch and transformers load only inside `score` and `generate`.
"""
import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import oracle_qwen4  # noqa: E402
import q7_qsa_tile as q7  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_oracle_map  # noqa: E402
from slotstream_spark.model.families.qwen4 import QWEN4  # noqa: E402
from slotstream_spark.model.families.qwen4_parity import TRANSFORMERS_VERSION, modeling_sha256  # noqa: E402
from slotstream_spark.model.mlx_ckpt import Checkpoint  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402

RC_OK, RC_REFUSED, RC_GUARD, RC_CUT = 0, 2, 75, 76
STACK_MESSAGE = "the oracle runs in the transformers 5.26.0 container"
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
EMBED_ORACLE = "model.embed_tokens.weight"
Refused = gc.Refused

warnings.filterwarnings("ignore", message=".*non-writable.*")


# --- the stack ------------------------------------------------------------------------------
def import_stack(environ=None):
    """Force the offline variables, import torch and the official modeling, and check the
    pinned stack. -> a dict of the modules; `Refused` when anything is missing or off."""
    environ = os.environ if environ is None else environ
    for key, value in OFFLINE_ENV.items():
        os.environ[key] = value
        if environ is not os.environ:
            environ[key] = value
    try:
        import inspect

        import torch
        import transformers
        from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
        from transformers.models.qwen4_moe import modeling_qwen4_moe
    except ImportError as e:
        raise Refused(STACK_MESSAGE) from e
    error = oracle_qwen4.check_oracle_stack(transformers.__version__,
                                            inspect.getsourcefile(modeling_qwen4_moe))
    if error:
        raise Refused(error)
    return {"torch": torch, "transformers": transformers, "modeling": modeling_qwen4_moe,
            "ForCausalLM": Qwen4MoeForCausalLM, "TextConfig": Qwen4MoeTextConfig}


def stack_env(stack) -> dict:
    return {"transformers_version": stack["transformers"].__version__,
            "modeling_sha256": modeling_sha256(), "torch": stack["torch"].__version__,
            "offline_env": {k: os.environ.get(k) for k in OFFLINE_ENV}}


# --- tensors --------------------------------------------------------------------------------
def bf16_from_bits(torch, arr):
    """Stored bf16 bits (uint16) -> a bf16 tensor by bitcast (an int16 view, then a dtype view),
    never a numeric `.to(torch.bfloat16)`. A read-only mapping gives the usual warning."""
    return torch.from_numpy(np.ascontiguousarray(arr).view(np.int16)).view(torch.bfloat16)


def bits_to_tensor(torch, arr, dtype_name):
    """The tensor of a stored array: BF16 by bitcast, I64 and F32 as they are."""
    if dtype_name == "BF16":
        return bf16_from_bits(torch, arr)
    return torch.from_numpy(np.ascontiguousarray(arr))


def make_row_gather(torch, shard_arrays, spec):
    """The PLE table as a row gather over the mapped shards: no parameter and no persistent
    buffer, so a strict load of every other name stays exact. The official module reads
    `ngram_embedding.weight.device`, hence the one non-persistent placeholder."""

    class RowGather(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.zeros((1, spec.ngram_row_values),
                                                       dtype=torch.bfloat16), persistent=False)

        def forward(self, ids):
            rows = ock.table_rows(shard_arrays, ids.detach().cpu().reshape(-1).tolist(), spec)
            return bf16_from_bits(torch, rows).to(ids.device).reshape(*ids.shape, -1)

    return RowGather()


def build_meta_model(stack, spec, shard_arrays):
    """The official model on the meta device at bf16 with the table replaced by the row gather."""
    torch = stack["torch"]
    config = stack["TextConfig"](**qwen4_oracle_map.hf_text_config(spec))
    config._attn_implementation = "eager"
    previous = torch.get_default_dtype()
    gather = make_row_gather(torch, shard_arrays, spec)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = stack["ForCausalLM"](config)
    finally:
        torch.set_default_dtype(previous)
    model.model.layers[spec.ple_layer].ple.ple_embedding.ngram_embedding = gather
    model.eval()
    return model, config


def rebuild_rope(torch, root):
    """Rebuild `inv_freq` and `original_inv_freq` of every rotary module under `root` exactly as
    its class `__init__` does: `to_empty` leaves non-persistent buffers uninitialized."""
    for module in root.modules():
        compute = (getattr(module, "compute_default_rope_parameters", None)
                   or getattr(module, "compute_axial_rope_parameters", None))
        if compute is None or not hasattr(module, "inv_freq"):
            continue
        inv_freq, scaling = compute(module.config)
        module.attention_scaling = scaling
        device = module.inv_freq.device if module.inv_freq.device.type != "meta" else "cpu"
        module.inv_freq = inv_freq.to(device)
        module.original_inv_freq = inv_freq.clone().to(device)


def fill_module(torch, module, prefix, expected, oc):
    """Copy every tensor of `module.state_dict()` from the mapped checkpoint under
    `prefix + key`, failing closed on any unfilled or unconsumed name."""
    state = module.state_dict()
    names = {prefix + key: key for key in state}
    if set(names) != set(expected):
        extra, lack = sorted(set(names) - set(expected)), sorted(set(expected) - set(names))
        raise Refused(f"state names differ from the checkpoint: extra {extra[:3]}, missing {lack[:3]}")
    with torch.no_grad():
        for name, key in names.items():
            info = oc.tensors[name]
            state[key].copy_(bits_to_tensor(torch, ock.memmap(oc.root, info), info.dtype))
    return len(names)


def load_generation_model(stack, spec, oc):
    """The generation-mode model: every tensor bound from a read-only memmap through a strict
    `assign=True` load, in eval mode with gradients off. No tensor may stay on meta."""
    torch = stack["torch"]
    shard_arrays = [ock.memmap(oc.root, s) for s in oc.shards]
    model, _ = build_meta_model(stack, spec, shard_arrays)
    state = {name: bits_to_tensor(torch, ock.memmap(oc.root, info, mode="r"), info.dtype)
             for name, info in oc.tensors.items()}
    model.load_state_dict(state, strict=True, assign=True)
    rebuild_rope(torch, model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    stranded = [n for n, t in list(model.named_parameters()) + list(model.named_buffers())
                if t.device.type == "meta"]
    if stranded:
        raise Refused(f"{len(stranded)} tensors stayed on meta, first: {stranded[0]}")
    return model


# --- shared command setup ------------------------------------------------------------------------
def _add_common(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--meminfo", default="/proc/meminfo")
    parser.add_argument("--drm-root", default=rt.DRM_ROOT)
    parser.add_argument("--oom-path", default="/proc/self/oom_score_adj")
    parser.add_argument("--allow-buffered", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--checkpoint", required=True)
    plan.add_argument("--sequences", nargs="+", required=True)
    plan.add_argument("--allow-buffered", action="store_true")
    score = sub.add_parser("score")
    _add_common(score)
    score.add_argument("--sequences", nargs="+", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    gen = sub.add_parser("generate")
    _add_common(gen)
    gen.add_argument("--prompts", required=True)
    gen.add_argument("--out", required=True)
    gen.add_argument("--threads", type=int, default=4)
    return parser


def _open_checkpoint(args, spec):
    try:
        return ock.map_checkpoint(Checkpoint(args.checkpoint, allow_buffered=args.allow_buffered), spec)
    except (OSError, KeyError) as e:
        raise Refused(f"cannot open the checkpoint: {type(e).__name__}") from e
    except ock.CheckpointMismatch as e:
        raise Refused(str(e)) from e


def _read_payloads(paths, spec):
    payloads = []
    for path in paths:
        try:
            payloads.append(ock.read_sequences(path, spec))
        except ValueError as e:
            raise Refused(str(e)) from e
    shas = [p["sha256"] for p in payloads]
    if len(set(shas)) != len(shas):
        raise Refused("two sequences files carry the same sha256")
    return payloads


def _guard(args, budget, own_device_mib):
    return rt.NeighborGuard(args.meminfo, pack_qwen4.DM12_FLOOR_BYTES, budget,
                            drm_root=args.drm_root, own_device_mib=own_device_mib)


def _start(args, guard):
    pack_qwen4.ensure_oom_score_adj(args.oom_path)
    gc.neighbor_preflight(args.drm_root, guard.events)
    guard.preflight()


# --- plan ----------------------------------------------------------------------------------------
def cmd_plan(args, spec) -> int:
    oc = _open_checkpoint(args, spec)
    payloads = _read_payloads(args.sequences, spec)
    lengths = [len(ids) for p in payloads for ids in p["sequences"].values()]
    score = ock.score_plan(oc, spec, lengths)
    gen = ock.generate_plan(oc, spec)
    print(json.dumps({
        "score": score, "generate": gen,
        "guard_min_mem_available_score": pack_qwen4.DM12_FLOOR_BYTES + score["need_bytes"],
        "guard_min_mem_available_generate": (pack_qwen4.DM12_FLOOR_BYTES
                                             + gen["anonymous_budget_bytes"]),
        "neighbor_limit_mib": gc.NEIGHBOR_LIMIT_MIB, "sequences": len(lengths)}, sort_keys=True))
    return RC_OK


# --- score ---------------------------------------------------------------------------------------
def _score(args, spec, stack, oc, payloads, guard, device):
    torch = stack["torch"]
    F = torch.nn.functional
    shard_arrays = [ock.memmap(oc.root, s) for s in oc.shards]
    embed = ock.memmap(oc.root, oc.tensors[EMBED_ORACLE])
    model, config = build_meta_model(stack, spec, shard_arrays)
    dev = torch.device(device)
    cuda = device == "cuda"
    hidden_size, hc = spec.hidden_size, spec.hc_count
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    entries = [(fi, sid, ids) for fi, p in enumerate(payloads) for sid, ids in p["sequences"].items()]
    hidden = []
    with torch.no_grad():
        rotary = model.model.rotary_emb
        rotary.to_empty(device=dev)
        rebuild_rope(torch, rotary)
        for _, _, ids in entries:
            emb = bf16_from_bits(torch, embed[np.asarray(ids, dtype=np.int64)])[None]
            hidden.append(emb.repeat(1, 1, hc))
        guard.checkpoint("embed")
        for layer_idx, layer in enumerate(model.model.layers):
            layer.to_empty(device=dev)
            rebuild_rope(torch, layer)
            fill_module(torch, layer, f"model.layers.{layer_idx}.",
                        ock.layer_oracle_names(spec, layer_idx), oc)
            for k, (_, _, ids) in enumerate(entries):
                t = len(ids)
                h = hidden[k].to(dev)
                zeros = torch.zeros((1, t, hidden_size), dtype=torch.bfloat16, device=dev)
                position_ids = (torch.arange(t, device=dev).view(1, 1, -1).expand(4, 1, -1))[1:]
                mask_kwargs = {"config": config, "inputs_embeds": zeros, "attention_mask": None,
                               "cache": None}
                masks = {"indexed_attention": stack["modeling"].create_compression_mask(**mask_kwargs),
                         "linear_attention": stack["modeling"].create_recurrent_attention_mask(**mask_kwargs)}
                conv_mask = masks["linear_attention"]
                ple_ids = torch.tensor([ids], dtype=torch.long, device=dev)
                if conv_mask is not None:
                    ple_ids = torch.where(conv_mask.bool(), ple_ids, eos)
                position_embeddings = rotary(zeros, position_ids)
                out = layer(h, position_embeddings=position_embeddings,
                            attention_mask=masks["indexed_attention"], conv_mask=conv_mask,
                            cache=None, ple_input_ids=ple_ids)
                hidden[k] = out.to("cpu")
            layer.to("meta")
            if cuda:
                torch.cuda.empty_cache()
            guard.checkpoint(f"layer-{layer_idx}")
        mixer, head = model.model.hyper_connection_mixer, model.lm_head
        mixer_names = [n for n in oc.tensors if n.startswith("model.hyper_connection_mixer.")]
        mixer.to_empty(device=dev)
        head.to_empty(device=dev)
        fill_module(torch, mixer, "model.hyper_connection_mixer.", mixer_names, oc)
        fill_module(torch, head, "lm_head.", ["lm_head.weight"], oc)
        rows = []
        for k, (_, _, ids) in enumerate(entries):
            mixed = mixer(hidden[k].to(dev))
            targets = torch.tensor(ids, dtype=torch.long, device=dev)
            nll, arg = [], []
            for r in range(0, len(ids) - 1, ock.LOGITS_CHUNK):
                n = min(ock.LOGITS_CHUNK, len(ids) - 1 - r)
                logits = head(mixed[:, r:r + n]).float()[0]
                logp = F.log_softmax(logits, dim=-1)
                nll.append(-logp.gather(1, targets[r + 1:r + 1 + n, None])[:, 0])
                arg.append(logits.argmax(dim=-1))
            rows.append((torch.cat(nll).cpu().numpy(), torch.cat(arg).cpu().numpy()))
        guard.checkpoint("head")
    return entries, rows


def cmd_score(args, spec, environ) -> int:
    stack = import_stack(environ)
    if args.device == "cuda":
        problems = smoke.torch_refusals(environ)
        if problems:
            raise Refused("; ".join(problems))
    payloads = _read_payloads(args.sequences, spec)
    oc = _open_checkpoint(args, spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ock.clean_stale(out)
    for p in payloads:
        if (out / f"score-{p['sha256'][:12]}").exists():
            raise Refused(f"score-{p['sha256'][:12]} already exists: a score is never overwritten")
    lengths = [len(ids) for p in payloads for ids in p["sequences"].values()]
    plan = ock.score_plan(oc, spec, lengths)
    cuda = args.device == "cuda"
    guard = _guard(args, plan["need_bytes"], (plan["device_bytes"] >> 20) if cuda else 0)
    try:
        _start(args, guard)
        entries, rows = _score(args, spec, stack, oc, payloads, guard, args.device)
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, guard.events)
    meta = {**stack_env(stack), "device_kind": args.device,
            "checkpoint_index_sha256": oc.index_sha256, "checkpoint_revision": spec.checkpoint_revision,
            "guard": gc.guard_summary(guard.events)}
    for fi, payload in enumerate(payloads):
        mine = [r for (f, _, _), r in zip(entries, rows) if f == fi]
        ock.write_score(out, payload["sha256"], mine, meta)
    print(json.dumps({"status": "ok", "files": len(payloads), "sequences": len(entries)}))
    return RC_OK


# --- generate ------------------------------------------------------------------------------------
def _generate(args, spec, stack, oc, payload, guard, out):
    torch = stack["torch"]
    torch.set_num_threads(args.threads)
    meta = payload["meta"]
    if not isinstance(meta.get("stop_ids"), list) or not isinstance(meta.get("max_new"), int):
        raise Refused("the prompts file lacks meta.stop_ids or meta.max_new")
    stop, max_new = set(meta["stop_ids"]), meta["max_new"]
    model = load_generation_model(stack, spec, oc)
    guard.checkpoint("bound")
    generated = skipped = 0
    with torch.no_grad():
        for sid, ids in payload["sequences"].items():
            if ock.generation_done(out, payload["sha256"], (sid, ids)):
                skipped += 1
                continue
            res = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=True)
            cache = res.cache
            tokens = [int(res.logits[0, -1].float().argmax().item())]
            stopped_on = tokens[0] if tokens[0] in stop else None
            while len(tokens) < max_new and stopped_on is None:
                res = model(input_ids=torch.tensor([[tokens[-1]]], dtype=torch.long),
                            cache=cache, use_cache=True)
                cache = res.cache
                tokens.append(int(res.logits[0, -1].float().argmax().item()))
                if tokens[-1] in stop:
                    stopped_on = tokens[-1]
            ock.write_generation(out, payload["sha256"], (sid, ids), tokens, stopped_on)
            generated += 1
            guard.checkpoint(f"prompt-{sid}")
    return generated, skipped


def cmd_generate(args, spec, environ) -> int:
    stack = import_stack(environ)
    ok, message = q7.versions_match(q7.expected_versions((ROOT / "requirements-amd.lock").read_text()))
    if not ok:
        raise Refused(message)
    (payload,) = _read_payloads([args.prompts], spec)
    oc = _open_checkpoint(args, spec)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    guard = _guard(args, rt.RUNTIME_ALLOWANCE_BYTES, 0)
    try:
        _start(args, guard)
        generated, skipped = _generate(args, spec, stack, oc, payload, guard, out)
    except (pack_qwen4.PackRefused, pack_qwen4.PackCut) as e:
        return gc.guard_verdict(out, e, guard.events)
    pack_qwen4.atomic_write_json(out / "generate.json", {
        "status": "ok", "count": len(payload["sequences"]), "generated": generated,
        "skipped": skipped, "guard": gc.guard_summary(guard.events),
        "env": {**stack_env(stack), "checkpoint_index_sha256": oc.index_sha256},
        "threads": args.threads, "offline_env": {k: os.environ.get(k) for k in OFFLINE_ENV}})
    print(json.dumps({"status": "ok", "generated": generated, "skipped": skipped}))
    return RC_OK


def main(argv=None, *, spec=QWEN4, environ=None) -> int:
    environ = os.environ if environ is None else environ
    try:
        args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else RC_REFUSED
    try:
        if args.command == "plan":
            return cmd_plan(args, spec)
        if args.command == "score":
            return cmd_score(args, spec, environ)
        return cmd_generate(args, spec, environ)
    except Refused as e:
        print(f"oracle_bf16: refused: {e}", file=sys.stderr)
        return RC_REFUSED


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""DM7_3 binding judge (decision familias-dm7-h4-toolgate.md): teacher-forced bf16
re-scoring of the packed engine's own tool-call trajectories.

Input: one or more blocks files written by `toolcall_step37.py engine` (each row holds the
prompt ids `ids` and the engine's generated ids `gen_ids`). For every prompt the official
bf16 checkpoint runs teacher-forced over `ids + gen_ids[:-1]`; at each generated position
the bf16 greedy choice (argmax, first index on ties) is compared with the token the engine
emitted there. Per prompt: greedy agreement per position, the first divergence index (both
tokens, their bf16 log-probabilities, the margin and the engine token's rank), the
agreement inside the <tool_call> block and where the first divergence falls (before, in or
after the block). Teacher forcing keeps every later position conditioned on the ENGINE's
prefix, so the block agreement answers DM7_3's reversal clause directly: would bf16, given
the same context, have written the same function name and argument tokens? Summary: mean
agreement per position (micro, over all positions) and per prompt (macro), plus a table.

How the reference runs (the H2/H3 layer-by-layer pattern, re-implemented here from the
checkpoint's remote-code modeling and the repo layout; the H2 scratch harness is not in
the repo):
- configuration_*.py / modeling_*.py are imported from the checkpoint directory as a
  package (file names from config.json `auto_map`, relative imports resolve), and the
  tool uses the classes tools/amd/dump_layers_official.py used: Step3p7TextConfig,
  Step3p7DecoderLayer (sdpa), Step3p7RotaryEmbedding rebuilt per layer from the config,
  the module's create_causal_mask / create_sliding_window_causal_mask, plus
  Step3p7RMSNorm for the final norm (the spec's plus-one RMSNorm if the class cannot be
  built that way).
- Weights are read lazily with safe_open, ONE decoder layer resident at a time: the layer
  is built on the meta device, its state_dict keys map 1:1 to `<base>layers.<L>.<key>`,
  missing or unconsumed checkpoint keys stop the run (fail-closed; the rotary buffers are
  the only keys rebuilt instead of loaded), tensors load with assign=True in their STORED
  dtypes (bf16 weights; anything the checkpoint keeps in fp32, e.g. the router bias,
  stays fp32), the layer runs, then it is freed before the next one is read.
- Batch mode, layer-major: every selected sequence passes layer L before layer L+1 is
  read, so the checkpoint is read ONCE for all 21 sequences (the decision record's
  "~380 GB per sequence, ~2 h GPU" assumed one pass per prompt). The hidden states of
  all sequences stay on the device between layers. No KV cache: each layer sees each
  whole sequence under the causal or sliding-window mask.
- Logits only for the generated region: positions P-1 .. P+G-2 (P prompt tokens, G
  generated), final norm and lm_head in chunks of --logits-chunk positions.

Memory arithmetic (bf16 = 2 B). The preflight computes every term exactly from the
safetensors headers, before torch is imported, and runs ONE fail-closed check of the peak
phase against MemAvailable minus the 12 GiB DM12 floor, like every other tool:
- layer phase = the layer's tensors + the host staging copy of its largest tensor (UMA:
  the same memory) + the hidden store + one fp32 mask + the activation allowance.
  One MoE layer: routed experts 288 x 3 x 1280 x 4096 x 2 B = 9,059,696,640 B
  (8.44 GiB) + attention ~0.22 GB (sliding: q/o 2 x 96 x 128 x 4096, k/v 2 x 8 x 128 x
  4096, the head gate) + shared expert 3 x 1280 x 4096 x 2 B = 31.5 MB + router and
  norms: ~9.3 GB. A fused [288, 1280, 4096] projection stages 3,019,898,880 B (2.81 GiB).
  Hidden store: sum of (P + G - 1) x 4096 x 2 B (~0.27 GB for 21 x ~1,600 positions).
  Mask: T_max^2 x 4 B (~10 MB at T 1,600). Activations: --act-mib (default 4096 MiB),
  an allowance, not derived from code: the H2 bf16 layer-by-layer run peaked at 10.93
  GiB RSS on 2,048-position windows, ~2.3 GiB above one layer's weights, and every
  sequence here is shorter than 2,048.
- embed phase = embed_tokens (128,896 x 4096 x 2 B = 1,055,916,032 B) + its staging +
  the hidden store; head phase = lm_head (same size, the embedding when tied) + staging
  + final norm + the hidden store + one logits chunk (--logits-chunk x 128,896 x 4 B,
  twice for log_softmax).
- need = max(phases) + 512 MiB slack, ceil to MiB. With the defaults the layer phase
  binds at ~16 GiB: the ~11 GiB of one resident MoE layer plus the staging, activation
  and slack terms the preflight refuses to assume away. After every layer MemAvailable
  is read again and the run aborts if it falls under the floor.

IO and time (estimates, not measurements): one pass reads the text model, ~390 GB, which
is ~55 s at the 7.10 GB/s F0 figure and ~3 min at the 2.15 GB/s the H4 prefill achieved;
compute is of the order of the H2 bf16 run (552 s for 32 x 2,048 positions).

Run inside the AMD container through tools/amd/run.sh (oom_score_adj 1000), in the
coexistence window, one model process at a time:
  python tools/amd/rescore_step37.py --blocks /cache/<run>/blocks_engine.json \\
      --checkpoint /models/step-3.7-flash-bf16 --out /cache/<run>/rescore_bf16.json
`--plan-only` prints the budget and the preflight decision without importing torch.
"""
import argparse
import bisect
import gc
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import math
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))                     # toolcall_step37 (pure at import time)
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(1, str(_HERE.parents[1]))      # the repo root, for the STEP37 spec

import toolcall_step37 as tc  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402  (pure python)

MIB = 2 ** 20
DM12_FLOOR_MIB = 12_288          # step37_engine.DM12_FLOOR_MIB (a unit test pins the two)
N_LAYERS = STEP37.num_layers     # 45 decoder layers; the checkpoint's MTP layers stay out
HIDDEN = STEP37.hidden_size
VOCAB = STEP37.vocab_size
EXCLUDED = STEP37.excluded_prefixes
SLACK_MIB = 512
ROTARY_PREFIX = "self_attn.rotary_emb."
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2,
               "U16": 2, "I32": 4, "U32": 4, "I64": 8, "U64": 8, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1}
WIRING_SUSPECT_BELOW = 0.5


# --- blocks -> teacher-forced sequences (pure) ------------------------------------------


def teacher_forced_input(prompt_ids: list, gen_ids: list) -> tuple:
    """-> (input ids, first scored position). The logits at position P-1+j predict
    gen_ids[j], so the input is the prompt plus every generated token but the last."""
    if not prompt_ids or not gen_ids:
        raise ValueError("teacher forcing needs a prompt and at least one generated token")
    return list(prompt_ids) + list(gen_ids[:-1]), len(prompt_ids) - 1


def load_sequences(block_files: list, only=None) -> list:
    """Rows of one or more blocks files (a later file overrides an earlier one for the
    same prompt) -> the sequences to score, in prompt order. A row without `gen_ids` is
    refused: re-tokenizing decoded text is not the engine's exact trajectory."""
    by_prompt = {}
    for rows in block_files:
        seen = set()
        for row in rows:
            i = int(row["prompt"])
            if i in seen:
                raise SystemExit(f"p{i:02d} appears twice in one blocks file")
            seen.add(i)
            by_prompt[i] = row
    seqs = []
    for i in sorted(by_prompt):
        if only is not None and i not in only:
            continue
        row = by_prompt[i]
        if not row.get("ids") or not row.get("gen_ids"):
            raise SystemExit(
                f"p{i:02d}: the blocks row has no ids/gen_ids; rerun "
                "`toolcall_step37.py engine` (it saves gen_ids) - teacher forcing on "
                "re-tokenized text is not the engine's exact trajectory")
        prompt_ids = [int(t) for t in row["ids"]]
        gen_ids = [int(t) for t in row["gen_ids"]]
        input_ids, first = teacher_forced_input(prompt_ids, gen_ids)
        seqs.append({"prompt": i, "domain": row.get("domain"),
                     "stop_reason": row.get("stop_reason"), "prompt_ids": prompt_ids,
                     "gen_ids": gen_ids, "input_ids": input_ids, "first_scored": first})
    if only is not None and {s["prompt"] for s in seqs} != set(only):
        missing = sorted(set(only) - {s["prompt"] for s in seqs})
        raise SystemExit(f"prompts not found in the blocks files: {missing}")
    if not seqs:
        raise SystemExit("no sequences to score")
    return seqs


# --- checkpoint layout from the safetensors headers (pure) ------------------------------


def read_safetensors_header(path) -> tuple:
    """-> (header dict, byte offset where the data section starts)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SystemExit(f"{path}: not a safetensors file (short header)")
        n = struct.unpack("<Q", raw)[0]
        if n > 100 * MIB:
            raise SystemExit(f"{path}: implausible safetensors header of {n} B")
        header = json.loads(f.read(n))
    return header, 8 + n


def tensor_table(checkpoint: Path) -> dict:
    """{tensor key: (shard file name, bytes)} of the whole checkpoint, from the headers
    alone (nothing is loaded). Checks each tensor's byte length against dtype x shape and
    against the shard size (a truncated download fails here, not mid-run)."""
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    weight_map = None
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
    elif (checkpoint / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        raise SystemExit(f"{checkpoint}: no model.safetensors.index.json or model.safetensors")
    table = {}
    for shard in shards:
        path = checkpoint / shard
        header, data_start = read_safetensors_header(path)
        size = path.stat().st_size
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            begin, end = meta["data_offsets"]
            nbytes = end - begin
            per = DTYPE_BYTES.get(meta.get("dtype"))
            if per is not None and nbytes != math.prod(meta["shape"]) * per:
                raise SystemExit(f"{shard}: {key} holds {nbytes} B, not dtype x shape")
            if data_start + end > size:
                raise SystemExit(f"{shard}: {key} ends past the file end - truncated shard?")
            table[key] = (shard, nbytes)
    if weight_map is not None:
        wrong = [k for k, s in weight_map.items() if table.get(k, (None,))[0] != s]
        if wrong:
            raise SystemExit(f"index and shard headers disagree on {len(wrong)} keys, "
                             f"e.g. {wrong[:4]}")
    return table


def _excluded(key: str) -> bool:
    return any(part.startswith(EXCLUDED) for part in key.split("."))


def _outside_layers(key: str) -> bool:
    return not key.startswith("layers.") and ".layers." not in key


def detect_base(keys) -> str:
    """The text model's key prefix: what precedes the ONE `embed_tokens.weight` that is
    neither inside a decoder layer nor excluded (vision, MTP). Layer L is then
    `<base>layers.<L>.`, the final norm `<base>norm.weight`."""
    hits = [k for k in keys if k.endswith("embed_tokens.weight") and not _excluded(k)
            and _outside_layers(k)]
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one text embed_tokens.weight, found {hits[:6]}")
    base = hits[0][:-len("embed_tokens.weight")]
    if not any(k.startswith(f"{base}layers.0.") for k in keys):
        raise SystemExit(f"no `{base}layers.0.` tensors next to {hits[0]}")
    return base


def lm_head_key(keys, base: str):
    """The text lm_head key, or None when the checkpoint ties it to the embedding. With
    several candidates the one sharing the longest prefix with `base` wins."""
    cands = [k for k in keys if k.endswith("lm_head.weight") and not _excluded(k)
             and _outside_layers(k)]
    if not cands:
        return None
    return max(cands, key=lambda k: (len(os.path.commonprefix([k, base])), -len(k)))


def layer_tensors(table: dict, base: str, layer: int) -> dict:
    prefix = f"{base}layers.{layer}."
    return {k[len(prefix):]: v[1] for k, v in table.items() if k.startswith(prefix)}


def memory_plan(table: dict, base: str, seqs: list, *, act_mib: int = 4096,
                logits_chunk: int = 256, layers: int = N_LAYERS) -> dict:
    """The peak-memory budget of one batch run in MiB (see the module docstring). Every
    term is exact bytes from the headers, summed, the phase maximum taken, then rounded
    UP once."""
    lens = [len(s["input_ids"]) for s in seqs]
    hidden_b = sum(lens) * HIDDEN * 2
    mask_b = max(lens) ** 2 * 4
    act_b = act_mib * MIB
    embed_b = table[f"{base}embed_tokens.weight"][1]
    peak_layer, layer_b = None, 0
    for L in range(layers):
        sizes = layer_tensors(table, base, L)
        if not sizes:
            raise SystemExit(f"no tensors under `{base}layers.{L}.` in the checkpoint")
        b = sum(sizes.values()) + max(sizes.values())
        if b > layer_b:
            peak_layer, layer_b = L, b
    head_key = lm_head_key(table, base)
    head_b = table[head_key][1] if head_key else embed_b
    norm_key = f"{base}norm.weight"
    if norm_key not in table:
        raise SystemExit(f"no final norm `{norm_key}` in the checkpoint")
    logits_b = logits_chunk * VOCAB * 4 * 2
    phases = {"embed": 2 * embed_b + hidden_b,
              "layer": layer_b + hidden_b + mask_b + act_b,
              "head": 2 * head_b + table[norm_key][1] + hidden_b + logits_b}
    binding = max(phases, key=phases.get)
    total_b = phases[binding] + SLACK_MIB * MIB
    return {"need_mib": -(-total_b // MIB),
            "layer_weights_and_staging_mib": layer_b // MIB, "hidden_store_mib": hidden_b // MIB,
            "mask_mib": mask_b // MIB, "activations_mib": act_mib,
            "embed_phase_mib": phases["embed"] // MIB, "head_phase_mib": phases["head"] // MIB,
            "slack_mib": SLACK_MIB, "binding_phase": binding, "peak_layer": peak_layer,
            "lm_head": head_key or "tied to embed_tokens", "sequences": len(seqs),
            "scored_positions": sum(len(s["gen_ids"]) for s in seqs),
            "max_positions": max(lens), "total_bytes": total_b}


def check_layer_keys(layer: int, want, have, allow_unused: bool = False) -> list:
    """Fail-closed 1:1 mapping between the module's state_dict keys and the checkpoint
    keys of one layer (rotary keys excluded by the caller: they are rebuilt from the
    config). Returns the unused keys when --allow-unused-keys lets them through."""
    missing = sorted(set(want) - set(have))
    unused = sorted(set(have) - set(want))
    if missing:
        raise SystemExit(f"layer {layer}: {len(missing)} module keys are not in the "
                         f"checkpoint, e.g. {missing[:6]} (a storage layout the official "
                         "module does not expect?)")
    if unused and not allow_unused:
        raise SystemExit(f"layer {layer}: {len(unused)} checkpoint keys the module does not "
                         f"consume, e.g. {unused[:6]}; check they are not weights the "
                         "official forward needs, then pass --allow-unused-keys")
    return unused


# --- scoring (pure) ----------------------------------------------------------------------


def block_span(pieces: list):
    """[start, end) token range of the generated <tool_call> ... </tool_call> block from
    the tokens' vocabulary strings (byte-level glyph forms: the tags are ASCII without
    spaces, so they appear verbatim even when split across tokens). An unterminated
    block runs to the end; no block -> None."""
    offsets, text = [], ""
    for p in pieces:
        offsets.append(len(text))
        text += p or ""
    a = text.find("<tool_call>")
    if a < 0:
        return None
    b = text.find(tc.TOOL_END, a)
    end_char = b + len(tc.TOOL_END) if b >= 0 else len(text)
    start = bisect.bisect_right(offsets, a) - 1
    end = bisect.bisect_right(offsets, end_char - 1)
    return start, end


def score_sequence(seq: dict, bf16_ids: list, engine_lp: list, top_lp: list,
                   ranks: list, piece=None, keep_positions: bool = True) -> dict:
    """One prompt's row from the per-position bf16 results over the generated region:
    bf16_ids[j] = bf16 argmax at position P-1+j, engine_lp[j] / top_lp[j] = bf16
    log-probabilities of the engine's token and of the argmax, ranks[j] = how many tokens
    bf16 scores strictly above the engine's (0 = top-1 or tied)."""
    gen = seq["gen_ids"]
    n = len(gen)
    if not (len(bf16_ids) == len(engine_lp) == len(top_lp) == len(ranks) == n):
        raise ValueError("per-position arrays must match the generated length")
    agree = [int(b) == int(e) for b, e in zip(bf16_ids, gen)]
    first = next((j for j, ok in enumerate(agree) if not ok), None)
    row = {"prompt": seq["prompt"], "domain": seq.get("domain"),
           "stop_reason": seq.get("stop_reason"), "prompt_tokens": len(seq["prompt_ids"]),
           "gen_tokens": n, "agree": sum(agree), "agreement": sum(agree) / n,
           "top1_or_tied": sum(1 for r in ranks if r == 0),
           "first_divergence": first,
           "engine_nll_mean": -sum(engine_lp) / n}
    span = block_span([piece(t) for t in gen]) if piece is not None else None
    if first is not None:
        row["first_divergence_detail"] = {
            "index": first, "engine_token": gen[first], "bf16_token": int(bf16_ids[first]),
            "engine_piece": piece(gen[first]) if piece else None,
            "bf16_piece": piece(int(bf16_ids[first])) if piece else None,
            "engine_logprob": round(float(engine_lp[first]), 4),
            "bf16_logprob": round(float(top_lp[first]), 4),
            "margin_nats": round(float(top_lp[first] - engine_lp[first]), 4),
            "engine_rank": int(ranks[first])}
    if span is None:
        row["block_span"] = None
        row["divergence_region"] = "none" if first is None else (
            "no_block" if piece is not None else "unknown")
    else:
        a, b = span
        inside = agree[a:b]
        row.update({"block_span": [a, b], "block_positions": b - a,
                    "block_agree": sum(inside),
                    "block_agreement": sum(inside) / (b - a) if b > a else None,
                    "block_divergences": [j for j in range(a, b) if not agree[j]][:64]})
        row["divergence_region"] = ("none" if first is None else "before_block" if first < a
                                    else "in_block" if first < b else "after_block")
    if keep_positions:
        row["per_position"] = {
            "bf16_argmax": [int(t) for t in bf16_ids],
            "engine_logprob": [round(float(x), 4) for x in engine_lp],
            "bf16_logprob": [round(float(x), 4) for x in top_lp],
            "engine_rank": [int(r) for r in ranks]}
    return row


def summarize(rows: list) -> dict:
    """Micro (all positions) and macro (per prompt) agreement, block agreement, where the
    first divergences fall, and a wiring tripwire: a near-identical model that agrees
    with the engine on fewer than half the greedy positions teacher-forced points at a
    broken reference (or engine) composition - inspect before reading any result."""
    positions = sum(r["gen_tokens"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    block_pos = sum(r.get("block_positions", 0) for r in rows)
    block_agree = sum(r.get("block_agree", 0) for r in rows)
    micro = agree / positions if positions else None
    return {"sequences": len(rows), "positions": positions,
            "agreement_mean_per_position": micro,
            "agreement_mean_per_prompt": sum(r["agreement"] for r in rows) / len(rows),
            "top1_or_tied_per_position": sum(r["top1_or_tied"] for r in rows) / positions,
            "fully_agreeing_prompts": sum(1 for r in rows if r["first_divergence"] is None),
            "first_divergence_regions": dict(Counter(r["divergence_region"] for r in rows)),
            "block_positions": block_pos,
            "block_agreement_mean_per_position": block_agree / block_pos if block_pos else None,
            "prompts_with_block_divergence": sum(
                1 for r in rows if r.get("block_positions") and r["block_agree"] < r["block_positions"]),
            "engine_nll_mean_per_position": sum(r["engine_nll_mean"] * r["gen_tokens"]
                                                for r in rows) / positions,
            "wiring_suspect": micro is not None and micro < WIRING_SUSPECT_BELOW}


def format_table(rows: list) -> str:
    lines = [f"{'prompt':<6} {'domain':<17} {'stop':<9} {'gen':>5} {'agree':>7} "
             f"{'first_div':>9} {'region':<13} {'block':>11} {'margin':>7}"]
    for r in rows:
        blk = (f"{r['block_agree']}/{r['block_positions']}"
               if r.get("block_positions") else "-")
        det = r.get("first_divergence_detail") or {}
        lines.append(
            f"p{r['prompt']:02d}    {str(r['domain']):<17} {str(r['stop_reason']):<9} "
            f"{r['gen_tokens']:>5} {r['agreement']:>7.4f} "
            f"{'-' if r['first_divergence'] is None else r['first_divergence']:>9} "
            f"{r['divergence_region']:<13} {blk:>11} "
            f"{det.get('margin_nats', '-'):>7}")
    return "\n".join(lines)


def parse_only(text):
    if not text:
        return None
    return {int(x) for x in text.replace("p", "").split(",") if x.strip()}


def mask_kwargs(fn, cfg, embeds, pos) -> dict:
    """Keyword arguments for the modeling module's mask builders across transformers
    versions: the embeddings argument is `input_embeds` or `inputs_embeds`, and
    cache_position is passed only where it is required (dump_layers_official.py, the
    validated call, passes none)."""
    params = inspect.signature(fn).parameters
    if "input_embeds" in params:
        emb_arg = "input_embeds"
    elif "inputs_embeds" in params:
        emb_arg = "inputs_embeds"
    else:
        raise SystemExit(f"{getattr(fn, '__name__', fn)} takes no input(s)_embeds argument")
    kw = {"config": cfg, emb_arg: embeds, "attention_mask": None, "past_key_values": None,
          "position_ids": pos}
    cp = params.get("cache_position")
    if cp is not None and cp.default is inspect.Parameter.empty:
        kw["cache_position"] = pos[0]
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return kw
    return {k: v for k, v in kw.items() if k in params}


def load_step_modules(code_dir: Path) -> tuple:
    """Import the checkpoint's configuration and modeling files as one package (named
    after the directory, so two checkpoints never collide) and check the names this tool
    relies on exist."""
    code_dir = Path(code_dir).resolve()
    auto = json.loads((code_dir / "config.json").read_text()).get("auto_map", {})

    def module_of(ref, default):
        return ref.split("--")[-1].split(".")[0] if ref else default

    cfg_name = module_of(auto.get("AutoConfig"), "configuration_step3p7")
    mdl_name = module_of(auto.get("AutoModelForCausalLM") or auto.get("AutoModel"),
                         "modeling_step3p7")
    pkg = "_step37_official_" + hashlib.sha1(str(code_dir).encode()).hexdigest()[:10]
    if pkg not in sys.modules:
        spec = importlib.machinery.ModuleSpec(pkg, None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(code_dir)]
        sys.modules[pkg] = module
    cfg_mod = importlib.import_module(f"{pkg}.{cfg_name}")
    mdl_mod = importlib.import_module(f"{pkg}.{mdl_name}")
    need = {cfg_mod: ("Step3p7TextConfig",),
            mdl_mod: ("Step3p7DecoderLayer", "Step3p7RotaryEmbedding",
                      "create_causal_mask", "create_sliding_window_causal_mask")}
    missing = [f"{m.__name__.split('.')[-1]}.{n}" for m, names in need.items()
               for n in names if not hasattr(m, n)]
    if missing:
        raise SystemExit(f"the checkpoint modeling lacks {missing}")
    return cfg_mod, mdl_mod


def tokenizer_pieces(checkpoint: Path):
    """id -> vocabulary string (glyph form) from tokenizer.json, or None without the
    tokenizers package (the block region and the divergence pieces are then omitted)."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    path = Path(checkpoint) / "tokenizer.json"
    if not path.is_file():
        return None
    tok = Tokenizer.from_file(str(path))
    return tok.id_to_token


# --- the GPU pass (torch lives only below the guard) -------------------------------------


class ShardReader:
    """Lazy per-tensor reads through safe_open: each `get` materialises one tensor on
    the host, copies it to the device and drops the host copy."""

    def __init__(self, checkpoint: Path, table: dict, safe_open):
        self.dir, self.table, self._safe_open = Path(checkpoint), table, safe_open
        self._handles = {}

    def get(self, key: str, device):
        shard = self.table[key][0]
        handle = self._handles.get(shard)
        if handle is None:
            handle = self._safe_open(str(self.dir / shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle.get_tensor(key).to(device)

    def close(self):
        self._handles.clear()


def _build_layer(torch, mdl, cfg, reader, base, layer, dev, allow_unused):
    with torch.device("meta"):
        mod = mdl.Step3p7DecoderLayer(cfg, layer_idx=layer)
    mod.self_attn.rotary_emb = mdl.Step3p7RotaryEmbedding(cfg, device=dev, layer_idx=layer)
    want = [k for k in mod.state_dict() if not k.startswith(ROTARY_PREFIX)]
    prefix = f"{base}layers.{layer}."
    have = [k[len(prefix):] for k in reader.table
            if k.startswith(prefix) and not k[len(prefix):].startswith(ROTARY_PREFIX)]
    check_layer_keys(layer, want, have, allow_unused)
    state = {k: reader.get(prefix + k, dev) for k in want}
    res = mod.load_state_dict(state, strict=False, assign=True)
    bad = [k for k in res.missing_keys if not k.startswith(ROTARY_PREFIX)]
    if bad or res.unexpected_keys:
        raise SystemExit(f"layer {layer}: load_state_dict missing {bad[:6]} unexpected "
                         f"{list(res.unexpected_keys)[:6]}")
    still_meta = [n for n, t in list(mod.named_parameters()) + list(mod.named_buffers())
                  if t.is_meta]
    if still_meta:
        raise SystemExit(f"layer {layer}: tensors still on meta after loading: {still_meta[:6]}")
    return mod.eval()


def _final_norm(torch, mdl, cfg, reader, base, dev):
    w = reader.get(f"{base}norm.weight", dev)
    eps = float(getattr(cfg, "rms_norm_eps", 1e-5))
    cls = getattr(mdl, "Step3p7RMSNorm", None)
    if cls is not None:
        try:
            with torch.device("meta"):
                norm = cls(cfg.hidden_size, eps=eps)
            norm.load_state_dict({"weight": w}, strict=True, assign=True)
            return norm.eval(), "Step3p7RMSNorm"
        except (TypeError, RuntimeError) as e:
            print(f"final norm: the official class did not build ({e}); using the spec's "
                  "plus-one RMSNorm", flush=True)

    def plus_one(x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return (y * (1.0 + w.float())).to(x.dtype)
    return plus_one, "plus-one RMSNorm (spec official_plus_one)"


def _teacher_forced_pass(args, seqs, table, base, piece):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    ckpt = Path(args.checkpoint)
    cfg_mod, mdl = load_step_modules(Path(args.code_dir or args.checkpoint))
    raw_cfg = json.loads((ckpt / "config.json").read_text())
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    cfg = cfg_mod.Step3p7TextConfig(**text_cfg)
    cfg._attn_implementation = "sdpa"
    if int(cfg.num_hidden_layers) != N_LAYERS:
        raise SystemExit(f"config has {cfg.num_hidden_layers} decoder layers, the STEP37 "
                         f"spec {N_LAYERS}")
    head_key = lm_head_key(table, base)
    if head_key is None and not (getattr(cfg, "tie_word_embeddings", False)
                                 or raw_cfg.get("tie_word_embeddings", False)):
        raise SystemExit("no lm_head.weight in the checkpoint and the config does not tie it")
    dev = torch.device("cuda")
    reader = ShardReader(ckpt, table, safe_open)
    meta = {"torch": torch.__version__, "base": base,
            "lm_head": head_key or "tied to embed_tokens", "layer_seconds": [],
            "layer_peak_alloc_mib": []}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except ImportError:
        pass
    t0 = time.perf_counter()
    with torch.no_grad():
        emb = reader.get(f"{base}embed_tokens.weight", dev)
        hidden = [F.embedding(torch.tensor(s["input_ids"], dtype=torch.long, device=dev),
                              emb).unsqueeze(0) for s in seqs]
        del emb
        reader.close()
        gc.collect()
        torch.cuda.empty_cache()
        for L in range(N_LAYERS):
            t1 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            layer = _build_layer(torch, mdl, cfg, reader, base, L, dev, args.allow_unused_keys)
            kind = layer.attention_type
            for k in range(len(seqs)):
                h = hidden[k]
                pos = torch.arange(h.shape[1], device=dev).unsqueeze(0)
                if kind == "full_attention":
                    mask_fn = mdl.create_causal_mask
                elif kind == "sliding_attention":
                    mask_fn = mdl.create_sliding_window_causal_mask
                else:
                    raise SystemExit(f"layer {L}: unknown attention_type {kind!r}")
                mask = mask_fn(**mask_kwargs(mask_fn, cfg, h, pos))
                y = layer(h, attention_mask=mask, position_ids=pos, cache_position=pos[0])
                hidden[k] = y[0] if isinstance(y, tuple) else y
                del mask, y
            peak = torch.cuda.max_memory_allocated() // MIB
            del layer
            reader.close()
            gc.collect()
            torch.cuda.empty_cache()
            free = tc.read_mem_available_mib()
            dt = time.perf_counter() - t1
            meta["layer_seconds"].append(round(dt, 2))
            meta["layer_peak_alloc_mib"].append(int(peak))
            print(f"layer {L:2d} {kind:<17} {dt:6.1f} s, peak alloc {peak} MiB, "
                  f"MemAvailable {free} MiB", flush=True)
            if free < DM12_FLOOR_MIB:
                raise SystemExit(f"MemAvailable {free} MiB fell under the {DM12_FLOOR_MIB} MiB "
                                 f"floor after layer {L}: aborting (fail-closed)")
        norm, meta["final_norm"] = _final_norm(torch, mdl, cfg, reader, base, dev)
        w_head = reader.get(head_key or f"{base}embed_tokens.weight", dev)
        reader.close()
        rows = []
        for k, s in enumerate(seqs):
            first, n = s["first_scored"], len(s["gen_ids"])
            region = hidden[k][0, first:first + n]
            target = torch.tensor(s["gen_ids"], dtype=torch.long, device=dev)
            bf16_ids, engine_lp, top_lp, ranks = [], [], [], []
            for c0 in range(0, n, args.logits_chunk):
                x = norm(region[c0:c0 + args.logits_chunk].unsqueeze(0))[0]
                logits = F.linear(x, w_head).float()
                logp = torch.log_softmax(logits, dim=-1)
                top_i = logits.argmax(dim=-1)            # first index on ties
                tgt = target[c0:c0 + args.logits_chunk]
                lp_t = logp.gather(-1, tgt[:, None])[:, 0]
                bf16_ids += top_i.tolist()
                engine_lp += lp_t.tolist()
                top_lp += logp.gather(-1, top_i[:, None])[:, 0].tolist()
                ranks += (logp > lp_t[:, None]).sum(dim=-1).tolist()
                del logits, logp
            rows.append(score_sequence(s, bf16_ids, engine_lp, top_lp, ranks, piece,
                                       keep_positions=not args.no_positions))
            hidden[k] = None
            r = rows[-1]
            print(f"  p{s['prompt']:02d}: agreement {r['agreement']:.4f} over {n} positions, "
                  f"first divergence {r['first_divergence']} ({r['divergence_region']})",
                  flush=True)
    meta["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return rows, meta


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", type=Path, nargs="+", required=True,
                    help="blocks file(s) from `toolcall_step37.py engine`; for a prompt "
                         "present in several, the last file wins")
    ap.add_argument("--checkpoint", type=Path, default=Path("/models/step-3.7-flash-bf16"),
                    help="the official bf16 checkpoint directory")
    ap.add_argument("--code-dir", type=Path, default=None,
                    help="where configuration_/modeling_*.py live (default: --checkpoint)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default=None, help="comma-separated prompt indices, e.g. 3,20")
    ap.add_argument("--act-mib", type=int, default=4096,
                    help="activation allowance of the layer phase (see the docstring)")
    ap.add_argument("--logits-chunk", type=int, default=256)
    ap.add_argument("--no-positions", action="store_true",
                    help="omit the per-position arrays from the output JSON")
    ap.add_argument("--allow-unused-keys", action="store_true",
                    help="let checkpoint keys the official layer does not consume through")
    ap.add_argument("--plan-only", action="store_true",
                    help="print the budget and the preflight decision; never imports torch")
    return ap


def run(args) -> dict:
    files = [json.loads(Path(p).read_text()) for p in args.blocks]
    seqs = load_sequences(files, parse_only(args.only))
    table = tensor_table(args.checkpoint)
    base = detect_base(table)
    plan = memory_plan(table, base, seqs, act_mib=args.act_mib,
                       logits_chunk=args.logits_chunk)
    print(f"rescore plan: {plan['sequences']} sequences, {plan['scored_positions']} scored "
          f"positions, longest {plan['max_positions']}, binding phase "
          f"{plan['binding_phase']} (peak layer {plan['peak_layer']}), lm_head "
          f"{plan['lm_head']}", flush=True)
    if args.plan_only:
        out = {"tool": "rescore_step37", "plan_only": True, "plan": plan}
        try:
            out["preflight"] = tc.uma_preflight("rescore", plan, tc.read_mem_available_mib(),
                                                DM12_FLOOR_MIB)
        except SystemExit as e:
            out["preflight"] = {"refused_or_unknown": str(e)}
            print(f"preflight: {e}", flush=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        return out
    pre = tc.uma_preflight("rescore", plan, tc.read_mem_available_mib(), DM12_FLOOR_MIB)
    try:
        import torch
    except ImportError:
        raise SystemExit("the re-scoring needs torch with a GPU; nothing was loaded "
                         "(--plan-only checks the budget without it)") from None
    if not torch.cuda.is_available():
        raise SystemExit("torch.cuda.is_available() is False: the re-scoring runs only on "
                         "the GPU host; nothing was loaded")
    rows, meta = _teacher_forced_pass(args, seqs, table, base,
                                      tokenizer_pieces(args.checkpoint))
    summary = summarize(rows)
    print(format_table(rows), flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    out = {"tool": "rescore_step37", "blocks": [str(p) for p in args.blocks],
           "checkpoint": str(args.checkpoint), "plan": plan, "preflight": pre,
           "meta": meta, "summary": summary, "rows": rows}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"rescore saved: {args.out}", flush=True)
    return out


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

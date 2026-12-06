# SPDX-License-Identifier: Apache-2.0
# Derived from the Apache-2.0 Qwen4 modeling and configuration of transformers v5.26.0 vendored
# in third_party/transformers-5.26.0-qwen4_moe/ (The Qwen Team and The HuggingFace Inc. team);
# original repo code otherwise.
"""The artifact to official-model contract (contract C-C) for the transformers 5.26.0 oracle.

Three pure maps, numpy only: `hf_text_config` turns a family spec into the exact kwargs of
`Qwen4MoeTextConfig`; `oracle_name` and `oracle_param_shapes` rename every checkpoint tensor
to its oracle state-dict name and shape (the 128 table shards aggregate into ONE
`ple_embedding` tensor, the fused experts keep their (E, 2I, H) and (E, H, I) shapes);
`iter_oracle_state` walks a `Qwen4RefWeights` and yields those tensors in the requested
dtype, experts cast per expert before stacking and norms RAW (the official model adds the
plus one of the fold itself). The container tool of build point 3 imports only this module
and the parity harness.
"""
import numpy as np

from slotstream_spark.model.families import qwen4_artifact


def hf_text_config(spec) -> dict:
    """The exact `Qwen4MoeTextConfig(**hf_text_config(spec))` kwargs of a family spec."""
    partial = spec.rotary_dim / spec.head_dim
    return {
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.hidden_size,
        "num_hidden_layers": spec.num_layers,
        "num_attention_heads": spec.num_attention_heads,
        "num_key_value_heads": spec.num_key_value_heads,
        "head_dim": spec.head_dim,
        "hidden_act": spec.hidden_act,
        "rms_norm_eps": spec.rms_norm_eps,
        "max_position_embeddings": spec.max_positions,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "linear_conv_kernel_dim": spec.conv_kernel,
        "linear_key_head_dim": spec.gdn_key_dim,
        "linear_value_head_dim": spec.gdn_value_dim,
        "linear_num_key_heads": spec.gdn_key_heads,
        "linear_num_value_heads": spec.gdn_value_heads,
        "moe_intermediate_size": spec.moe_intermediate,
        "shared_expert_intermediate_size": spec.shared_expert_intermediate,
        "num_experts": spec.num_experts,
        "num_experts_per_tok": spec.top_k,
        "norm_topk_prob": spec.router_norm_topk_prob,
        "layer_types": ["full_attention" if l in spec.attn_layers else "linear_attention"
                        for l in range(spec.num_layers)],
        "bos_token_id": spec.bos_token,
        "eos_token_id": spec.ngram_eos,
        "hc_count": spec.hc_count,
        "hc_lowrank": spec.hc_lowrank,
        "ple_layer_ids": [spec.ple_layer + 1],
        "ple_embed_dim": spec.ple_embed_dim,
        "ple_conv_kernel_size": spec.ple_conv_kernel,
        "ngram_size": spec.ngram_size,
        "heads_per_ngram": spec.heads_per_ngram,
        "ngram_vocab_size_base": spec.ngram_vocab_size_base,
        "make_ngram_vocab_size_divisible_by": spec.ngram_divisor,
        "split_ngram_parts": spec.ngram_parts,
        "seed": spec.ngram_seed,
        "indexer_n_heads": spec.indexer_heads,
        "indexer_kv_heads": spec.indexer_kv_heads,
        "indexer_head_dim": spec.indexer_head_dim,
        "indexer_budget": spec.indexer_budget,
        "indexer_compress_ratio": spec.indexer_ratio,
        "output_gate_type": spec.gdn_output_gate,
        "partial_rotary_factor": partial,
        "rope_parameters": {"rope_type": "default", "rope_theta": spec.rope_theta,
                            "partial_rotary_factor": partial, "mrope_section": [11, 11, 10],
                            "mrope_interleaved": True},
    }


def oracle_name(checkpoint_name: str) -> str:
    """The oracle state-dict name of a text-model checkpoint name: `model.language_model.`
    becomes `model.`, `lm_head.weight` is unchanged, table shards and the excluded towers
    are refused."""
    if checkpoint_name == "lm_head.weight":
        return "lm_head.weight"
    if "ngram_embedding.shard_" in checkpoint_name:
        raise ValueError(f"{checkpoint_name!r} is a table shard: the oracle holds ONE "
                         "ple_embedding tensor, name the aggregate instead")
    if checkpoint_name.startswith("model.visual.") or checkpoint_name.startswith("mtp."):
        raise ValueError(f"{checkpoint_name!r} is not part of the text model")
    if checkpoint_name.startswith(qwen4_artifact.PREFIX):
        return "model." + checkpoint_name[len(qwen4_artifact.PREFIX):]
    raise ValueError(f"{checkpoint_name!r} is not a text-model checkpoint name")


def table_oracle_name(spec) -> str:
    """The oracle name of the whole PLE table of a spec."""
    return f"model.layers.{spec.ple_layer}.ple.ple_embedding.ngram_embedding.weight"


def oracle_param_shapes(spec) -> dict:
    """Every oracle state-dict name and shape of a spec, in `iter_oracle_state` order:
    the renamed residents, the fused expert tensors per layer, the table last."""
    shapes: dict[str, tuple] = {}
    for cname, (_, shape) in qwen4_artifact.resident_layout(spec).items():
        shapes[oracle_name(cname)] = tuple(shape)
    experts, inter, h = spec.num_experts, spec.moe_intermediate, spec.hidden_size
    for layer in range(spec.num_layers):
        gate_up, down = qwen4_artifact.expert_source_names(spec, layer)
        shapes[oracle_name(gate_up)] = (experts, 2 * inter, h)
        shapes[oracle_name(down)] = (experts, h, inter)
    shapes[table_oracle_name(spec)] = (spec.ngram_rows, spec.ngram_row_values)
    return shapes


def _expert_source(spec, layer, swap):
    """(slot, source_expert) pairs of one layer: `swap = (layer, a, b)` exchanges a and b."""
    a, b = (swap[1], swap[2]) if swap else (None, None)
    for e in range(spec.num_experts):
        yield e, (b if e == a else (a if e == b else e))

def iter_oracle_state_pieces(weights, *, dtype=np.float32, table: bool = True, swap=None):
    """Yield (name, expert_index, array) in `iter_oracle_state` order, with the two expert
    tensors of each layer arriving one expert at a time (expert_index 0..E-1, gate rows
    before up rows inside `gate_up`): a consumer copies each [E, ...] slice as it arrives
    instead of holding a whole fp32 stack per layer, which is the dump's memory peak at real
    scale. Every other name arrives once with expert_index None. `swap = (layer, a, b)`."""
    spec = weights.spec
    layout = qwen4_artifact.resident_layout(spec)
    for cname, (kind, _) in layout.items():
        if kind == "affine":
            arr = weights.affine(cname)
        elif kind == "raw_bf16":
            arr = weights.raw(cname)
        else:
            arr = weights.hash_buffers()[cname.rsplit(".", 1)[-1]]
            yield oracle_name(cname), None, arr
            continue
        yield oracle_name(cname), None, np.ascontiguousarray(arr, dtype=dtype)
    for layer in range(spec.num_layers):
        gate_up, down = qwen4_artifact.expert_source_names(spec, layer)
        swap_l = swap if (swap and swap[0] == layer) else None
        for e, src in _expert_source(spec, layer, swap_l):
            rec = weights.expert(layer, int(src))
            yield (oracle_name(gate_up), e,
                   np.concatenate([rec["gate"], rec["up"]], axis=0).astype(dtype, copy=False))
            yield oracle_name(down), e, rec["down"].astype(dtype, copy=False)
    if table:
        rows = weights.ngram_rows(range(spec.ngram_rows))
        yield table_oracle_name(spec), None, np.ascontiguousarray(rows, dtype=dtype)

def iter_oracle_state(weights, *, dtype=np.float32, table: bool = True, swap=None):
    """Yield (name, array) over `oracle_param_shapes(spec)` in order: affine residents from
    `weights.affine`, raw ones from `weights.raw` (norms RAW, the official adds the 1), the
    int64 hash buffers, the per-layer expert tensors stacked per layer, and the table rows
    when `table`. `swap = (layer, a, b)`. Aggregates `iter_oracle_state_pieces`."""
    spec = weights.spec
    layout = qwen4_artifact.resident_layout(spec)
    pieces = iter_oracle_state_pieces(weights, dtype=dtype, table=table, swap=swap)
    for cname, (kind, _) in layout.items():
        name, _, arr = next(pieces)
        yield name, arr
    for layer in range(spec.num_layers):
        gate_up, down = qwen4_artifact.expert_source_names(spec, layer)
        gu_name, dn_name = oracle_name(gate_up), oracle_name(down)
        gu_rows, dn_rows = [], []
        for name, e, arr in pieces:
            if name == gu_name:
                gu_rows.append(arr)
            elif name == dn_name:
                dn_rows.append(arr)
                if len(dn_rows) == spec.num_experts:
                    break
            else:
                raise AssertionError(f"unexpected piece {name} inside layer {layer}")
        yield gu_name, np.stack(gu_rows)
        yield dn_name, np.stack(dn_rows)
    for name, _, arr in pieces:
        yield name, arr

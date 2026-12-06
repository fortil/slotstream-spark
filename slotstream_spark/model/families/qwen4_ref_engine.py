# SPDX-License-Identifier: Apache-2.0
# Derived from the Apache-2.0 Qwen4 modeling of transformers v5.26.0 vendored in
# third_party/transformers-5.26.0-qwen4_moe/ (The Qwen Team and The HuggingFace Inc. team);
# original repo code otherwise.
"""The numpy fp64 reference engine for the `qwen4-mixb-v1` artifact (contract C-D).

One block-wise `forward(ids)` over explicit state serves prefill (T tokens) and decode
(T = 1), exactly like the official model runs its layers over a cache. Numerics: float64
everywhere, the ordinary norms folded once in float32, eps read from the spec (1e-6), the
gated GDN norm multiplied by `w` as stored, and two deliberate departures from the bf16
official path (decision D1, until the oracle measurement): the top-k routing weights stay
float64 where the official casts them to bf16, and the routed outputs are summed in float64
in ascending expert id where the official accumulates into a bf16 buffer in the same order.
Ids in, ids out: the engine and the parity harness take token ids, so parity does not depend
on the tokenizer. Text becomes ids through `qwen4_tokenizer.Qwen4Tokenizer` (build phase
point 4), a standard-library port of the upstream tiktoken path that reads the vendored
`tiktoken.model` pinned in `SHA256SUMS.vendored`; this module does not import it (decision
D12, flipped by point 4). Position semantics: `pos` is the NEXT position (prefill of
T tokens leaves `pos = T`), the convention the Step engine of
`slotstream_spark/runtime/step37_engine.py` states for Step; that engine is a structure
reference only and is never imported here.
"""
from dataclasses import dataclass

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from slotstream_spark.model.ngram_hash import NgramHasher


def check_spec(spec) -> None:
    """Fail closed unless the spec carries the conventions the engine implements. Every
    refusal names its field."""
    if spec.rmsnorm_convention != "official_plus_one":
        raise ValueError(f"spec rmsnorm_convention: must be official_plus_one, "
                         f"got {spec.rmsnorm_convention!r}")
    if spec.norm_weight_folded:
        raise ValueError("spec norm_weight_folded: must be False, the engine folds in float32")
    if spec.gated_norm_plus_one:
        raise ValueError("spec gated_norm_plus_one: must be False, the gated norm multiplies "
                         "by w as stored")
    if spec.router_activation != "softmax":
        raise ValueError(f"spec router_activation: must be softmax, got {spec.router_activation!r}")
    if not spec.router_fp32:
        raise ValueError("spec router_fp32: must be True")
    if spec.router_bias:
        raise ValueError("spec router_bias: must be False, the Qwen4 router has no bias")
    if spec.router_scaling != 1.0:
        raise ValueError(f"spec router_scaling: must be 1.0, got {spec.router_scaling!r}")
    if not spec.router_norm_topk_prob:
        raise ValueError("spec router_norm_topk_prob: must be True")
    if spec.swiglu_limit_experts != 0.0 or spec.swiglu_limit_shared != 0.0:
        raise ValueError("spec swiglu_limit_experts and swiglu_limit_shared: must both be 0.0, "
                         "Qwen4 clamps nothing")
    if spec.final_norm:
        raise ValueError("spec final_norm: must be False, the mixer feeds lm_head directly")
    if not spec.attn_gate:
        raise ValueError("spec attn_gate: must be True, the attention gate half is required")
    if spec.gdn_output_gate != "sigmoid":
        raise ValueError(f"spec gdn_output_gate: must be sigmoid, got {spec.gdn_output_gate!r}")
    if spec.hidden_act != "silu":
        raise ValueError(f"spec hidden_act: must be silu, got {spec.hidden_act!r}")
    if not 1 <= spec.top_k <= spec.num_experts:
        raise ValueError(f"spec top_k: must be inside [1, num_experts={spec.num_experts}], "
                         f"got {spec.top_k}")
    if spec.ple_embed_dim != spec.ngram_heads * spec.ngram_row_values:
        raise ValueError(f"spec ple_embed_dim: must be ngram_heads * ngram_row_values = "
                         f"{spec.ngram_heads * spec.ngram_row_values}, got {spec.ple_embed_dim}")
    if spec.ple_layer not in spec.gdn_layers:
        raise ValueError(f"spec ple_layer: must sit on a linear-attention layer inside "
                         f"gdn_layers {spec.gdn_layers}, got {spec.ple_layer}")
    if spec.rotary_dim > min(spec.head_dim, spec.indexer_head_dim):
        raise ValueError(f"spec rotary_dim: must be <= min(head_dim, indexer_head_dim) = "
                         f"{min(spec.head_dim, spec.indexer_head_dim)}, got {spec.rotary_dim}")
    if spec.indexer_kv_heads != 1:
        raise ValueError(f"spec indexer_kv_heads: must be 1, got {spec.indexer_kv_heads}")
    if spec.indexer_budget % spec.indexer_ratio:
        raise ValueError(f"spec indexer_budget: must be divisible by indexer_ratio "
                         f"{spec.indexer_ratio}, got {spec.indexer_budget}")
    if set(spec.gdn_layers) | set(spec.attn_layers) != set(range(spec.num_layers)) \
            or set(spec.gdn_layers) & set(spec.attn_layers):
        raise ValueError("spec gdn_layers and attn_layers: must partition range(num_layers)")
    if spec.gdn_value_heads % spec.gdn_key_heads:
        raise ValueError(f"spec gdn_value_heads: must be a multiple of gdn_key_heads "
                         f"{spec.gdn_key_heads}, got {spec.gdn_value_heads}")
    if spec.num_attention_heads % spec.num_key_value_heads:
        raise ValueError(f"spec num_attention_heads: must be a multiple of num_key_value_heads "
                         f"{spec.num_key_value_heads}, got {spec.num_attention_heads}")
    if spec.hc_norm_group_size != spec.hidden_size:
        raise ValueError(f"spec hc_norm_group_size: must equal hidden_size "
                         f"{spec.hidden_size}, got {spec.hc_norm_group_size}")


@dataclass
class Trace:
    """One captured forward: ids, the output hidden of every layer [T, hc * H], the mixer
    output [T, H], the logits [T, V] and the router ids per layer int64 [T, top_k] sorted
    ascending."""
    ids: list
    hidden: list
    mixer: np.ndarray
    logits: np.ndarray
    router: list


class Qwen4RefEngine:
    """Block-wise fp64 reference over explicit state: conv states, GDN states, K/V caches,
    indexer raw and pooled keys, the PLE n-gram context and the PLE conv state."""

    def __init__(self, weights: Qwen4RefWeights, *, window=None):
        self.weights = weights
        self.spec = weights.spec
        check_spec(self.spec)
        self.window = int(window) if window is not None else self.spec.serving_window
        self._hasher = None
        self.reset()

    def reset(self) -> None:
        spec = self.spec
        self.pos = 0
        self._ple_ctx = [spec.ngram_eos] * (spec.ngram_size - 1)
        self._ple_conv = np.zeros(((spec.ple_conv_kernel - 1) * spec.ngram_size,
                                   spec.hc_count * spec.hidden_size))
        self._gdn_conv = {l: np.zeros((spec.conv_kernel - 1,
                                       2 * spec.gdn_key_heads * spec.gdn_key_dim
                                       + spec.gdn_value_heads * spec.gdn_value_dim))
                          for l in spec.gdn_layers}
        self._gdn_state = {l: np.zeros((spec.gdn_value_heads, spec.gdn_key_dim,
                                        spec.gdn_value_dim))
                           for l in spec.gdn_layers}
        shape_kv = (spec.num_key_value_heads, 0, spec.head_dim)
        self._kv = {l: [np.zeros(shape_kv), np.zeros(shape_kv)] for l in spec.attn_layers}
        self._idx_raw = {l: np.zeros((0, spec.indexer_head_dim)) for l in spec.attn_layers}
        self._idx_pooled = {l: np.zeros((0, spec.indexer_head_dim)) for l in spec.attn_layers}
        buffers = self.weights.hash_buffers()
        self._hasher = NgramHasher.from_buffers(buffers["layer_multipliers"],
                                                buffers["ngram_heads_vocab_sizes"],
                                                buffers["ngram_heads_offsets"], spec.ngram_eos)

    # --- weight lookups ---------------------------------------------------------
    def _hc_block(self, layer, side):
        w = self.weights
        return (w.norm(w.name(layer, f"{side}.hc_norm.weight")),
                w.affine(w.name(layer, f"{side}.input_mix_weight_down.weight")),
                w.affine(w.name(layer, f"{side}.input_mix_weight_up.weight")),
                w.raw(w.name(layer, f"{side}.block_inject_weight.weight")))

    # --- PLE --------------------------------------------------------------------
    def _ple_output(self, layer, hidden, ids):
        spec, w = self.spec, self.weights
        t = len(ids)
        ng_ids = self._hasher.ids(self._ple_ctx, ids)
        rows = w.ngram_rows(ng_ids.reshape(-1))
        embed = rows.reshape(t, spec.ngram_heads * spec.ngram_row_values)
        key = w.matvec(w.name(layer, "ple.key_proj.weight"), embed)
        value = w.matvec(w.name(layer, "ple.value_proj.weight"), embed)
        width = spec.hidden_size
        key_normed = ops.rms_norm(key, w.norm(w.name(layer, "ple.norm_key.weight")),
                                  spec.rms_norm_eps, group=width).reshape(t, spec.hc_count, width)
        query_normed = ops.rms_norm(hidden, w.norm(w.name(layer, "ple.norm_query.weight")),
                                    spec.rms_norm_eps, group=width).reshape(t, spec.hc_count, width)
        gate = ops.ple_gate(key_normed, query_normed)
        gated = (ops.sigmoid(gate) * value[:, None, :]).reshape(t, spec.hc_count * width)
        gated_normed = ops.rms_norm(gated, w.norm(w.name(layer, "ple.norm_conv.weight")),
                                    spec.rms_norm_eps, group=width)
        taps = w.raw(w.name(layer, "ple.conv1d.weight"))[:, 0, :]
        conv_out, self._ple_conv = ops.causal_conv(gated_normed, self._ple_conv, taps,
                                                   spec.ngram_size)
        return gated + ops.silu(conv_out)

    # --- GDN --------------------------------------------------------------------
    def _gdn_layer(self, layer, x):
        spec, w = self.spec, self.weights
        t = x.shape[0]
        kd = spec.gdn_key_heads * spec.gdn_key_dim
        vd = spec.gdn_value_heads * spec.gdn_value_dim
        qkv = w.matvec(w.name(layer, "linear_attn.in_proj_qkv.weight"), x)
        taps = w.raw(w.name(layer, "linear_attn.conv1d.weight"))[:, 0, :]
        conv_out, self._gdn_conv[layer] = ops.causal_conv(qkv, self._gdn_conv[layer], taps, 1)
        conv_out = ops.silu(conv_out)
        query = conv_out[:, :kd].reshape(t, spec.gdn_key_heads, spec.gdn_key_dim)
        key = conv_out[:, kd:2 * kd].reshape(t, spec.gdn_key_heads, spec.gdn_key_dim)
        value = conv_out[:, 2 * kd:].reshape(t, spec.gdn_value_heads, spec.gdn_value_dim)
        z = w.matvec(w.name(layer, "linear_attn.in_proj_z.weight"), x)
        beta = ops.sigmoid(x @ w.raw(w.name(layer, "linear_attn.in_proj_b.weight")).T)
        g = ops.gdn_decay(x @ w.raw(w.name(layer, "linear_attn.in_proj_a.weight")).T,
                          w.raw(w.name(layer, "linear_attn.A_log")),
                          w.raw(w.name(layer, "linear_attn.dt_bias")))
        q2, k2 = ops.gdn_qk(query, key, spec.gdn_value_heads)
        out, self._gdn_state[layer] = ops.gdn_recurrent(self._gdn_state[layer], q2, k2, value,
                                                        g, beta)
        gated = ops.rms_norm_gated(out, w.raw(w.name(layer, "linear_attn.norm.weight")),
                                   z.reshape(t, spec.gdn_value_heads, spec.gdn_value_dim),
                                   spec.rms_norm_eps)
        return w.matvec(w.name(layer, "linear_attn.out_proj.weight"),
                        gated.reshape(t, vd))

    # --- sparse attention -------------------------------------------------------
    def _attn_layer(self, layer, x):
        spec, w = self.spec, self.weights
        t = x.shape[0]
        hq, hkv, dh = spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim
        hi, di = spec.indexer_heads, spec.indexer_head_dim
        qg = w.matvec(w.name(layer, "self_attn.q_proj.weight"), x).reshape(t, hq, 2 * dh)
        query = ops.rms_norm(qg[..., :dh], w.norm(w.name(layer, "self_attn.q_norm.weight")),
                             spec.rms_norm_eps, group=dh)
        gate = qg[..., dh:]
        keys = ops.rms_norm(w.matvec(w.name(layer, "self_attn.k_proj.weight"), x)
                            .reshape(t, hkv, dh),
                            w.norm(w.name(layer, "self_attn.k_norm.weight")),
                            spec.rms_norm_eps, group=dh)
        values = w.matvec(w.name(layer, "self_attn.v_proj.weight"), x).reshape(t, hkv, dh)
        cos, sin = ops.rope_tables(np.arange(self.pos, self.pos + t), spec.rotary_dim,
                                   spec.rope_theta)
        query = ops.rope(query, cos, sin)
        keys = ops.rope(keys, cos, sin)
        k_cache, v_cache = self._kv[layer]
        self._kv[layer] = [
            np.concatenate([k_cache, np.swapaxes(keys, 0, 1)], axis=1),
            np.concatenate([v_cache, np.swapaxes(values, 0, 1)], axis=1)]
        k_cache, v_cache = self._kv[layer]
        qk = x @ w.raw(w.name(layer, "self_attn.indexer.index_qk_proj.weight")).T
        q_idx = ops.rms_norm(qk[:, :hi * di].reshape(t, hi, di),
                             w.norm(w.name(layer, "self_attn.indexer.q_layernorm.weight")),
                             spec.rms_norm_eps, group=di)
        q_idx = ops.rope(q_idx, cos, sin)
        k_idx = qk[:, hi * di:].reshape(t, di)
        self._idx_raw[layer] = np.concatenate([self._idx_raw[layer], k_idx], axis=0)
        complete = (self.pos + t) // spec.indexer_ratio
        if complete > self._idx_pooled[layer].shape[0]:
            starts = np.arange(self._idx_pooled[layer].shape[0], complete) * spec.indexer_ratio
            cos_g, sin_g = ops.rope_tables(starts, spec.rotary_dim, spec.rope_theta)
            k_norm = w.norm(w.name(layer, "self_attn.indexer.k_layernorm.weight"))
            pooled = [ops.compress_group_key(self._idx_raw[layer][s:s + spec.indexer_ratio],
                                             k_norm, spec.rms_norm_eps, cos_g[i], sin_g[i])
                      for i, s in enumerate(starts)]
            self._idx_pooled[layer] = np.concatenate([self._idx_pooled[layer],
                                                      np.stack(pooled)], axis=0)
        pooled = self._idx_pooled[layer]
        attn = np.empty((t, hq, dh))
        scale = dh ** -0.5
        for i in range(t):
            p = self.pos + i
            scores = ops.indexer_scores(q_idx[i], pooled)
            tokens = ops.select_tokens(p, scores, spec.indexer_ratio, spec.indexer_budget)
            attn[i] = ops.sparse_attention(query[i], k_cache, v_cache, tokens, scale)
        out_flat = attn.reshape(t, hq * dh) * ops.sigmoid(gate.reshape(t, hq * dh))
        return w.matvec(w.name(layer, "self_attn.o_proj.weight"), out_flat)

    # --- MoE --------------------------------------------------------------------
    def _mlp_layer(self, layer, x):
        spec, w = self.spec, self.weights
        t, h = x.shape
        router = w.raw(w.name(layer, "mlp.gate.weight"))
        shared_gate_w = w.affine(w.name(layer, "mlp.shared_expert.gate_proj.weight"))
        shared_up_w = w.affine(w.name(layer, "mlp.shared_expert.up_proj.weight"))
        shared_down_w = w.affine(w.name(layer, "mlp.shared_expert.down_proj.weight"))
        shared_write = w.raw(w.name(layer, "mlp.shared_expert_gate.weight"))
        router_ids = np.zeros((t, spec.top_k), dtype=np.int64)
        out = np.zeros((t, h))
        for i in range(t):
            ids_k, weights_k = ops.router_topk(router @ x[i], spec.top_k)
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

    # --- the forward ------------------------------------------------------------
    def forward(self, ids, *, capture: bool = False):
        spec = self.spec
        ids = [int(t) for t in ids]
        for token in ids:
            if not 0 <= token < spec.vocab_size:
                raise ValueError(f"token {token} outside [0, {spec.vocab_size})")
        if self.pos + len(ids) > self.window:
            raise ValueError(f"forward of {len(ids)} ids at pos {self.pos} exceeds the "
                             f"window {self.window}")
        w = self.weights
        eps = spec.rms_norm_eps
        hidden = np.tile(w.embedding(ids), (1, spec.hc_count))
        trace_hidden, trace_router = [], []
        for layer in range(spec.num_layers):
            if layer == spec.ple_layer:
                hidden = hidden + self._ple_output(layer, hidden, ids)
            norm, down, up, inject = self._hc_block(layer, "attn_hyper_connection")
            mixed, normed = ops.hc_mix(hidden, norm, down, up, spec.hc_count, eps)
            inject_w = ops.hc_inject_weights(normed, inject, spec.hc_count)
            if layer in spec.gdn_layers:
                out = self._gdn_layer(layer, mixed)
            else:
                out = self._attn_layer(layer, mixed)
            hidden = ops.hc_inject(hidden, out, inject_w)
            norm, down, up, inject = self._hc_block(layer, "mlp_hyper_connection")
            mixed_m, normed_m = ops.hc_mix(hidden, norm, down, up, spec.hc_count, eps)
            mlp_out, router_ids = self._mlp_layer(layer, mixed_m)
            inject_m = ops.hc_inject_weights(normed_m, inject, spec.hc_count)
            hidden = ops.hc_inject(hidden, mlp_out, inject_m)
            trace_hidden.append(hidden.copy())
            trace_router.append(router_ids)
        norm = w.norm(w.name(None, "hyper_connection_mixer.hc_norm.weight"))
        down = w.affine(w.name(None, "hyper_connection_mixer.input_mix_weight_down.weight"))
        up = w.affine(w.name(None, "hyper_connection_mixer.input_mix_weight_up.weight"))
        mixer, _ = ops.hc_mix(hidden, norm, down, up, spec.hc_count, eps)
        logits = w.matvec("lm_head.weight", mixer)
        self.pos += len(ids)
        ctx = list(self._ple_ctx)
        for token in ids:
            ctx = ctx[1:] + [token]
        self._ple_ctx = ctx
        if capture:
            return logits, Trace(ids=list(ids), hidden=trace_hidden, mixer=mixer.copy(),
                                 logits=logits.copy(), router=trace_router)
        return logits

    def prefill(self, ids, *, capture: bool = False):
        """`reset()` then `forward`: the first block of a sequence."""
        self.reset()
        return self.forward(ids, capture=capture)

    # --- decoding ---------------------------------------------------------------
    def decode_step(self, token: int) -> np.ndarray:
        """One token: logits [V] of the next position."""
        return self.forward([int(token)])[0]

    def generate(self, prompt_ids, max_new: int, *, stop_ids=None) -> tuple:
        """Greedy decoding (argmax, ties to the lower id): prefill the prompt, take its last
        logits, then decode step by step until `max_new` tokens exist or a token of
        `stop_ids` (default `spec.eos_ids`) was appended. Returns (tokens, info) with
        info = {"prompt_tokens", "new_tokens", "stopped_on"} and no timing (performance is
        out of scope)."""
        if max_new < 1:
            raise ValueError(f"generate: max_new must be >= 1, got {max_new!r}")
        stop = set(self.spec.eos_ids) if stop_ids is None else set(int(s) for s in stop_ids)
        logits = self.prefill([int(t) for t in prompt_ids])
        tokens = [int(np.argmax(logits[-1]))]
        stopped_on = tokens[0] if tokens[0] in stop else None
        while len(tokens) < max_new and stopped_on is None:
            logits = self.decode_step(tokens[-1])
            token = int(np.argmax(logits[-1]))
            tokens.append(token)
            if token in stop:
                stopped_on = token
        info = {"prompt_tokens": len(prompt_ids), "new_tokens": len(tokens),
                "stopped_on": stopped_on}
        return tokens, info

    # --- the artifact entry point -------------------------------------------------
    @classmethod
    def open(cls, directory, spec=QWEN4, *, chunk_bytes=qwen4_artifact.CHUNK_BYTES,
             allow_buffered: bool = False, verify_hashes: bool = True,
             cache_residents: bool = False, expert_cache_records: int = 8,
             window=None) -> "Qwen4RefEngine":
        """`Qwen4RefWeights.open`, `check_spec`, then the engine; the weights are closed if
        the spec check raises, and the loader's own refusals reach the caller unchanged."""
        weights = Qwen4RefWeights.open(directory, spec, chunk_bytes=chunk_bytes,
                                       allow_buffered=allow_buffered,
                                       verify_hashes=verify_hashes,
                                       cache_residents=cache_residents,
                                       expert_cache_records=expert_cache_records)
        try:
            return cls(weights, window=window)
        except BaseException:
            weights.close()
            raise

    def close(self) -> None:
        weights = getattr(self, "weights", None)
        if weights is not None:
            weights.close()
            self.weights = None

    def __enter__(self) -> "Qwen4RefEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

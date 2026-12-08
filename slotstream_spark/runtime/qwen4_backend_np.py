"""The two numpy backends of the Qwen4 serving loop: `Ref64Backend` and `TwinBackend`.

Both implement the 29 ops of `qwen4_runtime.BACKEND_OPS` with the contract shapes. No torch.

`Ref64Backend` composes the point 3 fp64 formulas (`qwen4_ref_ops`) over `Qwen4RefWeights`.
`TwinBackend` runs the point 5 numpy twins wherever one exists and the fp64 ops on bf16-exact
inputs elsewhere, rounding every output to bf16, so it follows the GPU numerics.

No formula lives here. The only arithmetic is `_dense` (the raw-weight projection, F.linear),
`_gated` (the sigmoid gate of modeling 743, 983 and 1486) and integer index and shape sites.
"""
import numpy as np

from slotstream_spark.kernels import layout, tuning
from slotstream_spark.kernels import qwen4_twin as twin
from slotstream_spark.kernels import qwen4_twin_ops as tops
from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from slotstream_spark.runtime import qwen4_runtime

Q7_MESSAGE = qwen4_runtime.Q7_MESSAGE


def _dense(x, w):
    """F.linear on a raw bf16 weight: `x @ w.T`."""
    return x @ w.T


def _gated(gate, value):
    """`sigmoid(gate) * value`."""
    return ops.sigmoid(gate) * value


def _identity(x):
    return x


class NumpyQSACache:
    """The QSA state of one attention layer, fp64: K and V `[Hkv, S, D]`, the raw indexer
    keys `[S, Di]` and the pooled indexer keys `[G, Di]`."""

    def __init__(self, spec, geo):
        self.spec = spec
        self.geo = geo
        self.reset()

    def reset(self) -> None:
        geo = self.geo
        self.k = np.zeros((geo.kv_heads, 0, geo.head_dim))
        self.v = np.zeros((geo.kv_heads, 0, geo.head_dim))
        self.raw = np.zeros((0, geo.index_dim))
        self.pooled = np.zeros((0, geo.index_dim))
        self.start = 0
        self.count = 0

    def store(self, qkv, iq, ik, pos, norms, act):
        """Parse qkv in the vendored layout (per head [q, gate], then k, then v), normalize
        and rotate, append, and pool the completed groups (qwen4_ref_engine `_attn_layer`)."""
        spec, geo = self.spec, self.geo
        t = qkv.shape[0]
        dh = geo.head_dim
        eps = spec.rms_norm_eps
        qg = qkv[:, :geo.q_width].reshape(t, geo.heads, -1)
        key_end = geo.q_width + geo.kv_width
        keys = qkv[:, geo.q_width:key_end].reshape(t, geo.kv_heads, dh)
        values = qkv[:, key_end:].reshape(t, geo.kv_heads, dh)
        query = ops.rms_norm(qg[..., :dh], norms["q"], eps, group=dh)
        gate = qg[..., dh:]
        keys = ops.rms_norm(keys, norms["k"], eps, group=dh)
        cos, sin = ops.rope_tables(np.arange(pos, pos + t), spec.rotary_dim, spec.rope_theta)
        query = ops.rope(query, cos, sin)
        keys = ops.rope(keys, cos, sin)
        self.k = np.concatenate([self.k, np.swapaxes(act(keys), 0, 1)], axis=1)
        self.v = np.concatenate([self.v, np.swapaxes(act(values), 0, 1)], axis=1)
        q_idx = ops.rms_norm(iq.reshape(t, geo.index_heads, geo.index_dim), norms["iq"], eps,
                             group=geo.index_dim)
        q_idx = ops.rope(q_idx, cos, sin)
        self.raw = np.concatenate([self.raw, act(ik.reshape(t, geo.index_dim))], axis=0)
        complete = len(range(spec.indexer_ratio, pos + t + 1, spec.indexer_ratio))
        have = self.pooled.shape[0]
        if complete > have:
            starts = np.arange(have, complete) * spec.indexer_ratio
            cos_g, sin_g = ops.rope_tables(starts, spec.rotary_dim, spec.rope_theta)
            pooled = [ops.compress_group_key(self.raw[s:s + spec.indexer_ratio], norms["ik"],
                                             eps, cos_g[i], sin_g[i])
                      for i, s in enumerate(starts)]
            self.pooled = np.concatenate([self.pooled, act(np.stack(pooled))], axis=0)
        self.start = pos
        self.count = t
        return act(q_idx), act(query), act(gate)

    def select(self, p, q_idx_row):
        """The selected token positions of the query at position `p`."""
        scores = ops.indexer_scores(q_idx_row, self.pooled)
        return ops.select_tokens(p, scores, self.spec.indexer_ratio, self.spec.indexer_budget)


class _State:
    """The mutable state of one sequence: conv, GDN and QSA caches."""

    def __init__(self, spec, geo):
        self.gdn_conv = {l: np.zeros((geo.gdn_conv_len, geo.qkv_width)) for l in spec.gdn_layers}
        self.gdn_state = {l: np.zeros((geo.gdn_value_heads, geo.gdn_key_dim, geo.gdn_value_dim))
                          for l in spec.gdn_layers}
        self.ple_conv = np.zeros((geo.ple_conv_len, geo.hc_width))
        self.qsa = {l: NumpyQSACache(spec, geo) for l in spec.attn_layers}

    def conv_state(self, key, layer):
        return self.ple_conv if key == "ple" else self.gdn_conv[layer]

    def set_conv_state(self, key, layer, value):
        if key == "ple":
            self.ple_conv[...] = value
        else:
            self.gdn_conv[layer][...] = value


class Ref64Backend:
    """fp64 composition of the point 3 formulas; `act` is the identity."""

    def __init__(self, cache_residents: bool = True):
        self.cache_residents = cache_residents
        self.weights = None
        self.spec = None
        self.geo = None
        self._kinds = None
        self._raw = {}
        self._route_ids = None

    # --- activation dtype -----------------------------------------------------------
    def act(self, x):
        return x

    # --- load and state ---------------------------------------------------------------
    def load(self, loader, spec, *, window, guard=None, ledger=None):
        if guard is not None:
            guard.preflight()
        self.spec = spec
        self.geo = qwen4_runtime.Geometry.from_spec(spec)
        self.window = window
        self.loader = loader
        self.weights = Qwen4RefWeights(loader, cache_residents=self.cache_residents)
        self._kinds = {name: kind for name, (kind, _) in qwen4_artifact.resident_layout(spec).items()}
        if guard is not None:
            guard.checkpoint("residents")
        if ledger is not None:
            ledger.add_load(0, 0)

    def new_state(self):
        return _State(self.spec, self.geo)

    def reset_state(self, st):
        for arr in st.gdn_conv.values():
            arr[...] = 0
        for arr in st.gdn_state.values():
            arr[...] = 0
        st.ple_conv[...] = 0
        for cache in st.qsa.values():
            cache.reset()

    def pool_alloc(self, records, words):
        return np.zeros((records, words), dtype=np.int32)

    def pool_write(self, buffer, slot, words):
        buffer[slot, :] = words

    # --- elementwise and projections ----------------------------------------------------
    def embed(self, ids):
        return self.weights.embedding(ids)

    def streams(self, x):
        return np.tile(x, (1, self.geo.hc))

    def add(self, a, b):
        return self.act(a + b)

    def cat(self, parts, axis):
        return np.concatenate(parts, axis=axis)

    def _name(self, layer, suffix):
        return qwen4_runtime.resident_name(layer, suffix)

    def _raw_values(self, name):
        if name not in self._raw:
            values = self.weights.raw(name)
            if not self.cache_residents:
                return values
            self._raw[name] = values
        return self._raw[name]

    def linear(self, x, layer, suffix, *, prefill):
        name = self._name(layer, suffix)
        if self._kinds[name] == "affine":
            return self.weights.matvec(name, x)
        return _dense(x, self._raw_values(name))

    def logits(self, x, *, prefill):
        return self.weights.matvec("lm_head.weight", x)

    def rms_norm(self, x, layer, suffix, *, group):
        w = self.weights.norm(self._name(layer, suffix))
        return ops.rms_norm(x, w, self.spec.rms_norm_eps, group=group)

    def rms_norm_gated(self, x, layer, suffix, gate):
        w = self._raw_values(self._name(layer, suffix))
        out = ops.rms_norm_gated(x, w, gate.reshape(x.shape), self.spec.rms_norm_eps)
        return out.reshape(x.shape[0], -1)

    # --- hyper-connections and PLE -----------------------------------------------------------
    def hc_mix(self, hyp, layer, prefix, *, inject):
        w = self.weights
        norm = w.norm(self._name(layer, f"{prefix}.hc_norm.weight"))
        down = w.affine(self._name(layer, f"{prefix}.input_mix_weight_down.weight"))
        up = w.affine(self._name(layer, f"{prefix}.input_mix_weight_up.weight"))
        mixed, normed = ops.hc_mix(hyp, norm, down, up, self.geo.hc, self.spec.rms_norm_eps)
        if not inject:
            return self.act(mixed), None
        write = self._raw_values(self._name(layer, f"{prefix}.block_inject_weight.weight"))
        return self.act(mixed), self.act(ops.hc_inject_weights(normed, write, self.geo.hc))

    def hc_residual(self, hyp, out, inj):
        return self.act(ops.hc_inject(hyp, out, inj))

    def ple_rows(self, ngram_ids):
        ids = np.asarray(ngram_ids)
        rows = self.weights.ngram_rows(ids.reshape(-1))
        return self.act(rows.reshape(ids.shape[0], -1))

    def ple_gated(self, key_normed, query_normed, value):
        geo = self.geo
        t = value.shape[0]
        gate = ops.ple_gate(key_normed.reshape(t, geo.hc, geo.hidden),
                            query_normed.reshape(t, geo.hc, geo.hidden))
        return self.act(_gated(gate, value[:, None, :]).reshape(t, -1))

    # --- GDN -------------------------------------------------------------------------------------
    def causal_conv_silu(self, x, st, key, layer, suffix, *, dilation):
        taps = self._raw_values(self._name(layer, suffix))[:, 0, :]
        y, new = ops.causal_conv(x, st.conv_state(key, layer), taps, dilation)
        st.set_conv_state(key, layer, new)
        return self.act(ops.silu(y))

    def gdn_gates(self, b, a, layer):
        a_log = self._raw_values(self._name(layer, "linear_attn.A_log"))
        dt_bias = self._raw_values(self._name(layer, "linear_attn.dt_bias"))
        return ops.sigmoid(b), ops.gdn_decay(a, a_log, dt_bias)

    def gdn(self, q, k, v, g, beta, st, layer, *, decode):
        geo = self.geo
        t = q.shape[0]
        query = q.reshape(t, geo.gdn_key_heads, geo.gdn_key_dim)
        key = k.reshape(t, geo.gdn_key_heads, geo.gdn_key_dim)
        value = v.reshape(t, geo.gdn_value_heads, geo.gdn_value_dim)
        q2, k2 = ops.gdn_qk(query, key, geo.gdn_value_heads)
        out, new = ops.gdn_recurrent(st.gdn_state[layer], q2, k2, value, g, beta)
        st.gdn_state[layer][...] = new
        return self.act(out)

    # --- attention ----------------------------------------------------------------------------------
    def _qsa_norms(self, layer):
        w = self.weights
        return {"q": w.norm(self._name(layer, "self_attn.q_norm.weight")),
                "k": w.norm(self._name(layer, "self_attn.k_norm.weight")),
                "iq": w.norm(self._name(layer, "self_attn.indexer.q_layernorm.weight")),
                "ik": w.norm(self._name(layer, "self_attn.indexer.k_layernorm.weight"))}

    def qsa_store(self, st, layer, qkv, iq, ik, pos):
        return st.qsa[layer].store(qkv, iq, ik, pos, self._qsa_norms(layer), self.act)

    def qsa_attend(self, st, layer, q_idx, q, gate, *, decode, block_m):
        cache = st.qsa[layer]
        t = cache.count
        attn = np.empty((t, self.geo.heads, self.geo.head_dim))
        for i in range(t):
            tokens = cache.select(cache.start + i, q_idx[i])
            attn[i] = ops.sparse_attention(q[i], cache.k, cache.v, tokens, self.geo.qsa_scale)
        return self.act(_gated(gate.reshape(t, -1), attn.reshape(t, -1)))

    def resolve_block_m(self, block_m):
        if block_m is None:
            raise RuntimeError(Q7_MESSAGE)
        return layout.qsa_block_m(self.geo.gqa_group, block_m)

    # --- MoE and outputs ---------------------------------------------------------------------------------
    def route(self, logits):
        rows = [ops.router_topk(row, self.geo.top_k) for row in logits]
        ids = np.stack([r[0] for r in rows])
        weights = np.stack([r[1] for r in rows])
        self._route_ids = ids
        return ids, weights

    def ids_to_host(self, ids):
        return np.asarray(ids, dtype=np.int64)

    def routed(self, x, slots_host, weights, buffer, start, end, *, decode):
        spec = self.spec
        decoded = {}
        out = np.zeros((end - start, x.shape[1]))
        for i in range(end - start):
            slots = slots_host[i]
            ids = self._route_ids[start + i]
            outputs = {}
            for slot, expert in zip(slots, ids):
                slot = int(slot)
                if slot not in decoded:
                    parts = qwen4_artifact.decode_record(spec, buffer[slot])
                    decoded[slot] = {proj: ops.affine_values(q, s, b, spec.group_size)
                                     for proj, (q, s, b) in parts.items()}
                rec = decoded[slot]
                outputs[int(expert)] = ops.swiglu(x[start + i][None, :], rec["gate"], rec["up"],
                                                  rec["down"])[0]
            out[i] = ops.moe_combine(outputs, ids, weights[start + i])
        return out

    def shared_expert(self, x, layer, *, prefill):
        w = self.weights
        gate_w = w.affine(self._name(layer, "mlp.shared_expert.gate_proj.weight"))
        up_w = w.affine(self._name(layer, "mlp.shared_expert.up_proj.weight"))
        down_w = w.affine(self._name(layer, "mlp.shared_expert.down_proj.weight"))
        write = self._raw_values(self._name(layer, "mlp.shared_expert_gate.weight"))
        shared = ops.swiglu(x, gate_w, up_w, down_w)
        return _gated(_dense(x, write), shared)

    def argmax(self, row):
        return int(np.argmax(row))

    def to_host(self, x):
        return np.asarray(x, dtype=np.float64)


class TwinBackend(Ref64Backend):
    """The point 5 twins where they exist; bf16 rounding everywhere else."""

    def __init__(self):
        super().__init__(cache_residents=True)
        self._affine = {}
        self.table = None

    def act(self, x):
        return twin.bf16_to_f32(twin.to_bf16_bits(x))

    def load(self, loader, spec, *, window, guard=None, ledger=None):
        if tuning.device_key() != "gfx1151":
            raise ValueError(f"TwinBackend needs the gfx1151 tuning key, got {tuning.device_key()!r}")
        super().load(loader, spec, window=window, guard=guard, ledger=None)
        self.table = loader.load_ngram_table().view(np.int32)
        if guard is not None:
            guard.checkpoint("table")
        if ledger is not None:
            ledger.add_load(self.table.nbytes, qwen4_artifact.resident_data_bytes(spec))

    def new_state(self):
        return _State(self.spec, self.geo)

    # --- elementwise and projections ------------------------------------------------------------------------
    def embed(self, ids):
        return twin.bf16_to_f32(self.loader.embedding_rows(ids))

    def add(self, a, b):
        return self.act(np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32))

    def _affine_resident(self, name):
        if name not in self._affine:
            self._affine[name] = self.loader.resident_affine(name)
        return self._affine[name]

    def _gemv(self, x, name):
        x = np.asarray(x, dtype=np.float32)
        if self._kinds[name] == "affine":
            ra = self._affine_resident(name)
            cfg = tuning.config_for(ra.rows, ra.k, 8, ra.group_size)
            return twin.gemv8(x, ra.qwords, ra.qscales, ra.qbiases, group_size=ra.group_size,
                              block_k=cfg["block_k"], split_k=cfg["split_k"])
        w = self.loader.resident_bf16(name)
        n, k = w.shape
        cfg = tuning.config_for(n, k, 16, 0)
        return twin.gemv_dense(x, w, block_k=cfg["block_k"], split_k=cfg["split_k"])

    def linear(self, x, layer, suffix, *, prefill):
        return self.act(self._gemv(x, self._name(layer, suffix)))

    def logits(self, x, *, prefill):
        return self._gemv(x, "lm_head.weight")

    def rms_norm(self, x, layer, suffix, *, group):
        w = self.loader.resident_bf16(self._name(layer, suffix))
        return self.act(tops.rms_norm(twin.to_bf16_bits(x), w, self.spec.rms_norm_eps,
                                      group=group))

    def rms_norm_gated(self, x, layer, suffix, gate):
        w = self.loader.resident_bf16(self._name(layer, suffix))
        bits = tops.rms_norm_gated(twin.to_bf16_bits(x), w,
                                   twin.to_bf16_bits(gate.reshape(x.shape)),
                                   self.spec.rms_norm_eps)
        return twin.bf16_to_f32(bits).reshape(x.shape[0], -1)

    # --- PLE, GDN: fp64 on bf16 inputs, bf16 outputs --------------------------------------------------------------
    def ple_rows(self, ngram_ids):
        ids = np.asarray(ngram_ids, dtype=np.int64)
        rows = twin.ple_rows6(self.table, ids.reshape(-1), self.spec)
        return twin.bf16_to_f32(rows).reshape(ids.shape[0], -1)

    def gdn_gates(self, b, a, layer):
        beta, g = super().gdn_gates(b, a, layer)
        return beta.astype(np.float32), g.astype(np.float32)

    # --- attention -----------------------------------------------------------------------------------------------------------
    def qsa_attend(self, st, layer, q_idx, q, gate, *, decode, block_m):
        cache = st.qsa[layer]
        t = cache.count
        tokens = [cache.select(cache.start + i, q_idx[i]) for i in range(t)]
        k_bits = twin.to_bf16_bits(np.ascontiguousarray(np.swapaxes(cache.k, 0, 1)))
        v_bits = twin.to_bf16_bits(np.ascontiguousarray(np.swapaxes(cache.v, 0, 1)))
        bits = tops.qsa_tile(twin.to_bf16_bits(q), k_bits, v_bits, twin.to_bf16_bits(gate),
                             tokens, block_m=block_m, block_n=32)
        return twin.bf16_to_f32(bits).reshape(t, -1)

    # --- MoE and outputs --------------------------------------------------------------------------------------------------------
    def route(self, logits):
        ids, weights = tops.route(np.asarray(logits, dtype=np.float32), self.geo.top_k)
        self._route_ids = ids
        return ids, weights

    def routed(self, x, slots_host, weights, buffer, start, end, *, decode):
        spec = self.spec
        if decode:
            row = twin.moe6_decode(buffer, slots_host[0], weights[start], x[start], spec)
            return row[None, :]
        n = end - start
        row_token = np.repeat(np.arange(n), spec.top_k)
        out_rows = twin.fused_moe6(twin.to_bf16_bits(x[start:end]), row_token,
                                   np.asarray(weights[start:end], dtype=np.float32).reshape(-1),
                                   slots_host.reshape(-1), buffer, spec)
        return twin.combine_rank_order(out_rows, n, spec.top_k)

    def shared_expert(self, x, layer, *, prefill):
        return super().shared_expert(x, layer, prefill=prefill).astype(np.float32)

    def to_host(self, x):
        return np.asarray(x, dtype=np.float32)

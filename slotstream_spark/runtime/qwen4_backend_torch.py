"""The GPU backend of the Qwen4 serving loop: one `qwen4_ops` call per op, torch only.

It implements the 29 ops of `qwen4_runtime.BACKEND_OPS` with the contract shapes. Every
formula lives in `qwen4_ops`; this module uploads weights, owns the caches and states, and
adapts shapes. There is no arithmetic here beyond `+` and `-`: every derived size comes from
`qwen4_runtime.Geometry`. The QSA tile is read from `qwen4_ops.QSA_BLOCK_M` at call time, so
the Q7 decision commit activates it with no change here.

It never runs on the Mac. Its imports, attribute reads and upload helpers are pinned by the
static tests, and its behavior is exercised by the GPU battery inside the window.
"""
import gc

import numpy as np
import torch

from slotstream_spark.kernels import layout, qwen4_ops
from slotstream_spark.kernels.gemv_affine import AffineWeight, DenseWeight
from slotstream_spark.model.families import qwen4_artifact
from slotstream_spark.runtime import qwen4_runtime


# --- upload helpers: the only places that call torch.from_numpy ------------------------
def _bf16(arr, device):
    """Stored bf16 bits (uint16, possibly read-only) -> a bf16 device tensor, by bitcast of a
    writable copy. A numeric `.to(torch.bfloat16)` on host uint16 would corrupt every value."""
    host = np.array(arr, dtype=np.uint16, copy=True)
    return torch.from_numpy(host.view(np.int16)).view(torch.bfloat16).to(device)


def _i32(arr, device, *, copy=True):
    """A contiguous int32 device tensor; `copy=False` reuses a writable contiguous int32 array."""
    host = np.array(arr, dtype=np.int32, copy=True, order="C") if copy else arr
    return torch.from_numpy(host).to(device)


def _i64(arr, device):
    """A contiguous int64 device tensor."""
    host = np.array(arr, dtype=np.int64, copy=True, order="C")
    return torch.from_numpy(host).to(device)


class _TorchState:
    """The mutable state of one sequence, allocated once at load."""

    def __init__(self, spec, geo, device, window):
        self.qsa = {l: qwen4_ops.qsa_cache(spec, device, window) for l in spec.attn_layers}
        gdn_shape = (1, geo.gdn_value_heads, geo.gdn_key_dim, geo.gdn_value_dim)
        self.gdn_state = {l: torch.zeros(gdn_shape, dtype=torch.float32, device=device)
                          for l in spec.gdn_layers}
        self.gdn_conv = {l: torch.zeros((geo.gdn_conv_len, geo.qkv_width),
                                        dtype=torch.bfloat16, device=device)
                         for l in spec.gdn_layers}
        self.ple_conv = torch.zeros((geo.ple_conv_len, geo.hc_width), dtype=torch.bfloat16,
                                    device=device)

    def conv_state(self, key, layer):
        return self.ple_conv if key == "ple" else self.gdn_conv[layer]


class TorchBackend:
    """GPU activations are bf16; routed and shared expert outputs and logits stay fp32."""

    def __init__(self, device="cuda", *, weights_bf16=False):
        self.device = device
        # Diagnostic switch of the ablation tool: round the top-k routing weights through bf16
        # like the official path. False keeps the production call of `route` untouched.
        self.weights_bf16 = bool(weights_bf16)
        self.loader = None
        self.spec = None
        self.geo = None
        self.table = None
        self.w = {}
        self._state = None

    def act(self, x):
        return x

    # --- load and state -----------------------------------------------------------------
    def load(self, loader, spec, *, window, guard=None, ledger=None):
        self.loader = loader
        self.spec = spec
        self.geo = qwen4_runtime.Geometry.from_spec(spec)
        if guard is not None:
            guard.preflight()
        host = loader.load_ngram_table().view(np.int32)
        self.table = _i32(host, self.device, copy=False)
        del host
        gc.collect()
        if ledger is not None:
            ledger.add_load(qwen4_artifact.ngram_total_bytes(spec),
                            qwen4_artifact.resident_data_bytes(spec))
        if guard is not None:
            guard.checkpoint("table")
        for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
            if kind == "ngram_buffers" or name == qwen4_artifact.EMBED_NAME:
                continue
            if kind == "affine":
                ra = loader.resident_affine(name)
                self.w[name] = AffineWeight(
                    q=_i32(ra.qwords, self.device), s=_bf16(ra.qscales, self.device),
                    b=_bf16(ra.qbiases, self.device), bits=ra.bits, gs=ra.group_size,
                    n=ra.rows, k=ra.k)
                continue
            tensor = _bf16(loader.resident_bf16(name), self.device)
            if len(shape) == 3:
                tensor = tensor.reshape(shape[0], shape[2])
            self.w[name] = DenseWeight(tensor) if len(shape) == 2 else tensor
        if guard is not None:
            guard.checkpoint("residents")
        self._state = _TorchState(spec, self.geo, self.device, window)
        if guard is not None:
            guard.checkpoint("caches")

    def new_state(self):
        return self._state

    def reset_state(self, st):
        """Clear every cache in place: the vendored `QSACache` has no `reset()`, and nothing is
        allocated after load."""
        for cache in st.qsa.values():
            cache.main_kv.zero_()
            cache.ring.zero_()
            cache.comp.zero_()
            cache.pos = 0
            cache.last = None
        for tensor in st.gdn_state.values():
            tensor.zero_()
        for tensor in st.gdn_conv.values():
            tensor.zero_()
        st.ple_conv.zero_()

    def pool_alloc(self, records, words):
        return torch.zeros((records, words), dtype=torch.int32, device=self.device)

    def pool_write(self, buffer, slot, words):
        buffer[slot].copy_(_i32(words, self.device))

    # --- elementwise and projections -----------------------------------------------------------
    def _name(self, layer, suffix):
        return qwen4_runtime.resident_name(layer, suffix)

    def embed(self, ids):
        return _bf16(self.loader.embedding_rows(ids), self.device)

    def streams(self, x):
        return x.repeat(1, self.geo.hc)

    def add(self, a, b):
        return (a.float() + b.float()).to(torch.bfloat16)

    def cat(self, parts, axis):
        return torch.cat(parts, dim=axis)

    def linear(self, x, layer, suffix, *, prefill):
        weight = self.w[self._name(layer, suffix)]
        return qwen4_ops.linear(x, weight, prefill=prefill).to(torch.bfloat16)

    def logits(self, x, *, prefill):
        return qwen4_ops.linear(x, self.w["lm_head.weight"], prefill=prefill)

    def rms_norm(self, x, layer, suffix, *, group):
        return qwen4_ops.rms_norm(x, self.w[self._name(layer, suffix)], self.spec.rms_norm_eps,
                                  group=group)

    def rms_norm_gated(self, x, layer, suffix, gate):
        out = qwen4_ops.rms_norm_gated(x, self.w[self._name(layer, suffix)],
                                       gate.reshape(x.shape), self.spec.rms_norm_eps)
        return out.reshape(x.shape[0], -1)

    # --- hyper-connections and PLE ---------------------------------------------------------------
    def hc_mix(self, hyp, layer, prefix, *, inject):
        norm = self.w[self._name(layer, f"{prefix}.hc_norm.weight")]
        down = self.w[self._name(layer, f"{prefix}.input_mix_weight_down.weight")]
        up = self.w[self._name(layer, f"{prefix}.input_mix_weight_up.weight")]
        write = self.w[self._name(layer, f"{prefix}.block_inject_weight.weight")] if inject else None
        mixed, inj, _ = qwen4_ops.hc_mix(hyp, norm, down, up, write, spec=self.spec)
        return mixed, inj

    def hc_residual(self, hyp, out, inj):
        return qwen4_ops.hc_residual(hyp, out, inj, self.spec.hc_count)

    def ple_rows(self, ngram_ids):
        return qwen4_ops.ple_embedding(self.table, _i64(ngram_ids, self.device), self.spec)

    def ple_gated(self, key_normed, query_normed, value):
        return qwen4_ops.ple_gated(key_normed, query_normed, value, spec=self.spec)

    # --- GDN ----------------------------------------------------------------------------------------
    def causal_conv_silu(self, x, st, key, layer, suffix, *, dilation):
        state = st.conv_state(key, layer)
        y, new = qwen4_ops.causal_conv_silu(x, state, self.w[self._name(layer, suffix)],
                                            dilation)
        state.copy_(new)
        return y

    def gdn_gates(self, b, a, layer):
        return qwen4_ops.gdn_gates(b, a, self.w[self._name(layer, "linear_attn.A_log")],
                                   self.w[self._name(layer, "linear_attn.dt_bias")])

    def gdn(self, q, k, v, g, beta, st, layer, *, decode):
        geo = self.geo
        t = q.shape[0]
        query = q.reshape(1, t, geo.gdn_key_heads, geo.gdn_key_dim).contiguous()
        key = k.reshape(1, t, geo.gdn_key_heads, geo.gdn_key_dim).contiguous()
        value = v.reshape(1, t, geo.gdn_value_heads, geo.gdn_value_dim).contiguous()
        state = st.gdn_state[layer]
        gate = g.reshape(1, t, geo.gdn_value_heads).contiguous()
        rate = beta.reshape(1, t, geo.gdn_value_heads).contiguous()
        run = qwen4_ops.gdn_decode if decode else qwen4_ops.gdn_prefill
        out, new = run(query, key, value, gate, rate, state)
        state.copy_(new)
        return out.reshape(t, geo.gdn_value_heads, geo.gdn_value_dim)

    # --- attention ------------------------------------------------------------------------------------
    def qsa_store(self, st, layer, qkv, iq, ik, pos):
        return qwen4_ops.qsa_store(
            st.qsa[layer], qkv.contiguous(), iq.contiguous(), ik.contiguous(), pos,
            self.w[self._name(layer, "self_attn.q_norm.weight")],
            self.w[self._name(layer, "self_attn.k_norm.weight")],
            self.w[self._name(layer, "self_attn.indexer.q_layernorm.weight")],
            self.w[self._name(layer, "self_attn.indexer.k_layernorm.weight")])

    def qsa_attend(self, st, layer, q_idx, q, gate, *, decode, block_m):
        try:
            out = qwen4_ops.qsa_attend(st.qsa[layer], q_idx, q, gate, decode=decode,
                                       block_m=block_m)
        except Exception as exc:
            if qwen4_runtime.classify_tile_failure(exc):
                raise qwen4_runtime.TileError(f"{type(exc).__name__}: {exc}") from exc
            raise
        return out.reshape(out.shape[0], -1)

    def resolve_block_m(self, block_m):
        resolved = block_m if block_m is not None else qwen4_ops.QSA_BLOCK_M
        if resolved is None:
            raise RuntimeError(qwen4_runtime.Q7_MESSAGE)
        return layout.qsa_block_m(self.geo.gqa_group, resolved)

    # --- MoE and outputs ---------------------------------------------------------------------------------
    def route(self, logits):
        if self.weights_bf16:
            return qwen4_ops.route(logits, self.spec.top_k, weights_bf16=True)
        return qwen4_ops.route(logits, self.spec.top_k)

    def ids_to_host(self, ids):
        return ids.cpu().numpy().astype(np.int64)

    def routed(self, x, slots_host, weights, buffer, start, end, *, decode):
        slots = _i32(slots_host, self.device)
        if decode:
            row = qwen4_ops.routed_decode(buffer.data_ptr(), slots[0], weights[start],
                                          x[start].float(), self.spec)
            return row.unsqueeze(0)
        return qwen4_ops.routed_prefill(x[start:end], slots, weights[start:end], buffer,
                                        self.spec)

    def shared_expert(self, x, layer, *, prefill):
        w = self.w
        return qwen4_ops.shared_expert(
            x, w[self._name(layer, "mlp.shared_expert.gate_proj.weight")],
            w[self._name(layer, "mlp.shared_expert.up_proj.weight")],
            w[self._name(layer, "mlp.shared_expert.down_proj.weight")],
            w[self._name(layer, "mlp.shared_expert_gate.weight")], prefill=prefill)

    def argmax(self, row):
        return int(row.argmax().item())

    def to_host(self, x):
        return x.float().cpu().numpy()

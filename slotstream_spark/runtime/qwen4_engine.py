"""The Qwen4 layer glue and generation loop over an injected backend.

One backend call per modeling line, in the order of the vendored modeling
(`third_party/transformers-5.26.0-qwen4_moe`): the PLE first, the attention hyper-connection
mix, GDN or sparse attention, the injection, the MLP mix, the MoE, the injection, then the
final mixer and the logits. The glue holds no arithmetic beyond `+` and `-` on ints: every
derived size comes from `qwen4_runtime.Geometry`, and every formula lives in a compute module
the backend calls.
"""
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_artifact import CHUNK_BYTES
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader
from slotstream_spark.model.families.qwen4_ref_engine import check_spec
from slotstream_spark.model.ngram_hash import NgramHasher
from slotstream_spark.runtime import qwen4_runtime

TileError = qwen4_runtime.TileError

MAX_PREFILL_CHUNK = 4096   # the metadata cap of the vendored QSA kernels


class Qwen4Engine:
    """Block-wise forward over explicit state: prefill (T tokens) and decode (one token)."""

    def __init__(self, backend, loader, *, window=None, pool_records, group_experts,
                 prefill_chunk=256, block_m=None, guard=None):
        spec = loader.spec
        check_spec(spec)
        if spec.ngram_policy != "resident":
            raise ValueError(f"spec ngram_policy: must be resident, got {spec.ngram_policy!r}")
        if not 1 <= prefill_chunk <= MAX_PREFILL_CHUNK:
            raise ValueError(f"prefill_chunk must be in [1, {MAX_PREFILL_CHUNK}], "
                             f"got {prefill_chunk!r}")
        self.spec = spec
        self.geo = qwen4_runtime.Geometry.from_spec(spec)
        self.window = int(window) if window is not None else spec.serving_window
        self.backend = backend
        self.loader = loader
        self.guard = guard
        self.block_m = block_m
        self.prefill_chunk = int(prefill_chunk)
        self.ledger = qwen4_runtime.ReadLedger()
        self._owns_loader = False
        backend.load(loader, spec, window=self.window, guard=guard, ledger=self.ledger)
        self.pool = qwen4_runtime.ExpertPool(loader, spec, records=pool_records,
                                             group_experts=group_experts,
                                             alloc=backend.pool_alloc, write=backend.pool_write)
        if guard is not None:
            guard.checkpoint("pool")
        buffers = loader.hash_buffers()
        self._hasher = NgramHasher.from_buffers(buffers["layer_multipliers"],
                                                buffers["ngram_heads_vocab_sizes"],
                                                buffers["ngram_heads_offsets"], spec.ngram_eos)
        self.state = backend.new_state()
        self.pos = 0
        self._ctx = list(self.geo.ple_init_ctx)

    @classmethod
    def open(cls, directory, backend, spec=QWEN4, *, chunk_bytes=CHUNK_BYTES,
             allow_buffered=False, verify_hashes=True, **kw):
        """Open the loader, verify the manifest hashes when asked, and build the engine; the
        loader is closed on any error."""
        loader = Qwen4Loader(directory, spec, chunk_bytes=chunk_bytes,
                             allow_buffered=allow_buffered)
        try:
            failures = loader.verify_hashes() if verify_hashes else []
            if failures:
                raise ValueError("artifact hashes differ: " + "; ".join(failures))
            engine = cls(backend, loader, **kw)
        except BaseException:
            loader.close()
            raise
        engine._owns_loader = True
        return engine

    def reset(self) -> None:
        self.backend.reset_state(self.state)
        self.pos = 0
        self._ctx = list(self.geo.ple_init_ctx)

    # --- the forward ------------------------------------------------------------------------
    def forward(self, ids, *, capture=False):
        """Logits (host, `[T, V]`) of the next position after each id; with `capture` also the
        point 3 `Trace`. Every refusal happens before any state changes."""
        spec = self.spec
        ids = [int(t) for t in ids]
        if not ids:
            raise ValueError("forward needs at least one id")
        for token in ids:
            if not 0 <= token < spec.vocab_size:
                raise ValueError(f"token {token} outside [0, {spec.vocab_size})")
        if self.pos + len(ids) > self.window:
            raise ValueError(f"forward of {len(ids)} ids at pos {self.pos} exceeds the "
                             f"window {self.window}")
        block_m = self.backend.resolve_block_m(self.block_m)
        buffer = qwen4_runtime.TraceBuffer() if capture else None
        rows = []
        start = 0
        while start < len(ids):
            chunk = ids[start:start + self.prefill_chunk]
            rows.append(self._block(chunk, block_m, buffer))
            start = start + len(chunk)
        logits = self.backend.to_host(self.backend.cat(rows, 0))
        if capture:
            return logits, buffer.build(ids)
        return logits

    def prefill(self, ids, *, capture=False):
        """`reset()` then `forward`: the first block of a sequence."""
        self.reset()
        return self.forward(ids, capture=capture)

    def decode_step(self, token):
        """One token: the logits row of the next position."""
        return self.forward([int(token)])[0]

    def _block(self, chunk, block_m, buffer):
        b, geo, spec = self.backend, self.geo, self.spec
        is_decode = len(chunk) == 1 and self.pos > 0
        prefill = not is_decode
        before = self.pool.counters()
        pos_before = self.pos
        ple_ids = self._hasher.ids(self._ctx, chunk)
        hyp = b.streams(b.embed(chunk))                                   # modeling 1620, 1662
        hidden_layers, router_layers = [], []
        for layer in range(spec.num_layers):
            if layer == spec.ple_layer:                                    # 977-990, 1548
                hyp = self._ple(layer, hyp, ple_ids, prefill)
            mixed, inj = b.hc_mix(hyp, layer, "attn_hyper_connection", inject=True)   # 1552
            if layer in spec.gdn_layers:                                   # 526-647
                out = self._gdn(layer, mixed, is_decode, prefill)
            else:                                                          # 1439-1487
                out = self._attention(layer, mixed, is_decode, prefill, block_m)
            hyp = b.hc_residual(hyp, out, inj)                             # 1564-1565
            mixed, inj = b.hc_mix(hyp, layer, "mlp_hyper_connection", inject=True)    # 1567
            out, router = self._moe(layer, mixed, is_decode, prefill)      # 739-745
            hyp = b.hc_residual(hyp, out, inj)                             # 1570-1571
            if buffer is not None:
                hidden_layers.append(b.to_host(hyp))
                router_layers.append(router)
        mixer, _ = b.hc_mix(hyp, None, "hyper_connection_mixer", inject=False)        # 1675
        logits = b.logits(mixer, prefill=prefill)
        if buffer is not None:
            buffer.add_chunk(hidden_layers, b.to_host(mixer), b.to_host(logits), router_layers)
        self.pos = self.pos + len(chunk)
        self._ctx = (self._ctx + chunk)[-len(self._ctx):]
        self.ledger.add_forward("decode" if is_decode else "prefill", pos_before, len(chunk),
                                before, self.pool.counters(), len(chunk), geo.embed_row_bytes)
        if self.guard is not None:
            self.guard.checkpoint(f"forward@{self.pos}")
        return logits

    def _ple(self, layer, hyp, ple_ids, prefill):
        b, geo, st = self.backend, self.geo, self.state
        rows = b.ple_rows(ple_ids)
        key = b.linear(rows, layer, "ple.key_proj.weight", prefill=prefill)
        key_normed = b.rms_norm(key, layer, "ple.norm_key.weight", group=geo.hidden)
        value = b.linear(rows, layer, "ple.value_proj.weight", prefill=prefill)
        query_normed = b.rms_norm(hyp, layer, "ple.norm_query.weight", group=geo.hidden)
        gated = b.ple_gated(key_normed, query_normed, value)
        gated_normed = b.rms_norm(gated, layer, "ple.norm_conv.weight", group=geo.hidden)
        conv = b.causal_conv_silu(gated_normed, st, "ple", layer, "ple.conv1d.weight",
                                  dilation=geo.ngram_size)
        return b.add(hyp, b.add(gated, conv))

    def _gdn(self, layer, x, is_decode, prefill):
        b, geo, st = self.backend, self.geo, self.state
        qkv = b.linear(x, layer, "linear_attn.in_proj_qkv.weight", prefill=prefill)
        z = b.linear(x, layer, "linear_attn.in_proj_z.weight", prefill=prefill)
        gate_b = b.linear(x, layer, "linear_attn.in_proj_b.weight", prefill=prefill)
        gate_a = b.linear(x, layer, "linear_attn.in_proj_a.weight", prefill=prefill)
        conv = b.causal_conv_silu(qkv, st, "gdn", layer, "linear_attn.conv1d.weight", dilation=1)
        query = conv[:, :geo.kd]
        key = conv[:, geo.kd:geo.two_kd]
        value = conv[:, geo.two_kd:geo.qkv_width]
        beta, g = b.gdn_gates(gate_b, gate_a, layer)
        core = b.gdn(query, key, value, g, beta, st, layer, decode=is_decode)
        normed = b.rms_norm_gated(core, layer, "linear_attn.norm.weight", z)
        return b.linear(normed, layer, "linear_attn.out_proj.weight", prefill=prefill)

    def _attention(self, layer, x, is_decode, prefill, block_m):
        b, geo, st = self.backend, self.geo, self.state
        q = b.linear(x, layer, "self_attn.q_proj.weight", prefill=prefill)
        k = b.linear(x, layer, "self_attn.k_proj.weight", prefill=prefill)
        v = b.linear(x, layer, "self_attn.v_proj.weight", prefill=prefill)
        qkv = b.cat([q, k, v], -1)
        index = b.linear(x, layer, "self_attn.indexer.index_qk_proj.weight", prefill=prefill)
        iq = index[:, :geo.iq_width]
        ik = index[:, geo.iq_width:]
        q_idx, query, gate = b.qsa_store(st, layer, qkv, iq, ik, self.pos)
        attn = b.qsa_attend(st, layer, q_idx, query, gate, decode=is_decode, block_m=block_m)
        return b.linear(attn, layer, "self_attn.o_proj.weight", prefill=prefill)

    def _moe(self, layer, x, is_decode, prefill):
        b = self.backend
        shared = b.shared_expert(x, layer, prefill=prefill)
        logits = b.linear(x, layer, "mlp.gate.weight", prefill=prefill)
        ids, weights = b.route(logits)
        ids_host = b.ids_to_host(ids)
        parts = []
        for start, end, experts in qwen4_runtime.row_groups(ids_host, self.pool.group_experts):
            mapping = self.pool.ensure(layer, experts)
            slots = qwen4_runtime.slot_matrix(ids_host, mapping, start, end)
            parts.append(b.routed(x, slots, weights, self.pool.buffer, start, end,
                                  decode=is_decode))
        return b.add(b.cat(parts, 0), shared), ids_host

    # --- decoding ------------------------------------------------------------------------------
    def generate(self, prompt_ids, max_new, *, stop_ids=None, on_logits=None):
        """Greedy decoding (ties to the lower id): prefill, then decode until `max_new` tokens
        or a token of `stop_ids` (default `spec.eos_ids`; `()` never stops). Returns
        (tokens, info) with info = {"prompt_tokens", "new_tokens", "stopped_on"} and no timing.
        `on_logits` receives the host logits row that picked each token."""
        if max_new < 1:
            raise ValueError(f"generate: max_new must be >= 1, got {max_new!r}")
        stop = set(self.spec.eos_ids) if stop_ids is None else set(int(s) for s in stop_ids)
        logits = self.prefill([int(t) for t in prompt_ids])
        row = logits[-1]
        if on_logits is not None:
            on_logits(row)
        tokens = [self.backend.argmax(row)]
        stopped_on = tokens[0] if tokens[0] in stop else None
        while len(tokens) < max_new and stopped_on is None:
            row = self.decode_step(tokens[-1])
            if on_logits is not None:
                on_logits(row)
            token = self.backend.argmax(row)
            tokens.append(token)
            if token in stop:
                stopped_on = token
        info = {"prompt_tokens": len(prompt_ids), "new_tokens": len(tokens),
                "stopped_on": stopped_on}
        return tokens, info

    def close(self) -> None:
        loader = getattr(self, "loader", None)
        if loader is not None and self._owns_loader:
            loader.close()
        self.loader = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

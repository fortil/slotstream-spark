"""Reference engine tests: the sequence-form composition, split invariance, active sparsity.

The engine runs a block over explicit state; the inline composition in this file recomputes
the same layers over the WHOLE sequence with zero states, per-query selection over the full
key list and the PLE ids from [95, 95], using only the ops module and the adapter. Where they
disagree is exactly where a state bug would live. Split invariance over the group and budget
boundaries and the budget-64 comparison close the loop around the selection and carry logic.
"""
import ast
import dataclasses
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine, check_spec
from slotstream_spark.model.mlx_ckpt import Checkpoint
from slotstream_spark.model.ngram_hash import NgramHasher
from synth_qwen4 import write_safetensors
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec
from test_qwen4_ref_ops import _code_text

ROOT = Path(__file__).resolve().parents[3]


class _SwapSpec:
    """A weights proxy with a replaced spec: the engine reads the spec through it."""

    def __init__(self, weights, spec):
        self._weights = weights
        self._spec = spec

    @property
    def spec(self):
        return self._spec

    def __getattr__(self, item):
        return getattr(self._weights, item)


def _rel(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module", autouse=True)
def _close_shared_weights(art):
    """The engine fixture parks one open Qwen4RefWeights in art["_weights"]: close it
    when this test module finishes."""
    yield
    weights = art.get("_weights")
    if weights is not None:
        weights.close()
        del art["_weights"]


@pytest.fixture()
def engine(art):
    weights = art.get("_weights")
    if weights is None:
        weights = Qwen4RefWeights_open(art)
        art["_weights"] = weights
    return Qwen4RefEngine(weights)


def Qwen4RefWeights_open(art):
    from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
    return Qwen4RefWeights.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                                allow_buffered=True, cache_residents=True)


def _sequence_forward(weights, spec, ids):
    """The independent composition: zero states, one whole-sequence block."""
    w = weights
    T = len(ids)
    eps = spec.rms_norm_eps
    h, hc = spec.hidden_size, spec.hc_count
    hidden = np.tile(w.embedding(ids), (1, hc))
    per_layer = []
    buffers = w.hash_buffers()
    hasher = NgramHasher.from_buffers(buffers["layer_multipliers"],
                                      buffers["ngram_heads_vocab_sizes"],
                                      buffers["ngram_heads_offsets"], spec.ngram_eos)
    ng_ids = hasher.ids([spec.ngram_eos] * (spec.ngram_size - 1), ids)
    embed = w.ngram_rows(ng_ids.reshape(-1)).reshape(
        T, spec.ngram_heads * spec.ngram_row_values)
    for layer in range(spec.num_layers):
        if layer == spec.ple_layer:
            key = w.matvec(w.name(layer, "ple.key_proj.weight"), embed)
            value = w.matvec(w.name(layer, "ple.value_proj.weight"), embed)
            key_normed = ops.rms_norm(key, w.norm(w.name(layer, "ple.norm_key.weight")),
                                      eps, group=h).reshape(T, hc, h)
            query_normed = ops.rms_norm(hidden, w.norm(w.name(layer, "ple.norm_query.weight")),
                                        eps, group=h).reshape(T, hc, h)
            gate = ops.ple_gate(key_normed, query_normed)
            gated = (ops.sigmoid(gate) * value[:, None, :]).reshape(T, hc * h)
            gated_normed = ops.rms_norm(gated, w.norm(w.name(layer, "ple.norm_conv.weight")),
                                        eps, group=h)
            taps = w.raw(w.name(layer, "ple.conv1d.weight"))[:, 0, :]
            pad = (spec.ple_conv_kernel - 1) * spec.ngram_size
            conv_out, _ = ops.causal_conv(gated_normed, np.zeros((pad, gated.shape[1])),
                                          taps, spec.ngram_size)
            hidden = hidden + gated + ops.silu(conv_out)
        norm = w.norm(w.name(layer, "attn_hyper_connection.hc_norm.weight"))
        down = w.affine(w.name(layer, "attn_hyper_connection.input_mix_weight_down.weight"))
        up = w.affine(w.name(layer, "attn_hyper_connection.input_mix_weight_up.weight"))
        inject_w_raw = w.raw(w.name(layer, "attn_hyper_connection.block_inject_weight.weight"))
        mixed, normed = ops.hc_mix(hidden, norm, down, up, hc, eps)
        inject_w = ops.hc_inject_weights(normed, inject_w_raw, hc)
        if layer in spec.gdn_layers:
            kd = spec.gdn_key_heads * spec.gdn_key_dim
            vd = spec.gdn_value_heads * spec.gdn_value_dim
            qkv = w.matvec(w.name(layer, "linear_attn.in_proj_qkv.weight"), mixed)
            taps = w.raw(w.name(layer, "linear_attn.conv1d.weight"))[:, 0, :]
            pad = spec.conv_kernel - 1
            conv_out, _ = ops.causal_conv(qkv, np.zeros((pad, qkv.shape[1])), taps, 1)
            conv_out = ops.silu(conv_out)
            query = conv_out[:, :kd].reshape(T, spec.gdn_key_heads, spec.gdn_key_dim)
            key = conv_out[:, kd:2 * kd].reshape(T, spec.gdn_key_heads, spec.gdn_key_dim)
            value = conv_out[:, 2 * kd:].reshape(T, spec.gdn_value_heads, spec.gdn_value_dim)
            z = w.matvec(w.name(layer, "linear_attn.in_proj_z.weight"), mixed)
            beta = ops.sigmoid(mixed @ w.raw(w.name(layer, "linear_attn.in_proj_b.weight")).T)
            g = ops.gdn_decay(mixed @ w.raw(w.name(layer, "linear_attn.in_proj_a.weight")).T,
                              w.raw(w.name(layer, "linear_attn.A_log")),
                              w.raw(w.name(layer, "linear_attn.dt_bias")))
            q2, k2 = ops.gdn_qk(query, key, spec.gdn_value_heads)
            out, _ = ops.gdn_recurrent(np.zeros((spec.gdn_value_heads, spec.gdn_key_dim,
                                                 spec.gdn_value_dim)), q2, k2, value, g, beta)
            gated_out = ops.rms_norm_gated(out, w.raw(w.name(layer, "linear_attn.norm.weight")),
                                           z.reshape(T, spec.gdn_value_heads,
                                                     spec.gdn_value_dim), eps)
            side = w.matvec(w.name(layer, "linear_attn.out_proj.weight"),
                            gated_out.reshape(T, vd))
        else:
            hq, hkv, dh = spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim
            hi, di = spec.indexer_heads, spec.indexer_head_dim
            qg = w.matvec(w.name(layer, "self_attn.q_proj.weight"), mixed).reshape(T, hq, 2 * dh)
            query = ops.rms_norm(qg[..., :dh], w.norm(w.name(layer, "self_attn.q_norm.weight")),
                                 eps, group=dh)
            gate = qg[..., dh:]
            keys = ops.rms_norm(w.matvec(w.name(layer, "self_attn.k_proj.weight"), mixed)
                                .reshape(T, hkv, dh),
                                w.norm(w.name(layer, "self_attn.k_norm.weight")), eps, group=dh)
            values = w.matvec(w.name(layer, "self_attn.v_proj.weight"), mixed).reshape(T, hkv, dh)
            cos, sin = ops.rope_tables(np.arange(T), spec.rotary_dim, spec.rope_theta)
            query = ops.rope(query, cos, sin)
            keys = ops.rope(keys, cos, sin)
            keys = np.swapaxes(keys, 0, 1)
            values = np.swapaxes(values, 0, 1)
            qk = mixed @ w.raw(w.name(layer, "self_attn.indexer.index_qk_proj.weight")).T
            q_idx = ops.rms_norm(qk[:, :hi * di].reshape(T, hi, di),
                                 w.norm(w.name(layer, "self_attn.indexer.q_layernorm.weight")),
                                 eps, group=di)
            q_idx = ops.rope(q_idx, cos, sin)
            raw_keys = qk[:, hi * di:].reshape(T, di)
            k_norm = w.norm(w.name(layer, "self_attn.indexer.k_layernorm.weight"))
            groups = []
            for gstart in range(0, T - T % spec.indexer_ratio, spec.indexer_ratio):
                groups.append(ops.compress_group_key(
                    raw_keys[gstart:gstart + spec.indexer_ratio], k_norm, eps,
                    cos[gstart], sin[gstart]))
            pooled = np.stack(groups) if groups else np.zeros((0, di))
            attn = np.empty((T, hq, dh))
            for i in range(T):
                scores = ops.indexer_scores(q_idx[i], pooled)
                tokens = ops.select_tokens(i, scores, spec.indexer_ratio, spec.indexer_budget)
                attn[i] = ops.sparse_attention(query[i], keys, values, tokens, dh ** -0.5)
            side = w.matvec(w.name(layer, "self_attn.o_proj.weight"),
                            attn.reshape(T, hq * dh) * ops.sigmoid(gate.reshape(T, hq * dh)))
        hidden = ops.hc_inject(hidden, side, inject_w)
        norm = w.norm(w.name(layer, "mlp_hyper_connection.hc_norm.weight"))
        down = w.affine(w.name(layer, "mlp_hyper_connection.input_mix_weight_down.weight"))
        up = w.affine(w.name(layer, "mlp_hyper_connection.input_mix_weight_up.weight"))
        inject_w_raw = w.raw(w.name(layer, "mlp_hyper_connection.block_inject_weight.weight"))
        mixed_m, normed_m = ops.hc_mix(hidden, norm, down, up, hc, eps)
        inject_m = ops.hc_inject_weights(normed_m, inject_w_raw, hc)
        router = w.raw(w.name(layer, "mlp.gate.weight"))
        shared_g = w.affine(w.name(layer, "mlp.shared_expert.gate_proj.weight"))
        shared_u = w.affine(w.name(layer, "mlp.shared_expert.up_proj.weight"))
        shared_d = w.affine(w.name(layer, "mlp.shared_expert.down_proj.weight"))
        shared_write = w.raw(w.name(layer, "mlp.shared_expert_gate.weight"))
        mlp_out = np.zeros((T, h))
        for i in range(T):
            ids_k, weights_k = ops.router_topk(router @ mixed_m[i], spec.top_k)
            outputs = {}
            for e in ids_k:
                rec = w.expert(layer, int(e))
                outputs[int(e)] = ops.swiglu(mixed_m[i][None, :], rec["gate"], rec["up"],
                                             rec["down"])[0]
            routed = ops.moe_combine(outputs, ids_k, weights_k)
            shared = ops.swiglu(mixed_m[i][None, :], shared_g, shared_u, shared_d)[0]
            mlp_out[i] = routed + ops.sigmoid(shared_write @ mixed_m[i])[0] * shared
        hidden = ops.hc_inject(hidden, mlp_out, inject_m)
        per_layer.append(hidden.copy())
    norm = w.norm(w.name(None, "hyper_connection_mixer.hc_norm.weight"))
    down = w.affine(w.name(None, "hyper_connection_mixer.input_mix_weight_down.weight"))
    up = w.affine(w.name(None, "hyper_connection_mixer.input_mix_weight_up.weight"))
    mixer, _ = ops.hc_mix(hidden, norm, down, up, hc, eps)
    logits = w.matvec("lm_head.weight", mixer)
    return per_layer, mixer, logits


def test_engine_equals_the_sequence_form_composition(art, engine):
    spec = art["spec"]
    weights = engine.weights
    logits, trace = engine.prefill(MODEL_PROMPT, capture=True)
    per_layer, mixer, want_logits = _sequence_forward(weights, spec, MODEL_PROMPT)
    assert len(trace.hidden) == spec.num_layers
    for layer in range(spec.num_layers):
        assert _rel(trace.hidden[layer], per_layer[layer]) <= 1e-12, f"layer {layer}"
    assert _rel(trace.mixer, mixer) <= 1e-12
    assert _rel(logits, want_logits) <= 1e-12


def test_split_invariance_over_group_and_budget_boundaries(art, engine):
    spec = art["spec"]
    weights = engine.weights
    full = Qwen4RefEngine(weights).prefill(MODEL_PROMPT)
    for k in (1, 3, 4, 5, 8, 9, 13):
        piece = Qwen4RefEngine(weights)
        first = piece.prefill(MODEL_PROMPT[:k])
        rest = piece.forward(MODEL_PROMPT[k:])
        assert _rel(np.vstack([first, rest]), full) <= 1e-12, f"split at {k}"
    assert 4 in (1, 3, 4, 5, 8, 9, 13) and spec.indexer_ratio == 4


def test_sparsity_is_active(art, engine):
    spec = art["spec"]
    weights = engine.weights
    base = Qwen4RefEngine(weights).prefill(MODEL_PROMPT)
    wide = dataclasses.replace(spec, indexer_budget=64)
    assert wide.indexer_budget % wide.indexer_ratio == 0
    big = Qwen4RefEngine(_SwapSpec(weights, wide)).prefill(MODEL_PROMPT)
    assert _rel(base[:11], big[:11]) <= 1e-12, "positions inside the budget-8 window must match"
    drifted = [_rel(base[i:i + 1], big[i:i + 1]) for i in range(11, len(MODEL_PROMPT))]
    assert max(drifted) > 1e-9, f"sparsity never changes a logit past position 10: {drifted}"


def test_capture_is_finite_and_routes_at_least_three_experts(art, engine):
    spec = art["spec"]
    _, trace = engine.prefill(MODEL_PROMPT, capture=True)
    for layer in trace.hidden + trace.router + [trace.mixer, trace.logits]:
        assert np.isfinite(layer).all()
    for layer in range(spec.num_layers):
        used = set(trace.router[layer].reshape(-1).tolist())
        assert len(used) >= 3, f"layer {layer} routed only {sorted(used)}"
    for row in trace.router:
        assert np.all(np.diff(np.sort(row, axis=1), axis=1) > 0) or np.array_equal(
            row, np.sort(row, axis=1))


def test_engine_reads_eps_from_the_spec(art, engine):
    spec = art["spec"]
    weights = engine.weights
    base = Qwen4RefEngine(weights).prefill(MODEL_PROMPT)
    other = dataclasses.replace(spec, rms_norm_eps=1e-5)
    shifted = Qwen4RefEngine(_SwapSpec(weights, other)).prefill(MODEL_PROMPT)
    assert _rel(base, shifted) > 1e-9


@pytest.mark.parametrize("field,over", [
    ("top_k", dict(top_k=5)),
    ("ple_layer", dict(ple_layer=2)),
    ("rotary_dim", dict(rotary_dim=128)),
    ("router_bias", dict(router_bias=True)),
    ("norm_weight_folded", dict(norm_weight_folded=True)),
    ("gated_norm_plus_one", dict(gated_norm_plus_one=True)),
    ("ple_embed_dim", dict(ple_embed_dim=2048)),
])
def test_check_spec_refusals_name_the_field(field, over):
    spec = dataclasses.replace(tiny_model_spec(), **over)
    with pytest.raises(ValueError, match=field):
        check_spec(spec)


def test_check_spec_accepts_the_tiny_spec():
    check_spec(tiny_model_spec())


def test_window_and_vocab_refusals_leave_the_state_untouched(art):
    spec = art["spec"]
    weights = Qwen4RefWeights_open(art)
    engine = Qwen4RefEngine(weights, window=16)
    with pytest.raises(ValueError, match="window"):
        engine.forward(MODEL_PROMPT + [1, 2, 3])
    assert engine.pos == 0
    with pytest.raises(ValueError, match=r"outside \[0,"):
        engine.forward([96])
    assert engine.pos == 0
    fresh = Qwen4RefEngine(weights, window=16)
    assert _rel(engine.prefill(MODEL_PROMPT), fresh.prefill(MODEL_PROMPT)) == 0.0


# --- step 7: decode, generate, the artifact entry point, guards and the tokenizer pin -------

def test_decode_step_reproduces_the_prefill_logits(art):
    weights = Qwen4RefWeights_open(art)
    full = Qwen4RefEngine(weights).prefill(MODEL_PROMPT)
    piece = Qwen4RefEngine(weights)
    rows = [piece.prefill(MODEL_PROMPT[:1])]
    for t in MODEL_PROMPT[1:]:
        rows.append(piece.decode_step(t)[None, :])
    assert _rel(np.vstack(rows), full) <= 1e-12


def test_decoded_run_across_the_hash_eos_equals_the_prefill(art):
    weights = Qwen4RefWeights_open(art)
    full = Qwen4RefEngine(weights).prefill(MODEL_PROMPT)
    piece = Qwen4RefEngine(weights)
    rows = [piece.prefill(MODEL_PROMPT[:6])]
    for t in MODEL_PROMPT[6:]:
        rows.append(piece.decode_step(t)[None, :])
    assert _rel(np.vstack(rows), full) <= 1e-12


def test_ple_ids_of_the_token_after_the_eos_match_the_reset_context(art):
    spec = art["spec"]
    weights = Qwen4RefWeights_open(art)
    buffers = weights.hash_buffers()
    hasher = NgramHasher.from_buffers(buffers["layer_multipliers"],
                                      buffers["ngram_heads_vocab_sizes"],
                                      buffers["ngram_heads_offsets"], spec.ngram_eos)
    carried = hasher.ids([5, spec.ngram_eos], [7])
    reset = hasher.ids([spec.ngram_eos, spec.ngram_eos], [7])
    assert np.array_equal(carried, reset), "the EOS at index 6 must reset the hash segment"


def test_generate_stops_on_the_requested_token(art):
    weights = Qwen4RefWeights_open(art)
    probe = Qwen4RefEngine(weights)
    logits = probe.prefill(MODEL_PROMPT)
    first = int(np.argmax(logits[-1]))
    engine = Qwen4RefEngine(weights)
    tokens, info = engine.generate(MODEL_PROMPT, 5, stop_ids=[first])
    assert tokens == [first] and info["stopped_on"] == first
    assert info["new_tokens"] == 1 and info["prompt_tokens"] == len(MODEL_PROMPT)


def test_generate_without_a_stop_follows_the_argmax_chain(art):
    weights = Qwen4RefWeights_open(art)
    engine = Qwen4RefEngine(weights)
    tokens, info = engine.generate(MODEL_PROMPT, 5)
    manual = Qwen4RefEngine(weights)
    logits = manual.prefill(MODEL_PROMPT)
    chain = [int(np.argmax(logits[-1]))]
    while len(chain) < 5:
        logits = manual.decode_step(chain[-1])
        chain.append(int(np.argmax(logits[-1])))
    assert tokens == chain and info["stopped_on"] is None and info["new_tokens"] == 5


def test_generate_refuses_max_new_zero(art):
    weights = Qwen4RefWeights_open(art)
    engine = Qwen4RefEngine(weights)
    with pytest.raises(ValueError, match="max_new"):
        engine.generate(MODEL_PROMPT, 0)


def _copy_artifact(art, tmp_path):
    d = tmp_path / f"copy{len(list(tmp_path.iterdir()))}"
    shutil.copytree(art["dir"], d)
    return d


def _flip_byte(path, offset=0):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0xFF
    path.write_bytes(bytes(data))


def test_open_refuses_every_corrupted_copy(art, tmp_path):
    spec = art["spec"]
    d = _copy_artifact(art, tmp_path)
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["verify_failures"] = 1
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="verify_failures must be the int 0"):
        Qwen4RefEngine.open(d, spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)

    d = _copy_artifact(art, tmp_path)
    _flip_byte(d / "experts.bin")
    with pytest.raises(ValueError, match="artifact hashes differ: experts layer 0"):
        Qwen4RefEngine.open(d, spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)

    d = _copy_artifact(art, tmp_path)
    _flip_byte(d / "ngram.bin")
    with pytest.raises(ValueError, match="ngram shard"):
        Qwen4RefEngine.open(d, spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)

    d = _copy_artifact(art, tmp_path)
    ck = Checkpoint(d / "residents.safetensors", allow_buffered=True)
    names = list(ck.tensors())
    tensors = {n: ck.read_array(n) for n in names}
    ck.close()
    renamed = {("renamed." + n if n == names[0] else n): tensors[n] for n in names}
    write_safetensors(d / "residents.safetensors", renamed)
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["residents"]["sha256"] = hashlib.sha256(
        (d / "residents.safetensors").read_bytes()).hexdigest()
    (d / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="residents header does not match the spec"):
        Qwen4RefEngine.open(d, spec, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)


def test_open_serves_a_healthy_artifact_and_closes(art):
    with Qwen4RefEngine.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                             allow_buffered=True, cache_residents=True) as engine:
        logits = engine.prefill(MODEL_PROMPT[:3])
        assert logits.shape == (3, art["spec"].vocab_size)
    assert engine.weights is None


def test_check_spec_accepts_the_real_spec():
    check_spec(QWEN4)


def test_static_guard_over_the_three_modules():
    families = ROOT / "slotstream_spark" / "model" / "families"
    banned = ("fromfile", "pread", "os.open", "<<", ">>", "piece(", "struct", "1e-5",
              "ref_cpu.rms_norm", "import torch", "step37_engine")
    plain = {"numpy", "collections", "dataclasses", "functools", "math", "typing"}
    project = {"mlx_ckpt", "ngram_hash", "qwen4", "qwen4_artifact", "qwen4_loader",
               "qwen4_ref_ops", "qwen4_ref_weights", "ref_cpu"}
    for name in ("qwen4_ref_ops.py", "qwen4_ref_weights.py", "qwen4_ref_engine.py"):
        path = families / name
        text = _code_text(path)
        for token in banned:
            assert token not in text, f"{name}: {token}"
        resolved = []
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                resolved += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module in ("slotstream_spark.model", "slotstream_spark.model.families"):
                    resolved += [a.name for a in node.names]
                else:
                    resolved.append(node.module)
        for module in resolved:
            short = module.split(".")[-1]
            assert short in plain | project, f"{name}: import {module} is outside the allowlist"


def test_the_three_modules_import_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_ref_ops; "
         "import slotstream_spark.model.families.qwen4_ref_weights; "
         "import slotstream_spark.model.families.qwen4_ref_engine"],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_tokenizer_pin():
    """Build phase point 4 flipped this pin to the vendored state."""
    meta = ROOT / "third_party" / "qwen4-35b-a3b-metadata"
    want = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
    assert (meta / "SHA256SUMS").read_text().splitlines()[46] == f"{want}  tiktoken.model"
    assert f"{want}  tiktoken.model" in (meta / "SHA256SUMS.vendored").read_text().splitlines()
    assert hashlib.sha256((meta / "tiktoken.model").read_bytes()).hexdigest() == want
    tok = (meta / "tokenization_qwen4.py").read_text()
    assert re.search(r"^import tiktoken", tok, re.M)
    assert re.search(r"^from transformers", tok, re.M)
    req = (ROOT / "requirements-mac.txt").read_text()
    assert "torch" not in req and "tiktoken" not in req and "transformers" not in req
    stdlib = set(sys.stdlib_module_names)
    for line in (meta / "encoding_qwen4.py").read_text().splitlines():
        if line.startswith(("import ", "from ")):
            root = line.split()[1].split(".")[0]
            assert root in stdlib, f"encoding_qwen4 imports {line}"

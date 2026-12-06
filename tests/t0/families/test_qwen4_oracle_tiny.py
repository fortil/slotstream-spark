"""Declared container oracle tests (DR1): the tiny model against transformers 5.26.0.

Nothing torch at module level: on any machine every test is collected and reported skipped
unless the run explicitly opts in with QWEN4_ORACLE_E2E=1 on a transformers 5.26.0 stack
(the DR1 container). The checks are the ones the plan declares: the strict state-dict load,
teacher-forced and incremental parity with the strict tier, the two table modes agreeing
bit for bit, the norm modules, both official GDN kernels, and the official selection and
n-gram ids against this repo's own. No marker: they need no weights, only the container.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_ref_ops as ops
from slotstream_spark.model.families.qwen4_oracle_map import (
    hf_text_config, iter_oracle_state, oracle_param_shapes)
from slotstream_spark.model.ngram_hash import NgramHasher
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))


@pytest.fixture(scope="module")
def oracle_stack():
    torch = pytest.importorskip("torch", reason="the oracle needs torch, container only")
    transformers = pytest.importorskip("transformers",
                                       reason="the oracle needs transformers, container only")
    if transformers.__version__ != "5.26.0":
        pytest.skip(f"the oracle pins transformers 5.26.0, installed "
                    f"{transformers.__version__}")
    if os.environ.get("QWEN4_ORACLE_E2E") != "1":
        pytest.skip("declared only: set QWEN4_ORACLE_E2E=1 on the 5.26.0 container to run")
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe
    import oracle_qwen4
    return {"torch": torch, "transformers": transformers,
            "Qwen4MoeForCausalLM": Qwen4MoeForCausalLM, "Qwen4MoeTextConfig": Qwen4MoeTextConfig,
            "modeling": modeling_qwen4_moe, "tool": oracle_qwen4}


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def _open_weights(art):
    from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
    return Qwen4RefWeights.open(art["dir"], art["spec"], chunk_bytes=MODEL_CHUNK_BYTES,
                                allow_buffered=True, cache_residents=True)


def test_strict_state_dict_load(oracle_stack, art):
    spec = art["spec"]
    weights = _open_weights(art)
    torch = oracle_stack["torch"]
    try:
        config = oracle_stack["Qwen4MoeTextConfig"](**hf_text_config(spec))
        config._attn_implementation = "eager"
        with torch.device("meta"):
            model = oracle_stack["Qwen4MoeForCausalLM"](config)
        names = {name: tuple(array.shape) for name, array in iter_oracle_state(weights)}
        assert names == oracle_param_shapes(spec)
        state = {name: torch.from_numpy(np.ascontiguousarray(array)).cpu()
                 for name, array in iter_oracle_state(weights)}
        # a meta model has no storage to copy_ into: assign=True swaps the tensors in
        model.load_state_dict(state, strict=True, assign=True)
        for name, shape in oracle_param_shapes(spec).items():
            assert tuple(dict(model.state_dict())[name].shape) == shape, name
    finally:
        weights.close()


def test_teacher_forced_parity_with_the_strict_tier(oracle_stack, art, tmp_path):
    tool = oracle_stack["tool"]
    spec = art["spec"]
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(__import__("json").dumps(MODEL_PROMPT))
    argv_base = ["--artifact", str(art["dir"]), "--ids", str(ids_file),
                 "--allow-buffered"]
    controls = []
    for layer in range(spec.num_layers):
        out = tmp_path / f"swap{layer}"
        code = tool.main(["dump", *argv_base, "--dtype", "bfloat16",
                          "--mode", "teacher_forced", "--table", "rows",
                          "--control", f"swap:{layer}:0:1", "--out", str(out)],
                         spec=spec, chunk_bytes=MODEL_CHUNK_BYTES)
        assert code == 0
        controls.append(out)
    bf16 = tmp_path / "bf16"
    fp32 = tmp_path / "fp32"
    assert tool.main(["dump", *argv_base, "--dtype", "bfloat16", "--mode", "teacher_forced",
                      "--table", "rows", "--out", str(bf16)],
                     spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    assert tool.main(["dump", *argv_base, "--dtype", "float32", "--mode", "teacher_forced",
                      "--table", "rows", "--out", str(fp32)],
                     spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    report = tmp_path / "report.json"
    argv = ["compare", "--artifact", str(art["dir"]), "--bf16", str(bf16), "--fp32", str(fp32)]
    for control in controls:
        argv += ["--control", str(control)]
    argv += ["--strict-fp32", "1e-4", "--report", str(report), "--allow-buffered"]
    assert tool.main(argv, spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0


def test_incremental_parity(oracle_stack, art, tmp_path):
    tool = oracle_stack["tool"]
    spec = art["spec"]
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(__import__("json").dumps(MODEL_PROMPT))
    base = ["--artifact", str(art["dir"]), "--ids", str(ids_file), "--allow-buffered"]
    bf16 = tmp_path / "bf16"
    fp32 = tmp_path / "fp32"
    assert tool.main(["dump", *base, "--dtype", "bfloat16", "--mode", "incremental",
                      "--prefix", "5", "--table", "rows", "--out", str(bf16)],
                     spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    assert tool.main(["dump", *base, "--dtype", "float32", "--mode", "incremental",
                      "--prefix", "5", "--table", "rows", "--out", str(fp32)],
                     spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    report = tmp_path / "report.json"
    assert tool.main(["compare", "--artifact", str(art["dir"]), "--bf16", str(bf16),
                      "--fp32", str(fp32), "--report", str(report), "--allow-buffered"],
                     spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0


def test_table_rows_and_resident_are_bit_identical(oracle_stack, art, tmp_path):
    tool = oracle_stack["tool"]
    spec = art["spec"]
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(__import__("json").dumps(MODEL_PROMPT))
    rows = tmp_path / "rows"
    resident = tmp_path / "resident"
    for table, out in (("rows", rows), ("resident", resident)):
        assert tool.main(["dump", "--artifact", str(art["dir"]), "--ids", str(ids_file),
                          "--dtype", "float32", "--mode", "teacher_forced", "--table", table,
                          "--out", str(out), "--allow-buffered"],
                         spec=spec, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    for name in ("logits", "hidden", "mixer", "router"):
        a = np.load(rows / f"{name}.npy", allow_pickle=False)
        b = np.load(resident / f"{name}.npy", allow_pickle=False)
        assert np.array_equal(a, b), name


def test_norm_modules_match_the_reference(oracle_stack, art):
    torch = oracle_stack["torch"]
    modeling = oracle_stack["modeling"]
    spec = art["spec"]
    rng = np.random.default_rng(0)
    eps = spec.rms_norm_eps

    # the same bf16-rounded weights go to the torch modules and to the reference
    raw = ops.bf16_values(_bits(rng.standard_normal(16) * 0.05))
    x = rng.standard_normal((2, 16)).astype(np.float32)
    module = modeling.Qwen4MoeTextRMSNorm(16, eps=eps)
    with torch.no_grad():
        module.weight.copy_(torch.from_numpy(raw.astype(np.float32)))
    with torch.no_grad():
        got = module(torch.from_numpy(x)).numpy()
    want = ops.rms_norm(x.astype(np.float64), ops.fold_norm(_bits(raw)), eps)
    assert _rel(got, want.astype(np.float32)) <= 1e-5

    module = modeling.Qwen4MoeTextRMSNorm(16, group_size=4, eps=eps)
    with torch.no_grad():
        module.weight.copy_(torch.from_numpy(raw.astype(np.float32)))
    with torch.no_grad():
        got = module(torch.from_numpy(x)).numpy()
    want = ops.rms_norm(x.astype(np.float64), ops.fold_norm(_bits(raw)), eps, group=4)
    assert _rel(got, want.astype(np.float32)) <= 1e-5

    gated = modeling.Qwen4MoeTextRMSNormGated(8, eps=eps, activation="sigmoid")
    raw8 = ops.bf16_values(_bits(rng.standard_normal(8) * 0.05))
    with torch.no_grad():
        gated.weight.copy_(torch.from_numpy(raw8.astype(np.float32)))
    x8 = rng.standard_normal((2, 8)).astype(np.float32)
    gate = rng.standard_normal((2, 8)).astype(np.float32)
    with torch.no_grad():
        got = gated(torch.from_numpy(x8), torch.from_numpy(gate)).numpy()
    # the gated norm multiplies the RAW weight, no +1 (modeling:117)
    want = ops.rms_norm_gated(x8.astype(np.float64), raw8, gate.astype(np.float64), eps)
    assert _rel(got, want.astype(np.float32)) <= 1e-5

    x64 = rng.standard_normal(32)
    assert _rel(modeling.l2norm(torch.from_numpy(x64), eps=1e-6).numpy(), ops.l2norm(x64)) <= 1e-10


def _bits(raw):
    return (np.asarray(raw, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_gdn_kernels_match_the_recurrent_rule(oracle_stack):
    torch = oracle_stack["torch"]
    modeling = oracle_stack["modeling"]
    rng = np.random.default_rng(1)
    b, t, hk, hv, dk, dv = 1, 7, 2, 4, 4, 4
    q = rng.standard_normal((b, t, hk, dk)).astype(np.float32)
    k = rng.standard_normal((b, t, hk, dk)).astype(np.float32)
    v = rng.standard_normal((b, t, hv, dv)).astype(np.float32)
    g = -rng.random((b, t, hv)).astype(np.float32)
    beta = rng.random((b, t, hv)).astype(np.float32)

    out_rec, state_rec = modeling.torch_recurrent_gated_delta_rule(
        torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v),
        g=torch.from_numpy(g), beta=torch.from_numpy(beta),
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    out_chunk, state_chunk = modeling.torch_chunk_gated_delta_rule(
        torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v),
        g=torch.from_numpy(g), beta=torch.from_numpy(beta),
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)

    # gdn_qk and gdn_recurrent take [T, H, D]: the batch-0 slices without a transpose
    q2, k2 = ops.gdn_qk(q[0], k[0], hv)
    out_ref, state_ref = ops.gdn_recurrent(
        np.zeros((hv, dk, dv)), q2, k2, v[0], g[0].astype(np.float64),
        beta[0].astype(np.float64))
    assert _rel(out_rec.numpy()[0], out_ref) <= 1e-5
    assert _rel(state_rec.numpy()[0], state_ref) <= 1e-5
    assert _rel(out_chunk.numpy()[0], out_ref) <= 1e-5
    assert _rel(state_chunk.numpy()[0], state_ref) <= 1e-5


def test_official_selection_and_ngram_ids(oracle_stack, art):
    torch = oracle_stack["torch"]
    modeling = oracle_stack["modeling"]
    spec = art["spec"]
    weights = _open_weights(art)
    try:
        ratio, budget = spec.indexer_ratio, spec.indexer_budget
        t = len(MODEL_PROMPT)
        rng = np.random.default_rng(2)
        di, hi = spec.indexer_head_dim, spec.indexer_heads
        q = rng.standard_normal((1, t, hi, di)).astype(np.float64)
        groups = t // ratio
        keys = rng.standard_normal((1, groups, di)).astype(np.float64)
        scores = np.empty((1, t, groups))
        for i in range(t):
            scores[0, i] = ops.indexer_scores(q[0, i], keys[0])
        scores_t = torch.from_numpy(scores.astype(np.float32))
        from transformers.masking_utils import create_compression_mask
        config = oracle_stack["Qwen4MoeTextConfig"](**hf_text_config(spec))
        # the real mask for one unpadded sequence (inputs_embeds [1, t, hidden],
        # attention_mask None): right-aligned cumulative valid-token counts, what
        # select_compression_indices consumes (assumption A4 against the 5.26.0 code)
        counts = create_compression_mask(config=config,
                                         inputs_embeds=torch.zeros((1, t, config.hidden_size)),
                                         attention_mask=None)
        counts = torch.atleast_2d(counts).reshape(1, -1)
        topk = modeling.select_compression_indices(scores_t, counts, budget,
                                                   group_size=ratio)
        for p in range(t):
            want = set(ops.select_tokens(p, scores[0, p], ratio, budget).tolist())
            got = set(int(v) for v in topk[0, p].tolist()) - {-1}
            assert got == want, f"query {p}: {sorted(got)} != {sorted(want)}"

        module = modeling.Qwen4MoeTextNGramEmbedding(config, spec.ple_embed_dim,
                                                     spec.ple_layer, ple_layer_index=0)
        state = {name.split("ple_embedding.")[-1]: torch.from_numpy(np.ascontiguousarray(array))
                 for name, array in iter_oracle_state(weights, table=True)
                 if f"layers.{spec.ple_layer}.ple.ple_embedding" in name}
        module.load_state_dict(state, strict=True)
        ids = torch.tensor([MODEL_PROMPT], dtype=torch.long)
        embedded = module(ids, cache=None)[0].detach().numpy().astype(np.float64)
        buffers = weights.hash_buffers()
        hasher = NgramHasher.from_buffers(buffers["layer_multipliers"],
                                          buffers["ngram_heads_vocab_sizes"],
                                          buffers["ngram_heads_offsets"], spec.ngram_eos)
        hasher_ids = hasher.ids([spec.ngram_eos] * (spec.ngram_size - 1), MODEL_PROMPT)
        rows = weights.ngram_rows(hasher_ids.reshape(-1)).reshape(
            t, spec.ngram_heads * spec.ngram_row_values)
        assert _rel(embedded, rows) <= 1e-6
    finally:
        weights.close()

"""Qwen4-35B-A3B spec: pure-python checks against the vendored checkpoint metadata, no weights needed.

Every number of the spec was read from the official bf16 checkpoint (config, safetensors headers, the
three stored n-gram buffers) or computed from that geometry. The tests rebuild each one from the
vendored files so the spec, the metadata folder and the arithmetic of the memory plan cannot drift
apart."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from slotstream_spark.model.families import FAMILIES, QWEN4
from slotstream_spark.model.families import qwen4
from slotstream_spark.model.ngram_hash import NgramHasher

META = Path(__file__).resolve().parents[3] / "third_party" / "qwen4-35b-a3b-metadata"
GIB = 1 << 30
USABLE = 74 * GIB       # the DM12 ceiling once the 12 GiB floor is left out (familias-dm6-dm12-coexistence.md)


def _config():
    return json.loads((META / "config.json").read_text())["text_config"]


def _tensors():
    return list(csv.DictReader((META / "tensors.csv").open()))


def _official_buffers(base, heads, vocab, seed):
    """The stored n-gram buffers rebuilt from the formulas of the official modeling file, without the
    repo's hasher: splitmix64 with the seed, the primes after `base`, the running offsets."""
    gamma, m1, m2, mask = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, (1 << 64) - 1

    def splitmix(v):
        v = (v + gamma) & mask
        v = ((v ^ (v >> 30)) * m1) & mask
        v = ((v ^ (v >> 27)) * m2) & mask
        return (v ^ (v >> 31)) & mask

    sizes, prime = [], base
    for _ in range(heads):
        prime += 1
        while prime % 2 == 0 or any(prime % d == 0 for d in range(3, math.isqrt(prime) + 1, 2)):
            prime += 1
        sizes.append(prime)
    half = max(1, (((1 << 63) - 1) // vocab) // 2)
    multipliers = [2 * (splitmix((seed + gamma * (i + 1)) & mask) % half) + 1 for i in range(3)]
    offsets, off = [], 0
    for size in sizes:
        offsets.append(off)
        off += size
    return multipliers, sizes, offsets


def _hasher():
    return NgramHasher.from_buffers(QWEN4.ngram_multipliers, QWEN4.ngram_head_sizes,
                                    QWEN4.ngram_head_offsets, QWEN4.ngram_eos)


def _render(messages, **kwargs):
    """The compat template rendered the way the repo's `Tokenizer` does, after dropping its `generation`
    blocks: that tag is a transformers extension and jinja2 alone does not know it."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)

    source = (META / "tokenizer-compat" / "chat_template.jinja").read_text()
    source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", source)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = json.dumps
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source).render(messages=messages, add_generation_prompt=True,
                                          add_vision_id=False, **kwargs)


def test_layer_map_and_attention_split():
    assert QWEN4.num_layers == 40 and QWEN4.dense_layers == ()
    assert QWEN4.moe_layers == tuple(range(40)) and QWEN4.pool_layer_map == tuple(range(40))
    assert QWEN4.attn_layers == tuple(range(3, 40, 4)) and len(QWEN4.attn_layers) == 10
    assert QWEN4.attn_layers[-1] == 39, "the last layer is sparse attention"
    assert len(QWEN4.gdn_layers) == 30 and set(QWEN4.attn_layers).isdisjoint(QWEN4.gdn_layers)
    assert QWEN4.ple_layer == 1 and 1 in QWEN4.gdn_layers
    assert QWEN4.model_to_pool(0) == 0 and QWEN4.pool_to_model(39) == 39
    assert QWEN4.mtp_layers == 1 and "mtp." in QWEN4.excluded_prefixes and "model.visual." in QWEN4.excluded_prefixes


def test_config_json_agrees_with_the_spec():
    cfg = _config()
    assert cfg["hidden_size"] == QWEN4.hidden_size == 2048
    assert cfg["num_hidden_layers"] == QWEN4.num_layers
    assert set(cfg["layer_types"]) == {"linear_attention", "full_attention"}
    assert tuple(i for i, t in enumerate(cfg["layer_types"]) if t == "full_attention") == QWEN4.attn_layers
    assert cfg["num_experts"] == QWEN4.num_experts == 256 and cfg["num_experts_per_tok"] == QWEN4.top_k == 8
    assert cfg["moe_intermediate_size"] == QWEN4.moe_intermediate == 512
    assert cfg["shared_expert_intermediate_size"] == QWEN4.shared_expert_intermediate == 512
    assert cfg["num_attention_heads"] == QWEN4.num_attention_heads == 16
    assert cfg["num_key_value_heads"] == QWEN4.num_key_value_heads == 2
    assert cfg["head_dim"] == QWEN4.head_dim == 256
    assert cfg["partial_rotary_factor"] * cfg["head_dim"] == QWEN4.rotary_dim == 64
    rope = cfg["rope_parameters"]
    assert rope["rope_theta"] == QWEN4.rope_theta == 10_000_000 and rope["rope_type"] == "default"
    assert cfg["rms_norm_eps"] == QWEN4.rms_norm_eps == 1e-6, "Qwen4 needs 1e-6, not the 1e-5 of backend_ops"
    assert cfg["output_gate_type"] == QWEN4.gdn_output_gate == "sigmoid"
    assert cfg["hc_count"] == QWEN4.hc_count == 4 and cfg["hc_lowrank"] == QWEN4.hc_lowrank == 256
    assert cfg["vocab_size"] == QWEN4.vocab_size == 248_320
    assert cfg["max_position_embeddings"] == QWEN4.max_positions == 1_048_576
    assert cfg["tie_word_embeddings"] is False
    assert cfg["linear_num_key_heads"] == QWEN4.gdn_key_heads
    assert cfg["linear_num_value_heads"] == QWEN4.gdn_value_heads
    assert cfg["linear_key_head_dim"] == QWEN4.gdn_key_dim and cfg["linear_value_head_dim"] == QWEN4.gdn_value_dim
    assert cfg["linear_conv_kernel_dim"] == QWEN4.conv_kernel
    assert cfg["mamba_ssm_dtype"] == QWEN4.gdn_state_dtype
    assert cfg["indexer_n_heads"] == QWEN4.indexer_heads and cfg["indexer_head_dim"] == QWEN4.indexer_head_dim
    assert cfg["indexer_kv_heads"] == QWEN4.indexer_kv_heads and cfg["indexer_compress_ratio"] == QWEN4.indexer_ratio
    assert cfg["indexer_budget"] == QWEN4.indexer_budget == 2048
    assert [i - 1 for i in cfg["ple_layer_ids"]] == [QWEN4.ple_layer], "`ple_layer_ids` is 1-based"
    assert cfg["ple_embed_dim"] == QWEN4.ple_embed_dim and cfg["ple_conv_kernel_size"] == QWEN4.ple_conv_kernel
    assert cfg["ngram_size"] == QWEN4.ngram_size and cfg["heads_per_ngram"] == QWEN4.heads_per_ngram
    assert cfg["ngram_vocab_size_base"] == QWEN4.ngram_vocab_size_base == 10_000_000, "not the Qwen3.8 base"
    assert cfg["make_ngram_vocab_size_divisible_by"] == QWEN4.ngram_divisor == 512
    assert cfg["split_ngram_parts"] == QWEN4.ngram_parts == 128


def test_record_layout_matches_the_checkpoint_shapes():
    rows = _tensors()
    by_name = {r["name"]: r for r in rows}
    assert by_name["model.language_model.layers.5.mlp.experts.gate_up_proj"]["shape"] == "256x1024x2048"
    assert by_name["model.language_model.layers.5.mlp.experts.down_proj"]["shape"] == "256x2048x512"
    rec = QWEN4.expert_record
    assert rec.bytes_total == 2_555_904 and rec.blocks == 624 and len(rec.pieces) == 9
    for name, off, ln in rec.pieces:
        assert off % 4096 == 0 and ln % 4096 == 0, name
    assert rec.piece("gate", "weight") == (0, 786_432)
    assert rec.piece("gate", "scales") == (786_432, 32_768)
    assert rec.piece("up", "weight") == (851_968, 786_432)
    assert rec.piece("down", "weight") == (1_703_936, 786_432)
    assert rec.piece("down", "biases") == (2_523_136, 32_768)
    assert QWEN4.records_per_chunk(GIB) == 420 and 420 * 24 < 10_240 <= 420 * 25
    assert 10_240 * rec.bytes_total == 26_172_456_960
    eight = qwen4.expert_record_layout(8)
    assert eight.bytes_total == 3_342_336 and eight.blocks == 816
    assert GIB // eight.bytes_total == 321 and 321 * 31 < 10_240 <= 321 * 32
    for bits in (4, 6, 8):
        layout = qwen4.expert_record_layout(bits)     # the layout constructor refuses a misaligned piece
        assert layout.blocks * 4096 == layout.bytes_total


def test_moe_router_and_norm_policy():
    assert QWEN4.family == "qwen4" and FAMILIES["qwen4"] is QWEN4 and FAMILIES["step37"] is not QWEN4
    assert QWEN4.residents_bits == 8 and QWEN4.experts_bits == 6 and QWEN4.ngram_bits == 6
    assert QWEN4.ngram_policy == "resident" and QWEN4.group_size == 64
    assert QWEN4.router_activation == "softmax" and QWEN4.router_fp32
    assert not QWEN4.router_bias and QWEN4.router_scaling == 1.0 and QWEN4.router_norm_topk_prob
    assert QWEN4.router_score_dtype == "bfloat16", "the routing weights go back to bf16 before they scale the experts"
    assert QWEN4.swiglu_limit_experts == 0.0 and QWEN4.swiglu_limit_shared == 0.0, "no clamp in any layer"
    assert QWEN4.rmsnorm_convention == "official_plus_one" and not QWEN4.gated_norm_plus_one
    assert QWEN4.final_norm is False and QWEN4.attn_gate
    assert QWEN4.checkpoint_revision == qwen4.CHECKPOINT_REVISION
    assert (META / "REVISION").read_text().split()[1] == QWEN4.checkpoint_revision


def test_ngram_table_layout_and_stored_buffers():
    stored = json.loads((META / "ngram_buffers.json").read_text())
    assert tuple(stored["layer_multipliers"]["values"]) == QWEN4.ngram_multipliers
    assert tuple(stored["ngram_heads_vocab_sizes"]["values"]) == QWEN4.ngram_head_sizes
    assert tuple(stored["ngram_heads_offsets"]["values"]) == QWEN4.ngram_head_offsets
    rebuilt = _official_buffers(QWEN4.ngram_vocab_size_base, QWEN4.ngram_heads, QWEN4.vocab_size, QWEN4.ngram_seed)
    assert rebuilt == (list(QWEN4.ngram_multipliers), list(QWEN4.ngram_head_sizes), list(QWEN4.ngram_head_offsets))
    assert QWEN4.ngram_heads == 16 and QWEN4.ngram_head_sizes[0] == 10_000_019
    assert sum(QWEN4.ngram_head_sizes) == 160_003_086
    assert QWEN4.ngram_rows == 160_003_584 and QWEN4.ngram_rows % QWEN4.ngram_divisor == 0
    assert QWEN4.ngram_rows_per_shard == 1_250_028 and QWEN4.ngram_row_values == 128
    shards = [r for r in _tensors() if r["category"] == "ngram_table"]
    assert len(shards) == QWEN4.ngram_parts and {r["shape"] for r in shards} == {"1250028x128"}
    buffers = {r["name"].rsplit(".", 1)[-1]: r for r in _tensors() if r["dtype"] == "I64"}
    for key in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
        assert int(buffers[key]["numel"]) == len(stored[key]["values"])
        assert int(buffers[key]["file_offset"]) == stored[key]["file_offset"]
    assert QWEN4.ngram_rows * QWEN4.ngram_row_values == 20_480_458_752
    assert QWEN4.ngram_eos == 248_044 and QWEN4.eos_ids == (248_046, 248_044), "the hash EOS is not the stop list"


def test_ngram_hasher_with_the_qwen4_buffers():
    hasher = _hasher()
    assert hasher.total_rows == 160_003_086 and hasher.heads == 16
    seeded = NgramHasher.from_seed(vocab_size=QWEN4.vocab_size, seed=QWEN4.ngram_seed,
                                   ngram_vocab_size_base=QWEN4.ngram_vocab_size_base, eos=QWEN4.ngram_eos)
    assert seeded.sizes.tolist() == list(QWEN4.ngram_head_sizes)
    assert seeded.offs.tolist() == list(QWEN4.ngram_head_offsets)
    assert seeded.mult.tolist() == list(QWEN4.ngram_multipliers)

    def ids(ctx, new):
        return hasher.ids(ctx, new).tolist()

    # an EOS opens a segment: the id of the second token after it no longer sees what came before
    assert ids([5, 6], [QWEN4.ngram_eos, 7, 8])[-1] == ids([999, 999], [QWEN4.ngram_eos, 7, 8])[-1]
    assert ids([5, 6], [QWEN4.ngram_eos, 7, 8])[0] != ids([999, 999], [QWEN4.ngram_eos, 7, 8])[0]
    # a decoded token gets the same id whether its context arrived in this call or the previous one
    full = ids([QWEN4.ngram_eos, QWEN4.ngram_eos], [5, 6, 7, 8])
    assert ids([5, 6], [7, 8]) == full[2:]
    assert ids([QWEN4.ngram_eos, QWEN4.ngram_eos], [5, 6]) == full[:2]
    assert all(0 <= value < QWEN4.ngram_rows for row in full for value in row)


def test_known_gap_ngram_hasher_pads_to_the_qwen3_8_divisor():
    """`NgramHasher` pads the table to a multiple of its shard count (128), which is also the Qwen3.8 divisor.
    Qwen4 pads to 512, so until the hasher takes the divisor as a parameter its shard map is wrong from
    id 1,250,025 on. Flip this test when that parameter exists."""
    hasher = _hasher()
    assert hasher.padded_rows == 160_003_200 and hasher.rows_per_shard == 1_250_025
    assert hasher.rows_per_shard != QWEN4.ngram_rows_per_shard
    assert hasher.shard_row(1_250_025) == (1, 0)
    assert divmod(1_250_025, QWEN4.ngram_rows_per_shard) == (0, 1_250_025), "where the checkpoint keeps that row"
    assert divmod(1_250_028, QWEN4.ngram_rows_per_shard) == (1, 0)
    assert divmod(160_003_583, QWEN4.ngram_rows_per_shard) == (127, 1_250_027), "the last row of the last shard"


def test_tokenizer_tokens_and_generation_settings():
    added = json.loads((META / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    tokens = {int(k): v["content"] for k, v in added.items()}
    assert tokens[QWEN4.bos_token] == "<|endoftext|>" and tokens[QWEN4.ngram_eos] == "<|endoftext|>"
    assert tokens[QWEN4.im_start_token] == "<|im_start|>" and tokens[QWEN4.im_end_token] == "<|im_end|>"
    assert [tokens[i] for i in QWEN4.think_tokens] == ["<think>", "</think>"]
    assert [tokens[i] for i in QWEN4.tool_call_tokens] == ["<tool_call>", "</tool_call>"]
    assert [tokens[i] for i in QWEN4.tool_response_tokens] == ["<tool_response>", "</tool_response>"]
    generation = json.loads((META / "generation_config.json").read_text())
    assert tuple(generation["eos_token_id"]) == QWEN4.eos_ids and generation["pad_token_id"] == QWEN4.bos_token
    assert generation["bos_token_id"] == QWEN4.bos_token


def test_chat_template_renders_the_frozen_format():
    raw = (META / "tokenizer-compat" / "chat_template.jinja").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == QWEN4.chat_template_sha256
    user = "<|im_start|>user\nhi<|im_end|>\n"
    prompt = _render([{"role": "user", "content": "hi"}], reasoning_effort="high")
    assert prompt == qwen4.SYSTEM_PREFIX.format(effort="high") + "<|im_end|>\n" + user + qwen4.GENERATION_PROMPT
    no_think = _render([{"role": "user", "content": "hi"}], reasoning_effort="off")
    assert no_think == (qwen4.SYSTEM_PREFIX.format(effort="off") + "<|im_end|>\n" + user
                        + qwen4.GENERATION_PROMPT_NO_THINK)
    default = _render([{"role": "user", "content": "hi"}])
    assert default == prompt, "the compat default with `enable_thinking` unset is the model default, high"
    call = "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {"a": "1"}}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "42"}]
    tool = _render(history, reasoning_effort="high")
    assert "<|im_start|>assistant\n<think></think>" + call + "<|im_end|>\n" in tool
    assert qwen4.TOOL_RESULT_BLOCK.format(content="42") in tool
    schema = {"type": "function", "function": {"name": "f", "parameters": {}}}
    with_tools = _render([{"role": "user", "content": "hi"}], tools=[schema], reasoning_effort="high")
    assert with_tools.startswith(qwen4.SYSTEM_PREFIX.format(effort="high") + "\n\n# Tools\n\n")
    assert "<tools>\n" + json.dumps(schema) + "\n</tools>\n" in with_tools
    assert QWEN4.reasoning_efforts == ("xhigh", "high", "low", "off") and QWEN4.reasoning_effort_default == "high"


def test_parameter_counts_reconcile_with_the_tensor_table():
    counts = qwen4.parameter_counts()
    assert counts == {
        "routed_experts": 32_212_254_720, "ngram_table": 20_480_458_752, "embed": 1_017_118_720,
        "hyper_connection": 343_023_616, "gdn": 1_011_553_920, "attention": 285_744_640,
        "shared_expert": 125_911_040, "router": 20_971_520, "ple": 21_028_864}
    assert qwen4.resident_parameters() == 2_825_352_320 and qwen4.raw_bf16_parameters() == 39_810_176
    rows = _tensors()
    assert len(rows) == 1_466 and len({r["name"] for r in rows}) == 1_466
    numel, byte_count = {}, {}
    for r in rows:
        cls = qwen4.storage_class(r["name"])
        numel[cls] = numel.get(cls, 0) + int(r["numel"])
        byte_count[cls] = byte_count.get(cls, 0) + int(r["bytes"])
    assert numel == {"routed_experts": 32_212_254_720, "ngram_table": 20_480_458_752, "affine": 2_785_542_144,
                     "raw_bf16": 39_810_176, "ngram_buffers": 35, "excluded": 1_305_196_016}
    assert numel["affine"] + numel["raw_bf16"] == qwen4.resident_parameters()
    assert numel["routed_experts"] == counts["routed_experts"] and numel["ngram_table"] == counts["ngram_table"]
    served = sum(v for k, v in numel.items() if k != "excluded")
    assert served == 55_518_065_827, "the text model, the 35 int64 values included"
    assert sum(byte_count.values()) == 113_646_523_896
    assert byte_count["ngram_buffers"] == 280 and sum(byte_count.values()) - 280 == 2 * (sum(numel.values()) - 35)
    assert byte_count["excluded"] == 2 * (446_571_248 + 858_624_768), "vision tower and the MTP layer"
    assert qwen4.resident_bytes() == numel["affine"] * 17 // 16 + 2 * numel["raw_bf16"] == 3_039_258_880


def test_memory_plan_under_the_dm12_ceiling():
    assert qwen4.gdn_state_bytes() == 62_914_560 and qwen4.conv_state_bytes() == 1_622_016
    assert qwen4.kv_bytes_per_position() == 20_480 and qwen4.indexer_bytes(32_768) == 20_971_520
    rows = QWEN4.ngram_rows
    assert qwen4.ngram_row_bytes(16) == 256 and qwen4.ngram_row_bytes(8) == 136
    assert qwen4.ngram_row_bytes(6) == 104 and qwen4.ngram_row_bytes(4) == 72 and qwen4.ngram_row_bytes(4, 32) == 80
    assert qwen4.ngram_table_bytes(16) == rows * 256 == 40_960_917_504
    assert qwen4.ngram_table_bytes(6) == rows * 104 == 16_640_372_736
    plan = qwen4.pool_chunks(USABLE)
    assert plan["record_bytes"] == 2_555_904 and plan["records_per_chunk"] == 420
    assert plan["fixed_bytes"] == 10_238_306_560, "residents, states, caches at 32K and the 6 GiB allowance"
    assert plan["chunks"] == 25 and plan["slots"] == 10_500 and plan["all_experts_resident"]
    assert plan["need_bytes"] == 53_722_224_896 and plan["spare_bytes"] == USABLE - plan["need_bytes"]
    # what each (table, experts) pair needs under the same fixed terms: fixed + table + whole chunks
    fixed, chunk, six, eight = 10_238_306_560, GIB, 16_640_372_736, 21_760_487_424
    expected = {(16, 6): (25, fixed + rows * 256 + 25 * chunk), (8, 6): (25, fixed + eight + 25 * chunk),
                (6, 6): (25, fixed + six + 25 * chunk), (4, 6): (25, fixed + rows * 72 + 25 * chunk),
                (6, 8): (32, fixed + six + 32 * chunk), (8, 8): (32, fixed + eight + 32 * chunk)}
    for (ngram_bits, expert_bits), (chunks, need) in expected.items():
        got = qwen4.pool_chunks(USABLE, ngram_bits, expert_bits)
        assert (got["chunks"], got["need_bytes"]) == (chunks, need), (ngram_bits, expert_bits)
        assert got["all_experts_resident"]
    bf16 = qwen4.pool_chunks(USABLE, 16, 6)       # the bf16 table barely fits: 1.32 GiB left
    assert bf16["spare_bytes"] == USABLE - fixed - rows * 256 - 25 * chunk == 1_414_125_312
    # a tighter window: the table decides how much is left for experts
    assert qwen4.pool_chunks(40 * GIB, 16, 6)["chunks"] == 0
    assert qwen4.pool_chunks(40 * GIB, 6, 6)["chunks"] == 14, "40 GiB - fixed - 6-bit table leaves 14.97 chunks"
    assert qwen4.pool_chunks(40 * GIB, 4, 6)["slots"] == 19 * 420
    assert qwen4.pool_chunks(60 * GIB, 16, 6)["slots"] == 12 * 420
    assert qwen4.pool_chunks(60 * GIB, 6, 6)["all_experts_resident"]
    # the 4-bit record must never stand in for the 6-bit one
    assert qwen4.expert_record_layout(4).bytes_total == 1_769_472 and GIB // 1_769_472 == 606
    assert plan["records_per_chunk"] == 420 != 606

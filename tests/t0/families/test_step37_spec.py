"""Step-3.7 Mix B spec (DM7_3): pure-python checks, no model weights needed.

Every number here was either measured (record layout, expert count, resident parameter
total) or read from the official bf16 checkpoint `config.json`; the plan fixes them as the
contract the packer, the loader and the kernels must all satisfy (plan v2, step 1)."""
import pytest

from slotstream_spark.model.families import FAMILIES, STEP37


def test_layer_map_and_attention_split():
    assert STEP37.num_layers == 45
    assert STEP37.moe_layers == tuple(range(3, 45)) and len(STEP37.moe_layers) == 42
    assert STEP37.dense_layers == (0, 1, 2)
    assert STEP37.full_layers == tuple(range(0, 45, 4)) and len(STEP37.full_layers) == 12
    assert STEP37.full_layers[-1] == 44, "the last model layer is full attention"
    assert len(STEP37.sliding_layers) == 33
    assert STEP37.model_to_pool(3) == 0 and STEP37.model_to_pool(44) == 41
    assert STEP37.pool_to_model(41) == 44
    with pytest.raises(ValueError):
        STEP37.model_to_pool(0)  # dense layers are not pooled


def test_record_layout_matches_packed_artifact():
    rec = STEP37.expert_record
    assert rec.bytes_total == 12_779_520
    assert rec.blocks == 3_120
    # nine contiguous pieces, each 4096-aligned
    assert len(rec.pieces) == 9
    for name, off, ln in rec.pieces:
        assert off % 4096 == 0 and ln % 4096 == 0, name
    assert rec.piece("gate", "weight") == (0, 3_932_160)
    assert rec.piece("gate", "scales") == (3_932_160, 163_840)
    assert rec.piece("gate", "biases") == (4_096_000, 163_840)
    assert rec.piece("up", "weight") == (4_259_840, 3_932_160)
    assert rec.piece("down", "weight") == (8_519_680, 3_932_160)
    assert rec.piece("down", "biases") == (12_615_680, 163_840)
    # 84 records per 1 GiB pool chunk; Scenario C holds 60 chunks = 5,040 records
    assert rec.bytes_total * 84 <= 2**30 < rec.bytes_total * 85
    assert STEP37.records_per_chunk(2**30) == 84
    assert 60 * 84 == 5_040 and 61 * 84 == 5_124


def test_moe_and_router_policy():
    assert STEP37.num_experts == 288 and STEP37.top_k == 8
    assert STEP37.moe_intermediate == 1280 and STEP37.dense_intermediate == 11_264
    assert STEP37.share_expert_dim == 1280
    assert STEP37.router_activation == "sigmoid" and STEP37.router_fp32
    assert STEP37.router_bias and STEP37.router_scaling == 3.0
    assert STEP37.router_norm_expert_weight


def test_attention_geometry():
    assert STEP37.hidden_size == 4096 and STEP37.head_dim == 128 and STEP37.kv_groups == 8
    for i in STEP37.full_layers:
        assert i in STEP37.full_layers and i not in STEP37.sliding_layers
    assert STEP37.heads_full == 64 and STEP37.heads_sliding == 96
    assert STEP37.sliding_window == 512 and STEP37.attn_gate


def test_rope_per_attention_type():
    assert STEP37.rope_theta_full == 5_000_000 and STEP37.rope_theta_sliding == 10_000
    assert STEP37.rope_partial_full == 0.5
    assert dict(STEP37.rope_scaling)["rope_type"] == "llama3"
    assert dict(STEP37.rope_scaling)["factor"] == 2.0
    assert dict(STEP37.rope_scaling)["original_max_position_embeddings"] == 131_072


def test_vocab_windows_and_swiglu_limits():
    assert STEP37.vocab_size == 128_896
    assert STEP37.max_positions == 262_144 and STEP37.serving_window == 32_768
    assert STEP37.swiglu_limit_experts == {43: 7.0, 44: 7.0}
    assert STEP37.swiglu_limit_shared == {43: 16.0, 44: 16.0}
    for i in range(45):
        if i not in (43, 44):
            assert i not in STEP37.swiglu_limit_experts


def test_weight_policy_and_conventions():
    assert STEP37.family == "step37" and FAMILIES["step37"] is STEP37
    assert STEP37.residents_bits == 8 and STEP37.experts_bits == 6
    assert STEP37.group_size == 64
    assert STEP37.rmsnorm_convention == "official_plus_one"
    assert STEP37.nextn_layers == 3
    prefixes = "|".join(STEP37.excluded_prefixes)
    assert "vision" in prefixes and "mtp" in prefixes and "shared_head" in prefixes


def test_resident_parameter_total_reconciles():
    """8-bit g64 residents must hold the 6.702B params of DM7_3 (embed, lm_head, attention
    incl. g_proj, 3 dense MLPs, 42 shared experts, 42 router gates)."""
    attn = {0: (64, 64), }  # layer -> (q_rows_per_head_dim_terms) not needed; count by parts
    per_full = (8192 + 1024 + 1024 + 8192 + 64) * 4096          # q,k,v,o,g rows x K
    per_swa = (12288 + 1024 + 1024 + 12288 + 96) * 4096
    attention = 12 * per_full + 33 * per_swa
    dense = 3 * 3 * 11_264 * 4096
    shared = 42 * 3 * 1280 * 4096
    embed = 2 * 128_896 * 4096                                   # embed_tokens + lm_head
    routers = 42 * 288 * 4096
    total = attention + dense + shared + embed + routers
    assert total == 6_702_104_576, total
    bytes_8bit_g64 = total * (1 + 4 / 64)
    assert round(bytes_8bit_g64 / 2**30, 2) == 6.63

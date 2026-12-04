"""Step-3.7-Flash family spec (DM7_3 Mix B: 8-bit g64 residents, 6-bit g64 routed experts).

Geometry and policy below were extracted from the official bf16 checkpoint `config.json`
(`text_config`, rev 5f6244077ac62e04eec3f320501ff8c2b293373a) and cross-checked against
`modeling_step3p7.py`; the record layout matches the S0 spike kernels and the packed
artifact (`familias-step-h3-pack.md`).  Facts the spec freezes that used to be scattered:

- 45 decoder layers; the 3 MTP layers and the vision tower of the checkpoint are excluded.
- Attention type is NOT simple alternation: full attention sits every 4th layer
  (0, 4, ..., 44 -> 12 full layers, the last model layer included), everything else is
  sliding with window 512.  Full layers use 64 query heads, sliding layers 96; both share
  8 KV groups and head_dim 128, and both carry the per-head attention gate (`g_proj`).
- RoPE: full = theta 5,000,000 with partial rotation 0.5 and llama3 scaling (factor 2.0,
  original 131,072, low 1.0, high 32.0); sliding = theta 10,000, full rotation, WITH the
  same llama3 scaling (verified against the official Step3p7RotaryEmbedding: the sliding
  inv_freq is the llama3-smoothed theta-10000 table - ratio 0.736 in the mid band - even
  though the yarn_only_types code path reads as if sliding were un-scaled).
- Router (the official `router_bias_func`, the `use_moe_router_bias` path): sigmoid of the
  gate logits in fp32, SELECTION by (probability + bias) - the per-expert bias rides on the
  probability, never on the logits - then the selected raw probabilities are renormalised
  over the top-8 only (no normalisation over all experts) and scaled by 3.0.
- SwiGLU clamps are layer-dependent: 7.0 on expert MLPs and 16.0 on the shared expert,
  but only in model layers 43 and 44.
- Weight policy (DM7_3): residents 8-bit g64, routed experts 6-bit g64, RMSNorm weights
  stored in the official convention (the layer computes `weight + 1`; community MLX
  checkpoints pre-add it and must be normalised before comparison).
"""
from slotstream_spark.model.spec import ExpertRecordLayout, ModelSpec

# --- geometry -------------------------------------------------------------
_FULL = tuple(range(0, 45, 4))                      # 12 layers: 0, 4, ..., 44
_SLIDING = tuple(i for i in range(45) if i not in _FULL)
_MOE = tuple(range(3, 45))                          # 42 MoE layers
_DENSE = (0, 1, 2)

_HIDDEN = 4096
_MOE_INTER = 1280
_EXPERTS = 288
_TOPK = 8

# --- expert record (6-bit g64, bf16 scales/biases, no padding) -------------
def _proj_bytes(rows: int, kdim: int, groups: int) -> tuple:
    """(weight, scales, biases) byte sizes of one projection of one expert."""
    return (rows * kdim * 6 // 8, rows * groups * 2, rows * groups * 2)


def _record_layout() -> ExpertRecordLayout:
    pieces = []
    off = 0
    for proj, rows, kdim, groups in (
        ("gate", 1280, 4096, 64),
        ("up", 1280, 4096, 64),
        ("down", 4096, 1280, 20),
    ):
        w, s, b = _proj_bytes(rows, kdim, groups)
        for kind, ln in (("weight", w), ("scales", s), ("biases", b)):
            pieces.append((f"{proj}.{kind}", off, ln))
            off += ln
    total = off
    assert total == 12_779_520 and total % 4096 == 0, total
    return ExpertRecordLayout(bytes_total=total, alignment=4096, pieces=tuple(pieces))


STEP37 = ModelSpec(
    family="step37",
    hidden_size=_HIDDEN,
    num_layers=45,
    dense_layers=_DENSE,
    moe_layers=_MOE,
    num_experts=_EXPERTS,
    top_k=_TOPK,
    moe_intermediate=_MOE_INTER,
    dense_intermediate=11264,
    share_expert_dim=1280,
    vocab_size=128_896,
    full_layers=_FULL,
    sliding_layers=_SLIDING,
    heads_full=64,
    heads_sliding=96,
    kv_groups=8,
    head_dim=128,
    sliding_window=512,
    rope_theta_full=5_000_000,
    rope_theta_sliding=10_000,
    rope_partial_full=0.5,
    rope_scaling=(("rope_type", "llama3"), ("factor", 2.0),
                 ("original_max_position_embeddings", 131_072),
                 ("low_freq_factor", 1.0), ("high_freq_factor", 32.0)),
    swiglu_limit_experts={43: 7.0, 44: 7.0},
    swiglu_limit_shared={43: 16.0, 44: 16.0},
    router_activation="sigmoid",
    router_bias=True,
    router_fp32=True,
    router_scaling=3.0,
    router_norm_expert_weight=True,
    attn_gate=True,
    max_positions=262_144,
    serving_window=32_768,
    residents_bits=8,
    experts_bits=6,
    group_size=64,
    rmsnorm_convention="official_plus_one",
    expert_record=_record_layout(),
    pool_layer_map=tuple(_MOE),
    excluded_prefixes=("vision", "mtp", "eh_proj", "enorm", "hnorm", "shared_head"),
    nextn_layers=3,
)

FAMILIES = {"step37": STEP37}

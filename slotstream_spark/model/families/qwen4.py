"""Qwen4-35B-A3B family spec: geometry frozen from the official checkpoint, weight policy proposed.

The geometry was read from the official bf16 checkpoint `config.json` and the safetensors headers of
revision 849378c8db0d4537b7c6731738147378729d8920 (`third_party/qwen4-35b-a3b-metadata/`) and
cross-checked against the transformers 5.26.0 modeling of `qwen4_moe`
(`third_party/transformers-5.26.0-qwen4_moe/`). The weight policy (`residents_bits`, `experts_bits`,
`ngram_bits`, `ngram_policy`) is a proposal until its decision record is approved. Facts the spec
freezes:

- 40 decoder layers, all MoE: 256 routed experts, top-8, plus one shared expert of the same
  intermediate size (512). The vision tower and the one MTP layer of the checkpoint are excluded.
- `layer_types` is 10 x (3 linear attention, 1 full attention). Gated DeltaNet sits in the 30 layers
  outside `attn_layers`; sparse attention with its indexer sits in `attn_layers` (3, 7, ..., 39).
- The text model is the Qwen3.8-Flash-Next one with other sizes (`familias-qwen4-reuse.md`).
- Router: softmax in fp32 over the bf16 logits, top-8, renormalised over the 8, cast back to bf16.
  No bias, no scale. The official path scales each expert's output by that bf16 weight and adds the
  outputs into a bf16 buffer in expert id order. The engine's kernels add in router rank order in
  fp32; `db/records/decisions/familias-qwen4-spec.md` records the difference.
- Norms: the ordinary RMSNorm computes `(1 + w) * x / rms` in fp32 with eps 1e-6. The gated norm at
  the GDN output multiplies by `w` with no `+1` and gates with a sigmoid (`output_gate_type`). The
  hyper-connection norms are grouped per stream (2048), like the PLE norms.
- The checkpoint stores every ordinary norm weight unfolded (`w`, not `1 + w`). The Qwen3.8
  consumers expect the folded weight: `reference_torch.rmsnorm` and `model/layers.py` multiply by
  the weight they receive, which must be `1 + w` computed in fp32 from the raw `w`
  (`1.0 + w.float()`, as the official modeling writes it), and `kernels/vendored.gemma_weight`
  subtracts 1 from a weight that an MLX conversion already folded. Each consumer gets its
  convention computed once in fp32; folding in bf16 rounds twice and loses weights near zero
  (`1 + w` in bf16 has a spacing of 2^-7 near 1). One golden per ordinary norm class must fail
  when the fold is done in bf16.
- `hidden_act` is silu in every place it is read: the expert and shared SwiGLU and the GDN conv.
  The PLE conv hardcodes `"silu"` instead of reading the field, and the GDN output gate takes
  `output_gate_type` first and only falls back to `hidden_act`.
- No final norm: the last hyper-connection mixer feeds `lm_head` directly.
- Text-only RoPE: theta 10,000,000 on the first 64 of 256 dims, rotate-half, no scaling, in the
  attention and in the indexer (64 of its 128 dims).
- The n-gram embedding (PLE) sits in decoder layer 1 (`ple_layer_ids: [2]` is 1-based). Its table is
  one embedding of 160,003,584 rows x 128 values, stored as 128 shards of 1,250,028 rows. The hash
  resets its context on EOS 248044; generation stops on 248046 or 248044.
- Expert records: gate and up are `[512, 2048]`, down is `[2048, 512]`, the same nine pieces as a
  Step-3.7-Flash expert, every offset and length a multiple of 4096 at 4, 6 and 8 bits.
- Fused projections of the checkpoint, by output row: `q_proj` holds 16 blocks of 512 rows with 256
  of query then 256 of gate per head; `in_proj_qkv` is query (2048), key (2048), value (4096);
  `index_qk_proj` is the 4 query heads (512) then the key head (128); `gate_up_proj` is 512 gate
  rows then 512 up rows.
- Chat format: the reference encoder starts at `<|im_start|>` and never prepends a BOS. It keeps the
  reasoning of earlier assistant turns unless `preserve_thinking` is false; its default and the
  template's are true, and `server/template.py` never passes it. `generation_config.json` declares
  temperature 1.0, top-k 20 and top-p 0.95 with sampling on; `engine/sampler.py` defaults to 0.8,
  40 and 0.95.
"""
import re
from dataclasses import dataclass
from typing import Tuple

from slotstream_spark.model.spec import ExpertRecordLayout

CHECKPOINT_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

# --- geometry from config.json (text_config) --------------------------------
_LAYERS = 40
_ATTN = tuple(range(3, _LAYERS, 4))             # the `full_attention` entries of layer_types
_GDN = tuple(i for i in range(_LAYERS) if i not in _ATTN)
_PLE_LAYER = 1                                  # `ple_layer_ids` is 1-based: [2]
_HIDDEN = 2048
_HC_COUNT = 4
_HC_STREAM = _HIDDEN * _HC_COUNT                # 8192: the widened residual stream
_HC_RANK = 256
_HEADS = 16
_KV_HEADS = 2
_HEAD_DIM = 256
_ROTARY_DIM = 64
_ROPE_THETA = 10_000_000
_INDEX_HEADS = 4
_INDEX_DIM = 128
_INDEX_RATIO = 4
_GDN_KEY_HEADS = 16
_GDN_VALUE_HEADS = 32
_GDN_KEY_DIM = 128
_GDN_VALUE_DIM = 128
_GDN_CHANNELS = _GDN_VALUE_HEADS * _GDN_VALUE_DIM + 2 * _GDN_KEY_HEADS * _GDN_KEY_DIM   # 8192: v, q, k
_CONV_KERNEL = 4
_EXPERTS = 256
_TOPK = 8
_MOE_INTER = 512
_VOCAB = 248_320
_NGRAM_HEAD_SIZES = (10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141,
                     10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253,
                     10_000_261, 10_000_271, 10_000_303, 10_000_339)
_NGRAM_MULTIPLIERS = (23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071)

# --- proposed weight policy -------------------------------------------------
_GROUP = 64
_RESIDENT_BITS = 8
_EXPERT_BITS = 6
_NGRAM_BITS = 6
_CHUNK_BYTES = 1 << 30
# Design allowance, not a measurement: context, prefill transients of the GDN and sparse-attention
# chunk kernels, MoE workspaces and slack. The serving preflight replaces it with its own arithmetic.
_RUNTIME_BYTES = 6 << 30

# --- chat format (tokenizer-compat/chat_template.jinja) ----------------------
CHAT_TEMPLATE_SHA256 = "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"
REASONING_EFFORTS = ("xhigh", "high", "low", "off")
SYSTEM_PREFIX = "<|im_start|>system\nReasoning effort is set to {effort}."
TOOL_RESULT_BLOCK = "<|im_start|>tool\n{content}\n<|im_end|>\n"
GENERATION_PROMPT = "<|im_start|>assistant\n<think>"
GENERATION_PROMPT_NO_THINK = "<|im_start|>assistant\n<think></think>"
TOOL_CALL_BLOCK = "<tool_call>\n<function={name}>\n</function>\n</tool_call>"
TOOL_PARAMETER_BLOCK = "<parameter={key}>\n{value}\n</parameter>\n"

# Checkpoint tensors that the proposed policy keeps in bf16. The router gates, the shared-expert gate,
# the residual write gates (`block_inject_weight`, 80 tensors of 32,768 values), the GDN `in_proj_a`
# and `in_proj_b` and the indexer projection are the bf16 list the community card gives for the
# sibling model (`third_party/qwen38-flash-next-metadata/MODEL_CARD.md`). The token embedding joins
# them raw: at 8-bit g64 it saves 476,774,400 B of disk and nothing of RAM (both load paths end in
# the same bf16 resident), and raw it verifies byte for byte against the checkpoint and leaves the
# layer-0 input unrounded. The norms and the conv taps stay bf16 because no affine kernel in the
# repo handles them as 2-D weights. A name matches once its layer prefix is removed.
_LAYER_PREFIX = re.compile(r"^model\.language_model\.layers\.\d+\.")
_RAW_BF16_SUFFIXES = (
    "embed_tokens.weight",
    "attn_hyper_connection.hc_norm.weight", "mlp_hyper_connection.hc_norm.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.block_inject_weight.weight",
    "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight", "linear_attn.conv1d.weight",
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "mlp.gate.weight", "mlp.shared_expert_gate.weight",
    "ple.conv1d.weight", "ple.norm_conv.weight", "ple.norm_key.weight", "ple.norm_query.weight",
)
_EXCLUDED_PREFIXES = ("model.visual.", "mtp.")


# --- expert record ----------------------------------------------------------
def expert_record_layout(bits: int) -> ExpertRecordLayout:
    """Nine contiguous 4096-aligned pieces of one expert at `bits` per weight, group 64.

    The same layout serves a routed expert and the shared expert: both are gate and up `[512, 2048]`
    and down `[2048, 512]`.
    """
    pieces = []
    off = 0
    for proj, rows, kdim in (("gate", _MOE_INTER, _HIDDEN), ("up", _MOE_INTER, _HIDDEN),
                             ("down", _HIDDEN, _MOE_INTER)):
        groups = kdim // _GROUP
        for kind, ln in (("weight", rows * kdim * bits // 8), ("scales", rows * groups * 2),
                         ("biases", rows * groups * 2)):
            pieces.append((f"{proj}.{kind}", off, ln))
            off += ln
    return ExpertRecordLayout(bytes_total=off, alignment=4096, pieces=tuple(pieces))


# --- sizes ------------------------------------------------------------------
def affine_bytes(params: int, bits: int, group_size: int = _GROUP) -> int:
    """Packed size of one 2-D weight: `bits // 8` bytes per value plus a bf16 scale and bias per group."""
    return params * bits // 8 + params // group_size * 4


def ngram_row_bytes(bits: int, group_size: int = _GROUP) -> int:
    """Bytes of one 128-value table row: raw bf16 at 16 bits, MLX affine groups otherwise."""
    return 256 if bits == 16 else affine_bytes(128, bits, group_size)


def parameter_counts() -> dict:
    """Parameters of the text model per category. Every term is a layer count times a shape of the
    checkpoint, so a test can rebuild each one from the geometry."""
    hc_block = 2 * _HC_RANK * _HC_STREAM + _HC_COUNT * _HC_STREAM + _HC_STREAM   # mix down, mix up, inject, norm
    return {
        "routed_experts": _LAYERS * _EXPERTS * 3 * _MOE_INTER * _HIDDEN,
        "ngram_table": QWEN4.ngram_rows * 128,
        "embed": 2 * _VOCAB * _HIDDEN,                                          # embed_tokens and lm_head
        "hyper_connection": _LAYERS * 2 * hc_block + (2 * _HC_RANK * _HC_STREAM + _HC_STREAM),
        "gdn": len(_GDN) * (_GDN_CHANNELS * _HIDDEN                             # in_proj_qkv
                            + _GDN_VALUE_HEADS * _GDN_VALUE_DIM * _HIDDEN        # in_proj_z
                            + _HIDDEN * _GDN_VALUE_HEADS * _GDN_VALUE_DIM        # out_proj
                            + 2 * _GDN_VALUE_HEADS * _HIDDEN                     # in_proj_a, in_proj_b
                            + _CONV_KERNEL * _GDN_CHANNELS                      # conv1d taps
                            + _GDN_VALUE_DIM + 2 * _GDN_VALUE_HEADS),            # norm, A_log, dt_bias
        "attention": len(_ATTN) * ((2 * _HEADS + 2 * _KV_HEADS) * _HEAD_DIM * _HIDDEN   # q with gate, k, v
                                   + _HEADS * _HEAD_DIM * _HIDDEN                     # o_proj
                                   + 2 * _HEAD_DIM                                  # q_norm, k_norm
                                   + (_INDEX_HEADS + 1) * _INDEX_DIM * _HIDDEN      # index_qk_proj
                                   + 2 * _INDEX_DIM),                               # indexer norms
        "shared_expert": _LAYERS * (3 * _MOE_INTER * _HIDDEN + _HIDDEN),        # gate, up, down, shared_expert_gate
        "router": _LAYERS * _EXPERTS * _HIDDEN,
        "ple": (_HC_COUNT + 1) * _HIDDEN * _HIDDEN + _CONV_KERNEL * _HC_STREAM + 3 * _HC_STREAM,
    }


def resident_parameters() -> int:
    """Every parameter of the text model except the routed experts and the n-gram table."""
    counts = parameter_counts()
    return sum(n for key, n in counts.items() if key not in ("routed_experts", "ngram_table"))


def raw_bf16_parameters() -> int:
    """Parameters the proposed policy keeps in bf16 (the suffixes in `_RAW_BF16_SUFFIXES`)."""
    hc_norms = (2 * _LAYERS + 1) * _HC_STREAM
    gdn = len(_GDN) * (_GDN_VALUE_DIM + 2 * _GDN_VALUE_HEADS + _CONV_KERNEL * _GDN_CHANNELS
                       + 2 * _GDN_VALUE_HEADS * _HIDDEN)
    attn = len(_ATTN) * (2 * _HEAD_DIM + 2 * _INDEX_DIM + (_INDEX_HEADS + 1) * _INDEX_DIM * _HIDDEN)
    ple = _CONV_KERNEL * _HC_STREAM + 3 * _HC_STREAM
    write_gates = 2 * _LAYERS * _HC_COUNT * _HC_STREAM          # block_inject_weight, two per layer
    embed = _VOCAB * _HIDDEN                                    # embed_tokens.weight, raw bf16
    return embed + hc_norms + gdn + attn + _LAYERS * (_EXPERTS + 1) * _HIDDEN + ple + write_gates


def storage_class(name: str) -> str:
    """Where a checkpoint tensor goes under the proposed policy: `excluded`, `routed_experts`,
    `ngram_table`, `ngram_buffers`, `raw_bf16` or `affine`."""
    if name.startswith(_EXCLUDED_PREFIXES):
        return "excluded"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".ngram_embedding." in name:
        return "ngram_table"
    if name.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")):
        return "ngram_buffers"
    short = _LAYER_PREFIX.sub("", name).replace("model.language_model.", "", 1)
    return "raw_bf16" if short in _RAW_BF16_SUFFIXES else "affine"


def resident_bytes(bits: int = _RESIDENT_BITS, group_size: int = _GROUP) -> int:
    """Bytes of the non-expert weights under the proposed policy."""
    raw = raw_bf16_parameters()
    return affine_bytes(resident_parameters() - raw, bits, group_size) + 2 * raw


def ngram_table_bytes(bits: int = _NGRAM_BITS, group_size: int = _GROUP) -> int:
    return QWEN4.ngram_rows * ngram_row_bytes(bits, group_size)


def gdn_state_bytes() -> int:
    """Recurrent GDN states of one sequence in fp32: 30 layers x 32 heads x 128 x 128."""
    return len(_GDN) * _GDN_VALUE_HEADS * _GDN_KEY_DIM * _GDN_VALUE_DIM * 4


def conv_state_bytes() -> int:
    """Causal conv states of one sequence in bf16: the GDN keeps 3 taps of 8192 channels in 30 layers,
    the PLE keeps 9 (kernel 4 at dilation 3) in its layer."""
    return 2 * (len(_GDN) * (_CONV_KERNEL - 1) * _GDN_CHANNELS + (_CONV_KERNEL - 1) * 3 * _HC_STREAM)


def kv_bytes_per_position() -> int:
    """K and V of the sparse-attention layers in bf16: 10 layers x 2 KV heads x 256 dims."""
    return len(_ATTN) * 2 * _KV_HEADS * _HEAD_DIM * 2


def indexer_bytes(window: int) -> int:
    """Compressed indexer keys of one sequence in bf16: one 128-value key per 4 positions per layer."""
    return len(_ATTN) * -(-window // _INDEX_RATIO) * _INDEX_DIM * 2


def pool_chunks(usable_bytes: int, ngram_bits: int = _NGRAM_BITS, experts_bits: int = _EXPERT_BITS,
                window: int = 32_768, runtime_bytes: int = _RUNTIME_BYTES,
                ngram_group_size: int = _GROUP) -> dict:
    """Pool the CLOCK expert pool gets under `usable_bytes` of memory already net of the coexistence
    floor, for one sequence at `window` positions. Whole 1 GiB chunks, capped at the set that holds
    every expert. Every term is computed with the record of `experts_bits`, never another one, and
    the table with the row format of (`ngram_bits`, `ngram_group_size`)."""
    fixed = (resident_bytes() + gdn_state_bytes() + conv_state_bytes()
             + window * kv_bytes_per_position() + indexer_bytes(window) + runtime_bytes)
    ngram = ngram_table_bytes(ngram_bits, ngram_group_size)
    record = expert_record_layout(experts_bits).bytes_total
    per_chunk = _CHUNK_BYTES // record
    records = _LAYERS * _EXPERTS
    needed = -(-records // per_chunk)
    budget = usable_bytes - fixed - ngram
    chunks = min(needed, max(0, budget // _CHUNK_BYTES))
    need = fixed + ngram + chunks * _CHUNK_BYTES
    return {"fixed_bytes": fixed, "ngram_bytes": ngram, "record_bytes": record,
            "records_per_chunk": per_chunk, "chunks": chunks, "slots": chunks * per_chunk,
            "all_experts_resident": chunks * per_chunk >= records, "need_bytes": need,
            "spare_bytes": usable_bytes - need}


# --- the spec ----------------------------------------------------------------
@dataclass(frozen=True)
class Qwen4Spec:
    """Frozen geometry and proposed weight policy of Qwen4-35B-A3B (`families/qwen4.py`).

    The MoE-facing fields keep the names of `ModelSpec` (`hidden_size`, `moe_intermediate`, `top_k`,
    `group_size`, `expert_record`, `pool_layer_map`, `residents_bits`, `experts_bits`) because the
    expert kernels read them by attribute. The rest is the GDN, indexer, hyper-connection, PLE and
    tokenizer geometry.
    """

    family: str
    checkpoint_revision: str
    hidden_size: int
    num_layers: int
    dense_layers: Tuple[int, ...]
    moe_layers: Tuple[int, ...]
    num_experts: int
    top_k: int
    moe_intermediate: int
    shared_expert_intermediate: int
    vocab_size: int
    max_positions: int
    serving_window: int
    residents_bits: int
    experts_bits: int
    ngram_bits: int
    ngram_policy: str
    group_size: int
    rms_norm_eps: float
    rmsnorm_convention: str
    gated_norm_plus_one: bool
    expert_record: ExpertRecordLayout
    pool_layer_map: Tuple[int, ...]
    excluded_prefixes: Tuple[str, ...]
    mtp_layers: int
    router_activation: str
    router_fp32: bool
    router_bias: bool
    router_scaling: float
    router_norm_topk_prob: bool
    router_score_dtype: str
    swiglu_limit_experts: float
    swiglu_limit_shared: float
    attn_layers: Tuple[int, ...]
    gdn_layers: Tuple[int, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: int
    attn_gate: bool
    indexer_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_ratio: int
    indexer_budget: int
    gdn_key_heads: int
    gdn_value_heads: int
    gdn_key_dim: int
    gdn_value_dim: int
    conv_kernel: int
    gdn_output_gate: str
    gdn_state_dtype: str
    hc_count: int
    hc_lowrank: int
    final_norm: bool
    ple_layer: int
    ple_embed_dim: int
    ple_conv_kernel: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ngram_divisor: int
    ngram_parts: int
    ngram_row_values: int
    ngram_seed: int
    ngram_eos: int
    ngram_head_sizes: Tuple[int, ...]
    ngram_multipliers: Tuple[int, ...]
    eos_ids: Tuple[int, ...]
    bos_token: int
    im_start_token: int
    im_end_token: int
    think_tokens: Tuple[int, int]
    tool_call_tokens: Tuple[int, int]
    tool_response_tokens: Tuple[int, int]
    reasoning_efforts: Tuple[str, ...]
    reasoning_effort_default: str
    chat_template_sha256: str
    hidden_act: str
    hc_norm_group_size: int
    norm_weight_folded: bool
    prepend_bos: bool
    preserve_thinking: bool
    generation_temperature: float
    generation_top_k: int
    generation_top_p: float

    def pool_to_model(self, pool_layer: int) -> int:
        return self.pool_layer_map[pool_layer]

    def model_to_pool(self, model_layer: int) -> int:
        return self.pool_layer_map.index(model_layer)

    def records_per_chunk(self, chunk_bytes: int) -> int:
        return chunk_bytes // self.expert_record.bytes_total

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_head_offsets(self) -> Tuple[int, ...]:
        off, offsets = 0, []
        for size in self.ngram_head_sizes:
            offsets.append(off)
            off += size
        return tuple(offsets)

    @property
    def ngram_rows(self) -> int:
        """Rows of the table: the head sizes (160,003,086) padded up to a multiple of 512."""
        return -(-sum(self.ngram_head_sizes) // self.ngram_divisor) * self.ngram_divisor

    @property
    def ngram_rows_per_shard(self) -> int:
        return self.ngram_rows // self.ngram_parts


QWEN4 = Qwen4Spec(
    family="qwen4",
    checkpoint_revision=CHECKPOINT_REVISION,
    hidden_size=_HIDDEN,
    num_layers=_LAYERS,
    dense_layers=(),
    moe_layers=tuple(range(_LAYERS)),
    num_experts=_EXPERTS,
    top_k=_TOPK,
    moe_intermediate=_MOE_INTER,
    shared_expert_intermediate=512,
    vocab_size=_VOCAB,
    max_positions=1_048_576,
    serving_window=32_768,
    residents_bits=_RESIDENT_BITS,
    experts_bits=_EXPERT_BITS,
    ngram_bits=_NGRAM_BITS,
    ngram_policy="resident",
    group_size=_GROUP,
    rms_norm_eps=1e-6,
    rmsnorm_convention="official_plus_one",
    gated_norm_plus_one=False,
    expert_record=expert_record_layout(_EXPERT_BITS),
    pool_layer_map=tuple(range(_LAYERS)),
    excluded_prefixes=_EXCLUDED_PREFIXES,
    mtp_layers=1,
    router_activation="softmax",
    router_fp32=True,
    router_bias=False,
    router_scaling=1.0,
    router_norm_topk_prob=True,
    router_score_dtype="bfloat16",
    swiglu_limit_experts=0.0,
    swiglu_limit_shared=0.0,
    attn_layers=_ATTN,
    gdn_layers=_GDN,
    num_attention_heads=_HEADS,
    num_key_value_heads=_KV_HEADS,
    head_dim=_HEAD_DIM,
    rotary_dim=_ROTARY_DIM,
    rope_theta=_ROPE_THETA,
    attn_gate=True,
    indexer_heads=_INDEX_HEADS,
    indexer_kv_heads=1,
    indexer_head_dim=_INDEX_DIM,
    indexer_ratio=_INDEX_RATIO,
    indexer_budget=2048,
    gdn_key_heads=_GDN_KEY_HEADS,
    gdn_value_heads=_GDN_VALUE_HEADS,
    gdn_key_dim=_GDN_KEY_DIM,
    gdn_value_dim=_GDN_VALUE_DIM,
    conv_kernel=_CONV_KERNEL,
    gdn_output_gate="sigmoid",
    gdn_state_dtype="float32",
    hc_count=_HC_COUNT,
    hc_lowrank=_HC_RANK,
    final_norm=False,
    ple_layer=_PLE_LAYER,
    ple_embed_dim=2048,
    ple_conv_kernel=4,
    ngram_size=3,
    heads_per_ngram=8,
    ngram_vocab_size_base=10_000_000,
    ngram_divisor=512,
    ngram_parts=128,
    ngram_row_values=128,
    ngram_seed=1234,
    ngram_eos=248_044,
    ngram_head_sizes=_NGRAM_HEAD_SIZES,
    ngram_multipliers=_NGRAM_MULTIPLIERS,
    eos_ids=(248_046, 248_044),
    bos_token=248_044,
    im_start_token=248_045,
    im_end_token=248_046,
    think_tokens=(248_068, 248_069),
    tool_call_tokens=(248_058, 248_059),
    tool_response_tokens=(248_066, 248_067),
    reasoning_efforts=REASONING_EFFORTS,
    reasoning_effort_default="high",
    chat_template_sha256=CHAT_TEMPLATE_SHA256,
    hidden_act="silu",
    hc_norm_group_size=_HIDDEN,
    norm_weight_folded=False,
    prepend_bos=False,
    preserve_thinking=True,
    generation_temperature=1.0,
    generation_top_k=20,
    generation_top_p=0.95,
)

FAMILIES = {"qwen4": QWEN4}

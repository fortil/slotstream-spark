"""Typed model-family specs: the single source of truth shared by the packer, the loader and the kernels.

A spec freezes, per family, the geometry an engine run consumes (layers, attention map, router policy,
vocabularies), the weight policy (which tensors are resident at 8-bit g64 and which experts stream at 6-bit
g64), the expert record layout on disk (the nine word-aligned pieces the slotio pool and the Triton kernels
read), and the conventions that used to be implicit (RMSNorm `weight + 1`, vision/MTP exclusion, pool layer
map).  Everything downstream derives its numbers from here instead of hard-coding Qwen constants, so the
4-bit Qwen path stays untouched while Step-3.7 and later DeepSeek-V4 add their own specs.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ExpertRecordLayout:
    """Byte layout of one streamed expert record inside `experts.bin`.

    `pieces` is a tuple of (name, byte_offset, byte_length) covering the whole record with no padding:
    every offset and the total must be multiples of `alignment`, which is the O_DIRECT block of the NVMe
    (`familias-sk-f0.md`).  Weights are 6-bit little-endian MLX affine bit streams in uint32 words; scales
    and biases are bf16 pairs packed two per int32 word.
    """

    bytes_total: int
    alignment: int
    pieces: Tuple[Tuple[str, int, int], ...]

    def __post_init__(self):
        end = 0
        for name, off, ln in self.pieces:
            if off % self.alignment or ln % self.alignment:
                raise ValueError(f"piece {name}: offset {off} or length {ln} not {self.alignment}-aligned")
            if off != end:
                raise ValueError(f"piece {name}: offset {off} follows {end} (pieces must be contiguous)")
            end = off + ln
        if end != self.bytes_total:
            raise ValueError(f"pieces cover {end} B but record is {self.bytes_total} B")

    @property
    def blocks(self) -> int:
        return self.bytes_total // self.alignment

    def piece(self, proj: str, kind: str) -> Tuple[int, int]:
        """(offset, length) of one piece, addressed as `piece("gate", "weight")`."""
        for name, off, ln in self.pieces:
            if name == f"{proj}.{kind}":
                return off, ln
        raise KeyError(f"{proj}.{kind}")


@dataclass(frozen=True)
class ModelSpec:
    """Frozen geometry and weight policy for one model family (see `families/step37.py`)."""

    family: str
    hidden_size: int
    num_layers: int
    dense_layers: Tuple[int, ...]
    moe_layers: Tuple[int, ...]
    num_experts: int
    top_k: int
    moe_intermediate: int
    dense_intermediate: int
    share_expert_dim: int
    vocab_size: int
    full_layers: Tuple[int, ...]
    sliding_layers: Tuple[int, ...]
    heads_full: int
    heads_sliding: int
    kv_groups: int
    head_dim: int
    sliding_window: int
    rope_theta_full: int
    rope_theta_sliding: int
    rope_partial_full: float
    rope_scaling: Tuple[Tuple[str, object], ...]
    swiglu_limit_experts: dict
    swiglu_limit_shared: dict
    router_activation: str
    router_bias: bool
    router_fp32: bool
    router_scaling: float
    router_norm_expert_weight: bool
    attn_gate: bool
    max_positions: int
    serving_window: int
    residents_bits: int
    experts_bits: int
    group_size: int
    rmsnorm_convention: str
    expert_record: ExpertRecordLayout
    pool_layer_map: Tuple[int, ...]
    excluded_prefixes: Tuple[str, ...]
    nextn_layers: int

    def pool_to_model(self, pool_layer: int) -> int:
        return self.pool_layer_map[pool_layer]

    def model_to_pool(self, model_layer: int) -> int:
        return self.pool_layer_map.index(model_layer)

    def records_per_chunk(self, chunk_bytes: int) -> int:
        return chunk_bytes // self.expert_record.bytes_total

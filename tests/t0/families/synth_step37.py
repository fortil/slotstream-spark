"""Synthetic Mix B records and pools for the STEP37 kernels.

Every record follows the spec's ExpertRecordLayout exactly (nine contiguous pieces, bf16
scales/biases packed two per int32 word), so the consumer kernels can be tested against a
known-answer fp64 oracle without the real artifact. Slot 0's gate projection carries the two
MLX word crossings at forced values, so a regression that reads without the contiguous word
fails immediately.
"""
import torch

from slotstream_spark.kernels import affine_ref
from slotstream_spark.model.families import STEP37


def record_words(spec=STEP37) -> int:
    return spec.expert_record.bytes_total // 4


def pack_scales(s: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [rows, groups] scales and biases -> int32 words packed two per word (the packer's
    canonical layout)."""
    sw = s.reshape(-1).view(torch.uint16).to(torch.int64)
    bw = b.reshape(-1).view(torch.uint16).to(torch.int64)
    s_words = (sw[0::2] | (sw[1::2] << 16)).to(torch.int32)
    b_words = (bw[0::2] | (bw[1::2] << 16)).to(torch.int32)
    return s_words, b_words


def make_record(spec=STEP37, crossings: bool = False, generator: torch.Generator | None = None):
    """Build one record: returns (int32 cpu [record_words], {(name): (q, sc, bi)})."""
    rec = torch.zeros(record_words(spec), dtype=torch.int32)
    inter, hidden, gs = spec.moe_intermediate, spec.hidden_size, spec.group_size
    kept = {}
    for proj, rows, k in (("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)):
        q = torch.randint(0, 64, (rows, k), dtype=torch.uint8, generator=generator)
        if crossings and proj == "gate":
            q[0, 5] = 63   # element 5 crosses words 0/1 with the high bits set
            q[0, 10] = 16  # element 10 crosses words 1/2
            q[1, 21] = 63
        sc = (torch.randn(rows, k // gs, generator=generator).abs() * 0.02).to(torch.bfloat16)
        bi = (torch.randn(rows, k // gs, generator=generator) * 0.02).to(torch.bfloat16)
        words = affine_ref.pack6(q).reshape(-1)
        woff = spec.expert_record.piece(proj, "weight")[0] // 4
        rec[woff:woff + words.numel()] = words
        soff = spec.expert_record.piece(proj, "scales")[0] // 4
        boff = spec.expert_record.piece(proj, "biases")[0] // 4
        s_words, b_words = pack_scales(sc, bi)
        rec[soff:soff + s_words.numel()] = s_words
        rec[boff:boff + b_words.numel()] = b_words
        kept[proj] = (q, sc, bi)
    return rec, kept


def make_pool(slots: int, spec=STEP37, seed: int = 0, device="cuda"):
    """Synthetic pool [slots, record_words] int32 on `device` plus the kept oracle tensors."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.zeros(slots, record_words(spec), dtype=torch.int32)
    keep = {}
    for i in range(slots):
        rec, kept = make_record(spec, crossings=(i == 0), generator=g)
        pool[i] = rec
        keep[i] = kept
    return pool.to(device), keep


def oracle_proj(kept, proj: str, x: torch.Tensor, spec=STEP37) -> torch.Tensor:
    """fp64 oracle for one projection: dequantize the kept codes and multiply."""
    q, sc, bi = kept[proj]
    gs = spec.group_size
    w64 = affine_ref.dequant(affine_ref.pack6(q), sc, bi, 6, gs).double()
    return w64 @ x.double()

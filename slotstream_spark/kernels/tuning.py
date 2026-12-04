"""Fixed per-shape launch configuration for the dense GEMV kernels.

config_for depends only on (n, k, bits, gs), never on the number of rows R: a different split
or tile order per R would change the fp32 summation order and break "3-row verify == 3 decodes".
bits = 16 means the bf16 dense variant (gs ignored).

Per-device selection: the device key comes from SLOTSTREAM_TUNING_DEVICE (explicit, used by the
AMD run wrapper and by tests), else from torch (a HIP runtime means the AMD table). The NVIDIA
table `tuning_gb10.json` is only ever consulted on gb10: on AMD an unlisted shape falls through
to the formula, never to a NVIDIA entry (no shape-coincidence cross-selection).

Lookup order per device: the frozen table (gb10: bench/tune_kernels.py step 55; gfx1151: the
SK-A2 wave64 sweep, record f0-sk-a2), then OVERRIDES, then the formula. The table supersedes
OVERRIDES for every shape it names.
"""
import json
import os
from pathlib import Path

BLOCK_N = 16
BLOCK_K = 256          # elements per tile; a multiple of gs 32 and 64
TARGET_PROGRAMS = 192  # keep the GPU busy for skinny shapes (GB10 has 48 SMs)
SMEM_LIMIT = 101_376   # bytes per block on sm_12x
AMD_SMEM_LIMIT = 65_536  # HIP shared-memory ceiling on gfx1151 (QSA prefill overflowed at 65,792)

TABLE_PATH = Path(__file__).with_name("tuning_gb10.json")
AMD_TABLE_PATH = Path(__file__).with_name("tuning_gfx1151.json")

# Explicit overrides, keyed by (n, k, bits, gs); fallback when the frozen table does not name the shape.
# (2560, 2560, 4, 64): the step-23 tuned config (m0-gemv.md, capture 20261011T190550-m0-gemv, cold_graph_config of
# 2560x2560: kv 3, BLOCK_N 32, BLOCK_K 256, SPLIT_K 1, 8 warps; num_stages 3 is the bench default for that config,
# gemv_bench.py:165). Adopted 2026-10-12 after M0'. The engine 4-bit kernel now runs the same body as that bench
# kernel (word-wise nibbles, one scale/bias per group, unrolled K), so the figure describes the same code.
OVERRIDES: dict[tuple, dict] = {
    (2560, 2560, 4, 64): {"block_n": 32, "block_k": 256, "split_k": 1, "num_warps": 8, "num_stages": 3},
}

MOE_DEFAULT = {"bn": 4, "br": 32, "bk": 512, "bkd": 128, "num_warps": 4}

# 6-bit GEMV shape (the S0-spike kernel: rows x 64-wide groups, no split-K); untuned defaults,
# the SK-A2 sweep did not cover this kernel
GEMV6_DEFAULT = {"br": 8, "num_warps": 4}

# Fused 6-bit MoE prefill (fused_moe6_affine.py): the tiles are shape-class constants (BLOCK_M/N/K
# 64) and the launcher takes warps and stages from the device table only. The AMD table may pin
# num_stages 1 if the two-weight-tile pipeline exceeds the 64 KiB HIP shared-memory ceiling
# (the QSA prefill overflowed at 65,792 B with stages 2).
MOE6_PREFILL_DEFAULT = {"num_warps": 4, "num_stages": 2}

# STEP37 prefill attention (attn_step37.py): the query/key tiles are shape-class constants
# (BM = BN = 64, head_dim 128); only warps and stages come from the device table. Two pipelined
# bf16 tiles of [64, 128] are exactly 64 KiB with stages 2, the HIP ceiling on gfx1151: the AMD
# table may pin num_stages 1 the same way it can for moe6_prefill.
ATTN_PREFILL_DEFAULT = {"num_warps": 4, "num_stages": 2}

# Tensor-core GEMM (gemm_affine.py) for the dense prefill rows. The config is a function of (n, k, bits) alone, never
# of the row count: a fixed tile and K order keep each output row independent of M.
GEMM_DEFAULT = {"block_m": 64, "block_n": 64, "block_k": 64, "num_warps": 4, "num_stages": 2}
_G128 = {"block_m": 128, "block_n": 64, "block_k": 128, "num_warps": 8, "num_stages": 2}
_G64 = {"block_m": 64, "block_n": 64, "block_k": 64, "num_warps": 4, "num_stages": 2}
_G128S3 = {"block_m": 128, "block_n": 64, "block_k": 64, "num_warps": 4, "num_stages": 3}
# Best measured config per prefill shape, measured on the diag-f5 GEMM run of 2026-10-13; the frozen table below is the
# only artifact kept.
# Rule (pre-registered): an override whose compiled metadata.shared exceeds SMEM_LIMIT, or that fails to compile at its
# shape, is replaced by GEMM_DEFAULT for that shape.
GEMM_OVERRIDES: dict[tuple[int, int, int], dict] = {
    (10240, 2560, 4): dict(_G128), (6144, 2560, 4): dict(_G128), (12288, 2560, 4): dict(_G128),
    (640, 2560, 4): dict(_G128), (2560, 2560, 4): dict(_G128),
    (2560, 6144, 4): dict(_G64), (320, 10240, 4): dict(_G64), (512, 2560, 4): dict(_G64),
    (10240, 320, 4): dict(_G128S3), (2560, 640, 4): dict(_G128S3),
}


def shape_key(n: int, k: int, bits: int, gs: int) -> str:
    return f"{n}x{k}x{bits}x{gs}"


KNOWN_DEVICES = ("gb10", "gfx1151")


def device_key() -> str:
    """gb10 (default, NVIDIA) or gfx1151 (AMD/HIP). The env var wins so tests and the AMD run
    wrapper can pin it; a HIP runtime decides when no override is given - even if the GPU is
    momentarily unavailable, because falling back to the NVIDIA table on an AMD host would hide
    a wrong-table serving run. Unknown env values raise instead of silently meaning gb10."""
    env = os.environ.get("SLOTSTREAM_TUNING_DEVICE")
    if env:
        if env not in KNOWN_DEVICES:
            raise ValueError(f"SLOTSTREAM_TUNING_DEVICE '{env}' is not one of {KNOWN_DEVICES}")
        return env
    try:
        import torch
        if getattr(torch.version, "hip", None):
            return "gfx1151"
    except ImportError:
        pass  # no torch at all: the NVIDIA default is correct
    # any other torch import/detection failure propagates: guessing gb10 could hide a wrong table
    return "gb10"


def _load_table(path: Path) -> dict:
    if not path.exists():
        return {"shapes": {}, "moe": None, "gemm": {}, "moe6_prefill": None,
                "attn_prefill": None}
    d = json.loads(path.read_text())
    return {"shapes": {k: dict(v["config"]) for k, v in d.get("shapes", {}).items()},
            "moe": dict(d["moe"]["config"]) if d.get("moe") else None,
            "gemm": {k: dict(v["config"]) for k, v in d.get("gemm", {}).items()},
            "moe6_prefill": dict(d["moe6_prefill"]["config"]) if d.get("moe6_prefill") else None,
            "attn_prefill": dict(d["attn_prefill"]["config"]) if d.get("attn_prefill") else None}


_TABLES: dict[str, dict] = {}


def _table() -> dict:
    dev = device_key()
    if dev not in _TABLES:
        # explicit dispatch, fail-closed: an unknown device never means the NVIDIA table
        if dev == "gfx1151":
            path = AMD_TABLE_PATH
        elif dev == "gb10":
            path = TABLE_PATH
        else:
            raise ValueError(f"no tuning table for device '{dev}'")
        _TABLES[dev] = _load_table(path)
    return _TABLES[dev]


def config_for(n: int, k: int, bits: int, gs: int) -> dict:
    key = shape_key(n, k, bits, gs)
    table = _table()["shapes"]
    if key in table:
        return dict(table[key])
    okey = (n, k, bits, gs)
    # OVERRIDES is the step-23 NVIDIA config list: on AMD an unlisted shape falls to the formula,
    # never to a NVIDIA override (no shape-coincidence cross-selection).
    if device_key() == "gb10" and okey in OVERRIDES:
        return dict(OVERRIDES[okey])
    progs = -(-n // BLOCK_N)
    chunks = -(-k // BLOCK_K)
    split_k = min(chunks, max(1, -(-TARGET_PROGRAMS // progs)))
    return {"block_n": BLOCK_N, "block_k": BLOCK_K, "split_k": split_k,
            "num_warps": 4, "num_stages": 2}


def formula_config(n: int, k: int) -> dict:
    """The untuned formula (no table, no override); the tuner's baseline."""
    progs = -(-n // BLOCK_N)
    chunks = -(-k // BLOCK_K)
    split_k = min(chunks, max(1, -(-TARGET_PROGRAMS // progs)))
    return {"block_n": BLOCK_N, "block_k": BLOCK_K, "split_k": split_k,
            "num_warps": 4, "num_stages": 2}


def moe_config() -> dict:
    """MoE gate/up (bn, bk) and down (br, bkd) tiles; one table entry, independent of R.
    A table entry without `bkd` (the step-55 table) gets MOE_DEFAULT's bkd."""
    c = dict(_table()["moe"] or MOE_DEFAULT)
    c.setdefault("bkd", MOE_DEFAULT["bkd"])
    return c


def moe6_prefill_config() -> dict:
    """Fused 6-bit MoE prefill warps/stages; table entry per device, else the default."""
    return dict(_table().get("moe6_prefill") or MOE6_PREFILL_DEFAULT)


def attn_prefill_config() -> dict:
    """STEP37 prefill attention warps/stages; table entry per device, else the default."""
    return dict(_table().get("attn_prefill") or ATTN_PREFILL_DEFAULT)


def gemm_config_for(n: int, k: int, bits: int) -> dict:
    """GEMM tile config for a weight shape. Table (a future tune_kernels.py --gemm section), then GEMM_OVERRIDES
    (gb10 only: tuned on GB300/sm_120), then GEMM_DEFAULT. A function of (n, k, bits) alone: never of the row count."""
    table = _table()["gemm"]
    key = f"{n}x{k}x{bits}"
    if key in table:
        return dict(table[key])
    okey = (n, k, bits)
    if device_key() == "gb10" and okey in GEMM_OVERRIDES:
        return dict(GEMM_OVERRIDES[okey])
    return dict(GEMM_DEFAULT)

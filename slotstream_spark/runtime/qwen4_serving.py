"""The frozen Qwen4 serving configuration and its memory budget helpers.

One module holds the serving profiles, the fail-closed validators and the pure budget
arithmetic the bench and the window chain reuse, so no other file re-derives a byte.
numpy and the standard library only, no torch. Nothing here times anything.

The pins come from `db/records/decisions/familias-qwen4-spec.md` (the 32,768-token serving
window and the 14-chunk streamed profile), `familias-qwen4-q7-tile.md` (`SERVING_BLOCK_M`),
`familias-qwen4-toolcall-acceptance.md` (decode numerics at `weights_bf16 = False` and effort
`high` as the only certified tool-calling configuration) and `AGENTS.md` (loopback only,
`oom_score_adj` 1000).
"""
from dataclasses import dataclass

from slotstream_spark.model.families import pack_qwen4, qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.runtime import qwen4_runtime

# QWEN4.serving_window, pinned: never max_positions.
SERVING_WINDOW = QWEN4.serving_window
# The gate's sub-block size, within Qwen4Engine.MAX_PREFILL_CHUNK.
SERVING_PREFILL_CHUNK = 1024
# Every layer's prefill chunk runs in one row_groups group and one fused_moe6 launch.
SERVING_GROUP_EXPERTS = QWEN4.num_experts
# The full profile: every record of experts.bin, all 25 chunks.
SERVING_POOL_RECORDS_FULL = qwen4_artifact.num_records(QWEN4)
# The 40 GiB usable-window profile of the spec: 14 chunks of 420 records.
SERVING_POOL_RECORDS_STREAMED = 14 * QWEN4.records_per_chunk(qwen4_artifact.CHUNK_BYTES)
# familias-qwen4-q7-tile.md, matching qwen4_ops.QSA_BLOCK_M.
SERVING_BLOCK_M = 8
# familias-qwen4-toolcall-acceptance.md: serving decode numerics stay identical to the gate.
SERVING_WEIGHTS_BF16 = False
# The only certified tool-calling configuration.
SERVING_TOOLCALL_EFFORT = "high"
# The loopback-only invariant of AGENTS.md and docs/server-api.md.
SERVING_BIND_HOST = "127.0.0.1"
# The gate's activation allowance, GATE_ACT_ALLOWANCE_BYTES of tools/amd/qwen4_gate_common.py.
SERVING_ACT_ALLOWANCE_BYTES = 1 << 30
SERVING_PROFILES = ("full", "streamed")

_TOOLCALL_RECORD = "db/records/decisions/familias-qwen4-toolcall-acceptance.md"
_BIND_HOSTS = {"127.0.0.1", "::1", "localhost"}


@dataclass(frozen=True)
class ServingConfig:
    """The frozen serving configuration of one bench profile: pool geometry, window, tile,
    numerics pins, the tool-calling effort and the process knobs. Every field is resolved by
    `serving_config`; nothing here has a default that could drift."""

    profile: str
    pool_records: int
    group_experts: int
    prefill_chunk: int
    window: int
    block_m: int
    weights_bf16: bool
    toolcall_effort: str
    bind_host: str
    oom_score_adj: int

    @staticmethod
    def validate_bind_host(host) -> None:
        """Refuse any bind host outside the loopback names."""
        if host not in _BIND_HOSTS:
            raise ValueError(f"bind host {host!r} is not loopback: {_BIND_HOSTS}")

    @staticmethod
    def validate_toolcall_effort(*, has_tools: bool, reasoning_effort: str) -> None:
        """Refuse an unknown effort, and refuse any effort but `high` with tools: the
        tool-calling gate certified `high` only (familias-qwen4-toolcall-acceptance.md)."""
        if reasoning_effort not in QWEN4.reasoning_efforts:
            raise ValueError(f"reasoning_effort {reasoning_effort!r} is not in "
                             f"{QWEN4.reasoning_efforts}")
        if has_tools and reasoning_effort != SERVING_TOOLCALL_EFFORT:
            raise ValueError(f"tool-calling at effort {reasoning_effort!r} is uncertified: "
                             f"{_TOOLCALL_RECORD} certifies {SERVING_TOOLCALL_EFFORT!r} only")


def serving_config(spec=QWEN4, *, profile="full", bind_host=SERVING_BIND_HOST) -> ServingConfig:
    """Resolve the frozen configuration of one profile on `spec`.

    The streamed profile holds 14 chunks on the real spec. On a tiny test spec, where 14
    chunks cover every record and no eviction could run, it holds half of the records,
    bounded by [num_experts, num_records - 1], so the LRU still replaces."""
    if profile not in SERVING_PROFILES:
        raise ValueError(f"profile {profile!r} is not one of {SERVING_PROFILES}")
    ServingConfig.validate_bind_host(bind_host)
    full = qwen4_artifact.num_records(spec)
    if profile == "full":
        pool_records = full
    else:
        streamed = 14 * spec.records_per_chunk(qwen4_artifact.CHUNK_BYTES)
        if streamed >= full:
            streamed = min(max(full // 2, spec.num_experts), full - 1)
        pool_records = min(streamed, full)
    return ServingConfig(profile=profile, pool_records=int(pool_records),
                         group_experts=int(spec.num_experts),
                         prefill_chunk=int(min(spec.serving_window, SERVING_PREFILL_CHUNK)),
                         window=int(spec.serving_window), block_m=SERVING_BLOCK_M,
                         weights_bf16=SERVING_WEIGHTS_BF16,
                         toolcall_effort=SERVING_TOOLCALL_EFFORT, bind_host=bind_host,
                         oom_score_adj=1000)


def serving_need(spec, cfg) -> dict:
    """The declared memory of one serving profile, the arithmetic of `qwen4_runtime`."""
    return qwen4_runtime.need_bytes(spec, window=cfg.window, pool_records=cfg.pool_records,
                                    prefill_chunk=cfg.prefill_chunk)


def serving_own_device_mib(spec, need, prefill_chunk) -> int:
    """The engine's own device footprint in MiB: table, residents, pool, caches, states,
    prefill workspace, the fp32 logits of one sub-block (twice, for the torch cat) and the
    activation allowance. The guard's running GTT limit adds this to the neighbor ceiling."""
    return (need["table"] + need["residents"] + need["pool"] + need["caches"]
            + need["states"] + need["workspace"] + 2 * prefill_chunk * spec.vocab_size * 4
            + SERVING_ACT_ALLOWANCE_BYTES) >> 20


def serving_request_transient_bytes(spec, prefill_chunk) -> int:
    """The transient device bytes one admitted request may allocate on top of the loaded
    engine: the fp32 logits of one sub-block (twice, for the torch cat) plus the activation
    allowance, the same frozen terms `serving_own_device_mib` adds at its end. The front's
    per-request admission adds this to `pack_qwen4.DM12_FLOOR_BYTES`; a pure helper, never
    a decode-path change."""
    return 2 * prefill_chunk * spec.vocab_size * 4 + SERVING_ACT_ALLOWANCE_BYTES


def serving_guard(meminfo_path, need, spec, prefill_chunk, drm_root) -> "qwen4_runtime.NeighborGuard":
    """The serving guard: the DM12 floor, the declared peak as budget and a running GTT limit
    of baseline plus slack plus `serving_own_device_mib`."""
    return qwen4_runtime.NeighborGuard(meminfo_path, pack_qwen4.DM12_FLOOR_BYTES,
                                       need["peak_bytes"], drm_root=drm_root,
                                       own_device_mib=serving_own_device_mib(spec, need,
                                                                             prefill_chunk))

# SPDX-License-Identifier: Apache-2.0
"""STEP37 serving vertical (plan v3.5 H4, slice 1): the autoregressive engine over the
verified kernels - one sequence, one position bookkeeping, prefill -> ring handoff -> decode.

Every composition here is lifted unchanged from a verified anchor, so this module adds only
wiring (caches, handoff, positions, pool slots), not new numerics:

- the prefill chunk path is the quality-harness path (`tools/amd/quality_step37.py`,
  PPL gate 1.8483 vs 1.8388 bf16, record familias-step-h3-quality.md): layer-major loop over
  the prompt, LINEAR KV caches, `attn_prefill` with `cache_ring=False`, the fused 6-bit MoE
  prefill with a transient per-layer pool streamed from experts.bin;
- the decode path is the steploop composition (`tests/t0/families/test_step37_steploop.py`,
  fp64 anchor): per-token 8-bit GEMVs, `attn_decode` over the full prefix or the 512 ring,
  the per-rank 6-bit GEMV experts and the shared expert;
- the handoff copies each sliding layer's last min(512, T) prefill rows into the decode ring
  (row p % 512), so no cache ever changes addressing scheme silently: prefill is linear
  full history (a chunk cannot write the ring - its own writes would collide with the old
  keys its early queries still need), decode is the ring.

Position semantics (the single bookkeeping of the whole engine): `pos` is the 0-based
absolute position of the next token to process. `prefill` consumes the prompt at positions
0..T-1 and leaves `pos = T`; its returned logits are the last prompt position's. Each
`decode_step(token)` places `token` at `pos`, advances `pos` by one and returns the logits
for the next token. Full layers keep a contiguous `[pos_max, 8, 128]` cache; sliding layers
keep the `[512, 8, 128]` ring addressed `p % 512`, and a decode position reads exactly the
window `(p - 512, p]`.

The expert pool is the CLOCK second-chance cache the workload model assumes (the simulator
in `tools/trace_family.py`, mirrored rule for rule): one global slot set across the 42 MoE
layers, keys (pool_layer, expert), insertion with the ref bit CLEAR, a hit sets it, the hand
sweeps set bits as it passes. Prefill never touches the pool (it streams whole layers
transiently, which is the IO term of the TTFT model); decode fills it through single-record
preads (`MixBLoader.expert_records`).
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from slotstream_spark.kernels import affine_ref
from slotstream_spark.kernels.attn_step37 import attn_decode, attn_prefill
from slotstream_spark.kernels.fused_moe6_affine import fused_moe6, shared_expert
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order
from slotstream_spark.kernels.gemm_affine import gemm
from slotstream_spark.kernels.gemv_affine import gemv
from slotstream_spark.kernels.moe_gemv_affine import moe6_gateup, moe6_proj
from slotstream_spark.model.families import STEP37
from slotstream_spark.model.families import backend_ops as ops
from slotstream_spark.model.families.loader import MixBLoader

D, HKV, TOPK = STEP37.head_dim, STEP37.kv_groups, STEP37.top_k
H, INT = STEP37.hidden_size, STEP37.moe_intermediate
WINDOW = STEP37.sliding_window
RECORD_BYTES = STEP37.expert_record.bytes_total
RECORD_WORDS = RECORD_BYTES // 4
LAYER_POOL_BYTES = STEP37.num_experts * RECORD_BYTES   # one transient 288-record layer pool
MIB = 2 ** 20
SLIDING_CACHES_BYTES_PER_POS = 2 * len(STEP37.sliding_layers) * HKV * D * 2   # k+v, bf16
HIDDEN_BYTES_PER_POS = H * 2

RESIDENTS_MIB = 8_200          # quantized residents + dequantized embed + rope tables
RING_MIB = 70                  # 33 rings x 2 x [512, 8, 128] bf16
DM12_FLOOR_MIB = 12_288        # the coexistence floor the tool keeps for the OS
WORKSPACE_FIXED_BYTES = 256 * MIB   # q/k/v/att/GEMM temporaries + allocator slack
# The empirical allocator/RSS overshoot of a PIPELINED serving run: the formula's terms
# are exact but the caching allocator retains segments and the host staging shows up in
# MemAvailable on top, ~8-12 GiB measured. Two soak points bound the margin M so the
# admission line refuses the tight run and accepts the safe one: pool 3200 (formula
# 62.6 GiB) ended at 2.5 GiB steady free with 3,286 MiB of slack - REFUSED, and pool
# 2560 (formula 54.8 GiB) ended at 14.5 GiB steady free with 11,456 MiB of slack -
# ACCEPTED. M = 10,240 sits inside (3,286, 11,456) with room on both sides. The
# synchronous path keeps NO margin: the decode gate's budget was measured as accepted
# at 1.1 GiB of slack and survived, so changing it would unground the recorded gate.
PIPELINED_MARGIN_MIB = 10_240


def preflight_need_mib(pos_max: int, pool_records: int, prompt_tokens: int, chunk: int = 256,
                       residents_mib: int = RESIDENTS_MIB,
                       pipelined_upload: bool = True) -> dict:
    """Conservative peak-memory budget of one engine run in MiB (the tool's preflight
    arithmetic). Every component is computed in BYTES, accumulated exactly and rounded UP
    once at the end. The pool counts fully committed (lazy commit is not assumed); the
    transient term covers the prefill's layer-pool residency: with the pipelined upload
    two pinned host staging buffers plus the two ping-pong device pools (4 x 288
    records), else the synchronous path's one streamed staging plus one device pool
    (2 x 288 records); the workspace term is chunk-proportional (the fused MoE
    buffers h_buf [chunk*top_k, inter] bf16 and out_rows [chunk*top_k, H] fp32 dominate)
    plus a fixed allowance for q/k/v/attention/GEMM temporaries; and the pipelined path
    adds the measured allocator/RSS overshoot (PIPELINED_MARGIN_MIB, bounded by the two
    soak points in familias-step-h4-measurements.md - the review finding: without it the
    admission line accepts runs that die to host exhaustion). The caller compares
    against MemAvailable minus the coexistence floor via `preflight_decide`."""
    pool_b = pool_records * RECORD_BYTES
    full_b = pos_max * 2 * HKV * D * 2 * len(STEP37.full_layers)
    prompt_b = prompt_tokens * (SLIDING_CACHES_BYTES_PER_POS + HIDDEN_BYTES_PER_POS)
    transient_b = LAYER_POOL_BYTES * (4 if pipelined_upload else 2) + 400 * MIB
    workspace_b = chunk * (TOPK * INT * 2 + TOPK * H * 4) + WORKSPACE_FIXED_BYTES
    margin_b = PIPELINED_MARGIN_MIB * MIB if pipelined_upload else 0
    total_b = (residents_mib * MIB + RING_MIB * MIB + pool_b + full_b + prompt_b
               + transient_b + workspace_b + margin_b + 512 * MIB)
    need_mib = -(-total_b // MIB)   # ceil: one conservative rounding of the exact sum
    return {"need_mib": need_mib, "residents_mib": residents_mib, "ring_mib": RING_MIB,
            "pool_mib": pool_b // MIB, "full_caches_mib": full_b // MIB,
            "prompt_mib": prompt_b // MIB, "transient_mib": transient_b // MIB,
            "workspace_mib": workspace_b // MIB, "margin_mib": margin_b // MIB,
            "total_bytes": total_b}


def preflight_decide(need_mib: int, free_mib: int, floor_mib: int = DM12_FLOOR_MIB) -> bool:
    """True iff free memory minus the coexistence floor covers the budget. Split out so
    the accept/refuse branches are testable without touching /proc/meminfo."""
    return free_mib - floor_mib >= need_mib


def _dequant_embed(loader, device):
    w = loader.resident_affine("model.embed_tokens", device=device)
    return affine_ref.dequant(w.q, w.s, w.b, w.bits, w.gs).to(torch.bfloat16)


def load_weights(loader: MixBLoader, device="cuda") -> dict:
    """All residents of the 45 layers plus embed/lm_head/final norm, the serving set
    (~8 GiB on UMA). Same keys per layer as the quality harness preloads."""
    layers = {}
    for l in range(STEP37.num_layers):
        r = {
            "in_norm": loader.norm_weight(f"model.layers.{l}.input_layernorm").to(device),
            "post_norm": loader.norm_weight(f"model.layers.{l}.post_attention_layernorm").to(device),
            "q_norm": loader.norm_weight(f"model.layers.{l}.self_attn.q_norm").to(device),
            "k_norm": loader.norm_weight(f"model.layers.{l}.self_attn.k_norm").to(device),
        }
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj"):
            r[proj] = loader.resident_affine(f"model.layers.{l}.self_attn.{proj}", device=device)
        if l in STEP37.moe_layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                r[f"share_{proj}"] = loader.resident_affine(
                    f"model.layers.{l}.share_expert.{proj}", device=device)
            r["router"] = loader.resident_affine(f"model.layers.{l}.moe.gate", device=device)
            r["router_bias"] = loader.router_bias(l).to(device)
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                r[f"mlp_{proj}"] = loader.resident_affine(
                    f"model.layers.{l}.mlp.{proj}", device=device)
        layers[l] = r
    return {
        "layers": layers,
        "embed": _dequant_embed(loader, device),
        "lm_head": loader.resident_affine("lm_head", device=device),
        "final_norm": loader.norm_weight("model.norm").to(device),
    }


class MixBRecordSource:
    """Expert record bytes for the pool misses and the prefill streaming, from a MixBLoader
    (one pread per record / one bulk read per layer)."""

    def __init__(self, loader: MixBLoader):
        self.loader = loader

    def fetch(self, pool_layer: int, experts) -> torch.Tensor:
        return self.loader.expert_records(pool_layer, experts)

    def layer_pool(self, pool_layer: int) -> torch.Tensor:
        return self.loader.pool_layer_streamed(pool_layer, device="cuda")

    def layer_pool_host(self, pool_layer: int) -> torch.Tensor:
        """Host-only read (the prefetch thread's job); the caller uploads once."""
        return self.loader.pool_layer_host(pool_layer)

    def layer_pool_host_into(self, pool_layer: int, out: torch.Tensor) -> torch.Tensor:
        """The pipelined variant: chunked readinto of a preallocated (pinned) host
        buffer, the staging the async device copy reads from."""
        return self.loader.pool_layer_host_into(pool_layer, out)


class Step37Pool:
    """Global CLOCK second-chance expert pool: `records` slots of one expert record each,
    shared by all 42 MoE layers. Misses fetch record bytes through `source.fetch` and are
    placed with the trace-simulator's sweep rule (insert ref CLEAR, hit sets ref, the hand
    clears set bits while looking for a victim). The counters only advance while
    `measure=True` so a benchmark can exclude its warmup."""

    def __init__(self, records: int, source, device="cuda"):
        if records < TOPK:
            # one decode step can hand the pool up to top_k unique experts of one layer at
            # once; with fewer slots a placement would evict a record the same batch still
            # points at and the kernels would read the wrong expert
            raise ValueError(f"pool capacity {records} must be at least top_k {TOPK}")
        self.records = int(records)
        self.source = source
        self.device = device
        self.pool = torch.empty(self.records, RECORD_WORDS, dtype=torch.int32, device=device)
        self.keys: list = [None] * self.records          # slot -> (pool_layer, expert)
        self.table: dict = {}                            # (pool_layer, expert) -> slot
        self.ref = [False] * self.records
        self.hand = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.bytes_read = 0

    def reset_stats(self):
        self.hits = self.misses = self.evictions = self.bytes_read = 0

    def hit_rate(self) -> float:
        return self.hits / max(1, self.hits + self.misses)

    def slot_rows(self, pool_layer: int, expert_ids: torch.Tensor,
                  measure: bool = True) -> torch.Tensor:
        """Router expert ids (device int32 [k]) -> pool slot rows (device int32 [k]); any
        miss is loaded (and the bookkeeping updated) while the ids are already on the host.
        Duplicates inside one call follow the simulator: the first occurrence misses and
        every later one hits. All four counters advance only while measure=True, so a
        benchmark's numbers cover exactly its measured window."""
        ids = expert_ids.cpu().tolist()
        slots = [-1] * len(ids)
        missing = []                     # positions of first occurrences that are not resident
        pending: dict = {}               # expert -> position of its first occurrence
        dups: list = []                  # (position, position of the first occurrence)
        for i, e in enumerate(ids):
            key = (pool_layer, e)
            s = self.table.get(key)
            if s is not None:
                slots[i] = s
                self.ref[s] = True
                if measure:
                    self.hits += 1
            elif e in pending:
                dups.append((i, pending[e]))
            else:
                pending[e] = i
                missing.append(i)
        if missing:
            recs = self.source.fetch(pool_layer, [ids[i] for i in missing])
            new_slots = []
            for i in missing:
                while self.ref[self.hand]:
                    self.ref[self.hand] = False
                    self.hand = (self.hand + 1) % self.records
                s = self.hand
                old = self.keys[s]
                if old is not None:
                    del self.table[old]
                    if measure:
                        self.evictions += 1
                self.keys[s] = (pool_layer, ids[i])
                self.ref[s] = False
                self.table[(pool_layer, ids[i])] = s
                self.hand = (self.hand + 1) % self.records
                slots[i] = s
                new_slots.append(s)
                if measure:
                    self.misses += 1
            if measure:
                self.bytes_read += recs.numel() * 4
            dst = torch.tensor(new_slots, dtype=torch.int64, device=self.device)
            self.pool.index_copy_(0, dst, recs.to(self.device))
        for i, first in dups:
            slots[i] = slots[first]
            self.ref[slots[i]] = True
            if measure:
                self.hits += 1
        return torch.tensor(slots, dtype=torch.int32, device=self.device)


class Step37Engine:
    """One sequence at a time. `weights` comes from `load_weights` (or the test double with
    the same shape); `source` serves expert record bytes; `pool_records` is the CLOCK pool
    size in expert records (0 keeps the allocation off, prefill-only use)."""

    def __init__(self, weights: dict, source, *, pool_records: int = 0, pos_max: int = 34_816,
                 device="cuda", pipelined_upload: bool = True):
        self.weights = weights
        self.source = source
        self.device = device
        self.pos_max = int(pos_max)
        self.pipelined_upload = bool(pipelined_upload)
        self._pipe = None          # lazily built upload pipeline (pinned + ping-pong)
        self.pos = 0
        self.pool = Step37Pool(pool_records, source, device=device) if pool_records else None
        self._pool_measure = False
        self._pool_idx = {l: STEP37.pool_layer_map.index(l) for l in STEP37.moe_layers}
        self._limit_e = [STEP37.swiglu_limit_experts.get(l, 0.0) for l in range(STEP37.num_layers)]
        self._limit_s = [STEP37.swiglu_limit_shared.get(l, 0.0) for l in range(STEP37.num_layers)]
        llama3 = tuple(v for k, v in STEP37.rope_scaling if k != "rope_type")
        self.cos_full, self.sin_full = ops.rope_tables(
            64, STEP37.rope_theta_full, self.pos_max, llama3=llama3, device=device)
        self.cos_sl, self.sin_sl = ops.rope_tables(
            D, STEP37.rope_theta_sliding, self.pos_max, llama3=llama3, device=device)
        z = dict(dtype=torch.bfloat16, device=device)
        self.full_k = {l: torch.zeros(self.pos_max, HKV, D, **z) for l in STEP37.full_layers}
        self.full_v = {l: torch.zeros(self.pos_max, HKV, D, **z) for l in STEP37.full_layers}
        self.ring_k = {l: torch.zeros(WINDOW, HKV, D, **z) for l in STEP37.sliding_layers}
        self.ring_v = {l: torch.zeros(WINDOW, HKV, D, **z) for l in STEP37.sliding_layers}

    @classmethod
    def from_artifact(cls, directory, *, pool_records: int = 4300, pos_max: int = 34_816,
                      device="cuda", num_experts: int | None = None,
                      pipelined_upload: bool = True):
        loader = MixBLoader(directory, num_experts=num_experts)
        return cls(load_weights(loader, device=device), MixBRecordSource(loader),
                   pool_records=pool_records, pos_max=pos_max, device=device,
                   pipelined_upload=pipelined_upload)

    def reset(self):
        """Fresh sequence (positions restart at 0; the expert pool deliberately persists -
        CLOCK state is a serving-level asset, not a sequence one)."""
        self.pos = 0

    # ---- prefill -----------------------------------------------------------

    def _pool_pipeline(self) -> dict:
        """The upload pipeline's buffers, built once per engine: two pinned host staging
        tensors and two device ping-pong pools, one upload stream and the event pairs
        that keep each side off the other's buffers (job j reads into pinned j%2 and
        copies into device j%2 while the main stream computes layer j-1)."""
        if self._pipe is None:
            pin = [torch.empty(STEP37.num_experts, RECORD_WORDS, dtype=torch.int32,
                               pin_memory=True) for _ in range(2)]
            dev = [torch.empty_like(pin[0], device=self.device) for _ in range(2)]
            self._pipe = {"pin": pin, "dev": dev, "stream": torch.cuda.Stream(),
                          "ready": [torch.cuda.Event(), torch.cuda.Event()],
                          "free": [torch.cuda.Event(), torch.cuda.Event()]}
        return self._pipe

    def _pool_job(self, j: int, pool_layer: int) -> float:
        """Worker-side half of the upload pipeline for MoE layer number j: wait until the
        main stream is done with this buffer (layer j-2's compute), readinto the pinned
        staging, enqueue the async pinned->device copy on the upload stream, record
        ready; return the host read seconds (the copy's duration is the event pair's,
        hidden behind compute)."""
        pp = self._pipe
        buf = j % 2
        if j >= 2:
            pp["free"][buf].synchronize()
        t0 = time.perf_counter()
        self.source.layer_pool_host_into(pool_layer, pp["pin"][buf])
        read_s = time.perf_counter() - t0
        with torch.cuda.stream(pp["stream"]):
            pp["dev"][buf].copy_(pp["pin"][buf], non_blocking=True)
        pp["ready"][buf].record(pp["stream"])
        return read_s

    def prefill(self, ids, chunk: int = 256, profile: dict | None = None) -> torch.Tensor:
        """Run the prompt (positions 0..T-1) through the 45 layers with the linear-cache
        path, hand the sliding caches off to the rings, return the last position's logits
        [V] fp32. Layer-major with the whole hidden stream resident (bf16 [T, H], ~67 MB
        at 8K) so each MoE layer streams its expert pool from experts.bin exactly once.
        When `profile` is a dict, per-phase wall-clock seconds are accumulated into it
        (embed, pool_wait, pool_read, pool_upload, proj, attn, moe, dense, handoff,
        empty_cache, lm_head) — timing only, never a numeric change."""
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        if self.pos != 0:
            raise ValueError("prefill continues only a fresh sequence (reset first)")
        ids_t = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(-1)
        t_total = int(ids_t.numel())
        if t_total < 1:
            raise ValueError("empty prompt")
        if t_total > self.pos_max:
            raise ValueError(f"prompt of {t_total} tokens past pos_max {self.pos_max}")
        w = self.weights
        t0 = time.perf_counter()
        h = w["embed"][ids_t]
        if profile is not None:
            profile["embed"] = profile.get("embed", 0.0) + time.perf_counter() - t0
        z = dict(dtype=torch.bfloat16, device=self.device)
        lin_k = {l: torch.empty(t_total, HKV, D, **z) for l in STEP37.sliding_layers}
        lin_v = {l: torch.empty(t_total, HKV, D, **z) for l in STEP37.sliding_layers}
        # upload pipeline: the NEXT MoE layer's record bytes stream from disk into pinned
        # staging and copy to the ping-pong device pool on a side stream, all on a worker
        # thread, while the current layers compute - both the disk read AND the upload
        # hide behind compute instead of adding to it (the synchronous fallback keeps the
        # old shape: host read on the thread, one exposed .to on the main path)
        moe_seq = [l for l in range(STEP37.num_layers) if l in STEP37.moe_layers]
        pp = None
        pipe = None
        pending = None
        j = 0
        if moe_seq and self.pipelined_upload and self.device != "cpu" \
                and torch.cuda.is_available() \
                and hasattr(self.source, "layer_pool_host_into"):
            try:
                pp = self._pool_pipeline()
            except (RuntimeError, OSError) as e:
                # a pinned allocation can fail on hosts with locked-memory limits; the
                # synchronous shape is the verified fallback, not a dead run
                print(f"pinned upload pipeline unavailable ({e}); synchronous fallback",
                      flush=True)
                pp = None
        if moe_seq:
            pipe = ThreadPoolExecutor(max_workers=1)
            if pp is not None:
                pending = pipe.submit(self._pool_job, 0, self._pool_idx[moe_seq[0]])
            else:
                pending = pipe.submit(self.source.layer_pool_host,
                                      self._pool_idx[moe_seq[0]])
        try:
            for l in range(STEP37.num_layers):
                kind = "full" if l in STEP37.full_layers else "sliding"
                cos, sin = (self.cos_full, self.sin_full) if kind == "full" else \
                           (self.cos_sl, self.sin_sl)
                if kind == "full":
                    kc, vc = self.full_k[l], self.full_v[l]
                else:
                    # the prefill layout: linear full history (a chunk cannot write the ring)
                    kc, vc = lin_k[l], lin_v[l]
                pool = None
                moe_buf = None
                if l in STEP37.moe_layers:
                    t1 = time.perf_counter()
                    if pp is not None:
                        read_s = pending.result()   # the job recorded `ready` before
                        pp["ready"][j % 2].synchronize()
                        if profile is not None:
                            profile["pool_wait"] = profile.get("pool_wait", 0.0) \
                                + time.perf_counter() - t1
                            profile["pool_read"] = profile.get("pool_read", 0.0) + read_s
                        moe_buf = j % 2
                        pool = pp["dev"][moe_buf]
                        nxt = next((m for m in moe_seq if m > l), None)
                        if nxt is not None:
                            j += 1
                            pending = pipe.submit(self._pool_job, j, self._pool_idx[nxt])
                        else:
                            pending = None
                    else:
                        host = pending.result() if pending is not None else \
                            self.source.layer_pool_host(self._pool_idx[l])
                        if profile is not None:
                            profile["pool_wait"] = profile.get("pool_wait", 0.0) \
                                + time.perf_counter() - t1
                        pool = host.to(self.device)
                        del host
                        if profile is not None:
                            profile["pool_upload"] = profile.get("pool_upload", 0.0) \
                                + time.perf_counter() - t1
                        nxt = next((m for m in moe_seq if m > l), None)
                        pending = pipe.submit(self.source.layer_pool_host,
                                              self._pool_idx[nxt]) if nxt is not None \
                            else None
                for c0 in range(0, t_total, chunk):
                    t = min(chunk, t_total - c0)
                    h[c0:c0 + t] = self._prefill_chunk(h[c0:c0 + t], w["layers"][l], kc, vc,
                                                       c0, kind, cos, sin, pool,
                                                       self._limit_e[l], self._limit_s[l],
                                                       profile)
                del pool
                if moe_buf is not None:
                    pp["free"][moe_buf].record()
        finally:
            if pipe is not None:
                # a mid-loop exception leaves job j+1 running against the staging
                # buffers; drain it (swallowing its error - the original one propagates)
                # and, when exiting abnormally, poison the pipeline so a retry rebuilds
                # fresh buffers instead of racing the orphan's writes into the pinned
                # staging or synchronizing its stale ready record
                if pending is not None:
                    try:
                        pending.result()
                    except Exception:
                        pass
                if pp is not None and sys.exc_info()[0] is not None:
                    self._pipe = None
                pipe.shutdown(wait=False)
        # handoff: each sliding ring receives the last min(512, T) rows (row p % 512); the
        # rows older than the window are simply dropped, decode never looks at them
        t3 = time.perf_counter()
        n = min(WINDOW, t_total)
        p = torch.arange(t_total - n, t_total, device=self.device)
        rows = p % WINDOW
        for l in STEP37.sliding_layers:
            self.ring_k[l].index_copy_(0, rows, lin_k[l][p])
            self.ring_v[l].index_copy_(0, rows, lin_v[l][p])
        del lin_k, lin_v
        torch.cuda.empty_cache()
        if profile is not None:
            profile["handoff"] = profile.get("handoff", 0.0) + time.perf_counter() - t3
        self.pos = t_total
        t4 = time.perf_counter()
        out = self._lm_head(h[t_total - 1].unsqueeze(0))
        if profile is not None:
            profile["lm_head"] = profile.get("lm_head", 0.0) + time.perf_counter() - t4
        return out

    # ---- decode ------------------------------------------------------------

    def decode_step(self, token: int) -> torch.Tensor:
        """Place `token` at `self.pos`, run one decode step through the 45 layers, advance
        `pos`, return the next-token logits [V] fp32."""
        if self.pool is None:
            raise ValueError("decode needs the expert pool (construct with pool_records > 0)")
        p = self.pos
        if p >= self.pos_max:
            raise ValueError(f"decode position {p} past pos_max {self.pos_max}")
        tok = int(token)
        if not 0 <= tok < self.weights["embed"].shape[0]:
            raise ValueError(f"token {tok} outside the embedding table")
        x = self.weights["embed"][tok].unsqueeze(0)
        for l in range(STEP37.num_layers):
            x = self._decode_layer(x, self.weights["layers"][l], l, p,
                                   self._limit_e[l], self._limit_s[l])
        self.pos = p + 1
        return self._lm_head(x)

    def generate(self, prompt_ids, max_new: int, *, chunk: int = 256, eos: int | None = None):
        """Greedy free-run: prefill, take the argmax of the returned logits as the first
        token, then decode until `max_new` tokens exist (or EOS). Pool counters cover the
        steps after the first `max_new // 5` (the trace simulator's warmup). Returns
        (tokens, info)."""
        if max_new < 1:
            raise ValueError("max_new must be >= 1")
        if self.pool is not None:
            self.pool.reset_stats()   # every generation reports its own interval
        t0 = time.perf_counter()
        logits = self.prefill(prompt_ids, chunk=chunk)
        prefill_s = time.perf_counter() - t0
        tokens = [int(logits.argmax())]
        steps = []
        warmup = max_new // 5
        for i in range(1, max_new):
            self._pool_measure = i >= warmup
            t1 = time.perf_counter()
            logits = self.decode_step(tokens[-1])
            steps.append(time.perf_counter() - t1)
            nxt = int(logits.argmax())
            tokens.append(nxt)
            if eos is not None and nxt == eos:
                break
        self._pool_measure = False
        info = {
            "prompt_tokens": len(list(prompt_ids)), "new_tokens": len(tokens),
            "prefill_s": prefill_s, "steps_s": steps,
            "median_step_s": sorted(steps)[len(steps) // 2] if steps else None,
            "decode_s": sum(steps),
            "tokens_per_s": (len(steps) / sum(steps)) if steps else None,
            "pool": None if self.pool is None else {
                "records": self.pool.records, "hits": self.pool.hits,
                "misses": self.pool.misses, "evictions": self.pool.evictions,
                "bytes_read": self.pool.bytes_read, "hit_rate": self.pool.hit_rate(),
            },
        }
        return tokens, info

    # ---- pieces ------------------------------------------------------------

    def _prefill_chunk(self, x, r, kcache, vcache, pos0, kind, cos, sin, pool,
                       limit_e, limit_s, profile=None):
        """One prompt chunk through one decoder layer - the quality-harness composition:
        linear cache write, `attn_prefill` (cache_ring=False), fused 6-bit MoE over the
        transient per-layer pool. x bf16 [T, H] in, bf16 [T, H] out. `profile`, when a
        dict, collects per-phase wall-clock seconds (timing only, no numeric change)."""
        t_len = x.shape[0]
        hq = r["q_proj"].n // D
        ct, st = cos[pos0:pos0 + t_len][:, None, :], sin[pos0:pos0 + t_len][:, None, :]
        t5 = time.perf_counter()
        normed = ops.rms_norm(x, r["in_norm"])
        q = gemm(normed, r["q_proj"]).to(torch.bfloat16).reshape(t_len, hq, D)
        k = gemm(normed, r["k_proj"]).to(torch.bfloat16).reshape(t_len, HKV, D)
        v = gemm(normed, r["v_proj"]).to(torch.bfloat16).reshape(t_len, HKV, D)
        gate = gemm(normed, r["g_proj"])
        q = ops.rms_norm(q, r["q_norm"])
        k = ops.rms_norm(k, r["k_norm"])
        q, k = ops.rope_apply(q, k, ct, st)
        kcache[pos0:pos0 + t_len] = k
        vcache[pos0:pos0 + t_len] = v
        if profile is not None:
            profile["proj"] = profile.get("proj", 0.0) + time.perf_counter() - t5
        t6 = time.perf_counter()
        att = torch.empty(t_len, hq, D, dtype=torch.float32, device=self.device)
        attn_prefill(q.contiguous(), kcache, vcache, gate, att, pos0,
                     window=WINDOW if kind == "sliding" else 0, cache_ring=False)
        o = gemm(att.to(torch.bfloat16).reshape(t_len, hq * D), r["o_proj"])
        x = (x.float() + o).to(torch.bfloat16)
        if profile is not None:
            key = f"attn_{kind}"
            profile[key] = profile.get(key, 0.0) + time.perf_counter() - t6
        t7 = time.perf_counter()
        normed2 = ops.rms_norm(x, r["post_norm"])
        if pool is None:
            g = ops.silu_clamp(gemm(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                               gemm(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
            out = (x.float() + gemm(g, r["mlp_down_proj"])).to(torch.bfloat16)
            if profile is not None:
                profile["dense"] = profile.get("dense", 0.0) + time.perf_counter() - t7
            return out
        ids, wt = ops.router_top8_batch(normed2, r["router"], r["router_bias"])
        slots = ids.reshape(-1).contiguous()
        row_token = torch.arange(t_len, dtype=torch.int32, device=self.device) \
            .repeat_interleave(TOPK)
        h_buf = torch.empty(t_len * TOPK, INT, dtype=torch.bfloat16, device=self.device)
        out_rows = torch.empty(t_len * TOPK, H, dtype=torch.float32, device=self.device)
        fused_moe6(normed2, row_token, wt.reshape(-1).contiguous(), slots, pool, h_buf,
                   out_rows, STEP37, limit=limit_e)
        acc = combine_rank_order(out_rows, t_len, TOPK)
        acc = acc + shared_expert(normed2, r["share_gate_proj"], r["share_up_proj"],
                                  r["share_down_proj"], limit=limit_s)
        out = (x.float() + acc).to(torch.bfloat16)
        if profile is not None:
            profile["moe"] = profile.get("moe", 0.0) + time.perf_counter() - t7
        return out

    def _decode_layer(self, x, r, l, p, limit_e, limit_s):
        """One token through one decoder layer at absolute position p - the steploop
        composition: 8-bit GEMVs, per-head norms, rope at p, cache write, `attn_decode`
        (full prefix or the ring), per-rank 6-bit GEMV experts, shared expert."""
        kind = "full" if l in STEP37.full_layers else "sliding"
        cos, sin = (self.cos_full, self.sin_full) if kind == "full" else \
                   (self.cos_sl, self.sin_sl)
        normed = ops.rms_norm(x, r["in_norm"])
        hq = r["q_proj"].n // D
        q = gemv(normed, r["q_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
        k = gemv(normed, r["k_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
        v = gemv(normed, r["v_proj"]).to(torch.bfloat16).view(1, -1, D)[0]
        gate = gemv(normed, r["g_proj"]).to(torch.bfloat16).float().reshape(-1)
        q = ops.rms_norm(q, r["q_norm"])
        k = ops.rms_norm(k, r["k_norm"])
        q, k = ops.rope_apply(q, k, cos[p:p + 1], sin[p:p + 1])
        if kind == "full":
            kc, vc = self.full_k[l], self.full_v[l]
            slot, visible, start, window = p, p + 1, 0, 0
        else:
            kc, vc = self.ring_k[l], self.ring_v[l]
            slot = p % WINDOW
            visible = min(p + 1, WINDOW)
            start = p - visible + 1
            window = WINDOW
        kc[slot] = k
        vc[slot] = v
        att = torch.empty(hq, D, dtype=torch.float32, device=self.device)
        attn_decode(q.contiguous(), kc, vc, gate, att, start, visible, window=window)
        o = gemv(att.to(torch.bfloat16).reshape(1, -1), r["o_proj"])
        x = (x.float() + o).to(torch.bfloat16)
        normed2 = ops.rms_norm(x, r["post_norm"])
        if l not in STEP37.moe_layers:
            g = ops.silu_clamp(gemv(normed2, r["mlp_gate_proj"]).to(torch.bfloat16),
                               gemv(normed2, r["mlp_up_proj"]).to(torch.bfloat16), limit_e)
            return (x.float() + gemv(g, r["mlp_down_proj"])).to(torch.bfloat16)
        ids, wt = ops.router_top8(normed2, r["router"], r["router_bias"])
        slots = self.pool.slot_rows(self._pool_idx[l], ids, measure=self._pool_measure)
        base = self.pool.pool.data_ptr()
        hg = torch.zeros(TOPK, 2, INT, device=self.device, dtype=torch.float32)
        moe6_gateup(base, slots, normed2.float().reshape(-1), hg, STEP37)
        acc = torch.zeros(H, device=self.device, dtype=torch.float32)
        for i in range(TOPK):
            hh = ops.silu_clamp(hg[i, 0], hg[i, 1], limit_e)
            yr = torch.zeros(1, H, device=self.device, dtype=torch.float32)
            moe6_proj(base, slots[i:i + 1], hh.contiguous(), yr, STEP37, "down")
            acc = acc + wt[i] * yr[0]
        sh = ops.silu_clamp(gemv(normed2, r["share_gate_proj"]).to(torch.bfloat16),
                            gemv(normed2, r["share_up_proj"]).to(torch.bfloat16), limit_s)
        acc = acc + gemv(sh.reshape(1, INT), r["share_down_proj"])[0]
        return (x.float() + acc).to(torch.bfloat16)

    def _lm_head(self, x: torch.Tensor) -> torch.Tensor:
        hn = ops.rms_norm(x, self.weights["final_norm"])
        return gemm(hn, self.weights["lm_head"]).reshape(-1)

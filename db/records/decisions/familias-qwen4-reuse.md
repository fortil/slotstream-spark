# familias-qwen4-reuse
Date: 2026-12-04
Decision: QWEN4_REUSE_MAP (what of the model-family playbook carries to Qwen4-35B-A3B unchanged, what has to be parametrized, and what only applies to Step-3.7-Flash; written from the code and records listed under Evidence before any Qwen4 kernel, packer or spec exists, so the Qwen4 plan starts from a classified inventory)
Evidence: slotstream_spark/model/families/step37.py, slotstream_spark/model/spec.py, slotstream_spark/model/families/loader.py, slotstream_spark/model/families/quantize.py, slotstream_spark/model/families/backend_ops.py, slotstream_spark/runtime/step37_engine.py, slotstream_spark/kernels/vendored.py, slotstream_spark/kernels/rows.py, slotstream_spark/kernels/fused_moe_affine.py, slotstream_spark/model/ngram_hash.py, slotstream_spark/model/reference_torch.py, slotstream_spark/engine/tokenizer.py, slotstream_spark/server/template.py, slotstream_spark/engine/prefill_schedule.py, slotstream_spark/memory/ledger.py, third_party/transformers-5.19.0-qwen4_exp/transformers-v5.19.0-modeling_qwen4_exp.py, third_party/transformers-5.26.0-qwen4_moe/transformers-v5.26.0-modeling_qwen4_moe.py, third_party/qwen4-35b-a3b-metadata/, db/records/decisions/familias-dm7-step-weights-v3.md, db/records/decisions/familias-dm6-dm12-coexistence.md, db/records/measurements/familias-step-h3-workloads.md, audit/revision-qwen4-fases01.md
Reversal: amend this record when a Qwen4 slice shows that a classification is wrong.

## 1. Two playbooks, not one

The repo already serves the Qwen4 math. Qwen3.8-Flash-Next (architecture `qwen4_exp`, the first family of this repo) and Qwen4-35B-A3B (architecture `qwen4_moe`, transformers 5.26.0) share the text model class by class: Gated DeltaNet, the sparse-attention indexer, the gated attention, the softmax router, the fused gate/up experts with a gated shared expert, the hyper-connections, the hashed n-gram embedding with its PLE layer, the decoder-layer order and the final mixer. A diff of the two reference files (`third_party/transformers-5.19.0-qwen4_exp/` against `modeling_qwen4_moe.py` of tag v5.26.0) shows changes only in cache plumbing, position handling and the reset of the n-gram context between packed sequences. So the Qwen4 family inherits from two places: the STEP37 vertical (Mix B weights, the 6-bit expert kernels, the CLOCK pool, the serving loop) and the Qwen3.8 engine (the layer kernels for this architecture). Only the sizes differ:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Step-3.7-Flash |
|---|---:|---:|---:|
| hidden size | 2560 | 2048 | 4096 |
| decoder layers | 48 | 40 | 45 |
| sparse-attention layers | 12 | 10 | 12 full + 33 sliding |
| Gated DeltaNet layers | 36 | 30 | 0 |
| attention heads / KV heads / head dim | 24 / 2 / 256 | 16 / 2 / 256 | 64 or 96 / 8 / 128 |
| GDN value heads / key heads | 48 / 16 | 32 / 16 | n/a |
| experts, top-k, expert intermediate | 512, 10, 640 | 256, 8, 512 | 288, 8, 1280 |
| MoE layers | 48 | 40 | 42 |
| routed expert parameters | 120,795,955,200 | 32,212,254,720 | 190,253,629,440 |
| hyper-connection rank (`hc_lowrank`) | 320 | 256 | n/a |
| PLE embedding dim | 2560 | 2048 | n/a |
| n-gram table rows, base | 320,001,536, 20,000,000 | 160,003,584, 10,000,000 | n/a |

Sources of the columns. Qwen3.8-Flash-Next: `third_party/qwen38-flash-next-metadata/config.json`, with the expert parameters as 48 layers x 512 experts x 3 x 640 x 2560 and the rows as 16 heads of about 20,000,000 (`ngram-format.md`: 320,001,536 rows). Qwen4-35B-A3B: checkpoint `config.json` and the safetensors headers of revision 849378c8db0d4537b7c6731738147378729d8920 (1,466 tensors, 56,823,261,808 bf16 parameters plus 35 int64). Step-3.7-Flash: `STEP37` and 12,096 experts x 3 x 1280 x 4096.

## 2. Reusable unchanged

- `quantize_affine_groups` (`model/families/quantize.py`): the canonical MLX affine quantizer for 4, 6 and 8 bits with group 32 or 64. It quantizes any 2-D tensor whose K is a multiple of the group, so it covers Qwen4 experts, residents and n-gram rows alike.
- `affine_ref.pack6`, `unpack6`, `dequant` (`kernels/affine_ref.py`): bit layout of the 6-bit stream, independent of the model.
- `ExpertRecordLayout` (`model/spec.py`): the nine contiguous 4096-aligned pieces of one expert record. A Qwen4 expert (gate and up `[512, 2048]`, down `[2048, 512]`) gives the same nine pieces with every offset and length a multiple of 4096.
- `AffineWeight` and the 8-bit `gemv` / `gemm` (`kernels/gemv_affine.py`, `kernels/gemm_affine.py`): shape-driven through `tuning.config_for(n, k, bits, gs)`. The Qwen4 projections only need tuning entries for their shapes.
- `moe6_gateup`, `moe6_proj`, `fused_moe6` (`kernels/moe_gemv_affine.py`, `kernels/fused_moe6_affine.py`): every offset comes from `spec.expert_record.piece()` and every tile size from `spec.hidden_size`, `spec.moe_intermediate` and `spec.top_k`. Called with a Qwen4 spec and `limit=0.0` they are the Qwen4 expert kernels. `combine_rank_order` sums the ranks of one token in router rank order once it receives `K`, but its default is `K = TOPK = 10`, the Qwen3.8 top-k, so a Qwen4 caller has to pass `K=spec.top_k` as the `fused_moe6` docstring says.
- `rope_tables(dim_rotary=64, theta=10,000,000)` and `rope_apply`: the text-only Qwen4 rope is the HF rotate-half form on the first 64 of 256 dims with theta 10,000,000 and no scaling, which is what these two functions compute without the `llama3` argument.
- `Step37Pool.slot_rows` (the CLOCK second-chance rule of `runtime/step37_engine.py`): the rule knows keys `(pool_layer, expert)` and nothing about the family.
- `clock_hit_rate` (`tools/trace_family.py`) and `tools/h_curve.py`: the simulator takes ids, a capacity, a layer count and an expert count.
- `server/tool_calls.py`: parses `<tool_call>`, `<function=NAME>`, `<parameter=KEY>`, which is the Qwen4 tool-call format in `tokenizer-compat/chat_template.jinja`.
- `make_record`, `make_pool`, `oracle_proj` (`tests/t0/families/synth_step37.py`): each takes a spec argument.

## 3. Parametrizable (works for Qwen4 after a constant or a field moves into the spec)

- `rms_norm` (`model/families/backend_ops.py`): Qwen4 stores its norm weights in the same `weight + 1` convention as Step-3.7 (`Qwen4MoeTextRMSNorm` multiplies by `1.0 + weight`), but the function fixes `RMS_EPS = 1e-5` and Qwen4 declares `rms_norm_eps = 1e-6`. The epsilon has to become an argument. The gated norm at the GDN output is a different op: `Qwen4MoeTextRMSNormGated` multiplies by `weight` with no `+1`.
- `ModelSpec` (`model/spec.py`): the MoE-facing fields (`hidden_size`, `moe_intermediate`, `top_k`, `group_size`, `expert_record`, `pool_layer_map`, the bit widths) are read by attribute and transfer as they are. Its attention and router fields (full and sliding layers, head counts, rope per type, SwiGLU limits, router bias and scaling, `attn_gate`) describe Step-3.7 only, so Qwen4 needs its own spec object that carries the MoE fields under the same names plus the GDN, indexer, hyper-connection and PLE geometry.
- `MixBLoader` (`model/families/loader.py`): `FORMAT`, `STEP37` and `router_bias` are module constants. The artifact convention (`experts.bin`, `residents.safetensors` with `.qwords`, `.qscales`, `.qbiases`, a manifest checked against the spec) transfers; the router bias accessor does not (Qwen4 has none).
- `Step37Pool` and the preflight of `step37_engine.py`: `TOPK`, `RECORD_WORDS`, the ring and cache sizes, `RESIDENTS_MIB` are taken from `STEP37` at import time. Qwen4 needs the pool sized by its own record and the preflight to count GDN states and the QSA caches instead of the sliding rings.
- `SpecLedger` and `plan_step37` (`memory/ledger.py`, `memory/planner.py`): `KV_BYTES_PER_POSITION` is 8 x 128 x 2 x 2 for Step-3.7; Qwen4 has 2 KV heads of dim 256 in 10 layers (2,048 B per position per layer). `STEP37_RECORD_BYTES` and the `t_model` constants are Step measurements.
- `QSAShapes` (`kernels/vendored.py`): already a dataclass, so a Qwen4 instance is `QSAShapes(num_q_heads=16, num_kv_heads=2, head_dim=256, index_heads=4, index_dim=128, ratio=4, budget=2048, rotary_dim=64, rope_theta=1e7)`. The vendored vLLM QSA ops and the FLA gated-delta-rule ops behind it have only run at 24 and 48 heads; whether they accept 16 and 32 heads is untested (section 5).
- `hc_mix` and the GDN adapters (`kernels/vendored.py`): shape-driven (`v.shape[2] // q.shape[2]`, `hc_count` argument, projections through `gemv`), and `gemv` accepts 8-bit `AffineWeight`, so the hyper-connection and GDN projections can read Mix B residents.
- `NgramHasher` (`model/ngram_hash.py`): three constants of Qwen3.8 are baked in. `from_seed` defaults to `ngram_vocab_size_base = 20_000_000` where Qwen4 has 10,000,000, so the sizes, offsets and ids come out of another table unless the base is passed or the hasher is built from the checkpoint buffers with `from_buffers`. `padded_rows` and `shard_row` pad the total to a multiple of `N_SHARDS = 128`, which was also the Qwen3.8 `make_ngram_vocab_size_divisible_by`. Qwen4 pads to 512 and splits into 128 shards, two separate parameters: its shards hold 1,250,028 rows each (160,003,584 padded rows) where the module computes 1,250,025 (160,003,200). Left as is, every id from 1,250,025 on maps to the wrong row. The hash formulas (splitmix multipliers with seed 1234, the prime head sizes, the per-head modulo, the EOS segment reset with EOS 248044) are the official ones: with the Qwen4 buffers, `ids()` reproduces the official ids of one unpacked sequence. Qwen4 adds a segment reset on `seq_idx` for packed sequences that the module does not have.
- `ple_gather_gs32` and `embed_rows_affine` (`kernels/rows.py`): `PLE_VALUES = 160`, `PLE_NIB_BYTES = 80`, `PLE_GROUPS = 5` are a 4-bit group-32 row of 160 values, and `EMBED_VALUES = 2560`, `EMBED_ROW_BYTES = 1440`, `EMBED_GROUPS = 40` are a 4-bit group-64 row of the token embedding. A Qwen4 PLE row has 128 values and its token embedding 2048.
- `NgramSource` (`model/weights.py`): the layer key, the row bytes and the output width (2560) are fixed; the Qwen4 layer index is also 1, the row bytes and the width 2048 are not.
- `Tokenizer` (`engine/tokenizer.py`) and `server/template.py`: the template hash is looked up in `model.lock.json` unless another lock path is passed, so Qwen4 needs its own lock entry. `render_chat` calls the template with `enable_thinking=False`, which the Qwen4 template turns into `Reasoning effort is set to off.` and a closed `<think></think>` generation prompt, while the reference encoder defaults to `high`. The template takes `reasoning_effort` (`xhigh`, `high`, `low`, `off`) and `preserve_thinking`; the server passes the first when asked and never the second.
- `RefModel` (`model/reference_torch.py`): the plain-torch Qwen3.8 forward is driven by `cfg[...]` and injected accessors, and its layer math is the Qwen4 layer math. It multiplies ordinary norms by folded weights (`1 + w`, as the MLX checkpoint stores them) and the GDN gated norm by `w` directly, so an accessor for the official checkpoint has to add 1 to the ordinary norms only. Its MoE block is fp32 end to end (router values, expert activations and the accumulation), where the official path computes the experts in bf16 and accumulates in a bf16 `zeros_like`. It is a structural fp32 reference, not a bf16 oracle.
- Context limits: `MODEL_LIMIT = 262_144` (`engine/prefill_schedule.py`) and `MAX_WINDOW = 262_144` (`memory/ledger.py`) are the Qwen3.8 window. Qwen4 declares 1,048,576 positions, so the scheduler and the ledger have to read the limit from the spec, and each `QSACache` (`kernels/vendored.py`) builds its own RoPE table of `max_ctx` rows, 134 MB per layer at a million positions.

## 4. Specific to Step-3.7-Flash

- `attn_decode`, `attn_prefill` (`kernels/attn_step37.py`): GQA of 64 or 96 query heads over 8 KV heads with the 512-row sliding ring. Qwen4 has no sliding attention; it has a recurrent state in 30 layers and a paged sparse cache in 10.
- `router_top8` and `router_top8_batch`: sigmoid scores, selection by probability plus bias, renormalisation over the top-8 and the 3.0 scale. Qwen4 is a softmax in fp32 over bf16 logits, top-8, renormalised, cast back to bf16, with no bias and no scale.
- The SwiGLU clamps of layers 43 and 44, the llama3 rope scaling, the per-layer `g_proj` tensor and the `share_expert_dim` naming. Qwen4 clamps nothing, scales no rope, carries its attention gate in the second half of `q_proj`, and gates its shared expert with `sigmoid(shared_expert_gate(x))`.
- `Step37Engine` composition: layer-major prefill over linear KV caches, the ring handoff, the per-token GEMV loop. Qwen4 prefill is the chunked gated-delta-rule kernel plus the QSA prefill kernel, and its decode is the recurrent GDN step plus the QSA decode kernel.
- The preflight literals of `tools/amd/serve_step37.py` (`RESIDENTS_MIB = 8_200`, `RING_MIB = 70`) and the fixtures of `tools/amd/toolcall_step37.py`.

## 5. What neither path has

- Qwen4 shapes on a GPU. Every GDN, QSA, indexer and hyper-connection kernel in the repo ran at Qwen3.8 shapes only (gfx1151: 19/19 in `test_vendored_ops`).
- Mix B glue for the Qwen3.8 layers: `model/layers.py` reads 4-bit MLX weights and calls the 4-bit MoE kernels. The Qwen4 layers need the same ops fed from 8-bit `AffineWeight` projections and the 6-bit expert kernels.
- A softmax router op with a stable top-8 over 256 experts.
- The n-gram table policy for a 128-value row (resident or streamed, bit width, row format). Its size changes the plan: 160,003,584 rows of 128 values are 20,480,458,752 parameters, 38.15 GiB in bf16, against a routed expert set of 10,240 records of 2,555,904 B at 6-bit g64, 26,172,456,960 B or 24.38 GiB in total, which fits under the 74 GiB DM12 ceiling without streaming. The arithmetic is in the spec decision (`familias-qwen4-spec.md`).
- A bf16 oracle on the AMD host: the container carries transformers 5.15.0 and `qwen4_moe` arrives in 5.26.0. `RefModel` cannot stand in for it (section 3). The bf16 text model is 111.0 GB of weights, more than the free memory of the host, so the oracle has to load it layer by layer.
- The reference tokenizer. Qwen4 ships a tiktoken encoder (`encoding_qwen4.py`) whose token ids differ from the `tokenizer-compat/` Jinja path around control tokens; the model card recommends the encoder.
- A place for the MTP module. The checkpoint carries one MTP layer with its own MoE block of 256 experts (858,624,768 parameters); the text-only spec excludes it and does not count it among the 40 layers.

## 6. Bias to avoid again

Two Step-3.7 tables were wrong for using the 4-bit record where the 6-bit one was in play (`familias-step-h3-workloads.md` section 2 and the pool correction in `familias-step-h4-serving.md`). Every Qwen4 capacity has to be computed with the record of the policy actually chosen: 2,555,904 B at 6-bit g64 gives 420 records per 1 GiB chunk, 3,342,336 B at 8-bit g64 gives 321.

## 7. Review

The adversarial review of this record and of the vendored checkpoint metadata (`audit/revision-qwen4-fases01.md`, brief in `audit/BRIEF-qwen4-fases01.md`, 2026-12-04) returned APROBAR_CON_AJUSTES. It confirmed that the two text models share their math class by class and that the per-category parameters and the expert record sizes of sections 1, 2 and 5 are right. It found no blocking issue and seven major ones, all applied above: `rms_norm` carries the wrong epsilon for Qwen4, `NgramHasher.from_seed` defaults to another vocabulary base, the n-gram shard boundary of the record was off by one (the module computes 1,250,025 rows per shard), `combine_rank_order` defaults to top-10, `RefModel` computes its MoE block in fp32, the context limit of the scheduler and the ledger is a constant, and `SHA256SUMS` lists the model card under the name `README.md`, which is a different file here. The minor findings are applied too: the bf16 parameter total (56,823,261,808, plus 35 int64), the token embedding row of `kernels/rows.py`, the GDN gated norm that takes no `+1`, the defaults of the compat tokenizer, and the rounding of 24.38 GiB.

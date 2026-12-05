# familias-qwen4-spec
Date: 2026-12-04
Decision: QWEN4_SPEC_FROZEN_POLICY_REVIEWED (the geometry of Qwen4-35B-A3B is frozen in slotstream_spark/model/families/qwen4.py and checked against the vendored checkpoint; the weight policy is residents 8-bit g64 with the small gates in bf16, routed experts 6-bit g64 in the CLOCK pool and the n-gram table resident at 6-bit g64, which holds every expert under the 74 GiB DM12 ceiling with 23.96 GiB to spare; k3.1 and GLM-5.4 reviewed it in parallel on 2026-12-04, both returned APROBAR_CON_AJUSTES and their adjustments are applied in this version; a confirmation round on the points where they did not coincide is logged in section 14; no packer, kernel or engine change is written until the project owner accepts the record)
Evidence: slotstream_spark/model/families/qwen4.py, tests/t0/families/test_qwen4_spec.py, tests/t0/families/test_qwen4_metadata.py, third_party/qwen4-35b-a3b-metadata/, third_party/transformers-5.26.0-qwen4_moe/, third_party/qwen38-flash-next-metadata/MODEL_CARD.md, third_party/vendor/vllm-187a0eb9/qwen4_exp_ops/qsa.py, audit/BRIEF-qwen4-fase23.md, audit/revision-qwen4-fase23.md, audit/critica-qwen4-fase23-glm.md, db/records/decisions/familias-qwen4-reuse.md, db/records/decisions/familias-qwen4-checkpoint.md, db/records/decisions/familias-dm6-dm12-coexistence.md, db/records/decisions/familias-dm7-step-weights-v3.md, db/records/measurements/familias-step-h2-mix.md, db/records/measurements/familias-step-h3-spike.md, db/records/measurements/familias-step-h3-pack.md, db/records/measurements/familias-step-h3-quality.md, db/records/measurements/familias-step-h3-workloads.md, db/records/measurements/familias-step-h4-serving.md
Reversal: amend the policy fields of the spec (`residents_bits`, `experts_bits`, `ngram_bits`, `ngram_policy`) when a quality or memory gate measured on the target says otherwise, and `ngram_bits` when the ladder of section 5.4 picks another rung; the geometry changes only with another checkpoint revision.

## 1. Scope

The text model only. The checkpoint's vision tower (446,571,248 parameters) and its one MTP layer (858,624,768 parameters, with a MoE block of 256 experts of its own) are excluded. One sequence at a time, as the Step-3.7 serving path does, with a 32,768-position window out of the 1,048,576 the checkpoint declares. Every cache is built for that window (`serving_window`), never for the declared limit (`max_positions`). Packed sequences are out of the first iteration: the official n-gram context also resets on `seq_idx` there and the repo's hasher does not implement it.

## 2. Frozen geometry

Every value below is a field of `QWEN4` and is compared against the vendored `config.json` or `tensors.csv` by `tests/t0/families/test_qwen4_spec.py`. The source is revision 849378c8db0d4537b7c6731738147378729d8920 (`familias-qwen4-checkpoint.md`).

| Block | Value |
|---|---|
| layers | 40, all MoE; sparse attention at 3, 7, ..., 39 (10 layers), Gated DeltaNet in the other 30 |
| hidden size, hyper-connections | 2048; 4 streams (8192 wide), rank 256; one hyper-connection block per attention side and per MLP side, plus a final mixer that feeds `lm_head` with no norm after it; the norm of each block is grouped per stream (2048) and its write gate is `2 * sigmoid(block_inject_weight(normed) / 4)` |
| sparse attention | 16 query heads, 2 KV heads, head dim 256, scale 256^-0.5; `q_proj` is `[8192, 2048]` in 16 blocks of 512 rows, 256 of query then 256 of output gate per head (the modeling views the output as 16 heads of 512 and splits each one in half); the gate is a sigmoid on the attention output; RoPE theta 10,000,000 on the first 64 dims, no scaling |
| indexer | 4 query heads and 1 key head of dim 128, `index_qk_proj` `[640, 2048]` with the 4 query heads in the first 512 rows and the key head in the last 128; keys pooled 4 positions at a time (mean in fp32, then norm, then rope at the group start), scores `relu(q.k)` summed over heads in fp32 and divided by sqrt(128); budget 2048 tokens (512 groups) plus the tail |
| Gated DeltaNet | 16 key heads and 32 value heads, both of dim 128; `in_proj_qkv` `[8192, 2048]` split into query (2048 rows), key (2048) and value (4096), `in_proj_z` `[4096, 2048]`, `out_proj` `[2048, 4096]`, `in_proj_b` and `in_proj_a` `[32, 2048]` (beta and decay); conv kernel 4; state fp32 `[32, 128, 128]` per layer; output gate sigmoid |
| MoE | 256 routed experts, top-8, intermediate 512; shared expert of intermediate 512 with a sigmoid gate; gate and up stored fused as `gate_up_proj` `[256, 1024, 2048]` and split by `chunk(2, dim=-1)` of the output, rows 0 to 511 gate and 512 to 1023 up; `down_proj` `[256, 2048, 512]` |
| router | softmax in fp32 over bf16 logits, top-8, renormalised over the 8, cast back to bf16; no bias, no scale |
| norms | ordinary RMSNorm `(1 + w) * x / rms` in fp32, eps 1e-6, with `w` stored unfolded in the checkpoint; the gated norm at the GDN output multiplies by `w` with no `+1`; the PLE norms and the hyper-connection norms are grouped per stream (2048) |
| activation | `hidden_act` silu, read by the SwiGLU of the routed and the shared expert, by the GDN conv and by the PLE conv |
| PLE and n-gram table | decoder layer 1; 16 heads (3-gram, 8 heads per order), the first 16 primes after 10,000,000, seed 1234; 160,003,086 rows padded to 160,003,584 (multiple of 512) in 128 shards of 1,250,028 rows, 128 values per row; `key_proj` `[8192, 2048]`, `value_proj` `[2048, 2048]`, conv kernel 4 at dilation 3 |
| tokenizer and chat format | tiktoken, vocabulary 248,320; hash EOS 248044; generation stops on 248046 or 248044; no BOS is prepended; `preserve_thinking` defaults to true; `generation_config.json` declares temperature 1.0, top-k 20 and top-p 0.95 with sampling on |

The fields carry the shapes. For every formula that has no field (the attention scale, the indexer scoring, the RoPE placement at the start of each pooled group and its causal tail, the hyper-connection gates, the PLE gate with its signed square root, the GDN L2 normalization and its scale), the vendored modeling file of transformers 5.26.0 is the reference, and the goldens of the kernel and glue tests derive from it. The spec test ties the spec's literals to lines of that file by text; it executes nothing.

## 3. Numeric contract: where the repo's defaults are wrong for Qwen4

These traps change numbers silently if they are left as they are. The first seven come from `familias-qwen4-reuse.md`; the rest from the first review of this record.

- `rms_norm` (`model/families/backend_ops.py`) fixes eps 1e-5. Qwen4 declares 1e-6.
- `NgramHasher.from_seed` defaults to a vocabulary base of 20,000,000; Qwen4 has 10,000,000. Its shard map pads to 128; Qwen4 pads to 512 and splits into 128 shards, so from id 1,250,025 on every row is wrong until the divisor and the shard count become two separate parameters.
- `combine_rank_order` (`kernels/fused_moe_affine.py`) defaults to `K = 10`, the Qwen3.8 top-k. Qwen4 needs `K=8`.
- `kernels/rows.py` decodes PLE rows of 160 values at 4-bit g32 and token embedding rows of 2560 values, and it decodes 4-bit nibbles only. Qwen4 has 128 and 2048 values per row, so the 6-bit PLE gather and an 8-bit embedding gather are new kernels, not a change of constants.
- `engine/prefill_schedule.py` and `memory/ledger.py` cap the context at 262,144. Qwen4 declares 1,048,576.
- `RefModel` (`model/reference_torch.py`) computes its MoE block in fp32. The official path is below.
- `engine/tokenizer.py` renders with `enable_thinking=False`, which the Qwen4 template turns into effort `off`; the reference encoder defaults to `high`.
- Norm fold. The checkpoint stores every ordinary norm weight unfolded and the official path computes `(1 + w)` in fp32. `MixBLoader.norm_weight` hands out the raw weight and Step's layer adds the 1. The consumers of the Qwen3.8 path expect the folded weight: `reference_torch.rmsnorm` and `model/layers.py` multiply by `1 + w`, and `kernels/vendored.gemma_weight` subtracts 1 from a weight that an MLX conversion already folded. Rule: the artifact stores raw bf16 `w`; each consumer receives its convention computed once in fp32 from it (`w.float()` for the vendored kernels, `(1 + w).float()` for the torch paths); nobody folds or unfolds in bf16, which rounds twice; the gated GDN norm gets `w` as it is. One golden per ordinary norm class (the 81 hyper-connection norms, `q_norm` and `k_norm`, the two indexer norms, the three PLE norms) that fails under the other convention.
- MoE accumulation. The official path casts the top-8 routing weights back to bf16, scales each expert's output by that weight and adds the outputs into a bf16 buffer in ascending expert id (`modeling_qwen4_moe.py` lines 686 to 702 and 723). The engine's kernels keep the weights in fp32 and sum in router rank order in fp32 (`moe_gemv_affine._rank_sum`, `fused_moe6_affine`; `model/layers.py` lines 343 to 347). The engine keeps its numerics. Two references bound them: fp64, with the kernel tolerances of section 12, and the bf16 oracle, against which the deviation is measured at the first host window and then recorded. Until that measurement, parity means parity with fp64.
- `_gemm_weight` (`model/layers.py` lines 49 to 56) sends only 4-bit `AffineWeight` projections to the dense GEMM. An 8-bit resident returns None and the prefill falls to the per-row GEMV path with no warning, although `gemm_affine` runs 8-bit weights. The Qwen4 glue has to send its 8-bit residents to the GEMM and a test has to pin it.
- `SeqState` (`model/layers.py` line 108) builds each `QSACache` without shapes, so the default of 24 query heads applies (`kernels/vendored.py` line 106). The Qwen4 glue passes a `QSAShapes` built from the spec: 16 query heads over 2 KV heads of dim 256.
- The caches are sized by `serving_window`, 32,768. At the declared limit of 1,048,576 positions the KV of the 10 attention layers would be 21,474,836,480 B and each layer would add a RoPE table of 134,217,728 B; at 32K they are 671,088,640 B and 41,943,040 B.
- The QSA tile. `third_party/vendor/vllm-187a0eb9/qwen4_exp_ops/qsa.py` lines 681 and 682 take the GQA group size from the shapes (`q.shape[1] // k_cache.shape[2]`) and pad it to the next power of two for `BLOCK_M`. Qwen4's 16 query heads over 2 KV heads give 8, where Qwen3.8's 24 over 2 gave 16, and `BLOCK_M` enters both `tl.dot` calls (lines 168 and 184). Whether Triton 3.8.0 on gfx1151 accepts M = 8 is not known until the first GPU run. If it does not, the fix is one line at each of the two sites (lines 682 and 787), `max(16, ...)`, because the query load and the output store already mask `head_offsets < GROUP_SIZE` (lines 104 and 203). No head count is frozen in that kernel or in the indexer: the indexer pads its head count to a power of two and the FLA kernels take theirs from the shapes. The tuning thresholds of `qsa.py` key on rows times KV heads.
- Sampling and chat defaults. `generation_config.json` declares temperature 1.0, top-k 20 and top-p 0.95 with sampling on; `engine/sampler.py` defaults to 0.8, 40 and 0.95. The reference encoder adds no BOS. `preserve_thinking` is true by default in the encoder and in the template, and the server never passes the flag. All of it is frozen in the spec.

## 4. Tokenizer and chat format

The reference path is the tiktoken encoder (`encoding_qwen4.py`, `tokenization_qwen4.py`, `tiktoken.model` of 4.8 MB, Apache-2.0). It tokenizes message text with `allow_special=false`, so text can never become a control token, and the model card recommends it. The Jinja template in `tokenizer-compat/` prints the same text but not always the same ids: `<think>` inside a user message is three tokens through the encoder and four through the compat tokenizer (the example of `README-tokenizer.md`). The compat template also uses the `generation` tag of transformers, which the repo's `Tokenizer` (plain jinja2) cannot compile.

The frozen format (`tokenizer-compat/chat_template.jinja`, SHA-256 `33d8fe1c...`, rendered in the spec test): a system block `<|im_start|>system\nReasoning effort is set to <effort>.` followed by the tools block when there are tools; user turns `<|im_start|>user\n...<|im_end|>\n`; tool results `<|im_start|>tool\n...\n<|im_end|>\n`; a generation prompt `<|im_start|>assistant\n<think>`, with `</think>` added when the effort is `off`. The efforts are `xhigh`, `high`, `low` and `off`, and the model default is `high`. A tool call is `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`, one block per call, a non-string value printed as JSON. `server/tool_calls.py` already parses that grammar. The effort has to be an explicit serving setting: the server default of thinking off would serve every request at effort `off`.

`preserve_thinking` decides whether the reasoning of earlier assistant turns stays in the context. With it false the encoder drops the reasoning of every assistant turn before the last user turn. It is frozen as true, the default of the encoder and of the template, and a serving setting may override it.

Decision of both reviews: port the reference encoder and give it its `model.lock.json` entries; keep the compat path out of the first iteration. Its goldens: ids with a literal `<think>` in a user message, a multi-turn history with tool results in order, reasoning kept between a tool call and its result, and text that looks like a tool call staying text. Where tiktoken and `tiktoken.model` exist, the encoder's render has to equal the template's on the cases of the spec test; neither is in the repo today, so that equality is a gate of the port and not a test that runs now.

## 5. The n-gram table: the decision

### 5.1 Size

160,003,584 rows of 128 values. The row format sets the cost: 256 B raw bf16, 136 B at 8-bit g64, 104 B at 6-bit g64, 80 B at 4-bit g32 and 72 B at 4-bit g64.

### 5.2 Memory under the DM12 ceiling

Terms for one sequence at a 32K window: residents 3,041,716,480 B, GDN states 62,914,560 B, conv states 1,622,016 B, KV 671,088,640 B, indexer keys 20,971,520 B, and a 6 GiB runtime allowance (the same figure the H2 sizing used; a placeholder until the preflight arithmetic exists, and where the three int64 hash buffers of 280 B are counted). That is 10,240,764,160 B (9.54 GiB) before the table and the pool. The ceiling is 74 GiB usable (MemAvailable 86.7 GiB on 2026-12-02 minus the 12 GiB floor). `pool_chunks()` in the spec computes the table below from the table's bits and group size; every record is the 6-bit one of 2,555,904 B (420 per 1 GiB chunk), never the 4-bit one of 1,769,472 B.

| Table | Experts | Table GiB | Pool: chunks (slots) | Need GiB | Spare GiB |
|---|---|---:|---:|---:|---:|
| bf16 | 6-bit | 38.15 | 25 (10,500) | 72.69 | 1.31 |
| 8-bit g64 | 6-bit | 20.27 | 25 (10,500) | 54.80 | 19.20 |
| 6-bit g64 | 6-bit | 15.50 | 25 (10,500) | 50.04 | 23.96 |
| 4-bit g32 | 6-bit | 11.92 | 25 (10,500) | 46.46 | 27.54 |
| 4-bit g64 | 6-bit | 10.73 | 25 (10,500) | 45.27 | 28.73 |
| 6-bit g64 | 8-bit | 15.50 | 32 (10,272) | 57.04 | 16.96 |
| 8-bit g64 | 8-bit | 20.27 | 32 (10,272) | 61.80 | 12.20 |

The whole expert set fits in every row: 10,240 records are 25 chunks at 6-bit (24.38 GiB) or 32 at 8-bit. So for Qwen4 the table is not a question of fitting next to a partial pool, as it would be for a larger model; it is a share of a budget that has room. What a smaller window does, in memory usable after the floor, experts at 6-bit: at 40 GiB usable the 6-bit table leaves 14 chunks (5,880 slots, 57% of the experts) and the 4-bit g64 table 19 (7,980 slots, 78%); at 26 GiB usable only the 4-bit tables still start a pool (4 chunks at g32, 5 at g64); at 21 GiB usable no resident table does. The H4 serving record documents a neighbor event that took MemAvailable down to about 26 GiB, which is about 14 GiB usable after the floor: under it no resident table runs and a streamed one gets 2 chunks. The ceiling is a baseline, not a promise.

### 5.3 What is known about the cost of each option

- Excluding the table. The design report of Qwen3.8-Flash-Next (arXiv:2608.30320v1, Table 7) trains the ablation model without the n-gram layer: loss 1.585 against 1.541 with the layer in second place, and an average of 45.44 against 47.94 over ten benchmarks (MATH 32.52 against 37.32, GSM8K 59.21 against 64.00, BBH 53.40 against 57.56). That is a model trained without the layer; zeroing the table of a model trained with it should be worse, which is an inference and not a measurement. The same report holds the tables off the accelerator and prefetches them from host memory, and Table 9 shows loss falling as the vocabulary grows (1.585, 1.553, 1.541, 1.534, 1.526 from none to 200x). The tables were read from the HTML version of the paper on 2026-12-04; the paper is not vendored and neither reviewer could check the transcription in the review copy.
- Quantizing the table. The community MLX build of the sibling model (`third_party/qwen38-flash-next-metadata/MODEL_CARD.md`) stores the tables at 4-bit g32 in both of its 4-bit builds. In the one the card recommends, `mixed-4_8bit`, the routed experts are at 4-bit g64 and every non-expert weight at 8-bit; its paired cost against bf16 on WikiText-2 (145 windows of 2048, 296,815 tokens) is +0.0128 nats per token, CI +0.0109 to +0.0148, 1.3% of PPL. That figure is a ceiling for experts and table together at 4 bits, with the residents at 8 bits as this policy has them; it does not isolate the table. The uniform 4-bit build, with the non-expert weights at 4 bits too, costs +0.1872 nats (+20.6%). The card measures 6-bit everything at +0.0013 nats (CI -0.0003 to +0.0029) and 8-bit at +0.0009, both indistinguishable from bf16 on that corpus, and finds the non-expert weights about 20 times more quantization-sensitive per parameter than the routed experts. The first draft of this record said the mixed build had its non-expert weights at 4 bits; both reviews corrected it. So the case for a 4-bit table is stronger than that draft made it: the community serves it in its recommended build. All of it was measured on the sibling model, with rows of 160 values, not on Qwen4.
- Streaming the table. The repo streams 4-bit g32 rows of 160 values for Qwen3.8 (`slotio` n-gram rows, `ngram-format.md`). Qwen4 needs rows of 128 values in another format, a corrected shard map and a gather that exists nowhere yet; nothing of it has run on the AMD host. At decode the ids of position t+1 depend on the token sampled at t. PLE sits in layer 1 and runs before that layer's attention, so once the token is sampled its 16 row reads (1,664 B at 6-bit) can overlap the embedding lookup and layer 0; a fallback has to budget the overlapped and the unoverlapped latency. In prefill the ids of a whole chunk are known and can be prefetched while layer 0 computes, which is what the vendor does.

### 5.4 Proposal

(a) Resident, 6-bit g64, 15.50 GiB. It leaves 23.96 GiB under the baseline ceiling with every expert in the pool, it uses the canonical quantizer and group size of the Step path, and it is one rung wider than the 4-bit format the community build shipped. Both reviewers chose it as the default: the baseline has the room, and the 3.58 GiB that 4-bit g32 would free (4.77 GiB for 4-bit g64) only matter between 45.27 and 50.04 GiB usable.

The row format is then decided by a ladder measured on the target:

1. Rungs: bf16 (the reference), 8-bit g64, 6-bit g64, 4-bit g64, 4-bit g32 (the community format). Every other weight stays at the policy of section 6 in every rung, so the ladder compares tables alone.
2. Corpora: WikiText-2 test, all 145 windows of 2048 tokens (296,815 tokens), re-tokenized with the Qwen4 encoder with ids and hashes published, and the Python and JSON corpus of the Step harness, re-tokenized the same way. The windows Step used are pinned by ids for another tokenizer and cannot be reused.
3. Statistic: the per-window NLL difference against the bf16 table, paired, with a bootstrap interval at 95% over windows (20,000 resamples), published per corpus.
4. Rule: a rung is accepted when the upper bound of its interval is under the bar in each corpus; the narrowest accepted rung is kept. An interval that crosses the bar decides nothing: windows are added until it is narrower than half the bar, from a second held-out corpus when WikiText-2 test runs out.
5. Bar: 0.3% of PPL, proposed. The first draft said 0.1%, which the window count cannot resolve. Scaled from the card's own intervals by the square root of the token count, the half-width is 0.26% to 0.42% at Step's 65,504 tokens and 0.12% to 0.20% at the card's 296,815; getting it under 0.05% takes 1.7 to 4.5 million tokens, more than WikiText-2 test has. Getting it under 0.15%, half the bar, takes 190,000 to 502,000 tokens depending on the variance of the rung. 0.3% is about half of what the whole 8/6 quantization cost Step (+0.517%), for one component of the model.

Until the ladder runs, 6-bit is the default and nothing claims its quality on Qwen4.

(b) Streamed is the fallback for the windows in which no resident table starts a pool: above about 12.5 GiB usable (9.54 GiB of fixed terms, a 2 GiB row cache and one chunk) and under 21 GiB usable. A 2 GiB cache is smaller than every resident table, so it also gives a wider pool in every window under 50 GiB usable: at 26 GiB usable, 14 chunks (5,880 slots, need 25.54 GiB) against 4 or 5 for the 4-bit tables; at the 14 GiB usable of the H4 event, 2 chunks (840 slots, need 13.54 GiB). Under 12.5 GiB usable the preflight refuses. It needs a row format, a shard map and a latency measurement that do not exist yet, so it is not built in this iteration; `ngram.bin` in shard order (section 7) keeps it a change of IO.

(c) Excluded is rejected: it saves 15.50 GiB that the baseline has, for a layer the vendor's own ablation prices at +0.044 loss and 2.5 benchmark points.

The decision both reviews confirmed: (a) at 6-bit as the default, with (b) deferred and (c) dropped.

## 6. Weight policy proposed

- Residents 8-bit g64: 2,782,920,704 parameters in 416 tensors (embeddings, `lm_head`, attention, GDN, hyper-connection mixes, shared experts, PLE projections), 2,956,853,248 B.
- Kept in bf16: 42,431,616 parameters in 475 tensors, 84,863,232 B: every norm weight, `A_log`, `dt_bias`, the conv taps, the router gates, `shared_expert_gate`, `in_proj_a`, `in_proj_b`, the indexer projection and the 80 residual write gates (`block_inject_weight`, `[4, 8192]` each). The router gates, `shared_expert_gate`, the write gates, `in_proj_a`, `in_proj_b` and the indexer projection are the bf16 list the community card gives for the sibling model. The norms and the taps stay bf16 because no affine kernel in the repo handles them as 2-D weights. The first draft quantized the write gates and still called the list the card's; both reviews caught it, and the gates are bf16 here for 2,457,600 B more.
- Routed experts 6-bit g64 in the pool: 26,172,456,960 B on disk, 24.38 GiB.
- N-gram table 6-bit g64 resident: 16,640,372,736 B.
- SwiGLU without clamp in every layer (`limit=0.0`); no rope scaling.

Why these widths: the Step path measured +0.517% PPL at this same 8/6 split (gate 2%, every window inside 0.55%, `familias-step-h3-quality.md`), and on the sibling architecture the community card puts 6-bit and 8-bit within noise of bf16. The first lever if the Qwen4 quality gate fails is the experts at 8-bit (57.04 GiB with the 6-bit table, 16.96 GiB spare). It is more than a repack: the pool kernels decode only the 6-bit stream (`moe_gemv_affine._moe6_proj`, `fused_moe6_affine._wtile6`), the 4-bit kernel belongs to Qwen3.8, and the generic affine GEMV runs 8-bit weights projection by projection. The lever costs an 8-bit decode kernel and an 8-bit prefill kernel with their tuning and parity, and then the repack. The reversal clause of DM7_3 understates the same lever for Step.

The token embedding is the one convention of this section still open. `Step37Engine` dequantizes `embed_tokens` to bf16 at load (`runtime/step37_engine.py` lines 96 to 98) and `resident_bytes()` counts it packed (540,344,320 B). Following Step costs 476,774,400 B more in the fixed terms; keeping it packed needs the 8-bit row gather that does not exist. Proposed: follow Step and count the bytes, because it needs no kernel; the preflight measures either way. It goes to the confirmation round (section 13).

## 7. Record layout and artifact

An expert record is the Step one at Qwen4 shapes: nine contiguous 4096-aligned pieces, 2,555,904 B (624 blocks), gate and up `[512, 2048]`, down `[2048, 512]`.

| Piece | Offset | Length |
|---|---:|---:|
| gate.weight | 0 | 786,432 |
| gate.scales, gate.biases | 786,432, 819,200 | 32,768 each |
| up.weight | 851,968 | 786,432 |
| up.scales, up.biases | 1,638,400, 1,671,168 | 32,768 each |
| down.weight | 1,703,936 | 786,432 |
| down.scales, down.biases | 2,490,368, 2,523,136 | 32,768 each |

`experts.bin`: 10,240 records in 25 chunks of 1 GiB, record id `layer * 256 + expert`, 6-bit MLX affine streams in uint32 words and bf16 scale and bias pairs packed two per word, as in `step37-mixb-v1`. `residents.safetensors`: the `.qwords`, `.qscales`, `.qbiases` of the 416 affine tensors, the 475 bf16 tensors and the three int64 hash buffers, with a manifest checked against the spec. `ngram.bin`: 160,003,584 rows of 104 B in id order, which is the order of the 128 checkpoint shards concatenated (shard s holds ids `s * 1,250,028` to `(s + 1) * 1,250,028 - 1`). That row-to-shard order follows the tensor-parallel comment of the vendored configuration file; it has not been checked against the weight shards, which are not in the review copy, so the pack compares the first and last row of every shard against the checkpoint before it writes the file. The shared expert stays a resident: three 8-bit projections, not a record. Artifacts on disk: 42.71 GiB next to the 105.87 GiB download.

## 8. Pool capacity and preflight

Capacity: `chunks = min(25, floor((usable - 10,240,764,160 - table) / 2^30))`, `slots = chunks * 420`. Above 50.04 GiB usable every expert is resident and the CLOCK pool stops missing after warm-up; below that the pool shrinks in whole chunks and the hit rate has to be measured on Qwen4 routing traces, as `familias-step-h3-workloads.md` did for Step with `clock_hit_rate`. The Step h-curve does not transfer: other layer count, other expert count, other record.

The preflight has to follow the lesson of the serving slice: one budget in bytes, every component counted (residents with the embedding in its chosen convention, the table, the pool fully committed, GDN and conv states, KV, RoPE tables and indexer keys for the window, chunk-proportional MoE workspaces and the temporaries of the GDN and sparse-attention chunk kernels, slack), compared with MemAvailable minus the 12 GiB floor, refusing when it does not fit. The 6 GiB allowance of section 5.2 is what that arithmetic replaces. Until it exists, `pool_chunks()` sizes no real run: both reviewers held to that under two labels (section 13, question 6).

## 9. Cost per decoded token (a projection, nothing measured)

A decoded token reads every resident weight once (3,041,716,480 B over 725 small GEMV calls: 415 affine projections once the embedding lookup is left out, and 230 bf16 gates), its 320 expert records (817,889,280 B over 40 MoE calls) and 16 table rows (1,664 B): 3,859,607,424 B, 3.59 GiB. At the 244.5 GB/s dense rate of the workloads record that is a 15.8 ms floor (63 tok/s). For an order of magnitude: the Step spike ran the 6-bit MoE top-8 at 75.2 GB/s untuned, which puts the Qwen4 experts at 10.9 ms (4.4 ms with the 2.5x tuning gain of the earlier A2 measurement, which the spike cites as precedent), and it spent about 80 ms on 6.16 GB of residents; Qwen4 has 3.04 GB over 725 smaller calls, so 30 to 60 ms untuned is the guess. The projection counts bytes only: it leaves out the launch overhead of the GEMV calls and of the expert calls. Estimate 45 to 75 ms per token, 13 to 22 tok/s, with every expert resident, batch 1, 32K. Prefill of 8,192 tokens is about 46.1 TFLOP of layer compute (5.63 GFLOP per token), 4.2 s at the spike's 10.9 TFLOPS band plus 3.8 s if the 25 chunks stream serially at 7.10 GB/s. None of these numbers has been measured; the gates below are set so that the first measurement replaces them.

## 10. Kernel and glue gaps, with effort

Effort is in focused days including tests, on the AMD host; the column sums to 20 to 30 days. Everything here waits for the host: the H4 session holds it, and no container may run until its owner releases it.

| Gap | What has to exist | Days |
|---|---|---:|
| Loader and artifact format | `MixBLoader` and the `step37-mixb-v1` format take the spec as a parameter: format name, record size, group size, tensor names and dtypes, and no router bias accessor for Qwen4. Written with the packer's contract and before the glue. | 1 to 2 |
| Softmax router | `kernels/topk_stable.py` already takes N and K from its arguments (`model/layers.py` line 343). What is left is the bf16 cast where the official path makes it, the batch path and the tests. | 0.5 |
| Expert kernels at Qwen4 shapes | `moe6_gateup`, `moe6_proj`, `fused_moe6` with `QWEN4`, tuning entries for 512 and 2048, parity against fp64, `combine_rank_order` called with `K=8` | 1 to 2 |
| Mix B glue for the Qwen3.8 layers | `model/layers.py` reads 4-bit MLX weights and sends only 4-bit ones to the dense GEMM; it has to read 8-bit `AffineWeight` projections, send them to the GEMM, fold the norms once in fp32, call the 6-bit expert kernels with `K=8` and pass a Qwen4 `QSAShapes` (16 query heads over 2 KV heads of dim 256: never run on GPU); GDN, hyper-connection, QSA and indexer ops through the vendored code | 3 to 5 |
| Engine loop | `Step37Engine` has the shape of Step (rings, Step rope, per-layer limits) and the Qwen3.8 engine is tied to slotio and the 4-bit MoE; Qwen4 needs its own loop over the pool and the glue | 2 to 3 |
| PLE and embedding rows | a gather for 16 rows of 128 values at 6-bit g64, and one for 2048-value embedding rows if the embedding stays packed; both are new kernels | 1 |
| `NgramHasher` and `NgramSource` | the hasher with base, pad divisor and shard count as parameters and goldens at ids 1,250,024, 1,250,025 and 1,250,028; `NgramSource` reads rows of 160 values through a gs32 gather and takes its buffer names from the Qwen3.8 layout: it needs the 128-value rows, the new gather and the checkpoint's names | 1 |
| Norms | `rms_norm` with an eps argument, the gated GDN norm, the decay and delta projections, `shared_expert_gate` | 0.5 |
| Pool, preflight and ledger | `Step37Pool` sizes, `preflight_need_mib`, `SpecLedger` and `plan_step37` read from the spec; the context limit from the spec in scheduler and ledger; caches sized by `serving_window` | 2 to 3 |
| Reference tokenizer | the tiktoken encoder behind the engine's tokenizer interface, with lock entries and the goldens of section 4 | 1 to 2 |
| Packer | Mix B pack of experts, residents and the table with the manifest, the fail-closed verifier of every record against a fresh quantization, and the shard check of the table | 2 to 3 |
| bf16 oracle | transformers 5.26.0 in a container built on the serving image (which pins 5.15.0). Two modes. Scoring: a layer-streamed run of the official model, since 111.04 GB of bf16 text weights do not fit in memory next to anything. Generation, for the tool-calling gates: the text model without the table resident (70,075,214,150 B, 65.26 GiB) and the n-gram rows read from disk, as the official modeling does when it leaves the table out of the device map. Generation needs 77.26 GiB of MemAvailable with the 12 GiB floor and the engine stopped: 86.7 GiB at the 2026-12-02 baseline, against 76.5 GiB measured on 2026-12-04 at 22:22 with the neighbor service running, which does not fit. Its run time is unmeasured. | 2, plus 1 |
| Serve and quality tools | `serve_qwen4.py` and `quality_qwen4.py` from the Step ones, the tool-call probe, trace capture, the ladder scorer | 3 to 4 |

## 11. Order of work

1. Without the host: the loader and the artifact format with the packer's contract, the `NgramHasher` and `NgramSource` parameters, the norm arguments and their goldens, the tokenizer port and its lock, and the tools, all unit-tested on synthetic weights.
2. First host window: pack and the exhaustive verification; parity of every kernel at Qwen4 shapes, with the sparse-attention adapter at 16 query heads before any throughput number is taken; the oracle container in both modes; the ladder of the table (section 5.4) with the rule as written; the runtime terms measured and the preflight arithmetic written from them.
3. Engine: the layer glue against the official path layer by layer on bit-identical weights, the engine loop, then the pool and the preflight.
4. Gates in the order of section 12, each one recorded under `db/records/`.

## 12. Gates proposed

Four kinds: the artifact is bit-exact, the numerics are compared with a stated tolerance, the behaviour of the pool and of the tool calls is checked for equivalence, and serving is measured with its conditions written down.

| Gate | Bar | Condition |
|---|---|---|
| Pack and artifact | every expert record equals a fresh quantization of its checkpoint tensor (codes, scales and biases), every resident tensor likewise, and the fail-closed verifier writes the manifest only on zero mismatches; the first and last row of every table shard equal the checkpoint's | as `familias-step-h3-pack.md` did for Step, in the geometries 512 x 2048 and 2048 x 512 where the packer has never run |
| Kernel parity | decode GEMV `rel_l2 <= 1e-6` against fp64; the fused prefill MoE against the Step limits of `fused_moe_rel_l2_max` (measured floor about 2.3e-3, limit 1e-2); router ids and scores; the ordinary norms under goldens that fail with the other convention and with eps 1e-5 | Qwen4 shapes, synthetic weights and checkpoint tensors |
| Sparse attention, GDN and PLE | each op against the official modeling at 16 query heads, on prompts that cross 2,048 tokens and the chunk boundaries of the prefill; the GDN chunk path against the recurrent one; PLE with the hash EOS and incremental context | first host window, before any throughput number |
| Engine against `RefModel` | prefill and decode logits within 1e-3 with equal argmax per step, as the Step engine tests did against a pure-torch reference | synthetic artifact, pool caps of 64 and 200 slots |
| Pool behaviour | hit and miss counts equal to the CLOCK simulator on a replayed trace; HIPGraph replay, slot move, duplicate ids in one call and the last page of the pool leave the results unchanged | the same small caps, so that the miss path really runs |
| PPL, WikiText-2 | within +2% of the bf16 oracle, target +1%, and every window inside 2% | the 145 re-tokenized windows, ids and hashes published |
| PPL, Python and JSON | within +1% | the code corpus, re-tokenized |
| Routing | top-8 overlap and KL against the oracle, with bars set before the engine is measured from the spread of the official path itself (bf16 against the fp32 reference on the same windows) | layer by layer first; Step's measured 0.9922 and 0.0032 nats are the precedent, not the bar |
| Table ladder | section 5.4: the narrowest rung whose paired 95% upper bound is under the bar in each corpus | both corpora, bf16 table as the reference |
| Tool-calling | normalized block gate over the 21 official-template prompts: mean greedy position agreement >= 95% and no function-name or argument-value divergence; then free-run on the engine against the oracle generating the same prompts: parseable blocks, same function names, equal argument values | efforts `high` and `off`; oracle in generation mode |
| Decode | proposed target `t_model` <= 100 ms at 32K (10 tok/s). Its origin is the byte projection of 45 to 75 ms plus the launch overhead that projection leaves out; Step's bar was 400 ms. Warm-up, pool state and the percentile are fixed before the run. | batch 1, every expert resident; then the reduced pool |
| Streamed regime | hit rate and `t_model` with a 14-chunk pool (5,880 slots, 57% of the experts) on Qwen4 traces of the three regimes Step used (WikiText-2, code, agents) | the 40 GiB window |
| TTFT | 8,192 tokens: the Step bar of 48 s (60 s with a 20% margin) stands as the ceiling of record. The projection is 8 s, so the result is reported with its breakdown (compute, expert IO, transients) and the bar is reset from it. | cold pool |
| Memory and soak | the preflight accepts just above and refuses just below its byte threshold; the peak stays inside the budget; 8 h within the leak bound of the Step soak harness (2,048 MiB of MemAvailable drop or GTT growth) | baseline window |

## 13. Questions and answers of the review cycle

Both reviewers were launched at the same time on a clean copy of the branch. GLM-5.4 says it did not open the k3.1 report, so its critique does not depend on it. Six answers are identical. The other two differ in label and prescribe the same work.

| # | Question | k3.1 | GLM-5.4 | Resolution |
|---|---|---|---|---|
| 1 | Resident 6-bit table as the default, or the 4-bit g32 table first | 6BIT_RESIDENTE | 6BIT_RESIDENTE | 6-bit. The first draft put the saving of 4-bit g32 at 4.8 GiB; it is 3.58 GiB (4.77 for 4-bit g64). The ladder decides. |
| 2 | Experts at 6 or at 8 | 6BIT | 6BIT | 6-bit. 8-bit is a kernel job, not a repack (section 6). |
| 3 | Build the streamed table in this iteration | NO | NO | Deferred; the band where it is the only way to run is 12.5 to 21 GiB usable (section 5.4). |
| 4 | A separate oracle container | SEPARADO | SEPARADO | An image built on the serving one, which stays at transformers 5.15.0. |
| 5 | Reference encoder only, or the compat path too | SOLO_ENCODER_REFERENCIA | SOLO_ENCODER_REFERENCIA | Encoder only (section 4). |
| 6 | Is the 6 GiB runtime allowance acceptable as a placeholder | MEDIR_ANTES | PLACEHOLDER_6GIB_OK | Same prescription under two labels: keep 6 GiB for the sensitivity tables, measure before any capacity or preflight is frozen (section 8). |
| 7 | Does the vendored QSA, indexer or FLA code assume 24 or 48 heads | RIESGO_BAJO | RIESGO_ALTO | Both facts hold in the source. No head count is frozen (k3.1), and `BLOCK_M` drops from 16 to 8 at 16 query heads and enters `tl.dot` (GLM-5.4); whether M = 8 compiles on gfx1151 is unknown. Same work: parity on GPU at 16 query heads before throughput, and a one-line fix in reserve (section 3). |
| 8 | Small pool in the first slice | AMBOS | AMBOS | Both: the small pool first so that the miss path runs, then the full one for serving. |

Three more questions come out of the first round and go to the confirmation round: the convention of the token embedding (section 6); whether the generation mode of the oracle is worth its memory condition or those gates wait for a window without the neighbor (section 10); and the bar of the ladder with its window counts (section 5.4).

## 14. Review log

Round 1, 2026-12-04 (brief `audit/BRIEF-qwen4-fase23.md`; both launched at 21:50 on a clean copy). k3.1 returned APROBAR_CON_AJUSTES (`audit/revision-qwen4-fase23.md`), so did GLM-5.4 (`audit/critica-qwen4-fase23-glm.md`). Neither found a blocker in the geometry, in the pin or in the viability of the 8/6 policy with a resident table. Every finding below was checked against the code and the Step records before it was applied.

- Both recomputed the figures from `tensors.csv` and from independent formulas and found them right, with three exceptions, all corrected: the saving of 4-bit g32 in question 1 (3.58 GiB, not 4.8), the 280 B of hash buffers that no term counted (now in the runtime allowance), and three figures of section 9 (6.16 GB of residents in the Step spike, the 2.5x gain as the precedent of an earlier measurement, and "two steps" for what is one rung).
- Both found the community card misread: the mixed build keeps the non-expert weights at 8 bits, so its +0.0128 nats is a ceiling for experts and table together (section 5.3).
- Both found the ladder unable to close the decision as written, and asked for paired intervals with a rule for the ones that cross the bar and for the 4-bit g64 rung (section 5.4).
- Both found the norm fold missing from section 3, the MoE accumulation and order undetermined, the loader absent from the gap list, the write gates quantized against the card, `preserve_thinking` unfrozen, and the gates short of the controls Step had to meet (artifact bit-exactness, routing bars calibrated on Qwen4, the origin of the decode and TTFT targets).
- Only k3.1: the brief claimed 23 tests and the two suites hold 15 (17 after this round); the streamed table can overlap layer 0 at decode; the arXiv source should be archived. The tables were read again from arXiv on 2026-12-04 and match; the paper stays out of the repo because its arXiv page lists only the non-exclusive license the authors gave arXiv, and the right to redistribute the PDF is not stated there.
- Only GLM-5.4: the 8-bit expert lever needs new kernels; the oracle needs a generation mode for two gates; the embedding convention is undecided; the dense GEMM takes 4-bit weights only; the caches have to be sized by the serving window; the QSA tile; and the 26 GiB sentence mixed MemAvailable with usable memory.
- Differences: questions 6 and 7 (section 13).
- Not verifiable in the review copy, by either: the weights (so the row-to-shard order of the table and the real layout of `q_proj` in the file), the behavior of Triton 3.8.0 on gfx1151 with `tl.dot` at M = 8, and the execution of the tests. k3.1 ran nothing; GLM-5.4 imported the spec module in isolation.

Round 2, the confirmation round. It puts to both reviewers the adjusted record, the two answers that differed in label and the three questions of section 13 that only one of them raised. All three engines failed at launch, between 22:51 and 23:10 of 2026-12-04, each on its own quota: k3.1 with its weekly 7-day limit (the message gives no reset time), gpro with its individual quota (resets in 81h6m from 22:52, around 08:00 local of 2026-12-08), and GLM-5.4 with a 429 usage-limit error on a 5-hour window (reset 13:16:06 local of 2026-12-05). No deliverable was produced. The k3.1 slot of the round is covered by an Opus agent launched with the same brief on the same clean copy, and one GLM-5.4 retry, with the round-1 k3.1 report in view, is scheduled at its reset; the r2 reports stay independent, each reviewer is told not to read the other's round-2 file. Both results are recorded in this section when they arrive.

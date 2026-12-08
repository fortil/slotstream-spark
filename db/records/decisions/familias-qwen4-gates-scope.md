# familias-qwen4-gates-scope
Date: 2026-12-08
Decision: QWEN4_ON_HOST_IS_THE_THREE_GATES (the real qwen4-mixb-v1 artifact, served by runtime/qwen4_engine.py with the torch backend at the decided QSA_BLOCK_M 8, passes three gates next to the resident neighbor under DM12: quality, as perplexity against the bf16 oracle on WikiText-2 and on code; tool-calling, as a teacher-forced half and a free-run half at efforts high and off; and memory and coexistence, as declared budget, preflight thresholds, peak, floor, neighbor GTT and leak bound. This is not production.)
Evidence: db/records/decisions/familias-qwen4-spec.md, db/records/measurements/familias-qwen4-engine-smoke.md, tools/amd/GATES-WINDOW.md
Reversal: a later spec amendment that adds or removes a section 12 row before production, or the owner reopening the pool size or soak duration

## Declared outside this point

Each item below stays required by the spec before production and is not measured or claimed here.

- Routing (spec line 185): the top-8 overlap and KL bars come from a bf16 against fp32 spread of the official path and are set before the engine is measured.
- Table ladder (spec line 186, and line 100 "nothing claims its quality on Qwen4"): until the ladder runs, no table rung is claimed for Qwen4.
- Decode (spec line 188): `t_model` <= 100 ms with every expert resident, which the engine's `ExpertPool` cannot hold because it requires `records < num_experts`.
- Streamed regime (spec line 189): hit rate and `t_model` with the 14-chunk pool.
- TTFT (spec line 190): the 8,192-token first-token time.
- The 8 h duration of the soak (spec line 191): the memory gate keeps the 2,048 MiB leak bound across the single quality engine process, which is a reduced window and says so.
- The streamed n-gram table (spec section 5.4b), deferred.
- Kernel tuning and any change under `slotstream_spark/`.
- The HTTP front and any serving configuration.
- The chat template work beyond calling the vendored reference encoder that the tool gate needs.
- Non-greedy sampling.
- Claims, README or `docs/measurements.md` figures and any marketing number.

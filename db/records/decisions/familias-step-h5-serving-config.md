# familias-step-h5-serving-config
Date: 2026-12-06
Decision: STEP37 serving configuration on AMD m5-a — pool 2048 records (24.96 GiB), serving window 32,768 tokens, single-sequence motor (one request at a time until a front with batching exists), pipelined upload; projected footprint ~58.3 GiB for Step + ~35.7 GiB committed by the resident router + ~8 GiB owner slack ≈ 92 GiB of the 124 GiB unified bank, ~32 GiB free; concurrency target for a future front: ~15 32K sequences (~1,668 MiB per sequence) — PROJECTION, not measurement.
Evidence: db/records/measurements/familias-step-h4-measurements.md (decode 2.61 tok/s with pool 4000, hit 0.913), the H2 CLOCK curve (hit ~0.86 at 2048, estimated), and the router slot change report (ia-local PR #230: resting 35,074 MiB, committed 35,656).
Reversal: if the router's per-token factor reverts to the historical 96 KiB/token in long contexts (the 5.4-vs-96 gap from the router report remains unexplained), the 2048 pool margin is lost — drop to pool 1024 or re-measure.
Note: this decision was made WITHOUT run measurements per the owner's order; hit/decode figures at 2048 remain estimates pending a real measurement.

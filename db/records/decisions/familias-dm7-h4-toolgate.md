# familias-dm7-h4-toolgate
Date: 2026-12-05
Decision: DM7_3_H4_TOOLGATE_CLOSED_FIXTURES_NORMALIZED (the H4 hard gate of free-run tool-calling closes as accepted-with-residuals: the bf16 free-run literal form is infeasible on the AMD box (TB-scale checkpoint OOMs the GPU) and the owner accepted the fixture-based type-aware normalized tier as the binding judge; function names correct in 19/19 blocks with zero quantization-attributable divergence, so the DM7 reversal clause (repack with higher-precision experts) is NOT triggered; the full pack stays final)
Evidence: db/records/measurements/familias-step-h4-measurements.md, .tasky/precheck/2026-12-05-h4-measurements/blocks_engine.json
Reversal: reopen DM7 if later evidence shows a quantization-attributable tool-call divergence (for example against a future layer-streamed bf16 reference), or if free-run behavior degrades in the soak.

## Owner decision (in session, 2026-12-05)

"Mi decisión es tu recomendación": accept the recommendation — judge the H4 gate against the S0.7 fixture ground truth with the type-aware normalized comparator instead of building the layer-streamed bf16 generator, close the gate as accepted-with-residuals, and do not trigger the DM7 reversal.

## Residual ledger (the 8 non-strict rows of 21)

Accepted as phrasing/format variance (the normalized tier's purpose): p04 calendar 'personal calendar' vs 'personal' (same calendar reference), p15/p16 email casing and punctuation, p17 body spacing, p18 quoted date inside filters, p19 added ORDER BY clause in a free-text filter (extra content, not a wrong value), p00 omitted optional unit parameter (enum with a default, the request already fixes it), p12 trailing slash in path.

Documented as genuine free-run choices (not blocking, recorded for traceability): p05 date resolved to 2024-03-03 where the fixture expects 2027-03-03 ("March 3rd" without a year lets the model pick), p13 pattern 'ratelimit' vs 'rate limit' (a different search token).

Free-behavior cases (no block produced): p03 asked a clarifying question for the underspecified "next Tuesday" and looped after the turn end; p20 deliberated past the 768-token cap. Against the frozen H3 teacher-forced evidence (bf16 emitted a block in all 21), these count as divergence from bf16 behavior, accepted by this decision as free-run behavior on ambiguous prompts.

## Standing reference numbers

Strict tier 7/21, normalized tier 13/21, function names 19/19 where a block exists, 19/21 natural block stops. The strict tier stays in the record as the byte-level reference; the binding tier is the normalized one per this decision.

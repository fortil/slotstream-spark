# familias-dm7-h4-toolgate
Date: 2026-12-05
Decision: DM7_3_H4_TOOLGATE_REOPENED_PENDING_BF16_RESCORING (the fixture-based closure of the same date is SUPERSEDED by the glm-5.4 review finding: fixtures are a teacher-forced answer key, not what bf16 chooses in free-run, so they cannot be the judge of a gate whose reversal clause reads "wrong argument values vs bf16"; the binding judge becomes the teacher-forced bf16 re-scoring of the 21 engine-generated trajectories, layer-by-layer as H2/H3 did — feasible on this box at ~380 GB expert reads per sequence, of order 1.5 min per prompt plus compute, ~2 h GPU total — giving per-position greedy agreement and the first-divergence index; until that run, DM7_3 stays OPEN and the Mix B pack's finality is unchanged by the screen numbers; the fixture-based type-aware normalized screen, strict 7/21 and normalized 13/21, plus the corrupted-quoted-literal pair (p13/p17), remain on record as the functional screen)
Evidence: db/records/measurements/familias-step-h4-measurements.md, .tasky/precheck/2026-12-05-h4-measurements/blocks_engine.json, audit/revision-h4-measurements.md
Reversal: if the bf16 re-scoring shows quantization-attributable divergence (first-divergence patterns beyond tokenizer merge/whitespace noise, wrong function names or corrupted argument values), reopen DM7 and repack with higher-precision experts (6-bit g32 or 8-bit g64), per familias-dm7-step-weights-v3.md.

## History

The same-date record closed the gate as fixtures-normalized accepted-with-residuals per the owner's in-session acceptance of the then-presented options ("mi decisión es tu recomendación"). The glm-5.4 review of the measurement round identified a third option that was not on that menu and is both cheaper than the rejected bf16 generator and faithful to the gate's letter — the owner's pragmatic goal (close without a repack) is served BETTER by the re-scoring path, so the closure is superseded, not contradicted: the repack stays off the table unless the re-scoring itself shows quantization-attributable divergence.

## Harness prerequisites for the re-scoring round

Turn-end stop (`<|im_end|>`) and a raised or adaptive token cap in `run_engine` (the p03 loop and p20 cap-cut were harness artifacts), the fail-closed preflight in the tool-call harness like every other tool, one schema-typed comparator shared by check and compare, the p05/p19 fixtures corrected and the p03 prompt given the date, then rerun p03/p20 and re-score all 21 trajectories with bf16.


## Owner decision (in session, 2026-12-05)

"Mi decisión es tu recomendación": accept the recommendation — judge the H4 gate against the S0.7 fixture ground truth with the type-aware normalized comparator instead of building the layer-streamed bf16 generator, close the gate as accepted-with-residuals, and do not trigger the DM7 reversal.

## Residual ledger (the 8 non-strict rows of 21)

Accepted as phrasing/format variance (the normalized tier's purpose): p04 calendar 'personal calendar' vs 'personal' (same calendar reference), p15/p16 email casing and punctuation, p17 body spacing, p18 quoted date inside filters, p19 added ORDER BY clause in a free-text filter (extra content, not a wrong value), p00 omitted optional unit parameter (enum with a default, the request already fixes it), p12 trailing slash in path.

Documented as genuine free-run choices (not blocking, recorded for traceability): p05 date resolved to 2024-03-03 where the fixture expects 2027-03-03 ("March 3rd" without a year lets the model pick), p13 pattern 'ratelimit' vs 'rate limit' (a different search token).

Free-behavior cases (no block produced): p03 asked a clarifying question for the underspecified "next Tuesday" and looped after the turn end; p20 deliberated past the 768-token cap. Against the frozen H3 teacher-forced evidence (bf16 emitted a block in all 21), these count as divergence from bf16 behavior, accepted by this decision as free-run behavior on ambiguous prompts.

## Standing reference numbers

Strict tier 7/21, normalized tier 13/21, function names 19/19 where a block exists, 19/21 natural block stops. The strict tier stays in the record as the byte-level reference; the binding tier is the normalized one per this decision.

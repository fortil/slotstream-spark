# familias-dm7-h4-toolgate
Date: 2026-12-05
Decision: DM7_3_H4_TOOLGATE_REOPENED_PENDING_BF16_RESCORING (the fixture-based closure of the same date is SUPERSEDED by the glm-5.4 review finding: fixtures are a teacher-forced answer key, not what bf16 chooses in free-run, so they cannot be the judge of a gate whose reversal clause reads "wrong argument values vs bf16"; the binding judge becomes the teacher-forced bf16 re-scoring of the 21 engine-generated trajectories, layer-by-layer as H2/H3 did — feasible on this box at ~380 GB expert reads per sequence, of order 1.5 min per prompt plus compute, ~2 h GPU total — giving per-position greedy agreement and the first-divergence index; until that run, DM7_3 stays OPEN and the Mix B pack's finality is unchanged by the screen numbers; the fixture-based type-aware normalized screen, strict 7/21 and normalized 13/21, plus the corrupted-quoted-literal pair (p13/p17), remain on record as the functional screen)
Evidence: db/records/measurements/familias-step-h4-measurements.md, .tasky/precheck/2026-12-05-h4-measurements/blocks_engine.json, audit/revision-h4-measurements.md
Reversal: if the bf16 re-scoring shows quantization-attributable divergence (first-divergence patterns beyond tokenizer merge/whitespace noise, wrong function names or corrupted argument values), reopen DM7 and repack with higher-precision experts (6-bit g32 or 8-bit g64), per familias-dm7-step-weights-v3.md.

## History

The same-date record closed the gate as fixtures-normalized accepted-with-residuals per the owner's in-session acceptance of the then-presented options ("mi decisión es tu recomendación"). The glm-5.4 review of the measurement round identified a third option that was not on that menu and is both cheaper than the rejected bf16 generator and faithful to the gate's letter — the owner's pragmatic goal (close without a repack) is served BETTER by the re-scoring path, so the closure is superseded, not contradicted: the repack stays off the table unless the re-scoring itself shows quantization-attributable divergence.

2026-12-06 CLOSING ENTRY — the binding bf16 re-scoring ran and the reversal clause is NOT triggered; DM7_3 closes PASS, the Mix B pack is final. Method (tools/amd/rescore_step37.py, harness branch commits 80c727b/113fca8/7a3f334): the 21 trajectories were regenerated with the fixed harness (turn-end stop, gen_ids saved, fail-closed preflight with the neighbor GTT guard added after the first attempt died to a neighbor serving burst — blocks_engine_v2.json) and teacher-forced through the OFFICIAL bf16 checkpoint layer-by-layer in one batch pass (one decoder layer resident, safe_open lazy reads, all 21 sequences per layer, logits for the generated region only, 6.5 min wall on the AMD host). Figures: greedy agreement 0.9895 per position micro (4,188 positions) and 0.9922 per prompt macro; the engine's token is bf16's top-1 or tied at 0.9955 of positions; 7 of 21 prompts agree with bf16 greedy byte-for-byte; tool_call blocks (911 positions) agree at 0.9978 and only 2 prompts carry any block divergence — p00 one block position and p02 one block position, both format noise: p00 ' There' vs bf16's ' The' at a 0.0-nat margin (exact tie, rank 0) and p02 a newline where bf16 continues the JSON with '<' at a 0.25-nat margin (rank 1); no wrong function name and no corrupted argument value anywhere. First divergences fall before the block on 12 prompts (free phrasing of the lead-in), inside on 1, nowhere on 7; 1 prompt produces no block (p20). Engine mean NLL 0.1199 nats per position — the trajectories are high-probability bf16 continuations. The harness prerequisites all verified in the regenerated run: p03 stops naturally at the turn end (259 tokens, block agreement 1.0, NLL 0.093 — the loop artifact is gone); p20 alone hits the 1024 cap mid-deliberation (no block) and bf16 AGREES with the deliberation it sees (0.9785, NLL 0.1812), so it is genuine free-run behavior, not quantization garbage. Stop distribution 20 natural tool_call + 1 max_new. Capture: .tasky/precheck/2026-12-05-h4-serving-tuning/ (blocks_engine_v2.json, rescore_bf16.json).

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

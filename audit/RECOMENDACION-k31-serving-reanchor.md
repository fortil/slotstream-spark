# RECOMENDACION-k31-serving-reanchor

Advisory by engine k3.1 (kimi-code/k3.1-pro, effort high, role critique, 2026-12-10) on the Qwen4 serving bar-reanchor cycle, requested by the owner after the serving slice landed. The engine read the registry evidence itself (the measurement record, the decision record familias-qwen4-serving-bar-reanchor, both judge summaries in the capture, the claims, the judge source and the window runbook); the orchestrator verified the three load-bearing facts against the repo before this transcription: the pool's records field is the configured slot count and only 9,726 of 10,240 records were read, the widest decode call requested 224 of 256 experts, and the argmax_pass quantity of the goldens cycle was removed outright with its absence pinned by the rule test. The deliverable below is verbatim; the leading thinking scratch of the session is not part of it. Raw session log at .tasky/agent/20261210-044554-critique-kimi-k3-1.log (local, retention-limited).

---

• VERDICT: REANCHOR_CORRECT_WITH_ADJUSTMENTS

  1. **The bar correction was legitimate.** The original FAIL conflated two properties: pool configuration/capacity and routing-induced occupancy. The capture proves `records == 10,240`, `group_experts == 256`, and all 25 chunks touched, while the frozen prompts leave maximum layer residency at 253, 237, and 249 (`bench-summary-window-fail.json:42`, `bench-summary-window-fail.json:54`). Re-judging the unchanged capture against bars that distinguish those properties was therefore a correction of evidence class, not target manipulation. Preserving the original FAIL and keeping every measurement unchanged is the right audit trail.

  2. **The re-anchored binding checks still test real invariants.** They fail if pool capacity, group width, or chunk coverage regresses; partial layer saturation alone passes. Both behaviors are pinned by tests (`tests/t0/families/test_qwen4_serving_bench.py:523`, `tests/t0/families/test_qwen4_serving_bench.py:549`). Removing saturation from these particular bars did not remove ledger, memory, re-read, invariance, or numerics enforcement.

  3. **The landed wording overstates what “unlock” proved.** `ExpertPool.records` is the configured slot count used to allocate the buffer, not the number of expert records actually loaded (`slotstream_spark/runtime/qwen4_runtime.py:225`, `slotstream_spark/runtime/qwen4_runtime.py:228`). Records enter the pool only on misses (`slotstream_spark/runtime/qwen4_runtime.py:251`). Consequently, the claim that the profile “holds all 10,240 expert records … resident” is not supported: only 9,726 distinct records were read (`db/records/claims/claim-qwen4-pool-full.md:13`). Likewise, “group 256 exercised” in the decision record is too strong: the decode capture reports `max_call_experts == 224`; 256 is the configured bound, not an exercised call width (`db/sources/runs/2026/12/20261210T041109-familias-qwen4-serving-bench/decode-full.json:2882`). The correct claim is **full-pool capacity/configuration with 9,726 activated records, zero evictions, and zero warm re-reads**, not full actual residency.

  4. **The certified-numerics control is sound but narrowly scoped.** The judge pins the certified pool-255/group-255 configuration and compares the frozen tool-high generation prefix in both profiles (`tools/amd/bench_qwen4.py:898`). The control generation is 40 tokens (`tests/t0/families/test_qwen4_serving_bench.py:407`). Statements such as “the unlock changed no decode numerics” should therefore be read and written as “the frozen 40-token tool-high control prefix is token-identical,” not as a universal proof over every prompt and decode length. This scoped control is sufficient for the recorded reversal protection, but claims should carry its scope.

  5. **The informational mechanism is semantically right but structurally weak.** `routing_coverage` is emitted through the same `check` mechanism as binding bars with an unconditional `True` (`tools/amd/bench_qwen4.py:786`). Its detail says informational, so it does not currently weaken the verdict, but `ok: true` can easily be mistaken for “saturation passed.” It should be an observation with validated values, not a pass check.

  6. **The missed throughput target does not invalidate this PASS.** The methodology explicitly made performance targets informational before measurement (`tools/amd/bench_qwen4.py:84`), and the summary preserves that rule (`bench-summary.json:123`). The 8.44 tok/s result remains visibly below 10.0 in the measurement, claim, and public table. Making it binding now would be exactly the post-hoc bar change that the re-anchor correctly avoided.

  ## RECOMMENDED NEXT DECISION

  ### (a) Permanent treatment of saturation

  Keep informational `routing_coverage` as the permanent reporting home for **frozen-prompt routing observations**, but not as the permanent substitute for a saturation proof.

  Do not re-bind saturation in the ordinary frozen-prompt serving judge. If production explicitly needs an all-expert reachability or full-call-width guarantee, create a separately versioned routing-dispersion gate under a new owner decision. For a full structural saturation bar, pre-register all of the following before its confirmation run:

  - Exercise all 40 layers and all 256 experts in each layer.
  - Include one call per layer requesting all 256 distinct experts, requiring `max_call_experts == 256`; sequential activation alone would not exercise the group-width bound.
  - Expose and require per-layer residency of exactly 256 for every layer, rather than checking only the global maximum.
  - Require exactly 10,240 unique record reads across 25 chunks, exact ledger/loader byte agreement, zero evictions, and zero reads on a repeated warm walk.
  - Keep the same memory and coexistence guards binding.
  - Run this as a new capture under a new rule version. Never reinterpret the existing capture again under the future bar.

  A real-prompt arm should separately publish frozen per-layer activation histograms. It can bind a production workload-coverage objective only after that objective and its thresholds are fixed from production requirements and calibration data, before the confirmation capture. Universal real-prompt saturation must not be claimed unless every layer actually reaches 256 on that run.

  ### (b) Best next step

  First make a small **evidence-wording correction**: change “full residency” to “full-pool capacity,” state 9,726 activated records alongside it, change “group 256 exercised” to “group width configured to 256,” and scope the numerics statement to the control prefix.

  Then open the routing-dispersion calibration slice now, prioritizing the **synthetic routing walk**. It is the direct, deterministic way to close the reachability and call-width questions exposed by this re-anchor. Collect real activation histograms as the representative-workload arm, but do not search prompts until they happen to saturate and then call that a serving guarantee.

  Defer only the production workload-coverage service-level objective until production defines that it needs one. Do not defer the synthetic structural check: without it, the registry continues to blur allocated capacity with demonstrated all-record residency.

  ### (c) The unmet 10 tok/s target

  Keep it informational for this cycle. The serving-bar PASS concerns correctness, capacity, memory, and evidence integrity; it must not silently become a performance certification.

  Handle throughput as a separate optimization cycle with frozen prompts and repetitions and pre-registered comparisons. If 10 tok/s is a release requirement, the owner should declare that release gate independently; neither relax the target retroactively nor attach it now to the re-anchored correctness verdict.

  ### (d) Risks and required guardrails

  - **Silent re-binding:** Require a new decision record and explicit `bar_version` for any saturation gate. Add a test proving that a later binding rule cannot reuse the informational serving-judge path without changing its version.
  - **Informational/binding confusion:** Move `routing_coverage` from `checks` to an `observations` object, or add a machine-readable `binding: false` field excluded from verdict calculation. Keep type and range validation so informational never means unvalidated.
  - **Capacity/residency confusion:** Correct the claim and decision wording described above. Publish `configured_records`, `unique_records_read`, `max_layer_resident`, and `max_call_experts` as distinct quantities.
  - **Over-broad numerics wording:** Qualify the claim as the frozen effort-high, tool-high, 40-token control-prefix comparison. Any runtime change affecting decode numerics still follows the fresh-gate reversal clause (`db/records/decisions/familias-qwen4-toolcall-acceptance.md:6`).
  - **FAIL/PASS provenance drift:** Add the re-anchor decision identifier, bar version, original-verdict reference, and capture-manifest hash to the live summary. Version judge outputs and refuse overwrite, so the preserved FAIL and later PASS cannot silently diverge from their respective rules.
  - **Claims wording regression:** Pin the capacity and activated-record qualifications in the claim tests and claims surface, not merely in reviewer prose. The current claims gate verifies presence of the needle; it does not by itself prevent an over-broad interpretation of “residency.”


# Review: the judge guard for free targets with a length mismatch (uncommitted patch)

Scope: the uncommitted diff of tools/amd/ablation_toolcall_qwen4.py and tests/t0/families/test_qwen4_ablation_toolcall.py, checked against the five claims of the patch description.
Method: full read of both files and the diff, rerun of the declared battery, and a spot check of the walk against the recorded v2 capture data.
The worktree also holds an untracked local virtualenv and a prior review document; both predate this review and are outside the patch.

## The walk arithmetic (verified by hand)

Row r predicts the token at position r + 1 and its context is positions 0..r; the file states this at tools/amd/ablation_toolcall_qwen4.py:50.
For a free target the sequence is the prompt plus the engine tokens, and build_targets attributes engine token j to row prefill_len - 1 + j (tools/amd/ablation_toolcall_qwen4.py:142), so the engine_free token of row prefill_len + k - 2 is continuation token k - 1.
The probe top1 at that same row is the oracle continuation token k - 1, because the oracle continuation is greedy and the probe scored that continuation teacher-forced.
So step k of _shared_rows_limit compares continuation token k - 1 on both sides: after it matches, the first k continuation tokens agree.
Once the first k tokens agree, every row up to prefill_len + k - 1 has a context built only from the prompt and matched tokens, and the row after it carries the first differing token in its context.
On a match the limit advances to prefill_len + k - 1, which is therefore exactly the last row both constructions scored on identical contexts; the initial limit prefill_len - 1 is the prompt-only row, shared without any comparison.
The exclusion (r position > limit) and the refusal (decisive > limit) use the same cut and agree with each other.
The stop on a missing record only shrinks the limit, the safe direction: it can refuse a good comparison, never accept a bad one.

## Real-data spot check (recorded capture)

The probe doc for free-p20-off holds length 743 with positions 677..741, so prefill_len is 678.
The engine-free capture holds 67 generated tokens for that id, so the variant length is 678 + 67 = 745.
Running the walk over the recorded data: rows 677..702 match the probe top1s, and the first divergence is continuation token 26, the 27th, at row 703 (engine token 2738 against probe top1 2932).
The walk therefore stops at k = 27 and returns limit = 678 + 26 - 1 = 703, and the decisive row 703 equals the limit.
The excluded rows are the variant rows 704..743, exactly 40 rows.
All five numbers of the brief check out.

## Compliance matrix

| Claim | Status | Evidence |
|---|---|---|
| 1 split refusal | implemented | tools/amd/ablation_toolcall_qwen4.py:577-591, decisive row checked first, equal length continues, non-free refuses, free walks and refuses only past the limit |
| 2 the walk | implemented | tools/amd/ablation_toolcall_qwen4.py:538-554, algebra verified above |
| 3 exclusion and new fields | implemented | tools/amd/ablation_toolcall_qwen4.py:603-606 skip rows past the limit, 615-618 record the four fields |
| 4 notes after the table | implemented | tools/amd/ablation_toolcall_qwen4.py:634-645, blank line before the notes |
| 5 the four new tests | implemented | tests/t0/families/test_qwen4_ablation_toolcall.py:403-445 |

## Decisive command

`.venv/bin/python -m pytest tests/t0/families/test_qwen4_ablation_toolcall.py -q` → exit 0, 42 passed in 17.9 s (run through tasky-check; this is the battery command ABLATION-WINDOW.md declares for this tool).

## Behavior identity of the preserved branches

Equal lengths: the new code continues before any write to the shared map, so no variant entry gains a field and the counting loop keeps every row; the JSON is byte-identical to the old code.
The decisive row mismatch and the non-free length mismatch raise the same message text as the old combined refusal, and the pre-existing refusal test (length, row, duplicate, uncovered, no row) still passes under the new branches.
The decisive-row entry (top1, top2, margin, max_abs_z, argmax_equals_oracle, path_logits) is copied from the variant's row at the decisive position and is untouched by the truncation.
Because the refusal guarantees the decisive row sits inside the shared run, that entry's comparison stays meaningful.

## Review questions

Walk arithmetic: correct, verified above; the tests pin the initial limit (row 4 in the refusal test), the advance (limit 8 after four matches), the exclusion edge (row 8 itself is still counted) and the fact that the walk reads engine_free, not the variant top1 (the top1_at override in the acceptance test).
Equal lengths: byte-identical, see above, though the absence of the new fields is not asserted anywhere (minor finding below).
Decisive-row entry: unaffected by the truncation.
Tests: the three refusal and accept paths and the render invariant are pinned, with one exception named below.
Style: no em dashes, no inflated vocabulary, single-paragraph docstrings, line widths match the surrounding file, no new dependencies, no hardcoded values where the repo uses configuration.

## Findings

- [major] tools/amd/ablation_toolcall_qwen4.py:588 — the acceptance boundary decisive == limit has no test, and it is exactly the configuration of the recorded data (decisive row 703, walk limit 703). A one character regression from > to >= passes all 42 tests: the acceptance test uses decisive 6 strictly inside limit 8, the refusal test uses decisive 6 strictly past limit 4, so equality is never exercised, and the judge would then refuse (exit 2) on the recorded free-p20-off data, which is the very refusal this patch exists to remove. The code as written is correct; the branch outcome at equality is what no test touches (N4).
- [minor] tests/t0/families/test_qwen4_ablation_toolcall.py:403 — no test asserts the absence of the four new fields on an equal-length entry, so a patch that recorded the fields without truncating or refusing would pass. The counting behavior itself is pinned by the real-probe test, so this gaps the byte-identical claim, not the behavior.
- [minor] tests/t0/families/test_qwen4_ablation_toolcall.py:419 — the render invariant does not pin the blank line between the last table row and the first note: a render that emits the notes flush against the table still passes both assertions. GFM ends the table at the last row either way, so the consequence is cosmetic.

## Actionable feedback

- tests/t0/families/test_qwen4_ablation_toolcall.py: add one test where the walk limit equals the decisive row and build_comparison must accept it. With the existing helpers: _free_variant(decisive=8, fed={4: 104, 5: 105, 6: 106, 7: 107, 8: 999}) against _free_probe(); the walk limit is 8 and the decisive row is 8. Assert the comparison builds, shared_rows_limit == 8, rows_compared == 5, rows_beyond_shared == 4 and argmax_equals_oracle is True. It passes under the current patch and raises Refused under a >= flip, so it pins the real free-p20-off configuration.
- Optional, two one-line additions: assert "shared_rows_limit" not in the variant entry for one equal-length case in the existing table test, and assert the line before the first note is empty in the render test.

## For the learning log

- The patch fixes the real refusal by accepting at decisive == limit, but the added tests sample only strict inequalities on both sides of the comparison, so the production boundary itself stayed unpinned.
- When a guard accepts at a computed boundary, the test that matters is the one where the value equals the boundary, not one strictly inside it.

## Verdict

The code is correct as it stands and the recorded data confirms the formula, but the suite cannot catch the one boundary regression that would resurrect the refusal on the real data, so the work goes back for that one test.

REABRIR

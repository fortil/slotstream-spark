# Round 2 review: the judge guard boundary test (uncommitted patch)

Scope: the round-2 additions to tests/t0/families/test_qwen4_ablation_toolcall.py, judged against the one major and two minor findings that closed round 1 (audit/REVISION-ablation-judge-guard-ghydrogen.md, verdict REABRIR).
Method: full read of the working-tree diff and both files, a hand re-derivation of the walk for the new test, an in-memory mutation of the acceptance comparison run through tasky-check, and both declared batteries.

## Is the tool file unchanged since round 1

git log on tools/amd/ablation_toolcall_qwen4.py shows 0ec0fd0 as the last commit, the same commit as at round 1, so the round-2 work stays uncommitted.
The git diff of the tool holds exactly the four hunks the round-1 review described (the walk at 538-554, the split refusal at 577-591, the exclusion and the four fields at 603-618, the notes at 634-645); no hunk is left over that maps to nothing round 1 recorded.
Every line the round-1 review cites still carries the cited content at its exact number: line 50 (row r predicts token r + 1), line 142 (engine token j at row prefill_len - 1 + j), and the four hunk ranges above.
The file mtime is newer than the round-1 document, which a content-identical rewrite by the run tooling or a mutation check that flipped and restored would explain; no content difference is detectable anywhere in the diff, so the tool matches what round 1 reviewed.

## Does the new test pin the equality boundary

Hand derivation of test_comparison_accepts_a_free_target_at_the_walk_limit (tests/t0/families/test_qwen4_ablation_toolcall.py:420-429): prefill 5, rows 4..7 feed the probe top1s 104..107 so the walk advances to limit 8, row 8 feeds 999 against the probe top1 108 so the walk stops, limit 8.
The decisive row is 8, so it equals the limit, and the assertions pin shared_rows_limit 8, rows_compared 5, rows_beyond_shared 4 and argmax_equals_oracle True at that row; this is the recorded free-p20-off configuration (decisive 703, limit 703) shrunk to the tiny helpers, which is exactly what round 1 asked for.
Mutation check, run through tasky-check with the exit codes in its logs: loading the tool in memory with the acceptance comparison flipped from > to >= (the pattern occurs exactly once in the file, asserted before the flip) makes the new test fail with exactly "Refused: free-p20-off: gpu-decode left the probe sequence before the decisive row (shared context up to row 8)".
The same harness on the unmutated tool passes the new test, so the failure under the flip comes from the boundary and not from the harness.
The flip therefore no longer passes the suite: the one-character regression round 1 demonstrated is now caught, and the major finding is closed.

## Are the two minor findings addressed

Equal-length entry: the table test now asserts "shared_rows_limit" is not in the gpu-decode variant entry of the JSON comparison (tests/t0/families/test_qwen4_ablation_toolcall.py:358); the four new fields are written together in one update, so the sentinel key pins the byte-identical claim for equal lengths.
Render invariant: the test now asserts the line immediately before the first note line is empty (tests/t0/families/test_qwen4_ablation_toolcall.py:442); a render that emits the notes flush against the table leaves the previous line a table row and fails the assertion.
Both match the one-line additions round 1 spelled out, and both are effective against the mutants they name.

## Batteries

`.venv/bin/python -m pytest tests/t0/families/test_qwen4_ablation_toolcall.py tests/t0/families/test_qwen4_ablation_gpu.py -q` → exit 0, 43 passed, 1 skipped in 19.5 s, run through tasky-check.
43 is the round-1 count of 42 plus exactly the new boundary test, and the single skip is the gpu module stopping at its importorskip of torch, which is the expected shape in this virtualenv.
`.venv/bin/python -m pytest tests/t0/families -q` → exit 0, 974 passed, 33 skipped in 6 m 38 s, run through tasky-check.

## Compliance matrix

| Item | Status | Evidence |
|---|---|---|
| New boundary test at decisive == limit | implemented | tests/t0/families/test_qwen4_ablation_toolcall.py:420-429, walk limit 8 re-derived by hand and by the mutation run |
| Equal-length entry carries no new fields | implemented | tests/t0/families/test_qwen4_ablation_toolcall.py:358 |
| Blank line between the table and its notes | implemented | tests/t0/families/test_qwen4_ablation_toolcall.py:442 |
| Tool file untouched | verified | git log 0ec0fd0, diff hunks identical to the round-1 record, all seven cited lines match |
| Batteries | verified | exit 0 on both, counts above |

## Findings

None.
The round-2 additions stay inside the test file, the untracked and prior-dirt set is unchanged from round 1, and the failure catalog raises nothing: no production code changed, no new dependencies, no order dependence between the new tests, no secrets, no em dashes, single-paragraph docstrings, and line widths match the surrounding file.

## For the learning log

- Round 1 found the boundary by asking which configuration no test touched; round 2 closed it with one test whose assertion set names the walk limit itself, so a drift in the walk is caught together with a flip of the comparison.
- The in-memory mutation run (flip one pattern, run one test, no file write) is the cheapest way to prove a test pins a boundary, and it produces an exit code instead of an argument.

## Verdict

All three round-1 findings are closed with exactly the requested additions, the tool file matches what round 1 reviewed, and both batteries pass with the expected counts, so the patch stands.

APROBAR

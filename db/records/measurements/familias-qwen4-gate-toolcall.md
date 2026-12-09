# familias-qwen4-gate-toolcall: block agreement and free-run tool calls of the packed engine against the bf16 oracle
Date: 2026-12-08
Capture: db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-toolcall/
Command: the tool-calling steps of tools/amd/gates_chain_qwen4.sh, as written in tools/amd/GATES-WINDOW.md
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image localhost/slotstream-amd@sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3
Prompts: 21 official-template calls at efforts high and off

| effort | TF positions | agreement | name or value divergences | free-run passed | no-call rows | ok |
|---|---|---|---|---|---|---|
| high | 1140 | 0.9956 | 1 | 20 of 21 | 0 | False |
| off | 1140 | 0.9947 | 2 | 20 of 21 | 0 | False |

Failing free-run rows (the arguments and the text stay in toolcall-summary.json):

| prompt | function | kind |
|---|---|---|
| free-p19-high | query_database | value |
| free-p20-off | query_database | value |

Verdict: FAIL — first failure tf_name_value:high: 1 divergences; nothing was timed

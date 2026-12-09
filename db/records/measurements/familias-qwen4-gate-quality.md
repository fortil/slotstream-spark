# familias-qwen4-gate-quality: perplexity of the packed engine against the bf16 oracle on WikiText-2 and code
Date: 2026-12-08
Capture: db/sources/runs/2026/12/20261208T205513-familias-qwen4-gate-quality/
Command: the quality steps of tools/amd/gates_chain_qwen4.sh, as written in tools/amd/GATES-WINDOW.md
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image localhost/slotstream-amd@sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3
Engine: QSA tile 8, sequences scored in blocks of at most 1024 tokens
Corpus wikitext: rows sha256 5c8877eeabb3b8afc09f8ec35194fdac8c55acaa25de738d27000876d7c73e4c, ids sha256 e65198947ecb06833dcd69e042e406f52945dcc88073621d52c3e8e54a4d8e55, 297193 tokens, 145 windows used of 145
Corpus code: rows sha256 e42328bdcb551c491255898c5b7fc8e1b643fc235ef8052f6f3833cbcaea34a0, ids sha256 f2fd38c159c757fadd355130ff2828cade67680225f7edc6e5c08c4d96752600, 124452 tokens, 32 windows used; py 30 files and 21922 tokens, json 19 files and 43614 tokens

| corpus | windows | scored tokens | PPL engine | PPL oracle | r - 1 | bar | ok |
|---|---|---|---|---|---|---|---|
| wikitext | 145 | 296815 | 7.5518 | 7.5439 | +0.00104 | 0.02 | True |
| code | 32 | 65504 | 2.1272 | 2.1252 | +0.00094 | 0.01 | True |

INFO worst WikiText-2 window wikitext-119: ratio 0.98047 against the per-window bar 0.02; the +0.01 target is met.
INFO no table rung is claimed: the ladder has not run on Qwen4.

Verdict: PASS — the engine perplexity is inside every pre-registered bar of the oracle on WikiText-2 (aggregate and each window) and on code; nothing was timed

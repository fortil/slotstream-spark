# familias-qwen4-front-smoke: the Qwen4 HTTP front measured live on the AMD host
Date: 2026-12-11
Capture: db/sources/runs/2026/12/20261211T081000-familias-qwen4-front-smoke/
Command: bash tools/amd/smoke_qwen4_front.sh --no-start --profile streamed against the wrapper-launched service (tools/amd/qwen4_front_service.sh start --wait --profile streamed), image sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3, artifact manifest sha256 e400654b10b868f6b8398e567613420fd975b68c407cc78aeade5558545d29ca
Backend: the front's own serving container: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0, HIP 7.15.0, gfx1151, streamed profile pool 5880 group 256 window 32768, effort high, QSA_BLOCK_M 8

| check | ok | detail |
|---|---|---|
| health_ready | True | ready payload with profile, pool_records 5880, window 32768, toolcall_effort high, device_reserved 33372 MiB |
| loading_shape_seen | True | the driver attached after ready; the 503 loading shape is pinned by the Mac battery |
| health_profile_fields | True | profile, model, pool_records, window, toolcall_effort all present |
| models_payload | True | id qwen4-35b-a3b, context_window 32768, max_output_tokens 4096, serving_profile streamed |
| root_text | True | the documented root text |
| metrics_text | True | state line and request counters present |
| memory_guard_envelope | True | mem_avail 52693 MiB, gtt_used 69414 MiB, vm_rss 990 MiB, running GTT limit 76967 MiB |
| chat_nonstream | True | finish_reason stop, content "OK." |
| chat_sse | True | text/event-stream, 16 events, final finish stop, data: [DONE] terminator |
| control_prompt_identity | True | rebuilt prompt sha256 dafdb565defdaa6 equals the certified capture, 679 tokens |
| certified_tool_high_prefix | False | the served reasoning forks at step 10 of the certified 40-token prefix; the tool call itself is correct (get_weather, city Paris) in every attempt |
| collision_429_and_sse | True | one 200 and one 429 with Retry-After 5, one stream id, SSE never interleaved |
| request_log_sanitized | True | telemetry keys within the documented set |

Verdict: FAIL — eleven of twelve checks pass and the service holds every property the front can prove about itself (boundary, sampling refusals, slot, SSE, auth, telemetry, guard envelope, clean stop), but certified_tool_high_prefix fails systematically: every front process forks the certified greedy prefix at its step-10 near-tie while bench-shaped engine processes reproduce it, so the record closes with the documented boundary of familias-qwen4-front rather than a front-side PASS

## The certified-prefix boundary

The front fails exactly one check, and it fails it in every instance: four front processes (the first loaded at 2026-12-11T07:26 with a neighbor resident, one relaunched on a quiet host with a wiped Triton cache, one reached with the control as the first request of a fresh process) all fork the certified free-p00-high greedy prefix at step 10, where the model emits `</think>` (248069) instead of " Simple" (8722) and then continues token-identically through the tool-call grammar. The served tool call (name, arguments, finish_reason) is correct in all four, and eleven of the twelve checks pass in all four.

The engine is not the diff. A driver driving Qwen4Engine directly at the same streamed configuration (pool 5880, group 256, chunk 1024, block_m 8, weights_bf16 False) reproduces the certified 40 tokens in three of three processes, including one that ran a 28-token chat request before the control; the window replica through tools/amd/run.sh matches too, and so does a fresh-cache run without the CPU discipline, so the thermal knobs are ruled out. Every Triton binary the control request can reach is byte-identical between a forking front cache and a matching direct cache (93 shared keys, sha256 join), the artifact manifest is byte-identical to the window's pin, the runtime and kernels trees are unchanged since the window, and the argmax runs on host numpy where it is first-maximum deterministic. The step-10 decision sits on a 0.047 top-2 logit gap in a matching process, so a perturbation of roughly one bf16 ULP somewhere in the server process's stack is enough to flip it. What perturbs it is owned by the process shape itself: the stdlib HTTP server, the tokenizer, the encoder, the sockets and their threads, with no engine-call-sequence difference. The root cause is not pinned to a line; the full evidence and every ruled-out candidate are in the capture's control-experiments.json.

## Service state at close

The service ended the window running: wrapper PID launched 08:08:55Z, ready 08:09:53Z (58 s load on a warm cache; the cold first load was 90 s), health 200 on 127.0.0.1:18436, clean stop verified earlier in the window (END status=stopped phase=serve rc=0 with device_reserved 0 after unload). Per-request pool telemetry flows to requests.jsonl (the 679-token control: 10381 hits, 9045 misses, 3165 evictions, 16.3 s elapsed at ~7 tok/s warm decode, consistent with the serving window's streamed baseline of 7.68 tok/s).

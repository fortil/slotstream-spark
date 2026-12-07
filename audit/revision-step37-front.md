# revision-step37-front: the HTTP front of Step-3.7-Flash — plan, adversarial review, shelving

Date: 2026-12-06. The chain: Claude Opus planned the front (full permissions, closed reading list,
one read-only probe of the AMD host state), an Antigravity engine (gpro rung) critiqued it hard
(REOPEN, 6 blockers + 4 majors + 1 minor), and the orchestrator verified every finding against the
cited source before integrating — all eleven held. The revised plan (v2) was then SHELVED by the
owner without building anything: the intended consumer was interactive planning, and at the
engine's decode speed a task-sized answer takes tens of minutes (see the decision record
`db/records/decisions/familias-step37-front-shelved.md`). Nothing ran on the GPU and nothing was
committed from the planning chain itself; this document is its durable consolidation.

## Durable findings (source-verified, hold regardless of revival)

1. **No tasky rung below a ~100K window.** The Claude Code CLI compacts at 100K at the earliest
   (documented in the tasky local-model bridge): with a 32,768-token serving window a tasky session
   dies by context after a few file reads. And ~100K is out of reach on this host: the KV memory is
   tight next to the resident router, and prefill grows quadratically in the 12 full-attention
   layers — tens of minutes.
2. **The Step chat template opens think IN THE PROMPT.** The generation prompt ends with
   `<|im_start|>assistant\n<think>\n` (record familias-step-h3-s07-tools): a front must treat think
   as open from the first generated token and filter it from content by default.
3. **Busy is 429, never 503.** The local router counts every status >= 500 as a breaker failure and
   exempts 429 with an explicit comment (`counts_as_failure` in its dispatch): three collisions
   against a 503-answering front would open the breaker on a healthy endpoint. 429 + Retry-After
   passes through and keeps the endpoint alive.
4. **SSE pings are mandatory.** The router enforces a global 120 s idle timeout between stream
   events (after the first `data:`): at ~2 tok/s, buffering a whole tool-call block (>230 tokens of
   silence) gets cut with 504. A front must emit `: ping` comments every ~15 s while anything is
   buffered (first token, think, tool calls) and stream `function.arguments` incrementally, which
   the router accepts.
5. **The 47.0 s TTFT is the pipelined path.** The measured cold 8K figure used the pipelined pinned
   upload and chunk 2048; the synchronous path exposes ~72 s of layer streaming (H4 attribution).
   A serving front should run prefill pipelined (the +7,020 MiB transient the H5 record already
   budgets, freed after ingest) and keep the steady decode synchronous — that is what the H5
   decision fixes.
6. **Own memory is counted per process, never as a host-GTT delta frozen at load time.** The H4
   record itself flagged that host GTT totals fold in any neighbor burst, and the soak measured
   8-12 GiB of allocator overshoot over the formula: a frozen delta self-blocks or blinds the
   neighbor guard. Per-request admission reads MemAvailable minus the DM12 floor; the neighbor-GTT
   guard applies only at start, when the front owns nothing yet.
7. **A serving unit must not apply the thermal knobs.** `run.sh` installs its restore trap, but bash
   defers traps while a foreground child runs: a systemd SIGKILL during a non-cancelable prefill
   skips the restore and leaves boost=0 and the frequency cap stuck, throttling the resident
   neighbor until someone fixes it by hand. A front unit calls podman directly, touches no knobs,
   and lets the host's thermal guardians do the throttling.
8. **ia-local node contracts, if it ever owns the unit:** the node validates `port(url) ==
   puerto_local` and probes `GET /health`; the yaml URL is the node-local endpoint, and any tunnel
   URL belongs to the router's config instead. `kv_budget_tokens` is consumed only by
   `--kv-unified` engines, so it comes off the yaml. The descriptor stays out of the served
   directory until a real listener exists (the node announces every yaml it finds).
9. **Engine surface facts that shaped the design:** greedy only (argmax), one sequence, no prefix
   cache (every request re-prefills its whole prompt), pool starts empty (a cold first request
   decodes at ~0.3-0.7 tok/s per the H4 run-1 figure of 1.69 all-steps vs 2.61 warm — measuring a
   handful of cold gaps against a warm threshold guarantees a false fail), and the tuned shapes
   need chunk 2048.
10. **Ladder precedent correction:** inkling LEADS the tasky implement ladder at s/m; the
    out-of-ladder precedent is nemotron. (Moot while the rung stays dropped.)

## The reviewed design (v2, not built)

- `tools/amd/front_step37.py` — ThreadingHTTPServer on 127.0.0.1:8203 inside the existing podman
  image; loads the engine once (pool 2048, pos_max 32832, pipelined prefill, chunk 2048); OpenAI
  chat/completions with mandatory SSE plus a folded `stream:false`; think filtered by default;
  tool calls streamed incrementally with their `index`; busy = 429 + Retry-After; per-request
  admission from MemAvailable minus the DM12 floor against the real transient; pings every 15 s;
  one JSONL line per request to a host state directory.
- `deploy/llr-step.service` — podman direct (same mount discipline as run.sh: read-only models and
  work, tmpfs cache, oom_score_adj 1000), no thermal knobs, TimeoutStopSec 240, Restart=no, not
  enabled at boot, operated by hand by the owner.
- `tools/mac/step.sh` — one-shot client: own SSH forward on demand, /health check, one request,
  streamed stdout, final USAGE line, exit 0/1/3 (busy); doubles as the probe client. This, not a
  rung, was the honest calling path.
- `tests/t0/families/test_front_step37.py` — fake engine; SSE shape, first event only after
  prefill, pings, think filtering, tool_calls index, 429 busy, window 400, disconnect frees the
  gate, admission refusal under low MemAvailable.
- Probe v2 (the only GPU run of the revival, never executed): one 8,192-token request, 64 output
  tokens; first byte recorded against the 47.0 s anchor with a 300 s gate; cold decode REPORTED,
  not gated (the 2.61 tok/s binding figure was measured at pool 4000 — the pool-2048 figure remains
  the H5 estimate); neighbor breach and floor checks; thermal knobs verified unchanged after stop.

## Shelving

Owner decision, 2026-12-06 night: the intended use — planning — needs minute-scale outputs; at the
estimated ~1.9-2.0 tok/s (measured 2.61 at pool 4000, warm) a task-sized answer takes tens of
minutes, rejected as too slow. Nothing was built: no front, no unit, no wrapper, no router change,
no descriptor move. The planning chain itself cost one read-only SSH probe and zero GPU minutes.

## Revival

Start from this document; every correction above is load-bearing. Triggers: (1) decode reaches
interactive scale — slotio on-device pool + HIPGraph projects ~7.7 tok/s (own slice, own memory
re-budget; still well below the resident router's ~27 tok/s class), or (2) an offline-tolerant
consumer appears (batch scoring and dump-style consumers already work through the CLI today with
no front at all). Infra note for the tooling owner: the tasky critique path for the Antigravity
engine fails its own precheck invocation (a missing mode flag — one-line fix in the launcher);
this slice's critique ran through the direct engine wrapper instead.

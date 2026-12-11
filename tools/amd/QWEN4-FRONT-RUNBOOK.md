# Qwen4 front operator runbook

Operator runbook for the resident Qwen4-35B-A3B HTTP front on the AMD host. The
sections below carry the operator text of `PLAN-qwen4-front.md` section 8; the
closing section carries the documented deviations from `docs/server-api.md`
declared by the same plan. The serving process is `tools/amd/serve_qwen4.py`
behind the wrapper `tools/amd/qwen4_front_service.sh` and the unit
`deploy/slotstream-qwen4-front.service`; the listening address is
`127.0.0.1:18436`.

## Coexistence rules

Coexistence rules restated from `AGENTS.md` and `docs/guard.md`: run at most one model process of this project at a time (enforced by `<state-dir>/run/.model.lock`); bind loopback (`127.0.0.1:18436`) only, using `SLOTSTREAM_EXTRA_BIND` only with `SLOTSTREAM_API_KEY` set for same-host containers and reaching the service from the Mac solely over an SSH tunnel (`ssh -N -L 18437:127.0.0.1:18436 <host>`); keep `oom_score_adj` at 1000 on every process started; never bypass the memory and neighbor GTT preflight; never touch CPU thermal knobs (`boost` or `scaling_max_freq`) in the serving unit; never pass `--dangerously-skip-permissions`; keep `qwen4-35b-a3b-artifact` read-only outside git.

## Pre-start host check

Pre-start host check on the AMD host: run `bash tools/amd/run.sh status` and `bash tools/amd/qwen4_front_service.sh preflight --profile streamed <tree> <models-dir> qwen4-35b-a3b-artifact <state-dir>`. Ready thresholds for default `streamed` (14-chunk) are `gtt_used_mib <= 39612` and `mem_avail_mib >= 53794` (`55,084,111 kB`); for `full` (25-chunk), `gtt_used_mib <= 39612` and `mem_avail_mib >= 64421` (`65,966,671 kB`). Exit 75 means an unrelated workload (`llama.cpp` or eval containers) currently holds the host; do not kill neighbor workloads and do not force-start.

## Start the service

Start the service (systemd user unit path): install `deploy/slotstream-qwen4-front.service` to `~/.config/systemd/user/`, run `systemctl --user daemon-reload`, and start with `systemctl --user start slotstream-qwen4-front.service`. Start the service (standalone guarded wrapper path with wait-and-retry): run `bash tools/amd/qwen4_front_service.sh start --wait --profile streamed <tree> <models-dir> qwen4-35b-a3b-artifact <state-dir>`. While the host is occupied, the wrapper stays in `waiting` state polling preflight every 30 to 120 s until the host clears; monitor with `tail -f <state-dir>/logs/service.log` or `journalctl --user -u slotstream-qwen4-front.service -f`.

## Health-check and verify readiness

Health-check and verify readiness: poll `curl -s -i http://127.0.0.1:18436/health` (expect 503 `loading` during startup and 200 `ready` once loaded, showing `profile`, `pool_records`, `vm_rss_mib`, `device_reserved_mib`, `mem_avail_mib`, and `gtt_used_mib`), check `curl -s http://127.0.0.1:18436/v1/models`, inspect Prometheus counters with `curl -s http://127.0.0.1:18436/metrics`, and run a smoke request with `curl -sN http://127.0.0.1:18436/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"Reply with OK."}]}'`. From the Mac, open the tunnel on a deliberately different local port (`ssh -fN -L 18437:127.0.0.1:18436 <amd-host>` and target `http://127.0.0.1:18437`): local 18436 is the default target of existing Mac-side tooling (`tools/openai_tools_gate.py`, `tools/api_robustness.sh`, `tests/gates/test_serve_smoke.py`) and would collide.

## Incident handling

Incident handling: on HTTP 429 `busy`, back off for `Retry-After` seconds and retry (normal single-slot contention, never restart); on HTTP 400 `uncertified_toolcall_effort`, set `reasoning_effort` to `"high"` or omit it when sending `tools`; on `END` showing `status=cut rc=76`, inspect `service.log` and `bash tools/amd/run.sh status` to confirm neighbor GTT and `MemAvailable` recovered before restarting; on `END` showing `status=aborted rc=137` (kernel OOM kill), do not restart until the host memory state and neighbor footprint are verified and keep the service on `streamed` rather than `full`.

## Stop the service cleanly

Stop the service cleanly: run `systemctl --user stop slotstream-qwen4-front.service` (or `bash tools/amd/qwen4_front_service.sh stop <state-dir>`, which creates `<state-dir>/run/STOP` and sends `SIGTERM` to the container with a 150 s drain grace). Confirm zero remaining containers (`podman ps --filter name=slotstream-qwen4-front`), confirm `<state-dir>/run/END` records `status=stopped rc=0`, and run `bash tools/amd/run.sh status` to verify `gtt_used_mib` and `mem_avail_mib` returned to host baseline.

## Documented deviations from docs/server-api.md

Each deviation is deliberate, all following revision finding 3 of
`audit/revision-step37-front.md`: status >= 500 trips the router's circuit
breaker, 429 does not.

- POST during `loading` returns 429 where the doc says 503.
- Queue overflow returns 429 `busy` where the doc says 503 `queue_full`.
- Memory pressure returns 429 `memory_pressure` where the doc says 503
  `insufficient_memory`.
- The root route text is `slotstream-spark qwen4 front is running` rather than
  `slotstream-spark is running`.
- `queue_max` defaults to 0 (immediate 429 on collision) rather than the doc's
  4 waiting slots.

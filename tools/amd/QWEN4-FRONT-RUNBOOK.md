# Qwen4 front operator runbook

Operator runbook for the on-demand Qwen4-35B-A3B HTTP front on the AMD host.
The sections below carry the operator text of `PLAN-qwen4-front.md` section 8
plus the on-demand service topology of `PLAN-qwen4-service.md`; the closing
section carries the documented deviations from `docs/server-api.md` declared by
the same plan. The serving process is `tools/amd/serve_qwen4.py` behind the
wrapper `tools/amd/qwen4_front_service.sh` and the unit
`deploy/slotstream-qwen4-front.service`; the address clients use is
`127.0.0.1:18436`, held by the guardian, and the front itself listens on the
internal loopback address `127.0.0.1:18438`.

## On-demand topology

The service is on demand, not resident. `deploy/slotstream-qwen4-guardian.service` is an always-on stdlib listener on `127.0.0.1:18436` that never loads the model: while the front answers on `127.0.0.1:18438` the guardian splices the two TCP streams byte for byte, SSE and keep-alive clients included; while the front is down the guardian answers itself, `GET` routes observe the state without waking anything, and only a `POST` to `/v1/chat/completions` runs a debounced `systemctl --user start --no-block` of `deploy/slotstream-qwen4-front.service`. While the unit is activating, the guardian answers the POST with 429 `starting` and `Retry-After: 10`; a client retries until the front accepts the connection. When the unit is in systemd `failed` state it is never auto-restarted and the guardian answers 503 `aborted` until the operator runs `systemctl --user reset-failed slotstream-qwen4-front.service` (see Incidents). `deploy/slotstream-qwen4-reposo.timer` fires `deploy/slotstream-qwen4-reposo.service` every 5 minutes; the checker clean-stops the front with the wrapper stop after 20 idle minutes (`--idle-minutes`), keeps it up whenever the front reports busy, queued or `loading`, and skips while the unit is `failed` or already inactive. Thermal policy is unchanged: this runbook never touches CPU thermal knobs (`boost`, `scaling_max_freq`), the host-wide thermal vigilante stays the single owner of that decision, and this topology adds no thermal companion unit.

## Coexistence rules

Coexistence rules restated from `AGENTS.md` and `docs/guard.md`: run at most one model process of this project at a time (enforced by `<state-dir>/run/.model.lock`); bind loopback (`127.0.0.1:18436`) only, using `SLOTSTREAM_EXTRA_BIND` only with `SLOTSTREAM_API_KEY` set for same-host containers and reaching the service from the Mac solely over an SSH tunnel (`ssh -N -L 18437:127.0.0.1:18436 <host>`); keep `oom_score_adj` at 1000 on every process started; never bypass the memory and neighbor GTT preflight; never touch CPU thermal knobs (`boost` or `scaling_max_freq`) in the serving unit; never pass `--dangerously-skip-permissions`; keep `qwen4-35b-a3b-artifact` read-only outside git.

## Durable tree deploy

The units run the tree at `~/slotstream-amd/qwen4-front/tree`, deployed by `bash tools/amd/sync_qwen4_tree.sh` with the host as the positional argument or the operator-provided target variable (`--ref`, `--dest`, `--local` and `--dry-run` are available). The script archives one commit as a tar with `git archive`, hashes it locally with SHA256, streams it to the host, verifies the hash on the receiving side before extracting anything (a mismatched stream never reaches the tree), extracts into a sibling staging dir, writes `.deployed-commit` carrying `commit=<sha>` and `tar_sha256=<hex>`, and swaps the tree atomically; the sibling state dir `~/slotstream-amd/qwen4-front` is never touched. Confirm the stamp with `cat ~/slotstream-amd/qwen4-front/tree/.deployed-commit` and compare its `commit=` value with `git rev-parse HEAD` before installing.

## Boot persistence and migration

Boot persistence lands only on `deploy/slotstream-qwen4-guardian.service` and `deploy/slotstream-qwen4-reposo.timer`; `deploy/slotstream-qwen4-front.service` is linked but never enabled at boot, because the guardian wakes it on demand and the reposo timer clean-stops it again. Run `bash tools/amd/install_qwen4_units.sh` (flags `--tree`, `--unit-dir`, `--no-start`, `--check`, `--dry-run`): it links the four units from the tree's `deploy/` into `~/.config/systemd/user/`, runs `systemctl --user daemon-reload`, verifies with `systemd-analyze --user verify`, requires `Linger=yes` (`loginctl show-user <user> --property=Linger`) and enables nothing when linger is not yes, then enables the guardian and the reposo timer only. `--check` re-verifies the same facts read-only.

Migrating a hand-launched guest instance (for example one started from a `/tmp` checkout) is one pass and never runs two instances at once: stop it with `bash ~/slotstream-amd/qwen4-front/tree/tools/amd/qwen4_front_service.sh stop ~/slotstream-amd/qwen4-front`, confirm `<state-dir>/run/END` records `status=stopped rc=0`, confirm zero containers remain with `podman ps -a --filter name=slotstream-qwen4-front`, confirm `bash tools/amd/run.sh status` shows the host baseline restored, deploy the durable tree as above, then run the installer. The guardian and the timer come up enabled and the first client POST wakes the front.

## Pre-start host check

Pre-start host check on the AMD host: run `bash tools/amd/run.sh status` and `bash tools/amd/qwen4_front_service.sh preflight --profile streamed <tree> <models-dir> qwen4-35b-a3b-artifact <state-dir>`. Ready thresholds for default `streamed` (14-chunk) are `gtt_used_mib <= 39612` and `mem_avail_mib >= 53794` (`55,084,111 kB`); for `full` (25-chunk), `gtt_used_mib <= 39612` and `mem_avail_mib >= 64421` (`65,966,671 kB`). Exit 75 means an unrelated workload (`llama.cpp` or eval containers) currently holds the host; do not kill neighbor workloads and do not force-start.

## Start the service

Start the service (on-demand path): after the durable tree deploy and `tools/amd/install_qwen4_units.sh` there is nothing to start by hand. The guardian and the reposo timer run from boot with `Linger=yes`, and the front starts when a client POSTs `http://127.0.0.1:18436/v1/chat/completions`. Start the service (standalone guarded wrapper path with wait-and-retry, for a hand-launched instance outside systemd): run `bash tools/amd/qwen4_front_service.sh start --wait --profile streamed <tree> <models-dir> qwen4-35b-a3b-artifact <state-dir>`. While the host is occupied, the wrapper stays in `waiting` state polling preflight every 30 to 120 s until the host clears; monitor with `tail -f <state-dir>/logs/service.log` or `journalctl --user -u slotstream-qwen4-front.service -f`. Starting the unit directly with `systemctl --user start slotstream-qwen4-front.service` stays possible for maintenance; the reposo timer clean-stops it again once it has been idle for 20 minutes.

## Health-check and verify readiness

Health-check and verify readiness: poll `curl -s -i http://127.0.0.1:18436/health`. While the front is down the guardian answers the GET itself with 503 and a payload whose `status` is `stopped`, `starting` or `failed` plus the systemd unit state, and no GET ever wakes anything. Once the front accepts connections the same URL relays to the front: 503 `loading` during startup and 200 `ready` once loaded, showing `profile`, `pool_records`, `vm_rss_mib`, `device_reserved_mib`, `mem_avail_mib`, and `gtt_used_mib`. Check `curl -s http://127.0.0.1:18436/v1/models` (the guardian answers 503 `stopped` for it while the front is down) and inspect Prometheus counters with `curl -s http://127.0.0.1:18436/metrics` (the guardian's own gauges while down, the front's counters once up). Run a smoke request with `curl -sN http://127.0.0.1:18436/v1/chat/completions -H 'content-type: application/json' -d '{"model":"qwen4-35b-a3b","stream":true,"max_tokens":32,"messages":[{"role":"user","content":"Reply with OK."}]}'`: the first POST wakes the unit and answers 429 `starting` with `Retry-After: 10` while the model loads; once the front accepts, the request streams as usual. From the Mac, open the tunnel on a deliberately different local port (`ssh -fN -L 18437:127.0.0.1:18436 <amd-host>` and target `http://127.0.0.1:18437`): local 18436 is the default target of existing Mac-side tooling (`tools/openai_tools_gate.py`, `tools/api_robustness.sh`, `tests/gates/test_serve_smoke.py`) and would collide.

## Extra bind topology

The one declared extra bind of `docs/server-api.md` keeps working behind the on-demand service. Set `SLOTSTREAM_EXTRA_BIND` and `SLOTSTREAM_API_KEY` together in the units' shared environment file `~/slotstream-amd/qwen4-front.env`; the guardian and the front both read it, and a wildcard address or a missing key fails closed at startup (the guardian exits 2 before binding anything). The guardian then serves the extra address on port 18436 next to its loopback address: every request arriving there while the front is down needs `Authorization: Bearer $SLOTSTREAM_API_KEY` and an unauthorized one gets 401 before anything else, so it can never wake the unit. The front, once running, serves the same extra address on port 18438: that listener is the backend itself, it bypasses the guardian, it can never wake the unit because there is no guardian in that path, and it only answers while the front is already up. Both listeners exist for same-host consumers only; on-demand consumers target the guardian on `127.0.0.1:18436`.

## Incident handling

Incident handling: when a smoke POST or any client returns 503 `aborted`, the front unit is in systemd `failed` state and nothing auto-restarts it; inspect `journalctl --user -u slotstream-qwen4-front.service` and the unit's `END`, and after any rc 2/76/137 outcome run `systemctl --user reset-failed slotstream-qwen4-front.service` before expecting the next wake to succeed; the guardian answers 503 `aborted` until then. On 429 `starting`, the debounced wake is already in flight; poll the health route and retry. On HTTP 429 `busy`, back off for `Retry-After` seconds and retry (normal single-slot contention, never restart); on HTTP 400 `uncertified_toolcall_effort`, set `reasoning_effort` to `"high"` or omit it when sending `tools`; on `END` showing `status=cut rc=76`, inspect `service.log` and `bash tools/amd/run.sh status` to confirm neighbor GTT and `MemAvailable` recovered before restarting; on `END` showing `status=aborted rc=137` (kernel OOM kill), do not restart until the host memory state and neighbor footprint are verified and keep the service on `streamed` rather than `full`.

## Stop the service cleanly

Stop the service cleanly: run `systemctl --user stop slotstream-qwen4-front.service` (or `bash tools/amd/qwen4_front_service.sh stop <state-dir>`, which creates `<state-dir>/run/STOP` and sends `SIGTERM` to the container with a 150 s drain grace). The reposo checker runs the same stop script automatically after 20 idle minutes; `systemctl --user start slotstream-qwen4-reposo.service` exercises the same path by hand and `python3 tools/amd/qwen4_reposo.py --state-dir <state-dir> --dry-run` prints the decision without stopping anything. Confirm zero remaining containers (`podman ps --filter name=slotstream-qwen4-front`), confirm `<state-dir>/run/END` records `status=stopped rc=0`, and run `bash tools/amd/run.sh status` to verify `gtt_used_mib` and `mem_avail_mib` returned to host baseline.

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

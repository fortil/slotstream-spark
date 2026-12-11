# familias-qwen4-service: the Qwen4 front migrated to an on-demand systemd user service on the AMD host
Date: 2026-12-11
Capture: db/sources/runs/2026/12/20261211-familias-qwen4-service/
Command: PLAN-qwen4-service.md steps 11-14 — bash tools/amd/sync_qwen4_tree.sh, bash tools/amd/install_qwen4_units.sh (+ --check), the reposo wiring exercise, the on-demand wake probes, and the structured captures, run by the implementer engine and completed by the orchestrator after a live-found installer defect
Backend: the host's own systemd user manager (systemd 259), quadlet-style linked units under ~/.config/systemd/user/, the deployed tree at ~/slotstream-amd/qwen4-front/tree pinned to d3c5743, guardian on 127.0.0.1:18436 relaying to the wrapper-driven front on 127.0.0.1:18438

| check | ok |
|---|---|
| durable_tree_verified | yes |
| deployed_commit_matches_head | yes |
| guest_clean_stop | yes |
| end_status_stopped_rc0 | yes |
| zero_duplicate_containers | yes |
| no_leftover_wrapper_processes | yes |
| units_installed_linger_guardian_timer | yes |
| front_unit_linked_never_enabled | yes |
| installer_check_after_fix | yes |
| reposo_unit_wiring_exercised | yes (Result=success on the skip path) |
| on_demand_wake_to_unit_start | yes (POST -> 429 starting in 0.02s, start invoked, unit active) |
| load_pending_neighbor_gtt | by design (the resident neighbor holds 59396 MiB over the 39612 limit; the wrapper polls every 120 s and loads when it clears, as it did in the smoke window) |
| installer_defect_found_live | yes (systemd 259 unlink on disable; fixed in d3c5743 with a modeled-unlink regression test) |

Verdict: PASS — the migration completed with every sub-check green: the guest instance stopped cleanly through the certified stop (END status=stopped rc=0, device_reserved_mib 0, zero duplicate containers and wrappers), the durable tree carries the pinned commit verified by SHA256 before extraction, the four units are linked with Linger=yes and boot persistence on guardian and reposo timer only (the front is linked and never enabled), the installer defect found live on the host (systemd 259 removing a linked unit's symlink on disable) is fixed with a modeled-unlink regression test, the guardian answers 503 stopped/starting without waking anything, and a chat POST wakes the unit in 0.02 s; the load itself is pending the resident neighbor's GTT exactly as the wait-and-retry design intends, and no new performance targets were set

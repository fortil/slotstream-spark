# familias-dm6-dm12-coexistence
Date: 2026-12-02
Decision: DM6_32K_AND_DM12_SCENARIO_C (default context window 32,768; coexist permanently on the AMD target host with 1 remaining inference service resized to 512K KV pool and 4 parallel slots, secondary service retired from this host, keeping >= 12 GiB OS/headroom floor, `oom_score_adj=1000`, one model process at a time, and fresh RAM/GTT check before every heavy run)
Evidence: db/records/measurements/familias-precheck.md
Reversal: re-enable the retired service or adjust the remaining service KV pool and router budget if workload priorities change, and lower the `slotstream` memory ceiling accordingly.

- Before applying Scenario C (`familias-precheck.md`), two neighbor inference services held 82.8 GiB GTT and left 23.6 GiB `MemAvailable`.
- After retiring the secondary service and resizing the remaining service to `-c 524288 --parallel 4` (with router `kv_budget_tokens` updated to 471,859 and `max_concurrent` to 4), measured host state on 2026-12-02 is `MemAvailable = 86.7 GiB` (`90,954,716 kB`) and `gtt_used = 34.71 GiB` of 124.0 GiB (89.3 GiB GTT free).
- Leaving a 12 GiB safety cushion gives `slotstream` a ~74 GiB usable ceiling while coexisting live without pausing the remaining service, enough for ~55 GiB of Step-3.7 expert pool (~6,655 slots, ~55% of all 12,096 experts) at a 32K window.

# familias-qwen4-serving-bench: the Qwen4 pool unlock measured next to the resident neighbor
Date: 2026-12-10
Capture: db/sources/runs/2026/12/20261210T041109-familias-qwen4-serving-bench/
Command: the steps of tools/amd/bench_chain_qwen4.sh, as written in tools/amd/SERVING-BENCH-WINDOW.md
Backend: torch 2.14.0a0+rocm7.15.0a20260721, triton 3.8.0+git4774139f.rocm7.15.0a20260721, HIP 7.15.0, device gfx1151, tuning key gfx1151, image sha256:473c1cef6dedf60548b2f7297c1be50d6c45f4b87f4b6b97b809597517955ee3

| check | ok | detail |
|---|---|---|
| certified_numerics | True | the tool-high greedy prefix matches the engine free-p00-high generation of engine-free.json at the certified configuration pool 255 group 255; free-p00-high.json pins the prompt identity only |
| coverage:decode-full | True | chunks_touched 25 of 25, max_layer_resident 253 |
| coverage:ttft-8192-full | True | chunks_touched 25 of 25, max_layer_resident 249 |
| effort_pin | True | toolcall_effort must be high in every decode process |
| envelope:decode-full | True | guard True, floor True, gtt True, load host 17530961920 B, load device 46135246848 B, serve device 47926214656 B, host drop 49967575040 B against peak 54664968728 B |
| envelope:decode-streamed | True | guard True, floor True, gtt True, load host 17527947264 B, load device 34993078272 B, serve device 36784046080 B, host drop 40180523008 B against peak 43521227288 B |
| envelope:ttft-2048-full | True | guard True, floor True, gtt True, load host 17532219392 B, load device 46135246848 B, serve device 48632954880 B, host drop 51993624576 B against peak 54664968728 B |
| envelope:ttft-8192-full | True | guard True, floor True, gtt True, load host 17532235776 B, load device 46135246848 B, serve device 48632954880 B, host drop 52091375616 B against peak 54664968728 B |
| finite | True | every timing and logit row is finite and every token id is in [0, 248320) |
| ledger:decode-full | True | record_bytes 24858722304 vs loader 24858722304, reads 9726 x 2555904 B, decode_max_reads 12 of 320 |
| ledger:decode-streamed | True | record_bytes 284104065024 vs loader 284104065024, reads 111156 x 2555904 B, decode_max_reads 85 of 320 |
| ledger:ttft-2048-full | True | record_bytes 20439564288 vs loader 20439564288, reads 7997 x 2555904 B, decode_max_reads 0 of 320 |
| ledger:ttft-8192-full | True | record_bytes 22885564416 vs loader 22885564416, reads 8954 x 2555904 B, decode_max_reads 0 of 320 |
| lru:decode-streamed | True | evictions 105276, misses 111156, capacity 5880, chunks_touched 25 of 25 |
| no_reread:decode-full | True | evictions 0, record_reads 9726, unique 9726 |
| no_reread:ttft-2048-full | True | evictions 0, record_reads 7997, unique 7997 |
| no_reread:ttft-8192-full | True | evictions 0, record_reads 8954, unique 8954 |
| pool_invariance | True |  |
| routing_coverage:decode-full | True | max_layer_resident 253 of 256, unique 9726 of 10240: frozen-prompt routing coverage, informational; per-layer saturation is owned by the routing-dispersion calibration |
| routing_coverage:ttft-2048-full | True | max_layer_resident 237 of 256, unique 7997 of 10240: frozen-prompt routing coverage, informational; per-layer saturation is owned by the routing-dispersion calibration |
| routing_coverage:ttft-8192-full | True | max_layer_resident 249 of 256, unique 8954 of 10240: frozen-prompt routing coverage, informational; per-layer saturation is owned by the routing-dispersion calibration |
| threshold | True | all 18 guard cases ok |
| unlock:decode-full | True | records 10240, group 256, max_layer_resident 253 |
| unlock:ttft-2048-full | True | records 10240, group 256, max_layer_resident 237 |
| unlock:ttft-8192-full | True | records 10240, group 256, max_layer_resident 249 |
| warm:decode-full | True |  |
| warm:decode-streamed | True |  |
| warm:ttft-2048-full | True |  |
| warm:ttft-8192-full | True |  |

Qwen4 25-chunk warm decode 8.44 tok/s (target >= 10.0, met: False, median of 15 warm repetitions across 3 fixed prompts, 128 new tokens, 32K window, batch 1).
Qwen4 cold 8K TTFT 36.58 s (target <= 60.0, met: True, 8,192 tokens, empty 25-chunk pool in a fresh container, sub-block 1024).
Qwen4 pool 10,240 records across 25 chunks, 0 evictions, 0 warm re-reads (peak GTT and guard headroom in the checks table).
INFO streamed 14-chunk profile: warm median 7.68 tok/s, last-rep hit rate 0.837; cold pool means an empty ExpertPool in a fresh container process, and the host page cache may be warm within a window.

Verdict: PASS — every binding bar holds: the guard envelope, the full-pool unlock, the ledger and loader integrity, zero unexplained re-reads, the tool-calling effort pin, pool-size invariance and the certified-numerics control against the tool-calling gate's v2 capture

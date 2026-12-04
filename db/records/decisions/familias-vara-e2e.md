# familias-vara-e2e
Date: 2026-12-02
Decision: STEP_VARA_E2E_2TOKS_60S (minimum Step-3.7 local serving bar: median decode E2E >= 2.0 tok/s and cold 8K TTFT <= 60 s at 32K window, 1 concurrent request, MTP off, under DM12 coexistence; H2/H3 require 20% model headroom before committing to full vertical)
Evidence: db/records/measurements/familias-sk-f0.md, db/records/measurements/f0-sk-a2.md
Reversal: adjust the minimum bar only by explicit owner decision if H2 traces (`h`) or H3 prefill measurements show a different tradeoff worth accepting.

- Grounded in real AMD target measurements (`bw_sost = 7.10 GB/s`, `qd=1 = 1.343 ms`, Step MoE HIP `176.2 GB/s`, `mmap+hipHostRegister` `216.1 GB/s`).
- Sets a concrete stop/go threshold for H2 (`t_model(h) <= 400 ms`) and H3 prefill before investing in full serving and frontend integration.

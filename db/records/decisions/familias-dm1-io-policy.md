# familias-dm1-io-policy
Date: 2026-12-02
Decision: DM1_A_HASH_PREFETCH_ONLY (skip striped single-record NVMe reads in v1; keep hash-based prefetch for DSV4 layers 0-2)
Evidence: db/records/measurements/familias-sk-f0.md
Reversal: enable striped reads in `slotio/src/reader.cpp` behind `SLOTSTREAM_STRIPED_READ` only if moving to an NVMe/filesystem where single-thread `qd=1` leaves >= 40% headroom below `bw_sost` and passes the 0.60x latency gate.

- `SK-F0` on the AMD target NVMe (`btrfs`, `O_DIRECT` 4096 B aligned `pread`) measured `bw_sost = 7.10 GB/s` and single-thread `qd=1` latencies of 1.343 ms for Step 8.85 MB (6.59 GB/s = 92.8% of `bw_sost`) and 2.094 ms for DSV4 14.16 MB (6.76 GB/s = 95.2% of `bw_sost`).
- Splitting one record across N=2/4/8 threads made Step slower (1.036x-1.062x) and improved DSV4 by at most 0.908x, far short of the 0.60x gate.
- Dropping striped reads saves 1-2 agent-weeks of `slotio` C++ work in MF2 without losing NVMe throughput on the target hardware.

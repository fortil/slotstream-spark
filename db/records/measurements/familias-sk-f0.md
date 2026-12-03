# familias-sk-f0: SK-F0 NVMe baseline and striped-read check on the AMD target host
Date: 2026-12-02
Model: none (synthetic expert record sizes: 2.76, 8.85, 13.37, 14.16 MB)
Backend: host-io (Linux btrfs NVMe, O_DIRECT pread)
Capture: db/sources/runs/2026/12/20261202T234700-familias-sk-f0/ (raw output stays local in .tasky/precheck/sk-f0-raw.md)
Command: C++ O_DIRECT pread benchmark on a temporary 2.0 GiB random incompressible file on the target NVMe btrfs filesystem (removed after run; `oom_score_adj 1000`; 2 neighbor services active)

`O_DIRECT` with 4096-byte aligned `pread` succeeded on `btrfs` with zero fallback. Sequential sustained bandwidth over 2.0 GiB (4 MiB blocks): 1 thread = 5.75 GB/s; 8 threads (`bw_sost`) = 7.10 GB/s.

| Random qd=1 record (40 samples) | Size (B) | p50 (ms) | p95 (ms) | p99 (ms) | p50 GB/s | % of `bw_sost` |
|---|---:|---:|---:|---:|---:|---:|
| Qwen ref (2.76 MB) | 2,764,800 | 0.515 | 0.525 | 0.536 | 5.37 | 75.6 % |
| Step-3.7 affine g64 (8.85 MB) | 8,847,360 | 1.343 | 1.362 | 1.365 | 6.59 | 92.8 % |
| DSV4 FP4 native (13.37 MB) | 13,369,344 | 1.984 | 1.987 | 1.988 | 6.74 | 94.9 % |
| DSV4 affine g64 (14.16 MB) | 14,155,776 | 2.094 | 2.110 | 2.114 | 6.76 | 95.2 % |

| Striped single record (`pread` + `memcpy`, 30 samples) | Stripes N | p50 (ms) | p95 (ms) | Ratio vs N=1 | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| Step 8.85 MB | 1 | 1.490 | 1.535 | 1.000 | 5.94 |
| Step 8.85 MB | 2 | 1.559 | 1.678 | 1.046 | 5.68 |
| Step 8.85 MB | 4 | 1.543 | 1.661 | 1.036 | 5.73 |
| Step 8.85 MB | 8 | 1.582 | 1.744 | 1.062 | 5.59 |
| DSV4 14.16 MB | 1 | 2.488 | 2.532 | 1.000 | 5.69 |
| DSV4 14.16 MB | 2 | 2.381 | 2.609 | 0.957 | 5.95 |
| DSV4 14.16 MB | 4 | 2.260 | 2.326 | 0.908 | 6.26 |
| DSV4 14.16 MB | 8 | 2.307 | 2.602 | 0.927 | 6.14 |

| Concurrent misses (`R` records in parallel, 1T/rec, 25 samples) | R | p50 (ms) | p95 (ms) | Aggregate GB/s |
|---|---:|---:|---:|---:|
| Step 8.85 MB | 1 / 2 / 3 / 4 | 1.508 / 3.123 / 4.374 / 5.717 | 1.601 / 3.227 / 4.439 / 5.803 | 5.87 / 5.67 / 6.07 / 6.19 |
| DSV4 14.16 MB | 1 / 2 / 3 / 4 | 2.549 / 5.017 / 6.905 / 9.591 | 2.612 / 5.129 / 7.204 / 9.891 | 5.55 / 5.64 / 6.15 / 5.90 |

Verdict: PASS — O_DIRECT works on btrfs (`bw_sost` 7.10 GB/s); single-thread qd=1 already saturates 93-95% of NVMe (striped reads fail the 0.60x gate: 1.046x Step, 0.908x DSV4)

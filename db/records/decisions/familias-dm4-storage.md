# familias-dm4-storage
Date: 2026-12-02
Decision: DM4_A_KEEP_ON_EXISTING_NVME (keep raw checkpoints and repacked artifacts on the existing NVMe without buying additional storage)
Evidence: db/records/measurements/familias-precheck.md
Reversal: add or expand storage only if future models or a full bf16 Step download (402.7 GB) push free space below a 200 GB safety margin.

- `SK-P0` measured 1.9 TB total on the target NVMe (`btrfs`), with 475 GB used (26%) and 1.4 TB free.
- Step-3.7-Flash E7 plus repacked artifacts (~221.6 GB) and DeepSeek-V4-Flash-0731 (~320 GB) fit together with more than 800 GB of free space remaining, keeping checkpoints intact for oracle parity and reproducible perplexity runs.

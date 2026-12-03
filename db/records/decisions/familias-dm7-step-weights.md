# familias-dm7-step-weights
Date: 2026-12-02
Decision: DM7_1_E7_PLUS_BF16_QUALITY_GATE (use the 4-bit community affine g64 checkpoint E7 for bring-up and download the official bf16 checkpoint 402.7 GB in H2 to measure E7 quality against bf16 before building H3/H4; target gate `PPL_E7 / PPL_bf16 - 1 <= 0.02` plus tool-calling probes)
Evidence: db/records/measurements/familias-precheck.md, db/records/decisions/familias-dm4-storage.md
Reversal: delete the bf16 checkpoint after the H2 quality record passes to reclaim 402.7 GB, or switch to own quantization / fallback Step-3.5 if E7 fails the quality gate.

- The target NVMe has 1.4 TB free (`familias-precheck.md`), so both E7 (104 GiB already on disk) and the official bf16 reference (402.7 GB) fit comfortably.
- Measuring E7 against bf16 in H2 prevents investing H3/H4 engineering weeks on a third-party 4-bit quantization whose quality relative to the official weights was never verified.

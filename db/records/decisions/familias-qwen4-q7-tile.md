# Decision: the Qwen4 QSA attention tile is BLOCK_M 8

Decision: QSA_BLOCK_M_8

Date: 2026-12-08

Evidence: db/records/measurements/familias-qwen4-q7-qsa-tile.md paired ABBA timing with both tiles compiled at every row shape, shared memory 16384 to 32768 B under the 65536 B ceiling, parity at or below 0.0029, deterministic across launches and M8 bitwise equal to the vendored launcher; tools/amd/q7_qsa_tile.py the decision rule; slotstream_spark/kernels/qsa_tile.py the explicit-tile launcher; db/records/decisions/familias-qwen4-spec.md the Q7 freeze.

Rationale: the paired median ratio t(M16)/t(M8) at decode (rows 1) was 1.0094 and at prefill rows 2048 was 0.9895, both inside the pre-registered 2 percent tie band, so the rule keeps the upstream tile: BLOCK_M 8 equals next_power_of_2(16 // 2) with no padded rows. Rows 256 and 512 measured M16 about 1.8 to 2.1 percent faster; they are not decision inputs under the frozen rule and are recorded as information in the measurement record. `QSA_BLOCK_M` is set to 8 in `slotstream_spark/kernels/qwen4_ops.py` in the same commit as this record, and the fail-closed refusal stays for any caller before the constant is read.

Reversal: re-run `tools/amd/q7_qsa_tile.py` after any change of the image digest, the torch, triton or HIP version, `slotstream_spark/kernels/qsa_tile.py`, or the vendored config selection. A paired median ratio that crosses the pre-registered 2 percent band at decode, or at prefill rows 2048 while decode stays inside, reverses this decision through a new record and a new commit.

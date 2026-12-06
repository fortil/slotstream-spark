# familias-qwen4-checkpoint
Date: 2026-12-04
Decision: QWEN4_CHECKPOINT_PINNED (the Qwen4-35B-A3B family is built from Hugging Face revision 849378c8db0d4537b7c6731738147378729d8920 of Qwen/Qwen4-35B-A3B, downloaded whole to the model directory of the AMD host on 2026-12-04 and verified file by file against the SHA-256 of that revision; the small files are vendored in third_party/qwen4-35b-a3b-metadata/)
Evidence: third_party/qwen4-35b-a3b-metadata/REVISION, third_party/qwen4-35b-a3b-metadata/SHA256SUMS, third_party/qwen4-35b-a3b-metadata/SHA256SUMS.vendored, third_party/qwen4-35b-a3b-metadata/tensors.csv, third_party/qwen4-35b-a3b-metadata/ngram_buffers.json, audit/revision-qwen4-fases01.md
Reversal: move the pin only with a new download verified the same way, then refresh the metadata folder and the spec (slotstream_spark/model/families/qwen4.py).

## 1. What was downloaded

Command on the host, after a free-space check of its home disk: `hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 --local-dir <model-dir>`, with network and disk only (no GPU and no container). The revision holds 55 files and 113,675,734,287 B: 33 weight shards, 4 tokenizer data files (`tiktoken.model` and the vocabulary, merges and tokenizer JSON of `tokenizer-compat/`) and 18 small text files. The repository was last modified 2026-12-04T04:11:15Z.

## 2. How it was verified

Every SHA-256 of the pinned revision was read from the repository API before the download (the LFS `oid` of the 37 large files and the git blob id of the 18 small ones) and written to `SHA256SUMS`. On the host, `sha256sum -c` against a copy of that manifest passed 55 of 55 files. The check was repeated after the manifest was rewritten, because the first write had been truncated by the shell. The 22 small files were also fetched on the Mac and matched their hashes; 17 of the 18 text files are vendored and `SHA256SUMS.vendored` covers the folder as it is kept (`.gitattributes` is not vendored, and the model card keeps its content under the name `MODEL_CARD.md`).

## 3. What the checkpoint holds

| | |
|---|---:|
| tensors | 1,466 in 33 shards |
| tensor bytes | 113,646,523,896 B |
| bf16 values | 56,823,261,808 |
| int64 values (the three n-gram buffers) | 35 |
| text model, vision and MTP excluded | 55,518,065,827 values |
| vision tower | 446,571,248 parameters |
| MTP layer | 858,624,768 parameters |

The three stored buffers of the n-gram hash were read from the last shard of the download (35 int64 values at file offsets 81,472 to 81,752 of `model-00033-of-00033.safetensors`, a read of 280 B) and are vendored in `ngram_buffers.json`. They equal the seed-1234 formulas over the first 16 primes after 10,000,000, which `tests/t0/families/test_qwen4_spec.py` checks against the vendored values.

## 4. Limits of this evidence

The weights were verified by hash only: no tensor of the download has been loaded or run. The revision was the tip of `main` on 2026-12-04 and is pinned by commit, so a later change upstream does not move it. A process file of the download (`<model-dir>.dl.pid`) and its log (`<model-dir>.dl.log`) stay on the host next to the manifest (`<model-dir>.sha256`); nothing was removed.

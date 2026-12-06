# Qwen4-35B-A3B metadata

Small files copied from the Hugging Face repository of Qwen4-35B-A3B (architecture `Qwen4MoeForConditionalGeneration`). The weights are not here. The spec of this model family (`slotstream_spark/model/families/qwen4.py`) freezes its geometry from these files, and they let a machine without weights check tensor shapes, the tokenizer and the chat template.

Source and revision: see `REVISION` (a Hugging Face repository and commit; the small files were fetched on 2026-12-04 and the whole checkpoint was downloaded on the same day).

| File | What it is |
|---|---|
| `REVISION` | Repository and pinned revision, with its last-modified time. |
| `config.json` | Model configuration (`text_config` and `vision_config`). |
| `generation_config.json` | Default sampling settings of the checkpoint. |
| `model.safetensors.index.json` | Shard index of the checkpoint (1,466 tensors in 33 shards). |
| `tensors.csv` | One row per tensor (name, shard, dtype, shape, numel, bytes, data offsets in the shard, `file_offset` from the first byte of the shard file, category, layer), read from the safetensors headers. |
| `ngram_buffers.json` | The 35 int64 values of the three stored buffers of the n-gram hash (multipliers, head sizes, head offsets), read from the last shard of the download. |
| `SHA256SUMS` | SHA-256 of the 55 files of the repository at the pinned revision, the 33 shards included. It describes the downloaded checkpoint, not this folder: it passes only against a full download, and it lists the model card under its original name `README.md`. |
| `SHA256SUMS.vendored` | SHA-256 of every file of this folder as it is kept here. It passes in place. |
| `tokenizer_config.json` | Settings of the reference tokenizer. |
| `tokenization_qwen4.py`, `encoding_qwen4.py` | The reference tokenizer and chat encoding. They need `tiktoken`. |
| `tiktoken.model` | The BPE ranks of the reference tokenizer (248,044 lines, 4.8 MB). Vendored since build phase point 4 with its hash pinned to `SHA256SUMS` line 47. |
| `tokenizer-compat/tokenizer_config.json` | Settings of the compatibility tokenizer. |
| `tokenizer-compat/chat_template.jinja` | The Jinja chat template, kept by the source repository for compatibility. Its text output matches the reference encoder, its token ids do not always (see `README-tokenizer.md`). |
| `processing_qwen4.py`, `qwen4_detector.py` | The multimodal processor and the tool-call detector of the source repository, kept for completeness. |
| `preprocessor_config.json`, `processor_config.json`, `video_preprocessor_config.json`, `configuration.json` | Preprocessing and serving settings, kept for completeness. |
| `README-tokenizer.md` | The tokenizer notes of the source repository. |
| `MODEL_CARD.md` | The model card of the source repository (it was `README.md` there). |
| `LICENSE` | Apache License 2.0. |

Not copied, because they are data files: `tokenizer-compat/tokenizer.json` (13.3 MB), `tokenizer-compat/vocab.json` (7.0 MB), `tokenizer-compat/merges.txt` (3.6 MB) and the 33 weight shards (113.66 GB). `SHA256SUMS` lists their hashes.

The official model code is not in this repository: it is part of transformers 5.26.0 (`models/qwen4_moe`), kept unchanged in `../transformers-5.26.0-qwen4_moe/` under Apache-2.0.

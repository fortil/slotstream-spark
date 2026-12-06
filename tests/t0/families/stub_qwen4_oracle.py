"""Stub oracle for the parity tests: the engine itself as a stand-in for transformers 5.26.0.

The stub produces dumps in the same `qwen4-parity-dump-v1` format the container oracle will
write, with every pin valid, so the comparison machinery is exercised end to end on the Mac.
Injected defects stand in for the real ones: a swapped expert (the control), a zeroed table
and a shifted hidden, plus a patch hook (for example a monkeypatch of
`qwen4_ref_ops.fold_norm` that rounds the fold to bf16). Tests only, never imported by the
package.
"""
import contextlib
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_parity
from slotstream_spark.model.families.qwen4_ref_engine import Qwen4RefEngine
from slotstream_spark.model.families.qwen4_ref_weights import Qwen4RefWeights
from synth_qwen4 import bf16_bits, bf16_to_f32
from synth_qwen4_model import MODEL_CHUNK_BYTES


class SwappedExperts(Qwen4RefWeights):
    """An adapter whose `expert(layer, e)` exchanges two experts of one layer."""

    SWAP = (0, 0, 1)

    def expert(self, layer, e):
        swap_layer, a, b = self.SWAP
        if int(layer) == int(swap_layer):
            e = {a: b, b: a}.get(int(e), int(e))
        return super().expert(layer, e)


class ZeroTable(Qwen4RefWeights):
    """An adapter whose table rows are zeros: the PLE layer reads nothing."""

    def ngram_rows(self, row_ids):
        rows = super().ngram_rows(row_ids)
        return np.zeros_like(rows)


def _bf16_round(arr):
    if arr is None:
        return None
    return bf16_to_f32(bf16_bits(np.asarray(arr, dtype=np.float32))).astype(np.float32)


def stub_dump(art, ids, out_dir, *, dtype, mode="teacher_forced", prefix=0,
              weights_cls=Qwen4RefWeights, control=None, shift=None, seed=0, patch=None) -> Path:
    """Write one valid dump of the engine run over `ids` on the step 1 fixture.

    `patch` is a context manager applied during the run; `shift = (layer, rel)` adds the same
    seeded perturbation of relative norm `rel` to that layer's hidden (seed it identically on
    the dumps that must share it); `dtype` bfloat16 rounds every float array through bf16
    values; `control` is written into the meta as the swap the dump claims to carry."""
    spec = art["spec"]
    weights = weights_cls.open(art["dir"], spec, chunk_bytes=MODEL_CHUNK_BYTES,
                               allow_buffered=True, cache_residents=True)
    engine = Qwen4RefEngine(weights)
    try:
        if mode == "teacher_forced":
            with (patch() if patch else contextlib.nullcontext()):
                _, trace = engine.prefill([int(t) for t in ids], capture=True)
            logits = trace.logits
            hidden = np.stack(trace.hidden)
            mixer = trace.mixer
            router = np.stack(trace.router).astype(np.int32)
        else:
            engine.prefill([int(t) for t in ids[:prefix]])
            rows = []
            for token in ids[prefix:]:
                rows.append(engine.decode_step(token)[None, :])
            logits = np.vstack(rows)
            hidden = mixer = router = None
        if shift is not None:
            layer, rel = int(shift[0]), float(shift[1])
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(hidden[layer].shape)
            noise /= np.linalg.norm(noise)
            hidden = hidden.copy()
            hidden[layer] = hidden[layer] + rel * np.linalg.norm(hidden[layer]) * noise
        if dtype == "bfloat16":
            logits = _bf16_round(logits)
            hidden = _bf16_round(hidden)
            mixer = _bf16_round(mixer)
        meta = {
            "format": qwen4_parity.DUMP_FORMAT,
            "dtype": dtype,
            "mode": mode,
            "ids": [int(t) for t in ids],
            "prefix": int(prefix),
            "transformers_version": qwen4_parity.TRANSFORMERS_VERSION,
            "modeling_sha256": qwen4_parity.modeling_sha256(),
            "artifact_manifest_sha256": qwen4_parity.manifest_sha256(art["dir"]),
            "checkpoint_revision": spec.checkpoint_revision,
            "family": spec.family,
            "num_layers": spec.num_layers,
            "hidden_width": spec.hc_count * spec.hidden_size,
            "mixer_width": spec.hidden_size,
            "vocab_size": spec.vocab_size,
            "top_k": spec.top_k,
            "num_experts": spec.num_experts,
            "control": control,
            "table": "rows",
        }
        qwen4_parity.write_dump(out_dir, meta, logits=logits, hidden=hidden, mixer=mixer,
                                router=router)
    finally:
        engine.close()
    return Path(out_dir)

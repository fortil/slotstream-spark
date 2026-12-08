"""Synthetic bf16 oracle CHECKPOINT of the tiny Qwen4 model, and the tiny gate payloads (numpy only).

`write_model_checkpoint` writes the floats of `synth_qwen4_model.model_floats` as bf16 under the
official checkpoint names: the residents of `resident_layout`, the three int64 hash buffers,
the fused `gate_up_proj` [E, 2I, H] (gate rows first) and `down_proj` [E, H, I] of every layer,
and the table split into its shards. Two safetensors files and an index. Nothing enters git:
everything is written under the pytest tmp dirs.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from slotstream_spark.model.families import qwen4_artifact
from synth_qwen4 import bf16_bits, write_safetensors
from synth_qwen4_model import _buffer_arrays, model_floats, tiny_model_spec

_CKPT_CACHE: dict[int, dict] = {}


def write_model_checkpoint(root, spec, seed=0, extra=None) -> dict:
    """Write the checkpoint and return {"dir", "spec", "floats", "index_sha256", "names"}.

    `extra` adds named tensors (numpy arrays of uint16, int64 or float32) to the second file.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    floats = model_floats(spec, seed=seed)
    residents, experts = {}, {}
    for name, (kind, shape) in qwen4_artifact.resident_layout(spec).items():
        if kind == "ngram_buffers":
            residents[name] = _buffer_arrays(spec)[name.rsplit(".", 1)[-1]]
        else:
            residents[name] = bf16_bits(floats[name])
    for layer in range(spec.num_layers):
        gate_up, down = qwen4_artifact.expert_source_names(spec, layer)
        parts = [floats[("expert", layer, e)] for e in range(spec.num_experts)]
        experts[gate_up] = bf16_bits(np.stack(
            [np.concatenate([p["gate"], p["up"]], axis=0) for p in parts]))
        experts[down] = bf16_bits(np.stack([p["down"] for p in parts]))
    table = bf16_bits(floats["table"])
    per = spec.ngram_rows_per_shard
    for s in range(spec.ngram_parts):
        experts[qwen4_artifact.ngram_shard_name(spec, s)] = table[s * per:(s + 1) * per]
    for name, arr in (extra or {}).items():
        experts[name] = np.asarray(arr)
    files = {"model-00001-of-00002.safetensors": residents,
             "model-00002-of-00002.safetensors": experts}
    wm, total = {}, 0
    for fn, tensors in files.items():
        write_safetensors(root / fn, tensors)
        for name, arr in tensors.items():
            wm[name] = fn
            total += arr.nbytes
    index = {"metadata": {"total_size": total}, "weight_map": wm}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return {"dir": str(root), "spec": spec, "floats": floats, "names": sorted(wm),
            "index_sha256": hashlib.sha256(
                (root / "model.safetensors.index.json").read_bytes()).hexdigest()}


def model_checkpoint(tmp_path_factory, seed=0) -> dict:
    """The checkpoint built once per pytest session under the session tmp root, memoized."""
    key = int(seed)
    if key not in _CKPT_CACHE:
        root = Path(tmp_path_factory.getbasetemp()) / f"qwen4-ckpt-{seed}"
        spec = tiny_model_spec()
        if (root / "model.safetensors.index.json").exists():
            names = sorted(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"])
            out = {"dir": str(root), "spec": spec, "floats": model_floats(spec, seed=seed),
                   "names": names, "index_sha256": hashlib.sha256(
                       (root / "model.safetensors.index.json").read_bytes()).hexdigest()}
        else:
            out = write_model_checkpoint(root, spec, seed=seed)
        _CKPT_CACHE[key] = out
    return _CKPT_CACHE[key]


# --- tiny payloads --------------------------------------------------------------------------
def _ids(rng, n, spec):
    return [int(t) for t in rng.integers(0, spec.vocab_size - 2, size=n)]


def tiny_quality_sequences(path, spec=None, seed=3) -> dict:
    """Two wikitext-like and one code-like sequence; -> the validated payload."""
    from qwen4_oracle_ckpt import read_sequences, write_sequences
    spec = spec or tiny_model_spec()
    rng = np.random.default_rng(seed)
    seqs = {"wikitext-000": _ids(rng, spec.serving_window, spec),
            "wikitext-001": _ids(rng, spec.serving_window, spec),
            "code-00": _ids(rng, spec.serving_window, spec)}
    write_sequences(path, "quality", seqs, {"window_tokens": spec.serving_window})
    return read_sequences(path, spec)


def tiny_tf_sequences(path, spec=None, seed=4) -> dict:
    """Two teacher-forced sequences with a tool-call block and name/value positions in meta."""
    from qwen4_oracle_ckpt import read_sequences, write_sequences
    spec = spec or tiny_model_spec()
    rng = np.random.default_rng(seed)
    seqs = {"tf-p00-high": _ids(rng, 40, spec), "tf-p00-off": _ids(rng, 36, spec)}
    per = {"tf-p00-high": {"block": [20, 38], "name_value_positions": [23, 24, 30]},
           "tf-p00-off": {"block": [18, 34], "name_value_positions": [21, 28]}}
    write_sequences(path, "toolcall-tf", seqs, {"per_sequence": per})
    return read_sequences(path, spec)


def tiny_free_prompts(path, spec=None, seed=5) -> dict:
    """Two free-run prompts; the stop ids are the tiny spec's eos ids and `max_new` is 4."""
    from qwen4_oracle_ckpt import read_sequences, write_sequences
    spec = spec or tiny_model_spec()
    rng = np.random.default_rng(seed)
    seqs = {"free-p00-high": _ids(rng, 12, spec), "free-p00-off": _ids(rng, 9, spec)}
    write_sequences(path, "toolcall-free", seqs,
                    {"stop_ids": [94, 95], "think_close_id": 93, "max_new": 4})
    return read_sequences(path, spec)

"""The checkpoint and payload contract of the Qwen4 bf16 oracle and of the three gates.

Pure standard library and numpy (no torch). It maps the pinned bf16 checkpoint onto the oracle
state-dict names, gives read-only memmaps of its tensors, addresses the PLE table rows across
shards, fixes the three payload formats the gate tools exchange (sequences, oracle scores and
oracle generations) and computes the memory plans of the layer-streamed scorer and of the
generator. Nothing here reads a weight: a plan is arithmetic over the tensor index.
"""
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "quality"))

import ppl_wikitext  # noqa: E402
from slotstream_spark.model.families import pack_qwen4, qwen4_artifact, qwen4_oracle_map  # noqa: E402
from slotstream_spark.model.mlx_ckpt import TensorInfo  # noqa: E402,F401  (re-exported type)
from slotstream_spark.runtime import qwen4_runtime  # noqa: E402

EXCLUDED_PREFIXES = ("model.visual.", "mtp.")
HASH_BUFFERS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")

SEQUENCES_FORMAT = "qwen4-gate-sequences-v1"
SCORE_FORMAT = "qwen4-oracle-score-v1"
GEN_FORMAT = "qwen4-oracle-gen-v1"

# The defaults of the layer-streamed precedent tools/amd/rescore_step37.py (--act-mib 4096,
# SLACK_MIB 512, --logits-chunk 256); 11 bytes per logit value is its fp32 row plus the
# log-softmax and index temporaries.
ACT_ALLOWANCE_BYTES = 4096 << 20
LOGITS_CHUNK = 256
LOGITS_BYTES_PER_VALUE = 11
SLACK_BYTES = 512 << 20

_NP_DTYPES = {"BF16": np.dtype(np.uint16), "I64": np.dtype(np.int64), "F32": np.dtype(np.float32)}


class CheckpointMismatch(ValueError):
    """The checkpoint does not carry exactly the tensors the oracle expects."""


@dataclass(frozen=True)
class OracleCheckpoint:
    root: Path
    tensors: dict          # oracle name -> TensorInfo (the table excluded)
    shards: tuple          # TensorInfo of the table shards, in shard order
    excluded: int
    index_sha256: str


def _root_dir(ck) -> Path:
    root = Path(ck.root)
    return root if root.is_dir() else root.parent


def map_checkpoint(ck, spec) -> OracleCheckpoint:
    """Map every text-model tensor of a `Checkpoint` onto its oracle name.

    The vision tower and the multi-token-prediction head are counted and skipped. The set
    must equal `oracle_param_shapes(spec)` minus the table, with equal shapes, BF16 tensors and
    I64 hash buffers, plus every table shard in order; anything else raises with the first five
    problems.
    """
    problems = []
    excluded = 0
    tensors = {}
    shard_infos = {}
    expected_shards = {qwen4_artifact.ngram_shard_name(spec, s): s for s in range(spec.ngram_parts)}
    for name, info in sorted(ck.tensors().items()):
        if name.startswith(EXCLUDED_PREFIXES):
            excluded += 1
        elif "ngram_embedding.shard_" in name:
            if name in expected_shards:
                shard_infos[expected_shards[name]] = info
            else:
                problems.append(f"unknown table shard {name}")
        else:
            try:
                tensors[qwen4_oracle_map.oracle_name(name)] = info
            except ValueError:
                problems.append(f"unknown tensor {name}")
    expected = dict(qwen4_oracle_map.oracle_param_shapes(spec))
    del expected[qwen4_oracle_map.table_oracle_name(spec)]
    for name in sorted(set(expected) - set(tensors)):
        problems.append(f"missing tensor {name}")
    for name in sorted(set(tensors) - set(expected)):
        problems.append(f"unexpected tensor {name}")
    for name, shape in expected.items():
        info = tensors.get(name)
        if info is None:
            continue
        want = "I64" if name.rsplit(".", 1)[-1] in HASH_BUFFERS else "BF16"
        if tuple(info.shape) != tuple(shape):
            problems.append(f"{name} has shape {tuple(info.shape)}, expected {tuple(shape)}")
        elif info.dtype != want:
            problems.append(f"{name} has dtype {info.dtype}, expected {want}")
    shape_shard = (spec.ngram_rows_per_shard, spec.ngram_row_values)
    for s in range(spec.ngram_parts):
        info = shard_infos.get(s)
        if info is None:
            problems.append(f"missing table shard {s}")
        elif tuple(info.shape) != shape_shard or info.dtype != "BF16":
            problems.append(f"table shard {s} is {info.dtype} {tuple(info.shape)}, "
                            f"expected BF16 {shape_shard}")
    if problems:
        raise CheckpointMismatch(f"{len(problems)} problems; first five: " + "; ".join(problems[:5]))
    return OracleCheckpoint(
        root=_root_dir(ck), tensors={n: tensors[n] for n in expected},
        shards=tuple(shard_infos[s] for s in range(spec.ngram_parts)), excluded=excluded,
        index_sha256=ck.index_sha256)


def memmap(root, info, mode="r"):
    """The tensor of `info` as a memmap in its storage dtype (BF16 as uint16 bits)."""
    if info.dtype not in _NP_DTYPES:
        raise CheckpointMismatch(f"{info.name} has the unsupported dtype {info.dtype}")
    return np.memmap(Path(root) / info.file, dtype=_NP_DTYPES[info.dtype], mode=mode,
                     offset=info.offset, shape=tuple(info.shape))


def table_rows(shard_arrays, ids, spec) -> np.ndarray:
    """Rows `ids` of the PLE table from its shard arrays: shard `id // rows_per_shard`, row
    `id % rows_per_shard`. -> uint16[n, row_values]."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    if ids.size and (ids.min() < 0 or ids.max() >= spec.ngram_rows):
        raise ValueError(f"table row ids outside [0, {spec.ngram_rows})")
    per = spec.ngram_rows_per_shard
    out = np.empty((ids.size, spec.ngram_row_values), dtype=np.uint16)
    for i, rid in enumerate(ids.tolist()):
        out[i] = shard_arrays[rid // per][rid % per]
    return out


def layer_oracle_names(spec, layer) -> list:
    """The oracle names of one decoder layer, in `oracle_param_shapes` order (the table is not one)."""
    pre = f"model.layers.{layer}."
    return [n for n in qwen4_oracle_map.oracle_param_shapes(spec)
            if n.startswith(pre) and n != qwen4_oracle_map.table_oracle_name(spec)]


# --- sequences ------------------------------------------------------------------------------
def sequences_sha256(seqs) -> str:
    """sha256 of the newline-joined `"{id}:{ids_sha256(ids)}"` over `seqs` in order."""
    lines = [f"{sid}:{ppl_wikitext.ids_sha256([int(t) for t in ids])}" for sid, ids in seqs.items()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def write_sequences(path, kind, seqs, meta) -> str:
    """Write the sequences payload and return its sha256. `seqs` maps id -> token ids."""
    sha = sequences_sha256(seqs)
    payload = {"format": SEQUENCES_FORMAT, "kind": kind, "sha256": sha, "meta": meta,
               "sequences": [{"id": sid, "ids": [int(t) for t in ids]} for sid, ids in seqs.items()]}
    pack_qwen4.atomic_write_json(path, payload)
    return sha


def read_sequences(path, spec) -> dict:
    """Read and validate a sequences payload -> {format, kind, sha256, meta, sequences: {id: ids}}."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"sequences file {path} is unreadable: {e}") from e
    if not isinstance(payload, dict) or payload.get("format") != SEQUENCES_FORMAT:
        raise ValueError(f"sequences file is not {SEQUENCES_FORMAT}")
    seqs = {}
    for entry in payload.get("sequences") or []:
        sid, ids = entry.get("id"), entry.get("ids")
        if not isinstance(sid, str) or sid in seqs:
            raise ValueError(f"sequence id {sid!r} is not a unique string")
        if not isinstance(ids, list) or not all(type(t) is int and 0 <= t < spec.vocab_size for t in ids):
            raise ValueError(f"sequence {sid} holds ids outside [0, {spec.vocab_size})")
        if not 2 <= len(ids) <= spec.serving_window:
            raise ValueError(f"sequence {sid} has {len(ids)} ids, outside [2, {spec.serving_window}]")
        seqs[sid] = ids
    if not seqs:
        raise ValueError("sequences file holds no sequence")
    if sequences_sha256(seqs) != payload.get("sha256"):
        raise ValueError("sequences sha256 does not match its content")
    return {"format": payload["format"], "kind": payload.get("kind"), "sha256": payload["sha256"],
            "meta": payload.get("meta") or {}, "sequences": seqs}


# --- score ----------------------------------------------------------------------------------
def _score_dir(out_dir, seq_sha) -> Path:
    return Path(out_dir) / f"score-{seq_sha[:12]}"


def clean_stale(out_dir) -> int:
    """Remove the `.tmp-*` leftovers of an interrupted write; -> how many were removed."""
    out = Path(out_dir)
    n = 0
    if out.is_dir():
        for p in out.glob(".tmp-*"):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
            n += 1
    return n


def write_score(out_dir, seq_sha, rows, meta) -> Path:
    """Write `rows` (a list of (nll, argmax) per sequence) as `score-<sha[:12]>/`, through a
    `.tmp-score-<sha[:12]>/` directory renamed at the end, so a partial run leaves no `score-*`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    final = _score_dir(out, seq_sha)
    if final.exists():
        raise FileExistsError(f"{final.name} already exists")
    tmp = out / f".tmp-score-{seq_sha[:12]}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        arrays, lengths = {}, []
        for i, (nll, argmax) in enumerate(rows):
            nll = np.asarray(nll, dtype=np.float32)
            argmax = np.asarray(argmax, dtype=np.int32)
            if nll.ndim != 1 or nll.shape != argmax.shape:
                raise ValueError(f"row {i} has mismatched nll and argmax shapes")
            arrays[f"nll_{i:05d}"] = nll
            arrays[f"argmax_{i:05d}"] = argmax
            lengths.append(int(nll.shape[0]) + 1)
        np.savez(tmp / "rows.npz", **arrays)
        pack_qwen4.atomic_write_json(tmp / "score.json", {
            "format": SCORE_FORMAT, "sequences_sha256": seq_sha, "count": len(lengths),
            "lengths": lengths, "meta": meta})
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


def read_score(out_dir, payload) -> list:
    """The `(nll float32[T-1], argmax int32[T-1])` rows of the score written for `payload`,
    checking format, sha, count and every length."""
    final = _score_dir(out_dir, payload["sha256"])
    try:
        info = json.loads((final / "score.json").read_text())
        data = np.load(final / "rows.npz")
    except (OSError, ValueError) as e:
        raise ValueError(f"score {final.name} is unreadable: {e}") from e
    seqs = payload["sequences"]
    if info.get("format") != SCORE_FORMAT or info.get("sequences_sha256") != payload["sha256"]:
        raise ValueError("score format or sequences sha256 does not match the payload")
    lengths = [len(ids) for ids in seqs.values()]
    if info.get("count") != len(lengths) or info.get("lengths") != lengths:
        raise ValueError("score count or lengths do not match the payload")
    rows = []
    for i, n in enumerate(lengths):
        nll, argmax = data[f"nll_{i:05d}"], data[f"argmax_{i:05d}"]
        if nll.shape != (n - 1,) or argmax.shape != (n - 1,):
            raise ValueError(f"score row {i} has length {nll.shape}, expected ({n - 1},)")
        rows.append((nll, argmax))
    return rows


# --- generation -----------------------------------------------------------------------------
def _gen_dir(out_dir, seq_sha) -> Path:
    return Path(out_dir) / f"gen-{seq_sha[:12]}"


def _prompt_sha(ids) -> str:
    return ppl_wikitext.ids_sha256([int(t) for t in ids])


def write_generation(out_dir, seq_sha, seq, gen_ids, stopped_on) -> Path:
    """Write the greedy continuation of `seq = (id, prompt_ids)` as `gen-<sha[:12]>/<id>.json`."""
    sid, ids = seq
    d = _gen_dir(out_dir, seq_sha)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{sid}.json"
    pack_qwen4.atomic_write_json(path, {
        "format": GEN_FORMAT, "sequences_sha256": seq_sha, "id": sid,
        "prompt_sha256": _prompt_sha(ids), "gen_ids": [int(t) for t in gen_ids],
        "stopped_on": stopped_on})
    return path


def _read_generation(path, seq_sha, sid, ids):
    try:
        rec = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if (rec.get("format") != GEN_FORMAT or rec.get("sequences_sha256") != seq_sha
            or rec.get("id") != sid or rec.get("prompt_sha256") != _prompt_sha(ids)):
        return None
    return rec


def generation_done(out_dir, seq_sha, seq) -> bool:
    sid, ids = seq
    return _read_generation(_gen_dir(out_dir, seq_sha) / f"{sid}.json", seq_sha, sid, ids) is not None


def read_generations(out_dir, payload) -> dict:
    """{id: record} of every prompt of `payload`; refuses a missing or mismatched generation."""
    d = _gen_dir(out_dir, payload["sha256"])
    out = {}
    for sid, ids in payload["sequences"].items():
        rec = _read_generation(d / f"{sid}.json", payload["sha256"], sid, ids)
        if rec is None:
            raise ValueError(f"generation of {sid} is missing or does not match its prompt")
        out[sid] = rec
    return out


# --- plans ----------------------------------------------------------------------------------
def _tensor_bytes(info) -> int:
    return int(info.nbytes)


def score_plan(oc, spec, lengths) -> dict:
    """Host and device memory of the layer-streamed scorer over sequences of `lengths`.

    The device holds one layer (its tensors plus the largest one, the staging copy of the
    precedent), the in-flight hidden states, the masks, the eager attention scores and the
    activation allowance; the host holds the hidden state of every sequence between layers.
    The two are kept apart: `device_bytes` never counts the host store."""
    lengths = [int(n) for n in lengths]
    t_max, t_sum = max(lengths), sum(lengths)
    layer_bytes_max = 0
    for layer in range(spec.num_layers):
        sizes = [_tensor_bytes(oc.tensors[n]) for n in layer_oracle_names(spec, layer)]
        layer_bytes_max = max(layer_bytes_max, sum(sizes) + max(sizes))
    head_names = [n for n in oc.tensors
                  if n == "lm_head.weight" or n.startswith("model.hyper_connection_mixer.")]
    head_bytes = sum(_tensor_bytes(oc.tensors[n]) for n in head_names)
    in_flight = t_max * spec.hc_count * spec.hidden_size * 2
    mask = 2 * t_max * t_max * 4
    eager = spec.num_attention_heads * t_max * t_max * 4
    logits_chunk = LOGITS_CHUNK * spec.vocab_size * LOGITS_BYTES_PER_VALUE
    layer_phase = layer_bytes_max + 2 * in_flight + mask + eager + ACT_ALLOWANCE_BYTES
    head_phase = 2 * head_bytes + in_flight + logits_chunk
    device = max(layer_phase, head_phase) + SLACK_BYTES
    host = t_sum * spec.hc_count * spec.hidden_size * 2
    return {"layer_bytes_max": layer_bytes_max, "head_bytes": head_bytes,
            "in_flight_bytes": in_flight, "mask_bytes": mask, "eager_attention_bytes": eager,
            "act_bytes": ACT_ALLOWANCE_BYTES, "logits_chunk_bytes": logits_chunk,
            "layer_phase": layer_phase, "head_phase": head_phase, "device_bytes": device,
            "hidden_store_bytes": host, "host_bytes": host, "need_bytes": host + device}


def generate_plan(oc, spec) -> dict:
    """The generator maps the whole checkpoint read-only (reclaimable page cache) and keeps
    its anonymous memory at the runtime allowance."""
    mapped = sum(_tensor_bytes(i) for i in oc.tensors.values()) + sum(_tensor_bytes(i) for i in oc.shards)
    return {"mapped_bytes": mapped, "anonymous_budget_bytes": qwen4_runtime.RUNTIME_ALLOWANCE_BYTES}

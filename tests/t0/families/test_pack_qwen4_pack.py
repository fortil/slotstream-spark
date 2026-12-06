"""End-to-end pack tests (step 9): the synthetic `pack()` writes the three files of the
planned sizes and a `pack.json` but no manifest, copies the embedding byte for byte, checks
the residents layout before writing it, refuses low memory and a changed checkpoint byte
before creating anything, and leaves no final file when two shard rows are misplaced.
"""
import hashlib
import json
import os

import numpy as np
import pytest

from slotstream_spark.model.families.pack_qwen4 import (
    PackInputError, PackIntegrityError, PackRefused, pack, resident_entries, inventory,
    planned_sizes,
)
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

GIB = 1 << 30
EMBED = "model.language_model.embed_tokens.weight"


@pytest.fixture()
def env(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    out = tmp_path / "out"
    fx = write_synth_qwen4(ckpt_dir)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable:    {67_108_864} kB\n")
    sums = ckpt_dir / "SHA256SUMS"
    table = ckpt_dir / "tensors.csv"
    return {"fx": fx, "ckpt_dir": ckpt_dir, "out": out, "meminfo": meminfo,
            "sums": sums, "table": table}


def _pack(env, on_unit=None):
    return pack(env["ckpt_dir"], env["out"], NpQuantizer(), geom=env["fx"]["geometry"],
                sums_path=env["sums"], table_path=env["table"], meminfo_path=env["meminfo"],
                allow_buffered=True, on_unit=on_unit, sums_pin=env["fx"]["sums"],
                spec=env["fx"]["spec"])


def test_pack_writes_three_files_and_no_manifest(env):
    pj = _pack(env)
    out = env["out"]
    assert (out / "experts.bin").stat().st_size == 15_335_424
    assert (out / "ngram.bin").stat().st_size == 3_744
    assert (out / "residents.safetensors").stat().st_size == pj["sizes"]["residents.safetensors"]
    assert not (out / "manifest.json").exists()
    assert not (out / "experts.bin.tmp").exists()
    assert not (out / "ngram.bin.tmp").exists()
    assert not (out / "residents.safetensors.tmp").exists()
    assert not (out / "pack-progress.json").exists()
    experts = (out / "experts.bin").read_bytes()
    layer_bytes = len(experts) // 2
    for layer in range(2):
        assert pj["experts_layer_sha256"][layer] == hashlib.sha256(
            experts[layer * layer_bytes:(layer + 1) * layer_bytes]).hexdigest()
    ngram = (out / "ngram.bin").read_bytes()
    shard_bytes = len(ngram) // 12
    for s in range(12):
        assert pj["ngram_shard_sha256"][s] == hashlib.sha256(
            ngram[s * shard_bytes:(s + 1) * shard_bytes]).hexdigest()
    assert pj["anchors_checked"] == 24
    assert pj["inventory"] == {"affine": 3, "raw_bf16": 5, "buffers": 3, "ngram_shards": 12,
                               "expert_tensors": 4, "excluded": 2}
    assert pj["stage"] == "packed" and pj["layout_version"] == 1


def test_embedding_is_copied_byte_for_byte(env):
    _pack(env)
    fx = env["fx"]
    want = fx["tensors"][EMBED]
    ck = Checkpoint(env["out"] / "residents.safetensors", allow_buffered=True)
    try:
        got = np.frombuffer(ck.read_bytes(EMBED), dtype=np.uint16).reshape(want.shape)
        assert np.array_equal(got, want)
    finally:
        ck.close()
    pj = json.loads((env["out"] / "pack.json").read_text())
    assert pj["raw_sha256"][EMBED] == hashlib.sha256(
        np.ascontiguousarray(want).tobytes()).hexdigest()


def test_residents_layout_against_the_spec(env):
    fx = env["fx"]
    geom = fx["geometry"]
    inv = inventory(fx["table"], geom)
    sizes = planned_sizes(inv, fx["table"], geom)
    entries = resident_entries(inv, fx["table"], geom)
    keys = [(k, d, s) for _n, _p, k, d, s in entries]
    assert len(keys) == 17
    assert [d for _k, d, _s in keys[:3]] == ["I64", "I64", "I64"]      # buffers first
    lm = {k: (d, s) for k, d, s in keys}
    dt, sh = lm["lm_head.qwords"]
    assert dt == "I32" and sh == (64, 32)                              # (R, K // 4)
    assert lm["lm_head.qscales"] == ("BF16", (64, 2))                  # (R, K // 64)
    assert lm["lm_head.qbiases"] == ("BF16", (64, 2))
    assert sizes["resident_tensor_bytes"] == sum(
        {"I32": 4, "BF16": 2, "I64": 8}[d] * int(np.prod(s)) for _k, d, s in keys)


def test_low_memory_refuses_before_any_file(env):
    env["meminfo"].write_text("MemAvailable:    16777215 kB\n")        # 1 KiB under the fit
    with pytest.raises(PackRefused):
        _pack(env)
    assert not env["out"].exists()


def test_disk_shortage_refuses_before_the_output_dir(env, monkeypatch):
    # pack() checks the free space of the output filesystem before it creates anything
    class _Full:
        f_bavail = 0
        f_frsize = 4096

    monkeypatch.setattr(os, "statvfs", lambda _p: _Full())
    with pytest.raises(PackRefused):
        _pack(env)
    assert not env["out"].exists()


def test_sums_mismatch_refuses_before_writing(env):
    target = env["ckpt_dir"] / "model-00002-of-00003.safetensors"
    raw = bytearray(target.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    target.write_bytes(bytes(raw))
    with pytest.raises(PackInputError):
        _pack(env)
    assert not env["out"].exists()


def test_swapped_rows_leave_no_final_file(env):
    out = env["out"]

    def swap_after_shard11(stage, index, paths):
        if stage == "ngram" and index == 11:
            tmp = paths.tmp("ngram.bin")
            blob = bytearray(tmp.read_bytes())
            row = 104
            id6, id30 = 6 * row, 30 * row
            blob[id6:id6 + row], blob[id30:id30 + row] = \
                blob[id30:id30 + row], blob[id6:id6 + row]
            tmp.write_bytes(bytes(blob))

    with pytest.raises(PackIntegrityError):
        _pack(env, on_unit=swap_after_shard11)
    assert not (out / "experts.bin").exists()
    assert not (out / "ngram.bin").exists()
    assert not (out / "residents.safetensors").exists()
    assert not (out / "pack.json").exists()


def test_existing_artifact_refuses(env):
    _pack(env)
    with pytest.raises(PackInputError):
        _pack(env)

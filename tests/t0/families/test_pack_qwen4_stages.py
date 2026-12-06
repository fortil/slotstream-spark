"""Pack stage tests (step 8): expert records equal to a fresh quantization, gate and up not
swapped, cut and resume byte identity, a tampered layer redone, the anchors pass and catch
two swapped shard rows.

The n-gram stage runs first and the anchors are checked before the experts stage, so a
shard-order failure cannot cost the experts write.
"""
import numpy as np
import pytest

from slotstream_spark.model.families.pack_qwen4 import (
    ArtifactPaths, MemoryGuard, PackCut, PackIntegrityError, Progress, inventory,
    pack_experts, pack_ngram, planned_sizes, read_anchors, check_anchors,
)
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_artifact import decode_record
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4 import bf16_to_f32
from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

FREE_KB = 67_108_864          # 64 GiB of MemAvailable, well over floor plus budget


@pytest.fixture()
def env(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    out = tmp_path / "out"
    fx = write_synth_qwen4(ckpt_dir)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable:    {FREE_KB} kB\n")
    state = {"fx": fx, "ckpt_dir": ckpt_dir, "out": out, "meminfo": meminfo}

    def build():
        ck = Checkpoint(ckpt_dir, allow_buffered=True)
        geom = fx["geometry"]
        inv = inventory(fx["table"], geom)
        sizes = planned_sizes(inv, fx["table"], geom)
        out.mkdir(parents=True, exist_ok=True)     # pack() creates it before the stages
        paths = ArtifactPaths(out)
        progress = Progress(paths.progress, {"geometry": geom.digest(),
                                             "quantizer": NpQuantizer.identity})
        guard = MemoryGuard(meminfo)
        return ck, inv, sizes, geom, paths, progress, guard

    state["build"] = build
    return state


def _run_stages(ck, inv, sizes, geom, paths, progress, guard, on_unit=None):
    shard_hashes = pack_ngram(ck, inv, sizes, geom, NpQuantizer(), paths, progress, guard,
                              on_unit=on_unit)
    anchors = read_anchors(ck, inv, geom, NpQuantizer())
    checked = check_anchors(paths, anchors, sizes)
    layer_hashes = pack_experts(ck, inv, sizes, geom, NpQuantizer(), paths, progress, guard,
                                on_unit=on_unit)
    return shard_hashes, checked, layer_hashes


def _fixture_slices(fx, layer, expert):
    gate_up = fx["tensors"][f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"]
    down = fx["tensors"][f"model.language_model.layers.{layer}.mlp.experts.down_proj"]
    return {"gate": gate_up[expert, :512], "up": gate_up[expert, 512:], "down": down[expert]}


def test_experts_stage_matches_a_fresh_quantization(env):
    fx, build = env["fx"], env["build"]
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        _run_stages(ck, inv, sizes, geom, paths, progress, guard)
        tmp = paths.tmp("experts.bin")
        assert tmp.stat().st_size == 15_335_424
        record_bytes = sizes["record_bytes"]
        off = sizes["layer_bytes"] + 2 * record_bytes          # layer 1, expert 2
        rec = np.frombuffer(tmp.read_bytes()[off:off + record_bytes], np.uint8)
        got = decode_record(QWEN4, rec)
        for proj, w in _fixture_slices(fx, 1, 2).items():
            q, s, b = NpQuantizer()(w, 6, 64)
            gq, gs, gb = got[proj]
            assert np.array_equal(gq, q) and np.array_equal(gs, s) and np.array_equal(gb, b)
        gate_biases = bf16_to_f32(got["gate"][2])
        up_biases = bf16_to_f32(got["up"][2])
        assert (gate_biases < 0).all()                          # gate and up are not swapped
        assert (up_biases > 0).all()
    finally:
        ck.close()


def test_cut_then_resume_is_byte_identical(env):
    fx, build, out, meminfo = env["fx"], env["build"], env["out"], env["meminfo"]

    def cut_after_layer0(stage, index, paths):
        if stage == "experts" and index == 0:
            meminfo.write_text("MemAvailable:    1024 kB\n")   # the guard cuts the next unit

    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        with pytest.raises(PackCut):
            _run_stages(ck, inv, sizes, geom, paths, progress, guard, on_unit=cut_after_layer0)
        assert progress.done("experts") == {0: progress.done("experts")[0]}
        assert 1 not in progress.done("experts")
        cut_bytes = paths.tmp("experts.bin").read_bytes()
    finally:
        ck.close()

    meminfo.write_text(f"MemAvailable:    {FREE_KB} kB\n")
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        _run_stages(ck, inv, sizes, geom, paths, progress, guard)
        resumed = paths.tmp("experts.bin").read_bytes()

        # an uninterrupted run, byte for byte
        ck2 = Checkpoint(env["ckpt_dir"], allow_buffered=True)
        out2 = env["out"].with_name("out-ref")
        out2.mkdir()
        paths2 = ArtifactPaths(out2)
        progress2 = Progress(paths2.progress, {"geometry": geom.digest(),
                                               "quantizer": NpQuantizer.identity})
        guard2 = MemoryGuard(meminfo)
        _run_stages(ck2, inv, sizes, geom, paths2, progress2, guard2)
        reference = paths2.tmp("experts.bin").read_bytes()
        ck2.close()
        assert resumed == reference
        assert resumed[:len(cut_bytes) // 2] == cut_bytes[:len(cut_bytes) // 2]
    finally:
        ck.close()


def test_resume_redoes_a_tampered_layer(env):
    build, meminfo = env["build"], env["meminfo"]

    def cut_after_layer0(stage, index, paths):
        if stage == "experts" and index == 0:
            meminfo.write_text("MemAvailable:    1024 kB\n")

    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        with pytest.raises(PackCut):
            _run_stages(ck, inv, sizes, geom, paths, progress, guard, on_unit=cut_after_layer0)
        tmp = paths.tmp("experts.bin")
        blob = bytearray(tmp.read_bytes())
        blob[sizes["layer_bytes"] // 2] ^= 0xFF                 # one byte of layer 0
        tmp.write_bytes(bytes(blob))
    finally:
        ck.close()

    meminfo.write_text(f"MemAvailable:    {FREE_KB} kB\n")
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        _run_stages(ck, inv, sizes, geom, paths, progress, guard)
        ck2 = Checkpoint(env["ckpt_dir"], allow_buffered=True)
        out2 = env["out"].with_name("out-ref2")
        out2.mkdir()
        paths2 = ArtifactPaths(out2)
        progress2 = Progress(paths2.progress, {"geometry": geom.digest(),
                                               "quantizer": NpQuantizer.identity})
        _run_stages(ck2, inv, sizes, geom, paths2, progress2, MemoryGuard(meminfo))
        reference = paths2.tmp("experts.bin").read_bytes()
        ck2.close()
        assert paths.tmp("experts.bin").read_bytes() == reference
    finally:
        ck.close()


def test_ngram_stage_and_anchors(env):
    build = env["build"]
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        shard_hashes = pack_ngram(ck, inv, sizes, geom, NpQuantizer(), paths, progress, guard)
        assert paths.tmp("ngram.bin").stat().st_size == 3_744
        assert len(shard_hashes) == 12
        anchors = read_anchors(ck, inv, geom, NpQuantizer())
        assert check_anchors(paths, anchors, sizes) == 24
    finally:
        ck.close()


def test_swapped_rows_fail_the_anchor_check(env):
    build, out = env["build"], env["out"]
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        pack_ngram(ck, inv, sizes, geom, NpQuantizer(), paths, progress, guard)
        tmp = paths.tmp("ngram.bin")
        blob = bytearray(tmp.read_bytes())
        row_bytes = sizes["ngram_row_bytes"]
        id6, id30 = 6 * row_bytes, 30 * row_bytes               # row 0 of shards 2 and 10
        blob[id6:id6 + row_bytes], blob[id30:id30 + row_bytes] = \
            blob[id30:id30 + row_bytes], blob[id6:id6 + row_bytes]
        tmp.write_bytes(bytes(blob))
        anchors = read_anchors(ck, inv, geom, NpQuantizer())
        with pytest.raises(PackIntegrityError) as e:
            check_anchors(paths, anchors, sizes)
        assert "6" in str(e.value) and "30" in str(e.value)
    finally:
        ck.close()


def test_anchor_failure_leaves_no_expert_tmp(env):
    build, out = env["build"], env["out"]
    ck, inv, sizes, geom, paths, progress, guard = build()
    try:
        pack_ngram(ck, inv, sizes, geom, NpQuantizer(), paths, progress, guard)
        tmp = paths.tmp("ngram.bin")
        blob = bytearray(tmp.read_bytes())
        row_bytes = sizes["ngram_row_bytes"]
        id6, id30 = 6 * row_bytes, 30 * row_bytes
        blob[id6:id6 + row_bytes], blob[id30:id30 + row_bytes] = \
            blob[id30:id30 + row_bytes], blob[id6:id6 + row_bytes]
        tmp.write_bytes(bytes(blob))
        anchors = read_anchors(ck, inv, geom, NpQuantizer())
        with pytest.raises(PackIntegrityError):
            check_anchors(paths, anchors, sizes)
        assert not (out / "experts.bin.tmp").exists()
    finally:
        ck.close()

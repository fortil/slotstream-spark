"""qwen4-mixb-v1 contract tests: codecs, record layout, addressing, residents, manifest, fixtures.

Pure-python per the families convention: no torch, no GPU, no weights; numpy is allowed. The two
torch-gated cross-checks skip on the Mac and run wherever torch is installed.
"""
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families import ref_cpu
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4 import TINY_CHUNK_BYTES, bf16_bits, bf16_to_f32, quantize_groups_np
from synth_qwen4 import tiny_spec, write_tiny_artifact, write_tiny_checkpoint
from slotstream_spark.model.families.qwen4_artifact import (
    CHUNK_BYTES, EMBED_NAME, affine_base, check_manifest, check_residents_header,
    chunk_geometry, chunk_of, chunk_records,
    decode_ngram_rows, decode_record, encode_ngram_rows, encode_record, expert_source_names,
    ngram_fields, ngram_row_bytes_of, ngram_row_offset, ngram_shard_name, ngram_shard_of,
    ngram_total_bytes, num_records, manifest_template, pack_codes, record_id, record_offset,
    record_shapes,
    resident_counts, resident_data_bytes, resident_file_keys, resident_layout, split_gate_up,
    unpack_codes,
)

ROOT = Path(__file__).resolve().parents[3]
CSV = ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "tensors.csv"


def _csv_shapes():
    """{name: (dtype, shape, category)} of the vendored tensor table."""
    rows = {}
    with open(CSV) as f:
        next(f)
        for line in f:
            parts = line.rstrip("\n").split(",")
            rows[parts[0]] = (parts[2], parts[3], parts[9])
    return rows


def _rand_parts(rng, shapes, bits, gs):
    """Random parts at the given shapes: codes < 2**bits, uint16 scales and biases."""
    parts = {}
    for proj, (rows, k) in shapes.items():
        hi = min(2 ** bits, 2 ** 8)
        q = rng.integers(0, hi, size=(rows, k), dtype=np.uint8)
        groups = k // gs
        parts[proj] = (q, rng.integers(0, 2 ** 16, size=(rows, groups), dtype=np.uint16),
                       rng.integers(0, 2 ** 16, size=(rows, groups), dtype=np.uint16))
    return parts


# --- step 1: record contract ---------------------------------------------------
def test_record_pack_unpack_roundtrip():
    rng = np.random.default_rng(0)
    q = rng.integers(0, 64, size=(4, 256), dtype=np.uint8)
    for g in range(16):
        q[:, 16 * g + 5] = 63
        q[:, 16 * g + 10] = 16
    for bits in (6, 8):
        codes = q if bits == 6 else rng.integers(0, 256, size=(4, 256), dtype=np.uint8)
        words = pack_codes(codes, bits)
        assert words.dtype == np.int32 and words.shape == (4, 256 * bits // 32)
        assert np.array_equal(unpack_codes(words, bits), codes)
    with pytest.raises(ValueError):
        pack_codes(q, 4)
    with pytest.raises(ValueError):
        pack_codes(q.astype(np.int32), 6)
    with pytest.raises(ValueError):
        pack_codes(rng.integers(0, 64, size=(4, 250), dtype=np.uint8), 6)
    with pytest.raises(ValueError):
        pack_codes(np.full((4, 16), 64, dtype=np.uint8), 6)
    with pytest.raises(ValueError):
        unpack_codes(rng.integers(-2 ** 31, 2 ** 31, size=(4, 4), dtype=np.int32), 6)


def test_record_codec_matches_ref_cpu_decoders():
    rng = np.random.default_rng(1)
    q6 = rng.integers(0, 64, size=(4, 256), dtype=np.uint8)
    q6[:, np.arange(5, 256, 16)] = 63
    q6[:, np.arange(10, 256, 16)] = 16
    assert np.array_equal(ref_cpu.unpack_codes6(pack_codes(q6, 6)), q6)
    q8 = rng.integers(0, 256, size=(4, 256), dtype=np.uint8)
    assert np.array_equal(ref_cpu.unpack_codes8(pack_codes(q8, 8)), q8)


def test_record_pack6_literal_words():
    all63 = np.full((1, 16), 63, dtype=np.uint8)
    w = pack_codes(all63, 6).view(np.uint32).reshape(-1)
    assert w.tolist() == [0xFFFFFFFF] * 3
    c5 = np.zeros((1, 16), dtype=np.uint8)
    c5[0, 5] = 63
    assert pack_codes(c5, 6).view(np.uint32).reshape(-1).tolist() == [0xC0000000, 0x0000000F, 0x00000000]
    c10 = np.zeros((1, 16), dtype=np.uint8)
    c10[0, 10] = 63
    assert pack_codes(c10, 6).view(np.uint32).reshape(-1).tolist() == [0x00000000, 0xF0000000, 0x00000003]


def test_record_encode_decode_roundtrip():
    rng = np.random.default_rng(2)
    parts = _rand_parts(rng, record_shapes(QWEN4), QWEN4.experts_bits, QWEN4.group_size)
    rec = encode_record(QWEN4, parts)
    assert rec.dtype == np.uint8 and rec.shape == (QWEN4.expert_record.bytes_total,)
    back = decode_record(QWEN4, rec)
    for proj in ("gate", "up", "down"):
        q, s, b = back[proj]
        assert np.array_equal(q, parts[proj][0])
        assert np.array_equal(s, parts[proj][1])
        assert np.array_equal(b, parts[proj][2])
    back32 = decode_record(QWEN4, rec.view(np.int32))
    for proj in ("gate", "up", "down"):
        assert all(np.array_equal(a, b) for a, b in zip(back32[proj], parts[proj]))
    bad = dict(parts)
    bad["gate"] = (parts["gate"][0][:511], parts["gate"][1], parts["gate"][2])
    with pytest.raises(ValueError):
        encode_record(QWEN4, bad)


def test_record_scale_word_layout():
    rng = np.random.default_rng(4)
    parts = _rand_parts(rng, record_shapes(QWEN4), QWEN4.experts_bits, QWEN4.group_size)
    rec = encode_record(QWEN4, parts)
    gs = QWEN4.group_size
    for piece_name, off, ln in QWEN4.expert_record.pieces:
        proj = piece_name.split(".")[0]
        if not piece_name.endswith(".scales"):
            continue
        rows, k = record_shapes(QWEN4)[proj]
        groups = k // gs
        raw = rec[off:off + ln]
        assert raw.tobytes() == parts[proj][1].astype("<u2").tobytes()
        words = raw.view("<u4")
        s = parts[proj][1]
        for r in (0, 1, rows // 2, rows - 1):
            for j in range(groups // 2):
                want = int(s[r, 2 * j]) | int(s[r, 2 * j + 1]) << 16
                assert int(words[r * (groups // 2) + j]) == want, (proj, r, j)


def test_record_row_pair_defect_is_caught():
    rng = np.random.default_rng(5)
    parts = _rand_parts(rng, record_shapes(QWEN4), QWEN4.experts_bits, QWEN4.group_size)
    rec = encode_record(QWEN4, parts)
    rows, k = record_shapes(QWEN4)["gate"]
    groups = k // QWEN4.group_size
    s = parts["gate"][1].copy()
    off, ln = QWEN4.expert_record.piece("gate", "scales")
    defect = rec.copy()
    words = np.zeros(rows * groups // 2, dtype=np.uint32)
    for t in range(rows // 2):
        for g in range(groups):
            words[t * groups + g] = int(s[2 * t, g]) | int(s[2 * t + 1, g]) << 16
    defect[off:off + ln] = np.ascontiguousarray(words, dtype="<u4").view(np.uint8)
    q, got_s, got_b = decode_record(QWEN4, defect)["gate"]
    assert np.array_equal(q, parts["gate"][0])      # the codes still round-trip
    assert not np.array_equal(got_s, s)             # the scales do not
    assert np.array_equal(got_b, parts["gate"][2])


def test_record_dequant_record_codes():
    rng = np.random.default_rng(6)
    parts = _rand_parts(rng, record_shapes(QWEN4), QWEN4.experts_bits, QWEN4.group_size)
    rec = encode_record(QWEN4, parts)
    deq = ref_cpu.dequant_record(rec.view(np.int32), spec=QWEN4)
    for proj in ("gate", "up", "down"):
        assert np.array_equal(deq[proj][0], parts[proj][0])


def test_record_addressing_goldens():
    assert record_id(QWEN4, 39, 255) == 10_239
    assert record_offset(QWEN4, 10_239) == 26_169_901_056
    assert record_offset(QWEN4, 10_239) + QWEN4.expert_record.bytes_total == 26_172_456_960
    assert chunk_geometry(QWEN4) == {"records": 10_240, "records_per_chunk": 420,
                                     "chunks": 25, "last_chunk_records": 160}
    assert chunk_of(QWEN4, 419) == (0, 419)
    assert chunk_of(QWEN4, 420) == (1, 0)
    assert chunk_of(QWEN4, 10_239) == (24, 159)
    assert chunk_records(QWEN4, 24) == range(10_080, 10_240)
    assert chunk_records(QWEN4, 0).stop - chunk_records(QWEN4, 0).start == 420
    chunk0_bytes = 420 * QWEN4.expert_record.bytes_total
    assert chunk0_bytes == 1_073_479_680 and chunk0_bytes % 4096 == 0
    with pytest.raises(ValueError):
        record_id(QWEN4, 40, 0)
    with pytest.raises(ValueError):
        record_id(QWEN4, 0, 256)
    with pytest.raises(ValueError):
        record_offset(QWEN4, 10_240)
    with pytest.raises(ValueError):
        chunk_geometry(QWEN4, 2_555_903)
    with pytest.raises(ValueError):
        chunk_records(QWEN4, 25)


def test_record_expert_source_names_in_checkpoint():
    shapes = _csv_shapes()
    for layer in range(QWEN4.num_layers):
        gate_up, down = expert_source_names(QWEN4, layer)
        assert shapes[gate_up][1] == "256x1024x2048"
        assert shapes[down][1] == "256x2048x512"
    w = np.arange(1024 * 2048, dtype=np.float32).reshape(1024, 2048)
    gate, up = split_gate_up(QWEN4, w)
    assert np.array_equal(gate, w[:512]) and np.array_equal(up, w[512:1024])
    with pytest.raises(ValueError):
        split_gate_up(QWEN4, np.zeros((1024, 2047), dtype=np.float32))


def test_record_import_without_torch():
    code = ("import sys; sys.modules['torch'] = None; "
            "import slotstream_spark.model.families.qwen4_artifact")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_record_chunk_bytes_matches_spec():
    assert CHUNK_BYTES == qwen4._CHUNK_BYTES


def test_record_pack_matches_affine_ref():
    torch = pytest.importorskip("torch")
    from slotstream_spark.kernels import affine_ref
    rng = np.random.default_rng(3)
    q = rng.integers(0, 64, size=(4, 256), dtype=np.uint8)
    q[:, np.arange(5, 256, 16)] = 63
    q[:, np.arange(10, 256, 16)] = 16
    assert np.array_equal(pack_codes(q, 6), affine_ref.pack6(torch.from_numpy(q)).numpy())


# --- step 2: n-gram row contract ------------------------------------------------
def test_ngram_row_fields():
    assert ngram_fields(QWEN4) == {"weight": (0, 96), "scales": (96, 100), "biases": (100, 104)}
    assert ngram_row_bytes_of(QWEN4) == 104
    wide = dataclasses.replace(QWEN4, ngram_bits=8)
    assert ngram_fields(wide) == {"weight": (0, 128), "scales": (128, 132), "biases": (132, 136)}
    assert ngram_total_bytes(QWEN4) == QWEN4.ngram_rows * 104


def test_ngram_encode_decode_rows():
    rng = np.random.default_rng(7)
    q = rng.integers(0, 64, size=(5, QWEN4.ngram_row_values), dtype=np.uint8)
    g = QWEN4.ngram_row_values // QWEN4.group_size
    s = rng.integers(0, 2 ** 16, size=(5, g), dtype=np.uint16)
    b = rng.integers(0, 2 ** 16, size=(5, g), dtype=np.uint16)
    rows = encode_ngram_rows(QWEN4, q, s, b)
    assert rows.dtype == np.uint8 and rows.shape == (5, 104)
    back = decode_ngram_rows(QWEN4, rows)
    assert np.array_equal(back[0], q) and np.array_equal(back[1], s) and np.array_equal(back[2], b)
    fields = ngram_fields(QWEN4)
    assert np.array_equal(rows[:, fields["weight"][0]:fields["weight"][1]],
                          pack_codes(q, 6).view("<u4").view(np.uint8))


def test_ngram_shard_goldens():
    assert ngram_shard_of(QWEN4, 1_250_024) == (0, 1_250_024)
    assert ngram_shard_of(QWEN4, 1_250_025) == (0, 1_250_025)
    assert ngram_shard_of(QWEN4, 1_250_027) == (0, 1_250_027)
    assert ngram_shard_of(QWEN4, 1_250_028) == (1, 0)
    assert ngram_shard_of(QWEN4, 160_003_583) == (127, 1_250_027)
    with pytest.raises(ValueError):
        ngram_shard_of(QWEN4, -1)
    with pytest.raises(ValueError):
        ngram_shard_of(QWEN4, 160_003_584)
    assert ngram_row_offset(QWEN4, 160_003_583) + 104 == ngram_total_bytes(QWEN4) == 16_640_372_736
    assert ngram_row_offset(QWEN4, QWEN4.ngram_rows_per_shard) == 130_002_912


def test_ngram_shard_names_in_checkpoint():
    shapes = _csv_shapes()
    for s in range(QWEN4.ngram_parts):
        name = ngram_shard_name(QWEN4, s)
        assert shapes[name][1] == "1250028x128" and shapes[name][2] == "ngram_table"
    with pytest.raises(ValueError):
        ngram_shard_name(QWEN4, QWEN4.ngram_parts)


# --- step 3: resident set --------------------------------------------------------
def test_residents_layout_matches_checkpoint_table():
    csv = _csv_shapes()
    layout = resident_layout(QWEN4)
    keep = ("affine", "raw_bf16", "ngram_buffers")
    want = {n for n in csv if qwen4.storage_class(n) in keep}
    assert len(want) == 894
    assert set(layout) == want
    for name, (kind, shape) in layout.items():
        dtype, sh, _ = csv[name]
        assert "x".join(str(x) for x in shape) == sh, name
        assert kind == qwen4.storage_class(name), name
        assert (dtype == "BF16") == (kind != "ngram_buffers"), name


def test_residents_counts_and_bytes():
    assert resident_counts(QWEN4) == {"affine": 415, "raw_bf16": 476, "ngram_buffers": 3,
                                      "keys": 1_724}
    assert resident_data_bytes(QWEN4) == qwen4.resident_bytes() + 280 == 3_518_491_160


def test_residents_literal_keys():
    keys = resident_file_keys(QWEN4)
    assert keys["lm_head.qwords"] == ("I32", (248_320, 512))
    assert keys["lm_head.qscales"] == ("BF16", (248_320, 32))
    assert keys[EMBED_NAME] == ("BF16", (248_320, 2048))
    assert keys["model.language_model.layers.0.linear_attn.conv1d.weight"] == ("BF16", (8192, 1, 4))
    assert keys["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] == \
        ("I64", (3,))
    assert not any(k.startswith("model.language_model.embed_tokens.q") for k in keys)
    with pytest.raises(ValueError):
        affine_base("model.language_model.layers.0.linear_attn.A_log")


def test_residents_header_check():
    keys = resident_file_keys(QWEN4)
    check_residents_header(dict(keys), QWEN4)
    header = dict(keys)
    dropped = "model.language_model.layers.0.linear_attn.in_proj_qkv"
    del header[dropped + ".qwords"]
    with pytest.raises(ValueError) as e:
        check_residents_header(header, QWEN4)
    assert dropped in str(e.value)
    header = dict(keys)
    del header[EMBED_NAME]
    header["model.language_model.embed_tokens.qwords"] = ("BF16", (248_320, 2048))
    with pytest.raises(ValueError):
        check_residents_header(header, QWEN4)
    header = dict(keys)
    header["lm_head.qscales"] = ("BF16", (248_320, 31))
    with pytest.raises(ValueError):
        check_residents_header(header, QWEN4)
    header = dict(keys)
    header["model.layers.3.moe.router_bias"] = ("BF16", (256,))
    with pytest.raises(ValueError):
        check_residents_header(header, QWEN4)
    header = dict(keys)
    header["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = ("F32", (3,))
    with pytest.raises(ValueError):
        check_residents_header(header, QWEN4)


# --- step 4: manifest contract ---------------------------------------------------
def _valid_manifest():
    m = manifest_template(QWEN4)
    m["source_index_sha256"] = "a" * 64
    m["verify_failures"] = 0
    m["experts"]["layer_sha256"] = ["b" * 64] * len(QWEN4.pool_layer_map)
    m["residents"]["sha256"] = "c" * 64
    m["ngram"]["shard_sha256"] = ["d" * 64] * QWEN4.ngram_parts
    return m


def test_manifest_template_numbers():
    t = manifest_template(QWEN4)
    assert t["format"] == "qwen4-mixb-v1"
    e = t["experts"]
    assert e["record_bytes"] == 2_555_904 and e["records"] == 10_240
    assert e["records_per_chunk"] == 420 and e["chunks"] == 25
    assert e["total_bytes"] == 26_172_456_960
    assert e["record_layout"][3] == {"piece": "up.weight", "offset": 851_968, "bytes": 786_432}
    r = t["residents"]
    assert (r["affine"], r["raw_bf16"], r["ngram_buffers"]) == (415, 476, 3)
    assert r["keys"] == 1_724 and r["data_bytes"] == 3_518_491_160
    n = t["ngram"]
    assert n["row_bytes"] == 104 and n["rows"] == 160_003_584
    assert n["rows_per_shard"] == 1_250_028 and n["shards"] == 128
    assert n["total_bytes"] == 16_640_372_736
    assert e["total_bytes"] + r["data_bytes"] + n["total_bytes"] == 46_331_320_856
    assert json.loads(json.dumps(t)) == t


def test_manifest_check_accepts_one_spelling():
    check_manifest(_valid_manifest(), QWEN4)
    m = _valid_manifest()
    m["info"] = {"tool": "x"}
    check_manifest(m, QWEN4)


def test_manifest_check_refuses_mutations():
    def refuse(mutate):
        m = _valid_manifest()
        mutate(m)
        with pytest.raises(ValueError):
            check_manifest(m, QWEN4)

    def in_words(m):
        m["experts"]["record_layout"] = [
            {"piece": name, "offset": off // 4, "words": ln // 4}
            for name, off, ln in QWEN4.expert_record.pieces]

    def drop_total(m):
        del m["ngram"]["total_bytes"]

    refuse(lambda m: m.__setitem__("format", "step37-mixb-v1"))
    refuse(lambda m: m.__setitem__("verify_failures", 1))
    refuse(lambda m: m.__setitem__("verify_failures", False))
    refuse(lambda m: m.__setitem__("family", "step37"))
    refuse(lambda m: m.__setitem__("checkpoint_revision", "0" * 64))
    refuse(lambda m: m.__setitem__("rmsnorm_convention", "preadded"))
    refuse(lambda m: m.__setitem__("norm_weight_folded", True))
    refuse(lambda m: m["experts"]["record_layout"][1].__setitem__(
        "offset", m["experts"]["record_layout"][1]["offset"] + 4096))
    refuse(in_words)
    refuse(lambda m: m["experts"].__setitem__("records_per_chunk", 606))
    refuse(lambda m: m["experts"].__setitem__("records_per_chunk", 420.0))
    refuse(lambda m: m["experts"].__setitem__("chunks", 24))
    refuse(lambda m: m["ngram"].__setitem__("rows_per_shard", 1_250_025))
    refuse(lambda m: m["ngram"].__setitem__("row_bytes", 100))
    refuse(lambda m: m["ngram"].__setitem__("fields", [[0, 96], [96, 98], [100, 104]]))
    refuse(lambda m: m["residents"].__setitem__("raw_bf16", 475))
    refuse(lambda m: m["experts"].__setitem__("layer_sha256", ["b" * 64] * 39))
    refuse(lambda m: m["ngram"]["shard_sha256"].__setitem__(0, "XYZ"))
    refuse(lambda m: m["experts"].__setitem__("padding", 0))
    refuse(drop_total)


# --- step 5: synthetic fixtures ---------------------------------------------------
def test_fixture_tiny_artifact_satisfies_the_contract(tmp_path):
    tiny = tiny_spec()
    ckpt = write_tiny_checkpoint(tmp_path / "ckpt", tiny, seed=0)
    art = write_tiny_artifact(tmp_path / "art", tiny, ckpt)
    art_dir = tmp_path / "art"
    assert (art_dir / "experts.bin").stat().st_size == 15_335_424
    assert (art_dir / "ngram.bin").stat().st_size == 66_560
    assert (art_dir / "experts.bin").stat().st_size == art["manifest"]["experts"]["total_bytes"]
    assert (art_dir / "ngram.bin").stat().st_size == art["manifest"]["ngram"]["total_bytes"]
    check_manifest(art["manifest"], tiny, TINY_CHUNK_BYTES)
    with Checkpoint(art_dir / "residents.safetensors", allow_buffered=True) as res:
        header = {name: (info.dtype, tuple(info.shape)) for name, info in res.tensors().items()}
        check_residents_header(header, tiny)
        assert len(header) == 110
    with Checkpoint(tmp_path / "ckpt", allow_buffered=True) as src:
        assert len(src.tensors()) == 5


def test_fixture_numpy_quantizer_matches_the_canonical_one():
    torch = pytest.importorskip("torch")
    from slotstream_spark.model.families.quantize import quantize_affine_groups
    rng = np.random.default_rng(11)
    w = bf16_to_f32(bf16_bits(rng.standard_normal((8, 128)) * 0.1))
    w[3] = 0.25  # the constant group: the zero-scale path
    q, s, b = quantize_groups_np(w, 8, 64)
    tq, tsc, tbi = quantize_affine_groups(torch.from_numpy(w), 8, 64)
    assert np.array_equal(q, tq.numpy())
    assert np.array_equal(s, tsc.contiguous().view(torch.int16).numpy().view(np.uint16))
    assert np.array_equal(b, tbi.contiguous().view(torch.int16).numpy().view(np.uint16))

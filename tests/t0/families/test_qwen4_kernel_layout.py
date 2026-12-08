"""Layout, byte-contract and inventory tests of the Qwen4 kernels (numpy only).

The geometry comes from the spec objects, the byte rules from the twins
(`qwen4_twin`) cross-checked against the point-1 codecs (`qwen4_artifact`),
and the inventory from `resident_layout` against the checkpoint metadata.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.kernels import layout
from slotstream_spark.kernels import qwen4_twin as twin
from slotstream_spark.kernels import qwen4_twin_ops  # noqa: F401  (importable with torch blocked)
from slotstream_spark.model import mlx_ckpt
from slotstream_spark.model.families import QWEN4, STEP37
from slotstream_spark.model.families import qwen4_artifact

ROOT = Path(__file__).resolve().parents[3]

# The 9 affine (n, k) classes of the inventory (plan, kernel table row 1) and the
# 5 raw bf16 GEMV classes.
AFFINE_CLASSES = {(256, 8192), (8192, 256), (8192, 2048), (4096, 2048), (2048, 4096),
                  (512, 2048), (2048, 2048), (2048, 512), (248320, 2048)}
BF16_CLASSES = {(640, 2048), (32, 2048), (256, 2048), (1, 2048), (4, 8192)}
BF16_SUFFIXES = ("index_qk_proj.weight", "in_proj_a.weight", "in_proj_b.weight",
                 "mlp.gate.weight", "shared_expert_gate.weight", "block_inject_weight.weight")


# --- (a) Step offsets pinned to their literals --------------------------------
def test_spec_offsets_step37_literals():
    o = layout.spec_offsets(STEP37)
    assert o["record_words"] == 3_194_880
    assert o["up_words"] == 1_064_960
    assert o["down_words"] == 2_129_920
    assert o["sc"] == {"gate": 983_040, "up": 2_048_000, "down": 3_112_960}
    assert o["bi"] == {"gate": 1_024_000, "up": 2_088_960, "down": 3_153_920}
    assert o["ng"] == {"gate": 64, "up": 64, "down": 20}
    assert o["words_row"] == 768
    assert o["words_row_down"] == 240
    assert o["rows_gate_up"] == 1280
    assert o["rows_down"] == 4096


# --- (b) Qwen4 offsets agree with the record layout and the manifest ----------
def test_spec_offsets_qwen4_literals():
    o = layout.spec_offsets(QWEN4)
    assert o["record_words"] == 638_976
    assert o["up_words"] == 212_992
    assert o["down_words"] == 425_984
    assert o["sc"] == {"gate": 196_608, "up": 409_600, "down": 622_592}
    assert o["bi"] == {"gate": 204_800, "up": 417_792, "down": 630_784}
    assert o["ng"] == {"gate": 32, "up": 32, "down": 8}
    assert o["words_row"] == 384
    assert o["words_row_down"] == 96
    assert o["rows_gate_up"] == 512
    assert o["rows_down"] == 2048
    piece = QWEN4.expert_record.piece
    for name, word in (("up.weight", o["up_words"]), ("down.weight", o["down_words"]),
                       ("gate.scales", o["sc"]["gate"]), ("up.scales", o["sc"]["up"]),
                       ("down.scales", o["sc"]["down"]), ("gate.biases", o["bi"]["gate"]),
                       ("up.biases", o["bi"]["up"]), ("down.biases", o["bi"]["down"])):
        proj, kind = name.split(".")
        assert word * 4 == piece(proj, kind)[0]
    manifest = qwen4_artifact.manifest_template(QWEN4)
    layout_by_piece = {e["piece"]: (e["offset"], e["bytes"]) for e in manifest["experts"]["record_layout"]}
    for proj in ("gate", "up", "down"):
        for kind in ("weight", "scales", "biases"):
            off, ln = piece(proj, kind)
            assert layout_by_piece[f"{proj}.{kind}"] == (off, ln)


# --- (c) the record contract through both codecs ------------------------------
def _crossing_parts(rng):
    parts = {}
    for proj, (rows, k) in qwen4_artifact.record_shapes(QWEN4).items():
        q = rng.integers(0, 64, size=(rows, k), dtype=np.uint8)
        for gg in range(k // 16):
            q[:, 16 * gg + 5] = 0
            q[:, 16 * gg + 10] = 63
        scales = rng.integers(0, 65536, size=(rows, k // 64), dtype=np.uint16)
        biases = rng.integers(0, 65536, size=(rows, k // 64), dtype=np.uint16)
        scales[:, :4] = [0x0000, 0x8000, 0x7F80, 0x0001]
        biases[:, :4] = [0x0001, 0x7F80, 0x8000, 0x0000]
        parts[proj] = (q, scales, biases)
    return parts


def test_record_contract_twins_match_codecs():
    rng = np.random.default_rng(7)
    parts = _crossing_parts(rng)
    rec = qwen4_artifact.encode_record(QWEN4, parts)
    words = rec.view("<i4")
    assert words.shape == (QWEN4.expert_record.bytes_total // 4,)
    for proj in ("gate", "up", "down"):
        codes, scales, biases = twin.record_part(words, proj, QWEN4)
        assert np.array_equal(codes, parts[proj][0])
        assert np.array_equal(scales, parts[proj][1])
        assert np.array_equal(biases, parts[proj][2])


def test_record_contract_scalar_stream_unpack():
    rng = np.random.default_rng(8)
    parts = _crossing_parts(rng)
    rec = qwen4_artifact.encode_record(QWEN4, parts)
    o = layout.spec_offsets(QWEN4)
    word_bytes = rec.view("<i4").tobytes()
    for proj in ("gate", "up", "down"):
        codes, _, _ = twin.record_part(rec.view("<i4"), proj, QWEN4)
        rows, k = codes.shape
        words_row = o["words_row"] if proj in ("gate", "up") else o["words_row_down"]
        proj_off = {"gate": 0, "up": o["up_words"], "down": o["down_words"]}[proj]
        for row in (0, rows - 1):
            start = (proj_off + row * words_row) * 4
            stream = int.from_bytes(word_bytes[start:start + words_row * 4], "little")
            scalar = np.array([(stream >> (6 * i)) & 63 for i in range(k)], dtype=np.uint8)
            assert np.array_equal(scalar, codes[row]), f"{proj} row {row}"


# --- (d) the scales piece halves ----------------------------------------------
def test_scales_piece_half_order():
    rng = np.random.default_rng(9)
    parts = _crossing_parts(rng)
    rec = qwen4_artifact.encode_record(QWEN4, parts)
    import struct
    off, ln = QWEN4.expert_record.piece("gate", "scales")
    for w in range(3):
        lo, hi = struct.unpack("<2H", rec[off + 4 * w:off + 4 * w + 4])
        assert lo == parts["gate"][1].reshape(-1)[2 * w]
        assert hi == parts["gate"][1].reshape(-1)[2 * w + 1]


# --- (e) the bitcast over all 65,536 patterns ----------------------------------
def test_bf16_bitcast_all_patterns():
    all_patterns = np.arange(65_536, dtype=np.uint16)
    ours = twin.bf16_to_f32(all_patterns)
    theirs = mlx_ckpt.bf16_to_f32(all_patterns)
    assert np.array_equal(ours.view(np.uint32), theirs.view(np.uint32))


# --- (f) the 8-bit residents ----------------------------------------------------
def _affine_classes():
    classes = {}
    for name, (kind, shape) in qwen4_artifact.resident_layout(QWEN4).items():
        if kind == "affine":
            classes.setdefault(tuple(shape), []).append(name)
    return classes


def test_affine_inventory_classes():
    classes = _affine_classes()
    total = sum(len(v) for v in classes.values())
    assert set(classes) == AFFINE_CLASSES
    assert total == 415


def test_resident_file_keys_shapes():
    keys = qwen4_artifact.resident_file_keys(QWEN4)
    for shape, names in _affine_classes().items():
        n, k = shape
        base = qwen4_artifact.affine_base(names[0])
        assert keys[f"{base}.qwords"] == ("I32", (n, k // 4))
        assert keys[f"{base}.qscales"] == ("BF16", (n, k // 64))
        assert keys[f"{base}.qbiases"] == ("BF16", (n, k // 64))


def test_resident_codes8_roundtrip():
    rng = np.random.default_rng(10)
    for shape in sorted(AFFINE_CLASSES):
        n, k = shape
        q = rng.integers(0, 256, size=(8, k), dtype=np.uint8)
        words = qwen4_artifact.pack_codes(q, 8)
        assert words.shape == (8, k // 4)
        assert np.array_equal(twin.resident_codes8(words), q)


# --- (g) the n-gram row contract ------------------------------------------------
def test_ngram_row_contract():
    rng = np.random.default_rng(11)
    n, values = 64, QWEN4.ngram_row_values
    q = rng.integers(0, 64, size=(n, values), dtype=np.uint8)
    for gg in range(values // 16):
        q[:, 16 * gg + 5] = 0
        q[:, 16 * gg + 10] = 63
    scales = rng.integers(0, 65536, size=(n, values // 64), dtype=np.uint16)
    biases = rng.integers(0, 65536, size=(n, values // 64), dtype=np.uint16)
    rows = qwen4_artifact.encode_ngram_rows(QWEN4, q, scales, biases)
    assert rows.shape == (n, 104)
    words = np.ascontiguousarray(rows).view("<i4")
    assert words.shape == (n, 26)
    ref = qwen4_artifact.decode_ngram_rows(QWEN4, rows)
    got = twin.ngram_row_parts(words, np.arange(n), QWEN4)
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)
    w = layout.ngram_row_words(QWEN4)
    fields = qwen4_artifact.ngram_fields(QWEN4)
    assert (0, w["code_words"] * 4) == fields["weight"]
    assert (w["scale_word0"] * 4, w["bias_word0"] * 4) == fields["scales"]
    assert (w["bias_word0"] * 4, w["row_words"] * 4) == fields["biases"]
    assert w == {"values": 128, "groups": 2, "code_words": 24, "scale_word0": 24,
                 "bias_word0": 25, "row_words": 26}


# --- (h) int64 row addressing -----------------------------------------------------
def test_ngram_word_offset_int64():
    assert layout.ngram_word_offset(QWEN4, 0) == 0
    assert layout.ngram_word_offset(QWEN4, 82_595_525) == 2_147_483_650
    assert layout.ngram_word_offset(QWEN4, 160_003_583) == 4_160_093_158
    assert layout.ngram_word_offset(QWEN4, 160_003_583) > 2 ** 31
    with pytest.raises(ValueError):
        layout.ngram_word_offset(QWEN4, -1)
    with pytest.raises(ValueError):
        layout.ngram_word_offset(QWEN4, 160_003_584)


# --- (i) the BLOCK_M rule and the Q7 variants --------------------------------------
def test_qsa_block_m_rule():
    assert layout.qsa_block_m(8) == 8
    assert layout.qsa_block_m(8, 16) == 16
    assert layout.qsa_block_m(12) == 16
    for bad in ((8, 4), (8, 12), (8, 128)):
        with pytest.raises(ValueError):
            layout.qsa_block_m(*bad)


def test_q7_variants_qwen4():
    assert layout.q7_variants(QWEN4) == (8, 16)


# --- (j) the inventory against the checkpoint metadata ------------------------------
def _csv_shapes():
    shapes = {}
    with open(ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "tensors.csv", newline="") as f:
        for row in csv.DictReader(f):
            shapes[row["name"]] = row["shape"]
    return shapes


def test_bf16_gemv_inventory_classes():
    layout_all = qwen4_artifact.resident_layout(QWEN4)
    picked = {n: s for n, (kind, s) in layout_all.items()
              if kind == "raw_bf16" and len(s) == 2
              and any(n.endswith(x) for x in BF16_SUFFIXES)}
    classes = {}
    for name, shape in picked.items():
        classes.setdefault(tuple(shape), []).append(name)
    assert set(classes) == BF16_CLASSES
    assert len(picked) == 230


def test_inventory_shapes_match_tensors_csv():
    shapes = _csv_shapes()
    checked = 0
    for name, (kind, shape) in qwen4_artifact.resident_layout(QWEN4).items():
        layer = None
        for l in (0, 1, 3):
            if name.startswith(f"model.language_model.layers.{l}."):
                layer = l
        if layer is None and name != "lm_head.weight":
            continue
        if kind == "ngram_buffers":
            continue
        assert kind in ("affine", "raw_bf16"), name
        if len(shape) != 2:
            continue
        rows, k = shape
        assert shapes[name] == f"{rows}x{k}", name
        checked += 1
    assert checked > 0


def test_config_gqa_group():
    cfg = json.loads((ROOT / "third_party" / "qwen4-35b-a3b-metadata" / "config.json").read_text())["text_config"]
    assert cfg["num_attention_heads"] // cfg["num_key_value_heads"] == 8


# --- (k) the three modules import with torch blocked ---------------------------------
def test_imports_with_torch_blocked():
    code = ("import sys; sys.modules['torch']=None; "
            "from slotstream_spark.kernels import layout, qwen4_twin, qwen4_twin_ops")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

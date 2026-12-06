"""Point-1 contract pinned for the packer of point 2 (plan-qwen4-punto2-packer, step 1).

Six tests against the real `slotstream_spark.model.families.qwen4_artifact`, the module this
plan's packer consumes as C1 to C9. They pin the import seam (no torch), the format name and
row fields, the 1,724 resident file keys over the vendored table, the decoder shapes and the
known-byte reads at the two scale positions and the element-5 word crossing, and the fail-closed
manifest validator. Pure-python: no torch, no GPU, no weights.
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.qwen4_artifact import (
    FORMAT, check_manifest, check_residents_header, decode_ngram_rows, decode_record,
    manifest_template, ngram_fields, resident_file_keys,
)

ROOT = Path(__file__).resolve().parents[3]
META = ROOT / "third_party" / "qwen4-35b-a3b-metadata"
ROW_BYTES = 104
_RECORD_BYTES = 2_555_904


def _vendored_resident_names():
    """Checkpoint names of the vendored table that the spec keeps as residents."""
    names = []
    with open(META / "tensors.csv") as f:
        for row in csv.DictReader(f):
            if qwen4.storage_class(row["name"]) in ("affine", "raw_bf16", "ngram_buffers"):
                names.append(row["name"])
    return names


def test_format_module_imports_without_torch():
    r = subprocess.run([sys.executable, "-c",
                        "import sys, slotstream_spark.model.families.qwen4_artifact; "
                        "assert 'torch' not in sys.modules"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_format_name_and_row_fields():
    assert isinstance(FORMAT, str) and FORMAT
    fields = ngram_fields(QWEN4)
    assert set(fields) == {"weight", "scales", "biases"}
    ranges = sorted(fields.values())
    assert ranges[0] == (0, 96) and ranges[1] == (96, 100) and ranges[2] == (100, 104)
    assert [e - s for s, e in ranges] == [96, 4, 4]
    covered = []
    for s, e in ranges:
        covered.extend(range(s, e))
    assert sorted(covered) == list(range(104))
    assert qwen4.ngram_row_bytes(QWEN4.ngram_bits, QWEN4.group_size) == ROW_BYTES


def test_resident_keys_cover_the_vendored_table():
    keys = resident_file_keys(QWEN4)
    assert len(keys) == len(set(keys)) == 1_724
    names = _vendored_resident_names()
    for name in names:
        kind = qwen4.storage_class(name)
        if kind == "affine":
            base = name[: -len(".weight")]
            parts = {f"{base}.qwords", f"{base}.qscales", f"{base}.qbiases"}
            assert parts <= set(keys), name
            assert keys[f"{base}.qwords"][0] == "I32"
            assert keys[f"{base}.qscales"][0] == "BF16"
            assert keys[f"{base}.qbiases"][0] == "BF16"
        else:
            assert name in keys, name
    header = {k: (dt, shape) for k, (dt, shape) in keys.items()}
    check_residents_header(header, QWEN4)
    dropped = dict(header)
    dropped.pop(next(iter(dropped)))
    with pytest.raises(ValueError):
        check_residents_header(dropped, QWEN4)
    changed = dict(header)
    first = next(iter(changed))
    changed[first] = (changed[first][0], tuple(changed[first][1]))
    changed[first] = (changed[first][0], changed[first][1][:-1] + (changed[first][1][-1] + 1,))
    with pytest.raises(ValueError):
        check_residents_header(changed, QWEN4)


def test_decoders_shapes_of_a_zero_record():
    parts = decode_record(QWEN4, np.zeros(_RECORD_BYTES, np.uint8))
    want = {"gate": ((512, 2048), (512, 32), (512, 32)),
            "up": ((512, 2048), (512, 32), (512, 32)),
            "down": ((2048, 512), (2048, 8), (2048, 8))}
    assert set(parts) == {"gate", "up", "down"}
    for proj, (q, s, b) in parts.items():
        assert q.shape == want[proj][0] and q.dtype == np.uint8
        assert s.shape == want[proj][1] and s.dtype == np.uint16
        assert b.shape == want[proj][2] and b.dtype == np.uint16
        assert not q.any() and not s.any() and not b.any()
    q, s, b = decode_ngram_rows(QWEN4, np.zeros((3, ROW_BYTES), np.uint8))
    assert q.shape == (3, 128) and q.dtype == np.uint8
    assert s.shape == (3, 2) and b.shape == (3, 2)
    assert not q.any() and not s.any() and not b.any()


def test_decoders_read_known_bytes():
    rec = np.zeros(_RECORD_BYTES, np.uint8)
    soff, _ = QWEN4.expert_record.piece("gate", "scales")
    rec[soff:soff + 4] = np.array([0x3F80, 0x4000], "<u2").view(np.uint8)
    rec[0:12] = np.array([0xC0000000, 0x0000000F, 0], "<u4").view(np.uint8)
    parts = decode_record(QWEN4, rec)
    q, s, _ = parts["gate"]
    assert int(s[0, 0]) == 0x3F80
    assert int(s[0, 1]) == 0x4000
    assert int(q[0, 5]) == 63          # code 5 straddles words 0 and 1
    assert int(q[0, 0]) == 0 and int(q[0, 1]) == 0 and int(q[0, 2]) == 0
    assert int(q[0, 3]) == 0 and int(q[0, 4]) == 0
    assert not q[0, 6:16].any()
    qn, sn, bn = decode_ngram_rows(QWEN4, np.zeros((3, ROW_BYTES), np.uint8))
    assert qn.shape == (3, 128) and sn.shape == (3, 2) and bn.shape == (3, 2)


def _valid_packer_fields():
    h = "0123456789abcdef" * 4
    return {"source_index_sha256": h,
            "verify_failures": 0,
            "experts": {"layer_sha256": [h] * len(QWEN4.pool_layer_map)},
            "residents": {"sha256": h},
            "ngram": {"shard_sha256": [h] * QWEN4.ngram_parts}}


def test_manifest_template_is_fail_closed():
    manifest = manifest_template(QWEN4, 1 << 30)
    for key, value in _valid_packer_fields().items():
        if isinstance(value, dict):
            manifest.setdefault(key, {}).update(value)
        else:
            manifest[key] = value
    check_manifest(manifest, QWEN4, 1 << 30)
    with pytest.raises(ValueError):
        check_manifest(manifest_template(QWEN4, 1 << 30), QWEN4, 1 << 30)
    with pytest.raises(ValueError):
        check_manifest({}, QWEN4, 1 << 30)
    with pytest.raises(ValueError):
        check_manifest({"format": "other-v0"}, QWEN4, 1 << 30)
    extra = dict(manifest)
    extra["coverage"] = {"rows": 36}
    with pytest.raises(ValueError):
        check_manifest(extra, QWEN4, 1 << 30)
    with_info = dict(manifest)
    with_info["info"] = {"coverage": {"rows": 36}}
    check_manifest(with_info, QWEN4, 1 << 30)

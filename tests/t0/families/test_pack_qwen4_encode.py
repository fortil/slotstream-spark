"""Encode wrapper tests (step 3): the pack stages encode through point 1's single codec and
round trip through its consumer decoders; a mismatched pack geometry is refused.

The known-word vectors, the two word crossings, the pair layout and the affine_ref parity are
point 1's tests (test_qwen4_artifact.py); nothing is duplicated here.
"""
import dataclasses

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4, qwen4_artifact
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.pack_qwen4 import PackGeometry, PackIntegrityError
from slotstream_spark.model.families.pack_qwen4 import encode_expert_record, encode_rows
from slotstream_spark.model.families.qwen4_artifact import (
    decode_ngram_rows, decode_record, record_shapes,
)


def _rand_parts(rng):
    parts = {}
    for proj, (rows, k) in record_shapes(QWEN4).items():
        groups = k // QWEN4.group_size
        parts[proj] = (rng.integers(0, 64, size=(rows, k), dtype=np.uint8),
                       rng.integers(0, 2 ** 16, size=(rows, groups), dtype=np.uint16),
                       rng.integers(0, 2 ** 16, size=(rows, groups), dtype=np.uint16))
    return parts


def test_record_round_trip_through_the_consumer_decoder():
    rng = np.random.default_rng(3)
    parts = _rand_parts(rng)
    geom = PackGeometry.qwen4()
    rec = encode_expert_record(parts, geom)
    assert rec.dtype == np.uint8 and rec.size == 2_555_904
    got = decode_record(QWEN4, rec)
    for proj in ("gate", "up", "down"):
        for a, b in zip(got[proj], parts[proj]):
            assert np.array_equal(a, b)
    off, _ = QWEN4.expert_record.piece("up", "scales")
    words = rec[off:off + 4].view("<u2")
    assert int(words[0]) == int(parts["up"][1][0, 0])
    assert int(words[1]) == int(parts["up"][1][0, 1])


def test_ngram_rows_round_trip():
    rng = np.random.default_rng(4)
    q = rng.integers(0, 64, size=(5, 128), dtype=np.uint8)
    s = rng.integers(0, 2 ** 16, size=(5, 2), dtype=np.uint16)
    b = rng.integers(0, 2 ** 16, size=(5, 2), dtype=np.uint16)
    rows = encode_rows(q, s, b)
    assert rows.dtype == np.uint8 and rows.shape == (5, 104)
    q2, s2, b2 = decode_ngram_rows(QWEN4, rows)
    assert np.array_equal(q2, q) and np.array_equal(s2, s) and np.array_equal(b2, b)


def test_geometry_mismatch_refuses():
    rng = np.random.default_rng(5)
    parts = _rand_parts(rng)
    geom = dataclasses.replace(PackGeometry.qwen4(), record=qwen4.expert_record_layout(4))
    assert geom.record != QWEN4.expert_record
    with pytest.raises(PackIntegrityError):
        encode_expert_record(parts, geom)

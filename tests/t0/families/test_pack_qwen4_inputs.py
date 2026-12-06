"""Input integrity tests (step 6): SHA256SUMS pass and flipped-byte refusal, table comparison,
row-block quantization equivalence, the torch adapter parity (skipped on the Mac), and the
no-torch import guarantee.

Every `Checkpoint` open over the fixture checkpoint passes `allow_buffered=True`: macOS has no
O_DIRECT.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families.pack_qwen4 import (
    PackIntegrityError, PackInputError, check_table, quantize_rows, required_inputs,
    torch_quantizer, verify_sha256sums,
)
from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4 import bf16_bits
from synth_qwen4_pack import NpQuantizer, write_synth_qwen4

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture()
def fx(tmp_path):
    out = write_synth_qwen4(tmp_path)
    out["root"] = tmp_path
    return out


def test_verify_sha256sums_passes(fx):
    ckpt_dir = fx["root"]
    required = required_inputs(ckpt_dir)
    sha = verify_sha256sums(ckpt_dir, ckpt_dir / "SHA256SUMS", required, sums_pin=fx["sums"])
    assert sha == fx["sums"]


def test_flipped_byte_refused(fx):
    ckpt_dir = fx["root"]
    target = ckpt_dir / "model-00002-of-00003.safetensors"
    raw = bytearray(target.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    target.write_bytes(bytes(raw))
    required = required_inputs(ckpt_dir)
    with pytest.raises(PackInputError) as e:
        verify_sha256sums(ckpt_dir, ckpt_dir / "SHA256SUMS", required, sums_pin=fx["sums"])
    assert "model-00002-of-00003.safetensors" in str(e.value)


def test_sums_without_the_index_line_refused(fx):
    ckpt_dir = fx["root"]
    lines = [ln for ln in (ckpt_dir / "SHA256SUMS").read_text().splitlines()
             if not ln.endswith("model.safetensors.index.json")]
    cut = ckpt_dir / "SHA256SUMS.cut"
    cut.write_text("\n".join(lines) + "\n")
    pin = hashlib.sha256(cut.read_bytes()).hexdigest()
    with pytest.raises(PackInputError) as e:
        verify_sha256sums(ckpt_dir, cut, required_inputs(ckpt_dir), sums_pin=pin)
    assert "model.safetensors.index.json" in str(e.value)


def test_unpinned_sums_refused(fx):
    ckpt_dir = fx["root"]
    with pytest.raises(PackInputError):
        verify_sha256sums(ckpt_dir, ckpt_dir / "SHA256SUMS", required_inputs(ckpt_dir))


def test_check_table_round_trip_and_change(fx):
    ckpt_dir = fx["root"]
    ck = Checkpoint(ckpt_dir, allow_buffered=True)
    try:
        ck_table = {n: (i.dtype, tuple(i.shape)) for n, i in ck.tensors().items()}
        check_table(ck_table, fx["table"])
        bad = dict(fx["table"])
        first = next(iter(bad))
        bad[first] = (bad[first][0], bad[first][1][:-1] + (bad[first][1][-1] + 1,))
        with pytest.raises(PackInputError):
            check_table(ck_table, bad)
    finally:
        ck.close()


def test_quantize_rows_blocks_equal_one_call(fx):
    rng = np.random.default_rng(11)
    w = bf16_bits(rng.standard_normal((20, 128)) * 0.05)
    once = NpQuantizer()(w, 6, 64)
    blocked = quantize_rows(NpQuantizer(), w, 6, 64, block_rows=7)
    for a, b in zip(once, blocked):
        assert np.array_equal(a, b)


def test_bad_quantizer_shape_refused(fx):
    rng = np.random.default_rng(12)
    w = bf16_bits(rng.standard_normal((4, 128)) * 0.05)

    class ShortQuantizer:
        identity = {"impl": "short"}

        def __call__(self, block, bits, gs):
            q, s, b = NpQuantizer()(block, bits, gs)
            return q[:, :-1], s, b

    with pytest.raises(PackIntegrityError):
        quantize_rows(ShortQuantizer(), w, 6, 64)


def test_torch_quantizer_cpu_matches_np():
    pytest.importorskip("torch")
    rng = np.random.default_rng(13)
    w = bf16_bits(rng.standard_normal((64, 256)) * 0.05)
    qt = torch_quantizer("cpu")
    q_t, s_t, b_t = qt(w, 6, 64)
    q_n, s_n, b_n = NpQuantizer()(w, 6, 64)
    assert np.array_equal(q_t, q_n)
    assert np.array_equal(s_t, s_n)
    assert np.array_equal(b_t, b_n)
    assert qt.identity["device"] == "cpu"


def test_pack_module_does_not_import_torch():
    r = subprocess.run([sys.executable, "-c",
                        "import sys, slotstream_spark.model.families.pack_qwen4; "
                        "assert 'torch' not in sys.modules"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

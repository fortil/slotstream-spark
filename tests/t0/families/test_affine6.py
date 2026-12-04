"""6-bit affine reference (plan v2 step 5): pack/unpack round-trips cover both MLX word
crossings (elements 5 and 10 of every 16-group), and the generic unpack/dequant path takes
bits=6 like the kernels do. Pure CPU; no GPU needed."""
import pytest

torch = pytest.importorskip("torch")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402


def test_pack_unpack_roundtrip_all_crossings():
    q = torch.randint(0, 64, (8, 4096), dtype=torch.uint8)
    # force every crossing element to its boundary values in every row position
    for g in range(q.shape[1] // 16):
        base = g * 16
        q[0, base + 5] = 0
        q[1, base + 5] = 63
        q[2, base + 5] = 4      # low bits from w0, high bits from w1
        q[3, base + 10] = 0
        q[4, base + 10] = 63
        q[5, base + 10] = 16    # low bits from w1, high bits from w2
    w = affine_ref.pack6(q)
    assert w.dtype == torch.int32 and w.shape == (8, 4096 * 3 // 16)
    assert torch.equal(affine_ref.unpack6(w), q)


def test_generic_unpack_and_dequant_take_bits6():
    q = torch.randint(0, 64, (3, 128), dtype=torch.uint8)
    w = affine_ref.pack6(q)
    assert torch.equal(affine_ref.unpack(w, 6), q)
    gs = 64
    s = torch.randn(3, 128 // gs).abs().to(torch.bfloat16)
    b = torch.randn(3, 128 // gs).to(torch.bfloat16)
    dq = affine_ref.dequant(w, s, b, 6, gs)
    assert dq.shape == (3, 128) and dq.dtype == torch.float32
    # the math must be q*s + b with the bf16 scale of each group
    expect = (q[0, :gs].float() * s[0, 0].float() + b[0, 0].float())
    assert torch.allclose(dq[0, :gs], expect)


def test_rejects_out_of_range_and_bad_shapes():
    with pytest.raises(ValueError):
        affine_ref.pack6(torch.full((1, 16), 64, dtype=torch.uint8))
    with pytest.raises(ValueError):
        affine_ref.pack6(torch.zeros(1, 15, dtype=torch.uint8))
    with pytest.raises(ValueError):
        affine_ref.unpack(torch.zeros(1, 3, dtype=torch.int32), 7)


def test_record_words_and_pieces_line_up():
    rec = STEP37.expert_record
    # every projection's three pieces tile the record with no gaps
    covered = sum(ln for _, off, ln in rec.pieces)
    assert covered == rec.bytes_total
    offs = sorted(off for _, off, _ in rec.pieces)
    assert offs == [0, 3_932_160, 4_096_000, 4_259_840, 8_192_000, 8_355_840,
                    8_519_680, 12_451_840, 12_615_680]

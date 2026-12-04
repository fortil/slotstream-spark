"""STEP37 MoE 6-bit kernels against a known-answer fp64 oracle (plan v2 step 5).

The pool is synthetic but the record layout is the spec's, so this checks the consumer path
the real artifact must satisfy: word-crossing codes, packed scale halves, per-projection piece
offsets, fp64 parity <= 1e-6, and slot-move invariance bit-for-bit (the falsifier "mover un
slot cambia logits")."""
import pytest

torch = pytest.importorskip("torch")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.kernels.gemv_affine import AffineWeight, gemv  # noqa: E402
from slotstream_spark.kernels.moe_gemv_affine import moe6_gateup, moe6_proj  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from synth_step37 import make_pool, oracle_proj, record_words  # noqa: E402

pytestmark = pytest.mark.cuda

REL_GATE = 1e-6


def _rel(y, ref):
    return float(((y.double() - ref).norm() / ref.norm()))


def test_spec_offsets_and_record_words():
    rec = STEP37.expert_record
    assert rec.bytes_total // 4 == 3_194_880
    assert rec.piece("up", "weight")[0] // 4 == 1_064_960
    assert rec.piece("gate", "scales")[0] // 4 == 983_040
    assert rec.piece("down", "scales")[0] // 4 == 3_112_960


def test_gemv6_parity_and_rows():
    n, k, gs = STEP37.moe_intermediate, STEP37.hidden_size, STEP37.group_size
    pool, keep = make_pool(1, seed=3)
    rec = pool[0]
    wlen = n * k * 6 // 32
    qw = rec[STEP37.expert_record.piece("gate", "weight")[0] // 4:
             STEP37.expert_record.piece("gate", "weight")[0] // 4 + wlen].view(n, k * 6 // 32).contiguous()
    soff = STEP37.expert_record.piece("gate", "scales")[0] // 4
    sc = rec[soff:soff + n * (k // gs) // 2].view(torch.int16).view(torch.bfloat16).reshape(n, k // gs)
    boff = STEP37.expert_record.piece("gate", "biases")[0] // 4
    bi = rec[boff:boff + n * (k // gs) // 2].view(torch.int16).view(torch.bfloat16).reshape(n, k // gs)
    w = AffineWeight(qw, sc, bi, 6, gs, n, k)
    x = torch.randn(1, k, device=pool.device, dtype=torch.float32)
    y = gemv(x, w)
    ref = affine_ref.gemv_ref64(x, affine_ref.dequant(qw.cpu(), sc.cpu(), bi.cpu(), 6, gs).to(pool.device))[0]
    assert _rel(y[0], ref) <= REL_GATE
    for r in range(1):
        assert torch.equal(gemv(x[r:r + 1], w)[0], y[r])


def test_moe6_gateup_parity_with_crossings():
    pool, keep = make_pool(8, seed=5)
    base = pool.data_ptr()
    ids = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=pool.device)
    x = torch.randn(STEP37.hidden_size, device=pool.device, dtype=torch.float32)
    h = torch.zeros(ids.numel(), 2, STEP37.moe_intermediate, device=pool.device, dtype=torch.float32)
    moe6_gateup(base, ids, x, h, STEP37)
    for e in range(ids.numel()):
        for p, proj in ((0, "gate"), (1, "up")):
            ref = oracle_proj(keep[int(ids[e])], proj, x.cpu())
            assert _rel(h[e, p].cpu(), ref) <= REL_GATE, (e, proj)


def test_moe6_down_parity():
    pool, keep = make_pool(4, seed=7)
    base = pool.data_ptr()
    ids = torch.tensor([2, 0], dtype=torch.int32, device=pool.device)
    x = torch.randn(STEP37.moe_intermediate, device=pool.device, dtype=torch.float32)
    out = torch.zeros(ids.numel(), STEP37.hidden_size, device=pool.device, dtype=torch.float32)
    moe6_proj(base, ids, x, out, STEP37, "down")
    for e in range(ids.numel()):
        ref = oracle_proj(keep[int(ids[e])], "down", x.cpu())
        assert _rel(out[e].cpu(), ref) <= REL_GATE, e


def test_moe6_slot_move_invariance_bit_for_bit():
    pool, _ = make_pool(8, seed=9)
    ids = torch.tensor([3, 1], dtype=torch.int32, device=pool.device)
    x = torch.randn(STEP37.hidden_size, device=pool.device, dtype=torch.float32)
    h = torch.zeros(ids.numel(), 2, STEP37.moe_intermediate, device=pool.device, dtype=torch.float32)
    moe6_gateup(pool.data_ptr(), ids, x, h, STEP37)
    pool[7] = pool[3]  # move record of slot 3 into slot 7
    ids2 = torch.tensor([7, 1], dtype=torch.int32, device=pool.device)
    h2 = torch.zeros_like(h)
    moe6_gateup(pool.data_ptr(), ids2, x, h2, STEP37)
    assert torch.equal(h[0], h2[0]), "moving a slot changed the logits"


def test_record_words_matches_spec():
    assert record_words() == 3_194_880

"""NumPy fp64 reference (plan v2 step 7): the unpack/dequant/norm/router semantics against the
canonical torch paths. CPU only; the record fixtures come from the synthetic STEP37 records."""
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from slotstream_spark.model.families import ref_cpu  # noqa: E402
from synth_step37 import make_record, pack_scales  # noqa: E402


def _random_codes(rows=3, k=256):
    q = torch.randint(0, 64, (rows, k), dtype=torch.uint8)
    for g in range(k // 16):  # force every crossing position to its boundary values
        q[0, g * 16 + 5] = 63
        q[1, g * 16 + 10] = 63
        q[2, g * 16 + 10] = 16
    return q


def test_unpack_codes6_matches_the_packer():
    q = _random_codes()
    words = affine_ref.pack6(q).numpy()
    assert ref_cpu.unpack_codes6(words).shape == q.shape
    assert np.array_equal(ref_cpu.unpack_codes6(words), q.numpy())


def test_halves_to_f64_decodes_the_packed_bf16():
    s = torch.randn(2, 6).to(torch.bfloat16)
    b = torch.randn(2, 6).to(torch.bfloat16)
    sw, bw = pack_scales(s, b)  # flat words over the whole block: [2 rows x 6 halves] -> [6]
    assert np.array_equal(ref_cpu.halves_to_f64(sw.numpy().astype(np.int32).reshape(2, 3)),
                          s.float().double().numpy())
    assert np.array_equal(ref_cpu.halves_to_f64(bw.numpy().astype(np.int32).reshape(2, 3)),
                          b.float().double().numpy())


def test_rms_norm_is_official_plus_one():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, 64, generator=g).double().numpy()
    w = torch.randn(64, generator=g).double().numpy()
    want = x * (w + 1.0) / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    assert np.array_equal(ref_cpu.rms_norm(x, w), want)
    # control: the community convention (pre-added weights, no +1) must differ
    assert np.abs(ref_cpu.rms_norm(x, w) - x * w / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)).max() > 1e-3


def test_router_selects_by_probability_plus_bias_and_renormalizes():
    """The official `router_bias_func` (modeling_step3p7.py, the use_moe_router_bias path the
    Step-3.7 config activates): sigmoid of the logits, selection by (probability + bias), the
    weights are the selected RAW probabilities renormalised over the top-k (no all-expert
    normalisation) and scaled by 3.0. The bias must never touch the logits: the two orderings
    disagree whenever the bias moves an expert across the top-8 boundary, which is the control
    here."""
    g = np.random.default_rng(11)
    logits = g.normal(size=32) * 2.0
    bias = g.normal(size=32) * 0.5
    x, wr = np.ones(4), g.normal(size=(32, 4))
    idx, w = ref_cpu.router_weights(x, wr, bias)
    p = 1.0 / (1.0 + np.exp(-(wr @ x)))
    sel = p + bias
    want_idx = np.argsort(-sel, kind="stable")[:8]
    want_w = p[want_idx]
    want_w = want_w / (want_w.sum() + 1e-20) * 3.0
    assert np.array_equal(idx, want_idx)
    assert np.allclose(w, want_w, rtol=0, atol=0)
    assert abs(w.sum() - 3.0) < 1e-9
    # control: adding the bias to the logits instead of the probability gives a different set
    # for this draw, so the test cannot pass with the wrong convention
    alt_idx = np.argsort(-(1.0 / (1.0 + np.exp(-(wr @ x + bias)))), kind="stable")[:8]
    assert set(alt_idx.tolist()) != set(want_idx.tolist())


def test_dequant_record_matches_the_torch_reference():
    rec, kept = make_record(crossings=True)
    out = ref_cpu.dequant_record(rec.numpy())
    for proj, (q, sc, bi) in kept.items():
        q_np, w_np = out[proj]
        assert np.array_equal(q_np, q.numpy())
        # the torch path computes q*s+b in fp32; the reference stays fp64, so the values match
        # to the fp32 rounding, not bit for bit
        want = affine_ref.dequant(affine_ref.pack6(q), sc, bi, 6, STEP37.group_size).double().numpy()
        assert np.allclose(w_np, want, rtol=1e-6, atol=1e-9), proj

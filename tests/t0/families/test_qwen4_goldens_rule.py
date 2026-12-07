"""Rule-core tests of qwen4_goldens: every constant pinned to its source, the envelope over
both measured spread profiles, the DR1 separability numbers, router and logits statistics,
row_rel, the 6-bit-versus-bf16 physics pin, and the import and token guards."""
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import slotstream_spark.model.families.qwen4_goldens as qwen4_goldens
from slotstream_spark.model.families import qwen4_parity
from slotstream_spark.model.families.qwen4_ref_ops import affine_values
from synth_qwen4 import bf16_bits, bf16_to_f32, quantize_groups_np
from test_qwen4_ref_ops import _code_text

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "slotstream_spark" / "model" / "families" / "qwen4_goldens.py"


@pytest.fixture(scope="module")
def contract():
    with open(ROOT / "slotstream_spark" / "config" / "numeric_contract.toml", "rb") as f:
        return tomllib.load(f)


def test_constants_equal_their_sources(contract):
    assert qwen4_goldens.RULE_ID == "parity31-real-v1"
    assert qwen4_goldens.SIGMA1 == contract["layer"]["spread"][0]
    assert qwen4_goldens.CAP == max(contract["layer"]["limits"])
    assert qwen4_goldens.ROUTER_CAP == max(contract["routing"]["limits"])
    assert qwen4_goldens.KL_MAX_CEILING == contract["logits"]["kl_max_ceiling_nats"]
    assert qwen4_goldens.MARGIN == qwen4_parity.MARGIN == 0.01
    assert qwen4_goldens.FACTOR == 2.0 and qwen4_goldens.ALPHA == 2.0
    assert qwen4_goldens.SEP_S == 4.0 and qwen4_goldens.SEP_L == 2.0
    assert qwen4_goldens.ISOLATION_REL == 1e-12
    assert qwen4_goldens.TRACE_FORMAT == "qwen4-goldens-trace-v1"
    assert qwen4_goldens.VERDICT_FORMAT == "qwen4-goldens-verdict-v1"
    assert qwen4_goldens.SUMMARY_FORMAT == "qwen4-goldens-summary-v1"


def _min_headroom(spreads, label):
    """Walk the envelope over one measured profile: every checkpoint must pass and the
    minimum L/s headroom is returned (printed, asserted at 1.8 by the caller)."""
    ratios = []
    s_prev = None
    for k, s in enumerate(spreads):
        limit = qwen4_goldens.envelope_limit(s_prev)
        assert s <= limit, f"{label} checkpoint {k}: s {s} above the bar {limit}"
        ratios.append(limit / s)
        s_prev = s
    return min(ratios)


def test_envelope_accepts_measured_profiles(contract, capsys):
    sibling = _min_headroom(contract["layer"]["spread"], "sibling")
    with open(ROOT / "tests" / "gates" / "parity31_limits.json") as f:
        p31_spreads = [entry["spread"] for entry in json.load(f)["layers"]]
    p31 = _min_headroom(p31_spreads, "parity31")
    print(f"envelope headroom: sibling min L/s = {sibling:.4f}, "
          f"parity31 min L/s = {p31:.4f}")
    captured = capsys.readouterr().out
    assert "sibling min L/s" in captured
    assert sibling >= 1.8 and p31 >= 1.8


def test_envelope_refuses_synthetic_jumps():
    assert 0.2 > qwen4_goldens.envelope_limit(0.02), "a 0.02 -> 0.2 jump must not fit the bar"
    assert 0.04 > qwen4_goldens.envelope_limit(None), "a layer-0 value of 0.04 must not fit"
    assert qwen4_goldens.envelope_limit(None) == pytest.approx(0.03288436810342658)


def test_separability_dr1_numbers():
    refused = qwen4_goldens.separability(0.0526, 0.0088)
    assert refused["separable"] is False
    assert refused["L"] == pytest.approx(2 * 0.0088 + 0.01)
    accepted = qwen4_goldens.separability(0.3593, 0.0088)
    assert accepted["separable"] is True


def test_router_stats():
    ids = np.tile(np.arange(8, dtype=np.int64), (8, 1))
    same = qwen4_goldens.router_stats(ids, ids.copy())
    assert same["d"] == 0.0 and same["pass"] is True
    assert same["overlaps"] == [8] * 8 and same["min_overlap"] == 8
    flipped = ids.copy()
    flipped[3, 0] = 8   # one id in one of the 8 rows of top-8
    one = qwen4_goldens.router_stats(flipped, ids)
    assert one["d"] == pytest.approx(1.0 / 64.0)
    assert one["min_overlap"] == 7 and one["pass"] is True
    disjoint = np.tile(np.arange(8, 16, dtype=np.int64), (8, 1))
    far = qwen4_goldens.router_stats(disjoint, ids)
    assert far["pass"] is False and far["d"] == 1.0 and far["min_overlap"] == 0


def test_logits_stats_identical_arrays():
    flat = np.zeros((4, 6))
    stats = qwen4_goldens.logits_stats(flat, flat.copy())
    assert stats["kl"] == [0.0] * 4 and stats["kl_max"] == 0.0 and stats["kl_mean"] == 0.0
    assert stats["kl_pass"] is True
    assert stats["decisive"] == [] and stats["argmax_decisive"] is None
    assert stats["top1_all"] == 1.0


def test_logits_stats_flipped_argmax_stays_informative():
    oracle = np.zeros((2, 6))
    oracle[:, 1] = 1.0
    oracle[:, 2] = 1.0 + 1e-3   # argmax id 2 by a hair: margin 1e-3
    engine = oracle.copy()
    before = qwen4_goldens.logits_stats(engine, oracle)
    assert before["decisive"] == [0, 1] and before["argmax_decisive"] == 1.0
    engine[:, 2] -= 1e-2        # swap the argmax of both rows with a 1e-2 delta
    after = qwen4_goldens.logits_stats(engine, oracle)
    # A flipped row can never be decisive (its margin cannot exceed twice its noise), so the
    # swap empties the decisive set and lowers argmax_decisive from 1.0 to None; the stats
    # carry no argmax_pass field, so nothing binding flips, and the near-tie KL stays tiny.
    assert after["decisive"] == [] and after["argmax_decisive"] is None
    assert after["top1_all"] == pytest.approx(0.0)
    assert "argmax_pass" not in after
    assert after["kl_pass"] is True and before["kl_pass"] is True
    assert after["kl_max"] < 1e-3


def test_logits_stats_kl_ceiling():
    oracle = np.zeros((2, 6))
    oracle[:, 2] = 8.0   # softmax concentrated on id 2
    engine = np.zeros((2, 6))
    engine[:, 4] = 8.0   # the engine puts its mass on id 4: KL far above the ceiling
    stats = qwen4_goldens.logits_stats(engine, oracle)
    assert stats["kl_max"] > 1.5 and stats["kl_pass"] is False
    assert stats["kl"][0] == pytest.approx(stats["kl_max"])
    near = qwen4_goldens.logits_stats(oracle + 1e-3, oracle)
    assert near["kl_max"] < 1e-4 and near["kl_pass"] is True


def test_row_rel():
    a = np.array([[1.0, 0.0], [3.0, 0.0]])
    b = np.array([[2.0, 0.0], [1.0, 0.0]])
    assert qwen4_goldens.row_rel(a, b).tolist() == pytest.approx([0.5, 2.0])
    wide = np.stack([a, 2 * a])        # [2, 2, 2]: the norm runs over every axis but the first
    wide_b = np.stack([b, b])
    assert qwen4_goldens.row_rel(wide, wide_b).tolist() == pytest.approx(
        [1.0, float(np.sqrt(5.0))])
    zero = b.copy()
    zero[1] = 0.0
    with pytest.raises(ValueError, match="row 1"):
        qwen4_goldens.row_rel(a, zero)


def test_physics_pin_six_bit_against_bf16(capsys):
    """The DR2 physical pin on seeded Gaussian weights: the 6-bit g64 quantization error is in
    [0.015, 0.03] rms relative, one bf16 store of the dequantized value in [0.0008, 0.0016],
    and their ratio at least 10 (decision D1)."""
    rng = np.random.default_rng(7)
    w = rng.standard_normal((512, 2048)).astype(np.float32)
    q, s, b = quantize_groups_np(w, 6, 64)
    deq = affine_values(q, s, b, 64)

    def rms(x):
        x = np.asarray(x, dtype=np.float64)
        return float(np.sqrt(np.mean(x * x)))

    err6 = rms(deq - w) / rms(w)
    stored = bf16_to_f32(bf16_bits(deq.astype(np.float32))).astype(np.float64)
    errb = rms(stored - deq) / rms(deq)
    print(f"physics pin: 6-bit g64 rms {err6:.4f}, one bf16 store {errb:.6f}, "
          f"ratio {err6 / errb:.1f}")
    assert 0.015 <= err6 <= 0.03
    assert 0.0008 <= errb <= 0.0016
    assert err6 / errb >= 10.0


def test_module_imports_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None; "
         "import slotstream_spark.model.families.qwen4_goldens"],
        cwd=ROOT, capture_output=True, text=True,
        env={"PYTHONPATH": str(ROOT / "tools" / "amd"), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr


def test_goldens_module_forbidden_tokens():
    text = _code_text(MODULE)
    for token in ("import torch", "read_layer", "read_chunk", "load_ngram_table",
                  "iter_oracle_state", "cache_residents=True", "cache_residents = True"):
        assert token not in text, token

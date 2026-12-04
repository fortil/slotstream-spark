"""Chunked prefill attention against the NumPy fp64 reference (plan v2 step 9, the TTFT piece).

One prompt chunk of T rows starting at absolute position pos0: query row t sees the keys in
(pos0 + t - window, pos0 + t]. Full attention reads the contiguous cache rows 0..pos0+T-1; the
sliding window masks the keys to the last 512 and addresses them through a LINEAR
full-history cache (cache_ring=False, the fail-closed default: a chunk that wrote its KV into
the 512 ring would collide with the old keys its early queries still need). The ring layout
stays available as an explicit opt-in and the ring parity test checks it as kernel-level
addressing semantics over a static pre-populated cache. The per-head sigmoid gate rides after the
softmax exactly as in attn_decode. Tolerance: attn_oracle_rel_l2_max (5e-3) from the numeric
contract; the rolled-V control must land above control_min_ratio x limit.
"""
import tomllib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels import tuning  # noqa: E402
from slotstream_spark.kernels.attn_step37 import attn_prefill  # noqa: E402
from slotstream_spark.kernels.gemv_affine import SHARED_BYTES  # noqa: E402
from slotstream_spark.model.families import ref_cpu  # noqa: E402

OPS = tomllib.loads((Path(tuning.__file__).parents[1] / "config" / "numeric_contract.toml").read_text())["ops"]
LIMIT = OPS["attn_oracle_rel_l2_max"]        # 5e-3, the raw prefill attention kernel gate
CONTROL = OPS["control_min_ratio"] * LIMIT   # 0.05: a rolled-V reference must sit far above
Hkv, D = 8, 128


def _rand(shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda").to(torch.bfloat16)


def _gate(t_len, hq, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(t_len, hq, generator=g, device="cuda").to(torch.float32)


def _ref_prefill(q, k, v, gate, pos0, window):
    """fp64 reference over the same cache rows the kernel selects (ring fold included). The
    mask uses ABSOLUTE key positions before the fold, matching the kernel's valid predicate."""
    t_len, hq, _ = q.shape
    keys_abs = np.arange(pos0 + t_len)
    qabs = pos0 + np.arange(t_len)
    m = keys_abs[None, :] <= qabs[:, None]
    if window:
        m &= keys_abs[None, :] > qabs[:, None] - window
        rows = keys_abs % window
    else:
        rows = keys_abs
    n_rep = hq // k.shape[1]
    kr = ref_cpu.repeat_kv(k.double().cpu().numpy()[rows].transpose(1, 0, 2), n_rep)
    vr = ref_cpu.repeat_kv(v.double().cpu().numpy()[rows].transpose(1, 0, 2), n_rep)
    out = ref_cpu.attention(q.double().cpu().numpy().transpose(1, 0, 2), kr, vr,
                            mask=m[None]).transpose(1, 0, 2)
    return out * (1.0 / (1.0 + np.exp(-gate.double().cpu().numpy())))[:, :, None]


def _rel(got, want):
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


@pytest.mark.cuda
@pytest.mark.parametrize("hq,t_len,pos0", [(96, 33, 0), (64, 64, 0), (96, 1, 0)])
def test_prefill_full_causal_parity(hq, t_len, pos0):
    k, v = _rand((160, Hkv, D), seed=hq), _rand((160, Hkv, D), seed=hq + 1)
    q = _rand((t_len, hq, D), seed=hq + 2)
    gate = _gate(t_len, hq, hq + 3)
    out = torch.empty(t_len, hq, D, dtype=torch.float32, device="cuda")
    attn_prefill(q, k, v, gate, out, pos0)
    ref = _ref_prefill(q, k, v, gate, pos0, 0)
    rel = _rel(out.double().cpu().numpy(), ref)
    assert rel <= LIMIT, (hq, t_len, rel)


@pytest.mark.cuda
def test_prefill_with_history_causal():
    pos0, t_len = 97, 64
    k, v = _rand((256, Hkv, D), seed=21), _rand((256, Hkv, D), seed=22)
    q = _rand((t_len, 96, D), seed=23)
    gate = _gate(t_len, 96, 24)
    out = torch.empty(t_len, 96, D, dtype=torch.float32, device="cuda")
    attn_prefill(q, k, v, gate, out, pos0)
    rel = _rel(out.double().cpu().numpy(), _ref_prefill(q, k, v, gate, pos0, 0))
    assert rel <= LIMIT, rel


@pytest.mark.cuda
def test_prefill_sliding_ring_parity():
    k, v = _rand((512, Hkv, D), seed=25), _rand((512, Hkv, D), seed=26)
    out = torch.empty(100, 96, D, dtype=torch.float32, device="cuda")
    for pos0, t_len in ((600, 100), (3, 10)):
        q = _rand((t_len, 96, D), seed=28 + pos0)
        gate = _gate(t_len, 96, 29 + pos0)
        out = out[:t_len]
        attn_prefill(q, k, v, gate, out, pos0, window=512, cache_ring=True)
        rel = _rel(out.double().cpu().numpy(), _ref_prefill(q, k, v, gate, pos0, 512))
        assert rel <= LIMIT, (pos0, rel)


@pytest.mark.cuda
def test_prefill_row_invariance_across_chunk_lengths():
    k, v = _rand((200, Hkv, D), seed=31), _rand((200, Hkv, D), seed=32)
    q = _rand((96, 64, D), seed=33)
    gate = _gate(96, 64, 34)
    out96 = torch.empty(96, 64, D, dtype=torch.float32, device="cuda")
    attn_prefill(q, k, v, gate, out96, 0)
    out33 = torch.empty(33, 64, D, dtype=torch.float32, device="cuda")
    attn_prefill(q[:33], k, v, gate[:33], out33, 0)
    out_again = torch.empty_like(out33)
    attn_prefill(q[:33], k, v, gate[:33], out_again, 0)
    assert torch.equal(out33, out_again)      # a second identical call is bit-identical (HIPGraph)
    # a row's value never depends on the chunk length beyond fp32 ulp noise: when the rest of
    # its tile flips between padded and live, the masked lanes enter the same MMA tree as exact
    # zeros whose SIGN can leak through exact-cancellation lanes. Measured 5.96e-8 max (~2.5
    # ulps, 354 of 270336 elements) against a 5e-3 contract gate.
    drift = float((out33 - out96[:33]).abs().max())
    assert drift <= 1e-6, drift


@pytest.mark.cuda
def test_prefill_rolled_v_control():
    """The parity gate must see a wrong V: rolling V by one cache row moves the reference far
    above control_min_ratio x limit."""
    k, v = _rand((160, Hkv, D), seed=37), _rand((160, Hkv, D), seed=38)
    q = _rand((24, 96, D), seed=39)
    gate = _gate(24, 96, 40)
    ref = _ref_prefill(q, k, v, gate, 0, 0)
    v_rolled = torch.cat([v[-1:], v[:-1]], dim=0).contiguous()
    rel = _rel(ref, _ref_prefill(q, k, v_rolled, gate, 0, 0))
    assert rel > CONTROL, rel


@pytest.mark.cuda
def test_prefill_launch_fits_the_device_shared_memory():
    k, v = _rand((64, Hkv, D), seed=41), _rand((64, Hkv, D), seed=42)
    q = _rand((16, 96, D), seed=43)
    out = torch.empty(16, 96, D, dtype=torch.float32, device="cuda")
    attn_prefill(q, k, v, torch.zeros(16, 96, device="cuda"), out, 0)
    cap = tuning.AMD_SMEM_LIMIT if tuning.device_key() == "gfx1151" else tuning.SMEM_LIMIT
    sh = SHARED_BYTES.get("attn_prefill")
    assert sh, "kernel metadata not recorded"
    assert sh <= cap, (sh, cap)
    print("attn_prefill shared bytes", sh)


@pytest.mark.cuda
def test_prefill_wrapper_validation():
    k, v = _rand((64, Hkv, D), seed=45), _rand((64, Hkv, D), seed=46)
    q = _rand((16, 96, D), seed=47)
    gate = _gate(16, 96, 48)
    out = torch.empty(16, 96, D, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError):  # window is 0 or 512 only
        attn_prefill(q, k, v, gate, out, 0, window=256)
    with pytest.raises(ValueError):  # contiguous read past the cache end
        attn_prefill(q, k, v, gate, out, 60)
    with pytest.raises(ValueError):  # the ring cache must hold the window rows
        attn_prefill(q, k, v, gate, out, 0, window=512, cache_ring=True)
    with pytest.raises(ValueError):  # the ring is opt-in and needs a window
        attn_prefill(q, k, v, gate, out, 0, window=0, cache_ring=True)
    with pytest.raises(ValueError):  # linear windowed read past the cache end
        attn_prefill(q, k, v, gate, out, 60, window=512, cache_ring=False)
    attn_prefill(q, k, v, gate, out, 0, window=512)  # default is the linear layout
    with pytest.raises(ValueError):
        attn_prefill(q.float(), k, v, gate, out, 0)
    with pytest.raises(ValueError):
        attn_prefill(q, k, v, gate[:8], out, 0)
    assert set(tuning.attn_prefill_config()) == {"num_warps", "num_stages"}

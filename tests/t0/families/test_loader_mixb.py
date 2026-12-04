"""Mix B loader (step37-mixb-v1) against a tiny synthetic artifact, plus the full FFN path
loader -> GPU kernels -> ref_cpu fp64. The record geometry is the spec's, so the loader code
under test is byte-for-byte the code that reads the real 144 GiB experts.bin."""
import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.kernels.fused_moe6_affine import fused_moe6, shared_expert  # noqa: E402
from slotstream_spark.kernels.fused_moe_affine import combine_rank_order  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from slotstream_spark.model.families import ref_cpu  # noqa: E402
from slotstream_spark.model.families.loader import MixBLoader  # noqa: E402
from slotstream_spark.model.families.quantize import quantize_affine_groups  # noqa: E402
from synth_step37 import make_record  # noqa: E402

H = STEP37.hidden_size
INT = STEP37.moe_intermediate
TOPK = STEP37.top_k
PATTERN4 = (3, 3, 1, 0, 3, 2, 1, 3)


def _manifest(pool_layers=2):
    rec = STEP37.expert_record
    return {
        "format": "step37-mixb-v1",
        "verify_failures": 0,
        "rmsnorm_convention": "official_plus_one (weights stored as-is; layer computes weight + 1)",
        "expert_record_layout": [{"piece": n, "offset": o, "words": l // 4}
                                 for n, o, l in rec.pieces],
        "layer_map": {str(i): str(i + 3) for i in range(pool_layers)},
    }


def _write_artifact(tmp_path, pool_layers=2, num_experts=4, seed=0):
    """experts.bin + residents.safetensors + manifest.json; returns (dir, records per layer)."""
    g = torch.Generator().manual_seed(seed)
    layers_records = []
    blob = bytearray()
    for layer in range(pool_layers):
        recs = []
        for e in range(num_experts):
            rec, kept = make_record(crossings=(layer == 0 and e == 0), generator=g)
            recs.append((rec, kept))
            blob += rec.numpy().tobytes()
        layers_records.append(recs)
    (tmp_path / "experts.bin").write_bytes(bytes(blob))

    w = torch.randn(INT, H, generator=g) * 0.05
    q, sc, bi = quantize_affine_groups(w, 8, 64)
    tensors = {
        "model.layers.3.moe.gate.qwords": torch.randint(-2**31, 2**31 - 1, (num_experts, 1024),
                                                        generator=g, dtype=torch.int64).to(torch.int32),
        "model.layers.3.moe.gate.qscales": (torch.randn(num_experts, 64, generator=g) * 0.02).to(torch.bfloat16),
        "model.layers.3.moe.gate.qbiases": (torch.randn(num_experts, 64, generator=g) * 0.02).to(torch.bfloat16),
        "model.layers.3.moe.router_bias": torch.randn(num_experts, generator=g).to(torch.float32),
        "model.layers.3.input_layernorm.weight": torch.randn(H, generator=g).to(torch.bfloat16),
        "model.layers.3.share_expert.gate_proj.qwords": q.view(torch.int32),
        "model.layers.3.share_expert.gate_proj.qscales": sc,
        "model.layers.3.share_expert.gate_proj.qbiases": bi,
    }
    for proj in ("up_proj", "down_proj"):
        rows = INT if proj == "up_proj" else H
        kdim = H if proj == "up_proj" else INT
        wq, scq, biq = quantize_affine_groups(torch.randn(rows, kdim, generator=g) * 0.05, 8, 64)
        tensors[f"model.layers.3.share_expert.{proj}.qwords"] = wq.view(torch.int32)
        tensors[f"model.layers.3.share_expert.{proj}.qscales"] = scq
        tensors[f"model.layers.3.share_expert.{proj}.qbiases"] = biq
    from safetensors.torch import save_file
    save_file(tensors, str(tmp_path / "residents.safetensors"))
    (tmp_path / "manifest.json").write_text(json.dumps(_manifest(pool_layers)))
    return tmp_path, layers_records


def _manifest_variant(tmp_path, **changes):
    m = _manifest()
    m.update(changes)
    (tmp_path / "manifest.json").write_text(json.dumps(m))


def test_manifest_validation_is_fail_closed(tmp_path):
    _write_artifact(tmp_path)
    loader = MixBLoader(tmp_path, num_experts=4)
    assert loader.num_pool_layers == 2 and loader.num_experts == 4
    _manifest_variant(tmp_path, format="other-v9")
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    _manifest_variant(tmp_path, verify_failures=1)
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    _manifest_variant(tmp_path, rmsnorm_convention="preadded")
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    m = _manifest()
    m["expert_record_layout"][0]["offset"] = 8
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    m = _manifest()
    del m["expert_record_layout"][2]["offset"]  # malformed entries fail closed too
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    m = _manifest()
    m["alignment"] = 8192  # the artifact pins the record alignment; a different one is fatal
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    m = _manifest()
    for p, (_, off, ln) in zip(m["expert_record_layout"], STEP37.expert_record.pieces):
        p["offset"], p["words"] = off // 4, ln // 4  # the real packer writes int32 words
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    loader = MixBLoader(tmp_path, num_experts=4)  # either spelling decodes to the same geometry
    assert loader.num_pool_layers == 2
    m = _manifest()
    m["expert_record_layout"][1]["offset"] += 4  # wrong offsets fail in either scale
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)
    m = _manifest()
    m["expert_record_layout"][1]["words"] += 4
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        MixBLoader(tmp_path, num_experts=4)


@pytest.mark.cuda
def test_pool_layer_is_bit_exact_at_the_file_address(tmp_path):
    tmp_path, layers_records = _write_artifact(tmp_path, pool_layers=2, num_experts=4, seed=5)
    loader = MixBLoader(tmp_path, num_experts=4)
    pool0 = loader.pool_layer(0)
    assert pool0.shape == (4, STEP37.expert_record.bytes_total // 4) and pool0.dtype == torch.int32
    for e in range(4):
        assert torch.equal(pool0[e].cpu(), layers_records[0][e][0])
    pool1 = loader.pool_layer(1, device="cpu")
    for e in range(4):
        assert torch.equal(pool1[e], layers_records[1][e][0])
    with pytest.raises(ValueError):
        loader.pool_layer(2)


def test_resident_affine_norm_and_bias(tmp_path):
    tmp_path, _ = _write_artifact(tmp_path, seed=7)
    loader = MixBLoader(tmp_path, num_experts=4)
    w = loader.resident_affine("model.layers.3.share_expert.gate_proj")
    assert w.bits == 8 and w.gs == 64 and w.n == INT and w.k == H
    assert w.q.dtype == torch.int32 and tuple(w.q.shape) == (INT, H * 8 // 32)
    dq = affine_ref.dequant(w.q, w.s, w.b, 8, 64)
    assert dq.shape == (INT, H) and float(dq.abs().mean()) > 0.0
    nw = loader.norm_weight("model.layers.3.input_layernorm")
    assert nw.dtype == torch.bfloat16 and nw.shape == (H,)
    rb = loader.router_bias(3)
    assert rb.dtype == torch.float32 and rb.shape == (4,)
    with pytest.raises(ValueError):
        loader.router_bias(0)  # the artifact only carries layer 3 keys
    assert loader.pool_layer_of(44) == 41
    with pytest.raises(ValueError):
        loader.pool_layer_of(2)  # a dense layer has no routed pool


@pytest.mark.cuda
def test_end_to_end_loader_kernels_refcpu(tmp_path):
    tmp_path, _ = _write_artifact(tmp_path, seed=9)
    loader = MixBLoader(tmp_path, num_experts=4)
    pool = loader.pool_layer(0)
    wg = loader.resident_affine("model.layers.3.share_expert.gate_proj", device="cuda")
    wu = loader.resident_affine("model.layers.3.share_expert.up_proj", device="cuda")
    wd = loader.resident_affine("model.layers.3.share_expert.down_proj", device="cuda")

    g = torch.Generator(device="cuda").manual_seed(21)
    x = (torch.randn(3, H, generator=g, device="cuda") * 20.0).to(torch.bfloat16)  # clamps still active (gate/up ~ +/-100 vs limits 7/16), less bf16 pressure than x100
    slots = torch.tensor([[PATTERN4[i] + t for i in range(TOPK)] for t in range(3)],
                         dtype=torch.int32) % 4
    weights = torch.linspace(0.05, 0.20, TOPK).repeat(3, 1)
    row_token = torch.arange(3, dtype=torch.int32).repeat_interleave(TOPK)
    r = row_token.numel()
    h_buf = torch.empty(r, INT, dtype=torch.bfloat16, device="cuda")
    out_rows = torch.empty(r, H, dtype=torch.float32, device="cuda")
    fused_moe6(x, row_token.cuda(), weights.reshape(-1).cuda(), slots.reshape(-1).cuda(),
               pool, h_buf, out_rows, STEP37, limit=7.0)
    y = combine_rank_order(out_rows, 3, TOPK)
    y = y + shared_expert(x, wg, wu, wd, limit=16.0)

    # the same FFN in fp64 through the reference, identical ids/weights/records; dequant_record
    # returns (codes, weights) pairs and mlp consumes the weights alone
    records = {e: {p: w for p, (q, w) in ref_cpu.dequant_record(pool[e].cpu().numpy()).items()}
               for e in range(4)}
    shared = {}
    for proj, w8 in (("gate", wg), ("up", wu), ("down", wd)):
        shared[proj] = affine_ref.dequant(w8.q, w8.s, w8.b, 8, 64).double().cpu().numpy()
    xd = x.double().cpu().numpy()
    for t in range(3):
        acc = np.zeros(H)
        for k in range(TOPK):
            e = int(slots[t, k])
            acc += float(weights[t, k]) * ref_cpu.mlp(xd[t], records[e], limit=7.0)
        acc += ref_cpu.mlp(xd[t], shared, limit=16.0)
        rel = float(np.linalg.norm(y[t].double().cpu().numpy() - acc) / np.linalg.norm(acc))
        assert rel <= 1e-2, (t, rel)

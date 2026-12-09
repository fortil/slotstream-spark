"""The window GPU battery of the ablation tool (HIP or CUDA only, never on the Mac).

It proves on a device what the Mac battery cannot: the optional `weights_bf16` switch of the torch
backend is the identity when off and the bf16 rounding of the routing weights when on, the in-memory
re-quantization of the quant8 backend follows its numpy twin, and the `gpu` and `quant8` subcommands
write every variant file on the tiny artifact over tiny payloads.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cuda
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import ablation_toolcall_qwen4 as ab  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.kernels import qwen4_ops  # noqa: E402
from slotstream_spark.model.families import qwen4_artifact  # noqa: E402
from slotstream_spark.model.families import qwen4_ref_ops as ops  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from slotstream_spark.runtime import qwen4_backend_torch as bt  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from synth_qwen4_ckpt import tiny_free_prompts, tiny_tf_sequences  # noqa: E402
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30
TINY_SPECS = {"tf-p00-off": {"row": 20, "tf": "tf-p00-off", "free": "free-p00-off"},
              "free-p00-off": {"row": 10, "tf": "tf-p00-off", "free": "free-p00-off"}}
DEV = "cuda"


@pytest.fixture(scope="module", autouse=True)
def _neighbor_guard():
    if smoke.torch_refusals(os.environ):
        pytest.skip("; ".join(smoke.torch_refusals(os.environ)))
    gc.neighbor_preflight(rt.DRM_ROOT)


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def test_route_is_the_identity_without_the_flag_and_bf16_rounding_with_it():
    logits = torch.randn(5, 4, device=DEV)
    b = bt.TorchBackend(DEV)
    b.spec = SPEC
    ids0, w0 = b.route(logits)
    ids1, w1 = qwen4_ops.route(logits, SPEC.top_k)
    assert torch.equal(ids0, ids1) and torch.equal(w0, w1)
    b.weights_bf16 = True
    ids2, w2 = b.route(logits)
    assert torch.equal(ids2, ids1)
    assert torch.equal(w2, w1.to(torch.bfloat16).to(torch.float32))
    assert not torch.equal(w2, w1)


def test_pool_write_dequantizes_and_requantizes_like_the_numpy_twin(art):
    backend = ab.make_quant8_backend_class()(DEV, requant=True)
    backend.spec = SPEC
    loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    try:
        words = loader.read_records([loader.record_id(0, 1)])[0]
    finally:
        loader.close()
    parts = qwen4_artifact.decode_record(SPEC, np.asarray(words))
    for requant in (False, True):
        backend.requant = requant
        buf = backend.pool_alloc(2, 0)
        backend.pool_write(buf, 1, words)
        for proj, got in zip(("gate", "up", "down"), buf[1]):
            q, s, b = parts[proj]
            want = ops.affine_values(q, s, b, SPEC.group_size)
            if requant:
                step = (want.reshape(want.shape[0], -1, ab.REQUANT_GROUP).max(-1)
                        - want.reshape(want.shape[0], -1, ab.REQUANT_GROUP).min(-1)) / 255
                want = ab.requant_groups(want)
                tol = float(step.max()) * 1.0001          # a float32 rounding tie may land one level away
            else:
                tol = 1e-6
            assert got.dtype == torch.float32 and tuple(got.shape) == want.shape
            assert float(np.abs(got.cpu().numpy() - want).max()) <= tol


def _inputs(tmp_path):
    tf = tiny_tf_sequences(tmp_path / "tf.json", SPEC)
    tiny_free_prompts(tmp_path / "free.json", SPEC)
    b0, b1 = tf["meta"]["per_sequence"]["tf-p00-off"]["block"]
    (tmp_path / "engine-tf.json").write_text(json.dumps({"status": "ok", "rows": [
        {"id": "tf-p00-off", "argmax_block": list(range(1, b1 - b0 + 1))}]}))
    (tmp_path / "engine-free.json").write_text(json.dumps({"status": "ok", "rows": [
        {"id": "free-p00-off", "gen_ids": [11, 12, 13, 14]}]}))
    return ["--tf", str(tmp_path / "tf.json"), "--free", str(tmp_path / "free.json"),
            "--engine-tf", str(tmp_path / "engine-tf.json"), "--engine-free", str(tmp_path / "engine-free.json")]


def _run(sub, art, tmp_path, monkeypatch, extra=()):
    monkeypatch.setattr(ab, "TARGET_SPECS", TINY_SPECS)
    out = tmp_path / sub
    argv = [sub, *_inputs(tmp_path), "--artifact", art["dir"], "--backend", "torch", "--out", str(out),
            "--allow-buffered", *extra]
    assert ab.main(argv, spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES) == 0
    return out


def _docs(out, names):
    return {n: json.loads((out / f"{n}.json").read_text()) for n in names}


def test_gpu_writes_four_variants_and_decode_matches_prefill_closely(art, tmp_path, monkeypatch):
    out = _run("gpu", art, tmp_path, monkeypatch)
    docs = _docs(out, ab.GPU_VARIANTS)
    for name, doc in docs.items():
        assert doc["status"] == "ok" and doc["config"]["weights_bf16"] == name.endswith("bf16w")
        assert [r["position"] for r in doc["targets"]["free-p00-off"]["rows"]] == [8, 9, 10, 11]
        assert doc["guard"]["all_ok"] and doc["device_max_reserved_bytes"] > 0
    for a, b in (("gpu-prefill", "gpu-decode"), ("gpu-prefill-bf16w", "gpu-decode-bf16w")):
        for sid in docs[a]["targets"]:
            ra, rb = docs[a]["targets"][sid]["rows"], docs[b]["targets"][sid]["rows"]
            assert max(abs(x["z1"] - y["z1"]) for x, y in zip(ra, rb)) < 0.5


def test_quant8_writes_its_variants_and_the_control(art, tmp_path, monkeypatch):
    out = _run("quant8", art, tmp_path, monkeypatch, ["--with-control"])
    docs = _docs(out, ab.QUANT8_VARIANTS + ab.CONTROL_VARIANTS)
    assert docs["quant8-prefill"]["config"]["requant"] == "g64x8" and docs["dense-decode"]["config"]["requant"] == "none"
    for doc in docs.values():
        rows = [r for t in doc["targets"].values() for r in t["rows"]]
        assert rows and all(np.isfinite(r["z1"]) and r["margin"] >= 0 for r in rows)
    # 8-bit re-quantization of a 6-bit record is a small perturbation: the margins stay within 1.0 of the control
    for mode in ("prefill", "decode"):
        for sid in docs[f"quant8-{mode}"]["targets"]:
            q, d = (docs[f"{v}-{mode}"]["targets"][sid]["rows"] for v in ("quant8", "dense"))
            assert max(abs(x["z1"] - y["z1"]) for x, y in zip(q, d)) < 1.0

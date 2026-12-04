"""Consumer-side known-answer check on the REAL Mix B artifact (plan v2 step 5, the K3.1
hardening): unpack one record straight from experts.bin through the consumer path and require
the codes, scales and biases to be bit-identical with a fresh canonical quantization of the
same bf16 source tensor.

Skips unless the artifact and the official bf16 checkpoint are mounted (the AMD host run);
never downloads anything. Model layer 4 = pool layer 1 (pool = model - 3)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from slotstream_spark.kernels import affine_ref  # noqa: E402
from slotstream_spark.model.families import STEP37  # noqa: E402
from slotstream_spark.model.families.quantize import quantize_affine_groups  # noqa: E402

EXPERTS_BIN = "/models/step-3.7-flash-mixb/experts.bin"
BF16_DIR = "/models/step-3.7-flash-bf16"
POOL_LAYER, EXPERT = 1, 7  # model layer 4, expert 7
GS = STEP37.group_size

pytestmark = pytest.mark.skipif(not os.path.exists(EXPERTS_BIN) or not os.path.isdir(BF16_DIR),
                                reason="needs the Mix B artifact and the official bf16 checkpoint mounted")


def _read_record(path: str, pool_layer: int, expert: int) -> torch.Tensor:
    rec_bytes = STEP37.expert_record.bytes_total
    offset = (pool_layer * STEP37.num_experts + expert) * rec_bytes
    data = np.fromfile(path, dtype=np.uint8, count=rec_bytes, offset=offset)
    if data.size != rec_bytes:
        raise IOError(f"short read of record at {offset}")
    return torch.from_numpy(data.copy().view(np.int32))


def _bf16_source(model_layer: int, proj: str) -> torch.Tensor:
    """[1280, 4096] bf16 slice of one expert projection from the official checkpoint."""
    index = json.load(open(os.path.join(BF16_DIR, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    candidates = (f"model.layers.{model_layer}.moe.{proj}_proj.weight",
                  f"model.layers.{model_layer}.mlp.{proj}_proj.weight",
                  f"model.layers.{model_layer}.moe.experts.{proj}_proj.weight")
    key = next((c for c in candidates if c in weight_map), None)
    if key is None:
        raise KeyError(f"no candidate weight key in the bf16 index: tried {candidates}")
    from safetensors import safe_open
    shard = os.path.join(BF16_DIR, weight_map[key])
    want_k = STEP37.hidden_size if proj != "down" else STEP37.moe_intermediate
    with safe_open(shard, framework="pt", device="cpu") as f:
        sl = f.get_slice(key)
        shape = sl.get_shape()
        tensor = sl[EXPERT, :, :] if len(shape) == 3 else sl[:, :]
    want_rows = STEP37.moe_intermediate if proj != "down" else STEP37.hidden_size
    assert tuple(tensor.shape) == (want_rows, want_k), (key, tuple(tensor.shape))
    return tensor.contiguous()


@pytest.mark.parametrize("proj,rows,k", [("gate", STEP37.moe_intermediate, STEP37.hidden_size),
                                         ("up", STEP37.moe_intermediate, STEP37.hidden_size),
                                         ("down", STEP37.hidden_size, STEP37.moe_intermediate)])
def test_record_matches_fresh_quantization(proj, rows, k):
    rec = _read_record(EXPERTS_BIN, POOL_LAYER, EXPERT)
    woff = STEP37.expert_record.piece(proj, "weight")[0] // 4
    wlen = rows * k * 6 // 32
    q_artifact = affine_ref.unpack6(rec[woff:woff + wlen].reshape(rows, k * 6 // 32))
    soff = STEP37.expert_record.piece(proj, "scales")[0] // 4
    boff = STEP37.expert_record.piece(proj, "biases")[0] // 4
    sc_artifact = rec[soff:soff + rows * (k // GS) // 2].view(torch.int16).view(torch.bfloat16).reshape(rows, k // GS)
    bi_artifact = rec[boff:boff + rows * (k // GS) // 2].view(torch.int16).view(torch.bfloat16).reshape(rows, k // GS)

    # the canonical quantizer runs on the GPU the packer used: CPU fp32 division differs by one
    # ulp on rare values and would move a handful of near-tie codes (see quantize.py)
    source = _bf16_source(POOL_LAYER + 3, proj).to("cuda")
    q_fresh, sc_fresh, bi_fresh = quantize_affine_groups(source, 6, STEP37.group_size)
    q_artifact, sc_artifact, bi_artifact = q_artifact.to("cuda"), sc_artifact.to("cuda"), bi_artifact.to("cuda")

    assert torch.equal(q_artifact, q_fresh), f"{proj}: codes differ"
    assert torch.equal(sc_artifact, sc_fresh), f"{proj}: scales differ"
    assert torch.equal(bi_artifact, bi_fresh), f"{proj}: biases differ"




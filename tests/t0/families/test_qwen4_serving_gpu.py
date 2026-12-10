"""The window GPU battery of the Qwen4 serving bench (HIP or CUDA only, never on the Mac).

The bench `decode` and `ttft` subcommands run through `TorchBackend` on the tiny fixture
artifact over tiny payloads, in both serving profiles: the phase peaks are above zero, the
timing fields are positive and finite, the guard stays green, and the full pool reads every
record once with zero evictions while the streamed pool replaces.
"""
import gc as pygc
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

import bench_qwen4 as bench  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from slotstream_spark.runtime.qwen4_engine import Qwen4Engine  # noqa: E402
from slotstream_spark.runtime.qwen4_backend_torch import TorchBackend  # noqa: E402
from slotstream_spark.model.families.qwen4_loader import Qwen4Loader  # noqa: E402
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec  # noqa: E402

SPEC = tiny_model_spec()
MEMINFO = "/proc/meminfo"
DECODE_NEW = 8


@pytest.fixture(scope="module", autouse=True)
def _neighbor_guard():
    """The explicit neighbor check and the guard preflight, before anything touches the device."""
    if smoke.torch_refusals(os.environ):
        pytest.skip("; ".join(smoke.torch_refusals(os.environ)))
    gc.neighbor_preflight(rt.DRM_ROOT)
    rt.NeighborGuard(MEMINFO, floor=pack_qwen4.DM12_FLOOR_BYTES, budget=4 << 30,
                     drm_root=rt.DRM_ROOT).preflight()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def _write_payloads(tmp_path):
    ids = {"prose-512": [1 + i % 23 for i in range(24)],
           "code-512": [2 + i % 23 for i in range(24)],
           "tool-high": [3 + i % 23 for i in range(24)]}
    decode = tmp_path / "decode.json"
    ock.write_sequences(decode, "bench-decode", ids, {"label": "gpu-battery"})
    ttft_ids = {"ttft-2048": [4 + i % 23 for i in range(24)],
                "ttft-8192": [5 + i % 23 for i in range(24)]}
    ock.write_sequences(tmp_path / "ttft.json", "bench-ttft", ttft_ids, {"label": "gpu-battery"})
    return decode


def _run(sub, name, art, out, extra):
    pygc.collect()
    torch.cuda.empty_cache()
    argv = [sub, "--artifact", art["dir"], "--backend", "torch", "--out", str(out),
            "--allow-buffered", *extra]
    kw = {"spec": SPEC, "chunk_bytes": MODEL_CHUNK_BYTES, "decode_new": DECODE_NEW, "reps": 1}
    rc = bench.main(argv, **kw) if sub == "decode" else bench.main(argv, spec=SPEC,
                                                                   chunk_bytes=MODEL_CHUNK_BYTES,
                                                                   reps=1)
    assert rc == 0
    return json.loads((Path(out) / f"{name}.json").read_text())


def _check_memory(doc):
    mem = doc["memory"]
    declared = mem["declared"]
    assert doc["status"] == "ok" and mem["guard"]["all_ok"]
    assert mem["load"]["device_max_reserved_bytes"] > 0
    assert mem["serve"]["device_max_reserved_bytes"] > 0
    assert mem["load"]["device_max_reserved_bytes"] <= declared["peak_bytes"]
    assert mem["serve"]["device_max_reserved_bytes"] <= declared["peak_bytes"]
    assert mem["guard"]["preflight_gtt_mib"] <= gc.NEIGHBOR_LIMIT_MIB
    assert doc["ledger"]["ledger_equals_loader"]


def test_full_and_streamed_pool_match_bounded_pool_on_gpu(art):
    loader = Qwen4Loader(art["dir"], SPEC, chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    seq = [1 + i % (SPEC.vocab_size - 1) for i in range(32)]
    logits = {}
    for records, group in ((3, 2), (6, SPEC.num_experts), (12, SPEC.num_experts)):
        engine = Qwen4Engine(TorchBackend("cuda"), loader, pool_records=records,
                             group_experts=group, block_m=8)
        try:
            logits[records] = np.asarray(engine.prefill(seq), dtype=np.float64)
            counters = engine.pool.counters()
            if records == 12:
                assert counters["evictions"] == 0
                assert counters["max_layer_resident"] == SPEC.num_experts
            if records == 6:
                assert counters["evictions"] > 0
        finally:
            engine.close()
    assert np.allclose(logits[12], logits[3], atol=0, rtol=0, equal_nan=False)
    assert np.allclose(logits[6], logits[3], atol=0, rtol=0, equal_nan=False)
    loader.close()


def test_bench_decode_and_ttft_on_torch_backend(art, tmp_path):
    decode = _write_payloads(tmp_path)
    full = _run("decode", "decode-full", art, tmp_path / "df",
                ["--profile", "full", "--prompts", str(decode)])
    streamed = _run("decode", "decode-streamed", art, tmp_path / "ds",
                    ["--profile", "streamed", "--prompts", str(decode)])
    ttft = _run("ttft", "ttft-ttft-2048-full", art, tmp_path / "tt",
                ["--profile", "full", "--prompt-id", "ttft-2048", "--prompts",
                 str(tmp_path / "ttft.json")])
    for doc in (full, streamed, ttft):
        _check_memory(doc)
    for prompt in full["prompts"]:
        for rep in prompt["reps"]:
            assert rep["decode_tok_s"] > 0 and np.isfinite(rep["decode_tok_s"])
            assert len(rep["greedy_ids"]) == DECODE_NEW
    assert full["pool"]["evictions"] == 0
    assert full["pool"]["record_reads"] == full["unique_records"] <= 12
    assert streamed["pool"]["evictions"] > 0
    for prompt in full["prompts"]:
        for rep, other in zip(prompt["reps"],
                              next(p for p in streamed["prompts"]
                                   if p["id"] == prompt["id"])["reps"]):
            assert rep["greedy_ids"] == other["greedy_ids"]
    for rep in ttft["reps"]:
        assert rep["ttft_s"] > 0 and np.isfinite(rep["ttft_s"])
        assert len(rep["sub_block_s"]) >= 1

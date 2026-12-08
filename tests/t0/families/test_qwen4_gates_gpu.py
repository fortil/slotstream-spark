"""The window GPU battery of the three Qwen4 gates (HIP or CUDA only, never on the Mac).

The three engine subcommands run through `TorchBackend` on the tiny fixture artifact over the
tiny payloads: the quality scorer, the teacher-forced tool-calling half and the free-run half.
The battery asserts what only a device can show: the phase peaks are above zero (so the marks
read the allocator), they stay inside the declared phases, the host drop stays inside the declared
peak, and one probe prints how the unified-memory driver accounts a 1 GiB allocation.
"""
import gc as pygc
import json
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cuda
torch = pytest.importorskip("torch")
pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import gate_quality_qwen4 as gq  # noqa: E402
import gate_toolcall_qwen4 as gt  # noqa: E402
import qwen4_gate_common as gc  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402
from slotstream_spark.model.families import pack_qwen4  # noqa: E402
from slotstream_spark.runtime import qwen4_runtime as rt  # noqa: E402
from synth_qwen4_ckpt import tiny_free_prompts, tiny_quality_sequences, tiny_tf_sequences  # noqa: E402
from synth_qwen4_model import MODEL_CHUNK_BYTES, model_artifact, tiny_model_spec  # noqa: E402

SPEC = tiny_model_spec()
MEMINFO = "/proc/meminfo"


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


def _run(main, sub, name, art, out, extra):
    pygc.collect()
    torch.cuda.empty_cache()
    rc = main([sub, "--artifact", art["dir"], "--backend", "torch", "--out", str(out),
               "--allow-buffered", *extra], spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES)
    assert rc == 0
    return json.loads((Path(out) / f"{name}.json").read_text())


def _check_memory(doc):
    mem = doc["memory"]
    declared = mem["declared"]
    assert doc["status"] == "ok" and mem["guard"]["all_ok"]
    assert mem["load"]["device_max_reserved_bytes"] > 0
    assert mem["serve"]["device_max_reserved_bytes"] > 0
    assert mem["load"]["host_hwm_bytes"] <= declared["load_phase"]
    assert mem["serve"]["device_max_reserved_bytes"] <= declared["serve_phase"]
    frees = [r["host"]["free_bytes"] for r in doc["rows"]] + [mem["guard"]["min_free_bytes"]]
    assert mem["guard"]["preflight_free_bytes"] - min(frees) <= declared["peak_bytes"]
    assert mem["guard"]["preflight_gtt_mib"] <= gc.NEIGHBOR_LIMIT_MIB
    assert doc["ledger"]["ledger_equals_loader"]


def test_quality_engine_on_the_torch_backend(art, tmp_path):
    tiny_quality_sequences(tmp_path / "seq.json")
    doc = _run(gq.main, "engine", "engine-quality", art, tmp_path / "q", ["--sequences", str(tmp_path / "seq.json")])
    _check_memory(doc)
    assert all(r["nll_sum"] == r["nll_sum"] and abs(r["nll_sum"]) < 1e9 for r in doc["rows"])


def test_toolcall_engine_halves_on_the_torch_backend(art, tmp_path):
    tiny_tf_sequences(tmp_path / "tf.json")
    prompts = tiny_free_prompts(tmp_path / "free.json")
    tf = _run(gt.main, "engine-tf", "engine-tf", art, tmp_path / "tf", ["--sequences", str(tmp_path / "tf.json")])
    _check_memory(tf)
    assert all(r["nll_sum"] == r["nll_sum"] for r in tf["rows"])
    free = _run(gt.main, "engine-free", "engine-free", art, tmp_path / "free", ["--prompts", str(tmp_path / "free.json")])
    _check_memory(free)
    stop, max_new = set(prompts["meta"]["stop_ids"]), prompts["meta"]["max_new"]
    assert all(r["stopped_on"] in stop or r["new_tokens"] == max_new for r in free["rows"])


def test_uma_probe_one_gib_allocation(capsys):
    """How the driver accounts a 1 GiB device tensor. Only the GTT delta is asserted: the guard
    reads GTT. The RSS and MemAvailable deltas are INFO (does `VmHWM` count device memory?)."""
    torch.cuda.synchronize()
    before = {"status": gc.read_status(), "free": pack_qwen4.read_mem_available(MEMINFO),
              "gtt": rt.gtt_used_mib(rt.DRM_ROOT)}
    block = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    block.fill_(1)
    torch.cuda.synchronize()
    after = {"status": gc.read_status(), "free": pack_qwen4.read_mem_available(MEMINFO),
             "gtt": rt.gtt_used_mib(rt.DRM_ROOT)}
    probe = {"vm_rss_delta_bytes": after["status"]["vm_rss"] - before["status"]["vm_rss"],
             "vm_hwm_delta_bytes": after["status"]["vm_hwm"] - before["status"]["vm_hwm"],
             "mem_available_delta_bytes": after["free"] - before["free"],
             "gtt_delta_mib": after["gtt"] - before["gtt"]}
    with capsys.disabled():
        print("UMA-PROBE " + json.dumps(probe), flush=True)
    del block
    assert probe["gtt_delta_mib"] >= 900

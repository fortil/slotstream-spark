"""Parity harness tests on the stub oracle: faithful pass, localised defects, gates, exits.

The stub oracle IS the engine, so the faithful pair passes by construction and every
injected defect must fail at the layer where it was injected. What the tests really buy is
the rule's reach: the design gate on a non-separable control, the strict tier over the bf16
norm fold, the shift calibration around L_k, and the exit codes.
"""
import contextlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.families import qwen4_parity, qwen4_ref_ops
from synth_qwen4 import bf16_bits, bf16_to_f32
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact
from stub_qwen4_oracle import SwappedExperts, ZeroTable, stub_dump

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


@pytest.fixture(scope="module")
def faithful(art, tmp_path_factory):
    """The faithful bf16 dump, fp32 dump and one swap control per tiny layer."""
    root = tmp_path_factory.mktemp("faithful")
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16")
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32")
    controls = [stub_dump(art, MODEL_PROMPT, root / f"swap{l}", dtype="bfloat16",
                          weights_cls=type("S", (SwappedExperts,), {"SWAP": (l, 0, 1)}),
                          control={"kind": "swap", "layer": l, "experts": [0, 1]})
                for l in range(art["spec"].num_layers)]
    return {"bf16": bf16, "fp32": fp32, "controls": controls}


def test_faithful_stub_passes(art, faithful, tmp_path):
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], faithful["fp32"], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 0, report.get("error")
    assert report["verdict"] == "PASS"
    checkpoints = report["limits"]["checkpoints"]
    assert all(v["spread"] > 0.0 for v in checkpoints.values())
    assert all(v["e"] <= 1e-6 for v in report["checkpoints"].values()), \
        {k: v["e"] for k, v in report["checkpoints"].items()}
    assert report["first_failure"] is None


def test_zero_distance_control_trips_the_design_gate(art, faithful, tmp_path):
    root = tmp_path / "fake-control"
    fake = stub_dump(art, MODEL_PROMPT, root, dtype="bfloat16",
                     control={"kind": "swap", "layer": 0, "experts": [0, 1]})
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], faithful["fp32"], [fake],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 1
    assert report["verdict"] == "DESIGN_GATE_FAILED"
    assert "layer 0" in report["error"] and "stop and ask" in report["error"]


def test_shift_below_and_above_the_limit(art, faithful, tmp_path_factory):
    _, probe = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], faithful["fp32"], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    limit_1 = probe["limits"]["checkpoints"]["1"]["limit"]
    root = tmp_path_factory.mktemp("shift")
    small = (stub_dump(art, MODEL_PROMPT, root / "bf-small", dtype="bfloat16", shift=(1, 0.25 * limit_1)),
             stub_dump(art, MODEL_PROMPT, root / "fp-small", dtype="float32", shift=(1, 0.25 * limit_1)))
    code, report = qwen4_parity.run_compare(
        art["dir"], small[0], small[1], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 0 and report["verdict"] == "PASS", report.get("error")
    big = (stub_dump(art, MODEL_PROMPT, root / "bf-big", dtype="bfloat16", shift=(1, 3.0 * limit_1)),
           stub_dump(art, MODEL_PROMPT, root / "fp-big", dtype="float32", shift=(1, 3.0 * limit_1)))
    code, report = qwen4_parity.run_compare(
        art["dir"], big[0], big[1], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["first_failure"] == 1


def test_zero_table_fails_first_at_the_ple_layer(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("zero-table")
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16", weights_cls=ZeroTable)
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32", weights_cls=ZeroTable)
    controls = [stub_dump(art, MODEL_PROMPT, root / f"swap{l}", dtype="bfloat16",
                          weights_cls=type("S", (SwappedExperts,), {"SWAP": (l, 0, 1)}),
                          control={"kind": "swap", "layer": l, "experts": [0, 1]})
                for l in range(art["spec"].num_layers)]
    code, report = qwen4_parity.run_compare(
        art["dir"], bf16, fp32, controls,
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["first_failure"] == 1, "the PLE layer must fail first"
    assert report["checkpoints"]["0"]["pass"], "layer 0 has no table and must pass"


def test_swapped_engine_fails_first_at_its_layer(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("swap-engine")
    swap_cls = type("S", (SwappedExperts,), {"SWAP": (2, 0, 1)})
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16", weights_cls=swap_cls)
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32", weights_cls=swap_cls)
    # the controls swap a DIFFERENT pair than the oracle dumps carry, so the design gate
    # measures a wrong expert the dumps do not already contain
    controls = [stub_dump(art, MODEL_PROMPT, root / f"swap{l}", dtype="bfloat16",
                          weights_cls=type("S", (SwappedExperts,), {"SWAP": (l, 1, 2)}),
                          control={"kind": "swap", "layer": l, "experts": [1, 2]})
                for l in range(art["spec"].num_layers)]
    code, report = qwen4_parity.run_compare(
        art["dir"], bf16, fp32, controls,
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 1 and report["verdict"] == "FAIL", report.get("error")
    assert report["first_failure"] == 2


def test_strict_tier_rejects_the_bf16_fold(art, faithful, tmp_path_factory):
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], faithful["fp32"], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True, strict_fp32=1e-4)
    assert code == 0 and report["verdict"] == "PASS"
    assert report["strict"]["pass"] is True

    @contextlib.contextmanager
    def bf16_fold():
        original = qwen4_ref_ops.fold_norm

        def folded(bits):
            w = original(bits)
            return bf16_to_f32(bf16_bits(w.astype(np.float32))).astype(np.float64)

        qwen4_ref_ops.fold_norm = folded
        try:
            yield
        finally:
            qwen4_ref_ops.fold_norm = original

    root = tmp_path_factory.mktemp("bf16-fold")
    bf16 = stub_dump(art, MODEL_PROMPT, root / "bf16", dtype="bfloat16", patch=bf16_fold)
    fp32 = stub_dump(art, MODEL_PROMPT, root / "fp32", dtype="float32", patch=bf16_fold)
    code, report = qwen4_parity.run_compare(
        art["dir"], bf16, fp32, faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True, strict_fp32=1e-4)
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["strict"]["pass"] is False
    print(f"bf16-fold pair default-tier verdict: {report['verdict']} "
          f"first_failure={report['first_failure']} "
          f"worst_e={max(v['e'] for v in report['checkpoints'].values()):.3e}")


def test_incremental_mode(art, tmp_path_factory):
    root = tmp_path_factory.mktemp("incremental")
    ids, prefix = MODEL_PROMPT, 5
    bf16 = stub_dump(art, ids, root / "bf16", dtype="bfloat16", mode="incremental", prefix=prefix)
    fp32 = stub_dump(art, ids, root / "fp32", dtype="float32", mode="incremental", prefix=prefix)
    code, report = qwen4_parity.run_compare(
        art["dir"], bf16, fp32, [],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 0 and report["verdict"] == "PASS", report.get("error")
    zero_bf16 = stub_dump(art, ids, root / "zero-bf16", dtype="bfloat16",
                          mode="incremental", prefix=prefix, weights_cls=ZeroTable)
    zero_fp32 = stub_dump(art, ids, root / "zero-fp32", dtype="float32",
                          mode="incremental", prefix=prefix, weights_cls=ZeroTable)
    code, report = qwen4_parity.run_compare(
        art["dir"], zero_bf16, zero_fp32, [],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 1 and report["verdict"] == "FAIL"
    assert report["first_failure"] == "logits"


def test_input_errors_exit_two(art, faithful, tmp_path, tmp_path_factory):
    # different ids between the bf16 and fp32 dumps
    root = tmp_path / "ids"
    other_ids = MODEL_PROMPT[:-1]
    bf16 = stub_dump(art, other_ids, root / "bf16", dtype="bfloat16")
    code, report = qwen4_parity.run_compare(
        art["dir"], bf16, faithful["fp32"], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 2 and report["verdict"] == "INPUT_ERROR"

    # an artifact_manifest_sha256 of another artifact
    other_art = tmp_path_factory.mktemp("other-artifact") / "artifact"
    other_art.mkdir()
    import json
    import hashlib
    src = Path(art["dir"])
    for name in ("experts.bin", "residents.safetensors", "ngram.bin"):
        (other_art / name).write_bytes((src / name).read_bytes())
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["info"] = {"note": "another artifact"}
    (other_art / "manifest.json").write_text(json.dumps(manifest))
    foreign = stub_dump({"dir": str(other_art), "spec": art["spec"]}, MODEL_PROMPT,
                        tmp_path / "foreign", dtype="float32")
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], foreign, faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 2 and "artifact_manifest_sha256" in report["error"]

    # a float32 dump in the bf16 slot
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["fp32"], faithful["fp32"], faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 2 and "dtype" in report["error"]

    # no control in teacher_forced
    code, report = qwen4_parity.run_compare(
        art["dir"], faithful["bf16"], faithful["fp32"], [],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 2 and "control" in report["error"]

    # an incremental comparison with a control
    root2 = tmp_path_factory.mktemp("inc2")
    inc_bf16 = stub_dump(art, MODEL_PROMPT, root2 / "bf16", dtype="bfloat16",
                         mode="incremental", prefix=5)
    inc_fp32 = stub_dump(art, MODEL_PROMPT, root2 / "fp32", dtype="float32",
                         mode="incremental", prefix=5)
    code, report = qwen4_parity.run_compare(
        art["dir"], inc_bf16, inc_fp32, faithful["controls"],
        spec=art["spec"], chunk_bytes=MODEL_CHUNK_BYTES, allow_buffered=True)
    assert code == 2 and "incremental" in report["error"]


def test_stub_and_parity_import_with_torch_blocked():
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['torch'] = None; "
         "import slotstream_spark.model.families.qwen4_parity; "
         "import stub_qwen4_oracle"],
        cwd=ROOT, capture_output=True, text=True,
        env={**sys.modules.get("os").environ, "PYTHONPATH": str(ROOT / "tests" / "t0" / "families")})
    assert proc.returncode == 0, proc.stderr

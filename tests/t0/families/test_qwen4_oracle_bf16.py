"""The bf16 oracle CLI. On the Mac: the plan, the refusals without torch and the import guard.
In the container (opt-in with QWEN4_ORACLE_E2E=1 on transformers 5.26.0): the layer-streamed
scorer against a full forward, the two-file sweep, generation against the full-forward argmax,
resume, the offline variables and the int64 buffers kept as buffers."""
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.model.mlx_ckpt import Checkpoint
from synth_qwen4_ckpt import (model_checkpoint, tiny_free_prompts, tiny_quality_sequences,
                              tiny_tf_sequences, write_model_checkpoint)
from synth_qwen4_model import tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import oracle_bf16_qwen4 as tool  # noqa: E402
import qwen4_oracle_ckpt as ock  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return model_checkpoint(tmp_path_factory)


def _host_files(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 1 kB\nMemAvailable: {64 * GIB // 1024} kB\n")
    dev = tmp_path / "drm" / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(1000 << 20))
    oom = tmp_path / "oom"
    oom.write_text("0")
    return ["--meminfo", str(meminfo), "--drm-root", str(tmp_path / "drm"), "--oom-path", str(oom)]


# --- Mac tests -------------------------------------------------------------------------------
def test_importing_the_tool_pulls_in_no_torch_or_transformers():
    tree = ast.parse((ROOT / "tools/amd/oracle_bf16_qwen4.py").read_text())
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top.append(node.module.split(".")[0])
    assert "torch" not in top and "transformers" not in top


def test_plan_equals_score_plan_and_keeps_host_out_of_device(ckpt, tmp_path, capsys):
    f1, f2 = tmp_path / "q.json", tmp_path / "t.json"
    p1 = tiny_quality_sequences(f1)
    p2 = tiny_tf_sequences(f2)
    assert tool.main(["plan", "--checkpoint", ckpt["dir"], "--sequences", str(f1), str(f2),
                      "--allow-buffered"], spec=SPEC) == 0
    got = json.loads(capsys.readouterr().out)
    oc = ock.map_checkpoint(Checkpoint(ckpt["dir"], allow_buffered=True), SPEC)
    lengths = [len(i) for p in (p1, p2) for i in p["sequences"].values()]
    want = ock.score_plan(oc, SPEC, lengths)
    assert got["score"] == want and got["sequences"] == len(lengths)
    assert got["score"]["need_bytes"] == want["host_bytes"] + want["device_bytes"]
    assert got["score"]["device_bytes"] < got["score"]["need_bytes"]
    assert got["score"]["hidden_store_bytes"] == want["host_bytes"] > 0
    assert got["generate"] == ock.generate_plan(oc, SPEC)
    assert got["guard_min_mem_available_score"] == (12 << 30) + want["need_bytes"]
    assert got["guard_min_mem_available_generate"] == (12 << 30) + (6 << 30)
    assert got["neighbor_limit_mib"] == 39_612


def test_plan_refuses_a_bad_payload(ckpt, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert tool.main(["plan", "--checkpoint", ckpt["dir"], "--sequences", str(bad),
                      "--allow-buffered"], spec=SPEC) == 2


@pytest.mark.parametrize("sub", ["score", "generate"])
def test_score_and_generate_exit_2_without_torch(sub, ckpt, tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    for key in tool.OFFLINE_ENV:
        monkeypatch.setenv(key, "0")      # registers the restore of what the tool sets
    f = tmp_path / "p.json"
    tiny_free_prompts(f)
    argv = [sub, "--checkpoint", ckpt["dir"], "--out", str(tmp_path / "out"), "--allow-buffered",
            *_host_files(tmp_path)]
    argv += ["--sequences", str(f)] if sub == "score" else ["--prompts", str(f)]
    assert tool.main(argv, spec=SPEC) == 2
    assert tool.STACK_MESSAGE in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_offline_variables_are_set_not_defaulted(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    for key in tool.OFFLINE_ENV:
        monkeypatch.setenv(key, "0")
    with pytest.raises(tool.Refused):
        tool.import_stack()
    assert all(os.environ[k] == "1" for k in tool.OFFLINE_ENV)


# --- container tests (opt-in) ------------------------------------------------------------------
@pytest.fixture(scope="module")
def stack():
    pytest.importorskip("torch", reason="the oracle needs torch, container only")
    transformers = pytest.importorskip("transformers",
                                       reason="the oracle needs transformers, container only")
    if transformers.__version__ != "5.26.0":
        pytest.skip(f"the oracle pins transformers 5.26.0, installed {transformers.__version__}")
    if os.environ.get("QWEN4_ORACLE_E2E") != "1":
        pytest.skip("declared only: set QWEN4_ORACLE_E2E=1 on the 5.26.0 container to run")
    return tool.import_stack()


def _reference_model(stack, directory, device="cpu"):
    """A full model from the checkpoint, the table included, built without the tool's row gather."""
    torch = stack["torch"]
    oc = ock.map_checkpoint(Checkpoint(directory, allow_buffered=True), SPEC)
    config = stack["TextConfig"](**tool.qwen4_oracle_map.hf_text_config(SPEC))
    config._attn_implementation = "eager"
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = stack["ForCausalLM"](config)
    finally:
        torch.set_default_dtype(previous)
    state = {n: tool.bits_to_tensor(torch, np.array(ock.memmap(oc.root, i)), i.dtype)
             for n, i in oc.tensors.items()}
    table = np.concatenate([np.array(ock.memmap(oc.root, s)) for s in oc.shards])
    state[tool.qwen4_oracle_map.table_oracle_name(SPEC)] = tool.bf16_from_bits(torch, table)
    model.load_state_dict(state, strict=True, assign=True)
    tool.rebuild_rope(torch, model)
    return model.to(device).eval()


def _reference_rows(stack, model, ids, device="cpu"):
    torch = stack["torch"]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0].float()
    logp = torch.log_softmax(logits[:-1], dim=-1)
    target = torch.tensor(ids[1:], device=device)
    nll = -logp.gather(1, target[:, None])[:, 0]
    return logits, nll.cpu().numpy(), logits[:-1].argmax(-1).cpu().numpy()


def _run_score(tmp_path, directory, files, out, device="cpu"):
    argv = ["score", "--checkpoint", directory, "--sequences", *map(str, files), "--out", str(out),
            "--device", device, "--allow-buffered", *_host_files(tmp_path)]
    return tool.main(argv, spec=SPEC)


def test_binding_leaves_no_meta_tensor_and_keeps_buffers(stack, ckpt):
    oc = ock.map_checkpoint(Checkpoint(ckpt["dir"], allow_buffered=True), SPEC)
    model = tool.load_generation_model(stack, SPEC, oc)
    params, buffers = dict(model.named_parameters()), dict(model.named_buffers())
    assert not any(t.device.type == "meta" for t in list(params.values()) + list(buffers.values()))
    for suffix in ock.HASH_BUFFERS:
        name = f"model.layers.{SPEC.ple_layer}.ple.ple_embedding.{suffix}"
        assert name in buffers and name not in params and buffers[name].dtype == stack["torch"].int64
    assert not model.training and not any(p.requires_grad for p in params.values())


def test_score_on_cpu_equals_a_full_forward(stack, ckpt, tmp_path):
    f = tmp_path / "q.json"
    payload = tiny_quality_sequences(f)
    out = tmp_path / "out"
    assert _run_score(tmp_path, ckpt["dir"], [f], out) == 0
    rows = ock.read_score(out, payload)
    model = _reference_model(stack, ckpt["dir"])
    for (nll, arg), ids in zip(rows, payload["sequences"].values()):
        _, want_nll, want_arg = _reference_rows(stack, model, ids)
        assert np.array_equal(nll, want_nll.astype(np.float32))
        assert np.array_equal(arg, want_arg.astype(np.int32))
    meta = json.loads((out / f"score-{payload['sha256'][:12]}" / "score.json").read_text())["meta"]
    assert meta["offline_env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert all(os.environ[k] == "1" for k in tool.OFFLINE_ENV)


def test_two_files_one_sweep_and_a_second_run_is_refused(stack, ckpt, tmp_path):
    f1, f2 = tmp_path / "q.json", tmp_path / "t.json"
    p1, p2 = tiny_quality_sequences(f1), tiny_tf_sequences(f2)
    out = tmp_path / "out"
    assert _run_score(tmp_path, ckpt["dir"], [f1, f2], out) == 0
    assert len(list(out.glob("score-*"))) == 2
    assert len(ock.read_score(out, p1)) == 3 and len(ock.read_score(out, p2)) == 2
    assert _run_score(tmp_path, ckpt["dir"], [f1, f2], out) == 2
    (out / f"score-{p1['sha256'][:12]}").rename(tmp_path / "moved")
    assert _run_score(tmp_path, ckpt["dir"], [f1, f2], out) == 2      # the other one still exists


def test_generate_equals_the_full_forward_argmax_and_resumes(stack, ckpt, tmp_path):
    torch = stack["torch"]
    f = tmp_path / "p.json"
    payload = tiny_free_prompts(f)
    out = tmp_path / "gen"
    argv = ["generate", "--checkpoint", ckpt["dir"], "--prompts", str(f), "--out", str(out),
            "--threads", "2", "--allow-buffered", *_host_files(tmp_path)]
    import q7_qsa_tile as q7
    if not q7.versions_match(q7.expected_versions((ROOT / "requirements-amd.lock").read_text()))[0]:
        pytest.skip("generate needs the image's locked torch and triton")
    assert tool.main(argv, spec=SPEC) == 0
    done = json.loads((out / "generate.json").read_text())
    assert done["generated"] == 2 and done["skipped"] == 0
    gens = ock.read_generations(out, payload)
    model = _reference_model(stack, ckpt["dir"])
    for sid, ids in payload["sequences"].items():
        gen = gens[sid]["gen_ids"]
        full = ids + gen[:-1]
        with torch.no_grad():
            res = model(input_ids=torch.tensor([full]), use_cache=False)
        assert not res.logits.requires_grad
        want = res.logits[0, len(ids) - 1:].float().argmax(-1).tolist()
        assert want == gen
    assert tool.main(argv, spec=SPEC) == 0
    again = json.loads((out / "generate.json").read_text())
    assert again["generated"] == 0 and again["skipped"] == 2


def test_cuda_score_against_a_full_forward_with_a_corrupted_control(stack, ckpt, tmp_path):
    torch = stack["torch"]
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
        pytest.skip("needs the HIP device")
    f = tmp_path / "q.json"
    payload = tiny_quality_sequences(f)
    out = tmp_path / "out"
    assert _run_score(tmp_path, ckpt["dir"], [f], out, device="cuda") == 0
    rows = ock.read_score(out, payload)
    model = _reference_model(stack, ckpt["dir"], device="cuda")
    for (nll, arg), ids in zip(rows, payload["sequences"].values()):
        logits, want_nll, want_arg = _reference_rows(stack, model, ids, device="cuda")
        top2 = logits[:-1].topk(2, dim=-1).values
        sure = ((top2[:, 0] - top2[:, 1]) > 0.05).cpu().numpy()
        assert np.array_equal(arg[sure], want_arg[sure])
        assert np.abs(nll - want_nll).max() <= 0.05
    # positive control: another seed's weights against the same reference must differ
    other = write_model_checkpoint(tmp_path / "other", SPEC, seed=1)
    out2 = tmp_path / "out2"
    assert _run_score(tmp_path, other["dir"], [f], out2, device="cuda") == 0
    differs = False
    for (nll, arg), ids in zip(ock.read_score(out2, payload), payload["sequences"].values()):
        _, want_nll, want_arg = _reference_rows(stack, model, ids, device="cuda")
        differs |= bool((arg != want_arg).any() or np.abs(nll - want_nll).max() > 0.5)
    assert differs

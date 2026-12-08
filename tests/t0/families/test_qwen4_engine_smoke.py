"""The window smoke tool on the tiny fixture: the whole chain runs on the Mac with the numpy twin.

Every call is an in-process `main(...)` with torch blocked, the gfx1151 tuning key, the tiny
spec and a fake meminfo and `--drm-root` tree. The chain is engine twice (tile 8, then tile 16
with `--teacher-from`), reference, judge and record. Corrupted copies prove the judge fails
where it must, the guards prove exits 75 and 76 leave a `verdict.json`, and the privacy and
timing scans run over every file the chain writes.
"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from slotstream_spark.kernels import layout
from slotstream_spark.model.families import pack_qwen4
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.runtime import qwen4_backend_np as bnp
from slotstream_spark.runtime import qwen4_runtime as rt
from synth_qwen4_model import MODEL_CHUNK_BYTES, MODEL_PROMPT, model_artifact, tiny_model_spec

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "amd"))
sys.path.insert(0, str(ROOT / "tools"))

import db_check  # noqa: E402
import docs_check  # noqa: E402
import smoke_qwen4_engine as smoke  # noqa: E402

SPEC = tiny_model_spec()
GIB = 1 << 30
CAPTURE_FILES = ("env.json", "engine-m8.json", "engine-m16.json", "reference.json",
                 "smoke-summary.json", "verdict.json")
KEY_BANS = ("time", "second", "_ms", "_us", "latency", "throughput", "tok_s", "elapsed",
            "duration", "wall", "t_model", "ttft", "gb_s", "gbs", "tflops", "fps")
UNIT = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s?(?:tok/s|tokens/s|GB/s|MB/s|ms|us|TFLOPS|fps)\b")
WORDS = re.compile(r"TTFT|t_model|latency|throughput|elapsed|duration", re.IGNORECASE)
ABS_PATH = re.compile(r"(?<![\w.])/(?:tmp|private|var|Users|home|Volumes|opt|mnt)/")


@pytest.fixture(scope="module", autouse=True)
def _env():
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "torch", None)
    mp.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    return model_artifact(tmp_path_factory)


def _meminfo(tmp_path, gib, name="meminfo"):
    path = tmp_path / name
    path.write_text(f"MemTotal: 1 kB\nMemAvailable: {int(gib * GIB) // 1024} kB\n")
    return str(path)


def _drm(tmp_path, mib, name="drm"):
    dev = tmp_path / name / "card0" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_gtt_used").write_text(str(mib << 20))
    return str(tmp_path / name)


def _run(argv):
    return smoke.main([str(a) for a in argv], spec=SPEC, chunk_bytes=MODEL_CHUNK_BYTES)


def _engine_args(art, root, block_m, *extra, new_tokens=4, mem=None, drm=None, prompt=None):
    return ["engine", "--artifact", art["dir"], "--out", root / "out", "--arrays", root / "arrays",
            "--backend", "twin", "--block-m", block_m, "--new-tokens", new_tokens,
            "--pool-records", 3, "--group-experts", 3, "--prompt-ids", prompt,
            "--meminfo", mem, "--drm-root", drm, "--allow-buffered", *extra]


def _setup(tmp_path_factory, name):
    root = tmp_path_factory.mktemp(name)
    prompt = root / "prompt.json"
    prompt.write_text(json.dumps(MODEL_PROMPT))
    return {"root": root, "prompt": prompt, "mem": _meminfo(root, 200),
            "drm": _drm(root, 1000)}


def _chain(art, ctx, tiles, new_tokens):
    root, kw = ctx["root"], {"mem": ctx["mem"], "drm": ctx["drm"], "prompt": ctx["prompt"],
                             "new_tokens": new_tokens}
    first, second = tiles
    assert _run(_engine_args(art, root, first, **kw)) == 0
    assert _run(_engine_args(art, root, second, "--no-verify", "--teacher-from",
                             root / "out" / f"engine-m{first}.json", **kw)) == 0
    assert _run(["reference", "--artifact", art["dir"], "--out", root / "out", "--arrays",
                 root / "arrays", "--meminfo", ctx["mem"], "--drm-root", ctx["drm"],
                 "--allow-buffered", "--no-verify"]) == 0
    assert _run(["judge", "--out", root / "out", "--arrays", root / "arrays"]) == 0
    return root


@pytest.fixture(scope="module")
def chain(art, tmp_path_factory):
    ctx = _setup(tmp_path_factory, "chain8")
    ctx["root"] = _chain(art, ctx, (8, 16), 8)
    return ctx


@pytest.fixture(scope="module")
def chain_small_tiles(art, tmp_path_factory):
    ctx = _setup(tmp_path_factory, "chain2")
    _chain(art, ctx, (2, 16), 4)
    return ctx


def _copy(ctx, tmp_path, name="copy"):
    dest = tmp_path / name
    shutil.copytree(ctx["root"] / "out", dest / "out")
    shutil.copytree(ctx["root"] / "arrays", dest / "arrays")
    return dest


def _json(path):
    return json.loads(Path(path).read_text())


# --- (a) plan ------------------------------------------------------------------------------------
def test_plan_prints_the_declared_budget(capsys):
    assert smoke.main(["plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["budget"]["peak_bytes"] == 39_723_196_416
    assert plan["budget"]["serve_phase"] == 28_763_044_376
    assert plan["guard_min_mem_available"] == 52_608_098_304
    assert plan["q7_variants"] == [8, 16]
    assert plan["top1_min"] == pytest.approx(0.889763779527559)  # [logits] top1_min, not top1_floor
    assert plan["top1_min"] != 0.85
    assert 16 <= plan["prompt"]["count"] <= 24
    assert plan["neighbor_gtt_limit_mib"] == 59_910  # baseline + slack + own device


# --- (b) the twin rehearsal ----------------------------------------------------------------------
def test_twin_rehearsal_chain_passes(chain):
    out = chain["root"] / "out"
    assert 8 not in layout.q7_variants(SPEC), "the tiny q7 variants are (2, 16)"
    verdict = _json(out / "verdict.json")
    assert verdict["rc"] == 0 and verdict["verdict"] == "PASS"
    summary = _json(out / "smoke-summary.json")
    assert [t["block_m"] for t in summary["tiles"]] == [8, 16]
    assert all(t["status"] == "ok" for t in summary["tiles"])
    assert "tf_gen_top1" in summary["tiles"][1]["checks"]
    assert all("kl_gen" in t["checks"] and t["checks"]["kl_gen"]["ok"] for t in summary["tiles"])
    assert summary["p0"] == pytest.approx(1 - smoke.TOP1_MIN)
    assert summary["kl_max_ceiling_nats"] == 1.5
    assert _json(out / "env.json")["mode"] == "twin"


def test_tiles_two_and_sixteen_pass_too(chain_small_tiles):
    out = chain_small_tiles["root"] / "out"
    assert _json(out / "verdict.json")["verdict"] == "PASS"
    assert [t["block_m"] for t in _json(out / "smoke-summary.json")["tiles"]] == [2, 16]


def _flip(path, rows):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    for r in rows:
        row = data["gen_logits"][r]
        row[(int(np.argmax(row)) + 1) % row.shape[0]] = row.max() + 1.0
    np.savez(path, **data)


def _diverge(ctx, tmp_path, art, flipped_rows, name):
    dest = _copy(ctx, tmp_path, name)
    info = _json(dest / "out" / "engine-m16.json")
    info["greedy"][-1] = (info["greedy"][-1] + 1) % SPEC.vocab_size
    (dest / "out" / "engine-m16.json").write_text(json.dumps(info))
    _flip(dest / "arrays" / "engine-m16.npz", flipped_rows)
    assert _run(["reference", "--artifact", art["dir"], "--out", dest / "out", "--arrays",
                 dest / "arrays", "--meminfo", ctx["mem"], "--drm-root", ctx["drm"],
                 "--allow-buffered", "--no-verify"]) == 0
    assert (dest / "arrays" / "reference-m16.npz").exists()
    assert _json(dest / "out" / "reference.json")["tile_arrays"]["16"] == "reference-m16.npz"
    return dest


def test_binomial_tail_is_exact():
    p0 = smoke.P0
    assert smoke.binomial_tail(0, 8, p0) == 1.0
    assert smoke.binomial_tail(8, 8, p0) == pytest.approx(p0 ** 8)
    assert smoke.binomial_tail(1, 8, p0) == pytest.approx(1 - (1 - p0) ** 8)
    # with n = 8 and p0 = 1 - top1_min: three failures are plausible noise, four are not
    assert smoke.binomial_tail(3, 8, p0) >= smoke.TAIL_MIN > smoke.binomial_tail(4, 8, p0)


def test_divergent_tiles_ties_pass_until_the_tail_is_rare(chain, art, tmp_path):
    one = _diverge(chain, tmp_path, art, [7], "one")
    assert _run(["judge", "--out", one / "out", "--arrays", one / "arrays"]) == 0
    tile = next(t for t in _json(one / "out" / "smoke-summary.json")["tiles"]
                if t["block_m"] == 16)
    assert tile["checks"]["greedy_top1"]["value"] == pytest.approx(7 / 8)
    assert tile["checks"]["greedy_top1"]["fails"] == 1
    three = _diverge(chain, tmp_path, art, [7, 6, 5], "three")
    assert _run(["judge", "--out", three / "out", "--arrays", three / "arrays"]) == 0
    four = _diverge(chain, tmp_path, art, [7, 6, 5, 4], "four")
    assert _run(["judge", "--out", four / "out", "--arrays", four / "arrays"]) == 1
    failure = _json(four / "out" / "verdict.json")["first_failure"]
    assert "tile 16" in failure and "greedy_top1" in failure
    assert "kl_gen" not in failure, "these flips leave the KL far under the ceiling"


# --- (c) corrupted arrays ----------------------------------------------------------------------------
def test_judge_fails_on_rolled_teacher_forced_logits(chain, tmp_path):
    dest = _copy(chain, tmp_path)
    path = dest / "arrays" / "engine-m8.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    data["tf_logits"] = np.roll(data["tf_logits"], 1, axis=0)
    np.savez(path, **data)
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 1
    failure = _json(dest / "out" / "verdict.json")["first_failure"]
    assert "tile 8" in failure and "tf_top1" in failure
    # kl_gen reads gen_logits, which this corruption leaves alone
    tile = next(t for t in _json(dest / "out" / "smoke-summary.json")["tiles"]
                if t["block_m"] == 8)
    assert tile["checks"]["kl_gen"]["ok"]
    assert not tile["checks"]["tf_top1"]["ok"] and tile["checks"]["tf_top1"]["tail"] < smoke.TAIL_MIN


def test_judge_fails_on_a_decode_style_gen_logits_corruption(chain, tmp_path):
    dest = _copy(chain, tmp_path)
    path = dest / "arrays" / "engine-m8.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    # one decode step whose logits put a large spike on a wrong token: one argmax miss of 8
    # stays inside the binomial tail, so the KL ceiling is the only bar that can catch it
    row = data["gen_logits"][5]
    row[(int(np.argmax(row)) + 1) % row.shape[0]] = row.max() + 20.0
    np.savez(path, **data)
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 1
    verdict = _json(dest / "out" / "verdict.json")
    assert "tile 8" in verdict["first_failure"] and "kl_gen" in verdict["first_failure"]
    assert "greedy_top1" not in verdict["first_failure"]
    tile = next(t for t in _json(dest / "out" / "smoke-summary.json")["tiles"]
                if t["block_m"] == 8)
    assert tile["checks"]["kl_gen"]["value"] > smoke.KL_MAX
    assert tile["checks"]["greedy_top1"]["ok"]


# --- tile statuses --------------------------------------------------------------------------------------
def test_tile_error_does_not_fail_but_error_does(chain, tmp_path):
    dest = _copy(chain, tmp_path)
    info = _json(dest / "out" / "engine-m16.json")
    (dest / "out" / "engine-m16.json").write_text(json.dumps(
        {"status": "tile_error", "block_m": 16, "prompt_sha256": info["prompt_sha256"]}))
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 0
    (dest / "out" / "engine-m16.json").write_text(json.dumps(
        {"status": "error", "block_m": 16, "error_class": "ValueError"}))
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 1


def test_engine_maps_failures_to_exit_codes(art, tmp_path_factory, monkeypatch):
    ctx = _setup(tmp_path_factory, "failures")
    kw = {"mem": ctx["mem"], "drm": ctx["drm"], "prompt": ctx["prompt"]}

    def tile_failure(self, *a, **k):
        raise rt.TileError("compile failed")

    monkeypatch.setattr(bnp.TwinBackend, "qsa_attend", tile_failure)
    assert _run(_engine_args(art, ctx["root"], 8, **kw)) == 3
    assert _json(ctx["root"] / "out" / "engine-m8.json")["status"] == "tile_error"

    def other_failure(self, *a, **k):
        raise ValueError("a secret path /x/y")

    monkeypatch.setattr(bnp.TwinBackend, "qsa_attend", other_failure)
    assert _run(_engine_args(art, ctx["root"], 16, **kw)) == 1
    info = _json(ctx["root"] / "out" / "engine-m16.json")
    assert info["status"] == "error" and info["error_class"] == "ValueError"
    assert "secret" not in json.dumps(info)


# --- (d) guards -----------------------------------------------------------------------------------------------
def test_guard_refusals_write_verdict_75(art, chain, tmp_path_factory):
    low = _setup(tmp_path_factory, "guard-low")
    low["mem"] = _meminfo(low["root"], 1, "low")
    assert _run(_engine_args(art, low["root"], 8, mem=low["mem"], drm=low["drm"],
                             prompt=low["prompt"])) == 75
    assert _json(low["root"] / "out" / "verdict.json")["rc"] == 75
    over = _setup(tmp_path_factory, "guard-gtt")
    over["drm"] = _drm(over["root"], rt.NEIGHBOR_BASELINE_GTT_MIB + rt.NEIGHBOR_SLACK_MIB + 1_000_000, "over")
    assert _run(_engine_args(art, over["root"], 8, mem=over["mem"], drm=over["drm"],
                             prompt=over["prompt"])) == 75
    assert _json(over["root"] / "out" / "verdict.json")["rc"] == 75
    for case, mem, drm in (("ref-low", _meminfo(low["root"], 1, "low2"), low["drm"]),
                           ("ref-gtt", over["mem"], over["drm"])):
        dest = _copy(chain, low["root"], case)
        (dest / "out" / "verdict.json").unlink()
        assert _run(["reference", "--artifact", art["dir"], "--out", dest / "out", "--arrays",
                     dest / "arrays", "--meminfo", mem, "--drm-root", drm,
                     "--allow-buffered", "--no-verify"]) == 75
        assert _json(dest / "out" / "verdict.json")["rc"] == 75


def test_guard_cut_writes_verdict_76(art, chain, tmp_path_factory, monkeypatch):
    def cut(self, stage):
        raise pack_qwen4.PackCut(f"cut at {stage}")

    ctx = _setup(tmp_path_factory, "guard-cut")
    monkeypatch.setattr(rt.NeighborGuard, "checkpoint", cut)
    assert _run(_engine_args(art, ctx["root"], 8, mem=ctx["mem"], drm=ctx["drm"],
                             prompt=ctx["prompt"])) == 76
    assert _json(ctx["root"] / "out" / "verdict.json")["rc"] == 76
    dest = _copy(chain, ctx["root"], "ref-cut")
    (dest / "out" / "verdict.json").unlink()
    assert _run(["reference", "--artifact", art["dir"], "--out", dest / "out", "--arrays",
                 dest / "arrays", "--meminfo", ctx["mem"], "--drm-root", ctx["drm"],
                 "--allow-buffered", "--no-verify"]) == 76
    assert _json(dest / "out" / "verdict.json")["rc"] == 76


# --- (e) refusals ----------------------------------------------------------------------------------------------
def test_refusals_exit_two(art, chain, tmp_path_factory, capsys):
    ctx = _setup(tmp_path_factory, "refusals")
    kw = {"mem": ctx["mem"], "drm": ctx["drm"], "prompt": ctx["prompt"]}
    base = _engine_args(art, ctx["root"], 8, **kw)
    torch_args = list(base)
    torch_args[torch_args.index("twin")] = "torch"
    assert _run(torch_args) == 2
    no_tile = list(base)
    at = no_tile.index("--block-m")
    del no_tile[at:at + 2]
    assert _run(no_tile) == 2
    assert _run(_engine_args(art, ctx["root"], 7, **kw)) == 2
    assert _run(_engine_args(art, ctx["root"], 8, "--spy-ops", **kw)) == 2
    not_ok = ctx["root"] / "not-ok.json"
    not_ok.write_text(json.dumps({"status": "tile_error", "prompt_sha256": "x"}))
    assert _run(_engine_args(art, ctx["root"], 8, "--teacher-from", not_ok, **kw)) == 2
    prompt_file = ctx["root"] / "other.json"
    prompt_file.write_text(json.dumps(MODEL_PROMPT[:10]))
    assert _run(_engine_args(art, ctx["root"], 8, "--teacher-from",
                             chain["root"] / "out" / "engine-m8.json",
                             **{**kw, "prompt": prompt_file})) == 2
    assert not (ctx["root"] / "out" / "engine-m8.json").exists()
    # unreadable inputs are refusals, never a traceback with exit 1
    bad_ids = ctx["root"] / "bad-ids.json"
    bad_ids.write_text("[1, 2,")
    assert _run(_engine_args(art, ctx["root"], 8, **{**kw, "prompt": bad_ids})) == 2
    assert _run(_engine_args(art, ctx["root"], 8, "--teacher-from",
                             ctx["root"] / "missing-teacher.json", **kw)) == 2
    assert _run(["judge", "--out", ctx["root"] / "no-such-dir", "--arrays",
                 ctx["root"] / "arrays"]) == 2
    no_ref = _copy(chain, ctx["root"], "no-reference")
    (no_ref / "out" / "reference.json").unlink()
    assert _run(["judge", "--out", no_ref / "out", "--arrays", no_ref / "arrays"]) == 2
    capsys.readouterr()


def test_refusals_leave_existing_results_alone(art, chain, tmp_path):
    dest = _copy(chain, tmp_path)
    before = (dest / "out" / "engine-m8.json").read_bytes()
    args = ["engine", "--artifact", art["dir"], "--out", dest / "out", "--arrays",
            dest / "arrays", "--backend", "twin", "--block-m", 8, "--pool-records", 3,
            "--group-experts", 3, "--meminfo", chain["mem"], "--drm-root", chain["drm"],
            "--allow-buffered"]
    assert _run(args) == 2
    assert (dest / "out" / "engine-m8.json").read_bytes() == before
    # a different env.json in the output directory
    env = _json(dest / "out" / "env.json")
    env["device_key"] = "elsewhere"
    (dest / "out" / "env.json").write_text(json.dumps(env))
    args[args.index(8)] = 4
    assert _run(args) == 2
    assert not (dest / "out" / "engine-m4.json").exists()


def test_judge_and_reference_refuse_an_invalid_tile_file(chain, art, tmp_path):
    dest = _copy(chain, tmp_path)
    (dest / "out" / "engine-m7.json").write_text("{}")
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 2
    assert _run(["reference", "--artifact", art["dir"], "--out", dest / "out", "--arrays",
                 dest / "arrays", "--meminfo", chain["mem"], "--drm-root", chain["drm"],
                 "--allow-buffered", "--no-verify"]) == 2


def test_the_real_spec_requires_both_q7_tiles(chain, tmp_path):
    dest = _copy(chain, tmp_path)
    assert [n for n, _ in smoke.discover_tiles(dest / "out", QWEN4)] == [8, 16]
    (dest / "out" / "engine-m16.json").unlink()
    with pytest.raises(smoke.Refused):
        smoke.discover_tiles(dest / "out", QWEN4)
    # the tiny spec asks for no particular pair: one tile is enough
    assert [n for n, _ in smoke.discover_tiles(dest / "out", SPEC)] == [8]


def test_env_dir_problems(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    readonly = tmp_path / "ro"
    readonly.mkdir()
    readonly.chmod(0o500)
    try:
        assert smoke.env_dir_problems({"HOME": str(good), "TRITON_CACHE_DIR": str(good)}) == []
        assert len(smoke.env_dir_problems({})) == 2
        assert len(smoke.env_dir_problems({"HOME": str(good),
                                           "TRITON_CACHE_DIR": str(tmp_path / "missing")})) == 1
        if os.geteuid() != 0:
            assert len(smoke.env_dir_problems({"HOME": str(readonly),
                                               "TRITON_CACHE_DIR": str(good)})) == 1
    finally:
        readonly.chmod(0o700)


# --- (e2) torch in sys.modules ------------------------------------------------------------------------------
@pytest.mark.parametrize("present", [True, False])
def test_reference_restores_sys_modules_torch(chain, art, tmp_path, monkeypatch, present):
    sentinel = object()
    if present:
        monkeypatch.setitem(sys.modules, "torch", sentinel)
    else:
        monkeypatch.delitem(sys.modules, "torch", raising=False)
    dest = _copy(chain, tmp_path)
    common = ["--out", dest / "out", "--arrays", dest / "arrays", "--meminfo", chain["mem"],
              "--drm-root", chain["drm"], "--allow-buffered", "--no-verify"]
    assert _run(["reference", "--artifact", art["dir"], *common]) == 0
    assert (sys.modules.get("torch") is sentinel) if present else ("torch" not in sys.modules)
    assert _run(["reference", "--artifact", tmp_path / "nope", *common]) == 2
    assert (sys.modules.get("torch") is sentinel) if present else ("torch" not in sys.modules)


# --- (f) record -----------------------------------------------------------------------------------------------
def _record(chain, tmp_path, capsys):
    cap_id = "20261208T120000-familias-qwen4-engine-smoke"
    cap_rel = f"db/sources/runs/2026/12/{cap_id}"
    cap = tmp_path / cap_rel
    cap.mkdir(parents=True)
    for name in CAPTURE_FILES:
        shutil.copy(chain["root"] / "out" / name, cap / name)
    capsys.readouterr()
    assert smoke.main(["record", "--capture", str(cap), "--cap-rel", cap_rel + "/", "--date",
                       "2026-12-08"]) == 0
    text = capsys.readouterr().out
    assert smoke.main(["record", "--capture", str(cap), "--cap-rel", cap_rel + "/", "--date",
                       "2026-12-08", "--log-line"]) == 0
    line = capsys.readouterr().out
    return cap, text, line


def test_record_passes_db_check_and_log_line_grammar(chain, tmp_path, capsys):
    cap, text, line = _record(chain, tmp_path, capsys)
    record = tmp_path / "db" / "records" / "measurements" / "familias-qwen4-engine-smoke.md"
    record.parent.mkdir(parents=True)
    record.write_text(text)
    assert db_check.check_measurement(record, root=tmp_path) == []
    assert re.match(r"^- \d{4}-\d{2}-\d{2} ", line)
    assert "familias-qwen4-engine-smoke" in line
    assert len([l for l in text.splitlines() if l.startswith("Verdict:")]) == 1


# --- (g) timing and privacy --------------------------------------------------------------------------------------
def _keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield str(key)
            yield from _keys(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _keys(item)


def test_no_timing_and_no_local_detail_anywhere(chain, tmp_path, capsys):
    cap, text, line = _record(chain, tmp_path, capsys)
    texts = {"record": text, "log-line": line}
    for path in sorted((chain["root"] / "out").glob("*.json")) + [cap / n for n in CAPTURE_FILES]:
        texts[path.name] = path.read_text()
        for key in _keys(json.loads(texts[path.name])):
            assert not any(bad in key.lower() for bad in KEY_BANS), f"{path.name}: key {key}"
    for name, body in texts.items():
        assert not UNIT.search(body), f"{name}: a time or throughput unit"
        assert not WORDS.search(body), f"{name}: a timing word"
        assert not ABS_PATH.search(body), f"{name}: an absolute path"
        for pattern, label in docs_check.LOCAL:
            assert not pattern.search(body), f"{name}: {label}"
    assert "elapsed" not in text.lower()


# --- the window runbook --------------------------------------------------------------------------------------------
import ast  # noqa: E402

import runbook_check  # noqa: E402

RUNBOOK = ROOT / "tools" / "amd" / "ENGINE-SMOKE-WINDOW.md"
TOOL = ROOT / "tools" / "amd" / "smoke_qwen4_engine.py"
FUTURE_RECORDS = ("db/records/measurements/familias-qwen4-engine-smoke.md",
                  "db/records/measurements/familias-qwen4-q7-qsa-tile.md",
                  "db/records/decisions/familias-qwen4-q7-tile.md")
SUBPARSER_VARS = {"engine": "eng", "reference": "ref", "judge": "judge", "record": "rec"}


def _span_tokens(text):
    seen = []
    for span in runbook_check.SPAN.findall(text):
        for tok in span.split():
            tok = tok.strip(",;:()")
            if tok and tok not in seen:
                seen.append(tok)
    return seen


def _skipped(tok):
    return (any(c in tok for c in "$<>*~=") or "://" in tok or tok.startswith("-")
            or tok.startswith("/"))


def test_runbook_paths_exist():
    missing = []
    for tok in _span_tokens(RUNBOOK.read_text()):
        if _skipped(tok) or runbook_check.UNIT.match(tok):
            continue
        looks_path = ("/" in tok and not tok.endswith("/") or tok.endswith(runbook_check.EXTS)) \
            and re.match(r"^[\w./@+-]+$", tok)
        if looks_path and not (ROOT / tok).exists() and tok not in FUTURE_RECORDS:
            missing.append(tok)
    assert missing == []


def test_runbook_characters_and_local_paths():
    text = RUNBOOK.read_text()
    assert [f"{ch!r} ({name})" for ch, name in docs_check.FORBIDDEN.items() if ch in text] == []
    assert [name for pattern, name in docs_check.LOCAL if pattern.search(text)] == []
    assert not ABS_PATH.search(text.replace("/cache/", "").replace("/opt/", "").replace("/models/", ""))


def _init_params(path, class_name):
    for node in ast.walk(ast.parse(Path(path).read_text())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args
                    names = [a.arg for a in args.args + args.kwonlyargs if a.arg != "self"]
                    return names, len(args.args) - 1
    raise AssertionError(f"{class_name}.__init__ not found in {path}")


def test_constructor_calls_of_the_tool_match_the_signatures():
    runtime = ROOT / "slotstream_spark" / "runtime"
    targets = {"Qwen4Engine": runtime / "qwen4_engine.py",
               "TorchBackend": runtime / "qwen4_backend_torch.py"}
    seen = set()
    for node in ast.walk(ast.parse(TOOL.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in targets:
            names, positional = _init_params(targets[node.func.id], node.func.id)
            seen.add(node.func.id)
            assert len(node.args) <= positional, node.func.id
            for kw in node.keywords:
                assert kw.arg in names, f"{node.func.id}({kw.arg}=...)"
    # the torch backend is built in make_backend by name through an import: check the string
    assert "Qwen4Engine" in seen
    names, _ = _init_params(targets["TorchBackend"], "TorchBackend")
    assert "device" in names


def _tool_options():
    out = {}
    for node in ast.walk(ast.parse(TOOL.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "add_argument" and isinstance(node.func.value, ast.Name):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and str(arg.value).startswith("--"):
                    out.setdefault(node.func.value.id, set()).add(arg.value)
    return out


def _commands(text):
    spans = [s for s in runbook_check.SPAN.findall(text) if "smoke_qwen4_engine.py" in s]
    commands = []
    for span in spans:
        tokens = span.split()
        at = next(i for i, t in enumerate(tokens) if t.endswith("smoke_qwen4_engine.py"))
        if at + 1 < len(tokens):
            commands.append((tokens[at + 1], tokens[at + 2:]))
    return commands


def test_runbook_options_exist_in_the_tool():
    options = _tool_options()
    commands = _commands(RUNBOOK.read_text())
    assert {sub for sub, _ in commands} >= {"engine", "reference", "judge", "record", "plan"}
    for sub, tokens in commands:
        if sub == "plan":
            continue
        for tok in tokens:
            if tok.startswith("--"):
                assert tok in options[SUBPARSER_VARS[sub]], f"{sub} has no {tok}"


def test_runbook_no_verify_placement():
    commands = _commands(RUNBOOK.read_text())
    tile8 = [t for sub, t in commands if sub == "engine" and "8" == t[t.index("--block-m") + 1]]
    tile16 = [t for sub, t in commands if sub == "engine" and "16" == t[t.index("--block-m") + 1]]
    reference = [t for sub, t in commands if sub == "reference"]
    assert tile8 and tile16 and reference
    assert all("--no-verify" not in t for t in tile8)
    assert all("--no-verify" in t for t in tile16 + reference)
    assert all("--spy-ops" in t for t in tile8)
    assert all("--teacher-from" in t for t in tile16)


def test_runbook_names_the_capture_pieces():
    text = RUNBOOK.read_text()
    assert "env.json" in text
    assert "!db/sources/runs/" in text
    assert "--spy-ops" in text
    assert "engine-battery.log" in text and "battery.log" in text
    assert "52,608,098,304" in text and "39,612" in text


def _tamper_tile(chain, tmp_path, edit):
    dest = _copy(chain, tmp_path)
    path = dest / "out" / "engine-m8.json"
    info = _json(path)
    edit(info)
    path.write_text(json.dumps(info))
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 1
    return _json(dest / "out" / "verdict.json")["first_failure"]


def test_judge_ledger_bytes_follows_the_loader_side(chain, tmp_path):
    def edit(info):
        info["loader_calls"]["read_records_bytes"] += 1
    assert "ledger_bytes" in _tamper_tile(chain, tmp_path, edit)


def test_judge_pool_bound_follows_the_group_experts(chain, tmp_path):
    def edit(info):
        info["pool_observed"]["max_call_experts"] = info["pool_observed"]["group_experts"] + 1
    assert "pool_bound" in _tamper_tile(chain, tmp_path, edit)


def test_judge_finite_covers_the_teacher_forced_generation_arrays(chain, tmp_path):
    dest = _copy(chain, tmp_path)
    path = dest / "arrays" / "engine-m8.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    key = "tf_mixer"
    data[key][0, 0] = np.nan
    np.savez(path, **data)
    assert _run(["judge", "--out", dest / "out", "--arrays", dest / "arrays"]) == 1
    assert "finite" in _json(dest / "out" / "verdict.json")["first_failure"]

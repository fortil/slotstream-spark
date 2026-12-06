"""Teacher-forced bf16 re-scoring tool (tools/amd/rescore_step37.py) unit tests, pure
python, no torch: blocks -> sequences, the safetensors-header layout and the memory plan,
the fail-closed key mapping, the module loader, the mask-argument shim, the per-prompt
scoring and summary, and the guards in front of the GPU pass."""
import ast
import importlib.util
import json
import math
import struct
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "rescore_step37", ROOT / "tools" / "amd" / "rescore_step37.py")
rs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rs)

BF16 = 2


def write_safetensors(path, tensors):
    """A header-correct safetensors file whose data section is zeros (sparse)."""
    header, off = {}, 0
    for key, (dtype, shape) in tensors.items():
        n = math.prod(shape) * rs.DTYPE_BYTES[dtype]
        header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.truncate(8 + len(raw) + off)


def tiny_checkpoint(root: Path, base="model.", tie=False):
    """45 tiny layers in two shards plus MTP and vision tensors the tool must ignore."""
    root.mkdir(parents=True, exist_ok=True)
    a = {f"{base}embed_tokens.weight": ("BF16", (64, 8)), f"{base}norm.weight": ("BF16", (8,)),
         "vision_tower.embed_tokens.weight": ("BF16", (4, 8)),
         f"{base}layers.45.eh_proj.weight": ("BF16", (8, 16))}
    if not tie:
        a["lm_head.weight"] = ("BF16", (64, 8))
    b = {}
    for L in range(45):
        b[f"{base}layers.{L}.input_layernorm.weight"] = ("BF16", (8,))
        b[f"{base}layers.{L}.self_attn.q_proj.weight"] = ("BF16", (8, 8))
        b[f"{base}layers.{L}.mlp.router_bias"] = ("F32", (4,))
    write_safetensors(root / "model-00001-of-00002.safetensors", a)
    write_safetensors(root / "model-00002-of-00002.safetensors", b)
    weight_map = {k: "model-00001-of-00002.safetensors" for k in a}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in b})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return root


def rows_for(prompts, gen=(10, 11, 12)):
    return [{"prompt": i, "domain": "d", "ids": [1, 2, 3, 4], "gen_ids": list(gen),
             "stop_reason": "tool_call"} for i in prompts]


# --- blocks -> sequences -------------------------------------------------------------------


def test_teacher_forced_alignment():
    inp, first = rs.teacher_forced_input([1, 2, 3], [10, 11, 12, 13])
    assert inp == [1, 2, 3, 10, 11, 12] and first == 2
    # position first + j predicts gen[j]: the last scored position is the last input one
    assert first + 4 - 1 == len(inp) - 1
    with pytest.raises(ValueError):
        rs.teacher_forced_input([1], [])


def test_load_sequences():
    seqs = rs.load_sequences([rows_for(range(21))])
    assert [s["prompt"] for s in seqs] == list(range(21))
    assert seqs[0]["input_ids"] == [1, 2, 3, 4, 10, 11] and seqs[0]["first_scored"] == 3
    newer = rows_for([3, 20], gen=(7, 8))
    merged = rs.load_sequences([rows_for(range(21)), newer])
    assert merged[3]["gen_ids"] == [7, 8] and merged[4]["gen_ids"] == [10, 11, 12]
    only = rs.load_sequences([rows_for(range(21))], rs.parse_only("p03,20"))
    assert [s["prompt"] for s in only] == [3, 20]
    with pytest.raises(SystemExit, match="only|not found"):
        rs.load_sequences([rows_for([1])], {1, 2})


def test_load_sequences_refuses_rows_without_gen_ids():
    old = [{"prompt": 0, "domain": "get_weather", "ids": [1, 2], "text": "x"}]
    with pytest.raises(SystemExit, match="gen_ids"):
        rs.load_sequences([old])
    with pytest.raises(SystemExit, match="twice"):
        rs.load_sequences([rows_for([0]) + rows_for([0])])


# --- checkpoint layout and memory plan -----------------------------------------------------


def test_tensor_table_reads_headers_and_checks_shards(tmp_path):
    ck = tiny_checkpoint(tmp_path / "ck")
    table = rs.tensor_table(ck)
    assert table["model.embed_tokens.weight"] == ("model-00001-of-00002.safetensors", 64 * 8 * 2)
    assert table["model.layers.7.mlp.router_bias"][1] == 16
    shard = ck / "model-00002-of-00002.safetensors"
    shard.write_bytes(shard.read_bytes()[:-1])                    # truncated download
    with pytest.raises(SystemExit, match="truncated"):
        rs.tensor_table(ck)


def test_tensor_table_rejects_inconsistent_headers(tmp_path):
    p = tmp_path / "model.safetensors"
    raw = json.dumps({"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 30]}}).encode()
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(30))
    with pytest.raises(SystemExit, match="dtype x shape"):
        rs.tensor_table(tmp_path)
    ck = tiny_checkpoint(tmp_path / "ck")
    idx = json.loads((ck / "model.safetensors.index.json").read_text())
    idx["weight_map"]["model.norm.weight"] = "model-00002-of-00002.safetensors"
    (ck / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(SystemExit, match="disagree"):
        rs.tensor_table(ck)


def test_detect_base_and_lm_head():
    keys = ["model.embed_tokens.weight", "model.layers.0.x", "model.layers.45.embed_tokens.weight",
            "vision_model.embed_tokens.weight", "model.mtp.embed_tokens.weight", "lm_head.weight",
            "model.layers.45.shared_head.lm_head.weight"]
    assert rs.detect_base(keys) == "model."
    assert rs.lm_head_key(keys, "model.") == "lm_head.weight"
    keys = ["language_model.model.embed_tokens.weight", "language_model.model.layers.0.x",
            "language_model.lm_head.weight", "vision_tower.lm_head.weight"]
    assert rs.detect_base(keys) == "language_model.model."
    assert rs.lm_head_key(keys, "language_model.model.") == "language_model.lm_head.weight"
    assert rs.lm_head_key(["model.embed_tokens.weight"], "model.") is None   # tied
    with pytest.raises(SystemExit):
        rs.detect_base(["a.embed_tokens.weight", "b.embed_tokens.weight", "a.layers.0.x"])
    with pytest.raises(SystemExit):
        rs.detect_base(["model.embed_tokens.weight"])                       # no layers


def _step37_table():
    """The real STEP37 byte sizes, in memory (no files)."""
    H, I, E, V = 4096, 1280, 288, 128_896
    t = {"model.embed_tokens.weight": ("s", V * H * BF16), "lm_head.weight": ("s", V * H * BF16),
         "model.norm.weight": ("s", H * BF16)}
    for L in range(45):
        p = f"model.layers.{L}."
        heads = 64 if L % 4 == 0 else 96
        t[p + "self_attn.q_proj.weight"] = ("s", heads * 128 * H * BF16)
        t[p + "self_attn.k_proj.weight"] = ("s", 8 * 128 * H * BF16)
        t[p + "self_attn.v_proj.weight"] = ("s", 8 * 128 * H * BF16)
        t[p + "self_attn.o_proj.weight"] = ("s", H * heads * 128 * BF16)
        t[p + "self_attn.g_proj.weight"] = ("s", heads * H * BF16)
        t[p + "input_layernorm.weight"] = ("s", H * BF16)
        t[p + "post_attention_layernorm.weight"] = ("s", H * BF16)
        if L < 3:
            for proj in ("gate", "up", "down"):
                t[p + f"mlp.{proj}_proj.weight"] = ("s", 11264 * H * BF16)
        else:
            for proj in ("gate", "up", "down"):
                t[p + f"moe.{proj}_proj.weight"] = ("s", E * I * H * BF16)
                t[p + f"share_expert.{proj}_proj.weight"] = ("s", I * H * BF16)
            t[p + "moe.gate.weight"] = ("s", E * H * BF16)
            t[p + "moe.router_bias"] = ("s", E * 4)
    return t


def test_memory_plan_arithmetic():
    table = _step37_table()
    seqs = [{"input_ids": [0] * 1600, "gen_ids": [0] * 1000} for _ in range(21)]
    plan = rs.memory_plan(table, "model.", seqs, act_mib=4096, logits_chunk=256)
    experts = 288 * 3 * 1280 * 4096 * 2
    assert experts == 9_059_696_640
    sizes = rs.layer_tensors(table, "model.", 3)
    assert max(sizes.values()) == 3_019_898_880                     # one fused projection
    layer_b = sum(sizes.values()) + max(sizes.values())
    hidden_b, mask_b = 21 * 1600 * 4096 * 2, 1600 ** 2 * 4
    expect = layer_b + hidden_b + mask_b + 4096 * rs.MIB + 512 * rs.MIB
    assert plan["need_mib"] == -(-expect // rs.MIB)
    assert plan["binding_phase"] == "layer" and plan["peak_layer"] == 3   # first sliding MoE
    assert 16_000 < plan["need_mib"] < 17_000                      # the docstring's ~16 GiB
    assert plan["embed_phase_mib"] == (2 * 128_896 * 4096 * 2 + hidden_b) // rs.MIB
    assert plan["scored_positions"] == 21_000 and plan["sequences"] == 21


def test_memory_plan_needs_every_layer_and_the_final_norm():
    table = _step37_table()
    seqs = [{"input_ids": [0] * 10, "gen_ids": [0] * 3}]
    broken = {k: v for k, v in table.items() if not k.startswith("model.layers.44.")}
    with pytest.raises(SystemExit, match="layers.44"):
        rs.memory_plan(broken, "model.", seqs)
    broken = {k: v for k, v in table.items() if k != "model.norm.weight"}
    with pytest.raises(SystemExit, match="norm"):
        rs.memory_plan(broken, "model.", seqs)


def test_check_layer_keys_is_fail_closed():
    want = ["a.weight", "b.weight"]
    assert rs.check_layer_keys(3, want, ["a.weight", "b.weight"]) == []
    with pytest.raises(SystemExit, match="not in the checkpoint"):
        rs.check_layer_keys(3, want, ["a.weight"])
    with pytest.raises(SystemExit, match="allow-unused-keys"):
        rs.check_layer_keys(3, want, want + ["c.weight"])
    assert rs.check_layer_keys(3, want, want + ["c.weight"], allow_unused=True) == ["c.weight"]


def test_floor_is_pinned_to_the_engine():
    tree = ast.parse((ROOT / "slotstream_spark" / "runtime" / "step37_engine.py").read_text())
    floor = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "DM12_FLOOR_MIB")
    assert rs.DM12_FLOOR_MIB == floor
    assert (rs.N_LAYERS, rs.HIDDEN, rs.VOCAB) == (45, 4096, 128_896)


# --- modeling loader and mask shim ---------------------------------------------------------


def test_load_step_modules_imports_the_checkpoint_package(tmp_path):
    code = tmp_path / "ckpt"
    code.mkdir()
    (code / "config.json").write_text(json.dumps({"auto_map": {
        "AutoConfig": "org/repo--configuration_fake.Step3p7Config",
        "AutoModelForCausalLM": "modeling_fake.Step3p7ForCausalLM"}}))
    (code / "configuration_fake.py").write_text("class Step3p7TextConfig:\n    pass\n")
    (code / "modeling_fake.py").write_text(
        "from .configuration_fake import Step3p7TextConfig\n"
        "class Step3p7DecoderLayer:\n    pass\n"
        "class Step3p7RotaryEmbedding:\n    pass\n"
        "def create_causal_mask(**kw):\n    return 'causal'\n"
        "def create_sliding_window_causal_mask(**kw):\n    return 'sliding'\n")
    cfg_mod, mdl_mod = rs.load_step_modules(code)
    assert mdl_mod.Step3p7TextConfig is cfg_mod.Step3p7TextConfig     # relative import
    assert rs.load_step_modules(code)[1] is mdl_mod                   # cached package
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text("{}")
    (other / "configuration_step3p7.py").write_text("class Step3p7TextConfig:\n    pass\n")
    (other / "modeling_step3p7.py").write_text("X = 1\n")
    with pytest.raises(SystemExit, match="Step3p7DecoderLayer"):
        rs.load_step_modules(other)


def test_mask_kwargs_across_signatures():
    pos = [[0, 1, 2]]

    def required_cp(config, input_embeds, attention_mask, cache_position, past_key_values,
                    position_ids=None):
        pass

    def optional_cp(config, inputs_embeds, attention_mask=None, cache_position=None,
                    past_key_values=None, position_ids=None):
        pass

    def var_kw(config, input_embeds, **kwargs):
        pass

    def no_embeds(config, attention_mask):
        pass

    kw = rs.mask_kwargs(required_cp, "cfg", "E", pos)
    assert kw["input_embeds"] == "E" and kw["cache_position"] == [0, 1, 2]
    kw = rs.mask_kwargs(optional_cp, "cfg", "E", pos)
    assert kw["inputs_embeds"] == "E" and "cache_position" not in kw
    assert kw["position_ids"] == pos and kw["past_key_values"] is None
    kw = rs.mask_kwargs(var_kw, "cfg", "E", pos)
    assert set(kw) == {"config", "input_embeds", "attention_mask", "past_key_values",
                       "position_ids"}
    with pytest.raises(SystemExit):
        rs.mask_kwargs(no_embeds, "cfg", "E", pos)


def test_shard_reader_is_lazy_and_cached():
    opened, got = [], []

    class Handle:
        def get_tensor(self, key):
            got.append(key)
            return types.SimpleNamespace(to=lambda device: (key, device))

    def fake_safe_open(path, framework, device):
        assert framework == "pt" and device == "cpu"
        opened.append(Path(path).name)
        return Handle()

    table = {"a": ("s1", 4), "b": ("s1", 4), "c": ("s2", 4)}
    reader = rs.ShardReader(Path("/ck"), table, fake_safe_open)
    assert reader.get("a", "cuda") == ("a", "cuda")
    reader.get("b", "cuda")
    reader.get("c", "cuda")
    assert opened == ["s1", "s2"] and got == ["a", "b", "c"]
    reader.close()
    reader.get("a", "cuda")
    assert opened == ["s1", "s2", "s1"]


# --- scoring ---------------------------------------------------------------------------------

PIECES = {10: "Ġok", 20: "Ġthen", 11: "<tool_call>", 30: "Ċx", 12: "</tool_call>", 99: "Ġother"}


def _seq(gen):
    return {"prompt": 3, "domain": "create_event", "stop_reason": "tool_call",
            "prompt_ids": [1, 2, 3], "gen_ids": list(gen)}


def test_block_span():
    assert rs.block_span(["Ġa", "<tool_call>", "Ċ", "</tool_call>", "Ġb"]) == (1, 4)
    split = ["Ġa", "<", "tool", "_call", ">", "Ċ", "</tool", "_call>", "Ġb"]
    assert rs.block_span(split) == (1, 8)
    assert rs.block_span(["<tool_call>", "x"]) == (0, 2)              # unterminated
    assert rs.block_span(["Ġa", "Ġb"]) is None


def test_score_sequence_divergence_in_block():
    gen = [10, 20, 11, 30, 12]
    row = rs.score_sequence(_seq(gen), [10, 20, 11, 99, 12],
                            [-0.1, -0.2, -0.05, -1.5, -0.01], [-0.1, -0.2, -0.05, -0.4, -0.01],
                            [0, 0, 0, 2, 0], PIECES.get)
    assert row["agree"] == 4 and row["agreement"] == pytest.approx(0.8)
    assert row["first_divergence"] == 3 and row["divergence_region"] == "in_block"
    d = row["first_divergence_detail"]
    assert d["engine_piece"] == "Ċx" and d["bf16_piece"] == "Ġother"
    assert d["margin_nats"] == pytest.approx(1.1) and d["engine_rank"] == 2
    assert row["block_span"] == [2, 5] and row["block_agree"] == 2
    assert row["block_positions"] == 3 and row["block_divergences"] == [3]
    assert row["top1_or_tied"] == 4
    assert row["engine_nll_mean"] == pytest.approx((0.1 + 0.2 + 0.05 + 1.5 + 0.01) / 5)
    assert row["per_position"]["bf16_argmax"] == [10, 20, 11, 99, 12]


def test_score_sequence_regions():
    gen = [10, 20, 11, 30, 12]
    lp = [-0.1] * 5
    before = rs.score_sequence(_seq(gen), [99, 20, 11, 30, 12], lp, lp, [1, 0, 0, 0, 0],
                               PIECES.get, keep_positions=False)
    assert before["divergence_region"] == "before_block" and before["block_agree"] == 3
    assert "per_position" not in before
    same = rs.score_sequence(_seq(gen), gen, lp, lp, [0] * 5, PIECES.get)
    assert same["divergence_region"] == "none" and same["first_divergence"] is None
    noblock = rs.score_sequence(_seq([10, 20]), [10, 99], lp[:2], lp[:2], [0, 1], PIECES.get)
    assert noblock["divergence_region"] == "no_block" and noblock["block_span"] is None
    unknown = rs.score_sequence(_seq([10, 20]), [10, 99], lp[:2], lp[:2], [0, 1], None)
    assert unknown["divergence_region"] == "unknown"
    with pytest.raises(ValueError):
        rs.score_sequence(_seq(gen), gen[:4], lp, lp, [0] * 5)


def test_summarize_and_table():
    gen = [10, 20, 11, 30, 12]
    lp = [-0.1] * 5
    rows = [rs.score_sequence(_seq(gen), gen, lp, lp, [0] * 5, PIECES.get),
            rs.score_sequence(_seq(gen), [10, 20, 11, 99, 12], lp, lp, [0, 0, 0, 1, 0],
                              PIECES.get)]
    s = rs.summarize(rows)
    assert s["positions"] == 10 and s["agreement_mean_per_position"] == pytest.approx(0.9)
    assert s["agreement_mean_per_prompt"] == pytest.approx(0.9)
    assert s["fully_agreeing_prompts"] == 1 and s["prompts_with_block_divergence"] == 1
    assert s["first_divergence_regions"] == {"none": 1, "in_block": 1}
    assert s["block_agreement_mean_per_position"] == pytest.approx(5 / 6)
    assert not s["wiring_suspect"]
    bad = rs.score_sequence(_seq(gen), [99] * 5, lp, lp, [1] * 5, PIECES.get)
    assert rs.summarize([bad])["wiring_suspect"]
    assert len(rs.format_table(rows).splitlines()) == 3


# --- the CLI and the guards ------------------------------------------------------------------


def _cli(tmp_path, *extra):
    ck = tiny_checkpoint(tmp_path / "ck")
    blocks = tmp_path / "blocks.json"
    blocks.write_text(json.dumps(rows_for(range(21))))
    out = tmp_path / "out.json"
    return rs.build_parser().parse_args(
        ["--blocks", str(blocks), "--checkpoint", str(ck), "--out", str(out), *extra]), out


def test_plan_only_never_imports_torch(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)       # any `import torch` would raise
    monkeypatch.setattr(rs.tc, "read_mem_available_mib", lambda path="/proc/meminfo": 90_000)
    args, out = _cli(tmp_path, "--plan-only")
    got = rs.run(args)
    saved = json.loads(out.read_text())
    assert saved["plan_only"] and saved["plan"]["sequences"] == 21
    assert saved["plan"]["lm_head"] == "lm_head.weight"
    assert got["preflight"]["need_mib"] == saved["plan"]["need_mib"]


def test_preflight_refusal_comes_before_torch(tmp_path, monkeypatch):
    imported = []

    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name == "torch":
                imported.append(name)
            return None

    monkeypatch.setattr(sys, "meta_path", [Finder()] + sys.meta_path)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(rs.tc, "read_mem_available_mib", lambda path="/proc/meminfo": 12_500)
    args, out = _cli(tmp_path)
    with pytest.raises(SystemExit, match="preflight"):
        rs.run(args)
    assert not imported and not out.exists()


def test_gpu_guard_without_torch_or_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(rs.tc, "read_mem_available_mib", lambda path="/proc/meminfo": 90_000)
    args, out = _cli(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit, match="needs torch"):
        rs.run(args)
    fake = types.ModuleType("torch")
    fake.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(SystemExit, match="is_available"):
        rs.run(args)
    assert not out.exists()

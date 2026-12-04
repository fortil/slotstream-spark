"""Per-device tuning selection (plan v2 step 3): the NVIDIA table is only ever consulted on
gb10, an unlisted shape falls to the formula on AMD, and the SK-A2 winners come back unchanged.
Pure python, no GPU, no torch."""
import json

import pytest

from slotstream_spark.kernels import tuning
from slotstream_spark.kernels.tuning import AMD_TABLE_PATH, TABLE_PATH


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SLOTSTREAM_TUNING_DEVICE", raising=False)
    tuning._TABLES.clear()
    yield
    monkeypatch.delenv("SLOTSTREAM_TUNING_DEVICE", raising=False)
    tuning._TABLES.clear()


def test_default_device_is_gb10_without_torch_hip(monkeypatch):
    import sys
    real_import = __import__

    def no_torch(name, *a, **k):
        if name == "torch":
            raise ImportError("blocked")
        return real_import(name, *a, **k)

    monkeypatch.setitem(sys.modules, "torch", None)
    assert tuning.device_key() == "gb10"
    assert tuning.config_for(2560, 2560, 4, 64)["num_stages"] == 2   # step-23 override path


def test_amd_env_pins_the_gfx1151_table(monkeypatch):
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    assert tuning.device_key() == "gfx1151"
    # SK-A2 winner comes back unchanged
    assert tuning.config_for(4096, 4096, 4, 64) == {"block_n": 4, "block_k": 1024, "split_k": 1,
                                                    "num_warps": 4, "num_stages": 1}
    assert tuning.config_for(2560, 2560, 4, 64) == {"block_n": 16, "block_k": 512, "split_k": 1,
                                                    "num_warps": 4, "num_stages": 1}
    assert tuning.moe_config() == {"bn": 8, "br": 32, "bk": 1024, "bkd": 128, "num_warps": 4,
                                   "num_stages": 1}


def test_nvidia_shape_never_leaks_into_amd_selection(monkeypatch):
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gfx1151")
    # 10240x2560 exists only in the NVIDIA table and overrides; AMD must fall to the formula
    assert tuning.config_for(10240, 2560, 4, 64) == tuning.formula_config(10240, 2560)
    assert tuning.gemm_config_for(10240, 2560, 4) == tuning.GEMM_DEFAULT
    # and the NVIDIA side keeps its own table entry
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gb10")
    assert tuning.config_for(10240, 2560, 4, 64) == {"block_n": 4, "block_k": 512, "split_k": 1,
                                                     "num_warps": 2, "num_stages": 2}
    assert tuning.gemm_config_for(10240, 2560, 4)["block_m"] == 128


def test_amd_table_is_self_consistent():
    d = json.loads(AMD_TABLE_PATH.read_text())
    assert d["smem_limit"] == 65536 == tuning.AMD_SMEM_LIMIT
    for key, entry in d["shapes"].items():
        n, k, bits, gs = (int(x) for x in key.split("x"))
        assert bits in (4, 8, 16) and gs in (32, 64)
        cfg = entry["config"]
        assert cfg["num_stages"] == 1, "the SK-A2 sweep winners all run one stage"
        assert cfg["block_n"] * cfg["block_k"] <= 16384
    # every shape that SK-A2 measured is in the table
    for shape, gbs in [("2560x2560x4x64", 166.16), ("1280x4096x4x64", 79.46),
                       ("4096x4096x4x64", 114.16), ("10240x4096x4x64", 149.30),
                       ("128000x4096x4x64", 195.92)]:
        assert abs(d["shapes"][shape]["gbs_cold_graph"] - gbs) < 0.01, shape


def test_unknown_device_or_typo_is_fail_closed():
    import os
    import sys
    import types

    os.environ["SLOTSTREAM_TUNING_DEVICE"] = "gfx1150"  # a typo, not a device we have a table for
    tuning._TABLES.clear()
    try:
        with pytest.raises(ValueError):
            tuning.device_key()
        # and the defensive else inside _table() directly (unreachable through device_key today)
        real_key = tuning.device_key
        tuning.device_key = lambda: "gfx1150"
        try:
            with pytest.raises(ValueError):
                tuning._table()
        finally:
            tuning.device_key = real_key
    finally:
        os.environ.pop("SLOTSTREAM_TUNING_DEVICE")
        tuning._TABLES.clear()

    # a HIP runtime with the GPU momentarily busy must still pick the AMD table, never gb10
    real_torch = sys.modules.get("torch")
    sys.modules["torch"] = types.SimpleNamespace(version=types.SimpleNamespace(hip="7.15"))
    tuning._TABLES.clear()
    try:
        assert tuning.device_key() == "gfx1151", "a HIP runtime must never fall to the NVIDIA table"
        assert tuning.config_for(4096, 4096, 4, 64)["block_k"] == 1024
    finally:
        if real_torch is None:
            sys.modules.pop("torch", None)  # leave the no-torch state exactly as we found it
        else:
            sys.modules["torch"] = real_torch
        tuning._TABLES.clear()


def test_gb10_defaults_untouched(monkeypatch):
    monkeypatch.setenv("SLOTSTREAM_TUNING_DEVICE", "gb10")  # explicit: this must hold inside ROCm too
    tuning._TABLES.clear()
    assert TABLE_PATH.exists()
    monkey_free = tuning._load_table(TABLE_PATH)
    assert "2560x2560x4x64" in monkey_free["shapes"]      # the frozen NVIDIA table still loads
    assert tuning.moe_config()["bn"] == 4 and tuning.moe_config()["bk"] == 512  # gb10 moe default

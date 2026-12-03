"""Step-3.7 Mix B ledger and planner (plan v2 step 4): whole 1 GiB chunks, 84 records each,
the OS cushion never eaten, Qwen defaults untouched.  Pure python; no model weights."""
import pytest

from slotstream_spark.config import modes
from slotstream_spark.memory.ledger import CHUNK_BYTES, Ledger, SpecLedger
from slotstream_spark.memory.planner import plan_step37, step37_estimate_t_model
from slotstream_spark.model.families import STEP37

GIB = 1024**3
# measured Scenario C state at the fixfinal run (record familias-dm6-dm12-coexistence.md era)
AVAILABLE_864 = int(86.4 * GIB)
AVAILABLE_867 = int(86.7 * GIB)
H2_CURVE = [(3600, 0.8783), (4500, 0.9194), (4800, 0.9302), (5100, 0.9400), (6000, 0.9630)]
ARTIFACT_RESIDENTS = 7_121_969_632


def test_fixed_terms_at_32k():
    led = SpecLedger(STEP37, residents_bytes=ARTIFACT_RESIDENTS)
    kv_pos = 8 * 128 * 2 * 2
    assert led.kv_per_position == kv_pos == 4096
    assert led.kv_ring == 33 * 512 * kv_pos == 69_206_016
    assert led.kv_window == 12 * kv_pos * 32_768 == 1_610_612_736
    assert led.terms()["residents"] == ARTIFACT_RESIDENTS
    assert led.margin == 12 * GIB
    assert led.fixed_bytes() == sum(led.terms().values())


def test_scenario_c_gives_60_chunks_and_5040_slots():
    led = SpecLedger(STEP37, residents_bytes=ARTIFACT_RESIDENTS)
    assert led.plan_chunks(AVAILABLE_864) == 60
    assert led.plan_chunks(AVAILABLE_867) == 60, "61 chunks would not fit at 86.7 GiB"
    plan = plan_step37(STEP37, AVAILABLE_864, H2_CURVE, residents_bytes=ARTIFACT_RESIDENTS)
    assert (plan.chunks, plan.slots) == (60, 5040)
    assert plan.pool_bytes == 60 * GIB
    # the 12 GiB cushion lives inside fixed_bytes; the slack is on top of it
    assert plan.expected_peak <= AVAILABLE_864 and plan.slack_bytes > 0
    assert plan.expected_peak == plan.fixed_bytes + plan.pool_bytes


def test_61_chunks_appear_only_when_they_fit():
    led = SpecLedger(STEP37, residents_bytes=ARTIFACT_RESIDENTS)
    need = led.fixed_bytes() + 61 * GIB
    assert led.plan_chunks(need) == 61 and led.plan_chunks(need - 1) == 60
    plan = plan_step37(STEP37, need, H2_CURVE, residents_bytes=ARTIFACT_RESIDENTS)
    assert (plan.chunks, plan.slots) == (61, 5124)
    assert plan.expected_peak <= need


def test_cushion_is_never_eaten():
    led = SpecLedger(STEP37, residents_bytes=ARTIFACT_RESIDENTS)
    plan = plan_step37(STEP37, led.fixed_bytes(), H2_CURVE, residents_bytes=ARTIFACT_RESIDENTS)
    assert plan.chunks == 0 and plan.slots == 0
    with pytest.raises(ValueError):
        SpecLedger(STEP37, window=STEP37.max_positions + 64)


def test_estimate_uses_the_h2_curve_and_documented_floors():
    plan = plan_step37(STEP37, AVAILABLE_864, H2_CURVE, residents_bytes=ARTIFACT_RESIDENTS)
    assert 0.9302 <= plan.h <= 0.9400          # interpolated between the 4,800 and 5,100 points
    assert 150.0 <= plan.est_t_model_ms <= 230.0   # the recalculated ~187 ms band (untuned floors)
    assert 4.0 <= plan.est_tok_s <= 7.0
    assert step37_estimate_t_model(H2_CURVE, 3_000) is None    # below the curve
    assert step37_estimate_t_model(H2_CURVE, 7_000) is None    # above the curve
    assert plan_step37(STEP37, AVAILABLE_864, None, residents_bytes=ARTIFACT_RESIDENTS).est_t_model_ms is None


def test_qwen_defaults_untouched():
    assert CHUNK_BYTES == 1 << 30 and modes.SLOTS_PER_CHUNK == 388 and modes.FLOOR_CHUNKS == 2
    led = Ledger("D5", measured={"runtime_bytes": 1})
    assert led.trunk == 2_566_424_320 and led.kv == 27_648 * led.window      # Qwen terms intact
    assert not isinstance(led, SpecLedger)

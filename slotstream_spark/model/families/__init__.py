"""Model families."""
from slotstream_spark.model.families.qwen4 import QWEN4
from slotstream_spark.model.families.step37 import STEP37

FAMILIES = {"step37": STEP37, "qwen4": QWEN4}

__all__ = ["FAMILIES", "QWEN4", "STEP37"]

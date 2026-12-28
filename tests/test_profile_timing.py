"""Profile record and the modelled timing annex."""

from neo.profile import NEO, MODES
from neo.timing import cycles_for, duration_ns, cus_for_mode


def test_profile_record():
    assert NEO["compute_units"] == 36
    assert NEO["stream_processors"] == 2304
    assert NEO["clock_mhz_pro"] == 911
    assert NEO["tflops_fp16"] == 8.40
    # the disputed 40-physical-CU claim is not carried anywhere in the record
    assert "40" not in str(NEO["compute_units"])


def test_modes():
    assert MODES["pro"] == {"cus": 36, "clock_mhz": 911}
    assert MODES["base_compat"] == {"cus": 18, "clock_mhz": 800}
    assert cus_for_mode("base_compat") == 18


def test_timing_model_arithmetic():
    stats = {"scalar": 10, "vector": 10}
    # 10 x 1 + 10 x 4 modelled cycles
    assert cycles_for(stats) == 50
    # 50 cycles at 911 MHz
    assert abs(duration_ns(50, "pro") - 50 * 1000.0 / 911) < 1e-9
    # base-compat clock is slower for the same cycle count
    assert duration_ns(50, "base_compat") > duration_ns(50, "pro")

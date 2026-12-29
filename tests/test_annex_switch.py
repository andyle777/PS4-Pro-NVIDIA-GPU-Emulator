"""Item 13a (UPGRADE-INTEL.md sections 1.2/5, 3 item 13): the timing
annex switch and its equivalence test.

One switch, default OFF (Machine argument, else NEO_TIMING_ANNEX,
else off). OFF must reduce to exactly the pre-annex behaviour -- same
kernel, annex off: stats, wavefront results and cycle account
identical to the original two-class cycles_for() path. ON may change
only the cycle account: per-class charge, breakdown in the record,
results and stats untouched."""

import os

from neo import pm4
from neo.gcn import sop1, sopp, vop1, vop2, sgpr_operand
from neo.machine import Machine
from neo.timing import (ANNEX_ENV_VAR, annex_enabled, cycles_by_class,
                        cycles_for, cycles_for_per_class)

PGM = 0x8000


def shader():
    return [
        vop1("v_mov_b32", 1, sgpr_operand(0)),
        vop1("v_mov_b32", 2, sgpr_operand(1)),
        vop2("v_add_i32", 3, 1, 2),
        sop1("s_mov_b32", 10, 129),
        sopp("s_endpgm"),
    ]


def stream_for():
    s = []
    lo, hi = pm4.pgm_address_words(PGM)  # PGM registers hold address >> 8
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3),
          pm4.SH_COMPUTE_PGM_LO, lo, hi]
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3),
          pm4.SH_COMPUTE_USER_DATA_0, 20, 22]
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    return s


def run_machine(**kwargs):
    m = Machine(**kwargs)
    m.register_program(PGM, shader())
    return m.run_stream(stream_for())[0]


def test_annex_off_is_pre_annex_behaviour():
    d = run_machine(timing_annex=False)
    # the charge is the original two-class expression, bit for bit
    assert d["cycles_modelled"] == cycles_for(d["stats"])
    assert d["timing_annex"] is False
    assert "cycles_by_class" not in d
    # and the run itself is the known-good end-to-end result
    wf = d["wavefront"]
    assert all(wf.vgpr[lane][3] == 42 for lane in range(64))
    assert wf.sgpr[10] == 1


def test_annex_on_changes_only_the_cycle_account():
    off = run_machine(timing_annex=False)
    on = run_machine(timing_annex=True)
    # results and stats identical: the annex touches nothing else
    assert on["stats"] == off["stats"]
    assert on["dims"] == off["dims"]
    for lane in range(64):
        assert on["wavefront"].vgpr[lane] == off["wavefront"].vgpr[lane]
    assert on["wavefront"].sgpr == off["wavefront"].sgpr
    # the cycle account is now the per-class charge, with its breakdown
    assert on["timing_annex"] is True
    assert on["cycles_by_class"] == cycles_by_class(on["stats"])
    assert sum(on["cycles_by_class"].values()) == on["cycles_modelled"]
    assert on["cycles_modelled"] == cycles_for_per_class(on["stats"])
    # per-class values are today the two-class MODELLED values (timing
    # changes need evidence, item 8), so the totals agree for now --
    # the equivalence that matters is results/stats, pinned above.
    assert on["cycles_modelled"] == off["cycles_modelled"]


def test_annex_switch_resolution_order():
    saved = os.environ.pop(ANNEX_ENV_VAR, None)
    try:
        assert annex_enabled(None) is False          # default OFF
        assert annex_enabled(True) is True           # explicit wins
        assert annex_enabled(False) is False
        os.environ[ANNEX_ENV_VAR] = "on"
        assert annex_enabled(None) is True           # env when no flag
        assert annex_enabled(False) is False         # flag still wins
        os.environ[ANNEX_ENV_VAR] = "off"
        assert annex_enabled(None) is False
    finally:
        if saved is None:
            os.environ.pop(ANNEX_ENV_VAR, None)
        else:
            os.environ[ANNEX_ENV_VAR] = saved


def test_annex_env_switch_reaches_the_machine():
    saved = os.environ.pop(ANNEX_ENV_VAR, None)
    try:
        os.environ[ANNEX_ENV_VAR] = "1"
        d = run_machine()  # no explicit flag: env decides
        assert d["timing_annex"] is True
        assert "cycles_by_class" in d
    finally:
        if saved is None:
            os.environ.pop(ANNEX_ENV_VAR, None)
        else:
            os.environ[ANNEX_ENV_VAR] = saved

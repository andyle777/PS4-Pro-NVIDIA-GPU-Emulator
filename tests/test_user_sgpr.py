"""USER_SGPR-gated user data (UPGRADE-INTEL.md section 2.7; v0.3
item 9): at dispatch, exactly USER_SGPR of the 16 user-data registers
load into SGPRs 0..15 -- no more, however many were written."""

from neo import pm4
from neo.gcn import sopp
from neo.machine import Machine

PGM = 0x8000
VALUES = [100 + i for i in range(16)]


def stream(user_sgpr=None):
    lo, hi = pm4.pgm_address_words(PGM)
    s = [pm4.header3(pm4.IT_SET_SH_REG, 3), pm4.SH_COMPUTE_PGM_LO, lo, hi]
    s += [pm4.header3(pm4.IT_SET_SH_REG, 17),
          pm4.SH_COMPUTE_USER_DATA_0, *VALUES]
    if user_sgpr is not None:
        rsrc2 = (user_sgpr & 0x1F) << 1  # USER_SGPR in bits [5:1]
        s += [pm4.header3(pm4.IT_SET_SH_REG, 2),
              pm4.SH_COMPUTE_PGM_RSRC2, rsrc2]
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    return s


def run(user_sgpr=None):
    m = Machine()
    # s_endpgm only: nothing overwrites the loaded SGPRs, so the final
    # file shows exactly what dispatch loaded.
    m.register_program(PGM, [sopp("s_endpgm")])
    return m.run_stream(stream(user_sgpr))[0]


def test_loads_exactly_user_sgpr_registers():
    d = run(user_sgpr=2)
    wf = d["wavefront"]
    assert wf.sgpr[0] == VALUES[0] and wf.sgpr[1] == VALUES[1]
    assert all(wf.sgpr[i] == 0 for i in range(2, 16))
    assert d["resources"]["user_sgpr"] == 2


def test_user_sgpr_zero_loads_nothing():
    d = run(user_sgpr=0)
    assert all(v == 0 for v in d["wavefront"].sgpr[:16])
    assert d["resources"]["user_sgpr"] == 0


def test_user_sgpr_above_16_is_capped_at_the_16_registers():
    d = run(user_sgpr=31)
    assert d["wavefront"].sgpr[:16] == VALUES
    assert d["resources"]["user_sgpr"] == 16


def test_no_rsrc2_loads_all_16():
    d = run(user_sgpr=None)
    assert d["wavefront"].sgpr[:16] == VALUES
    assert d["resources"]["user_sgpr"] == 16

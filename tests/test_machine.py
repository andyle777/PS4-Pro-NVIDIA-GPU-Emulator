"""End to end: PM4 stream -> SH registers -> dispatch -> wavefront result."""

from neo import pm4
from neo.machine import Machine
from neo.gcn import sop1, sopp, vop1, vop2, sgpr_operand

PGM = 0x8000


def shader():
    # v3 = s0 + s1 (user data), per lane; s0/s1 arrive via SET_SH_REG user data.
    return [
        vop1("v_mov_b32", 1, sgpr_operand(0)),
        vop1("v_mov_b32", 2, sgpr_operand(1)),
        vop2("v_add_i32", 3, 1, 2),
        sop1("s_mov_b32", 10, 129),   # scalar marker: s10 = 1
        sopp("s_endpgm"),
    ]


def stream_for(user=(20, 22)):
    # The PGM registers hold the address >> 8 (UPGRADE-INTEL.md
    # section 2.7), split lo/hi by pm4.pgm_address_words.
    lo, hi = pm4.pgm_address_words(PGM)
    s = []
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3),
          pm4.SH_COMPUTE_PGM_LO, lo, hi]
    s += [pm4.header3(pm4.IT_SET_SH_REG, 2),
          pm4.SH_COMPUTE_PGM_HI, hi]
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3),
          pm4.SH_COMPUTE_USER_DATA_0, user[0], user[1]]
    # DispatchDirect body: dim_x, dim_y, dim_z, dispatch initiator.
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    return s


def test_dispatch_end_to_end():
    m = Machine()
    m.register_program(PGM, shader())
    dispatches = m.run_stream(stream_for())
    assert len(dispatches) == 1
    d = dispatches[0]
    assert d["dims"] == (1, 1, 1)
    wf = d["wavefront"]
    assert all(wf.vgpr[lane][3] == 42 for lane in range(64))
    assert wf.sgpr[10] == 1
    assert d["stats"]["vector"] == 3 and d["stats"]["scalar"] == 2
    assert d["cycles_modelled"] > 0 and d["duration_ns_modelled"] > 0


def test_write_data_lands_in_memory():
    m = Machine()
    stream = [pm4.header3(pm4.IT_WRITE_DATA, 5), 0, 0x100, 0x0, 0xAA, 0xBB]
    m.run_stream(stream)
    assert m.memory[0x40] == 0xAA and m.memory[0x41] == 0xBB


def test_unregistered_program_refused():
    m = Machine()
    try:
        m.run_stream(stream_for())
    except KeyError:
        pass
    else:
        raise AssertionError("dispatch to unregistered program was accepted")

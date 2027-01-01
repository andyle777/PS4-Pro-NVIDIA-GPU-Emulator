"""Stage B / V6 (1 Jan 2027): per-wavefront thread identity and
multi-workgroup dispatch in the machine.

The launch model (neo/machine.py header): DispatchDirect dims are
workgroup counts; NUM_THREAD_X/Y/Z are the workgroup size in
threads (harness default 64/1/1 when unwritten); VGPRs 0/1/2 hold
each lane's local thread ID; the workgroup IDs land in the SGPRs
immediately after the USER_SGPR-gated user data; lanes past the
workgroup's thread count start EXEC-masked off.
"""

from neo import pm4
from neo.gcn import sgpr_operand, sopp, vop1, vop2
from neo.machine import Machine

PGM = 0x8000


def stream_for(kernel, dims, num_threads=None, user_data=()):
    m = Machine()
    m.register_program(PGM, kernel)
    lo, hi = pm4.pgm_address_words(PGM)
    s = [pm4.header3(pm4.IT_SET_SH_REG, 3), pm4.SH_COMPUTE_PGM_LO, lo, hi]
    if num_threads is not None:
        s += [pm4.header3(pm4.IT_SET_SH_REG, 4),
              pm4.SH_COMPUTE_NUM_THREAD_X, *num_threads]
    if user_data:
        s += [pm4.header3(pm4.IT_SET_SH_REG, 1 + len(user_data)),
              pm4.SH_COMPUTE_USER_DATA_0, *user_data]
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), *dims, 0]
    return m, s


def identity_kernel():
    # v3 = v0 (local x) doubled; v4 = s16 (workgroup id x, after the
    # default 16 user-data SGPRs); v5 = 7 (an EXEC probe).
    return [
        vop2("v_add_i32", 3, 0, 0),
        vop1("v_mov_b32", 4, sgpr_operand(16)),
        vop1("v_mov_b32", 5, sgpr_operand(0)),
        sopp("s_endpgm"),
    ]


def test_two_wavefront_workgroup_thread_ids():
    # One workgroup of 128 threads = two wavefronts.
    m, s = stream_for(identity_kernel(), (1, 1, 1),
                      num_threads=(128, 1, 1), user_data=(7,))
    d = m.run_stream(s)[0]
    assert d["wavefront_count"] == 2
    wf0, wf1 = d["wavefronts"]
    assert all(wf0.vgpr[lane][0] == lane for lane in range(64))
    assert all(wf1.vgpr[lane][0] == 64 + lane for lane in range(64))
    assert all(wf1.vgpr[lane][3] == 2 * (64 + lane) for lane in range(64))
    # The default user-data load is all 16, so s0 = 7 reached v5.
    assert all(wf0.vgpr[lane][5] == 7 for lane in range(64))


def test_multi_workgroup_ids():
    # Grid 2x2, one 64-thread workgroup each: four wavefronts, and
    # the workgroup IDs land at s16/s17 (after the 16 user SGPRs).
    m, s = stream_for(identity_kernel(), (2, 2, 1),
                      num_threads=(64, 1, 1))
    d = m.run_stream(s)[0]
    assert d["wavefront_count"] == 4
    ids = [(wf.sgpr[16], wf.sgpr[17]) for wf in d["wavefronts"]]
    assert ids == [(0, 0), (1, 0), (0, 1), (1, 1)]  # x fastest
    # v4 read s16 back per wavefront: the third wavefront has gx 0.
    assert all(d["wavefronts"][2].vgpr[lane][4] == 0 for lane in range(64))
    assert all(d["wavefronts"][1].vgpr[lane][4] == 1 for lane in range(64))
    assert d["dims"] == (2, 2, 1) and d["workgroup_threads"] == (64, 1, 1)


def test_partial_wavefront_lanes_masked_off():
    # 100 threads: the second wavefront has 36 active lanes.
    m, s = stream_for(identity_kernel(), (1, 1, 1),
                      num_threads=(100, 1, 1), user_data=(7,))
    d = m.run_stream(s)[0]
    wf1 = d["wavefronts"][1]
    assert wf1.exec_mask == (1 << 36) - 1
    assert all(wf1.vgpr[lane][5] == 7 for lane in range(36))
    assert all(wf1.vgpr[lane][5] == 0 for lane in range(36, 64))
    assert wf1.vgpr[35][0] == 99  # last real thread: 64 + 35


def test_default_workgroup_is_one_wavefront():
    # No NUM_THREAD registers: the harness default (64, 1, 1).
    m, s = stream_for(identity_kernel(), (1, 1, 1))
    d = m.run_stream(s)[0]
    assert d["wavefront_count"] == 1
    assert d["wavefront"] is d["wavefronts"][0]
    assert d["workgroup_threads"] == (64, 1, 1)


def test_3d_local_ids():
    # Workgroup 4x2x1 = 8 threads in one wavefront: local IDs
    # decompose x fastest, then y.
    kernel = [sopp("s_endpgm")]
    m, s = stream_for(kernel, (1, 1, 1), num_threads=(4, 2, 1))
    d = m.run_stream(s)[0]
    wf = d["wavefront"]
    got = [(wf.vgpr[lane][0], wf.vgpr[lane][1], wf.vgpr[lane][2])
           for lane in range(8)]
    assert got == [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0),
                   (0, 1, 0), (1, 1, 0), (2, 1, 0), (3, 1, 0)]
    assert wf.exec_mask == 0xFF


def test_zero_axes_refused():
    m, s = stream_for(identity_kernel(), (0, 1, 1))
    try:
        m.run_stream(s)
    except ValueError:
        pass
    else:
        raise AssertionError("zero grid axis dispatched")
    m, s = stream_for(identity_kernel(), (1, 1, 1),
                      num_threads=(64, 0, 1))
    try:
        m.run_stream(s)
    except ValueError:
        pass
    else:
        raise AssertionError("zero NUM_THREAD axis dispatched")

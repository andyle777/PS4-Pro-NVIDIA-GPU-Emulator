"""Item 12a (UPGRADE-INTEL.md sections 1.4/17, 3 item 12): every
synchronisation simplification is logged, never silent.

WaitRegMem is satisfied immediately, AcquireMem/ReleaseMem are no-ops,
and s_waitcnt is a no-op -- each lands in an explicit simplifications
log (machine-level, and per-dispatch for wavefront instructions)
instead of vanishing into the generic event stream or UNHANDLED_."""

from neo import pm4
from neo.gcn import ShaderCore, sopp
from neo.machine import Machine


def test_wait_reg_mem_logged_as_simplification():
    m = Machine()
    stream = [pm4.header3(pm4.IT_WAIT_REG_MEM, 6), 0, 0, 0, 0, 0, 0]
    m.run_stream(stream)
    assert len(m.simplifications) == 1
    entry = m.simplifications[0]
    assert entry["packet"] == "WaitRegMem"
    assert "satisfied immediately" in entry["simplification"]
    # no longer buried in the generic event stream
    assert all(name != "WaitRegMem" for name, _ in m.events)


def test_acquire_and_release_mem_are_logged_noops():
    m = Machine()
    stream = [pm4.header3(pm4.IT_ACQUIRE_MEM, 5), 0, 0, 0, 0, 0,
              pm4.header3(pm4.IT_RELEASE_MEM, 6), 0, 0, 0, 0, 0, 0]
    m.run_stream(stream)
    assert [e["packet"] for e in m.simplifications] == ["AcquireMem", "ReleaseMem"]
    assert all("no-op" in e["simplification"] for e in m.simplifications)
    # previously these fell through to UNHANDLED_; they must not now
    assert all(not name.startswith("UNHANDLED_") for name, _ in m.events)


def test_s_waitcnt_is_a_logged_noop_in_the_core():
    prog = [sopp("s_waitcnt", 0), sopp("s_endpgm")]
    wf = ShaderCore(prog).run()
    assert wf.halted
    assert wf.stats["scalar"] == 2  # waitcnt issued and charged as scalar
    assert len(wf.simplifications) == 1
    entry = wf.simplifications[0]
    assert entry["instruction"] == "s_waitcnt"
    assert entry["simm16"] == 0
    assert "no-op" in entry["simplification"]


def test_s_waitcnt_surfaces_in_dispatch_record_and_machine_log():
    m = Machine(programs={0: [sopp("s_waitcnt", 0x7F), sopp("s_endpgm")]})
    stream = [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    dispatches = m.run_stream(stream)
    d = dispatches[0]
    assert len(d["simplifications"]) == 1
    assert d["simplifications"][0]["instruction"] == "s_waitcnt"
    assert d["simplifications"][0]["simm16"] == 0x7F
    assert len(m.simplifications) == 1
    assert m.simplifications[0]["program"] == 0


def test_no_simplifications_logged_for_plain_dispatch():
    m = Machine(programs={0: [sopp("s_endpgm")]})
    stream = [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    d = m.run_stream(stream)[0]
    assert d["simplifications"] == []
    assert m.simplifications == []

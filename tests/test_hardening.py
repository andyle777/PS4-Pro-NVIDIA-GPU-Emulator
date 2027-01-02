"""Regression tests for the 2 Jan 2027 update pass.

Each test pins a defect or gap verified by execution against the
v0.4.1 tree before the fix landed (the DESIGN.md hardening rule:
corrections land against a failing test first):

- the package __version__ had drifted to "0.2.2" against the ruled
  v0.4.1 (the one-version-one-story failure the 31 Dec 2026 ruling
  exists to prevent);
- with the timing annex ON, a multi-wavefront dispatch record's
  cycles_by_class was computed from the FIRST wavefront's stats
  while cycles_modelled charged the aggregate -- the breakdown did
  not sum to the record's own total;
- register accesses past an RSRC1-sized register file raised a bare
  IndexError instead of the tree's ValueError refusal style (the
  style read_scalar64 and the SMEM path already used);
- Machine(mode=...) accepted any string and died later with a
  KeyError inside the timing annex;
- SET_SH_REG_OFFSET (IT 0x77) had a table entry but no handler: it
  fell through to UNHANDLED_ and its persistent offset never
  applied to subsequent SET_SH_REG writes (UPGRADE-INTEL.md
  section 2.5, ranked item 3 -- the body mask from that item
  landed; the handler had not).
"""

from neo import __version__, pm4
from neo.gcn import flat, sop1, sopp, vop1, sgpr_operand
from neo.machine import Machine
from neo.timing import cycles_by_class

PGM = 0x8000


def _stream(shader_regs=(), rsrc1=None, dims=(1, 1, 1), extra=()):
    s = []
    lo, hi = pm4.pgm_address_words(PGM)
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3), pm4.SH_COMPUTE_PGM_LO, lo, hi]
    if rsrc1 is not None:
        s += [pm4.header3(pm4.IT_SET_SH_REG, 2),
              pm4.SH_COMPUTE_PGM_RSRC1, rsrc1]
    s += list(extra)
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4),
          dims[0], dims[1], dims[2], 0]
    return s


def _run(shader, **kw):
    m = Machine(timing_annex=kw.get("timing_annex"))
    m.register_program(PGM, shader)
    return m.run_stream(_stream(rsrc1=kw.get("rsrc1"),
                                dims=kw.get("dims", (1, 1, 1)),
                                extra=kw.get("extra", ())))[0]


def _refused(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected a ValueError refusal")


def test_package_version_is_the_ruled_version():
    # Ruled v0.4.1 (Stage B, 1 Jan 2027; README status line). The
    # pin is the point: a future version ruling updates this test
    # and __init__ together, or neither.
    assert __version__ == "0.4.1"


def test_annex_cycles_by_class_covers_the_whole_dispatch():
    shader = [vop1("v_mov_b32", 1, sgpr_operand(0)),
              sop1("s_mov_b32", 10, 129),
              sopp("s_endpgm")]
    d = _run(shader, timing_annex=True, dims=(2, 1, 1))
    assert d["wavefront_count"] == 2
    assert d["cycles_by_class"] == cycles_by_class(d["stats"])
    assert sum(d["cycles_by_class"].values()) == d["cycles_modelled"]


def test_scalar_read_past_sized_file_refused():
    # RSRC1: SGPRS field 0 -> 8 SGPRs; the program reads s50.
    rsrc1 = 63 | (0 << 6)
    shader = [sop1("s_mov_b32", 3, 50), sopp("s_endpgm")]
    _refused(lambda: _run(shader, rsrc1=rsrc1))


def test_scalar_write_past_sized_file_refused():
    rsrc1 = 63 | (0 << 6)  # 8 SGPRs; the program writes s20.
    shader = [sop1("s_mov_b32", 20, 129), sopp("s_endpgm")]
    _refused(lambda: _run(shader, rsrc1=rsrc1))


def test_vector_access_past_sized_file_refused():
    # RSRC1: VGPRS field 0 -> 4 VGPRs; the program writes v10.
    rsrc1 = 0 | (15 << 6)
    shader = [vop1("v_mov_b32", 10, sgpr_operand(0)), sopp("s_endpgm")]
    _refused(lambda: _run(shader, rsrc1=rsrc1))


def test_flat_address_pair_past_sized_file_refused():
    # 4 VGPRs; the FLAT address pair starts at v3, so v4 is read.
    rsrc1 = 0 | (15 << 6)
    shader = flat("flat_load_dword", 3, vdst=0) + [sopp("s_endpgm")]
    _refused(lambda: _run(shader, rsrc1=rsrc1))


def test_machine_mode_is_validated_at_construction():
    _refused(lambda: Machine(mode="bogus"))
    Machine(mode="pro")
    Machine(mode="base_compat")


def test_set_sh_reg_offset_applies_to_later_sh_writes():
    m = Machine()
    off = 0x100
    s = [pm4.header3(pm4.IT_SET_SH_REG_OFFSET, 1), off,
         pm4.header3(pm4.IT_SET_SH_REG, 2), pm4.SH_COMPUTE_PGM_LO, 0xAA,
         pm4.header3(pm4.IT_SET_SH_REG, 2), pm4.SH_COMPUTE_PGM_HI, 0xBB]
    m.run_stream(s)
    base = pm4.sh_flat(pm4.SH_COMPUTE_PGM_LO) + off
    assert m.reg_image[base] == 0xAA
    assert m.reg_image[base + 1] == 0xBB  # the offset persists
    # ... and the un-offset addresses were NOT written.
    assert pm4.sh_flat(pm4.SH_COMPUTE_PGM_LO) not in m.reg_image


def test_set_sh_reg_offset_leaves_other_blocks_alone():
    m = Machine()
    s = [pm4.header3(pm4.IT_SET_SH_REG_OFFSET, 1), 0x100,
         pm4.header3(pm4.IT_SET_CONTEXT_REG, 2), 0x10, 0xCC]
    m.run_stream(s)
    assert m.reg_image[pm4.CONTEXT_BLOCK_BASE + 0x10] == 0xCC
    assert (pm4.CONTEXT_BLOCK_BASE + 0x110) not in m.reg_image


def test_set_sh_reg_offset_empty_body_refused():
    m = Machine()
    pkt_stream = [pm4.header3(pm4.IT_SET_SH_REG_OFFSET, 1), 0]
    # header3 guarantees a body dword from a real stream; a hand-built
    # Packet is the only way to reach the guard (the machine's own
    # item-14 audit posture: no unchecked body index, ever).
    pkt = pm4.Packet(3, pm4.IT_SET_SH_REG_OFFSET, [], 0)
    _refused(lambda: m._exec(pkt))
    assert pkt_stream  # the well-formed shape stays decodable
    assert pm4.decode(pkt_stream)[0].name == "SetShRegOffset"

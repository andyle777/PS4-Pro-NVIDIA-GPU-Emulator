"""Shader memory instructions: FLAT/GLOBAL load-store.

The v0.3 roadmap's memory item (DESIGN.md item 2; research report
section 6, Stage 3): the wavefront gains a memory path into the
guest memory the machine's WriteData writes -- one flat dict of
dword address -> dword value, accessed by byte address. Expected
values below are hand-computed from the format layout and semantics
in the research report (section 3.3): per-lane 64-bit addresses from
VGPR pairs (FLAT), SGPR-pair base + per-lane signed VGPR offset
(GLOBAL), EXEC-masked lanes do not access memory, sub-dword loads
sign/zero-extend, unwritten and bad addresses read as zero.

The last two tests close the v0.3 item-10 acceptance at its full
width: a memory kernel run through a PM4 stream -- and through a
staged Shdr container -- produces guest memory identical to the same
kernel run bare on the core.
"""

from neo import pm4
from neo.gcn import (FLAT_SADDR_OFF, FLAT_SEG_GLOBAL, FLAT_SEG_SCRATCH,
                     ShaderCore, assemble, disassemble, flat, sopp,
                     vop1, vop2, sgpr_operand)
from neo.machine import Machine
from neo.shdr import build_shdr, stage_shdr

PGM = 0x8000


def core_with(program, memory=None, sgpr_init=None, lane_addrs=None,
              addr_reg=2, exec_mask=None):
    core = ShaderCore(program, sgpr_init=sgpr_init,
                      memory=memory if memory is not None else {})
    if lane_addrs:
        for lane, a in lane_addrs.items():
            core.wf.vgpr[lane][addr_reg] = a & 0xFFFFFFFF
            core.wf.vgpr[lane][addr_reg + 1] = (a >> 32) & 0xFFFFFFFF
    if exec_mask is not None:
        core.wf.exec_mask = exec_mask
    return core


def test_flat_load_dword_per_lane_addresses():
    memory = {0x40: 0x11111111, 0x41: 0x22222222, 0x42: 0x33333333,
              0x43: 0x44444444, 0x40000040: 0x55667788}
    prog = [*flat("flat_load_dword", 2, vdst=5), sopp("s_endpgm")]
    core = core_with(prog, memory=memory,
                     lane_addrs={0: 0x100, 1: 0x104, 2: 0x108, 3: 0x10C,
                                 4: 0x100000100})  # 64-bit address, hi dword set
    wf = core.run()
    assert [wf.vgpr[lane][5] for lane in range(4)] == \
        [0x11111111, 0x22222222, 0x33333333, 0x44444444]
    assert wf.vgpr[4][5] == 0x55667788
    # lanes never given an address read address 0: unwritten -> zero
    assert wf.vgpr[10][5] == 0
    # a memory instruction counts in the vector class
    assert wf.stats["vector"] == 1 and wf.stats["instructions"] == 2


def test_flat_store_then_load_round_trip():
    prog = [*flat("flat_store_dword", 2, data=10),
            *flat("flat_load_dword", 2, vdst=11),
            sopp("s_endpgm")]
    core = core_with(prog, lane_addrs={i: 0x100 + 4 * i for i in range(4)},
                     exec_mask=0xF)
    for lane in range(4):
        core.wf.vgpr[lane][10] = 0xA0000000 + lane
    wf = core.run()
    assert core.memory == {0x40: 0xA0000000, 0x41: 0xA0000001,
                           0x42: 0xA0000002, 0x43: 0xA0000003}
    assert [wf.vgpr[lane][11] for lane in range(4)] == \
        [0xA0000000, 0xA0000001, 0xA0000002, 0xA0000003]


def test_flat_dwordx4_store_and_dwordx2_load():
    prog = [*flat("flat_store_dwordx4", 2, data=10),
            *flat("flat_load_dwordx2", 2, vdst=20),
            sopp("s_endpgm")]
    core = core_with(prog, lane_addrs={0: 0x200}, exec_mask=0x1)
    for i in range(4):
        core.wf.vgpr[0][10 + i] = i + 1
    wf = core.run()
    assert core.memory == {0x80: 1, 0x81: 2, 0x82: 3, 0x83: 4}
    assert wf.vgpr[0][20] == 1 and wf.vgpr[0][21] == 2
    assert wf.vgpr[0][22] == 0  # beyond the X2 load: untouched


def test_flat_sub_dword_loads_extend():
    # dword at byte 0x200 is 0x80FF7F01: bytes 01 7F FF 80.
    cases = [
        ("flat_load_ubyte", 0x200, 0x00000001),
        ("flat_load_ubyte", 0x203, 0x00000080),
        ("flat_load_sbyte", 0x203, 0xFFFFFF80),
        ("flat_load_sbyte", 0x201, 0x0000007F),
        ("flat_load_ushort", 0x200, 0x00007F01),
        ("flat_load_ushort", 0x202, 0x000080FF),
        ("flat_load_sshort", 0x202, 0xFFFF80FF),
        ("flat_load_sshort", 0x200, 0x00007F01),
    ]
    for op, addr, expected in cases:
        prog = [*flat(op, 2, vdst=5), sopp("s_endpgm")]
        core = core_with(prog, memory={0x80: 0x80FF7F01},
                         lane_addrs={0: addr}, exec_mask=0x1)
        wf = core.run()
        assert wf.vgpr[0][5] == expected, (op, addr)


def test_flat_byte_and_short_stores_preserve_neighbours():
    prog = [*flat("flat_store_byte", 2, data=10),
            *flat("flat_store_short", 4, data=11),
            sopp("s_endpgm")]
    core = core_with(prog, memory={0x80: 0xAABBCCDD},
                     lane_addrs={0: 0x201}, exec_mask=0x1)
    core.wf.vgpr[0][4] = 0x202       # second address pair, in v[4:5]
    core.wf.vgpr[0][5] = 0
    core.wf.vgpr[0][10] = 0x11       # byte -> 0x201
    core.wf.vgpr[0][11] = 0x2233     # short -> 0x202..0x203
    core.run()
    assert core.memory[0x80] == 0x223311DD


def test_flat_offset_applies_unsigned():
    prog = [*flat("flat_load_dword", 2, vdst=5, offset=16),
            sopp("s_endpgm")]
    core = core_with(prog, memory={0x44: 0xCAFEBABE},
                     lane_addrs={0: 0x100}, exec_mask=0x1)
    wf = core.run()
    assert wf.vgpr[0][5] == 0xCAFEBABE  # 0x100 + 16 = byte 0x110


def test_exec_mask_gates_memory_access():
    prog = [*flat("flat_store_dword", 2, data=10),
            *flat("flat_load_dword", 2, vdst=11),
            sopp("s_endpgm")]
    core = core_with(prog, memory={0x40: 7, 0x42: 9},
                     lane_addrs={i: 0x100 + 4 * i for i in range(4)},
                     exec_mask=0b0101)  # lanes 0 and 2 only
    for lane in range(4):
        core.wf.vgpr[lane][10] = 0x1000 + lane
        core.wf.vgpr[lane][11] = 0xDEAD
    wf = core.run()
    # only the active lanes stored
    assert core.memory[0x40] == 0x1000 and core.memory[0x42] == 0x1002
    assert 0x41 not in core.memory and 0x43 not in core.memory
    # only the active lanes loaded; the others keep their old value
    assert wf.vgpr[0][11] == 0x1000 and wf.vgpr[2][11] == 0x1002
    assert wf.vgpr[1][11] == 0xDEAD and wf.vgpr[3][11] == 0xDEAD


def test_global_load_with_sgpr_base():
    # base in s[4:5] = 0x1000; per-lane VGPR offset 4*lane.
    prog = [*flat("flat_load_dword", 2, vdst=5, saddr=4,
                  seg=FLAT_SEG_GLOBAL),
            sopp("s_endpgm")]
    memory = {0x400 + i: 0x5000 + i for i in range(4)}
    core = core_with(prog, memory=memory,
                     sgpr_init=[0, 0, 0, 0, 0x1000, 0], exec_mask=0xF)
    for lane in range(4):
        core.wf.vgpr[lane][2] = 4 * lane
    wf = core.run()
    assert [wf.vgpr[lane][5] for lane in range(4)] == \
        [0x5000, 0x5001, 0x5002, 0x5003]


def test_global_signed_offset():
    prog = [*flat("flat_load_dword", 2, vdst=5, saddr=4,
                  seg=FLAT_SEG_GLOBAL, offset=-4),
            sopp("s_endpgm")]
    core = core_with(prog, memory={0x3FF: 0x99},
                     sgpr_init=[0, 0, 0, 0, 0x1000, 0], exec_mask=0x1)
    wf = core.run()
    assert wf.vgpr[0][5] == 0x99  # 0x1000 + 0 - 4 = byte 0xFFC


def test_global_saddr_off_uses_vgpr_pair():
    prog = [*flat("flat_load_dword", 2, vdst=5, saddr=FLAT_SADDR_OFF,
                  seg=FLAT_SEG_GLOBAL, offset=-4),
            sopp("s_endpgm")]
    core = core_with(prog, memory={0x3F: 0x77},
                     lane_addrs={0: 0x100}, exec_mask=0x1)
    wf = core.run()
    assert wf.vgpr[0][5] == 0x77  # pair address 0x100, offset -4


def test_bad_address_reads_zero_and_store_suppressed():
    prog = [*flat("flat_load_dword", 2, vdst=5, saddr=4,
                  seg=FLAT_SEG_GLOBAL, offset=-16),
            *flat("flat_store_dword", 2, data=5, saddr=4,
                  seg=FLAT_SEG_GLOBAL, offset=-16),
            sopp("s_endpgm")]
    # base 0 + VGPR offset 0 - 16 = -16: a bad address.
    core = core_with(prog, sgpr_init=[0, 0, 0, 0, 0, 0], exec_mask=0x1)
    core.wf.vgpr[0][5] = 0x55
    wf = core.run()
    assert wf.vgpr[0][5] == 0        # the load returned zero
    assert core.memory == {}         # the store was suppressed


def mem_kernel():
    # v5 = mem32[0x100]; mem32[0x200] = v5 + 1. Addresses arrive as
    # user data: s0 = 0x100, s1 = 0, s2 = 0x200.
    return [
        vop1("v_mov_b32", 2, sgpr_operand(0)),
        vop1("v_mov_b32", 3, sgpr_operand(1)),
        *flat("flat_load_dword", 2, vdst=5),
        vop2("v_add_i32", 6, 256 + 129, 5),   # v6 = 1 + v5
        vop1("v_mov_b32", 8, sgpr_operand(2)),
        vop1("v_mov_b32", 9, sgpr_operand(1)),
        *flat("flat_store_dword", 8, data=6),
        sopp("s_endpgm"),
    ]


def _seeded_machine():
    m = Machine()
    lo, hi = pm4.pgm_address_words(PGM)
    stream = []
    stream += [pm4.header3(pm4.IT_SET_SH_REG, 3),
               pm4.SH_COMPUTE_PGM_LO, lo, hi]
    stream += [pm4.header3(pm4.IT_SET_SH_REG, 4),
               pm4.SH_COMPUTE_USER_DATA_0, 0x100, 0, 0x200]
    stream += [pm4.header3(pm4.IT_WRITE_DATA, 4), 0, 0x100, 0, 0xAA]
    return m, stream


def test_machine_dispatch_runs_memory_kernel():
    m, stream = _seeded_machine()
    m.register_program(PGM, mem_kernel())
    stream += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    m.run_stream(stream)
    # WriteData's dword is still there; the kernel's store landed in
    # the same guest memory, one address space for both writers.
    assert m.memory[0x40] == 0xAA and m.memory[0x80] == 0xAB
    # and it matches the same kernel run bare on the core
    bare = ShaderCore(mem_kernel(), sgpr_init=[0x100, 0, 0x200],
                      memory={0x40: 0xAA})
    bare.run()
    assert m.memory == bare.memory


def test_shdr_staged_memory_kernel_matches_bare_run():
    # The item-10 acceptance at full width: the staged container's
    # kernel moves real shader memory traffic, and the machine's
    # guest memory matches the bare run byte for dword.
    container = build_shdr(mem_kernel(), rsrc1=63 | (15 << 6),
                           rsrc2=3 << 1,  # USER_SGPR = 3
                           usage_slots=[(2, 0, 0, 0)])
    m = Machine()
    stage_shdr(m, container, PGM)
    stream = []
    stream += [pm4.header3(pm4.IT_SET_SH_REG, 4),
               pm4.SH_COMPUTE_USER_DATA_0, 0x100, 0, 0x200]
    stream += [pm4.header3(pm4.IT_WRITE_DATA, 4), 0, 0x100, 0, 0xAA]
    stream += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    stream += [pm4.header3(pm4.IT_EVENT_WRITE_EOP, 1), 0]
    m.run_stream(stream)
    assert ("EventWriteEop", [0]) in m.events
    assert m.memory == {0x40: 0xAA, 0x80: 0xAB}


def test_flat_refusals():
    def refused(program):
        try:
            ShaderCore(program).run()
        except ValueError:
            return True
        return False

    endpgm = sopp("s_endpgm")
    # scratch segment: no scratch aperture is modelled
    assert refused([*flat("flat_load_dword", 2, vdst=5,
                          seg=FLAT_SEG_SCRATCH), endpgm])
    # LDS form: no LDS is modelled
    assert refused([*flat("flat_load_dword", 2, vdst=5, lds=1), endpgm])
    # an opcode outside the table (64 is flat_atomic_swap in the
    # gfx8 ISA; the atomic set is not built here). Stage A / V2,
    # 31 Dec 2026: this case previously used opcode 30, which the
    # gfx8 verification pass showed is flat_store_dwordx3 -- a real
    # store in the corrected table, not an unknown opcode.
    dw = (0x37 << 26) | (64 << 18)
    dw2 = 2 | (5 << 24)
    assert refused([dw, dw2, endpgm])
    # truncated: the second dword is missing
    assert refused(flat("flat_load_dword", 2, vdst=5)[:1])
    # a FLAT offset spilling past the 12-bit unsigned field
    assert refused([*flat("flat_load_dword", 2, vdst=5, offset=0x1000),
                    endpgm])
    # the disassembler refuses the same encodings
    try:
        disassemble([*flat("flat_load_dword", 2, vdst=5,
                           seg=FLAT_SEG_SCRATCH)])
    except ValueError:
        pass
    else:
        raise AssertionError("disassembler accepted the scratch segment")


def test_flat_disassembler_round_trip():
    corpus = []
    corpus += flat("flat_load_dword", 2, vdst=5)
    corpus += flat("flat_load_dwordx4", 2, vdst=8, offset=0x40)
    corpus += flat("flat_load_ubyte", 2, vdst=5, slc=1)
    corpus += flat("flat_store_dwordx2", 2, data=10)
    corpus += flat("flat_store_byte", 2, data=10, glc=1)
    corpus += flat("flat_load_dword", 2, vdst=5, saddr=4,
                   seg=FLAT_SEG_GLOBAL, offset=-8)
    corpus += flat("flat_store_dword", 3, data=7, saddr=6,
                   seg=FLAT_SEG_GLOBAL)
    corpus += flat("flat_load_dword", 2, vdst=5, seg=FLAT_SEG_GLOBAL,
                   offset=12)
    lines = disassemble(corpus)
    assert assemble(lines) == corpus
    # canonical text is pinned for the common forms
    assert disassemble(flat("flat_load_dword", 2, vdst=5)) == \
        ["flat_load_dword v5, v[2:3]"]
    assert disassemble(flat("flat_load_dword", 2, vdst=5, saddr=4,
                            seg=FLAT_SEG_GLOBAL, offset=-8)) == \
        ["global_load_dword v5, v2, s[4:5], off:-8"]
    assert disassemble(flat("flat_store_dwordx2", 2, data=10)) == \
        ["flat_store_dwordx2 v[2:3], v[10:11]"]

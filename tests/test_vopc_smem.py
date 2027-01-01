"""Stage B / V5 (1 Jan 2027): VOPC vector compares and SMEM scalar
memory loads/stores.

Expectations are hand-computed from the gfx8 record: VOPC opcode
ranges and the OP16/OP8 relation offsets (CLRX GcnInstrsVopc, GCN
1.2 tables), the SMEM field layout and opcode numbers (CLRX
GcnInstrsSmem, GCN 1.2 column). One raw worked-example vector per
family, built as literal dwords from the field layouts -- not
through this tree's assembler helpers -- per UPGRADE-INTEL item 13.
"""

from neo.gcn import (ShaderCore, sgpr_operand, smem, sopp, vop1,
                     vopc, bits_of_f32)

S_ENDPGM = 0xBF810000


def core_with(program, vgpr_seed=None, sgpr_init=None, memory=None,
              exec_mask=None):
    core = ShaderCore(program, sgpr_init=sgpr_init, memory=memory)
    if vgpr_seed:
        for lane in range(64):
            for reg, value in vgpr_seed(lane).items():
                core.wf.vgpr[lane][reg] = value
    if exec_mask is not None:
        core.wf.exec_mask = exec_mask
    return core


def test_vopc_raw_worked_example():
    # v_cmp_eq_i32 vcc, v1, v2 -- RAW: encoding 0x3E << 25 |
    # op 194 << 17 | vsrc1 2 << 9 | src0 1  ==  0x7D840401.
    core = core_with([0x7D840401, S_ENDPGM],
                     vgpr_seed=lambda lane: {1: lane, 2: 32})
    wf = core.run()
    # Only lane 32 compares equal.
    assert wf.vcc == 1 << 32


def test_vopc_lt_i32_per_lane():
    prog = [vopc("v_cmp_lt_i32", 1, 2), sopp("s_endpgm")]
    core = core_with(prog, vgpr_seed=lambda lane: {1: lane, 2: 32})
    wf = core.run()
    assert wf.vcc == (1 << 32) - 1  # lanes 0..31


def test_vopc_signed_vs_unsigned():
    # v1 = 0xFFFFFFFF: signed -1, unsigned 4294967295. v2 = 1.
    seed = lambda lane: {1: 0xFFFFFFFF, 2: 1}  # noqa: E731
    wf = core_with([vopc("v_cmp_lt_i32", 1, 2), sopp("s_endpgm")],
                   vgpr_seed=seed).run()
    assert wf.vcc == (1 << 64) - 1  # -1 < 1 signed, every lane
    wf = core_with([vopc("v_cmp_lt_u32", 1, 2), sopp("s_endpgm")],
                   vgpr_seed=seed).run()
    assert wf.vcc == 0  # 0xFFFFFFFF < 1 unsigned, no lane


def test_vopc_f32_relations():
    prog = [vop1("v_mov_b32", 1, sgpr_operand(0)),
            vop1("v_mov_b32", 2, sgpr_operand(1)),
            vopc("v_cmp_ge_f32", 1, 2),
            sopp("s_endpgm")]
    wf = ShaderCore(prog, sgpr_init=[bits_of_f32(2.5),
                                     bits_of_f32(2.5)]).run()
    assert wf.vcc == (1 << 64) - 1  # 2.5 >= 2.5
    wf = ShaderCore(prog, sgpr_init=[bits_of_f32(2.5),
                                     bits_of_f32(3.5)]).run()
    assert wf.vcc == 0


def test_vopc_inactive_lanes_are_zeroed():
    # EXEC covers only lanes 0..3; compares there are true, but the
    # VCC bits of inactive lanes must be zero, not stale.
    prog = [vopc("v_cmp_eq_i32", 1, 2), sopp("s_endpgm")]
    core = core_with(prog, vgpr_seed=lambda lane: {1: 7, 2: 7},
                     exec_mask=0b1111)
    core.wf.vcc = (1 << 64) - 1  # stale all-ones must not survive
    wf = core.run()
    assert wf.vcc == 0b1111


def test_vcmpx_writes_exec_and_vcc():
    prog = [
        vopc("v_cmpx_lt_i32", 1, 2),          # lanes < 32 stay active
        vop1("v_mov_b32", 3, sgpr_operand(0)),
        sopp("s_endpgm"),
    ]
    core = core_with(prog, vgpr_seed=lambda lane: {1: lane, 2: 32},
                     sgpr_init=[99])
    wf = core.run()
    assert wf.vcc == (1 << 32) - 1
    assert wf.exec_mask == (1 << 32) - 1
    assert all(wf.vgpr[lane][3] == 99 for lane in range(32))
    assert all(wf.vgpr[lane][3] == 0 for lane in range(32, 64))


def test_smem_raw_worked_example():
    # s_load_dword s4, s[0:1], 0x00 -- RAW first dword: encoding
    # 0x30 << 26 | op 0 << 18 | imm 1 << 17 | sdata 4 << 6 | sbase 0
    # == 0xC0020100; second dword is the offset, 0.
    memory = {16: 0xDEADBEEF}
    prog = [0xC0020100, 0x00000000, S_ENDPGM]
    wf = ShaderCore(prog, sgpr_init=[64, 0], memory=memory).run()
    assert wf.sgpr[4] == 0xDEADBEEF  # byte address 64 == dword 16


def test_smem_load_widths_and_offsets():
    memory = {16: 10, 17: 11, 18: 12, 19: 13, 20: 14, 21: 15,
              22: 16, 23: 17}
    prog = [
        *smem("s_load_dwordx4", 4, 0, offset=0),    # s4..s7 = 10..13
        *smem("s_load_dwordx2", 8, 0, offset=16),   # s8..s9 = 14, 15
        *smem("s_load_dword", 10, 0, offset=28),    # s10 = 17
        sopp("s_endpgm"),
    ]
    wf = ShaderCore(prog, sgpr_init=[64, 0], memory=memory).run()
    assert wf.sgpr[4:8] == [10, 11, 12, 13]
    assert wf.sgpr[8:10] == [14, 15]
    assert wf.sgpr[10] == 17


def test_smem_sgpr_offset_form():
    # IMM=0: the offset comes from an SGPR (s6 = 8 bytes, seeded
    # directly on the wavefront -- the form under test is the SMEM
    # encoding, not the move that would set the register).
    memory = {16: 111, 17: 222, 18: 333}
    prog = [*smem("s_load_dword", 5, 0, offset=6, imm=0),
            sopp("s_endpgm")]
    core = ShaderCore(prog, sgpr_init=[64, 0], memory=memory)
    core.wf.sgpr[6] = 8
    wf = core.run()
    assert wf.sgpr[5] == 333  # byte 64 + 8 == dword 18


def test_smem_store_dword():
    memory = {}
    prog = [
        *smem("s_store_dword", 4, 0, offset=8),
        *smem("s_store_dwordx2", 5, 0, offset=16),
        sopp("s_endpgm"),
    ]
    wf = ShaderCore(prog, sgpr_init=[64, 0, 0, 0, 0xAA, 0xBB, 0xCC],
                    memory=memory).run()
    assert memory[18] == 0xAA            # byte 64+8 == dword 18
    assert memory[20] == 0xBB and memory[21] == 0xCC
    assert wf.sgpr[4] == 0xAA            # stores do not consume SDATA


def test_smem_buffer_form_refused():
    # s_buffer_load_dword (op 8) takes a V# resource descriptor;
    # that layout is not in the sourced record, so it refuses.
    dw = (0x30 << 26) | (8 << 18) | (1 << 17) | (4 << 6)
    try:
        ShaderCore([dw, 0, S_ENDPGM], sgpr_init=[0, 0]).run()
    except ValueError as e:
        assert "S_BUFFER" in str(e)
    else:
        raise AssertionError("S_BUFFER_* form decoded on a guess")


def test_smem_unwritten_memory_reads_zero():
    prog = [*smem("s_load_dwordx16", 16, 0, offset=0), sopp("s_endpgm")]
    wf = ShaderCore(prog, sgpr_init=[4096, 0], memory={}).run()
    assert wf.sgpr[16:32] == [0] * 16

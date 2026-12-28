"""GCN core: scalar ops, EXEC-masked vector ops, float math, literals."""

from neo.gcn import (ShaderCore, sopp, sop1, sop2, vop1, vop2,
                     sgpr_operand, SRC_LITERAL, bits_of_f32, f32)


def run(program, sgpr_init=None):
    return ShaderCore(program, sgpr_init=sgpr_init).run()


def test_scalar_mov_and_add():
    prog = [
        sop1("s_mov_b32", 5, 129),          # s5 = 1 (inline)
        sop2("s_add_u32", 6, 5, 5),         # s6 = s5 + s5 -- SSRC1 is 7-bit: sgpr 5
        sopp("s_endpgm"),
    ]
    wf = run(prog)
    assert wf.sgpr[5] == 1
    assert wf.sgpr[6] == 2


def test_scalar_literal_constant():
    prog = [
        sop1("s_mov_b32", 7, SRC_LITERAL), 0xDEADBEEF,
        sopp("s_endpgm"),
    ]
    wf = run(prog)
    assert wf.sgpr[7] == 0xDEADBEEF
    assert wf.pc == 12  # literal dword consumed


def test_vector_mov_from_user_sgpr():
    prog = [
        vop1("v_mov_b32", 3, sgpr_operand(0)),   # v3 = s0 on every lane
        sopp("s_endpgm"),
    ]
    wf = run(prog, sgpr_init=[77])
    assert all(wf.vgpr[lane][3] == 77 for lane in range(64))


def test_vector_int_add_per_lane():
    prog = [
        vop1("v_mov_b32", 1, sgpr_operand(0)),   # v1 = 10
        vop1("v_mov_b32", 2, sgpr_operand(1)),   # v2 = 32
        vop2("v_add_i32", 3, 1, 2),              # v3 = v1 + v2
        sopp("s_endpgm"),
    ]
    wf = run(prog, sgpr_init=[10, 32])
    assert all(wf.vgpr[lane][3] == 42 for lane in range(64))


def test_exec_mask_limits_writes():
    prog = [
        vop1("v_mov_b32", 4, sgpr_operand(0)),
        sopp("s_endpgm"),
    ]
    core = ShaderCore(prog, sgpr_init=[9])
    core.wf.exec_mask = 0b1010  # lanes 1 and 3 only
    wf = core.run()
    assert wf.vgpr[1][4] == 9 and wf.vgpr[3][4] == 9
    assert wf.vgpr[0][4] == 0 and wf.vgpr[2][4] == 0


def test_vector_float_mul():
    prog = [
        vop1("v_mov_b32", 1, sgpr_operand(0)),   # 1.5f bits
        vop1("v_mov_b32", 2, sgpr_operand(1)),   # 2.0f bits
        vop2("v_mul_f32", 3, 1, 2),
        sopp("s_endpgm"),
    ]
    wf = run(prog, sgpr_init=[bits_of_f32(1.5), bits_of_f32(2.0)])
    assert all(f32(wf.vgpr[lane][3]) == 3.0 for lane in range(64))


def test_stats_counted():
    prog = [sop1("s_mov_b32", 1, 129), vop1("v_mov_b32", 1, sgpr_operand(1)),
            sopp("s_endpgm")]
    wf = run(prog)
    assert wf.stats == {"scalar": 2, "vector": 1, "instructions": 3}

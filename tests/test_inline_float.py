"""Inline float constants in vector src0 slots (regression).

Caught by the Triple-PlayStation PoC (28 Dec 2026): the inline float
constants live in scalar operand space (SRC_TWO = 2.0, SRC_HALF = 0.5);
in a VOP src0 slot they must be encoded 256 + code. A bare 240-248
there reads a VGPR instead -- the kernel executes with correct
instruction counts and silently produces wrong (zeroed) results.
"""

from neo.gcn import SRC_HALF, SRC_TWO, ShaderCore, f32, sopp, vop1, vop2, sgpr_operand


def _run(program, sgpr_init):
    return ShaderCore(program, sgpr_init=sgpr_init).run()


def test_inline_float_constants_in_vector_src0():
    from neo.gcn import bits_of_f32
    prog = [
        vop1("v_mov_b32", 0, sgpr_operand(0)),        # v0 = s0 = 1.5
        vop2("v_mul_f32", 0, 256 + SRC_TWO, 0),       # v0 *= 2.0
        vop2("v_add_f32", 0, 256 + SRC_HALF, 0),      # v0 += 0.5
        sopp("s_endpgm"),
    ]
    wf = _run(prog, [bits_of_f32(1.5)])
    assert f32(wf.vgpr[0][0]) == 3.5


def test_bare_small_code_in_src0_is_a_vgpr_not_a_constant():
    # The trap, pinned: src0 = 240 reads VGPR 240 (zero), not 0.5.
    from neo.gcn import bits_of_f32
    prog = [
        vop1("v_mov_b32", 0, sgpr_operand(0)),        # v0 = 1.5
        vop2("v_mul_f32", 0, 240, 0),                 # v0 = VGPR240(0) * v0
        sopp("s_endpgm"),
    ]
    wf = _run(prog, [bits_of_f32(1.5)])
    assert f32(wf.vgpr[0][0]) == 0.0

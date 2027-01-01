"""Stage B / V7 (1 Jan 2027): VOP3A single-precision three-operand
forms with clamp/omod, ABS/NEG input modifiers, manual vectors and
FP32 last-bit discipline.

The FMA/MAD distinction is the sharp edge: v_fma_f32 (gfx8 op 459)
rounds once (the exact product-plus-sum, computed here with
Fraction arithmetic); v_mad_f32 (op 449) rounds the product to FP32
first. The vector below separates them by construction: with
a = b = 1 + 2**-23 and c = -(1 + 2**-22), the exact FMA result is
2**-46 (the product's low bit survives), while MAD's rounded
product is exactly 1 + 2**-22 and cancels c to 0.
"""

from neo.gcn import (ShaderCore, decode_instruction, sgpr_operand, sopp,
                     vop3a, bits_of_f32, f32)

S_ENDPGM = 0xBF810000


def run_vop3a(program, seed):
    core = ShaderCore(program)
    for lane in range(64):
        for reg, value in seed.items():
            core.wf.vgpr[lane][reg] = value
    return core.run()


def test_fma_raw_worked_example():
    # v_fma_f32 v5, v1, v2, v3 -- RAW: dw0 = encoding 0x34 << 26 |
    # op 459 << 16 | vdst 5 == 0xD1CB0005; dw1 = src0 1 | src1 2
    # << 9 | src2 3 << 18 == 0x000C0401.
    wf = run_vop3a([0xD1CB0005, 0x000C0401, S_ENDPGM],
                   {1: bits_of_f32(1.5), 2: bits_of_f32(2.0),
                    3: bits_of_f32(0.25)})
    assert all(wf.vgpr[lane][5] == bits_of_f32(3.25) for lane in range(64))


def test_fma_vs_mad_last_bit():
    a = bits_of_f32(1.0 + 2 ** -23)
    c = bits_of_f32(-(1.0 + 2 ** -22))
    seed = {1: a, 2: a, 3: c}
    wf = run_vop3a([*vop3a("v_fma_f32", 5, 1, 2, 3), S_ENDPGM], seed)
    assert all(wf.vgpr[lane][5] == bits_of_f32(2 ** -46)
               for lane in range(64))
    wf = run_vop3a([*vop3a("v_mad_f32", 5, 1, 2, 3), S_ENDPGM], seed)
    assert all(wf.vgpr[lane][5] == 0 for lane in range(64))


def test_vop3a_two_operand_forms():
    seed = {1: bits_of_f32(1.5), 2: bits_of_f32(2.25)}
    for name, expect in (("v_add_f32", 3.75), ("v_sub_f32", -0.75),
                         ("v_mul_f32", 3.375)):
        wf = run_vop3a([*vop3a(name, 5, 1, 2), S_ENDPGM], seed)
        assert all(f32(wf.vgpr[lane][5]) == expect for lane in range(64)), name


def test_vop3a_min3_max3_med3():
    seed = {1: bits_of_f32(3.0), 2: bits_of_f32(1.0), 3: bits_of_f32(2.0)}
    for name, expect in (("v_min3_f32", 1.0), ("v_max3_f32", 3.0),
                         ("v_med3_f32", 2.0)):
        wf = run_vop3a([*vop3a(name, 5, 1, 2, 3), S_ENDPGM], seed)
        assert all(f32(wf.vgpr[lane][5]) == expect for lane in range(64)), name


def test_vop3a_clamp_and_omod():
    seed = {1: bits_of_f32(2.0), 2: bits_of_f32(3.0),
            3: bits_of_f32(0.5)}
    # FMA = 6.5, clamped to [0, 1] -> 1.0.
    wf = run_vop3a([*vop3a("v_fma_f32", 5, 1, 2, 3, clamp=1),
                    S_ENDPGM], seed)
    assert all(f32(wf.vgpr[lane][5]) == 1.0 for lane in range(64))
    # OMOD mul:2 applies before clamp: (0.2 + 0.2) * 2 = 0.8.
    seed2 = {1: bits_of_f32(0.2), 2: bits_of_f32(0.2)}
    wf = run_vop3a([*vop3a("v_add_f32", 5, 1, 2, omod=1), S_ENDPGM],
                   seed2)
    assert all(wf.vgpr[lane][5] == bits_of_f32(
        f32(bits_of_f32(0.2 + 0.2)) * 2.0) for lane in range(64))
    # OMOD div:2: (1.5 * 2.0) / 2 = 1.5.
    wf = run_vop3a([*vop3a("v_mul_f32", 5, 1, 2, omod=3),
                    S_ENDPGM], {1: bits_of_f32(1.5), 2: bits_of_f32(2.0)})
    assert all(f32(wf.vgpr[lane][5]) == 1.5 for lane in range(64))
    # Negative result clamps to +0.0.
    wf = run_vop3a([*vop3a("v_sub_f32", 5, 1, 2, clamp=1), S_ENDPGM],
                   {1: bits_of_f32(1.0), 2: bits_of_f32(2.0)})
    assert all(wf.vgpr[lane][5] == 0 for lane in range(64))


def test_vop3a_abs_neg_modifiers():
    # -|v1| + v2 with v1 = -1.5, v2 = 0.5 -> -1.5 + 0.5 = -1.0.
    wf = run_vop3a(
        [*vop3a("v_add_f32", 5, 1, 2, abs_=0b001, neg=0b001), S_ENDPGM],
        {1: bits_of_f32(-1.5), 2: bits_of_f32(0.5)})
    assert all(f32(wf.vgpr[lane][5]) == -1.0 for lane in range(64))
    # Scalar (SGPR) sources work in the 9-bit space too.
    prog = [*vop3a("v_mul_f32", 5, sgpr_operand(0), 1), S_ENDPGM]
    core = ShaderCore(prog, sgpr_init=[bits_of_f32(4.0)])
    for lane in range(64):
        core.wf.vgpr[lane][1] = bits_of_f32(0.25)
    wf = core.run()
    assert all(f32(wf.vgpr[lane][5]) == 1.0 for lane in range(64))


def test_vop3a_literal_source_refused():
    dw = vop3a("v_fma_f32", 5, 1, 2, 3)
    dw[1] = (dw[1] & ~(0x1FF << 18)) | (511 << 18)  # SRC2 = literal
    try:
        ShaderCore([*dw, S_ENDPGM]).run()
    except ValueError as e:
        assert "literal" in str(e)
    else:
        raise AssertionError("VOP3A literal source decoded")


def test_vop3a_opsel_refused():
    dw = vop3a("v_fma_f32", 5, 1, 2, 3)
    dw[0] |= 1 << 11  # OPSEL: 16-bit half selection, not modelled
    try:
        ShaderCore([*dw, S_ENDPGM]).run()
    except ValueError as e:
        assert "OPSEL" in str(e)
    else:
        raise AssertionError("VOP3A OPSEL silently dropped")


def test_vop3p_encoding_still_quarantined():
    # A first dword with the VOP3P prefix byte 11010011 must refuse
    # in both the executor and the disassembler -- Stage B did not
    # lift the quarantine.
    prog = [0xD3000000, 0x00000000, S_ENDPGM]
    for fn in (lambda: ShaderCore(prog).run(),
               lambda: decode_instruction(prog, 0)):
        try:
            fn()
        except ValueError as e:
            assert "VOP3P" in str(e)
        else:
            raise AssertionError("VOP3P encoding decoded")

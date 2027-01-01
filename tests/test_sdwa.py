"""Stage B / V8 (1 Jan 2027): SDWA sub-dword addressing, gfx8 layout
(research report section 4.2).

Acceptance: a byte-slice kernel with hand-computed outputs. The
SDWA dword's fields (positions within the dword): SRC0 [7:0],
DST_SEL [10:8], DST_UNUSED [12:11], CLAMP [13], SRC0_SEL [18:16],
SRC0_SEXT [19], SRC0_NEG [20], SRC0_ABS [21], SRC1_SEL [26:24],
SRC1_SEXT [27], SRC1_NEG [28], SRC1_ABS [29].
"""

from neo.gcn import (SRC_SDWA, ShaderCore, sdwa_dword, sgpr_operand,
                     sopp, vop1, vop2)

S_ENDPGM = 0xBF810000
BYTE0, BYTE1, BYTE2, BYTE3, WORD_LO, WORD_HI, DWORD = range(7)
PAD_ZERO, PAD_SEXT, PRESERVE = range(3)


def seeded(program, seed):
    core = ShaderCore(program)
    for lane in range(64):
        for reg, value in seed.items():
            core.wf.vgpr[lane][reg] = value
    return core.run()


def test_sdwa_raw_worked_example():
    # v_add_i32 v3, v1, v2 with SDWA -- RAW: dw0 = VOP2 op 25 << 25
    # | vdst 3 << 17 | vsrc1 2 << 9 | src0 code 505 (SDWA) ==
    # 0x320605F9; SDWA dword = src0 1 | dst_sel byte1 << 8 |
    # dst_unused preserve << 11 | src0_sel byte0 << 16 |
    # src1_sel byte1 << 24 == 0x01001101.
    # v1 = 0xAABBCCDD (byte0 0xDD), v2 = 0x11223344 (byte1 0x33):
    # sum 0x110, truncated to byte 0x10, placed at byte1 of v3
    # (preserving the rest, which starts at 0) -> 0x00001000.
    wf = seeded([0x320605F9, 0x01001101, S_ENDPGM],
                {1: 0xAABBCCDD, 2: 0x11223344, 3: 0})
    assert all(wf.vgpr[lane][3] == 0x00001000 for lane in range(64))


def test_sdwa_byte_slice_kernel():
    # The acceptance kernel: add byte0 of v1 to byte1 of v2 into
    # byte1 of v3, preserving v3's other bytes.
    prog = [
        vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
        sdwa_dword(1, dst_sel=BYTE1, dst_unused=PRESERVE,
                   src0_sel=BYTE0, src1_sel=BYTE1),
        sopp("s_endpgm"),
    ]
    wf = seeded(prog, {1: 0xAABBCCDD, 2: 0x11223344, 3: 0xFF00FF00})
    # byte1 was 0xFF; 0xDD + 0x33 = 0x110 -> 0x10. Others preserved.
    assert all(wf.vgpr[lane][3] == 0xFF001000 for lane in range(64))


def test_sdwa_pad_zero_clears_unselected():
    prog = [
        vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
        sdwa_dword(1, dst_sel=BYTE1, dst_unused=PAD_ZERO,
                   src0_sel=BYTE0, src1_sel=BYTE1),
        sopp("s_endpgm"),
    ]
    wf = seeded(prog, {1: 0xAABBCCDD, 2: 0x11223344, 3: 0xFF00FF00})
    assert all(wf.vgpr[lane][3] == 0x00001000 for lane in range(64))


def test_sdwa_mov_word_slice():
    # v_mov_b32 v4, v1 sdwa: byte3 of v1 (0xAA) into the high word
    # of v4, preserving the low word.
    prog = [
        vop1("v_mov_b32", 4, 256 + SRC_SDWA),
        sdwa_dword(1, dst_sel=WORD_HI, dst_unused=PRESERVE,
                   src0_sel=BYTE3),
        sopp("s_endpgm"),
    ]
    wf = seeded(prog, {1: 0xAABBCCDD, 4: 0x12345678})
    assert all(wf.vgpr[lane][4] == 0x00AA5678 for lane in range(64))


def test_sdwa_sign_extended_source():
    # byte0 of v1 is 0x80; with SRC0_SEXT the addend is 0xFFFFFF80.
    prog = [
        vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
        sdwa_dword(1, dst_sel=DWORD, src0_sel=BYTE0, src0_sext=1,
                   src1_sel=BYTE0),
        sopp("s_endpgm"),
    ]
    wf = seeded(prog, {1: 0x00000080, 2: 0})
    assert all(wf.vgpr[lane][3] == 0xFFFFFF80 for lane in range(64))
    # Without SEXT the same slice is 0x00000080.
    prog[1] = sdwa_dword(1, dst_sel=DWORD, src0_sel=BYTE0,
                         src1_sel=BYTE0)
    wf = seeded(prog, {1: 0x00000080, 2: 0})
    assert all(wf.vgpr[lane][3] == 0x00000080 for lane in range(64))


def test_sdwa_pad_sext():
    # Result byte 0x80 (sign bit set) at byte1 with PAD_SEXT: bits
    # above the slice fill with the sign, bits below stay zero.
    prog = [
        vop1("v_mov_b32", 4, 256 + SRC_SDWA),
        sdwa_dword(1, dst_sel=BYTE1, dst_unused=PAD_SEXT,
                   src0_sel=BYTE0),
        sopp("s_endpgm"),
    ]
    wf = seeded(prog, {1: 0x00000080, 4: 0})
    assert all(wf.vgpr[lane][4] == 0xFFFF8000 for lane in range(64))


def test_sdwa_reserved_select_refused():
    prog = [
        vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
        sdwa_dword(1, dst_sel=7),
        sopp("s_endpgm"),
    ]
    try:
        seeded(prog, {1: 1, 2: 2})
    except ValueError as e:
        assert "reserved" in str(e)
    else:
        raise AssertionError("SDWA select 7 decoded")


def test_sdwa_scalar_source_still_works_via_mov():
    # Sanity: the non-SDWA path is untouched by the SDWA branch.
    prog = [vop1("v_mov_b32", 4, sgpr_operand(0)), sopp("s_endpgm")]
    wf = ShaderCore(prog, sgpr_init=[42]).run()
    assert all(wf.vgpr[lane][4] == 42 for lane in range(64))

"""Stage A / V2 (31 Dec 2026): the gfx8 opcode-number verification pass.

Two kinds of pin here, per UPGRADE-INTEL.md items 13 and 20:

1. The opcode tables themselves, pinned to the gfx8 (GCN 1.2) values
   verified against the CLRX GCN ISA opcode tables (GCN 1.2 columns),
   cross-checked against LLVM's AMDGPU tables and Mesa's
   aco_opcodes.py gfx8 column. The full per-entry register is in
   DESIGN.md.

2. One manual worked-example vector per opcode family: programs
   built as RAW DWORDS from the manual field layouts -- not through
   this tree's assembler helpers -- with hand-computed expected
   results. A self-consistent assembler/decoder pair cannot catch a
   wrong layout or a wrong opcode number (the v0.2.1 PM4 lesson);
   raw vectors can, and did: this pass fixed SOP1 s_mov_b32 (3 -> 0),
   VOP2 v_add_f32 / v_sub_f32 / v_mul_f32 (3/4/7 -> 1/2/5), the FLAT
   gfx8 renumbering, and the SOP2 and VOP2 field layouts.
"""

from neo.gcn import (FLAT_OPS, SOP1_OPS, SOP2_OPS, SOPP_OPS, VOP1_OPS,
                     VOP2_OPS, ShaderCore, bits_of_f32, f32)

S_ENDPGM = 0xBF810000  # SOPP: encoding 0x17F << 23, op 1 << 16


def test_tables_are_the_gfx8_values():
    # Stage B (1 Jan 2027) extended SOPP/SOP1 with the branch and
    # saveexec families; every Stage A entry below is unchanged --
    # the extensions are pinned here in full so a silent renumber
    # of either generation's entries fails this test.
    assert SOPP_OPS == {0: "s_nop", 1: "s_endpgm", 12: "s_waitcnt",
                        2: "s_branch", 4: "s_cbranch_scc0",
                        5: "s_cbranch_scc1", 6: "s_cbranch_vccz",
                        7: "s_cbranch_vccnz", 8: "s_cbranch_execz",
                        9: "s_cbranch_execnz"}
    assert SOP1_OPS == {0: "s_mov_b32", 1: "s_mov_b64",
                        32: "s_and_saveexec_b64", 33: "s_or_saveexec_b64",
                        34: "s_xor_saveexec_b64",
                        35: "s_andn2_saveexec_b64",
                        36: "s_orn2_saveexec_b64",
                        37: "s_nand_saveexec_b64", 38: "s_nor_saveexec_b64",
                        39: "s_xnor_saveexec_b64"}
    assert SOP2_OPS == {0: "s_add_u32", 1: "s_sub_u32"}
    assert VOP1_OPS == {1: "v_mov_b32"}
    assert VOP2_OPS == {1: "v_add_f32", 2: "v_sub_f32", 5: "v_mul_f32",
                        25: "v_add_i32", 26: "v_sub_i32"}
    assert FLAT_OPS == {
        16: "flat_load_ubyte", 17: "flat_load_sbyte",
        18: "flat_load_ushort", 19: "flat_load_sshort",
        20: "flat_load_dword", 21: "flat_load_dwordx2",
        22: "flat_load_dwordx3", 23: "flat_load_dwordx4",
        24: "flat_store_byte", 26: "flat_store_short",
        28: "flat_store_dword", 29: "flat_store_dwordx2",
        30: "flat_store_dwordx3", 31: "flat_store_dwordx4",
    }


def test_worked_example_sopp():
    # s_nop (0xBF800000), s_waitcnt 0 (0xBF8C0000), s_endpgm.
    wf = ShaderCore([0xBF800000, 0xBF8C0000, S_ENDPGM]).run()
    assert wf.halted and wf.stats["scalar"] == 3
    assert wf.simplifications and \
        wf.simplifications[0]["instruction"] == "s_waitcnt"


def test_worked_example_sop1():
    # s_mov_b32 s5, s1 -- SOP1: 0x17D << 23 | sdst 5 << 16 | op 0 << 8 | ssrc0 1
    wf = ShaderCore([0xBE850001, S_ENDPGM],
                    sgpr_init=[0, 0x1234]).run()
    assert wf.sgpr[5] == 0x1234


def test_worked_example_sop2():
    # s_add_u32 s6, s5, s4 -- SOP2: 10 << 30 | op 0 << 23 | sdst 6 << 16
    #                             | ssrc1 4 << 8 | ssrc0 5
    # s_sub_u32 s7, s5, s4 -- op 1 << 23, sdst 7
    wf = ShaderCore([0x80060405, 0x80870405, S_ENDPGM],
                    sgpr_init=[0, 0, 0, 0, 12, 30]).run()
    assert wf.sgpr[6] == 42
    assert wf.sgpr[7] == 18


def _core_with_vgprs(program, vgprs):
    core = ShaderCore(program)
    for lane in range(64):
        for reg, value in vgprs.items():
            core.wf.vgpr[lane][reg] = value
    return core


def test_worked_example_vop1():
    # v_mov_b32 v3, s0 -- VOP1: 0x3F << 25 | vdst 3 << 17 | op 1 << 9 | src0 256
    wf = ShaderCore([0x7E060300, S_ENDPGM], sgpr_init=[77]).run()
    assert all(wf.vgpr[lane][3] == 77 for lane in range(64))


def test_worked_example_vop2_float():
    # v_add_f32 v3, v1, v2 -- VOP2: op 1 << 25 | vdst 3 << 17 | vsrc1 2 << 9 | src0 1
    # v_mul_f32 v5, v1, v2 -- op 5 << 25 | vdst 5 << 17 | vsrc1 2 << 9 | src0 1
    core = _core_with_vgprs(
        [0x02060401, 0x0A0A0401, S_ENDPGM],
        {1: bits_of_f32(1.5), 2: bits_of_f32(2.25)})
    wf = core.run()
    assert all(f32(wf.vgpr[lane][3]) == 3.75 for lane in range(64))
    assert all(f32(wf.vgpr[lane][5]) == 3.375 for lane in range(64))


def test_worked_example_vop2_int():
    # v_add_i32 v6, v1, v2 -- op 25 << 25 | vdst 6 << 17 | vsrc1 2 << 9 | src0 1
    # (gfx8 name for op 25 is v_add_u32; the number is the gfx8 one.)
    core = _core_with_vgprs([0x320C0401, S_ENDPGM], {1: 10, 2: 32})
    wf = core.run()
    assert all(wf.vgpr[lane][6] == 42 for lane in range(64))


def test_worked_example_flat():
    # flat_load_dword v5, v[2:3] -- dw0: 0x37 << 26 | op 20 << 18
    # dw1: addr 2 | vdst 5 << 24. Address pair is (0, 0) -> byte 0.
    core = ShaderCore([0xDC500000, 0x05000002, S_ENDPGM],
                      memory={0: 0xCAFEBABE})
    wf = core.run()
    assert all(wf.vgpr[lane][5] == 0xCAFEBABE for lane in range(64))
    # flat_store_dword v[2:3], v5 -- dw0: 0x37 << 26 | op 28 << 18
    # dw1: addr 2 | data 5 << 8. Stores v5 (0xAA) at byte 0.
    core = _core_with_vgprs([0xDC700000, 0x00000502, S_ENDPGM], {5: 0xAA})
    core.run()
    assert core.memory[0] == 0xAA

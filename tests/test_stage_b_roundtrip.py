"""Stage B (1 Jan 2027): disassembler round-trips for the new
families -- decode -> print -> re-encode -> byte-equal, the
decoder's acceptance test (UPGRADE-INTEL item 12), extended to
SOPC, the SOP1 64-bit/saveexec forms, SOPP branches, VOPC, SMEM,
VOP3A and SDWA. Canonical text forms for the new families:

    s_branch -4
    s_cmp_le_i32 s6, s7
    s_and_saveexec_b64 s[4:5], vcc
    s_mov_b64 exec, s[4:5]
    v_cmp_lt_i32 vcc, v1, v2
    s_load_dwordx2 s[4:5], s[0:1], 0x40
    s_load_dword s5, s[0:1], s6
    s_store_dword s4, s[0:1], 0x8 glc
    v_fma_f32_e64 v5, -|v1|, v2, v3 mul:2 clamp
    v_add_i32 v3, v1, v2 sdwa:dst=byte1,du=preserve,s0=byte0,s1=byte2
"""

from neo.gcn import (SRC_SDWA, assemble, disassemble, sdwa_dword, smem,
                     sop1, sop2, sopc, sopp, vop1, vop2, vop3a, vopc)

PROGRAM = [
    sop1("s_mov_b32", 5, 128),
    sop2("s_add_u32", 5, 5, 6),
    sopc("s_cmp_le_i32", 5, 7),
    sopp("s_cbranch_scc1", -3),
    sopp("s_branch", 2),
    vopc("v_cmp_lt_i32", 1, 2),
    vopc("v_cmpx_eq_f32", 3, 4),
    sop1("s_and_saveexec_b64", 4, 106),
    sop1("s_or_saveexec_b64", 6, 106),
    sop1("s_mov_b64", 126, 4),
    sop1("s_mov_b64", 8, 126),
    *smem("s_load_dwordx2", 4, 0, offset=0x40),
    *smem("s_load_dword", 5, 0, offset=6, imm=0),
    *smem("s_store_dword", 4, 0, offset=8, glc=1),
    *smem("s_load_dwordx16", 16, 2, offset=0),
    *vop3a("v_fma_f32", 5, 1, 2, 3),
    *vop3a("v_add_f32", 6, 1, 2, abs_=0b001, neg=0b001, omod=1,
           clamp=1),
    *vop3a("v_med3_f32", 7, 1, 2, 3, neg=0b100),
    *vop3a("v_mul_f32", 8, 260, 1),
    vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
    sdwa_dword(1, dst_sel=1, dst_unused=2, src0_sel=0, src1_sel=2),
    vop1("v_mov_b32", 4, 256 + SRC_SDWA),
    sdwa_dword(1, dst_sel=5, dst_unused=2, src0_sel=3, src0_sext=1),
    sopp("s_endpgm"),
]


def test_stage_b_round_trip_byte_equal():
    lines = disassemble(PROGRAM)
    assert assemble(lines) == PROGRAM


def test_stage_b_canonical_text():
    lines = disassemble(PROGRAM)
    assert "s_cbranch_scc1 -3" in lines
    assert "s_branch 2" in lines
    assert "s_cmp_le_i32 s5, s7" in lines
    assert "v_cmp_lt_i32 vcc, v1, v2" in lines
    assert "v_cmpx_eq_f32 vcc, v3, v4" in lines
    assert "s_and_saveexec_b64 s[4:5], vcc" in lines
    assert "s_mov_b64 exec, s[4:5]" in lines
    assert "s_mov_b64 s[8:9], exec" in lines
    assert "s_load_dwordx2 s[4:5], s[0:1], 0x40" in lines
    assert "s_load_dword s5, s[0:1], s6" in lines
    assert "s_store_dword s4, s[0:1], 0x8 glc" in lines
    assert "s_load_dwordx16 s[16:31], s[2:3], 0x0" in lines
    assert "v_fma_f32_e64 v5, v1, v2, v3" in lines
    assert "v_add_f32_e64 v6, -|v1|, v2 mul:2 clamp" in lines
    assert "v_med3_f32_e64 v7, v1, v2, -v3" in lines
    assert ("v_add_i32 v3, v1, v2 "
            "sdwa:dst=byte1,du=preserve,s0=byte0,s1=byte2") in lines
    assert ("v_mov_b32 v4, v1 "
            "sdwa:dst=word_hi,du=preserve,s0=byte3,s1=dword,s0sext") in lines

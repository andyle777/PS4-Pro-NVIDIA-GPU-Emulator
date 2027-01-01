"""Stage B / V6 (1 Jan 2027): control flow and divergence.

Acceptance (research report Stage 1-2, via the Stage B brief): a
scalar loop summing 1..N, and a divergent-branch kernel built on the
hardware idiom -- v_cmp -> s_and_saveexec -> branch side A ->
restore -> s_andn2_saveexec -> branch side B -> restore -- with
hand-computed per-lane outputs. Branch targets follow the manual:
PC = PC + 4 + signext(SIMM16) * 4.
"""

from neo.gcn import (SRC_LITERAL, ShaderCore, sgpr_operand, sop1, sop2,
                     sopc, sopp, vop1, vopc)

S_ENDPGM = 0xBF810000
ALL = (1 << 64) - 1


def test_branch_raw_worked_example():
    # s_branch +1 -- RAW: encoding 0x17F << 23 | op 2 << 16 | simm 1
    # == 0xBF820001. Skips the move; s5 stays 0.
    prog = [0xBF820001, sop1("s_mov_b32", 5, 129), S_ENDPGM]
    wf = ShaderCore(prog).run()
    assert wf.sgpr[5] == 0
    assert wf.halted


def test_scalar_loop_sums_1_to_n():
    # s5 = sum, s6 = i, s7 = N = 10. Dwords:
    #   0: s_mov_b32 s5, 0        4: (loop) s_add_u32 s5, s5, s6
    #   1: s_mov_b32 s6, 1        5: s_add_u32 s6, s6, 1
    #   2: s_mov_b32 s7, lit      6: s_cmp_le_i32 s6, s7
    #   3: 10 (the literal)       7: s_cbranch_scc1 -4  (-> dword 4)
    #                             8: s_endpgm
    prog = [
        sop1("s_mov_b32", 5, 128),              # 0: sum = 0
        sop1("s_mov_b32", 6, 129),              # 1: i = 1
        sop1("s_mov_b32", 7, SRC_LITERAL), 10,  # 2-3: N = 10
        sop2("s_add_u32", 5, 5, 6),             # 4: sum += i
        sop2("s_add_u32", 6, 6, 129),           # 5: i += 1 (inline 1)
        sopc("s_cmp_le_i32", 6, 7),             # 6: SCC = (i <= N)
        sopp("s_cbranch_scc1", -4),             # 7: loop while SCC
        sopp("s_endpgm"),                       # 8
    ]
    wf = ShaderCore(prog).run()
    assert wf.sgpr[5] == 55       # 1 + 2 + ... + 10
    assert wf.sgpr[6] == 11       # loop exit value of i
    assert wf.scc == 0            # final compare was false


def test_sopc_and_cbranch_scc0():
    prog = [
        sop1("s_mov_b32", 5, 129),        # s5 = 1
        sopc("s_cmp_eq_i32", 5, 129),     # SCC = (1 == 1) = 1
        sopp("s_cbranch_scc0", 1),        # not taken: skip nothing
        sop1("s_mov_b32", 6, 129),        # s6 = 1 (reached)
        sopc("s_cmp_lg_i32", 5, 129),     # SCC = (1 != 1) = 0
        sopp("s_cbranch_scc0", 1),        # taken: skip the next
        sop1("s_mov_b32", 6, 130),        # skipped (would set -1)
        sopp("s_endpgm"),
    ]
    wf = ShaderCore(prog).run()
    assert wf.sgpr[6] == 1


def test_saveexec_raw_worked_example():
    # s_and_saveexec_b64 s[4:5], vcc -- RAW: encoding 0x17D << 23 |
    # sdst 4 << 16 | op 32 << 8 | ssrc0 106 == 0xBE84206A.
    core = ShaderCore([0xBE84206A, S_ENDPGM])
    core.wf.vcc = 0b1010
    wf = core.run()
    assert wf.sgpr[4] == 0xFFFFFFFF and wf.sgpr[5] == 0xFFFFFFFF
    assert wf.exec_mask == 0b1010  # old EXEC saved, EXEC &= VCC


def test_mov_b64_exec_round_trip():
    prog = [
        sop1("s_mov_b64", 8, 126),        # s[8:9] = EXEC
        sop1("s_mov_b32", 126, 128),      # exec_lo = 0
        sop1("s_mov_b64", 126, 8),        # EXEC = s[8:9] (restore)
        sopp("s_endpgm"),
    ]
    core = ShaderCore(prog)
    core.wf.exec_mask = 0xDEADBEEFCAFEF00D
    wf = core.run()
    assert wf.exec_mask == 0xDEADBEEFCAFEF00D
    assert wf.sgpr[8] == 0xCAFEF00D and wf.sgpr[9] == 0xDEADBEEF


def divergent_kernel():
    """The acceptance kernel. Per lane: v1 = lane id. Lanes < 32
    take side A (v3 = 100), lanes >= 32 take side B (v3 = 200)."""
    return [
        vop1("v_mov_b32", 2, sgpr_operand(0)),   # v2 = 32 (threshold)
        vopc("v_cmp_lt_i32", 1, 2),              # VCC = lane < 32
        sop1("s_and_saveexec_b64", 4, 106),      # save EXEC; EXEC &= VCC
        vop1("v_mov_b32", 3, sgpr_operand(1)),   # side A: v3 = 100
        sop1("s_mov_b64", 126, 4),               # restore EXEC
        sop1("s_andn2_saveexec_b64", 6, 106),    # EXEC &= ~VCC
        vop1("v_mov_b32", 3, sgpr_operand(2)),   # side B: v3 = 200
        sop1("s_mov_b64", 126, 6),               # restore EXEC
        sopp("s_endpgm"),
    ]


def test_divergent_branch_kernel():
    core = ShaderCore(divergent_kernel(), sgpr_init=[32, 100, 200])
    for lane in range(64):
        core.wf.vgpr[lane][1] = lane
    wf = core.run()
    for lane in range(64):
        assert wf.vgpr[lane][3] == (100 if lane < 32 else 200), lane
    assert wf.exec_mask == ALL          # fully restored at the end
    assert wf.sgpr[4] == 0xFFFFFFFF     # saved EXEC (lo) from side A
    assert wf.sgpr[6] == 0xFFFFFFFF     # saved EXEC (lo) from side B
    assert wf.vcc == (1 << 32) - 1      # the compare result survives


def test_cbranch_vccz_and_execz():
    prog = [
        vopc("v_cmp_eq_i32", 1, 2),       # VCC = 0 (1 != 2 per lane)
        sopp("s_cbranch_vccz", 1),        # taken: skip the move
        sop1("s_mov_b32", 5, 129),        # skipped
        sopp("s_cbranch_execnz", 1),      # EXEC != 0: taken, skip
        sop1("s_mov_b32", 6, 129),        # skipped
        sopp("s_endpgm"),
    ]
    core = ShaderCore(prog)
    for lane in range(64):
        core.wf.vgpr[lane][1] = 1
        core.wf.vgpr[lane][2] = 2
    wf = core.run()
    assert wf.sgpr[5] == 0 and wf.sgpr[6] == 0


def test_saveexec_family_spot_checks():
    # Each saveexec op: SDST pair gets the OLD exec; EXEC becomes
    # EXEC <op> VCC. Old EXEC = 0b1100, VCC = 0b1010 throughout.
    cases = {
        "s_and_saveexec_b64": 0b1000,
        "s_or_saveexec_b64": 0b1110,
        "s_xor_saveexec_b64": 0b0110,
        "s_andn2_saveexec_b64": 0b0100,
        # orn2: EXEC | ~VCC over the full 64 bits: every bit set
        # except bit 1 (the one bit clear in both 0b1100 and ~0b1010).
        "s_orn2_saveexec_b64": ALL ^ 0b0010,
        "s_nand_saveexec_b64": ALL ^ 0b1000,
        "s_nor_saveexec_b64": ALL ^ 0b1110,
        "s_xnor_saveexec_b64": ALL ^ 0b0110,
    }
    for name, expected in cases.items():
        core = ShaderCore([sop1(name, 4, 106), sopp("s_endpgm")])
        core.wf.exec_mask = 0b1100
        core.wf.vcc = 0b1010
        wf = core.run()
        assert wf.exec_mask == expected, name
        assert wf.sgpr[4] == 0b1100 and wf.sgpr[5] == 0, name

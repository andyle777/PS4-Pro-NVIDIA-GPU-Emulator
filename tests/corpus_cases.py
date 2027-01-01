"""The manufactured verification corpus, as data (Stage A / V4).

Hand-built PM4 streams and shader binaries with known-correct
expected results -- the project's own manufacture, since no public
corpus of Neo shader binaries with known outputs exists. Every
expectation below was computed by hand from the ISA record when the
case was added, never copied from the emulator's output. See
corpus/README.md for the rules for growing this file.
"""

from neo import pm4
from neo.gcn import (SRC_LITERAL, SRC_SDWA, flat, sdwa_dword,
                     sgpr_operand, smem, sop1, sop2, sopc, sopp, vop1,
                     vop2, vop3a, vopc, FLAT_SEG_GLOBAL, bits_of_f32)

CASES = [
    {
        "name": "scalar_chain_sopp_sop1_sop2",
        "kind": "shader",
        "program": [
            sop1("s_mov_b32", 5, 129),        # s5 = 1
            sop2("s_add_u32", 6, 5, 5),       # s6 = 1 + 1 = 2
            sop2("s_sub_u32", 7, 6, 5),       # s7 = 2 - 1 = 1
            sopp("s_endpgm"),
        ],
        "expect": {"sgpr": {5: 1, 6: 2, 7: 1}},
    },
    {
        "name": "vector_float_vop1_vop2",
        "kind": "shader",
        "sgpr_init": [bits_of_f32(1.5), bits_of_f32(2.0)],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),   # v1 = 1.5f
            vop1("v_mov_b32", 2, sgpr_operand(1)),   # v2 = 2.0f
            vop2("v_mul_f32", 3, 1, 2),              # v3 = 3.0f
            vop2("v_add_f32", 4, 3, 2),              # v4 = 5.0f
            vop2("v_sub_f32", 5, 3, 1),              # v5 = 1.5f
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {3: bits_of_f32(3.0), 4: bits_of_f32(5.0),
                            5: bits_of_f32(1.5)}},
    },
    {
        "name": "vector_int_vop2",
        "kind": "shader",
        "sgpr_init": [10, 32],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),
            vop1("v_mov_b32", 2, sgpr_operand(1)),
            vop2("v_add_i32", 3, 1, 2),       # 42
            vop2("v_sub_i32", 4, 2, 1),       # 22
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {3: 42, 4: 22}},
    },
    {
        "name": "exec_masked_vector_write",
        "kind": "shader",
        "sgpr_init": [9],
        "exec_mask": 0b1010,                  # lanes 1 and 3 only
        "program": [
            vop1("v_mov_b32", 4, sgpr_operand(0)),
            sopp("s_endpgm"),
        ],
        # Per-lane expectations: masked-off lanes keep 0.
        "expect": {"vgpr_lane": {4: {0: 0, 1: 9, 2: 0, 3: 9, 63: 0}}},
    },
    {
        "name": "flat_store_then_load",
        "kind": "shader",
        "sgpr_init": [0x12345678],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),  # v1 = value
            vop1("v_mov_b32", 2, 256 + 128),        # v2 = 0 (addr lo)
            vop1("v_mov_b32", 3, 256 + 128),        # v3 = 0 (addr hi)
            *flat("flat_store_dword", 2, data=1),
            *flat("flat_load_dword", 2, vdst=5),
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {5: 0x12345678}, "memory": {0: 0x12345678}},
    },
    {
        "name": "global_load_sgpr_base",
        "kind": "shader",
        # s[4:5] = byte address 64; memory dword 16 holds the value.
        "sgpr_init": [0, 0, 0, 0, 64, 0],
        "memory_in": {16: 0xFEEDFACE},
        "program": [
            vop1("v_mov_b32", 2, 256 + 128),        # v2 = 0 (lane offset)
            *flat("flat_load_dword", 2, vdst=5, saddr=4,
                  seg=FLAT_SEG_GLOBAL),
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {5: 0xFEEDFACE}},
    },
    # -- Stage B families (1 Jan 2027): one case per new family,
    #    hand-computed, per this file's growing rule.
    {
        "name": "vopc_cmpx_mask",
        "kind": "shader",
        "sgpr_init": [5, 5, 77],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),   # v1 = 5
            vop1("v_mov_b32", 2, sgpr_operand(1)),   # v2 = 5
            vopc("v_cmpx_eq_i32", 1, 2),   # VCC = all ones; EXEC = VCC
            vop1("v_mov_b32", 3, sgpr_operand(2)),   # v3 = 77
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {3: 77}},
    },
    {
        "name": "smem_load_dword",
        "kind": "shader",
        "sgpr_init": [64, 0],               # SMEM base pair: byte 64
        "memory_in": {16: 0x0000ABCD},
        "program": [
            *smem("s_load_dword", 4, 0, offset=0),   # s4 = dword 16
            vop1("v_mov_b32", 1, sgpr_operand(4)),
            sopp("s_endpgm"),
        ],
        "expect": {"sgpr": {4: 0x0000ABCD}, "vgpr": {1: 0x0000ABCD}},
    },
    {
        "name": "scalar_loop_branch",
        "kind": "shader",
        "program": [
            sop1("s_mov_b32", 5, 128),              # sum = 0
            sop1("s_mov_b32", 6, 129),              # i = 1
            sop1("s_mov_b32", 7, SRC_LITERAL), 4,   # N = 4
            sop2("s_add_u32", 5, 5, 6),             # loop: sum += i
            sop2("s_add_u32", 6, 6, 129),           # i += 1
            sopc("s_cmp_le_i32", 6, 7),
            sopp("s_cbranch_scc1", -4),
            sopp("s_endpgm"),
        ],
        "expect": {"sgpr": {5: 10, 6: 5}},          # 1+2+3+4 = 10
    },
    {
        "name": "saveexec_exec_mask",
        "kind": "shader",
        "sgpr_init": [9],
        "exec_mask": 0b1010,                  # lanes 1 and 3 active
        "program": [
            # VCC starts 0: EXEC |= VCC leaves EXEC at 0b1010, and
            # the old EXEC (0b1010) lands in s4.
            sop1("s_or_saveexec_b64", 4, 106),
            vop1("v_mov_b32", 3, sgpr_operand(0)),
            sopp("s_endpgm"),
        ],
        "expect": {"sgpr": {4: 0b1010},
                   "vgpr_lane": {3: {0: 0, 1: 9, 2: 0, 3: 9}}},
    },
    {
        "name": "vop3a_fma",
        "kind": "shader",
        "sgpr_init": [bits_of_f32(1.5), bits_of_f32(2.0),
                      bits_of_f32(0.25)],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),
            vop1("v_mov_b32", 2, sgpr_operand(1)),
            vop1("v_mov_b32", 3, sgpr_operand(2)),
            *vop3a("v_fma_f32", 4, 1, 2, 3),   # 1.5*2.0 + 0.25
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {4: bits_of_f32(3.25)}},
    },
    {
        "name": "sdwa_byte_slice",
        "kind": "shader",
        "sgpr_init": [0xAABBCCDD, 0x11223344],
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),
            vop1("v_mov_b32", 2, sgpr_operand(1)),
            # byte0 of v1 (0xDD) + byte1 of v2 (0x33) = 0x110 ->
            # byte 0x10 at byte1 of v3 (from 0, preserve) = 0x1000.
            vop2("v_add_i32", 3, 256 + SRC_SDWA, 2),
            sdwa_dword(1, dst_sel=1, dst_unused=2, src0_sel=0,
                       src1_sel=1),
            sopp("s_endpgm"),
        ],
        "expect": {"vgpr": {3: 0x00001000}},
    },
    {
        "name": "pm4_dispatch_scalar_add",
        "kind": "pm4_dispatch",
        "program": [
            vop1("v_mov_b32", 1, sgpr_operand(0)),
            vop1("v_mov_b32", 2, sgpr_operand(1)),
            vop2("v_add_i32", 3, 1, 2),
            sopp("s_endpgm"),
        ],
        "pgm_addr": 0x8000,
        "user_data": (20, 22),
        "expect": {"vgpr": {3: 42}},
    },
]


def pm4_stream_for(case):
    """The hand-built PM4 stream for a pm4_dispatch corpus case:
    SET_SH_REG (program address, then user data) -> DISPATCH_DIRECT,
    the same shape the item-10 acceptance established."""
    lo, hi = pm4.pgm_address_words(case["pgm_addr"])
    s = []
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3), pm4.SH_COMPUTE_PGM_LO, lo, hi]
    s += [pm4.header3(pm4.IT_SET_SH_REG, 3),
          pm4.SH_COMPUTE_USER_DATA_0, *case["user_data"]]
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    return s

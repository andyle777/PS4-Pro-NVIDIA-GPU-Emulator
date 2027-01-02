"""GCN shader core, v0.1: decode and execute a starter instruction set
over a 64-lane wavefront, with EXEC masking and scalar/vector separation.

Encodings follow the AMD GCN3/GCN4 instruction-set manuals' format
layouts. The OPCODE NUMBERS and the SOP2/VOP2 field layouts were
re-verified line by line against the gfx8 (GCN 1.2 / Volcanic Islands,
Neo's generation) record in the Stage A pass, 31 Dec 2026 -- see the
Resolved register in DESIGN.md for the per-entry sources. That pass
FIXED real errors the v0.1 "from memory" tables carried: SOP1
s_mov_b32 (3 -> 0), VOP2 v_add_f32 / v_sub_f32 / v_mul_f32
(3/4/7 -> 1/2/5), the FLAT load/store numbers (the gfx8 renumbering),
and the SOP2 and VOP2 field layouts themselves, which had been
assembled and decoded in a shifted, self-consistent layout -- the
same failure shape as the PM4 header correction in v0.2.1. The
machinery -- operand decoding, inline constants, literal constants,
EXEC-masked vector execution -- is unchanged in shape; the tables
and two layouts are the corrected data.

Memory instructions: FLAT/GLOBAL load-store is in (the FLAT_OPS table
below -- one 64-bit format, the segment field selecting flat vs global
addressing; the wavefront reads and writes a guest-memory dict shared
with the machine). Still not in (named, not silent): MUBUF/MTBUF
buffer instructions (their V# resource-descriptor bit layout is not in
this tree's sourced record, so no decoder is built on a guess),
FLAT/GLOBAL atomics, the scratch and LDS segments of the FLAT format
(refused -- no scratch aperture or LDS is modelled), VOP3P packed math
(quarantined -- the VOP3A decoder refuses its 11010011 encoding
prefix), textures, export. See DESIGN.md roadmap.

Stage B (1 Jan 2027) added, all from the gfx8 (GCN 1.2) record --
Neo's own generation, no VOP3P anywhere: VOPC vector compares writing
VCC (and the CMPX forms writing EXEC), SMEM scalar memory loads and
stores (the plain s_load_*/s_store_* forms; the S_BUFFER_* forms take
a V# resource descriptor, whose bit layout is not in this tree's
sourced record, so they are refused on the same fence as MUBUF),
control flow (SOPP branches, SOPC scalar compares writing SCC, the
SOP1 s_*_saveexec_b64 family and s_mov_b64 EXEC/VCC moves -- the
divergence machinery), VOP3A three-operand FP32 forms with
ABS/NEG/OMOD/CLAMP, and SDWA sub-dword addressing on VOP1/VOP2
(gfx8 layout). Per-wavefront thread identity and multi-workgroup
dispatch live in neo/machine.py, which seeds each wavefront's
VGPRs/SGPRs at launch. Sources per table below; the one correction
to the estate research record (the SMEM opcode field position) is
recorded in DESIGN.md's Resolved register, not edited away.
"""

import struct

from .profile import NEO as _PROFILE

# The profile is the single source of truth for the wavefront size
# (UPGRADE-INTEL.md section 1.3 item 9): LANES is derived from it,
# never an independent literal that can drift.
LANES = _PROFILE["wavefront_lanes"]
MASK32 = 0xFFFFFFFF

# Inline / special scalar operand codes (8-bit SSRC space).
SRC_ZERO = 128
SRC_ONE = 129
SRC_NEG_ONE = 130
SRC_HALF = 131        # 0.5
SRC_NEG_HALF = 132
SRC_TWO = 133         # 2.0
SRC_NEG_TWO = 134
SRC_FOUR = 135        # 4.0
SRC_NEG_FOUR = 136
SRC_VCC_LO = 106
SRC_VCC_HI = 107
SRC_EXEC_LO = 126
SRC_EXEC_HI = 127
SRC_LITERAL = 255     # 32-bit literal in the following dword

# Opcode tables. RESOLVED 31 Dec 2026 (Stage A / V2): every entry
# below was verified line by line against the gfx8 (GCN 1.2) record --
# the CLRX GCN ISA opcode tables (GCN 1.2 columns), cross-checked
# against LLVM's AMDGPU tables and Mesa's aco_opcodes.py gfx8 column.
# Per-entry sources and verdicts are in DESIGN.md's Resolved register.
# gfx8 renumbered SOP1, VOP2 and FLAT relative to GCN 1.0/1.1; the
# v0.1 tables carried the older numbers, and the fixes are recorded
# in DESIGN.md, not edited away.
SOPP_OPS = {
    0: "s_nop", 1: "s_endpgm", 12: "s_waitcnt",
    # Stage B / V6 (1 Jan 2027): branches. gfx8 SOPP numbers (CLRX
    # GcnInstrsSopp, GCN 1.2 column; LLVM's sopp_vi disassembly tests
    # agree byte for byte). SIMM16 is a signed offset in instructions:
    # target = pc + 4 + simm16 * 4.
    2: "s_branch",
    4: "s_cbranch_scc0", 5: "s_cbranch_scc1",
    6: "s_cbranch_vccz", 7: "s_cbranch_vccnz",
    8: "s_cbranch_execz", 9: "s_cbranch_execnz",
}
SOPP_BRANCH_OPS = {n for n in SOPP_OPS.values()
                   if n == "s_branch" or n.startswith("s_cbranch_")}
# s_waitcnt = 12 (0x0C) is not from memory: AMD's GCN ISA manuals list
# it there, LLVM's SOPInstructions.td defines S_WAITCNT as SOPP 0x0C,
# and the CLRX GCN opcode tables agree across GCN 1.0-1.4. It is a
# synchronisation instruction, executed here as a logged no-op (see
# Wavefront.simplifications and UPGRADE-INTEL.md item 17).
SOP1_OPS = {
    0: "s_mov_b32",  # gfx8: 0 (was 3, the GCN 1.0/1.1 value; gfx8 op 3 is s_cmov_b64)
    # Stage B / V6 (1 Jan 2027): 64-bit moves and the EXEC save/restore
    # family. gfx8 SOP1 numbers (CLRX GcnInstrsSop1, GCN 1.2 column --
    # the saveexec family was renumbered for gfx8: s_and_saveexec_b64
    # is 32 here, 36 on GCN 1.0/1.1). A saveexec op stores the OLD
    # EXEC into the SDST SGPR pair, then writes EXEC = EXEC <op> SSRC0
    # (the 64-bit source, in the divergence idiom VCC).
    1: "s_mov_b64",
    32: "s_and_saveexec_b64", 33: "s_or_saveexec_b64",
    34: "s_xor_saveexec_b64", 35: "s_andn2_saveexec_b64",
    36: "s_orn2_saveexec_b64", 37: "s_nand_saveexec_b64",
    38: "s_nor_saveexec_b64", 39: "s_xnor_saveexec_b64",
}
SOP2_OPS = {0: "s_add_u32", 1: "s_sub_u32"}

# SOPC: scalar compares writing SCC (Stage B / V6). Encoding
# [31:23] = 101111110, OP [22:16], SSRC1 [15:8], SSRC0 [7:0] (estate
# research report section 3.3; CLRX GcnInstrsSopc opcode list).
SOPC_OPS = {
    0: "s_cmp_eq_i32", 1: "s_cmp_lg_i32", 2: "s_cmp_gt_i32",
    3: "s_cmp_ge_i32", 4: "s_cmp_lt_i32", 5: "s_cmp_le_i32",
    6: "s_cmp_eq_u32", 7: "s_cmp_lg_u32", 8: "s_cmp_gt_u32",
    9: "s_cmp_ge_u32", 10: "s_cmp_lt_u32", 11: "s_cmp_le_u32",
}

# VOPC: vector compares writing VCC (Stage B / V5). Encoding
# [31:25] = 0111110, OP [24:17], VSRC1 [16:9], SRC0 [8:0]; the result
# bit for a lane is set only when that lane is EXEC-active (inactive
# lanes' bits in the scalar destination are always zeroed -- CLRX
# GcnInstrsVopc). The CMPX forms additionally write the result to
# EXEC. gfx8 opcode map (CLRX GcnInstrsVopc, GCN 1.2 tables): the
# OP16 compare set (F/LT/EQ/LE/GT/LG/GE/O/U/NGE/NLG/NGT/NLE/NEQ/NLT/
# TRU at offsets 0-15) sits at 64 (v_cmp_*_f32) and 80 (v_cmpx_*_f32);
# the OP8 integer set (F/LT/EQ/LE/GT/LG/TRU at offsets 0-7) sits at
# 192/200 (v_cmp_*_i32/_u32) and 208/216 (the cmpx forms). This tree
# implements the six ordinary relations (lt/eq/le/gt/lg/ge) for f32,
# i32 and u32, in both the VCC and CMPX forms.
_CMP_OP16 = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "lg": 5, "ge": 6}
_CMP_OP8 = {"lt": 1, "eq": 2, "le": 3, "gt": 4, "lg": 5, "ge": 6}
VOPC_OPS = {}
for _rel, _off in _CMP_OP16.items():
    VOPC_OPS[64 + _off] = f"v_cmp_{_rel}_f32"
    VOPC_OPS[80 + _off] = f"v_cmpx_{_rel}_f32"
for _rel, _off in _CMP_OP8.items():
    VOPC_OPS[192 + _off] = f"v_cmp_{_rel}_i32"
    VOPC_OPS[200 + _off] = f"v_cmp_{_rel}_u32"
    VOPC_OPS[208 + _off] = f"v_cmpx_{_rel}_i32"
    VOPC_OPS[216 + _off] = f"v_cmpx_{_rel}_u32"
del _rel, _off

# SMEM: scalar memory (Stage B / V5), gfx8 layout. 64-bit format:
# ENCODING [31:26] = 110000, OP [25:18], IMM [17], GLC [16],
# SDATA [12:6], SBASE [5:0] (an aligned SGPR pair: the field is the
# pair's first SGPR index divided by 2); the second dword's
# OFFSET [51:32] is a 20-bit unsigned byte offset when IMM=1, and
# names the SGPR holding the byte offset (in OFFSET [6:0]) when
# IMM=0. Address = the SBASE pair's 64-bit value + offset; loads and
# stores run against the same guest-memory dict as FLAT/GLOBAL.
# Opcode numbers: s_load_dword* = 0-4, s_store_dword* = 16-18 (CLRX
# GcnInstrsSmem, GCN 1.2 column; LLVM SMInstructions.td agrees).
# NOTE on sources: the estate research report (section 3.3) places
# the gfx8 OP field at [21:18]; the CLRX GCN 1.2 table and LLVM's VI
# SMEM encoding both place an 8-bit OP at [25:18]. For every opcode
# implemented here (< 16) the two readings coincide when bits
# [25:22] are zero, which this tree's assembler guarantees and its
# decoder requires -- see DESIGN.md's Resolved register. The
# S_BUFFER_* forms (8-12) are NOT implemented: they take a V#
# resource descriptor in the SBASE quad, and that descriptor's bit
# layout is not in this tree's sourced record (the MUBUF fence).
SMEM_OPS = {
    0: "s_load_dword", 1: "s_load_dwordx2", 2: "s_load_dwordx4",
    3: "s_load_dwordx8", 4: "s_load_dwordx16",
    16: "s_store_dword", 17: "s_store_dwordx2", 18: "s_store_dwordx4",
}
SMEM_COUNTS = {
    "s_load_dword": 1, "s_load_dwordx2": 2, "s_load_dwordx4": 4,
    "s_load_dwordx8": 8, "s_load_dwordx16": 16,
    "s_store_dword": 1, "s_store_dwordx2": 2, "s_store_dwordx4": 4,
}

# VOP3A: three-operand forms (Stage B / V7), gfx8 layout. 64-bit
# format: ENCODING [31:26] = 110100, OP [25:16], VDST [7:0],
# ABS [10:8], OPSEL [14:11], CLAMP [15]; second dword: SRC0 [8:0],
# SRC1 [17:9], SRC2 [26:18], OMOD [28:27] (of the second dword;
# bits [60:59] of the pair), NEG [31:29] (bits [63:61]). The 64-bit
# formats cannot take a literal constant (research report section
# 3.2), so SRC code 255 raises. OPSEL selects 16-bit halves and is
# meaningful only for the 16-bit ops, none of which are implemented
# here: a non-zero OPSEL on an implemented op raises rather than
# being silently dropped. Opcode numbers are the gfx8 VOP3 numbers
# (CLRX GcnInstrsVop3, GCN 1.2 list): the VOP2 f32 ops reflect at
# 256 + their VOP2 number (v_add_f32 257, v_sub_f32 258, v_mul_f32
# 261), v_mad_f32 = 449, v_fma_f32 = 459, and the three-operand
# min/max/median f32 set at 464/467/470.
VOP3A_OPS = {
    257: "v_add_f32", 258: "v_sub_f32", 261: "v_mul_f32",
    449: "v_mad_f32", 459: "v_fma_f32",
    464: "v_min3_f32", 467: "v_max3_f32", 470: "v_med3_f32",
}
_VOP3A_THREE_OP = {"v_mad_f32", "v_fma_f32", "v_min3_f32",
                   "v_max3_f32", "v_med3_f32"}
# v_mad_f32 vs v_fma_f32 (the FP32 last-bit distinction, kept
# explicit): MAD rounds the product to FP32 before the add (two
# roundings); FMA keeps the product exact and rounds once. FMA is
# computed with exact rational arithmetic (fractions.Fraction) and
# rounded once to FP32, so the distinction is real, not notational.

# SDWA: sub-dword addressing (Stage B / V8), gfx8 layout (research
# report section 4.2). Signalled by SRC0 code 249 in a VOP1/VOP2
# instruction; the following dword (in place of a literal) carries
# the real operands' slices: SRC0 [7:0] (the real SRC0 VGPR),
# DST_SEL [10:8], DST_UNUSED [12:11], CLAMP [13], SRC0_SEL [18:16],
# SRC0_SEXT [19], SRC0_NEG [20], SRC0_ABS [21], SRC1_SEL [26:24],
# SRC1_SEXT [27], SRC1_NEG [28], SRC1_ABS [29]. Select encoding:
# 0-3 = byte 0-3, 4 = low word, 5 = high word, 6 = dword, 7 reserved.
# DST_UNUSED: 0 = pad zeros, 1 = pad with the sign of the selected
# result, 2 = preserve unselected bits. This tree supports SDWA on
# v_mov_b32 and the VOP2 starter set; the gfx9 SDWAB (VOPC) form is
# not gfx8 and is refused. SRC1_NEG/SRC1_ABS apply to float sources
# only, as on hardware (they flip/clear sign bits of the slice).
SRC_SDWA = 249
SDWA_SEL_NAMES = {0: "byte0", 1: "byte1", 2: "byte2", 3: "byte3",
                  4: "word_lo", 5: "word_hi", 6: "dword"}
SDWA_SEL_BY_NAME = {v: k for k, v in SDWA_SEL_NAMES.items()}
SDWA_UNUSED_NAMES = {0: "pad_zero", 1: "pad_sext", 2: "preserve"}
SDWA_UNUSED_BY_NAME = {v: k for k, v in SDWA_UNUSED_NAMES.items()}
VOP1_OPS = {1: "v_mov_b32"}
VOP2_OPS = {
    # gfx8 (GCN 1.2) numbers. v_add_f32 / v_sub_f32 / v_mul_f32 were
    # 3 / 4 / 7 in the v0.1 table -- the GCN 1.0/1.1 values; gfx8
    # renumbered them to 1 / 2 / 5. Opcode 25 / 26 are the gfx8
    # v_add_u32 / v_sub_u32 (the GCN 1.0/1.1 names were v_add_i32 /
    # v_sub_i32, kept here as this tree's mnemonics; the numbers are
    # the gfx8 ones, and the VCC carry-out the gfx8 forms write is
    # not modelled, as SCC is not modelled for the SOP2 adds).
    1: "v_add_f32",
    2: "v_sub_f32",
    5: "v_mul_f32",
    25: "v_add_i32",
    26: "v_sub_i32",
}

# FLAT / GLOBAL / SCRATCH: one 64-bit microcode format, three segment
# behaviours selected by the SEG field (research report section 3.3,
# sources S1/S2 -- the AMD Vega and GCN3 ISA manuals). The FIELD
# LAYOUT is the documented part, quoted from that report:
#   first dword:  ENCODING [31:26] = 110111, OP [24:18], SLC [17],
#                 GLC [16], SEG [15:14] (0 flat, 1 scratch, 2 global),
#                 LDS [13], OFFSET [12:0] -- 13-bit signed for
#                 GLOBAL/SCRATCH, 12-bit unsigned for FLAT
#   second dword: ADDR [39:32] (VGPR: address pair for FLAT, offset
#                 for GLOBAL), DATA [47:40] (store source VGPRs),
#                 SADDR [54:48] (SGPR-pair base for GLOBAL; 0x7F
#                 disables it), VDST [63:56] (load destination VGPRs)
# The OPCODE NUMBERS were RESOLVED 31 Dec 2026 (Stage A / V2)
# against the gfx8 record (CLRX FLAT table, GCN 1.2 column; Mesa
# aco_opcodes.py gfx8 overrides agree): gfx8 renumbered the loads
# from 8-15 (GCN 1.1) to 16-23 and the dword stores sit at 28-31 --
# the v0.1 table carried the GCN 1.1 load numbers and a compressed
# store sequence, all fixed here and recorded in DESIGN.md. The
# semantics are the
# report's: per-lane addresses, EXEC-masked lanes do not access memory,
# and a bad address (negative, in this sparse model) returns zero on
# reads and suppresses writes rather than faulting the wavefront.
FLAT_OPS = {
    16: "flat_load_ubyte", 17: "flat_load_sbyte",
    18: "flat_load_ushort", 19: "flat_load_sshort",
    20: "flat_load_dword", 21: "flat_load_dwordx2",
    22: "flat_load_dwordx3", 23: "flat_load_dwordx4",
    24: "flat_store_byte", 26: "flat_store_short",
    28: "flat_store_dword", 29: "flat_store_dwordx2",
    30: "flat_store_dwordx3", 31: "flat_store_dwordx4",
}

# Per-op memory shape: (kind, dword count, access size in bytes,
# sign-extend on load). Dword ops move whole dwords (count > 1 for the
# X2/X3/X4 forms); byte/short ops move one sub-dword access.
FLAT_SHAPES = {
    "flat_load_ubyte": ("load", 1, 1, False),
    "flat_load_sbyte": ("load", 1, 1, True),
    "flat_load_ushort": ("load", 1, 2, False),
    "flat_load_sshort": ("load", 1, 2, True),
    "flat_load_dword": ("load", 1, 4, False),
    "flat_load_dwordx2": ("load", 2, 4, False),
    "flat_load_dwordx3": ("load", 3, 4, False),
    "flat_load_dwordx4": ("load", 4, 4, False),
    "flat_store_byte": ("store", 1, 1, False),
    "flat_store_short": ("store", 1, 2, False),
    "flat_store_dword": ("store", 1, 4, False),
    "flat_store_dwordx2": ("store", 2, 4, False),
    "flat_store_dwordx3": ("store", 3, 4, False),
    "flat_store_dwordx4": ("store", 4, 4, False),
}

FLAT_SEG_FLAT = 0
FLAT_SEG_SCRATCH = 1
FLAT_SEG_GLOBAL = 2
FLAT_SADDR_OFF = 0x7F   # SADDR value that disables the scalar base


def _sign_extend(value, bits):
    if value & (1 << (bits - 1)):
        value -= 1 << bits
    return value


def _compare(rel, a, b):
    """The shared six-relation compare (SOPC and VOPC): lt/eq/le/gt/
    lg (not-equal)/ge over already-interpreted operands. For float
    operands Python's comparisons give the manual's NaN behaviour
    for these relations (every relation false with a NaN operand,
    lg true) without special-casing."""
    if rel == "lt":
        return a < b
    if rel == "eq":
        return a == b
    if rel == "le":
        return a <= b
    if rel == "gt":
        return a > b
    if rel == "lg":
        return a != b
    if rel == "ge":
        return a >= b
    raise AssertionError(rel)  # pragma: no cover - tables guard this


def mem_load(memory, addr, size, signed=False):
    """Read `size` bytes (1, 2 or 4) little-endian from the guest
    memory dict (dword address -> dword value) at byte address
    `addr`. Unwritten memory reads as zero; a negative address is the
    model's bad address and also reads as zero (research report
    section 3.3: FLAT bad addresses return zero on reads rather than
    faulting). Sub-dword loads zero-extend, or sign-extend when
    `signed` (the SBYTE/SSHORT forms)."""
    if addr < 0:
        return 0
    value = 0
    for i in range(size):
        a = addr + i
        value |= ((memory.get(a >> 2, 0) >> (8 * (a & 3))) & 0xFF) << (8 * i)
    if signed and size < 4:
        value = _sign_extend(value, 8 * size)
    return value & MASK32


def mem_store(memory, addr, value, size):
    """Write the low `size` bytes of `value` little-endian into the
    guest memory dict at byte address `addr`, preserving the other
    bytes of any partially covered dword. A negative address is the
    model's bad address: the write is suppressed (research report
    section 3.3)."""
    if addr < 0:
        return
    for i in range(size):
        a = addr + i
        idx, shift = a >> 2, 8 * (a & 3)
        cur = memory.get(idx, 0)
        memory[idx] = (cur & ~(0xFF << shift)) | \
            (((value >> (8 * i)) & 0xFF) << shift)


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & MASK32))[0]


def bits_of_f32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class Wavefront:
    """One 64-lane wavefront: VGPRs are per-lane, SGPRs are shared."""

    def __init__(self, sgpr_init=None, sgpr_count=128, vgpr_count=256):
        # Register-file sizes are per-launch (UPGRADE-INTEL.md section
        # 2.7): the machine sizes them from the stage's PGM_RSRC1
        # counts when those registers are set, and passes the full
        # file (128 SGPRs / 256 VGPRs, the defaults here) when they
        # are not.
        self.sgpr = [0] * sgpr_count
        if sgpr_init:
            for i, v in enumerate(sgpr_init):
                if i < sgpr_count:
                    self.sgpr[i] = v & MASK32
        self.vgpr = [[0] * vgpr_count for _ in range(LANES)]
        self.exec_mask = (1 << LANES) - 1
        self.vcc = 0
        self.scc = 0              # scalar condition code (SOPC writes it)
        self.pc = 0               # byte offset into the program
        self.halted = False
        self.stats = {"scalar": 0, "vector": 0, "instructions": 0}
        # Synchronisation simplifications this wavefront relied on
        # (UPGRADE-INTEL.md item 17): every instruction the synchronous
        # interpreter no-ops instead of modelling is logged here, so
        # the simplifications are auditable, never silent.
        self.simplifications = []

    # -- operand reads -------------------------------------------------
    def read_scalar(self, code, literal=None):
        if code <= 103:
            self.require_sgpr(code)
            return self.sgpr[code]
        if code == SRC_VCC_LO:
            return self.vcc & MASK32
        if code == SRC_VCC_HI:
            return (self.vcc >> 32) & MASK32
        if code == SRC_EXEC_LO:
            return self.exec_mask & MASK32
        if code == SRC_EXEC_HI:
            return (self.exec_mask >> 32) & MASK32
        if code == SRC_ZERO:
            return 0
        if code == SRC_ONE:
            return 1
        if code == SRC_NEG_ONE:
            return MASK32
        if code == SRC_HALF:
            return bits_of_f32(0.5)
        if code == SRC_NEG_HALF:
            return bits_of_f32(-0.5)
        if code == SRC_TWO:
            return bits_of_f32(2.0)
        if code == SRC_NEG_TWO:
            return bits_of_f32(-2.0)
        if code == SRC_FOUR:
            return bits_of_f32(4.0)
        if code == SRC_NEG_FOUR:
            return bits_of_f32(-4.0)
        if code == SRC_LITERAL:
            if literal is None:
                raise ValueError("literal-constant operand with no literal dword")
            return literal
        if 240 <= code <= 255:
            v = code - 256
            return v & MASK32
        raise ValueError(f"unsupported scalar operand code {code}")

    def read_vector(self, code, lane, literal=None):
        if code <= 255:
            self.require_vgpr(code)
            return self.vgpr[lane][code]
        return self.read_scalar(code - 256, literal)

    # -- 64-bit scalar operands (Stage B / V6: s_mov_b64, saveexec) ---
    def read_scalar64(self, code, literal=None):
        """Read a 64-bit scalar source: an SGPR pair, VCC, EXEC, or an
        inline constant. Literal constants are 32-bit in this ISA, so
        a 64-bit literal read is refused rather than invented."""
        if code <= 101:
            if code + 1 >= len(self.sgpr):
                raise ValueError(f"SGPR pair at s{code} exceeds the "
                                 f"{len(self.sgpr)}-register scalar file")
            return self.sgpr[code] | (self.sgpr[code + 1] << 32)
        if code == SRC_VCC_LO:
            return self.vcc
        if code == SRC_EXEC_LO:
            return self.exec_mask
        if code == SRC_ZERO:
            return 0
        if code == SRC_ONE:
            return 1
        if code == SRC_NEG_ONE:
            return (1 << 64) - 1
        raise ValueError(f"unsupported 64-bit scalar operand code {code}")

    # -- register-file bounds (the refusal style read_scalar64 and
    #    the SMEM path already use: a register index outside the
    #    launch's sized file is a ValueError with the file size
    #    named, never a bare IndexError) ------------------------------
    def require_sgpr(self, code):
        if code >= len(self.sgpr):
            raise ValueError(f"scalar register s{code} exceeds the "
                             f"{len(self.sgpr)}-register scalar file")

    def require_vgpr(self, reg):
        if reg >= len(self.vgpr[0]):
            raise ValueError(f"vector register v{reg} exceeds the "
                             f"{len(self.vgpr[0])}-register vector file")

    def write_scalar64(self, code, value):
        """Write a 64-bit scalar destination: an SGPR pair, VCC
        (code 106) or EXEC (code 126)."""
        value &= (1 << 64) - 1
        if code == SRC_VCC_LO:
            self.vcc = value
        elif code == SRC_EXEC_LO:
            self.exec_mask = value
        elif code <= 101:
            if code + 1 >= len(self.sgpr):
                raise ValueError(f"SGPR pair at s{code} exceeds the "
                                 f"{len(self.sgpr)}-register scalar file")
            self.sgpr[code] = value & MASK32
            self.sgpr[code + 1] = (value >> 32) & MASK32
        else:
            raise ValueError(f"unsupported 64-bit scalar destination {code}")


class ShaderCore:
    """Executes a program (list of dwords) on one wavefront.

    `memory` is the guest memory the FLAT/GLOBAL instructions access:
    a dict of dword address -> dword value, the same shape (and, when
    the machine dispatches, the same object) as the machine's
    WriteData memory, so shader traffic and command-processor traffic
    share one address space. A bare core gets a fresh dict, readable
    and pre-loadable as `core.memory`."""

    def __init__(self, program, sgpr_init=None, sgpr_count=128,
                 vgpr_count=256, memory=None, local_ids=None,
                 exec_mask=None):
        """`local_ids` (Stage B / V6) seeds per-wavefront thread
        identity: a list of (x, y, z) local thread IDs, one per lane,
        written to VGPRs 0/1/2 before execution -- the machine passes
        them at dispatch; a bare core defaults to no seeding, so the
        pre-Stage-B bare-core behaviour is unchanged. `exec_mask`
        overrides the initial EXEC (the machine clears the bits of
        lanes past the workgroup's thread count)."""
        self.program = program
        self.memory = memory if memory is not None else {}
        self.wf = Wavefront(sgpr_init, sgpr_count=sgpr_count,
                            vgpr_count=vgpr_count)
        if local_ids is not None:
            for lane, (x, y, z) in enumerate(local_ids):
                self.wf.vgpr[lane][0] = x & MASK32
                self.wf.vgpr[lane][1] = y & MASK32
                self.wf.vgpr[lane][2] = z & MASK32
        if exec_mask is not None:
            self.wf.exec_mask = exec_mask & ((1 << LANES) - 1)

    def run(self, max_instructions=100000):
        wf = self.wf
        while not wf.halted:
            if wf.stats["instructions"] >= max_instructions:
                raise RuntimeError(f"instruction budget {max_instructions} exhausted "
                                   f"(no s_endpgm?) at pc={wf.pc}")
            self.step()
        return wf

    def _fetch(self, idx):
        if idx < 0 or idx >= len(self.program):
            raise ValueError(f"fetch past end of program at dword {idx}")
        return self.program[idx]

    def step(self):
        wf = self.wf
        idx = wf.pc // 4
        dw = self._fetch(idx)
        wf.stats["instructions"] += 1

        # SOPP: 1011 1111 1
        if (dw >> 23) == 0x17F:
            op = (dw >> 16) & 0x7F
            name = SOPP_OPS.get(op)
            if name == "s_endpgm":
                wf.halted = True
            elif name in SOPP_BRANCH_OPS:
                # Stage B / V6: target = pc + 4 + simm16 * 4, with
                # simm16 signed (the manual's PC = PC + signext
                # (SIMM16 * 4) + 4).
                simm = _sign_extend(dw & 0xFFFF, 16)
                taken = (
                    name == "s_branch"
                    or (name == "s_cbranch_scc0" and wf.scc == 0)
                    or (name == "s_cbranch_scc1" and wf.scc == 1)
                    or (name == "s_cbranch_vccz" and wf.vcc == 0)
                    or (name == "s_cbranch_vccnz" and wf.vcc != 0)
                    or (name == "s_cbranch_execz" and wf.exec_mask == 0)
                    or (name == "s_cbranch_execnz" and wf.exec_mask != 0))
                wf.stats["scalar"] += 1
                wf.pc = wf.pc + 4 + simm * 4 if taken else wf.pc + 4
                return
            elif name == "s_nop":
                pass
            elif name == "s_waitcnt":
                # The correct first approximation for a synchronous
                # interpreter (research report section 3.4): every
                # prior instruction has already completed, so the
                # wait is satisfied by construction. Logged, per
                # UPGRADE-INTEL.md item 17 -- never silent.
                wf.simplifications.append({
                    "instruction": "s_waitcnt",
                    "simm16": dw & 0xFFFF,
                    "pc": wf.pc,
                    "simplification": "no-op: synchronous interpreter, "
                                      "all prior work complete at issue",
                })
            else:
                raise ValueError(f"unsupported SOPP op {op} at pc={wf.pc}")
            wf.stats["scalar"] += 1
            wf.pc += 4
            return

        # SOP1: 1011 1110 1
        if (dw >> 23) == 0x17D:
            sdst = (dw >> 16) & 0x7F
            op = (dw >> 8) & 0xFF
            ssrc0 = dw & 0xFF
            name = SOP1_OPS.get(op)
            literal = self._fetch(idx + 1) if ssrc0 == SRC_LITERAL else None
            if name == "s_mov_b32":
                value = wf.read_scalar(ssrc0, literal)
                # The special destinations: EXEC and VCC are scalar
                # registers in this operand space too (codes 106/107
                # and 126/127 name their halves).
                if sdst == SRC_VCC_LO:
                    wf.vcc = (wf.vcc & 0xFFFFFFFF00000000) | value
                elif sdst == SRC_VCC_HI:
                    wf.vcc = (wf.vcc & MASK32) | (value << 32)
                elif sdst == SRC_EXEC_LO:
                    wf.exec_mask = (wf.exec_mask & 0xFFFFFFFF00000000) | value
                elif sdst == SRC_EXEC_HI:
                    wf.exec_mask = (wf.exec_mask & MASK32) | (value << 32)
                else:
                    wf.require_sgpr(sdst)
                    wf.sgpr[sdst] = value
            elif name == "s_mov_b64":
                wf.write_scalar64(sdst, wf.read_scalar64(ssrc0, literal))
            elif name is not None and name.endswith("_saveexec_b64"):
                # Save the OLD EXEC to the SDST pair, then combine:
                # EXEC = EXEC <op> SSRC0 (64-bit). This is the
                # divergence idiom's hinge (Stage B / V6).
                src = wf.read_scalar64(ssrc0, literal)
                old = wf.exec_mask
                wf.write_scalar64(sdst, old)
                base = name[len("s_"):-len("_saveexec_b64")]
                if base == "and":
                    wf.exec_mask = old & src
                elif base == "or":
                    wf.exec_mask = old | src
                elif base == "xor":
                    wf.exec_mask = old ^ src
                elif base == "andn2":
                    wf.exec_mask = old & ~src
                elif base == "orn2":
                    wf.exec_mask = old | ~src
                elif base == "nand":
                    wf.exec_mask = ~(old & src)
                elif base == "nor":
                    wf.exec_mask = ~(old | src)
                elif base == "xnor":
                    wf.exec_mask = ~(old ^ src)
                else:  # pragma: no cover - table guards this
                    raise AssertionError(name)
                wf.exec_mask &= (1 << LANES) - 1
            else:
                raise ValueError(f"unsupported SOP1 op {op} at pc={wf.pc}")
            wf.stats["scalar"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # SOPC: 1011 1111 0 -- scalar compares writing SCC (Stage B /
        # V6). Must be decoded before SOP2: its top bits also match
        # the SOP2 prefix 10.
        if (dw >> 23) == 0x17E:
            ssrc1 = (dw >> 8) & 0xFF
            ssrc0 = dw & 0xFF
            op = (dw >> 16) & 0x7F
            name = SOPC_OPS.get(op)
            if name is None:
                raise ValueError(f"unsupported SOPC op {op} at pc={wf.pc}")
            literal = self._fetch(idx + 1) if ssrc0 == SRC_LITERAL else None
            a = wf.read_scalar(ssrc0, literal)
            b = wf.read_scalar(ssrc1)
            rel = name[len("s_cmp_"):name.rfind("_")]
            if name.endswith("_i32"):
                a = _sign_extend(a, 32)
                b = _sign_extend(b, 32)
            wf.scc = 1 if _compare(rel, a, b) else 0
            wf.stats["scalar"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # SOP2: 10 -- field layout per the gfx8 manual (Stage A / V2,
        # 31 Dec 2026): OP [29:23], SDST [22:16], SSRC1 [15:8],
        # SSRC0 [7:0]. The v0.1 layout was shifted and self-consistent
        # (assembler and decoder agreed); corrected, not edited away --
        # see DESIGN.md's Resolved register.
        if (dw >> 30) == 0b10:
            sdst = (dw >> 16) & 0x7F
            ssrc1 = (dw >> 8) & 0xFF
            ssrc0 = dw & 0xFF
            op = (dw >> 23) & 0x7F
            name = SOP2_OPS.get(op)
            literal = self._fetch(idx + 1) if ssrc0 == SRC_LITERAL else None
            a = wf.read_scalar(ssrc0, literal)
            b = wf.read_scalar(ssrc1)
            if name == "s_add_u32":
                wf.sgpr[sdst] = (a + b) & MASK32
            elif name == "s_sub_u32":
                wf.sgpr[sdst] = (a - b) & MASK32
            else:
                raise ValueError(f"unsupported SOP2 op {op} at pc={wf.pc}")
            wf.stats["scalar"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # VOP1: 0111 111
        if (dw >> 25) == 0x3F:
            vdst = (dw >> 17) & 0xFF
            op = (dw >> 9) & 0xFF
            src0 = dw & 0x1FF
            name = VOP1_OPS.get(op)
            if name is None:
                raise ValueError(f"unsupported VOP1 op {op} at pc={wf.pc}")
            if src0 == 256 + SRC_SDWA:
                # SDWA (Stage B / V8): the next dword refines SRC0.
                sdwa = _sdwa_fields(self._fetch(idx + 1))
                wf.require_vgpr(vdst)
                wf.require_vgpr(sdwa["src0"])
                for lane in range(LANES):
                    if (wf.exec_mask >> lane) & 1:
                        raw = wf.vgpr[lane][sdwa["src0"]]
                        value = _sdwa_source(raw, sdwa, 0, name)
                        wf.vgpr[lane][vdst] = _sdwa_dest(
                            wf.vgpr[lane][vdst], value, sdwa)
                wf.stats["vector"] += 1
                wf.pc += 8
                return
            literal = self._fetch(idx + 1) if src0 == 256 + SRC_LITERAL else None
            if name == "v_mov_b32":
                wf.require_vgpr(vdst)
                for lane in range(LANES):
                    if (wf.exec_mask >> lane) & 1:
                        wf.vgpr[lane][vdst] = wf.read_vector(src0, lane, literal)
            else:  # pragma: no cover - table guards this
                raise ValueError(f"unsupported VOP1 op {op} at pc={wf.pc}")
            wf.stats["vector"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # VOPC: 0111 110 -- vector compares writing VCC (Stage B /
        # V5). Must be decoded before VOP2: bit 31 is 0, so the VOP2
        # prefix would otherwise claim it.
        if (dw >> 25) == 0x3E:
            vsrc1 = (dw >> 9) & 0xFF
            op = (dw >> 17) & 0xFF
            src0 = dw & 0x1FF
            name = VOPC_OPS.get(op)
            if name is None:
                raise ValueError(f"unsupported VOPC op {op} at pc={wf.pc}")
            if src0 == 256 + SRC_SDWA:
                raise ValueError("SDWA on VOPC is the gfx9 SDWAB form, "
                                 "not gfx8: not modelled")
            literal = self._fetch(idx + 1) if src0 == 256 + SRC_LITERAL else None
            rel = name.split("_")[2]  # v_cmp_<rel>_<kind> / v_cmpx_...
            kind = name.rsplit("_", 1)[1]
            wf.require_vgpr(vsrc1)
            result = 0
            for lane in range(LANES):
                if not ((wf.exec_mask >> lane) & 1):
                    continue  # inactive lanes' VCC bits are zeroed
                a = wf.read_vector(src0, lane, literal)
                b = wf.vgpr[lane][vsrc1]
                if kind == "f32":
                    hit = _compare(rel, f32(a), f32(b))
                elif kind == "i32":
                    hit = _compare(rel, _sign_extend(a, 32),
                                   _sign_extend(b, 32))
                else:  # u32: the raw dwords are already unsigned
                    hit = _compare(rel, a, b)
                if hit:
                    result |= 1 << lane
            wf.vcc = result
            if name.startswith("v_cmpx_"):
                wf.exec_mask = result
            wf.stats["vector"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # VOP2: 0 -- field layout per the gfx8 manual (Stage A / V2,
        # 31 Dec 2026): OP [30:25], VDST [24:17], VSRC1 [16:9],
        # SRC0 [8:0]. The v0.1 layout was shifted and self-consistent;
        # corrected with the opcode numbers -- see DESIGN.md.
        if (dw >> 31) == 0:
            vdst = (dw >> 17) & 0xFF
            vsrc1 = (dw >> 9) & 0xFF
            op = (dw >> 25) & 0x3F
            src0 = dw & 0x1FF
            name = VOP2_OPS.get(op)
            if name is None:
                raise ValueError(f"unsupported VOP2 op {op} at pc={wf.pc}")
            if src0 == 256 + SRC_SDWA:
                # SDWA (Stage B / V8): the next dword refines both
                # sources' slices and the destination slice.
                sdwa = _sdwa_fields(self._fetch(idx + 1))
                wf.require_vgpr(vdst)
                wf.require_vgpr(sdwa["src0"])
                wf.require_vgpr(vsrc1)
                for lane in range(LANES):
                    if not ((wf.exec_mask >> lane) & 1):
                        continue
                    a = _sdwa_source(wf.vgpr[lane][sdwa["src0"]], sdwa, 0, name)
                    b = _sdwa_source(wf.vgpr[lane][vsrc1], sdwa, 1, name)
                    r = _vop2_compute(name, a, b)
                    wf.vgpr[lane][vdst] = _sdwa_dest(
                        wf.vgpr[lane][vdst], r, sdwa)
                wf.stats["vector"] += 1
                wf.pc += 8
                return
            literal = self._fetch(idx + 1) if src0 == 256 + SRC_LITERAL else None
            wf.require_vgpr(vdst)
            wf.require_vgpr(vsrc1)
            for lane in range(LANES):
                if not ((wf.exec_mask >> lane) & 1):
                    continue
                a = wf.read_vector(src0, lane, literal)
                b = wf.vgpr[lane][vsrc1]
                wf.vgpr[lane][vdst] = _vop2_compute(name, a, b)
            wf.stats["vector"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # SMEM: 110000 (64-bit; field layout at SMEM_OPS) -- scalar
        # memory loads/stores against the shared guest memory
        # (Stage B / V5). Charged as scalar instructions: the scalar
        # unit issues them.
        if (dw >> 26) == 0x30:
            dw2 = self._fetch(idx + 1)
            fields = _smem_fields(dw, dw2, wf)
            name = fields["name"]
            count = SMEM_COUNTS[name]
            addr = fields["address"]
            if name.startswith("s_load"):
                if fields["sdata"] + count > len(wf.sgpr):
                    raise ValueError(
                        f"SMEM destination s{fields['sdata']}x{count} "
                        f"exceeds the {len(wf.sgpr)}-register scalar file")
                for i in range(count):
                    wf.sgpr[fields["sdata"] + i] = mem_load(
                        self.memory, addr + 4 * i, 4)
            else:
                for i in range(count):
                    mem_store(self.memory, addr + 4 * i,
                              wf.sgpr[fields["sdata"] + i], 4)
            wf.stats["scalar"] += 1
            wf.pc += 8
            return

        # VOP3A: 110100 (64-bit; field layout at VOP3A_OPS) -- the
        # three-operand FP32 forms with ABS/NEG/OMOD/CLAMP (Stage B
        # / V7). The VOP3P prefix (first byte 11010011) is refused
        # before the table is consulted: the quarantine is a
        # mechanism, not a note.
        if (dw >> 26) == 0x34:
            if (dw >> 24) == 0xD3:
                raise ValueError(
                    "VOP3P encoding refused: packed math stays "
                    "quarantined (bit-identity with Neo silicon is "
                    "UNVERIFIED -- DESIGN.md)")
            dw2 = self._fetch(idx + 1)
            fields = _vop3a_fields(dw, dw2)
            name = fields["name"]
            wf.require_vgpr(fields["vdst"])
            for lane in range(LANES):
                if not ((wf.exec_mask >> lane) & 1):
                    continue
                vals = []
                for i, code in enumerate(fields["srcs"]):
                    v = wf.read_vector(code, lane)
                    if fields["abs"] >> i & 1:
                        v &= 0x7FFFFFFF
                    if fields["neg"] >> i & 1:
                        v ^= 0x80000000
                    vals.append(v)
                r = _vop3a_compute(name, vals)
                wf.vgpr[lane][fields["vdst"]] = _vop3a_output(r, fields)
            wf.stats["vector"] += 1
            wf.pc += 8
            return

        # FLAT / GLOBAL: 110111 (64-bit; field layout at FLAT_OPS)
        if (dw >> 26) == 0x37:
            dw2 = self._fetch(idx + 1)
            fields = _flat_fields(dw, dw2)
            name = fields["name"]
            kind, count, size, signed = FLAT_SHAPES[name]
            if kind == "load":
                wf.require_vgpr(fields["vdst"] + count - 1)
            else:
                wf.require_vgpr(fields["data"] + count - 1)
            for lane in range(LANES):
                if not ((wf.exec_mask >> lane) & 1):
                    continue
                addr = self._flat_address(fields, lane)
                if kind == "load":
                    for i in range(count):
                        wf.vgpr[lane][fields["vdst"] + i] = mem_load(
                            self.memory, addr + 4 * i, size, signed)
                else:
                    for i in range(count):
                        mem_store(self.memory, addr + 4 * i,
                                  wf.vgpr[lane][fields["data"] + i], size)
            # A vector-memory instruction charges as a vector
            # instruction in the modelled timing (timing.py's two
            # classes); per section 1.2 item 8 a distinct memory
            # class waits for published evidence, like the rest.
            wf.stats["vector"] += 1
            wf.pc += 8
            return

        raise ValueError(f"undecodable instruction 0x{dw:08X} at pc={wf.pc}")

    def _flat_address(self, fields, lane):
        """The byte address one lane accesses for a FLAT/GLOBAL op.

        FLAT (SEG=0): the lane's 64-bit VGPR pair [ADDR+1:ADDR] plus
        the 12-bit unsigned offset. GLOBAL (SEG=2): the SADDR SGPR
        pair as base, plus the lane's VGPR as a signed 32-bit offset,
        plus the 13-bit signed offset; with SADDR disabled (0x7F) the
        lane's VGPR pair is the address, as in FLAT, but the offset
        stays 13-bit signed (research report section 3.3)."""
        wf = self.wf
        addr_reg = fields["addr"]
        if fields["seg"] == FLAT_SEG_GLOBAL and \
                fields["saddr"] != FLAT_SADDR_OFF:
            saddr = fields["saddr"]
            if saddr + 1 >= len(wf.sgpr):
                raise ValueError(f"GLOBAL base pair s{saddr} exceeds "
                                 f"the {len(wf.sgpr)}-register scalar file")
            wf.require_vgpr(addr_reg)
            base = wf.sgpr[saddr] | (wf.sgpr[saddr + 1] << 32)
            return base + _sign_extend(wf.vgpr[lane][addr_reg], 32) \
                + fields["offset"]
        wf.require_vgpr(addr_reg + 1)
        pair = wf.vgpr[lane][addr_reg] | (wf.vgpr[lane][addr_reg + 1] << 32)
        return pair + fields["offset"]


def _flat_fields(dw, dw2):
    """Decode and validate the two dwords of a FLAT/GLOBAL
    instruction. Shared by the executor and the disassembler, so both
    refuse exactly the same encodings: unknown opcodes, the LDS form
    (no LDS is modelled) and the scratch segment (no scratch aperture
    is modelled) all raise ValueError. The returned offset is already
    interpreted for the segment: zero-extended 12-bit for FLAT,
    sign-extended 13-bit for GLOBAL. GLC/SLC are cache-control bits;
    a synchronous interpreter has no caches to control, so they are
    decoded and carried but change nothing (the s_waitcnt doctrine,
    research report section 3.4)."""
    op = (dw >> 18) & 0x7F
    name = FLAT_OPS.get(op)
    if name is None:
        raise ValueError(f"unsupported FLAT op {op}")
    seg = (dw >> 14) & 0x3
    if seg == FLAT_SEG_SCRATCH:
        raise ValueError("FLAT scratch segment not modelled: this "
                         "machine has no scratch aperture")
    if seg == 3:
        raise ValueError("FLAT segment 3 is reserved")
    if (dw >> 13) & 1:
        raise ValueError("FLAT with LDS=1 not modelled: this machine "
                         "has no LDS")
    offset_field = dw & 0x1FFF
    if seg == FLAT_SEG_GLOBAL:
        offset = _sign_extend(offset_field, 13)
    elif offset_field & 0x1000:
        # The FLAT offset is 12-bit unsigned (report section 3.3);
        # bit 12 set is outside the field the segment defines, and
        # refusing keeps decode -> assemble byte-equal over exactly
        # the accepted set.
        raise ValueError("FLAT offset 0x%03X exceeds the segment's "
                         "12-bit unsigned offset field" % offset_field)
    else:
        offset = offset_field
    return {
        "name": name, "op": op, "seg": seg,
        "glc": (dw >> 16) & 1, "slc": (dw >> 17) & 1,
        "offset": offset,
        "addr": dw2 & 0xFF, "data": (dw2 >> 8) & 0xFF,
        "saddr": (dw2 >> 16) & 0x7F, "vdst": (dw2 >> 24) & 0xFF,
    }


def _vop2_compute(name, a, b):
    """The VOP2 starter set's arithmetic, shared by the plain and
    SDWA paths so both compute identically."""
    if name == "v_add_f32":
        return bits_of_f32(f32(a) + f32(b))
    if name == "v_sub_f32":
        return bits_of_f32(f32(a) - f32(b))
    if name == "v_mul_f32":
        return bits_of_f32(f32(a) * f32(b))
    if name == "v_add_i32":
        return (a + b) & MASK32
    if name == "v_sub_i32":
        return (a - b) & MASK32
    raise AssertionError(name)  # pragma: no cover - table guards this


def _smem_fields(dw, dw2, wf=None):
    """Decode and validate the two dwords of an SMEM instruction
    (gfx8 layout at SMEM_OPS). Shared by the executor (wf given:
    the address is resolved) and the disassembler (wf None: fields
    only). The S_BUFFER_* opcodes (8-12) raise: they take a V#
    resource descriptor, whose bit layout is not in this tree's
    sourced record. Bits [25:22] of the opcode field must be zero
    (the research report's [21:18] reading and the CLRX/LLVM
    [25:18] reading coincide exactly there -- see SMEM_OPS)."""
    op = (dw >> 18) & 0xFF
    name = SMEM_OPS.get(op)
    if 8 <= op <= 12:
        raise ValueError(f"SMEM op {op} is an S_BUFFER_* form: the V# "
                         f"resource-descriptor layout is not in this "
                         f"tree's sourced record, so no decoder is "
                         f"built on a guess")
    if name is None:
        raise ValueError(f"unsupported SMEM op {op}")
    sbase_field = dw & 0x3F
    sbase = sbase_field * 2
    imm = (dw >> 17) & 1
    fields = {
        "name": name, "op": op, "glc": (dw >> 16) & 1, "imm": imm,
        "sdata": (dw >> 6) & 0x7F, "sbase": sbase,
        "sbase_field": sbase_field, "offset_field": dw2 & 0xFFFFF,
    }
    if wf is None:
        return fields
    if sbase + 1 >= len(wf.sgpr):
        raise ValueError(f"SMEM base pair s{sbase} exceeds the "
                         f"{len(wf.sgpr)}-register scalar file")
    base = wf.sgpr[sbase] | (wf.sgpr[sbase + 1] << 32)
    if imm:
        offset = dw2 & 0xFFFFF
    else:
        soff = dw2 & 0x7F
        if soff >= len(wf.sgpr):
            raise ValueError(f"SMEM offset SGPR s{soff} exceeds the "
                             f"{len(wf.sgpr)}-register scalar file")
        offset = wf.sgpr[soff]
    fields["offset"] = offset
    fields["address"] = base + offset
    return fields


_smem_fields_decode = _smem_fields


def _vop3a_fields(dw, dw2):
    """Decode and validate the two dwords of a VOP3A instruction
    (gfx8 layout at VOP3A_OPS). Shared by the executor and the
    disassembler. A non-zero OPSEL raises (it selects 16-bit
    halves; no 16-bit op is implemented), as does a literal-constant
    source (the 64-bit formats cannot encode one)."""
    op = (dw >> 16) & 0x3FF
    name = VOP3A_OPS.get(op)
    if name is None:
        raise ValueError(f"unsupported VOP3A op {op}")
    opsel = (dw >> 11) & 0xF
    if opsel:
        raise ValueError(f"VOP3A OPSEL {opsel} selects 16-bit halves: "
                         f"no 16-bit VOP3A op is modelled")
    srcs = [dw2 & 0x1FF, (dw2 >> 9) & 0x1FF, (dw2 >> 18) & 0x1FF]
    if 256 + SRC_LITERAL in srcs:
        raise ValueError("VOP3A source is a literal constant: the "
                         "64-bit formats cannot encode one")
    if name not in _VOP3A_THREE_OP and srcs[2]:
        # A two-operand form with a non-zero SRC2 field: hardware
        # ignores SRC2, but printing only two operands would lose
        # the field -- refusing keeps decode -> assemble byte-equal
        # over exactly the accepted set (the FLAT offset precedent).
        raise ValueError(f"VOP3A {name} is a two-operand form but "
                         f"SRC2 field is {srcs[2]}")
    return {
        "name": name, "op": op, "vdst": dw & 0xFF,
        "abs": (dw >> 8) & 0x7, "clamp": (dw >> 15) & 1,
        "srcs": srcs, "omod": (dw2 >> 27) & 0x3,
        "neg": (dw2 >> 29) & 0x7,
    }


def _f32_bits_from_fraction(fr):
    """Round an exact Fraction to FP32 bits, round-half-even, in one
    rounding (the FMA discipline: the exact product-plus-sum is
    rounded once, never through an FP64 intermediate). Normal-range
    results take the exact integer path; subnormal/overflow edges
    fall back to the float path, whose inputs there are already
    extreme."""
    if fr == 0:
        return 0
    sign = 0
    if fr < 0:
        sign = 0x80000000
        fr = -fr
    n, d = fr.numerator, fr.denominator
    e = n.bit_length() - d.bit_length()
    # Correct e so that 2**e <= n/d < 2**(e+1).
    if e >= 0:
        if n < (d << e):
            e -= 1
    elif (n << -e) < d:
        e -= 1
    if e > 127:
        return sign | 0x7F800000
    if e < -149:
        return sign  # rounds to zero
    if e < -126:
        return bits_of_f32(float(fr) if not sign else -float(fr))
    shift = e - 23
    if shift >= 0:
        num, den = n, d << shift
    else:
        num, den = n << -shift, d
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and q & 1):
        q += 1
    if q == 1 << 24:
        q >>= 1
        e += 1
        if e > 127:
            return sign | 0x7F800000
    return sign | ((e + 127) << 23) | (q - (1 << 23))


def _vop3a_compute(name, vals):
    """The VOP3A FP32 arithmetic on raw dword operands (modifiers
    already applied by the caller). Returns FP32 bits before
    OMOD/CLAMP. FMA is exact-then-rounded-once (Fraction); MAD
    rounds the product to FP32 first -- the documented difference
    between the two opcodes, pinned by tests/test_vop3a.py."""
    from fractions import Fraction
    a, b, c = (f32(v) for v in vals)
    if name == "v_add_f32":
        return bits_of_f32(a + b)
    if name == "v_sub_f32":
        return bits_of_f32(a - b)
    if name == "v_mul_f32":
        return bits_of_f32(a * b)
    if name == "v_mad_f32":
        return bits_of_f32(f32(bits_of_f32(a * b)) + c)
    if name == "v_fma_f32":
        if any(v != v or v in (float("inf"), float("-inf"))
               for v in (a, b, c)):
            # NaN/Inf operands: the float path's IEEE result,
            # rounded the tree's usual way.
            return bits_of_f32(a * b + c)
        return _f32_bits_from_fraction(
            Fraction(f32(vals[0])) * Fraction(f32(vals[1]))
            + Fraction(f32(vals[2])))
    if name == "v_min3_f32":
        return bits_of_f32(min(a, b, c))
    if name == "v_max3_f32":
        return bits_of_f32(max(a, b, c))
    if name == "v_med3_f32":
        return bits_of_f32(sorted((a, b, c))[1])
    raise AssertionError(name)  # pragma: no cover - table guards this


def _vop3a_output(bits, fields):
    """Apply OMOD (multiply by 2 / 4 / 0.5) then CLAMP (saturate to
    [0.0, 1.0]) to an FP32 result, in the manual's order (CLAMP is
    applied after OMOD)."""
    if fields["omod"]:
        factor = {1: 2.0, 2: 4.0, 3: 0.5}[fields["omod"]]
        bits = bits_of_f32(f32(bits) * factor)
    if fields["clamp"]:
        v = f32(bits)
        if v != v:  # NaN clamps to itself
            pass
        elif v < 0.0:
            bits = 0
        elif v > 1.0:
            bits = bits_of_f32(1.0)
    return bits


def _sdwa_fields(dw2):
    """Decode and validate an SDWA dword (gfx8 layout at SDWA_SEL
    above). Shared by the executor and the disassembler."""
    dst_sel = (dw2 >> 8) & 0x7
    src0_sel = (dw2 >> 16) & 0x7
    src1_sel = (dw2 >> 24) & 0x7
    for sel in (dst_sel, src0_sel, src1_sel):
        if sel == 7:
            raise ValueError("SDWA select 7 is reserved")
    return {
        "src0": dw2 & 0xFF, "dst_sel": dst_sel,
        "dst_unused": (dw2 >> 11) & 0x3, "clamp": (dw2 >> 13) & 1,
        "src0_sel": src0_sel, "src0_sext": (dw2 >> 19) & 1,
        "src0_neg": (dw2 >> 20) & 1, "src0_abs": (dw2 >> 21) & 1,
        "src1_sel": src1_sel, "src1_sext": (dw2 >> 27) & 1,
        "src1_neg": (dw2 >> 28) & 1, "src1_abs": (dw2 >> 29) & 1,
    }


def _sdwa_slice(value, sel):
    """Extract the selected slice of a dword: (slice value, width)."""
    if sel <= 3:
        return (value >> (8 * sel)) & 0xFF, 8
    if sel == 4:
        return value & 0xFFFF, 16
    if sel == 5:
        return (value >> 16) & 0xFFFF, 16
    return value, 32


def _sdwa_source(raw, sdwa, which, op_name):
    """Apply one source's SDWA slice to a raw VGPR value. Integer
    ops see the slice zero-extended, or sign-extended with SEXT;
    float ops (the VOP2 f32 set) require a dword slice -- a sub-dword
    slice of a float operand has no FP32 meaning in this model, so
    it raises rather than inventing one. NEG/ABS flip/clear the
    sign bit of the (dword) float slice, as on hardware."""
    sel = sdwa["src0_sel"] if which == 0 else sdwa["src1_sel"]
    sext = sdwa["src0_sext"] if which == 0 else sdwa["src1_sext"]
    neg = sdwa["src0_neg"] if which == 0 else sdwa["src1_neg"]
    ab = sdwa["src0_abs"] if which == 0 else sdwa["src1_abs"]
    value, width = _sdwa_slice(raw, sel)
    if op_name.endswith("_f32"):
        if width != 32:
            raise ValueError(f"SDWA sub-dword slice on float op "
                             f"{op_name} is not modelled")
        if ab:
            value &= 0x7FFFFFFF
        if neg:
            value ^= 0x80000000
        return value
    if sext and width < 32:
        value = _sign_extend(value, width) & MASK32
    return value


def _sdwa_dest(old, result, sdwa):
    """Place an SDWA result into the destination slice. The result
    is truncated to the slice width; DST_UNUSED decides the bits
    outside the slice (pad zeros / pad with the result slice's sign
    / preserve). CLAMP saturates an integer result to the slice's
    unsigned range before placement (already implied by truncation
    for unsigned slices; with a sign-extended source the clamp is
    what keeps a negative result from wrapping -- modelled here as
    saturation to [0, 2**width - 1])."""
    sel = sdwa["dst_sel"]
    if sel <= 3:
        shift, width = 8 * sel, 8
    elif sel == 4:
        shift, width = 0, 16
    elif sel == 5:
        shift, width = 16, 16
    else:
        return result & MASK32
    if sdwa["clamp"]:
        result = max(0, min(result, (1 << width) - 1))
    slice_val = result & ((1 << width) - 1)
    placed = slice_val << shift
    mode = sdwa["dst_unused"]
    if mode == 2:  # preserve
        keep = MASK32 & ~(((1 << width) - 1) << shift)
        return (old & keep) | placed
    if mode == 1:  # pad with the sign of the selected result
        out = placed
        if slice_val >> (width - 1):
            above = MASK32 & ~(((1 << (shift + width)) - 1))
            out |= above
        return out & MASK32
    return placed  # pad zeros


# -- assemblers for tests and tooling (same tables the decoder reads) ----

def sopp(op_name, simm=0):
    op = {v: k for k, v in SOPP_OPS.items()}[op_name]
    return (0x17F << 23) | (op << 16) | (simm & 0xFFFF)


def sop1(op_name, sdst, ssrc0):
    op = {v: k for k, v in SOP1_OPS.items()}[op_name]
    return (0x17D << 23) | (sdst << 16) | (op << 8) | ssrc0


def sop2(op_name, sdst, ssrc0, ssrc1):
    op = {v: k for k, v in SOP2_OPS.items()}[op_name]
    return (0b10 << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0


def vop1(op_name, vdst, src0):
    op = {v: k for k, v in VOP1_OPS.items()}[op_name]
    return (0x3F << 25) | (vdst << 17) | (op << 9) | src0


def vop2(op_name, vdst, src0, vsrc1):
    op = {v: k for k, v in VOP2_OPS.items()}[op_name]
    return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0


def sopc(op_name, ssrc0, ssrc1):
    op = {v: k for k, v in SOPC_OPS.items()}[op_name]
    return (0x17E << 23) | (op << 16) | (ssrc1 << 8) | ssrc0


def vopc(op_name, src0, vsrc1):
    op = {v: k for k, v in VOPC_OPS.items()}[op_name]
    return (0x3E << 25) | (op << 17) | (vsrc1 << 9) | src0


def smem(op_name, sdata, sbase, offset=0, imm=1, glc=0):
    """Encode an SMEM instruction (two dwords, returned as a list --
    splice with *smem(...)). `sbase` is the base pair's first SGPR
    (must be even); with imm=1 `offset` is the 20-bit unsigned byte
    offset, with imm=0 it is the SGPR holding the byte offset."""
    op = {v: k for k, v in SMEM_OPS.items()}[op_name]
    if sbase % 2:
        raise ValueError("SMEM SBASE must name an aligned SGPR pair")
    dw = (0x30 << 26) | (op << 18) | ((imm & 1) << 17) \
        | ((glc & 1) << 16) | ((sdata & 0x7F) << 6) | (sbase // 2)
    return [dw, offset & 0xFFFFF]


def vop3a(op_name, vdst, src0, src1, src2=0, abs_=0, neg=0, omod=0,
          clamp=0):
    """Encode a VOP3A instruction (two dwords, returned as a list).
    Sources are full 9-bit operand codes (use sgpr_operand() /
    vgpr_operand()); abs_/neg are 3-bit masks over (src0, src1,
    src2); omod is 0-3 (none / mul:2 / mul:4 / div:2)."""
    op = {v: k for k, v in VOP3A_OPS.items()}[op_name]
    dw = (0x34 << 26) | (op << 16) | ((clamp & 1) << 15) \
        | ((abs_ & 0x7) << 8) | (vdst & 0xFF)
    dw2 = (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) \
        | ((src2 & 0x1FF) << 18) | ((omod & 0x3) << 27) \
        | ((neg & 0x7) << 29)
    return [dw, dw2]


def sdwa_dword(src0, dst_sel=6, dst_unused=0, clamp=0, src0_sel=6,
               src0_sext=0, src0_neg=0, src0_abs=0, src1_sel=6,
               src1_sext=0, src1_neg=0, src1_abs=0):
    """Build the SDWA dword that follows a VOP1/VOP2 instruction
    whose SRC0 code is 249. Selects are the SDWA_SEL_* encodings
    (use the names' values from SDWA_SEL_BY_NAME)."""
    return (src0 & 0xFF) | ((dst_sel & 0x7) << 8) \
        | ((dst_unused & 0x3) << 11) | ((clamp & 1) << 13) \
        | ((src0_sel & 0x7) << 16) | ((src0_sext & 1) << 19) \
        | ((src0_neg & 1) << 20) | ((src0_abs & 1) << 21) \
        | ((src1_sel & 0x7) << 24) | ((src1_sext & 1) << 27) \
        | ((src1_neg & 1) << 28) | ((src1_abs & 1) << 29)


def flat(op_name, addr, data=0, vdst=0, saddr=FLAT_SADDR_OFF, offset=0,
         seg=FLAT_SEG_FLAT, glc=0, slc=0, lds=0):
    """Encode a FLAT/GLOBAL instruction. A 64-bit format, so this
    returns the two dwords as a list -- splice it into a program with
    *flat(...). `addr`, `data` and `vdst` are the first VGPRs of
    their fields; `offset` is the segment offset (unsigned 12-bit for
    FLAT, signed 13-bit for GLOBAL -- a negative value wraps into the
    field); `saddr` is the GLOBAL scalar base pair, FLAT_SADDR_OFF
    (0x7F) for none."""
    op = {v: k for k, v in FLAT_OPS.items()}[op_name]
    dw = (0x37 << 26) | (op << 18) | ((slc & 1) << 17) \
        | ((glc & 1) << 16) | ((seg & 0x3) << 14) | ((lds & 1) << 13) \
        | (offset & 0x1FFF)
    dw2 = (addr & 0xFF) | ((data & 0xFF) << 8) \
        | ((saddr & 0x7F) << 16) | ((vdst & 0xFF) << 24)
    return [dw, dw2]


def vgpr_operand(reg):
    return reg


def sgpr_operand(reg):
    return 256 + reg


# -- disassembler + assembler (UPGRADE-INTEL.md section 1.4 item 12;
#    v0.3 item 11) ------------------------------------------------------
#
# A disassembler that round-trips -- decode -> print -> re-encode ->
# byte-equal -- is the decoder's acceptance test and the artefact every
# later opcode family debugs through, so it lands ahead of any new
# opcode families. It covers exactly the formats and opcode tables the
# executor implements (SOPP/SOP1/SOP2/VOP1/VOP2 and, since the shader
# memory landing, FLAT/GLOBAL); anything else raises, exactly as the
# executor raises. VOP3P is NOT here: it stays quarantined (DESIGN.md
# / research report section 4.1) and no decoder for it is built.
#
# Canonical text forms (the assembler parses exactly these):
#   s_nop / s_endpgm [0xXXXX]        s_waitcnt 0xXXXX
#   s_branch -4                      (SOPP branches: signed offset)
#   s_mov_b32 s5, <scalar>
#   s_add_u32 s6, <scalar>, s5
#   s_cmp_le_i32 s6, s7              (SOPC)
#   s_mov_b64 exec, s[4:5]           (SOP1 64-bit forms)
#   s_and_saveexec_b64 s[4:5], vcc
#   v_mov_b32 v3, <vector>
#   v_add_i32 v3, <vector>, v2
#   v_cmp_lt_i32 vcc, <vector>, v2   (VOPC)
#   s_load_dwordx2 s[4:5], s[0:1], 0x40   (SMEM; or an sN offset)
#   s_store_dword s4, s[0:1], 0x8 glc
#   v_fma_f32_e64 v5, -|v1|, v2, v3 mul:2 clamp   (VOP3A; _e64 marks
#   v_add_i32 v3, v1, v2 sdwa:dst=byte1,du=preserve,s0=byte0,s1=byte1
#        the VOP3 encoding, LLVM's suffix; SDWA suffix as shown)
#   flat_load_dword v5, v[2:3] [, off:N] [glc] [slc]
#   flat_load_dwordx2 v[5:6], v[2:3] [, off:N] [glc] [slc]
#   flat_store_dword v[2:3], v5 [, off:N] [glc] [slc]
#   global_load_dword v5, v2, s[4:5] [, off:N] [glc] [slc]
#   global_load_dword v5, v[2:3] [, off:N] [glc] [slc]   (SADDR off)
#   global_store_dword v2, v5, s[4:5] [, off:N] [glc] [slc]
# A FLAT/GLOBAL line names the segment in the mnemonic (the one
# format's SEG field); the address operand is the VGPR pair v[a:a+1],
# except GLOBAL with a scalar base, where it is the single offset
# VGPR v[a] and the base pair prints as s[s:s+1]. off: is the segment
# offset (unsigned for flat_, signed for global_), printed only when
# non-zero.
# A <scalar> is sN, an inline constant (0, 1, -1, 0.5, -0.5, 2.0,
# -2.0, 4.0, -4.0, or a small negative -16..-2), vcc_lo/vcc_hi/
# exec_lo/exec_hi, or lit(0xXXXXXXXX) for a literal-constant operand
# (the literal dword follows the instruction). A <vector> is vN or a
# <scalar> (the 9-bit space: 256 + the scalar code).

_SCALAR_SPECIALS = {
    SRC_VCC_LO: "vcc_lo", SRC_VCC_HI: "vcc_hi",
    SRC_EXEC_LO: "exec_lo", SRC_EXEC_HI: "exec_hi",
    SRC_ZERO: "0", SRC_ONE: "1", SRC_NEG_ONE: "-1",
    SRC_HALF: "0.5", SRC_NEG_HALF: "-0.5",
    SRC_TWO: "2.0", SRC_NEG_TWO: "-2.0",
    SRC_FOUR: "4.0", SRC_NEG_FOUR: "-4.0",
}
_SCALAR_TEXT = {v: k for k, v in _SCALAR_SPECIALS.items()}


def _scalar_operand_text(code, literal=None):
    if code <= 103:
        return f"s{code}"
    if code == SRC_LITERAL:
        if literal is None:
            raise ValueError("literal-constant operand with no literal dword")
        return f"lit(0x{literal & MASK32:08X})"
    if code in _SCALAR_SPECIALS:
        return _SCALAR_SPECIALS[code]
    if 240 <= code <= 254:
        return str(code - 256)
    raise ValueError(f"unsupported scalar operand code {code}")


def _vector_operand_text(code, literal=None):
    if code <= 255:
        return f"v{code}"
    return _scalar_operand_text(code - 256, literal)


def _scalar64_operand_text(code, literal=None):
    """Text for a 64-bit scalar operand/destination: an SGPR pair,
    vcc, exec, or a 32-bit special (via the 32-bit text)."""
    if code <= 101:
        return f"s[{code}:{code + 1}]"
    if code == SRC_VCC_LO:
        return "vcc"
    if code == SRC_EXEC_LO:
        return "exec"
    return _scalar_operand_text(code, literal)


_scalar64_dest_text = _scalar64_operand_text


def _parse_scalar64_operand(tok):
    """-> (code, literal-or-None) for the 64-bit operand forms."""
    tok = tok.strip()
    if tok == "vcc":
        return SRC_VCC_LO, None
    if tok == "exec":
        return SRC_EXEC_LO, None
    if tok.startswith("s[") and tok.endswith("]"):
        return int(tok[2:-1].split(":")[0]), None
    return _parse_scalar_operand(tok)


def _parse_sgpr_span(tok):
    """The first register of an sN or s[N:M] operand."""
    tok = tok.strip()
    if tok.startswith("s[") and tok.endswith("]"):
        return int(tok[2:-1].split(":")[0])
    if tok.startswith("s") and tok[1:].isdigit():
        return int(tok[1:])
    raise ValueError(f"unparsable scalar operand {tok!r}")


def _sdwa_text(sdwa):
    """The canonical SDWA suffix: sdwa:dst=...,du=...,s0=...,s1=...
    plus the set flags, in a fixed order so the text round-trips."""
    parts = [f"dst={SDWA_SEL_NAMES[sdwa['dst_sel']]}",
             f"du={SDWA_UNUSED_NAMES[sdwa['dst_unused']]}",
             f"s0={SDWA_SEL_NAMES[sdwa['src0_sel']]}",
             f"s1={SDWA_SEL_NAMES[sdwa['src1_sel']]}"]
    for key, label in (("src0_sext", "s0sext"), ("src0_neg", "s0neg"),
                       ("src0_abs", "s0abs"), ("src1_sext", "s1sext"),
                       ("src1_neg", "s1neg"), ("src1_abs", "s1abs"),
                       ("clamp", "clamp")):
        if sdwa[key]:
            parts.append(label)
    return "sdwa:" + ",".join(parts)


def _parse_sdwa(tok):
    """Parse the canonical SDWA suffix back to sdwa_dword kwargs
    (minus src0, which the caller takes from the operand text)."""
    body = tok[len("sdwa:"):]
    kw = {"dst_sel": 6, "dst_unused": 0, "src0_sel": 6, "src1_sel": 6,
          "clamp": 0, "src0_sext": 0, "src0_neg": 0, "src0_abs": 0,
          "src1_sext": 0, "src1_neg": 0, "src1_abs": 0}
    flags = {"s0sext": "src0_sext", "s0neg": "src0_neg",
             "s0abs": "src0_abs", "s1sext": "src1_sext",
             "s1neg": "src1_neg", "s1abs": "src1_abs", "clamp": "clamp"}
    for part in body.split(","):
        if part.startswith("dst="):
            kw["dst_sel"] = SDWA_SEL_BY_NAME[part[4:]]
        elif part.startswith("du="):
            kw["dst_unused"] = SDWA_UNUSED_BY_NAME[part[3:]]
        elif part.startswith("s0="):
            kw["src0_sel"] = SDWA_SEL_BY_NAME[part[3:]]
        elif part.startswith("s1="):
            kw["src1_sel"] = SDWA_SEL_BY_NAME[part[3:]]
        elif part in flags:
            kw[flags[part]] = 1
        else:
            raise ValueError(f"unparsable SDWA field {part!r}")
    return kw


def _parse_scalar_operand(tok):
    """-> (code, literal-or-None). Parses exactly the canonical forms."""
    tok = tok.strip()
    if tok.startswith("lit(") and tok.endswith(")"):
        return SRC_LITERAL, int(tok[4:-1], 0) & MASK32
    if tok in _SCALAR_TEXT:
        return _SCALAR_TEXT[tok], None
    if tok.startswith("s") and tok[1:].isdigit():
        code = int(tok[1:])
        if code > 103:
            raise ValueError(f"scalar operand {tok} out of range")
        return code, None
    try:
        v = int(tok, 0)
    except ValueError:
        raise ValueError(f"unparsable scalar operand {tok!r}") from None
    if -16 <= v <= -2:
        return 256 + v, None
    raise ValueError(f"unparsable scalar operand {tok!r}")


def _parse_vector_operand(tok):
    tok = tok.strip()
    if tok.startswith("v") and tok[1:].isdigit():
        return int(tok[1:]), None
    code, literal = _parse_scalar_operand(tok)
    return 256 + code, literal


def decode_instruction(program, idx):
    """Decode the instruction at dword index `idx` of `program`.

    Returns a dict: name, format, text (the canonical disassembly),
    size (dwords consumed, 2 when a literal constant follows), and the
    decoded fields. Raises ValueError for anything the executor would
    refuse -- the disassembler and the executor share the tables and
    the refusal set."""
    if idx >= len(program):
        raise ValueError(f"decode past end of program at dword {idx}")
    dw = program[idx]

    def literal_at(code, is_vector):
        lit_code = 256 + SRC_LITERAL if is_vector else SRC_LITERAL
        if code != lit_code:
            return None
        if idx + 1 >= len(program):
            raise ValueError(f"literal dword past end of program at dword {idx}")
        return program[idx + 1]

    if (dw >> 23) == 0x17F:  # SOPP
        op = (dw >> 16) & 0x7F
        name = SOPP_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported SOPP op {op} at dword {idx}")
        simm = dw & 0xFFFF
        if name in SOPP_BRANCH_OPS:
            # Branch SIMM16 is a signed instruction offset; it
            # prints as a signed decimal so the text round-trips.
            text = f"{name} {_sign_extend(simm, 16)}"
        elif name == "s_waitcnt" or simm:
            text = f"{name} 0x{simm:04X}"
        else:
            text = name
        return {"name": name, "format": "SOPP", "text": text, "size": 1,
                "simm16": simm}
    if (dw >> 23) == 0x17D:  # SOP1
        sdst = (dw >> 16) & 0x7F
        op = (dw >> 8) & 0xFF
        ssrc0 = dw & 0xFF
        name = SOP1_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported SOP1 op {op} at dword {idx}")
        literal = literal_at(ssrc0, False)
        if name == "s_mov_b64" or (name is not None
                                   and name.endswith("_saveexec_b64")):
            text = (f"{name} {_scalar64_dest_text(sdst)}, "
                    f"{_scalar64_operand_text(ssrc0, literal)}")
        elif sdst in (SRC_VCC_LO, SRC_VCC_HI, SRC_EXEC_LO, SRC_EXEC_HI):
            text = (f"{name} {_scalar_operand_text(sdst)}, "
                    f"{_scalar_operand_text(ssrc0, literal)}")
        else:
            text = f"{name} s{sdst}, {_scalar_operand_text(ssrc0, literal)}"
        return {"name": name, "format": "SOP1", "text": text,
                "size": 2 if literal is not None else 1,
                "sdst": sdst, "ssrc0": ssrc0, "literal": literal}
    if (dw >> 23) == 0x17E:  # SOPC (before SOP2: shared prefix 10)
        ssrc1 = (dw >> 8) & 0xFF
        ssrc0 = dw & 0xFF
        op = (dw >> 16) & 0x7F
        name = SOPC_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported SOPC op {op} at dword {idx}")
        literal = literal_at(ssrc0, False)
        text = (f"{name} {_scalar_operand_text(ssrc0, literal)}, "
                f"{_scalar_operand_text(ssrc1)}")
        return {"name": name, "format": "SOPC", "text": text,
                "size": 2 if literal is not None else 1,
                "ssrc0": ssrc0, "ssrc1": ssrc1, "literal": literal}
    if (dw >> 30) == 0b10:  # SOP2 (gfx8 layout, Stage A / V2)
        sdst = (dw >> 16) & 0x7F
        ssrc1 = (dw >> 8) & 0xFF
        ssrc0 = dw & 0xFF
        op = (dw >> 23) & 0x7F
        name = SOP2_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported SOP2 op {op} at dword {idx}")
        literal = literal_at(ssrc0, False)
        text = (f"{name} s{sdst}, {_scalar_operand_text(ssrc0, literal)}, "
                f"s{ssrc1}")
        return {"name": name, "format": "SOP2", "text": text,
                "size": 2 if literal is not None else 1,
                "sdst": sdst, "ssrc0": ssrc0, "ssrc1": ssrc1,
                "literal": literal}
    if (dw >> 25) == 0x3F:  # VOP1
        vdst = (dw >> 17) & 0xFF
        op = (dw >> 9) & 0xFF
        src0 = dw & 0x1FF
        name = VOP1_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported VOP1 op {op} at dword {idx}")
        if src0 == 256 + SRC_SDWA:
            if idx + 1 >= len(program):
                raise ValueError(f"SDWA dword past end of program "
                                 f"at dword {idx}")
            sdwa = _sdwa_fields(program[idx + 1])
            text = (f"{name} v{vdst}, v{sdwa['src0']} "
                    f"{_sdwa_text(sdwa)}")
            return {"name": name, "format": "VOP1", "text": text,
                    "size": 2, "vdst": vdst, "src0": src0,
                    "sdwa": sdwa, "literal": None}
        literal = literal_at(src0, True)
        text = f"{name} v{vdst}, {_vector_operand_text(src0, literal)}"
        return {"name": name, "format": "VOP1", "text": text,
                "size": 2 if literal is not None else 1,
                "vdst": vdst, "src0": src0, "literal": literal}
    if (dw >> 25) == 0x3E:  # VOPC (before VOP2: bit 31 is 0)
        vsrc1 = (dw >> 9) & 0xFF
        op = (dw >> 17) & 0xFF
        src0 = dw & 0x1FF
        name = VOPC_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported VOPC op {op} at dword {idx}")
        if src0 == 256 + SRC_SDWA:
            raise ValueError("SDWA on VOPC is the gfx9 SDWAB form, "
                             "not gfx8: not modelled")
        literal = literal_at(src0, True)
        text = (f"{name} vcc, {_vector_operand_text(src0, literal)}, "
                f"v{vsrc1}")
        return {"name": name, "format": "VOPC", "text": text,
                "size": 2 if literal is not None else 1,
                "src0": src0, "vsrc1": vsrc1, "literal": literal}
    if (dw >> 31) == 0:  # VOP2 (gfx8 layout, Stage A / V2)
        vdst = (dw >> 17) & 0xFF
        vsrc1 = (dw >> 9) & 0xFF
        op = (dw >> 25) & 0x3F
        src0 = dw & 0x1FF
        name = VOP2_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported VOP2 op {op} at dword {idx}")
        if src0 == 256 + SRC_SDWA:
            if idx + 1 >= len(program):
                raise ValueError(f"SDWA dword past end of program "
                                 f"at dword {idx}")
            sdwa = _sdwa_fields(program[idx + 1])
            text = (f"{name} v{vdst}, v{sdwa['src0']}, v{vsrc1} "
                    f"{_sdwa_text(sdwa)}")
            return {"name": name, "format": "VOP2", "text": text,
                    "size": 2, "vdst": vdst, "src0": src0,
                    "vsrc1": vsrc1, "sdwa": sdwa, "literal": None}
        literal = literal_at(src0, True)
        text = (f"{name} v{vdst}, {_vector_operand_text(src0, literal)}, "
                f"v{vsrc1}")
        return {"name": name, "format": "VOP2", "text": text,
                "size": 2 if literal is not None else 1,
                "vdst": vdst, "src0": src0, "vsrc1": vsrc1,
                "literal": literal}
    if (dw >> 26) == 0x30:  # SMEM (64-bit; needs a wavefront-free decode)
        if idx + 1 >= len(program):
            raise ValueError(f"SMEM second dword past end of program "
                             f"at dword {idx}")
        fields = _smem_fields_decode(dw, program[idx + 1])
        name = fields["name"]
        count = SMEM_COUNTS[name]
        if fields["imm"]:
            off_text = f"0x{fields['offset_field']:X}"
        else:
            off_text = f"s{fields['offset_field'] & 0x7F}"
        text = (f"{name} {_sgpr_span(fields['sdata'], count)}, "
                f"s[{fields['sbase']}:{fields['sbase'] + 1}], {off_text}")
        if fields["glc"]:
            text += " glc"
        return {"name": name, "format": "SMEM", "text": text,
                "size": 2, **fields}
    if (dw >> 26) == 0x34:  # VOP3A (64-bit)
        if (dw >> 24) == 0xD3:
            raise ValueError(
                "VOP3P encoding refused: packed math stays "
                "quarantined (bit-identity with Neo silicon is "
                "UNVERIFIED -- DESIGN.md)")
        if idx + 1 >= len(program):
            raise ValueError(f"VOP3A second dword past end of program "
                             f"at dword {idx}")
        fields = _vop3a_fields(dw, program[idx + 1])
        name = fields["name"]
        arity = 3 if name in _VOP3A_THREE_OP else 2
        operands = [_vop3a_operand_text(fields["srcs"][i],
                                        (fields["abs"] >> i) & 1,
                                        (fields["neg"] >> i) & 1)
                    for i in range(arity)]
        # The _e64 suffix (LLVM's convention for the VOP3 encoding)
        # keeps these lines distinct from the VOP2 forms of the
        # same mnemonics in the assembler's dispatch.
        text = f"{name}_e64 v{fields['vdst']}, " + ", ".join(operands)
        if fields["omod"]:
            text += " " + {1: "mul:2", 2: "mul:4", 3: "div:2"}[fields["omod"]]
        if fields["clamp"]:
            text += " clamp"
        return {"name": name, "format": "VOP3A", "text": text,
                "size": 2, **fields}
    if (dw >> 26) == 0x37:  # FLAT / GLOBAL (64-bit)
        if idx + 1 >= len(program):
            raise ValueError(f"FLAT second dword past end of program "
                             f"at dword {idx}")
        fields = _flat_fields(dw, program[idx + 1])
        name = fields["name"]
        if fields["seg"] == FLAT_SEG_GLOBAL:
            name = "global_" + name[len("flat_"):]
        kind, count, _size, _signed = FLAT_SHAPES[fields["name"]]
        paired = not (fields["seg"] == FLAT_SEG_GLOBAL
                      and fields["saddr"] != FLAT_SADDR_OFF)
        addr_text = (f"v[{fields['addr']}:{fields['addr'] + 1}]"
                     if paired else f"v{fields['addr']}")
        if kind == "load":
            operands = [_vgpr_span(fields["vdst"], count), addr_text]
        else:
            operands = [addr_text, _vgpr_span(fields["data"], count)]
        if fields["seg"] == FLAT_SEG_GLOBAL \
                and fields["saddr"] != FLAT_SADDR_OFF:
            operands.append(f"s[{fields['saddr']}:{fields['saddr'] + 1}]")
        if fields["offset"]:
            operands.append(f"off:{fields['offset']}")
        text = name + " " + ", ".join(operands)
        if fields["glc"]:
            text += " glc"
        if fields["slc"]:
            text += " slc"
        result = {"format": "FLAT", "text": text, "size": 2, **fields}
        result["name"] = name  # the segment-qualified mnemonic
        return result
    raise ValueError(f"undecodable instruction 0x{dw:08X} at dword {idx}")


def _vgpr_span(reg, count):
    if count == 1:
        return f"v{reg}"
    return f"v[{reg}:{reg + count - 1}]"


def _sgpr_span(reg, count):
    if count == 1:
        return f"s{reg}"
    return f"s[{reg}:{reg + count - 1}]"


def _vop3a_operand_text(code, abs_bit, neg_bit):
    """A VOP3A source with its input modifiers: |x| for ABS, a
    leading - for NEG (applied after ABS, as on hardware)."""
    text = _vector_operand_text(code)
    if abs_bit:
        text = f"|{text}|"
    if neg_bit:
        text = f"-{text}"
    return text


def _parse_vop3a_operand(tok):
    """-> (code, literal, abs_bit, neg_bit)."""
    tok = tok.strip()
    neg_bit = 0
    abs_bit = 0
    if tok.startswith("-"):
        neg_bit = 1
        tok = tok[1:]
    if tok.startswith("|") and tok.endswith("|"):
        abs_bit = 1
        tok = tok[1:-1]
    code, literal = _parse_vector_operand(tok)
    return code, literal, abs_bit, neg_bit


def _parse_vgpr_span(tok):
    """The first register of a vN or v[N:M] operand."""
    tok = tok.strip()
    if tok.startswith("v[") and tok.endswith("]"):
        return int(tok[2:-1].split(":")[0])
    if tok.startswith("v") and tok[1:].isdigit():
        return int(tok[1:])
    raise ValueError(f"unparsable vector operand {tok!r}")


_FLAT_TEXT_NAMES = set(FLAT_OPS.values()) | \
    {"global_" + n[len("flat_"):] for n in FLAT_OPS.values()}


def disassemble(program):
    """Disassemble a whole program (list of dwords) to canonical text
    lines, one per instruction."""
    lines = []
    idx = 0
    while idx < len(program):
        decoded = decode_instruction(program, idx)
        lines.append(decoded["text"])
        idx += decoded["size"]
    return lines


def assemble(lines):
    """Re-encode canonical disassembly lines back to dwords. The
    inverse of disassemble(): assemble(disassemble(p)) == p for every
    program the decoder accepts (the round-trip test pins this)."""
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        sdwa_kw = None
        if " sdwa:" in line:
            # The SDWA suffix carries commas of its own; split it
            # off before the comma-splitting operand parse.
            line, sdwa_body = line.split(" sdwa:", 1)
            sdwa_kw = _parse_sdwa("sdwa:" + sdwa_body.strip())
        parts = line.replace(",", " ").split()
        name, operands = parts[0], parts[1:]
        if name in SOPP_OPS.values():
            simm = int(operands[0], 0) if operands else 0
            out.append(sopp(name, simm))
        elif name in SOP1_OPS.values() and (
                name == "s_mov_b64" or name.endswith("_saveexec_b64")):
            sdst = _parse_scalar64_operand(operands[0])[0]
            code, literal = _parse_scalar64_operand(operands[1])
            out.append(sop1(name, sdst, code))
            if literal is not None:
                out.append(literal)
        elif name in SOP1_OPS.values():
            sdst = _parse_scalar_operand(operands[0])[0]
            code, literal = _parse_scalar_operand(operands[1])
            out.append(sop1(name, sdst, code))
            if literal is not None:
                out.append(literal)
        elif name in SOPC_OPS.values():
            code, literal = _parse_scalar_operand(operands[0])
            code1, _ = _parse_scalar_operand(operands[1])
            out.append(sopc(name, code, code1))
            if literal is not None:
                out.append(literal)
        elif name in SMEM_OPS.values():
            sdata = _parse_sgpr_span(operands[0])
            sbase = _parse_sgpr_span(operands[1])
            glc = 1 if "glc" in operands else 0
            off_tok = operands[2]
            if off_tok.startswith("s") and not off_tok.startswith("s["):
                imm, offset = 0, int(off_tok[1:])
            else:
                imm, offset = 1, int(off_tok, 0)
            out.extend(smem(name, sdata, sbase, offset=offset,
                            imm=imm, glc=glc))
        elif name.endswith("_e64") and name[:-4] in VOP3A_OPS.values():
            base = name[:-4]
            mods = [t for t in operands
                    if t in ("mul:2", "mul:4", "div:2", "clamp")]
            src_toks = [t for t in operands if t not in mods]
            vdst = _parse_vector_operand(src_toks[0])[0]
            codes, abs_mask, neg_mask = [], 0, 0
            for i, tok in enumerate(src_toks[1:]):
                code, _lit, ab, ng = _parse_vop3a_operand(tok)
                codes.append(code)
                abs_mask |= ab << i
                neg_mask |= ng << i
            while len(codes) < 3:
                codes.append(0)
            omod = {"mul:2": 1, "mul:4": 2, "div:2": 3}
            omod_val = next((omod[t] for t in mods if t in omod), 0)
            out.extend(vop3a(base, vdst, codes[0], codes[1], codes[2],
                             abs_=abs_mask, neg=neg_mask,
                             omod=omod_val,
                             clamp=1 if "clamp" in mods else 0))
        elif name in SOP2_OPS.values():
            sdst = _parse_scalar_operand(operands[0])[0]
            code, literal = _parse_scalar_operand(operands[1])
            ssrc1 = _parse_scalar_operand(operands[2])[0]
            out.append(sop2(name, sdst, code, ssrc1))
            if literal is not None:
                out.append(literal)
        elif name in VOPC_OPS.values():
            if operands[0] != "vcc":
                raise ValueError(f"VOPC line must name vcc first: {line!r}")
            code, literal = _parse_vector_operand(operands[1])
            vsrc1 = _parse_vector_operand(operands[2])[0]
            out.append(vopc(name, code, vsrc1))
            if literal is not None:
                out.append(literal)
        elif name in VOP1_OPS.values():
            vdst = _parse_vector_operand(operands[0])[0]
            code, literal = _parse_vector_operand(operands[1])
            if sdwa_kw is not None:
                out.append(vop1(name, vdst, 256 + SRC_SDWA))
                out.append(sdwa_dword(code, **sdwa_kw))
            else:
                out.append(vop1(name, vdst, code))
                if literal is not None:
                    out.append(literal)
        elif name in VOP2_OPS.values():
            vdst = _parse_vector_operand(operands[0])[0]
            code, literal = _parse_vector_operand(operands[1])
            vsrc1 = _parse_vector_operand(operands[2])[0]
            if sdwa_kw is not None:
                out.append(vop2(name, vdst, 256 + SRC_SDWA, vsrc1))
                out.append(sdwa_dword(code, **sdwa_kw))
            else:
                out.append(vop2(name, vdst, code, vsrc1))
                if literal is not None:
                    out.append(literal)
        elif name in _FLAT_TEXT_NAMES:
            seg = FLAT_SEG_GLOBAL if name.startswith("global_") \
                else FLAT_SEG_FLAT
            base = "flat_" + name.split("_", 1)[1] if seg else name
            kind = FLAT_SHAPES[base][0]
            regs = [t for t in operands if t.startswith("v")]
            saddr, offset, glc, slc = FLAT_SADDR_OFF, 0, 0, 0
            for tok in operands:
                if tok.startswith("s["):
                    saddr = int(tok[2:-1].split(":")[0])
                elif tok.startswith("off:"):
                    offset = int(tok[4:])
                elif tok == "glc":
                    glc = 1
                elif tok == "slc":
                    slc = 1
            if kind == "load":
                vdst = _parse_vgpr_span(regs[0])
                addr = _parse_vgpr_span(regs[1])
                data = 0
            else:
                addr = _parse_vgpr_span(regs[0])
                data = _parse_vgpr_span(regs[1])
                vdst = 0
            out.extend(flat(base, addr, data=data, vdst=vdst,
                            saddr=saddr, offset=offset, seg=seg,
                            glc=glc, slc=slc))
        else:
            raise ValueError(f"unknown mnemonic {name!r}")
    return out

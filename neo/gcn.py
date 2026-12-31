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
(refused -- no scratch aperture or LDS is modelled), branches and
divergence control beyond EXEC initialisation, VOP3/VOP3P packed math,
textures, export. See DESIGN.md roadmap.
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
SOPP_OPS = {0: "s_nop", 1: "s_endpgm", 12: "s_waitcnt"}
# s_waitcnt = 12 (0x0C) is not from memory: AMD's GCN ISA manuals list
# it there, LLVM's SOPInstructions.td defines S_WAITCNT as SOPP 0x0C,
# and the CLRX GCN opcode tables agree across GCN 1.0-1.4. It is a
# synchronisation instruction, executed here as a logged no-op (see
# Wavefront.simplifications and UPGRADE-INTEL.md item 17).
SOP1_OPS = {0: "s_mov_b32"}  # gfx8: 0 (was 3, the GCN 1.0/1.1 value; gfx8 op 3 is s_cmov_b64)
SOP2_OPS = {0: "s_add_u32", 1: "s_sub_u32"}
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
            return self.vgpr[lane][code]
        return self.read_scalar(code - 256, literal)


class ShaderCore:
    """Executes a program (list of dwords) on one wavefront.

    `memory` is the guest memory the FLAT/GLOBAL instructions access:
    a dict of dword address -> dword value, the same shape (and, when
    the machine dispatches, the same object) as the machine's
    WriteData memory, so shader traffic and command-processor traffic
    share one address space. A bare core gets a fresh dict, readable
    and pre-loadable as `core.memory`."""

    def __init__(self, program, sgpr_init=None, sgpr_count=128,
                 vgpr_count=256, memory=None):
        self.program = program
        self.memory = memory if memory is not None else {}
        self.wf = Wavefront(sgpr_init, sgpr_count=sgpr_count,
                            vgpr_count=vgpr_count)

    def run(self, max_instructions=100000):
        wf = self.wf
        while not wf.halted:
            if wf.stats["instructions"] >= max_instructions:
                raise RuntimeError(f"instruction budget {max_instructions} exhausted "
                                   f"(no s_endpgm?) at pc={wf.pc}")
            self.step()
        return wf

    def _fetch(self, idx):
        if idx >= len(self.program):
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
                wf.sgpr[sdst] = wf.read_scalar(ssrc0, literal)
            else:
                raise ValueError(f"unsupported SOP1 op {op} at pc={wf.pc}")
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
            literal = self._fetch(idx + 1) if src0 == 256 + SRC_LITERAL else None
            if name == "v_mov_b32":
                for lane in range(LANES):
                    if (wf.exec_mask >> lane) & 1:
                        wf.vgpr[lane][vdst] = wf.read_vector(src0, lane, literal)
            else:
                raise ValueError(f"unsupported VOP1 op {op} at pc={wf.pc}")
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
            literal = self._fetch(idx + 1) if src0 == 256 + SRC_LITERAL else None
            if name is None:
                raise ValueError(f"unsupported VOP2 op {op} at pc={wf.pc}")
            for lane in range(LANES):
                if not ((wf.exec_mask >> lane) & 1):
                    continue
                a = wf.read_vector(src0, lane, literal)
                b = wf.vgpr[lane][vsrc1]
                if name == "v_add_f32":
                    r = bits_of_f32(f32(a) + f32(b))
                elif name == "v_sub_f32":
                    r = bits_of_f32(f32(a) - f32(b))
                elif name == "v_mul_f32":
                    r = bits_of_f32(f32(a) * f32(b))
                elif name == "v_add_i32":
                    r = (a + b) & MASK32
                elif name == "v_sub_i32":
                    r = (a - b) & MASK32
                else:  # pragma: no cover - table guards this
                    raise AssertionError(name)
                wf.vgpr[lane][vdst] = r
            wf.stats["vector"] += 1
            wf.pc += 8 if literal is not None else 4
            return

        # FLAT / GLOBAL: 110111 (64-bit; field layout at FLAT_OPS)
        if (dw >> 26) == 0x37:
            dw2 = self._fetch(idx + 1)
            fields = _flat_fields(dw, dw2)
            name = fields["name"]
            kind, count, size, signed = FLAT_SHAPES[name]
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
            base = wf.sgpr[saddr] | (wf.sgpr[saddr + 1] << 32)
            return base + _sign_extend(wf.vgpr[lane][addr_reg], 32) \
                + fields["offset"]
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
#   s_mov_b32 s5, <scalar>
#   s_add_u32 s6, <scalar>, s5
#   v_mov_b32 v3, <vector>
#   v_add_i32 v3, <vector>, v2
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
        if name == "s_waitcnt" or simm:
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
        text = f"{name} s{sdst}, {_scalar_operand_text(ssrc0, literal)}"
        return {"name": name, "format": "SOP1", "text": text,
                "size": 2 if literal is not None else 1,
                "sdst": sdst, "ssrc0": ssrc0, "literal": literal}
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
        literal = literal_at(src0, True)
        text = f"{name} v{vdst}, {_vector_operand_text(src0, literal)}"
        return {"name": name, "format": "VOP1", "text": text,
                "size": 2 if literal is not None else 1,
                "vdst": vdst, "src0": src0, "literal": literal}
    if (dw >> 31) == 0:  # VOP2 (gfx8 layout, Stage A / V2)
        vdst = (dw >> 17) & 0xFF
        vsrc1 = (dw >> 9) & 0xFF
        op = (dw >> 25) & 0x3F
        src0 = dw & 0x1FF
        name = VOP2_OPS.get(op)
        if name is None:
            raise ValueError(f"unsupported VOP2 op {op} at dword {idx}")
        literal = literal_at(src0, True)
        text = (f"{name} v{vdst}, {_vector_operand_text(src0, literal)}, "
                f"v{vsrc1}")
        return {"name": name, "format": "VOP2", "text": text,
                "size": 2 if literal is not None else 1,
                "vdst": vdst, "src0": src0, "vsrc1": vsrc1,
                "literal": literal}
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
        parts = line.replace(",", " ").split()
        name, operands = parts[0], parts[1:]
        if name in SOPP_OPS.values():
            simm = int(operands[0], 0) if operands else 0
            out.append(sopp(name, simm))
        elif name in SOP1_OPS.values():
            sdst = _parse_scalar_operand(operands[0])[0]
            code, literal = _parse_scalar_operand(operands[1])
            out.append(sop1(name, sdst, code))
            if literal is not None:
                out.append(literal)
        elif name in SOP2_OPS.values():
            sdst = _parse_scalar_operand(operands[0])[0]
            code, literal = _parse_scalar_operand(operands[1])
            ssrc1 = _parse_scalar_operand(operands[2])[0]
            out.append(sop2(name, sdst, code, ssrc1))
            if literal is not None:
                out.append(literal)
        elif name in VOP1_OPS.values():
            vdst = _parse_vector_operand(operands[0])[0]
            code, literal = _parse_vector_operand(operands[1])
            out.append(vop1(name, vdst, code))
            if literal is not None:
                out.append(literal)
        elif name in VOP2_OPS.values():
            vdst = _parse_vector_operand(operands[0])[0]
            code, literal = _parse_vector_operand(operands[1])
            vsrc1 = _parse_vector_operand(operands[2])[0]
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

"""GCN shader core, v0.1: decode and execute a starter instruction set
over a 64-lane wavefront, with EXEC masking and scalar/vector separation.

Encodings follow the AMD GCN3/GCN4 instruction-set manuals' format
layouts (SOPP / SOP1 / SOP2 / VOP1 / VOP2 field positions are stable
across those manuals). The OPCODE NUMBERS in the tables below are the
v0.1 starter set and are fenced PROVISIONAL in DESIGN.md: each is being
re-verified against the ISA manual in the research pass before v0.2.
The machinery -- operand decoding, inline constants, literal constants,
EXEC-masked vector execution -- is the deliverable here; the tables are
data the research pass confirms or corrects.

Not in v0.1 (named, not silent): memory instructions (FLAT/MUBUF),
branches and divergence control beyond EXEC initialisation, VOP3/VOP3P
packed math, textures, export. See DESIGN.md roadmap.
"""

import struct

LANES = 64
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

# Opcode tables (PROVISIONAL -- see module docstring).
SOPP_OPS = {0: "s_nop", 1: "s_endpgm", 12: "s_waitcnt"}
# s_waitcnt = 12 (0x0C) is not from memory: AMD's GCN ISA manuals list
# it there, LLVM's SOPInstructions.td defines S_WAITCNT as SOPP 0x0C,
# and the CLRX GCN opcode tables agree across GCN 1.0-1.4. It is a
# synchronisation instruction, executed here as a logged no-op (see
# Wavefront.simplifications and UPGRADE-INTEL.md item 17).
SOP1_OPS = {3: "s_mov_b32"}
SOP2_OPS = {0: "s_add_u32", 1: "s_sub_u32"}
VOP1_OPS = {1: "v_mov_b32"}
VOP2_OPS = {
    3: "v_add_f32",
    4: "v_sub_f32",
    7: "v_mul_f32",
    25: "v_add_i32",
    26: "v_sub_i32",
}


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
    """Executes a program (list of dwords) on one wavefront."""

    def __init__(self, program, sgpr_init=None, sgpr_count=128, vgpr_count=256):
        self.program = program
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

        # SOP2: 10
        if (dw >> 30) == 0b10:
            sdst = (dw >> 23) & 0x7F
            ssrc1 = (dw >> 16) & 0x7F
            ssrc0 = (dw >> 8) & 0xFF
            op = dw & 0xFF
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

        # VOP2: 0
        if (dw >> 31) == 0:
            vdst = (dw >> 23) & 0xFF
            vsrc1 = (dw >> 15) & 0xFF
            op = (dw >> 9) & 0x3F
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

        raise ValueError(f"undecodable instruction 0x{dw:08X} at pc={wf.pc}")


# -- assemblers for tests and tooling (same tables the decoder reads) ----

def sopp(op_name, simm=0):
    op = {v: k for k, v in SOPP_OPS.items()}[op_name]
    return (0x17F << 23) | (op << 16) | (simm & 0xFFFF)


def sop1(op_name, sdst, ssrc0):
    op = {v: k for k, v in SOP1_OPS.items()}[op_name]
    return (0x17D << 23) | (sdst << 16) | (op << 8) | ssrc0


def sop2(op_name, sdst, ssrc0, ssrc1):
    op = {v: k for k, v in SOP2_OPS.items()}[op_name]
    return (0b10 << 30) | (sdst << 23) | (ssrc1 << 16) | (ssrc0 << 8) | op


def vop1(op_name, vdst, src0):
    op = {v: k for k, v in VOP1_OPS.items()}[op_name]
    return (0x3F << 25) | (vdst << 17) | (op << 9) | src0


def vop2(op_name, vdst, src0, vsrc1):
    op = {v: k for k, v in VOP2_OPS.items()}[op_name]
    return (vdst << 23) | (vsrc1 << 15) | (op << 9) | src0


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
# executor implements (SOPP/SOP1/SOP2/VOP1/VOP2); anything else raises,
# exactly as the executor raises. VOP3P is NOT here: it stays
# quarantined (DESIGN.md / research report section 4.1) and no decoder
# for it is built.
#
# Canonical text forms (the assembler parses exactly these):
#   s_nop / s_endpgm [0xXXXX]        s_waitcnt 0xXXXX
#   s_mov_b32 s5, <scalar>
#   s_add_u32 s6, <scalar>, s5
#   v_mov_b32 v3, <vector>
#   v_add_i32 v3, <vector>, v2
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
    if (dw >> 30) == 0b10:  # SOP2
        sdst = (dw >> 23) & 0x7F
        ssrc1 = (dw >> 16) & 0x7F
        ssrc0 = (dw >> 8) & 0xFF
        op = dw & 0xFF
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
    if (dw >> 31) == 0:  # VOP2
        vdst = (dw >> 23) & 0xFF
        vsrc1 = (dw >> 15) & 0xFF
        op = (dw >> 9) & 0x3F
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
    raise ValueError(f"undecodable instruction 0x{dw:08X} at dword {idx}")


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
        else:
            raise ValueError(f"unknown mnemonic {name!r}")
    return out

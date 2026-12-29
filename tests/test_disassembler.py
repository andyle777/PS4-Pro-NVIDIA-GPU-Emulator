"""GCN disassembler + round-trip (UPGRADE-INTEL.md section 1.4 item 12;
v0.3 item 11): decode -> print -> re-encode -> byte-equal is the
decoder's acceptance test, landed ahead of any new opcode families.
VOP3P stays quarantined -- it has no decoder here, disassembler or
otherwise."""

from neo.gcn import (ShaderCore, assemble, decode_instruction, disassemble,
                     sopp, sop1, sop2, vop1, vop2, sgpr_operand, SRC_LITERAL)


def corpus():
    """One program using every supported instruction and operand form:
    inline constants (integer, float, small negative), special
    registers, literal constants in scalar and vector positions."""
    return [
        sop1("s_mov_b32", 5, 129),                    # s5 = 1
        sop1("s_mov_b32", 6, 131),                    # s6 = 0.5f bits
        sop1("s_mov_b32", 7, 240),                    # s7 = -16
        sop1("s_mov_b32", 8, SRC_LITERAL), 0xDEADBEEF,
        sop2("s_add_u32", 9, 5, 5),
        sop2("s_sub_u32", 10, 9, 6),
        sopp("s_nop"),
        sopp("s_waitcnt", 0x07FF),
        vop1("v_mov_b32", 1, sgpr_operand(0)),
        vop1("v_mov_b32", 2, 256 + SRC_LITERAL), 0x12345678,
        vop2("v_add_f32", 3, 1, 2),
        vop2("v_sub_f32", 4, 1, 2),
        vop2("v_mul_f32", 5, 1, 2),
        vop2("v_add_i32", 6, 1, 2),
        vop2("v_sub_i32", 7, 1, 2),
        sopp("s_endpgm"),
    ]


def test_round_trip_byte_equal():
    prog = corpus()
    assert assemble(disassemble(prog)) == prog


def test_round_trip_each_instruction():
    prog = corpus()
    idx = 0
    while idx < len(prog):
        decoded = decode_instruction(prog, idx)
        piece = prog[idx: idx + decoded["size"]]
        assert assemble([decoded["text"]]) == piece
        idx += decoded["size"]


def test_disassembly_text_is_canonical():
    lines = disassemble(corpus())
    assert lines[0] == "s_mov_b32 s5, 1"
    assert lines[1] == "s_mov_b32 s6, 0.5"
    assert lines[2] == "s_mov_b32 s7, -16"
    assert lines[3] == "s_mov_b32 s8, lit(0xDEADBEEF)"
    assert lines[4] == "s_add_u32 s9, s5, s5"
    assert lines[6] == "s_nop"
    assert lines[7] == "s_waitcnt 0x07FF"
    assert lines[8] == "v_mov_b32 v1, s0"
    assert lines[9] == "v_mov_b32 v2, lit(0x12345678)"
    assert lines[10] == "v_add_f32 v3, v1, v2"
    assert lines[-1] == "s_endpgm"


def test_disassembled_program_executes_identically():
    prog = corpus()
    rebuilt = assemble(disassemble(prog))
    a = ShaderCore(prog, sgpr_init=[10]).run()
    b = ShaderCore(rebuilt, sgpr_init=[10]).run()
    assert a.sgpr == b.sgpr and a.vgpr == b.vgpr and a.stats == b.stats


def test_unsupported_opcode_refused_by_disassembler():
    bad = (0x17F << 23) | (63 << 16)  # SOPP op 63: not in the table
    try:
        decode_instruction([bad], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("disassembler accepted an unsupported SOPP op")


def test_truncated_literal_refused():
    prog = [sop1("s_mov_b32", 7, SRC_LITERAL)]  # literal dword missing
    try:
        disassemble(prog)
    except ValueError:
        pass
    else:
        raise AssertionError("disassembler accepted a truncated literal")

"""Item 13b (UPGRADE-INTEL.md sections 1.4/16, 3 item 13): FP32
last-bit vectors.

Python floats are FP64. The GCN core's discipline is to round to FP32
after EVERY operation (gcn.f32/bits_of_f32); an implementation that
kept FP64 intermediates through a chain and rounded once at the end
would diverge in the last bit. These vectors pin chains where the two
disciplines provably differ: the expected bits are the per-operation
FP32 results, and each vector also asserts what the FP64-intermediate
answer WOULD have been, so the test cannot pass vacuously under
either discipline by accident.

Vectors worked and cross-checked at landing (29 Dec 2026) with
struct-level FP32 arithmetic independent of the emulator:
  mul chain: 0x3F6619B3 * 0xC0B2EB02 * 0x3FE48529
             per-op FP32 = 0xC10F8DE2, FP64-intermediate = 0xC10F8DE1
  add chain: 0x42778B5C + 0xBF7CAC32 + 0x3F1C9457
             per-op FP32 = 0x42760AFC, FP64-intermediate = 0x42760AFD
No FMA contraction is involved: v_mul_f32/v_add_f32 are separate
instructions and are never fused (the documented choice, item 16)."""

import struct

from neo.gcn import ShaderCore, sopp, vop1, vop2, sgpr_operand


def fp64_chain_mul(a_bits, b_bits, c_bits):
    """What keeping FP64 intermediates would give: one final rounding."""
    a, b, c = (struct.unpack("<f", struct.pack("<I", x))[0]
               for x in (a_bits, b_bits, c_bits))
    return struct.unpack("<I", struct.pack("<f", (a * b) * c))[0]


def fp64_chain_add(a_bits, b_bits, c_bits):
    a, b, c = (struct.unpack("<f", struct.pack("<I", x))[0]
               for x in (a_bits, b_bits, c_bits))
    return struct.unpack("<I", struct.pack("<f", (a + b) + c))[0]


def test_mul_chain_rounds_per_operation():
    a, b, c = 0x3F6619B3, 0xC0B2EB02, 0x3FE48529
    prog = [
        vop1("v_mov_b32", 1, sgpr_operand(0)),   # v1 = a
        vop1("v_mov_b32", 2, sgpr_operand(1)),   # v2 = b
        vop2("v_mul_f32", 3, 1, 2),              # v3 = a * b (FP32-rounded)
        vop1("v_mov_b32", 4, sgpr_operand(2)),   # v4 = c
        vop2("v_mul_f32", 5, 3, 4),              # v5 = v3 * c (FP32-rounded)
        sopp("s_endpgm"),
    ]
    wf = ShaderCore(prog, sgpr_init=[a, b, c]).run()
    assert all(wf.vgpr[lane][5] == 0xC10F8DE2 for lane in range(64))
    # the vector is a real discriminator: FP64 intermediates differ
    assert fp64_chain_mul(a, b, c) == 0xC10F8DE1


def test_add_chain_rounds_per_operation():
    a, b, c = 0x42778B5C, 0xBF7CAC32, 0x3F1C9457
    prog = [
        vop1("v_mov_b32", 1, sgpr_operand(0)),   # v1 = a
        vop1("v_mov_b32", 2, sgpr_operand(1)),   # v2 = b
        vop2("v_add_f32", 3, 1, 2),              # v3 = a + b (FP32-rounded)
        vop1("v_mov_b32", 4, sgpr_operand(2)),   # v4 = c
        vop2("v_add_f32", 5, 3, 4),              # v5 = v3 + c (FP32-rounded)
        sopp("s_endpgm"),
    ]
    wf = ShaderCore(prog, sgpr_init=[a, b, c]).run()
    assert all(wf.vgpr[lane][5] == 0x42760AFC for lane in range(64))
    assert fp64_chain_add(a, b, c) == 0x42760AFD

"""Flat register image (UPGRADE-INTEL.md section 2.7; v0.3 item 8):
one register file with block bases 0x2000 / 0x2C00 / 0xA000, the
compute stage block expressed in the image, PGM address >> 8
semantics in dispatch, and PGM_RSRC1 counts sizing the register
files per launch."""

from neo import pm4
from neo.gcn import sopp, vop1, sgpr_operand
from neo.machine import Machine

PGM = 0x8000


def set_sh(offset, *values):
    return [pm4.header3(pm4.IT_SET_SH_REG, 1 + len(values)), offset, *values]


def kernel():
    return [vop1("v_mov_b32", 3, sgpr_operand(0)), sopp("s_endpgm")]


def dispatch_stream():
    lo, hi = pm4.pgm_address_words(PGM)
    s = set_sh(pm4.SH_COMPUTE_PGM_LO, lo, hi)
    s += set_sh(pm4.SH_COMPUTE_USER_DATA_0, 42)
    s += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    return s


def test_set_sh_reg_writes_into_flat_image_at_sh_base():
    m = Machine()
    m.run_stream(set_sh(pm4.SH_COMPUTE_USER_DATA_0, 0xAA, 0xBB))
    assert m.reg_image[pm4.SH_BLOCK_BASE + pm4.SH_COMPUTE_USER_DATA_0] == 0xAA
    assert m.reg_image[pm4.SH_BLOCK_BASE + pm4.SH_COMPUTE_USER_DATA_0 + 1] == 0xBB
    # the offset-keyed block view reads the same image
    assert m.sh_regs[pm4.SH_COMPUTE_USER_DATA_0] == 0xAA


def test_context_and_config_blocks_have_their_own_bases():
    m = Machine()
    m.run_stream([pm4.header3(pm4.IT_SET_CONTEXT_REG, 2), 0x10, 0xCC])
    m.run_stream([pm4.header3(pm4.IT_SET_CONFIG_REG, 2), 0x20, 0xDD])
    assert m.reg_image[pm4.CONTEXT_BLOCK_BASE + 0x10] == 0xCC
    assert m.reg_image[pm4.CONFIG_BLOCK_BASE + 0x20] == 0xDD
    assert m.context_regs[0x10] == 0xCC and m.config_regs[0x20] == 0xDD


def test_type0_packet_writes_at_its_flat_base():
    m = Machine()
    base = pm4.SH_BLOCK_BASE + pm4.SH_COMPUTE_USER_DATA_0
    header0 = base | ((2 - 1) << 16)  # type 0, count-1 in bits [29:16]
    m.run_stream([header0, 0x11, 0x22])
    assert m.reg_image[base] == 0x11 and m.reg_image[base + 1] == 0x22


def test_pgm_registers_hold_address_shifted_right_8():
    m = Machine()
    m.register_program(PGM, kernel())
    d = m.run_stream(dispatch_stream())[0]
    assert d["program"] == PGM
    assert all(d["wavefront"].vgpr[lane][3] == 42 for lane in range(64))
    # and the stored words really are the address >> 8, not the address
    lo, hi = pm4.pgm_address_words(PGM)
    assert (lo, hi) == (PGM >> 8, 0)


def test_rsrc1_counts_size_register_files_per_launch():
    m = Machine()
    m.register_program(PGM, kernel())
    # RSRC1: VGPRS field 1 -> 8 VGPRs, SGPRS field 1 -> 16 SGPRs.
    rsrc1 = 1 | (1 << 6)
    s = set_sh(pm4.SH_COMPUTE_PGM_RSRC1, rsrc1) + dispatch_stream()
    d = m.run_stream(s)[0]
    wf = d["wavefront"]
    assert len(wf.sgpr) == 16
    assert all(len(wf.vgpr[lane]) == 8 for lane in range(64))
    assert d["resources"]["sgprs"] == 16 and d["resources"]["vgprs"] == 8
    assert all(wf.vgpr[lane][3] == 42 for lane in range(64))


def test_no_rsrc1_means_full_register_files():
    m = Machine()
    m.register_program(PGM, kernel())
    d = m.run_stream(dispatch_stream())[0]
    wf = d["wavefront"]
    assert len(wf.sgpr) == 128
    assert all(len(wf.vgpr[lane]) == 256 for lane in range(64))
    assert d["resources"] == {"sgprs": 128, "vgprs": 256,
                               "user_sgpr": 16, "lds_size": None}

"""Shdr container loader (UPGRADE-INTEL.md section 2.7; v0.3 item 10),
with the item-12 parser-audit rule applied to every length field.

Acceptance (research report section 6, Stage 4, adapted to what this
core executes): a hand-built PM4 stream -- SetShReg -> DispatchDirect
-> EventWriteEop -- runs the staged kernel, the EOP event fires, and
the results match the same kernel run bare. This core has no shader
memory instructions yet (FLAT/MUBUF are roadmap items), so the memory
side of the match is the machine's guest memory: the same WriteData
traffic lands identically in the staged run and the bare run."""

import struct

from neo import pm4
from neo.gcn import ShaderCore, sopp, vop1, vop2, sgpr_operand
from neo.machine import Machine
from neo.shdr import SHDR_MAGIC, build_shdr, parse_shdr, stage_shdr

PGM = 0x8000


def kernel():
    # v3 = s0 + s1 (user data), per lane.
    return [
        vop1("v_mov_b32", 1, sgpr_operand(0)),
        vop1("v_mov_b32", 2, sgpr_operand(1)),
        vop2("v_add_i32", 3, 1, 2),
        sopp("s_endpgm"),
    ]


def container(**kw):
    # RSRC1 for the full files: VGPRS field 63 -> 256, SGPRS field 15
    # -> 128 (a compiled container carries real counts; RSRC1 = 0
    # would size the launch to the minimum 8 SGPRs / 4 VGPRs).
    kw.setdefault("rsrc1", 63 | (15 << 6))
    kw.setdefault("rsrc2", 2 << 1)  # USER_SGPR = 2
    kw.setdefault("usage_slots", [(2, 0, 0, 0)])  # IMM_CONSTBUFFER at s0
    return build_shdr(kernel(), **kw)


def test_parse_header_common_registers_slots_and_code():
    parsed = parse_shdr(container())
    assert parsed["version"] == (1, 0)
    assert parsed["shader_type"] == 4
    assert parsed["shader_size_dwords"] == len(kernel())
    assert parsed["code"] == kernel()
    assert parsed["registers"]["pgm_rsrc2"] == 2 << 1
    assert parsed["input_usage_slots"] == [{
        "usage_type": 2, "usage_name": "IMM_CONSTBUFFER",
        "api_slot": 0, "start_register": 0, "flags": 0}]


def test_stage_registers_land_in_flat_image():
    m = Machine()
    stage_shdr(m, container(), PGM)
    assert m.reg_image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_RSRC2)] == 2 << 1
    lo = m.reg_image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_LO)]
    hi = m.reg_image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_HI)]
    assert pm4.pgm_address_from_words(lo, hi) == PGM
    assert m.programs[PGM] == kernel()


def test_pm4_stream_dispatches_staged_kernel_and_eop_fires():
    m = Machine()
    stage_shdr(m, container(), PGM)
    stream = []
    stream += [pm4.header3(pm4.IT_SET_SH_REG, 3),
               pm4.SH_COMPUTE_USER_DATA_0, 20, 22]
    stream += [pm4.header3(pm4.IT_WRITE_DATA, 5), 0, 0x100, 0, 0xAA, 0xBB]
    stream += [pm4.header3(pm4.IT_DISPATCH_DIRECT, 4), 1, 1, 1, 0]
    stream += [pm4.header3(pm4.IT_EVENT_WRITE_EOP, 1), 0]
    dispatches = m.run_stream(stream)
    # the EOP event fires
    assert ("EventWriteEop", [0]) in m.events
    assert len(dispatches) == 1
    wf = dispatches[0]["wavefront"]
    # Results match the bare-kernel run. Stage B / V6 re-based this
    # comparison (1 Jan 2027): a dispatch now seeds thread identity
    # (v0/v1/v2 = local IDs, SGPRs after the user data = workgroup
    # IDs), so the bare run is seeded the same way -- a 1x1x1 grid
    # of one 64-thread workgroup: local IDs (lane, 0, 0), workgroup
    # ID (0, 0, 0) in s2..s4.
    bare = ShaderCore(kernel(), sgpr_init=[20, 22, 0, 0, 0],
                      local_ids=[(lane, 0, 0) for lane in range(64)]).run()
    assert wf.vgpr == bare.vgpr and wf.sgpr == bare.sgpr
    assert all(wf.vgpr[lane][3] == 42 for lane in range(64))
    # guest memory matches the bare run's WriteData traffic
    bare_machine = Machine()
    bare_machine.run_stream(
        [pm4.header3(pm4.IT_WRITE_DATA, 5), 0, 0x100, 0, 0xAA, 0xBB])
    assert m.memory == bare_machine.memory == {0x40: 0xAA, 0x41: 0xBB}
    # USER_SGPR=2 from the staged RSRC2 gated the user-data load to
    # s0..s1; s2 carries the workgroup ID x instead (Stage B / V6),
    # which is 0 for this 1x1x1 grid.
    assert wf.sgpr[2] == 0


def test_non_compute_container_refused_at_staging():
    data = bytearray(container())
    data[8] = 2  # shader type: pixel, not compute
    try:
        stage_shdr(Machine(), bytes(data), PGM)
    except ValueError:
        pass
    else:
        raise AssertionError("non-compute Shdr staged as compute")


def test_bad_magic_refused():
    data = bytearray(container())
    struct.pack_into("<I", data, 0, 0xDEADBEEF)
    try:
        parse_shdr(bytes(data))
    except ValueError:
        pass
    else:
        raise AssertionError("bad Shdr magic accepted")


def test_length_fields_validated_against_buffer():
    good = container()
    # header size overclaiming the buffer
    data = bytearray(good)
    data[9] = 0xFF  # header size in dwords
    try:
        parse_shdr(bytes(data))
    except ValueError:
        pass
    else:
        raise AssertionError("overclaimed header size accepted")
    # shader size overclaiming the buffer
    data = bytearray(good)
    struct.pack_into("<I", data, 16, 0x7FFFFF)  # shader size field
    try:
        parse_shdr(bytes(data))
    except ValueError:
        pass
    else:
        raise AssertionError("overclaimed shader size accepted")
    # usage-slot count overclaiming the buffer
    data = bytearray(good)
    struct.pack_into("<I", data, 16, len(kernel()) | (0xFF << 24))
    try:
        parse_shdr(bytes(data))
    except ValueError:
        pass
    else:
        raise AssertionError("overclaimed usage-slot count accepted")
    # plain truncation
    try:
        parse_shdr(good[:20])
    except ValueError:
        pass
    else:
        raise AssertionError("truncated Shdr accepted")
    assert SHDR_MAGIC == 0x72646853

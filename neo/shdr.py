"""The `Shdr` shader container loader (UPGRADE-INTEL.md section 2.7;
v0.3 item 10).

PS4 shaders ship in the `Shdr` container (magic 0x72646853, "Shdr")
-- the real-world delivery format the GNM driver points the hardware
at. This loader parses the container, stages its register block into
the machine's flat register image, and registers its code so a PM4
stream can dispatch it the way hardware receives it.

Layout modelled here (little-endian throughout), from the published
GNM container structs [research report S6 / OpenGNM]:

  file header (16 bytes): magic u32, version major/minor u16,
      shader type u8 (4 = compute), header size in dwords u8,
      aux data u8, target GPU modes u8, unused u32
  common data (8 bytes): shader size in dwords (bits [22:0]),
      is-using-SRT (bit 23), input-usage-slot count (bits [31:24]),
      embedded constant-buffer size u16 (double-qwords),
      scratch size per thread u16 (dwords)
  compute stage register block (4 dwords): the stage's first four SH
      registers in hardware order -- PGM_LO, PGM_HI, PGM_RSRC1,
      PGM_RSRC2
  input-usage slots (count x 4 bytes): usage type u8, API slot u8,
      start register u8, flags/SRT dwords-minus-one u8 -- each slot
      describes how one piece of user data is consumed
  shader code (shader size dwords)

Parser audit (UPGRADE-INTEL.md item 14, the PR #35 rule -- the rule
item 12 bound into pm4.decode()'s docstring, applied here as that
item promised): every length field from the container -- header
size, shader size, usage-slot count -- is validated against the
buffer end before it drives an offset, a slice or a loop. A container
that overclaims its buffer is refused, never partially parsed.
"""

import struct

from . import pm4

SHDR_MAGIC = 0x72646853  # "Shdr"
SHADER_TYPE_COMPUTE = 4

_FILE_HEADER = struct.Struct("<IHHBBBBI")   # 16 bytes
_COMMON_DATA = struct.Struct("<IHH")        # 8 bytes
_REGISTER_BLOCK_DWORDS = 4                  # PGM_LO/HI, RSRC1, RSRC2
_MIN_HEADER_DWORDS = 4 + 2 + _REGISTER_BLOCK_DWORDS

# Input-usage types (GNM ShaderInputUsageType, in published order).
USAGE_TYPES = {
    0: "IMM_RESOURCE", 1: "IMM_SAMPLER", 2: "IMM_CONSTBUFFER",
    3: "IMM_VERTEXBUFFER", 4: "IMM_RWRESOURCE", 5: "IMM_ALUFLOATCONST",
    6: "IMM_ALUBOOL32CONST", 7: "SUBPTR_FETCHSHADER",
    8: "PTR_RESOURCETABLE", 9: "PTR_SAMPLERTABLE",
    10: "PTR_CONSTBUFFERTABLE", 11: "PTR_VERTEXBUFFERTABLE",
}


def _dwords(data, offset, count, what):
    if offset < 0 or count < 0 or offset + count * 4 > len(data):
        raise ValueError(f"Shdr {what} overruns the buffer: offset "
                         f"{offset}, {count} dwords, buffer {len(data)} bytes")
    return list(struct.unpack_from(f"<{count}I", data, offset))


def parse_shdr(data):
    """Parse a Shdr container (bytes) into a dict. Raises ValueError
    on a bad magic or any length field that overruns the buffer."""
    if len(data) < _FILE_HEADER.size:
        raise ValueError(f"Shdr buffer is {len(data)} bytes, smaller than "
                         f"the {_FILE_HEADER.size}-byte file header")
    (magic, vermajor, verminor, shader_type, header_dwords,
     _aux, target_modes, _unused) = _FILE_HEADER.unpack_from(data, 0)
    if magic != SHDR_MAGIC:
        raise ValueError(f"bad Shdr magic 0x{magic:08X}, "
                         f"wants 0x{SHDR_MAGIC:08X}")
    if header_dwords < _MIN_HEADER_DWORDS:
        raise ValueError(f"Shdr header size {header_dwords} dwords is "
                         f"smaller than the fixed header "
                         f"({_MIN_HEADER_DWORDS} dwords)")
    header_bytes = header_dwords * 4
    if header_bytes > len(data):
        raise ValueError(f"Shdr header size {header_dwords} dwords "
                         f"overruns the {len(data)}-byte buffer")
    common_raw, embedded_cb, scratch = _COMMON_DATA.unpack_from(
        data, _FILE_HEADER.size)
    shader_size = common_raw & 0x7FFFFF
    is_using_srt = bool((common_raw >> 23) & 1)
    num_slots = (common_raw >> 24) & 0xFF
    if shader_size == 0:
        raise ValueError("Shdr shader size is 0 dwords")
    reg_offset = _FILE_HEADER.size + _COMMON_DATA.size
    registers = _dwords(data, reg_offset, _REGISTER_BLOCK_DWORDS,
                        "register block")
    slots_offset = header_bytes
    if slots_offset + num_slots * 4 > len(data):
        raise ValueError(f"Shdr input-usage slots overrun the buffer: "
                         f"{num_slots} slots at byte {slots_offset}, "
                         f"buffer {len(data)} bytes")
    slots = []
    for i in range(num_slots):
        usage, api_slot, start_reg, flags = struct.unpack_from(
            "<BBBB", data, slots_offset + i * 4)
        slots.append({
            "usage_type": usage,
            "usage_name": USAGE_TYPES.get(usage, f"UNKNOWN_{usage}"),
            "api_slot": api_slot,
            "start_register": start_reg,
            "flags": flags,
        })
    code_offset = slots_offset + num_slots * 4
    code = _dwords(data, code_offset, shader_size, "shader code")
    return {
        "version": (vermajor, verminor),
        "shader_type": shader_type,
        "target_gpu_modes": target_modes,
        "header_size_dwords": header_dwords,
        "shader_size_dwords": shader_size,
        "is_using_srt": is_using_srt,
        "embedded_constant_buffer_dqwords": embedded_cb,
        "scratch_size_per_thread_dwords": scratch,
        "registers": {
            "pgm_lo": registers[0], "pgm_hi": registers[1],
            "pgm_rsrc1": registers[2], "pgm_rsrc2": registers[3],
        },
        "input_usage_slots": slots,
        "code": code,
        "code_offset": code_offset,
    }


def build_shdr(code, rsrc1=0, rsrc2=0, usage_slots=(), link_address=0,
               version=(1, 0), target_gpu_modes=2):
    """Assemble a Shdr container (the producing side, for tests and
    tooling; parse_shdr(build_shdr(...)) round-trips). `usage_slots`
    are (usage_type, api_slot, start_register, flags) tuples."""
    pgm_lo, pgm_hi = pm4.pgm_address_words(link_address)
    common_raw = ((len(code) & 0x7FFFFF)
                  | ((len(usage_slots) & 0xFF) << 24))
    out = bytearray()
    out += _FILE_HEADER.pack(SHDR_MAGIC, version[0], version[1],
                             SHADER_TYPE_COMPUTE, _MIN_HEADER_DWORDS,
                             0, target_gpu_modes, 0)
    out += _COMMON_DATA.pack(common_raw, 0, 0)
    out += struct.pack("<4I", pgm_lo, pgm_hi, rsrc1, rsrc2)
    for slot in usage_slots:
        out += struct.pack("<BBBB", *slot)
    out += struct.pack(f"<{len(code)}I", *code)
    return bytes(out)


def stage_shdr(machine, data, address):
    """Load a compute Shdr container into a Machine: register the
    code at `address`, and stage the register block into the flat
    register image -- PGM lo/hi rewritten for the load address (the
    relocation a driver performs), RSRC1/RSRC2 as compiled. Returns
    the parsed container. Compute containers only: staging another
    stage's block into the compute block would be a silent lie."""
    parsed = parse_shdr(data)
    if parsed["shader_type"] != SHADER_TYPE_COMPUTE:
        raise ValueError(f"Shdr shader type {parsed['shader_type']} is "
                         f"not compute ({SHADER_TYPE_COMPUTE}); only the "
                         f"compute stage is staged")
    machine.register_program(address, parsed["code"])
    pgm_lo, pgm_hi = pm4.pgm_address_words(address)
    image = machine.reg_image
    image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_LO)] = pgm_lo
    image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_HI)] = pgm_hi
    image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_RSRC1)] = parsed["registers"]["pgm_rsrc1"]
    image[pm4.sh_flat(pm4.SH_COMPUTE_PGM_RSRC2)] = parsed["registers"]["pgm_rsrc2"]
    return parsed

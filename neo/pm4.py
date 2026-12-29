"""PM4 command-processor front end: packet framing and the PS4 IT table.

PM4 is the command stream the GPU's command processor consumes. The
framing and the IT opcode table here are the PS4 definitions: the table
is shadPS4's `PM4ItOpcode` enum (read directly from its headers),
cross-checked against AMD's KFD header -- every common value agrees.
The v0.1 table came from the generic CIK headers and differed in
exactly one entry carried here (DRAW_INDEX_2: 0x36 CIK, 0x27 PS4).

  type 0: register write -- base register in bits [15:0] (the PS4
          definition; older generic docs split this as 15 bits plus a
          flag), count in bits [29:16] as (dwords - 1), body follows
  type 2: 0x80000000 -- filler/NOP packet, no body (a desktop-family
          behaviour; shadPS4 models only types 0 and 3, so PS4 streams
          emitting type 2 in practice is UNVERIFIED -- kept, claimed
          as nothing more)
  type 3: the IT packets -- predicate in bit 0, shader_type in bit 1
          (0 graphics, 1 compute), IT opcode in bits [15:8], count in
          bits [29:16] as (dwords - 1), type in bits [31:30] = 3.
          NOTE: this is the PS4 layout, and it is NOT the desktop PM4
          layout (opcode [27:22], count [15:0]). v0.1/v0.2.0 of this
          module used the desktop layout and were self-consistently
          wrong -- their tests assembled and decoded with the same
          layout. Corrected in v0.2.1 against shadPS4's header
          definition and the kernel vid.h macros; the suite now pins
          the layout with hand-built raw headers.
"""

# PS4 IT opcodes (shadPS4 PM4ItOpcode; cross-checked vs AMD KFD).
IT_NOP = 0x10
IT_SET_BASE = 0x11
IT_CLEAR_STATE = 0x12
IT_INDEX_BUFFER_SIZE = 0x13
IT_DISPATCH_DIRECT = 0x15
IT_DISPATCH_INDIRECT = 0x16
IT_ATOMIC_GDS = 0x1D
IT_ATOMIC = 0x1E
IT_OCCLUSION_QUERY = 0x1F
IT_SET_PREDICATION = 0x20
IT_REG_RMW = 0x21
IT_COND_EXEC = 0x22
IT_PRED_EXEC = 0x23
IT_DRAW_INDIRECT = 0x24
IT_DRAW_INDEX_INDIRECT = 0x25
IT_INDEX_BASE = 0x26
IT_DRAW_INDEX_2 = 0x27
IT_CONTEXT_CONTROL = 0x28
IT_INDEX_TYPE = 0x2A
IT_DRAW_INDIRECT_MULTI = 0x2C
IT_DRAW_INDEX_AUTO = 0x2D
IT_NUM_INSTANCES = 0x2F
IT_DRAW_INDEX_MULTI_AUTO = 0x30
IT_INDIRECT_BUFFER_CONST = 0x33
IT_STRMOUT_BUFFER_UPDATE = 0x34
IT_DRAW_INDEX_OFFSET_2 = 0x35
IT_WRITE_DATA = 0x37
IT_DRAW_INDEX_INDIRECT_MULTI = 0x38
IT_MEM_SEMAPHORE = 0x39
IT_WAIT_REG_MEM = 0x3C
IT_INDIRECT_BUFFER = 0x3F
IT_COPY_DATA = 0x40
IT_CP_DMA = 0x41
IT_PFP_SYNC_ME = 0x42
IT_SURFACE_SYNC = 0x43
IT_COND_WRITE = 0x45
IT_EVENT_WRITE = 0x46
IT_EVENT_WRITE_EOP = 0x47
IT_EVENT_WRITE_EOS = 0x48
IT_RELEASE_MEM = 0x49
IT_PREAMBLE_CNTL = 0x4A
IT_DMA_DATA = 0x50
IT_CONTEXT_REG_RMW = 0x51
IT_ACQUIRE_MEM = 0x58
IT_REWIND = 0x59
IT_LOAD_SH_REG = 0x5F
IT_LOAD_CONFIG_REG = 0x60
IT_LOAD_CONTEXT_REG = 0x61
IT_SET_CONFIG_REG = 0x68
IT_SET_CONTEXT_REG = 0x69
IT_SET_CONTEXT_REG_INDIRECT = 0x73
IT_SET_SH_REG = 0x76
IT_SET_SH_REG_OFFSET = 0x77
IT_SET_QUEUE_REG = 0x78
IT_SET_UCONFIG_REG = 0x79
IT_LOAD_CONST_RAM = 0x80
IT_WRITE_CONST_RAM = 0x81
IT_DUMP_CONST_RAM = 0x83
IT_INCREMENT_CE_COUNTER = 0x84
IT_INCREMENT_DE_COUNTER = 0x85
IT_WAIT_ON_CE_COUNTER = 0x86
IT_WAIT_ON_DE_COUNTER_DIFF = 0x88
IT_GET_LOD_STATS = 0x8E

IT_NAMES = {v: k[3:].title().replace("_", "") for k, v in list(globals().items())
            if k.startswith("IT_") and isinstance(v, int)}
# A few names read better in their canonical forms.
IT_NAMES.update({
    IT_NOP: "NOP", IT_CP_DMA: "CommandProcessorDma", IT_PFP_SYNC_ME: "PfpSyncMe",
    IT_DMA_DATA: "DmaData", IT_WRITE_DATA: "WriteData",
    IT_DISPATCH_DIRECT: "DispatchDirect", IT_DISPATCH_INDIRECT: "DispatchIndirect",
    IT_SET_SH_REG: "SetShReg", IT_SET_UCONFIG_REG: "SetUconfigReg",
    IT_SET_CONTEXT_REG: "SetContextReg", IT_SET_CONFIG_REG: "SetConfigReg",
    IT_EVENT_WRITE: "EventWrite", IT_EVENT_WRITE_EOP: "EventWriteEop",
    IT_EVENT_WRITE_EOS: "EventWriteEos", IT_DRAW_INDEX_2: "DrawIndex2",
    IT_DRAW_INDEX_AUTO: "DrawIndexAuto", IT_INDEX_TYPE: "IndexType",
    IT_MEM_SEMAPHORE: "MemSemaphore", IT_WAIT_REG_MEM: "WaitRegMem",
    IT_CLEAR_STATE: "ClearState", IT_SET_BASE: "SetBase",
})

# SH register offsets used by compute dispatch (offsets within the SH
# block, as SET_SH_REG carries them; block base 0x2C00 in the flat
# register image). PROVISIONAL: carried from the CIK compute block,
# re-verification against the PS4 register map is an open item.
SH_COMPUTE_PGM_LO = 0x2C
SH_COMPUTE_PGM_HI = 0x2D
SH_COMPUTE_NUM_THREAD_X = 0x2E
SH_COMPUTE_NUM_THREAD_Y = 0x2F
SH_COMPUTE_NUM_THREAD_Z = 0x30
SH_COMPUTE_USER_DATA_0 = 0x40  # 0x40..0x4F: user data SGPRs 0..15
# PGM_RSRC1/RSRC2 follow NUM_THREAD_Z in this block layout.
# PROVISIONAL, same fence as the rest of the SH_COMPUTE_* offsets.
SH_COMPUTE_PGM_RSRC1 = 0x31
SH_COMPUTE_PGM_RSRC2 = 0x32

# The flat register image (UPGRADE-INTEL.md section 2.7; v0.3 item 8):
# one register file, blocks at fixed dword offsets -- Config from
# 0x2000, SH (per-stage shader blocks) from 0x2C00, Context from
# 0xA000 [shadPS4's register-image model]. The SH_COMPUTE_* offsets
# above are offsets within the SH block; their flat addresses are
# SH_BLOCK_BASE + offset.
CONFIG_BLOCK_BASE = 0x2000
SH_BLOCK_BASE = 0x2C00
CONTEXT_BLOCK_BASE = 0xA000


def flat_address(block_base, offset):
    return block_base + offset


def sh_flat(offset):
    """Flat-image address of an SH-block offset (e.g. SH_COMPUTE_*)."""
    return SH_BLOCK_BASE + offset


def pgm_address_words(address):
    """The (lo, hi) PGM register words for a program address: the
    registers hold `address >> 8` (shader code is 256-byte aligned),
    split into lo/hi dwords."""
    stored = (address >> 8) & 0xFFFFFFFFFF  # 48-bit address >> 8: 40 bits
    return stored & 0xFFFFFFFF, (stored >> 32) & 0xFFFFFFFF


def pgm_address_from_words(lo, hi):
    """Reconstruct the program address from the PGM lo/hi registers:
    the stored value is `address >> 8`, so shift back."""
    return ((((hi & 0xFFFFFFFF) << 32) | (lo & 0xFFFFFFFF)) << 8) & 0xFFFFFFFFFFFF


# PGM_RSRC field layouts (GCN-documented bit positions; the counts the
# machine sizes register files from, UPGRADE-INTEL.md section 2.7).
# RSRC1: VGPRS in bits [5:0], allocation granularity 4;
#        SGPRS in bits [13:6], allocation granularity 8.
# RSRC2: USER_SGPR in bits [5:1] (how many of the 16 user-data
#        registers are loaded into SGPRs 0..15 at launch);
#        LDS_SIZE in bits [22:15] (carried raw -- no consumer yet
#        charges or allocates from it, per the carried-not-charged
#        rule in UPGRADE-INTEL.md section 1.2 item 6).

def pgm_rsrc1_counts(rsrc1):
    return {
        "vgprs": ((rsrc1 & 0x3F) + 1) * 4,
        "sgprs": (((rsrc1 >> 6) & 0xFF) + 1) * 8,
    }


def pgm_rsrc2_user_sgpr(rsrc2):
    return (rsrc2 >> 1) & 0x1F


def pgm_rsrc2_lds_size(rsrc2):
    return (rsrc2 >> 15) & 0xFF


class Packet:
    __slots__ = ("ptype", "opcode", "body", "offset", "shader_type")

    def __init__(self, ptype, opcode, body, offset, shader_type=None):
        self.ptype = ptype
        self.opcode = opcode      # type 3: IT opcode; type 0: base register
        self.body = body
        self.offset = offset
        self.shader_type = shader_type  # type 3 only: 0 graphics, 1 compute

    @property
    def name(self):
        if self.ptype == 3:
            return IT_NAMES.get(self.opcode, f"IT_0x{self.opcode:02X}")
        return f"TYPE{self.ptype}"

    def __repr__(self):
        return f"<Packet {self.name} body={len(self.body)}dw @{self.offset}>"


def decode(stream):
    """Decode a PM4 dword stream into Packets. Raises ValueError on a
    truncated or malformed stream -- a command processor must not guess.

    Parser audit (UPGRADE-INTEL.md item 14, the PR #35 rule -- a GPU
    command processor parses untrusted binaries, so every length field
    from the stream is validated before it drives an index or a slice):
    the only length field in PM4 framing is the header count, 14 bits
    wide in both the type-0 and type-3 PS4 layouts, so a packet body
    is at most 16384 dwords. That count is checked against the dwords
    actually remaining in the stream BEFORE the body slice is taken;
    no slice, index or loop in this module is driven by an unchecked
    count. Packet bodies are then consumed by the machine, which
    validates each fixed-shape body it indexes (DispatchDirect is
    exactly 4 dwords; WriteData needs at least its 3 control/address
    dwords) -- see neo/machine.py."""
    packets = []
    i = 0
    n = len(stream)
    while i < n:
        header = stream[i]
        ptype = (header >> 30) & 0x3
        if ptype == 2:
            packets.append(Packet(2, None, [], i))
            i += 1
        elif ptype == 3:
            opcode = (header >> 8) & 0xFF                    # PS4 layout
            count = ((header >> 16) & 0x3FFF) + 1            # body dwords
            if count > n - (i + 1):
                raise ValueError(f"truncated type-3 packet at dword {i}: "
                                 f"wants {count} body dwords, "
                                 f"has {n - (i + 1)}")
            body = stream[i + 1: i + 1 + count]
            packets.append(Packet(3, opcode, body, i, shader_type=(header >> 1) & 1))
            i += 1 + count
        elif ptype == 0:
            base = header & 0xFFFF                 # PS4 definition
            count = ((header >> 16) & 0x3FFF) + 1  # body dwords
            if count > n - (i + 1):
                raise ValueError(f"truncated type-0 packet at dword {i}: "
                                 f"wants {count} body dwords, "
                                 f"has {n - (i + 1)}")
            body = stream[i + 1: i + 1 + count]
            packets.append(Packet(0, base, body, i))
            i += 1 + count
        else:
            raise ValueError(f"type-1 packet at dword {i}: reserved, invalid in PM4")
    return packets


def header3(opcode, body_dwords, shader_type=0):
    """Assemble a PS4 type-3 header (for tests and tooling).

    body_dwords must fit the 14-bit count field (1..16384); anything
    else is refused here rather than silently truncated into a header
    that decodes as a different packet (the same PR #35 audit rule as
    decode(), applied to the producing side)."""
    if not 1 <= body_dwords <= 0x4000:
        raise ValueError(f"header3 body_dwords {body_dwords} does not fit "
                         f"the 14-bit count field (1..16384)")
    return ((3 << 30) | (((body_dwords - 1) & 0x3FFF) << 16)
            | ((opcode & 0xFF) << 8) | ((shader_type & 1) << 1))

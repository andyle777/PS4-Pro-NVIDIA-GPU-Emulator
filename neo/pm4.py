"""PM4 command-processor front end: packet framing and a starter IT set.

PM4 is the command stream the GPU's command processor consumes. This
module decodes the packet framing exactly as the public CIK-era PM4
headers define it (the radeon/amdgpu PACKET3_* tables; Liverpool/Neo is
the same command-processor lineage):

  type 0: bits [31:30] = 0, base register in bits [27:8]... (register
          writes, count in bits [29:16] on the CIK form used here is the
          type-3-style header; see decode() -- v0.1 decodes type 3 and
          type 2 fully, type 0 headers are reported, bodies skipped)
  type 2: 0x80000000 -- filler/NOP packet, no body
  type 3: bits [31:30] = 3, IT opcode in bits [29:22], body length in
          bits [15:0] as (dwords - 1)

The IT opcode numbers below are the CIK PACKET3 values. They are marked
PROVISIONAL in DESIGN.md: the PS4's Liverpool command processor is the
same family, but every number is being re-verified against PS4-specific
sources in the research pass before v0.2. The framing (which is what the
decoder machinery depends on) is not in doubt.
"""

# PACKET3 IT opcodes (CIK table, public radeon/amdgpu headers).
IT_NOP = 0x10
IT_SET_BASE = 0x11
IT_CLEAR_STATE = 0x12
IT_DISPATCH_DIRECT = 0x15
IT_DISPATCH_INDIRECT = 0x16
IT_WRITE_DATA = 0x37
IT_MEM_SEMAPHORE = 0x39
IT_WAIT_REG_MEM = 0x3C
IT_EVENT_WRITE = 0x46
IT_EVENT_WRITE_EOP = 0x47
IT_DMA_DATA = 0x50
IT_SET_CONTEXT_REG = 0x69
IT_SET_SH_REG = 0x76
IT_SET_UCONFIG_REG = 0x79
IT_DRAW_INDEX_AUTO = 0x2D
IT_DRAW_INDEX_2 = 0x36
IT_INDEX_TYPE = 0x2A

IT_NAMES = {
    IT_NOP: "NOP",
    IT_SET_BASE: "SET_BASE",
    IT_CLEAR_STATE: "CLEAR_STATE",
    IT_DISPATCH_DIRECT: "DISPATCH_DIRECT",
    IT_DISPATCH_INDIRECT: "DISPATCH_INDIRECT",
    IT_WRITE_DATA: "WRITE_DATA",
    IT_MEM_SEMAPHORE: "MEM_SEMAPHORE",
    IT_WAIT_REG_MEM: "WAIT_REG_MEM",
    IT_EVENT_WRITE: "EVENT_WRITE",
    IT_EVENT_WRITE_EOP: "EVENT_WRITE_EOP",
    IT_DMA_DATA: "DMA_DATA",
    IT_SET_CONTEXT_REG: "SET_CONTEXT_REG",
    IT_SET_SH_REG: "SET_SH_REG",
    IT_SET_UCONFIG_REG: "SET_UCONFIG_REG",
    IT_DRAW_INDEX_AUTO: "DRAW_INDEX_AUTO",
    IT_DRAW_INDEX_2: "DRAW_INDEX_2",
    IT_INDEX_TYPE: "INDEX_TYPE",
}

# SH register offsets used by compute dispatch (CIK sh_reg block; the
# compute program's resource registers live here). Offsets are register
# indices within the SH block, as SET_SH_REG carries them.
SH_COMPUTE_PGM_LO = 0x2C
SH_COMPUTE_PGM_HI = 0x2D
SH_COMPUTE_NUM_THREAD_X = 0x2E
SH_COMPUTE_NUM_THREAD_Y = 0x2F
SH_COMPUTE_NUM_THREAD_Z = 0x30
SH_COMPUTE_USER_DATA_0 = 0x40  # 0x40..0x4F: user data SGPRs 0..15


class Packet:
    __slots__ = ("ptype", "opcode", "body", "offset")

    def __init__(self, ptype, opcode, body, offset):
        self.ptype = ptype
        self.opcode = opcode
        self.body = body
        self.offset = offset

    @property
    def name(self):
        if self.ptype == 3:
            return IT_NAMES.get(self.opcode, f"IT_0x{self.opcode:02X}")
        return f"TYPE{self.ptype}"

    def __repr__(self):
        return f"<Packet {self.name} body={len(self.body)}dw @{self.offset}>"


def decode(stream):
    """Decode a PM4 dword stream into Packets. Raises ValueError on a
    truncated or malformed stream -- a command processor must not guess."""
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
            opcode = (header >> 22) & 0xFF
            count = (header & 0xFFFF) + 1  # body dwords
            body = stream[i + 1: i + 1 + count]
            if len(body) < count:
                raise ValueError(f"truncated type-3 packet at dword {i}: "
                                 f"wants {count} body dwords, has {len(body)}")
            packets.append(Packet(3, opcode, body, i))
            i += 1 + count
        elif ptype == 0:
            count = ((header >> 16) & 0x3FFF) + 1
            body = stream[i + 1: i + 1 + count]
            if len(body) < count:
                raise ValueError(f"truncated type-0 packet at dword {i}")
            packets.append(Packet(0, (header >> 8) & 0xFF, body, i))
            i += 1 + count
        else:
            raise ValueError(f"type-1 packet at dword {i}: reserved, invalid in PM4")
    return packets


def header3(opcode, body_dwords):
    """Assemble a type-3 header (for tests and tooling)."""
    return (3 << 30) | ((opcode & 0xFF) << 22) | ((body_dwords - 1) & 0xFFFF)

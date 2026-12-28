"""PM4 framing: decode round-trips, truncation refused, type handling."""

from neo import pm4


def test_type3_round_trip():
    stream = [pm4.header3(pm4.IT_SET_SH_REG, 3), 0x2C, 0x1000, 0x0]
    pkts = pm4.decode(stream)
    assert len(pkts) == 1
    p = pkts[0]
    assert p.ptype == 3 and p.opcode == pm4.IT_SET_SH_REG
    assert p.name == "SetShReg"
    assert p.body == [0x2C, 0x1000, 0x0]


def test_draw_index_2_is_the_ps4_value():
    # Regression: the v0.1 CIK table carried 0x36; on PS4 it is 0x27
    # (shadPS4 PM4ItOpcode, cross-checked vs AMD's KFD header).
    assert pm4.IT_DRAW_INDEX_2 == 0x27
    pkts = pm4.decode([pm4.header3(0x27, 1), 0])
    assert pkts[0].name == "DrawIndex2"


def test_type0_base_is_16_bits_ps4_definition():
    header = (5 - 1) << 16 | 0x2C00  # count-1 in [29:16], base in [15:0]
    pkts = pm4.decode([header, 1, 2, 3, 4, 5])
    assert pkts[0].ptype == 0
    assert pkts[0].opcode == 0x2C00  # base register, not an opcode
    assert pkts[0].body == [1, 2, 3, 4, 5]


def test_type3_header_is_the_ps4_layout_hand_built():
    # Pin the layout from raw bits, NOT via header3(): the v0.1/v0.2.0
    # suite assembled and decoded with the same (desktop) layout and so
    # could not catch the mismatch. PS4 type 3 [shadPS4/vid.h]:
    # predicate bit 0, shader_type bit 1, opcode [15:8], count [29:16].
    header = (3 << 30) | ((3 - 1) << 16) | (0x76 << 8) | (1 << 1)
    pkts = pm4.decode([header, 0x40, 20, 22])
    assert pkts[0].opcode == pm4.IT_SET_SH_REG
    assert pkts[0].shader_type == 1
    assert pkts[0].body == [0x40, 20, 22]
    # And the desktop layout must NOT decode as the same packet: the
    # desktop reading of these bits is a different opcode entirely.
    assert ((header >> 22) & 0xFF) != pm4.IT_SET_SH_REG


def test_type2_filler():
    pkts = pm4.decode([0x80000000, 0x80000000])
    assert len(pkts) == 2 and all(p.ptype == 2 for p in pkts)


def test_truncated_type3_refused():
    try:
        pm4.decode([pm4.header3(pm4.IT_NOP, 4), 0x0])
    except ValueError as e:
        assert "truncated" in str(e)
    else:
        raise AssertionError("truncated stream was accepted")


def test_type1_refused():
    try:
        pm4.decode([1 << 30])
    except ValueError:
        pass
    else:
        raise AssertionError("type-1 packet was accepted")


def test_mixed_stream_offsets():
    stream = [0x80000000,
              pm4.header3(pm4.IT_NOP, 1), 0x0,
              pm4.header3(pm4.IT_EVENT_WRITE, 1), 0x2A]
    pkts = pm4.decode(stream)
    assert [p.name for p in pkts] == ["TYPE2", "NOP", "EventWrite"]
    assert pkts[2].offset == 3

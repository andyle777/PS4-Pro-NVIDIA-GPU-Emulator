"""PM4 framing: decode round-trips, truncation refused, type handling."""

from neo import pm4


def test_type3_round_trip():
    stream = [pm4.header3(pm4.IT_SET_SH_REG, 3), 0x2C, 0x1000, 0x0]
    pkts = pm4.decode(stream)
    assert len(pkts) == 1
    p = pkts[0]
    assert p.ptype == 3 and p.opcode == pm4.IT_SET_SH_REG
    assert p.name == "SET_SH_REG"
    assert p.body == [0x2C, 0x1000, 0x0]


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
    assert [p.name for p in pkts] == ["TYPE2", "NOP", "EVENT_WRITE"]
    assert pkts[2].offset == 3

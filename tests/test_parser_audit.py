"""Item 12b (UPGRADE-INTEL.md sections 1.4/14, 3 item 12): the PR #35
parser audit applied to the PM4 walker and the machine's body indexing.

Standing audit question: where does a length or offset field from the
(untrusted) stream drive an iterator or an index without a bounds
check against the buffer end? Every such place is clamped/validated:
header counts are checked against the remaining stream BEFORE the
body slice, header3 refuses counts that do not fit the 14-bit field,
and the machine validates each fixed-shape body it indexes."""

from neo import pm4
from neo.machine import Machine


def test_type3_max_count_against_short_stream_refused():
    # count field maxed: 0x3FFF + 1 = 16384 body dwords claimed, 1 given
    header = (3 << 30) | (0x3FFF << 16) | (pm4.IT_NOP << 8)
    try:
        pm4.decode([header, 0])
    except ValueError as e:
        assert "truncated type-3" in str(e) and "16384" in str(e)
    else:
        raise AssertionError("max-count type-3 packet was accepted")


def test_type0_truncated_refused():
    header = (5 - 1) << 16 | 0x2C00  # wants 5 body dwords, 2 given
    try:
        pm4.decode([header, 1, 2])
    except ValueError as e:
        assert "truncated type-0" in str(e)
    else:
        raise AssertionError("truncated type-0 packet was accepted")


def test_header3_rejects_counts_outside_the_14_bit_field():
    for bad in (0, -1, 0x4001, 10 ** 6):
        try:
            pm4.header3(pm4.IT_NOP, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"header3 accepted body_dwords={bad}")
    # the extremes of the field itself are fine
    pm4.header3(pm4.IT_NOP, 1)
    pm4.header3(pm4.IT_NOP, 0x4000)


def test_write_data_short_body_refused():
    m = Machine()
    # body [control, addr_lo] -- addr_hi is indexed by the handler
    stream = [pm4.header3(pm4.IT_WRITE_DATA, 2), 0, 0x100]
    try:
        m.run_stream(stream)
    except ValueError as e:
        assert "WriteData" in str(e)
    else:
        raise AssertionError("short WriteData body was accepted")
    assert m.memory == {}


def test_set_sh_reg_empty_body_refused():
    # decode() can never produce this (count >= 1), but a hand-built
    # Packet must not index body[0] unchecked either.
    m = Machine()
    pkt = pm4.Packet(3, pm4.IT_SET_SH_REG, [], 0)
    try:
        m._exec(pkt)
    except ValueError as e:
        assert "empty body" in str(e)
    else:
        raise AssertionError("empty SetShReg body was accepted")

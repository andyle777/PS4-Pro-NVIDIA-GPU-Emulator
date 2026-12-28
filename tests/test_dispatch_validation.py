"""DispatchDirect has exactly four body dwords (no silently dropped tail)."""

from neo import pm4
from neo.gcn import sopp
from neo.machine import Machine


def _run(body):
    m = Machine(programs={0: [sopp("s_endpgm")]})
    stream = [pm4.header3(pm4.IT_DISPATCH_DIRECT, len(body)), *body]
    return m, stream


def test_dispatch_rejects_short_body():
    m, stream = _run([1, 1, 1])
    try:
        m.run_stream(stream)
    except ValueError as exc:
        assert "wants 4" in str(exc)
    else:
        raise AssertionError("short DispatchDirect accepted")
    assert not m.dispatches and m.last_core is None


def test_dispatch_rejects_oversized_body_without_launch():
    m, stream = _run([1, 1, 1, 0, 0xDEADBEEF])
    try:
        m.run_stream(stream)
    except ValueError as exc:
        assert "wants 4" in str(exc)
    else:
        raise AssertionError("oversized DispatchDirect accepted and launched")
    assert not m.dispatches and m.last_core is None


def test_dispatch_accepts_exact_body():
    m, stream = _run([1, 1, 1, 0])
    assert len(m.run_stream(stream)) == 1
    assert m.last_core is not None

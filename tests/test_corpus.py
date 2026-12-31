"""Stage A / V4 (31 Dec 2026): run the manufactured verification
corpus (tests/corpus_cases.py, corpus/README.md).

Every case carries hand-computed expected results; a future opcode or
format correction is supposed to land against a failing corpus case
first. This runner checks every expectation a case declares.
"""

from neo.gcn import ShaderCore
from neo.machine import Machine
from tests.corpus_cases import CASES, pm4_stream_for


def _check(wf, memory, expect):
    for reg, value in expect.get("sgpr", {}).items():
        assert wf.sgpr[reg] == value, f"sgpr[{reg}]"
    for reg, value in expect.get("vgpr", {}).items():
        assert all(wf.vgpr[lane][reg] == value for lane in range(64)), \
            f"vgpr[{reg}]"
    for reg, lanes in expect.get("vgpr_lane", {}).items():
        for lane, value in lanes.items():
            assert wf.vgpr[lane][reg] == value, f"vgpr[{lane}][{reg}]"
    for idx, value in expect.get("memory", {}).items():
        assert memory[idx] == value, f"memory[{idx}]"


def test_corpus_cases_run_to_their_expected_results():
    assert CASES, "the corpus must not be empty"
    for case in CASES:
        if case["kind"] == "shader":
            core = ShaderCore(case["program"],
                              sgpr_init=case.get("sgpr_init"),
                              memory=dict(case.get("memory_in", {})))
            if "exec_mask" in case:
                core.wf.exec_mask = case["exec_mask"]
            wf = core.run()
            _check(wf, core.memory, case["expect"])
        elif case["kind"] == "pm4_dispatch":
            machine = Machine()
            machine.register_program(case["pgm_addr"], case["program"])
            dispatches = machine.run_stream(pm4_stream_for(case))
            assert len(dispatches) == 1, case["name"]
            _check(dispatches[0]["wavefront"], machine.memory,
                   case["expect"])
        else:
            raise AssertionError(f"unknown corpus kind {case['kind']!r}")


def test_corpus_covers_the_existing_families():
    names = " ".join(case["name"] for case in CASES)
    for token in ("scalar", "vector_float", "vector_int", "exec",
                  "flat", "global", "pm4"):
        assert token in names, f"corpus has no {token} case"

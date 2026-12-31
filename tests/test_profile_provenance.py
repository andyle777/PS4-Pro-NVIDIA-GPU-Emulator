"""Stage A / V3 (31 Dec 2026): profile provenance restructure.

Per UPGRADE-INTEL.md section 1.1 items 1-3 and section 1.3 item 9:
per-value-group provenance + evidence maps with a load test that
fails when a documented group lacks evidence (including the negative
case), an explicit ABSENT list, and a profile<->machine consistency
test pinning the duplicated constants equal -- LANES is now derived
from the profile, the single source of truth.
"""

import copy

from neo import gcn
from neo.profile import MODES, NEO, VALUE_GROUPS, validate_profile


def test_profile_validates_at_load():
    assert validate_profile() is True
    for group in VALUE_GROUPS:
        assert NEO["provenance"][group] == "documented"
        assert NEO["evidence"][group]  # non-empty source text


def test_missing_evidence_fails_load():
    # The negative case (the merge rule's test): strip one documented
    # group's evidence and the load must fail.
    broken = copy.deepcopy(NEO)
    del broken["evidence"]["compute"]
    try:
        validate_profile(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("load accepted a documented group "
                             "with no evidence entry")


def test_missing_provenance_fails_load():
    broken = copy.deepcopy(NEO)
    del broken["provenance"]["memory"]
    try:
        validate_profile(broken)
    except ValueError:
        pass
    else:
        raise AssertionError("load accepted a group with no "
                             "provenance class")


def test_absent_list_names_the_gaps():
    names = {entry["name"] for entry in NEO["absent"]}
    assert names == {"per_instruction_latencies", "l2_latency",
                     "id_buffer_timing"}
    for entry in NEO["absent"]:
        assert entry["reason"]
    # Absent means absent: none of these are smuggled in as values.
    for name in names:
        assert name not in NEO


def test_profile_machine_consistency():
    # One fact, one source: the core's lane count IS the profile's.
    assert gcn.LANES == NEO["wavefront_lanes"] == 64
    # Modes agree with the profile everywhere they restate it.
    assert MODES["pro"] == {"cus": NEO["compute_units"],
                            "clock_mhz": NEO["clock_mhz_pro"]}
    assert MODES["base_compat"] == {"cus": NEO["cus_per_wing"],
                                    "clock_mhz": NEO["clock_mhz_base_compat"]}
    # Derived arithmetic in the profile is self-consistent.
    assert NEO["stream_processors"] == \
        NEO["compute_units"] * NEO["wavefront_lanes"]
    assert NEO["compute_units"] == NEO["wings"] * NEO["cus_per_wing"]

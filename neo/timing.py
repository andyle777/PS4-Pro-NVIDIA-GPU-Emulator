"""Neo timing annex, in the Slice-1 pattern: parameters carried as data,
charged by a simple model, and labelled for what they are.

MODELLED, not measured. There is no published per-instruction latency
table for Neo; the cycle costs below are first-order modelling choices
(a scalar instruction issues in 1 cycle on the scalar unit; a vector
instruction occupies a CU's SIMD for 4 cycles, the GCN wavefront issue
quantum) made so the annex's shape -- profile data in, cycle account
out -- exists from v0.1. They are parameters to be replaced by researched
values, never measurements. The clock rates ARE the documented record
(profile.py): 911 MHz Pro mode, 800 MHz base-compat with one wing down.
"""

import os

from .profile import MODES

CYCLES = {
    "scalar_instruction": 1,   # MODELLED
    "vector_instruction": 4,   # MODELLED: one wavefront instruction, 64 lanes / 16-wide SIMD x 4
}

# --- The annex switch (UPGRADE-INTEL.md section 1.2 item 5, v0.3 item 13)
#
# The per-class annex is opt-in: one switch, default OFF. The switch is
# the Machine's `timing_annex` argument, or the NEO_TIMING_ANNEX
# environment variable ("1"/"on"/"true"/"yes") when no argument is
# given. With the switch OFF, dispatch charges cycles through
# cycles_for() exactly as it did before the annex existed -- that
# reducibility is tested, not asserted (tests/test_annex_switch.py:
# annex off == pre-annex stats, results and cycle account, bit for
# bit). With the switch ON, the charge is computed per instruction
# class from PER_CLASS_CYCLES and the dispatch record carries the
# per-class breakdown; nothing else about the run changes.
ANNEX_ENV_VAR = "NEO_TIMING_ANNEX"

# Per-class costs, the annex's charge table. The values are TODAY the
# same MODELLED values as CYCLES (scalar 1, vector 4): the per-class
# structure lands first, and per UPGRADE-INTEL.md section 1.2 item 8 a
# timing value changes only with hardware measurements or published
# evidence cited -- never benchmark tuning, never invention. When
# evidence-backed per-class values land, they land here, and the
# equivalence test pins that the OFF path did not move.
PER_CLASS_CYCLES = {
    "scalar": CYCLES["scalar_instruction"],   # MODELLED
    "vector": CYCLES["vector_instruction"],   # MODELLED
}


def cycles_for(stats):
    return (stats["scalar"] * CYCLES["scalar_instruction"]
            + stats["vector"] * CYCLES["vector_instruction"])


def cycles_by_class(stats):
    """The annex charge, broken down per instruction class."""
    return {cls: stats[cls] * cost for cls, cost in PER_CLASS_CYCLES.items()}


def cycles_for_per_class(stats):
    return sum(cycles_by_class(stats).values())


def annex_enabled(flag=None):
    """Resolve the annex switch: explicit flag wins, then the
    NEO_TIMING_ANNEX environment variable, then OFF."""
    if flag is not None:
        return bool(flag)
    return os.environ.get(ANNEX_ENV_VAR, "").strip().lower() in (
        "1", "on", "true", "yes")


def duration_ns(cycles, mode="pro"):
    mhz = MODES[mode]["clock_mhz"]
    return cycles * 1000.0 / mhz


def cus_for_mode(mode="pro"):
    return MODES[mode]["cus"]

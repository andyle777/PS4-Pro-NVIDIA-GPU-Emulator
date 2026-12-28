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

from .profile import MODES

CYCLES = {
    "scalar_instruction": 1,   # MODELLED
    "vector_instruction": 4,   # MODELLED: one wavefront instruction, 64 lanes / 16-wide SIMD x 4
}


def cycles_for(stats):
    return (stats["scalar"] * CYCLES["scalar_instruction"]
            + stats["vector"] * CYCLES["vector_instruction"])


def duration_ns(cycles, mode="pro"):
    mhz = MODES[mode]["clock_mhz"]
    return cycles * 1000.0 / mhz


def cus_for_mode(mode="pro"):
    return MODES[mode]["cus"]

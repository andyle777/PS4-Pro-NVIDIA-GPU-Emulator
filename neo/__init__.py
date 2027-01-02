"""PS4 Pro 'Neo' GPU emulator (standalone).

A reference emulator for the PS4 Pro GPU (CXD90044GB, GCN 4): a PM4
command processor, a GCN wavefront shader core, the Neo device profile,
and a modelled timing annex. See DESIGN.md for scope and the roadmap,
including what is provisional and what is not built yet.
"""

from .profile import NEO, MODES
from .machine import Machine

__all__ = ["NEO", "MODES", "Machine"]
__version__ = "0.4.1"

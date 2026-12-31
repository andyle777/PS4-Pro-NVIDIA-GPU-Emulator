"""The Neo device profile: the PS4 Pro GPU (CXD90044GB) as data.

Values are the documented public record (Sony/AMD via the Digital Foundry
technical coverage of Mark Cerny's Neo presentation, and the TechPowerUp
GPU database entry for the PlayStation 4 Pro GPU). Anything not in that
record is marked MODELLED where it appears (see timing.py).

Deliberately EXCLUDED: the claim of 40 physical CUs with 4 disabled for
yield, which circulates in AI-generated summaries of this GPU. Sony's
documented design is 36 CUs in two mirrored 18-CU wings; the 40-physical
figure is not in Sony's or AMD's published layout and is not carried here.
The research report flags the same claim UNVERIFIED, "contradicted in
shape by Cerny's 36-CU design account; model 36" (Neo research report
section 4.5) -- the exclusion carries that evidence, per
UPGRADE-INTEL.md section 1.1 item 3.

Provenance (Stage A / V3, 31 Dec 2026; UPGRADE-INTEL.md section 1.1
items 1-3, 9): every value group below carries a provenance class in
NEO["provenance"] and a source text in NEO["evidence"], merged
atomically -- validate_profile() runs at load and FAILS when a
documented group lacks an evidence entry (the negative case is tested:
evidence stripped -> load fails). Values the record does not carry are
listed in NEO["absent"], named as absent, never filled. The profile is
the single source of truth: neo/gcn.py derives LANES from
wavefront_lanes here, and a profile<->machine consistency test pins
the profile, the core and the modes equal.
"""

# Value groups: group name -> the NEO keys it covers. The provenance
# and evidence maps below are keyed by exactly these group names.
VALUE_GROUPS = {
    "identity": ["id", "model", "chip", "vendor", "architecture"],
    "silicon": ["process_nm", "die_mm2", "transistors_b"],
    "compute": ["compute_units", "wings", "cus_per_wing",
                "stream_processors", "wavefront_lanes", "tmus", "rops"],
    "clocks": ["clock_mhz_pro", "clock_mhz_base_compat"],
    "throughput": ["tflops_fp32", "tflops_fp16"],
    "memory": ["memory_gb", "memory_type", "memory_bus_bits",
               "memory_gbps", "memory_bandwidth_gbs", "os_memory"],
    "features": ["features"],
}

NEO = {
    "id": "sony/neo-cxd90044gb",
    "model": "PlayStation 4 Pro GPU (Neo)",
    "chip": "CXD90044GB",
    "vendor": "AMD (semi-custom for Sony)",
    "architecture": "GCN 4 (Polaris) with post-Polaris (Vega-preview) features",
    "process_nm": 16,                      # TSMC CLN16FF+
    "die_mm2": 322,
    "transistors_b": 5.70,
    "compute_units": 36,
    "wings": 2,                            # the butterfly: two mirrored 18-CU halves
    "cus_per_wing": 18,
    "stream_processors": 2304,             # 36 CU x 64 lanes
    "wavefront_lanes": 64,
    "tmus": 144,
    "rops": 32,
    "clock_mhz_pro": 911,
    "clock_mhz_base_compat": 800,          # one wing powered down, base PS4 timing
    "tflops_fp32": 4.20,
    "tflops_fp16": 8.40,                   # native 2:1 double-rate FP16 (Rapid Packed Math)
    "memory_gb": 8,
    "memory_type": "GDDR5",
    "memory_bus_bits": 256,
    "memory_gbps": 6.8,
    "memory_bandwidth_gbs": 217.6,
    "os_memory": "1 GB DDR3 for background OS apps (frees 512 MB of GDDR5 for games)",
    "features": [
        "butterfly: two mirrored 18-CU wings; base-compat mode powers one wing down",
        "hardware ID buffer for checkerboard rendering",
        "double-rate FP16 with register packing (VOP3P packed math)",
        "delta color compression (DCC)",
        "primitive discard accelerator",
        "SDWA (sub-dword addressing)",
    ],
    # Per-value-group provenance (class) and evidence (source text),
    # UPGRADE-INTEL.md section 1.1 item 1. Classes: documented (in the
    # published record), measured, inferred, modelled. Every group
    # here is documented; a documented group with no evidence entry
    # fails validate_profile() at load.
    "provenance": {
        "identity": "documented",
        "silicon": "documented",
        "compute": "documented",
        "clocks": "documented",
        "throughput": "documented",
        "memory": "documented",
        "features": "documented",
    },
    "evidence": {
        "identity": "Digital Foundry, 'Revealed: Sony's plan for "
                    "PlayStation 4K -- codename Neo' (Apr 2016, from "
                    "Sony developer documentation); TechPowerUp GPU "
                    "database entry for the PlayStation 4 Pro GPU "
                    "(CXD90044GB).",
        "silicon": "TechPowerUp GPU database entry for the "
                   "PlayStation 4 Pro GPU (16 nm TSMC, 322 mm2, "
                   "5.7B transistors).",
        "compute": "Digital Foundry/Cerny Neo briefing (36 CUs in two "
                   "mirrored 18-CU wings, 2,304 stream processors); "
                   "Neo research report sections 4.4-4.5 (the 40-CU "
                   "claim flagged UNVERIFIED and excluded).",
        "clocks": "Digital Foundry/Cerny Neo briefing (911 MHz Pro "
                  "mode, 800 MHz base-compat with one wing powered "
                  "down).",
        "throughput": "Digital Foundry/Cerny Neo briefing (4.20 TFLOPS "
                      "FP32, 8.40 TFLOPS double-rate FP16); consistent "
                      "with 2,304 SPs at 911 MHz by construction.",
        "memory": "Digital Foundry/Cerny Neo briefing and TechPowerUp "
                  "(8 GB GDDR5, 256-bit bus, 217.6 GB/s).",
        "features": "Digital Foundry/Cerny Neo briefing (butterfly, ID "
                    "buffer, double-rate FP16, DCC, primitive discard, "
                    "SDWA).",
    },
    # ABSENT entries (UPGRADE-INTEL.md section 1.1 item 2): facts the
    # published record does not carry for Neo. Named as absent, never
    # filled with a plausible number.
    "absent": [
        {"name": "per_instruction_latencies",
         "reason": "no published per-instruction latency table for Neo "
                   "exists; timing.py's cycle costs are MODELLED and "
                   "labelled as such, not latencies"},
        {"name": "l2_latency",
         "reason": "no published Neo L2 cache latency figure in the "
                   "sourced record"},
        {"name": "id_buffer_timing",
         "reason": "the ID buffer's existence is documented (checkerboard "
                   "rendering) but no timing figures for it are published"},
    ],
}

# The two operating modes the butterfly layout creates. In base-compat
# mode the machine presents as a base PS4 GPU: 18 CUs at 800 MHz.
MODES = {
    "pro": {"cus": 36, "clock_mhz": 911},
    "base_compat": {"cus": 18, "clock_mhz": 800},
}


def validate_profile(profile=None):
    """Load validation (UPGRADE-INTEL.md section 1.1 item 1): every
    value group must carry a provenance class, every documented group
    must carry an evidence entry, every grouped key must exist, and
    the ABSENT list must be present with reasons. Raises ValueError
    on any failure; returns True when the profile is whole."""
    profile = NEO if profile is None else profile
    provenance = profile.get("provenance")
    evidence = profile.get("evidence")
    if not isinstance(provenance, dict) or not isinstance(evidence, dict):
        raise ValueError("profile lacks provenance/evidence maps")
    for group, keys in VALUE_GROUPS.items():
        cls = provenance.get(group)
        if cls is None:
            raise ValueError(f"profile group {group!r} has no provenance class")
        if cls != "unknown" and not evidence.get(group):
            raise ValueError(
                f"profile group {group!r} (provenance {cls!r}) lacks evidence")
        for key in keys:
            if key not in profile:
                raise ValueError(f"profile group {group!r} key {key!r} missing")
    absent = profile.get("absent")
    if not isinstance(absent, list) or not absent:
        raise ValueError("profile ABSENT list missing or empty")
    for entry in absent:
        if not entry.get("name") or not entry.get("reason"):
            raise ValueError(f"ABSENT entry lacks name/reason: {entry!r}")
    return True


validate_profile()

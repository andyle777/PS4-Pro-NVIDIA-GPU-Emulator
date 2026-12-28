"""The Neo device profile: the PS4 Pro GPU (CXD90044GB) as data.

Values are the documented public record (Sony/AMD via the Digital Foundry
technical coverage of Mark Cerny's Neo presentation, and the TechPowerUp
GPU database entry for the PlayStation 4 Pro GPU). Anything not in that
record is marked MODELLED where it appears (see timing.py).

Deliberately EXCLUDED: the claim of 40 physical CUs with 4 disabled for
yield, which circulates in AI-generated summaries of this GPU. Sony's
documented design is 36 CUs in two mirrored 18-CU wings; the 40-physical
figure is not in Sony's or AMD's published layout and is not carried here.
"""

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
}

# The two operating modes the butterfly layout creates. In base-compat
# mode the machine presents as a base PS4 GPU: 18 CUs at 800 MHz.
MODES = {
    "pro": {"cus": 36, "clock_mhz": 911},
    "base_compat": {"cus": 18, "clock_mhz": 800},
}

# PS4 Pro "Neo" GPU Emulator

A reference emulator for the PlayStation 4 Pro GPU — the semi-custom AMD
**Neo** chip (CXD90044GB, GCN 4) — built as **Cell-DNA's 8th PPE**: the
PS4 generation sits in the Cell-DNA stack as a flat sibling SPE-class
element under the Aurora dispatcher, never nested inside another
generation. Andy created this repository on 28 Dec 2026 as that element's
home and gave it to Samus to build, keep, upgrade and refine.

**Status: v0.1.0** — a working core, honestly fenced. What runs today:

- `neo/profile.py` — the Neo device profile as data: 36 CUs in two
  mirrored 18-CU wings (the butterfly), 2,304 stream processors, 911 MHz
  Pro mode / 800 MHz base-compat with one wing powered down, 4.20 TFLOPS
  FP32 / 8.40 TFLOPS FP16 (double-rate, Rapid Packed Math), 8 GB GDDR5
  at 217.6 GB/s. (The "40 physical CUs" figure in some AI summaries is
  **not** in Sony's documented design and is deliberately not carried.)
- `neo/pm4.py` — a PM4 command-stream decoder: type 0/2/3 packet
  framing and the CIK-lineage IT opcode table.
- `neo/gcn.py` — a GCN wavefront shader core: 64 lanes, per-lane VGPRs,
  shared SGPRs, EXEC masking, inline and literal constants; decodes and
  executes a starter set (SOPP/SOP1/SOP2 scalar ops, VOP1/VOP2 vector
  integer and float ops).
- `neo/machine.py` — the command processor driving the core:
  SET_SH_REG → DISPATCH_DIRECT runs a registered program end to end;
  WRITE_DATA lands in observable guest memory.
- `neo/timing.py` — a timing annex in the Greek-Pantheon-Sim Slice-1
  pattern: documented clocks, **modelled** (not measured) cycle costs,
  labelled as such everywhere they surface.

Run the suite: `python3 run_tests.py` — 18/18 at v0.1.0.

## What is provisional, and what is not built

- The PM4 IT opcode numbers and the GCN opcode numbers are the
  CIK/GCN3-lineage public values, fenced **PROVISIONAL** in DESIGN.md:
  each is being re-verified against the AMD ISA manuals and PS4-specific
  sources in the research pass before v0.2. The framing, operand
  decoding and execution machinery do not depend on any single number.
- Not built yet (roadmap in DESIGN.md): memory instructions
  (FLAT/MUBUF), branches/divergence, VOP3P packed FP16, the graphics
  pipeline, per-wavefront thread identity, multi-workgroup dispatch.

## Credits and inspirations

Built from principles and public documentation, no code copied:
the AMD GCN ISA manuals; the public radeon/amdgpu PM4 headers;
PS4DevWiki's community documentation; **shadPS4** (the PS4 emulator
whose GCN→SPIR-V shader recompiler is the architecture-level reference
for where this core's graphics stages should go); **fail0verflow** and
the PS4 Linux graphics work; and the Digital Foundry record of Mark
Cerny's Neo presentation for the device profile. The timing-annex shape
comes from the Greek-Pantheon-Sim fusion programme (GPGPU-Sim donor
pattern), Andy's other GPU-emulation project.

Design: Andy. Build: Samus Aran.

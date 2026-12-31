# PS4 Pro NVIDIA GPU Emulator

A standalone reference emulator for the PlayStation 4 Pro GPU — the
semi-custom AMD **Neo** chip (CXD90044GB, GCN 4) — written in Python:
a PM4 command processor, a GCN wavefront shader core, the documented
device profile as data, and a modelled timing annex. Built for study:
every value in the tree is either traced to a public source or labelled
as modelled or provisional, in the open.

**Status: v0.4.0** — a working core, honestly fenced. (Ruled 31 Dec 2026, Stage A / V1 — one version, one story: this status line said v0.2.2, the shader-memory commit called itself "v0.4", and the estate record said "v0.3 complete + shader-memory", all for the same code. The v0.3 items landed, then the shader-memory work its own commit labelled v0.4 — the current state is ruled **v0.4.0**, and the older labels stand in the dated entries below as the audit trail, not edited away.) The `c3353dbd` release records 23/23 tests, including final wavefront-state observability and inline-float regression coverage. It is a Python reference model, not a complete console emulator or a cycle-accurate physical GPU.

**28 Dec 2026 maintenance:** Leia's P2 fix landed on top of `c3353dbd` (live head `a529f16c`); the suite stands at 26/26. The emulator remains standalone, and the SH_COMPUTE_* offsets remain provisional.

**29 Dec 2026 (v0.3 items 12–13):** the suite was run for the first time under the lifted execution-risk gate — baseline 26/26, re-established by execution. Item 12 landed: a synchronisation simplification log (WaitRegMem satisfied immediately, AcquireMem/ReleaseMem no-ops, `s_waitcnt` a logged no-op — SOPP opcode 12, verified against the ISA manuals/LLVM) plus the PR #35 parser audit on the PM4 walker (header counts validated against the remaining stream before slicing; fixed-shape packet bodies validated before indexing). Item 13 landed: the timing-annex switch (`Machine(timing_annex=…)` / `NEO_TIMING_ANNEX`, default off) with per-class costs at the existing modelled values and a tested off-state equivalence, plus FP32 last-bit chain vectors. Suite: 42/42.

**29 Dec 2026 (v0.3 item 11):** the GCN disassembler landed ahead of any new opcode families — `decode_instruction` / `disassemble` / `assemble` in `neo/gcn.py` cover exactly the executor's formats and tables (SOPP/SOP1/SOP2/VOP1/VOP2, inline and literal constants), and the round-trip test (decode → print → re-encode → byte-equal, over a corpus using every supported instruction and operand form) is the decoder's acceptance test. VOP3P stays quarantined: no decoder for it exists here, disassembler or otherwise. Suite: 48/48.

**29 Dec 2026 (v0.3 items 8–9):** the register file is now one flat image (`Machine.reg_image`) with the hardware block bases — Config 0x2000, SH 0x2C00, Context 0xA000 — and the compute stage block expressed in it (Set*Reg writes land at block base + offset, type-0 packets write at their flat base; the uconfig block keeps its own dict, as its base is not in the sourced record). The PGM registers now carry `address >> 8` semantics in dispatch, as the hardware holds them. PGM_RSRC1's VGPR/SGPR counts, when written, size the launch's register files (full 128/256 files when unwritten), and PGM_RSRC2's USER_SGPR field gates user-data loading: exactly that many of the 16 user-data registers load into SGPRs 0–15 at dispatch (all 16 when RSRC2 is unwritten; LDS_SIZE is carried in the dispatch record, not yet allocated). The existing dispatch tests were re-based onto the `>> 8` PGM semantics. Suite: 58/58.

**29 Dec 2026 (v0.3 item 10):** the `Shdr` container loader landed (`neo/shdr.py`) — programs now arrive the way the hardware receives them. It parses the file header (magic 0x72646853), the common data (shader size, input-usage-slot count, embedded constant-buffer and scratch sizes), the compute stage register block and the input-usage slots, with every length field validated against the buffer end before it drives an offset or a slice (the item-12 parser-audit rule, applied to the loader as promised). `stage_shdr` registers the code in a machine and stages the register block into the flat image, PGM rewritten for the load address. Acceptance: a hand-built PM4 stream (SetShReg → DispatchDirect → EventWriteEop) runs the staged kernel, the EOP event fires, and the wavefront results and guest memory match the bare-kernel run (at the time this core had no shader memory instructions, so the memory match was the machine's WriteData guest memory — closed at full width by the shader-memory landing below). Suite: 64/64.

**29 Dec 2026 (shader memory — FLAT/GLOBAL):** the core has a memory path. The FLAT format — one 64-bit encoding, the SEG field selecting flat vs global addressing, field layout from the research report's ISA record (§3.3) — executes per-lane loads and stores against the machine's guest memory: FLAT UBYTE/SBYTE/USHORT/SSHORT/DWORD×1–4 with 64-bit VGPR-pair addresses and a 12-bit unsigned offset; GLOBAL with an SGPR-pair base plus a per-lane signed VGPR offset and 13-bit signed offset (or the pair form with SADDR off). EXEC-masked lanes do not access memory; unwritten and bad addresses read as zero and suppress writes. The machine hands its WriteData dict to the core at dispatch, so shader traffic and command-processor traffic share one address space, and the item-10 acceptance now runs at full width: a staged `Shdr` memory kernel's guest memory matches the bare run exactly, as does a PM4-dispatched one. The disassembler/assembler cover the format under the same round-trip rule. Not built, named rather than silent: MUBUF/MTBUF buffer instructions (the V# descriptor bit layout is not in this tree's sourced record, so no decoder is built on a guess), the FLAT atomic set, and the scratch and LDS segments, which refuse rather than approximate an aperture this machine does not model. The FLAT opcode numbers join the provisional register in DESIGN.md; the field layout is the documented part. Suite: 79/79.

**30 Dec 2026 (maintenance):** full health pass at Andy's order — the whole tree re-fetched from the remote head (`510521fe`) and re-verified: suite re-run by execution, 79/79; every Python file compiles and the package imports clean; IrohRedux scan over all 23 Python files returned no genuine findings (the package modules it cannot execute standalone, and its dunder-mangling artefact on `neo/pm4.py`, are scanner limits, hand-verified against the passing suite). One defect found and fixed in this pass: the "What runs today" list below omitted `neo/shdr.py`, landed in v0.3 item 10 — the bullet is added. No code changed.

What runs today:

- `neo/profile.py` — the Neo device profile: 36 CUs in two mirrored
  18-CU wings (the butterfly), 2,304 stream processors, 911 MHz Pro
  mode / 800 MHz base-compat with one wing powered down, 4.20 TFLOPS
  FP32 / 8.40 TFLOPS FP16 (double-rate, Rapid Packed Math), 8 GB GDDR5
  at 217.6 GB/s. (The "40 physical CUs" figure in some AI summaries is
  **not** in Sony's documented design and is deliberately not carried.)
- `neo/pm4.py` — a PM4 command-stream decoder: type 0/2/3 packet
  framing and the **PS4** IT opcode table (shadPS4's `PM4ItOpcode`,
  cross-checked against AMD's KFD header — see DESIGN.md).
- `neo/gcn.py` — a GCN wavefront shader core: 64 lanes, per-lane VGPRs,
  shared SGPRs, EXEC masking, inline and literal constants; decodes and
  executes a starter set (SOPP/SOP1/SOP2 scalar ops, VOP1/VOP2 vector
  integer and float ops) plus FLAT/GLOBAL shader memory load-store.
- `neo/machine.py` — the command processor driving the core:
  SET_SH_REG → DISPATCH_DIRECT runs a registered program end to end;
  WRITE_DATA lands in observable guest memory, and the core's
  FLAT/GLOBAL traffic shares that same memory dict.
- `neo/shdr.py` — the `Shdr` container loader (v0.3 item 10 above):
  parses the shader container the way the hardware receives it —
  header, common data, compute stage register block, input-usage
  slots — with every length field validated against the buffer
  before it drives an offset or a slice, then stages the register
  block into the machine's flat image and registers the code for
  dispatch.
- `neo/timing.py` — a timing annex: documented clocks, **modelled**
  (not measured) cycle costs, labelled as such everywhere they surface.

**31 Dec 2026 (Stage A — honesty and verification, v0.4.0):** the GCN opcode-number verification pass (V2) landed and caught real errors, recorded in DESIGN.md's Resolved register: SOP1 `s_mov_b32` 3 → 0, VOP2 `v_add_f32`/`v_sub_f32`/`v_mul_f32` 3/4/7 → 1/2/5, the FLAT gfx8 renumbering (loads 8–15 → 16–23, dword stores at 28–31), and the SOP2 and VOP2 field layouts, which had been assembled and decoded in a shifted, self-consistent layout — the same failure shape as the v0.2.1 PM4 header. One existing test changed with the table (its raw "unknown opcode" 30 is `flat_store_dwordx3` under gfx8). The profile (V3) now carries per-value-group provenance + evidence with a load test that fails when a documented group lacks evidence, an explicit ABSENT list, and `LANES` derived from the profile as the single source. A manufactured verification corpus (V4) — hand-built PM4 streams and shader binaries with hand-computed expected results — is established in `corpus/` + `tests/corpus_cases.py`. Suite: 94/94.

Run the suite: `python3 run_tests.py`.

## What is provisional, and what is not built

- The GCN opcode numbers are **RESOLVED** (Stage A / V2, 31 Dec
  2026): verified line by line against the gfx8 (GCN 1.2) record —
  the CLRX GCN ISA opcode tables, cross-checked against LLVM's
  AMDGPU tables and Mesa's aco gfx8 column — and moved to the
  Resolved register in DESIGN.md with sources. The pass fixed real
  errors (see the 31 Dec entry above). (The PM4 table graduated in
  v0.2.0: it is the PS4 table now, not the generic CIK one — it caught
  one wrong number, DRAW_INDEX_2.)
- VOP3P packed FP16 (Neo's signature double-rate math) is a research
  item, not an assumption: the encoding appears nowhere in the GCN3
  manual, so its Neo bit-identity stays UNVERIFIED and any decoder for
  it will be quarantined as a hypothesis until evidence lands.
- Not built yet (roadmap in DESIGN.md): MUBUF/MTBUF buffer
  instructions (the V# resource-descriptor bit layout is not in the
  sourced record), FLAT/GLOBAL atomics and the scratch/LDS segments
  (refused — no aperture or LDS is modelled), branches/divergence,
  VOP3P, the graphics pipeline, per-wavefront thread identity,
  multi-workgroup dispatch. FLAT/GLOBAL load-store IS built (see the
  29 Dec shader-memory note above); its opcode numbers are resolved
  in the same register as the starter tables (Stage A / V2).

## Credits and inspirations

Built from principles and public documentation, no code copied:
the AMD GCN ISA manuals; AMD's public PM4/KFD headers; **shadPS4**
(its PM4 headers are the authority for the packet table here, and its
GCN→SPIR-V shader recompiler is the architecture-level reference for
where this core's graphics stages should go — GPL-2.0-or-later, studied
as principles, not source); PS4DevWiki's community documentation;
**fail0verflow** and the PS4 Linux graphics work; and the Digital
Foundry record of Mark Cerny's Neo presentation for the device profile.
The timing-annex shape — parameters carried as profile data, charged by
an opt-in model, never dressed as measurements — follows the
GPGPU-Sim donor pattern.

Design: Andy. Build: Samus Aran.

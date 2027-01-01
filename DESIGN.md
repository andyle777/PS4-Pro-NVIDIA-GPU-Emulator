# Design — PS4 Pro Neo GPU Emulator

A standalone project (Andy's ruling, 28 Dec 2026): this emulator stands
on its own as the reference implementation of the Neo GPU. Its working
doctrine: the primary layer is the real thing studied directly (public
ISA documentation, the documented device record), and emulation fills
the gaps the record leaves — gaps are marked, never papered over.

## Architecture (v0.1)

    PM4 stream ──► command processor (neo/machine.py)
                     │  SET_SH_REG: program ptr, dims, user data
                     │  WRITE_DATA -> guest memory
                     ▼  DISPATCH_DIRECT
                   shader core (neo/gcn.py): 64-lane wavefront,
                   SGPR/VGPR, EXEC mask, SOPP/SOP1/SOP2/SOPC + VOP1/
                   VOP2/VOPC/VOP3A, SMEM + FLAT/GLOBAL memory
                   load-store into guest memory, branches and
                   divergence, SDWA (Stage B, 1 Jan 2027)
                     │
                     ▼
                   timing annex (neo/timing.py): cycle account from
                   the profile's documented clocks + modelled costs

The shape deliberately mirrors Greek-Pantheon-Sim's: a functional core
that answers *what a program computes*, a device profile carried as
data, and timing as an opt-in annex of parameters — never timing claims
dressed as measurements.

## Provisional register (the honest fence)

- PM4 IT opcode numbers: **verified for PS4 in v0.2.0** — the table is
  shadPS4's `PM4ItOpcode` (read directly from its headers), cross-checked
  against AMD's KFD header; every common value agrees. The verification
  caught one error in the v0.1 CIK table: DRAW_INDEX_2 is 0x27 on PS4,
  not 0x36. Type-0 packets follow the PS4 definition (base = bits
  [15:0], count = bits [29:16]).
- PM4 type-3 header layout: **corrected in v0.2.1.** v0.1/v0.2.0 decoded
  the desktop layout (opcode [27:22], count [15:0]); the PS4 layout is
  predicate bit 0, shader_type bit 1, opcode [15:8], count [29:16]
  (shadPS4's header definition; the kernel's vid.h macros agree). The
  old suite could not catch it — it assembled headers with the same
  wrong layout it decoded with. The suite now pins the layout with a
  hand-built raw header. Recorded as an audit trail, not edited away:
  a self-consistent test suite is not verification.
- GCN opcode numbers: **RESOLVED 31 Dec 2026** — moved to the
  Resolved register below (Stage A / V2). The provisional entry that
  stood here (SOP1 s_mov_b32=3, SOP2 s_add_u32=0/s_sub_u32=1, SOPP
  s_nop=0/s_endpgm=1, VOP1 v_mov_b32=1, VOP2 v_add_f32=3,
  v_sub_f32=4, v_mul_f32=7, v_add_i32=25, v_sub_i32=26; FLAT
  flat_load_ubyte=8 … flat_load_dwordx4=15, flat_store_byte=24 …
  flat_store_dwordx4=29 — "GCN3-lineage values from memory") is
  superseded by the Resolved entry; it is quoted there in full so
  the corrections stay on the record.
- Timing cycle costs: MODELLED (scalar 1, vector 4), stated as such in
  code, docs and output field names (`cycles_modelled`).

## Resolved register (landed verifications, with sources)

- PM4 IT opcode numbers and header layouts: verified for PS4 in
  v0.2.0 / corrected in v0.2.1 (entries above).
- **GCN opcode numbers — resolved 31 Dec 2026 (Stage A / V2).**
  Verified line by line against the gfx8 (GCN 1.2 / Volcanic Islands,
  Neo's generation) record: the CLRX GCN ISA opcode tables (GCN 1.2
  columns for SOP1/SOP2/SOPP/VOP1/VOP2/FLAT), cross-checked against
  LLVM's AMDGPU tables (the `vop2<SI, VI>` pairs) and Mesa's
  `aco_opcodes.py` gfx8 column/overrides. The provisional entry it
  replaces carried the GCN 1.0/1.1 numbers "from memory"; gfx8
  renumbered SOP1, VOP2 and FLAT, and the pass caught real errors —
  recorded here, not edited away:
  - **FIXED** SOP1 s_mov_b32: 3 → **0** (gfx8 op 3 is s_cmov_b64).
  - **FIXED** VOP2 v_add_f32 3 → **1**, v_sub_f32 4 → **2**,
    v_mul_f32 7 → **5**. Numbers 25 / 26 confirmed (gfx8 names them
    v_add_u32 / v_sub_u32; this tree keeps its v_add_i32 / v_sub_i32
    mnemonics, and the VCC carry-out is not modelled).
  - **FIXED** the SOP2 and VOP2 field layouts: the v0.1 layouts were
    shifted (SOP2 OP at [7:0], VOP2 OP at [14:9]) and self-consistent
    — assembler and decoder agreed, so the suite could not catch it,
    the v0.2.1 PM4-header failure shape. Correct gfx8 layouts: SOP2
    OP [29:23], SDST [22:16], SSRC1 [15:8], SSRC0 [7:0]; VOP2 OP
    [30:25], VDST [24:17], VSRC1 [16:9], SRC0 [8:0]. The suite now
    pins both layouts with raw hand-built worked-example vectors
    (`tests/test_opcode_verification.py`, UPGRADE-INTEL item 13).
  - **FIXED** FLAT loads 8–15 → **16–23** (gfx8 renumbering; the
    dwordx3/dwordx4 order is 22/23) and stores: flat_store_short
    25 → **26**, flat_store_dword 26 → **28**, dwordx2 27 → **29**,
    dwordx3 28 → **30**, dwordx4 29 → **31**. flat_store_byte = 24
    confirmed unchanged. One existing test changed with the table:
    its raw "unknown opcode" 30 is flat_store_dwordx3 under gfx8;
    it now uses 64 (flat_atomic_swap, not built).
  - **Confirmed unchanged:** SOPP s_nop=0, s_endpgm=1, s_waitcnt=12;
    SOP2 s_add_u32=0, s_sub_u32=1; VOP1 v_mov_b32=1.
  - Nothing in the starter set or FLAT tables remains provisional:
    26 entries, 9 confirmed, 17 fixed, 0 unverified.
- **Stage B opcode tables — resolved 1 Jan 2027.** The families
  Stage B added (SOPP branches 2/4–9, SOPC 0–11, SOP1 s_mov_b64=1
  and the saveexec family 32–39, VOPC ranges, SMEM loads 0–4 /
  stores 16–18, VOP3A 257/258/261 + 449/459/464/467/470, the SDWA
  field layout) were taken from the same gfx8 record as the V2
  pass: the CLRX GCN ISA opcode tables (GCN 1.2 columns for SOPP,
  SOP1, SOPC, VOPC, SMEM, VOP3), cross-checked against LLVM's
  AMDGPU tables (the sopp_vi disassembly vectors agree byte for
  byte with the branch encodings used here). Each family is pinned
  by a raw hand-built worked-example vector in its test file
  (UPGRADE-INTEL item 13). Two findings recorded, not edited away:
  - **SMEM opcode field position — the estate research report is
    corrected.** Its section 3.3 places the gfx8 SMEM OP field at
    [21:18]; the CLRX GCN 1.2 SMEM table and LLVM's VI SMEM
    encoding both place an 8-bit OP at [25:18]. This tree decodes
    the full 8-bit field at [25:18] and requires an exact table
    match. For every opcode implemented (all < 32, with bits
    [25:22] as encoded by this tree's assembler = the low bits of
    the 8-bit field) an encoding assembled under one reading with
    the other reading's spare bits zero is the same dword; an
    encoding that sets bits [25:22] outside the implemented table
    is refused as an unsupported op, never aliased onto a load.
  - **The gfx8 saveexec renumbering is real:** s_and_saveexec_b64
    is SOP1 32 on gfx8 (36 on GCN 1.0/1.1); the whole family sits
    at 32–39 in the GCN 1.2 column. A decoder built from the older
    column would execute s_setpc/s_swappc-shaped encodings as
    saveexec — the tables here pin the gfx8 numbers.

## Roadmap

1. **v0.2 — verification pass.** Research report lands; every
   provisional number confirmed or corrected against the ISA manual
   and PS4-specific sources; corrections land as their own commit with
   the report cited. **LANDED in full 31 Dec 2026** (PM4 half in
   v0.2.0/v0.2.1; the GCN half as Stage A / V2 — see the Resolved
   register above).
2. **v0.3 — memory.** FLAT/global load-store (the wavefront gains a
   memory path; WRITE_DATA's flat dict becomes a real address space),
   buffer resources via user-data SGPRs. **FLAT/global load-store
   LANDED 29 Dec 2026** (suite 79/79): the flat dict is the shared
   address space for WriteData and shader traffic alike. Still open
   in this item: buffer resources (MUBUF) — the V# descriptor bit
   layout (base/stride/num_records field positions) is not in the
   sourced record, so no decoder is built until it is; FLAT atomics;
   the scratch and LDS segments (refused, no aperture modelled).
3. **v0.4 — control flow.** Branches (s_branch, s_cbranch_*), EXEC
   save/restore, divergence; per-wavefront thread identity (thread IDs
   in VGPRs at dispatch), multi-wavefront workgroups. **NOT landed**
   (recorded plainly 31 Dec 2026): the tree's ruled version v0.4.0
   comes from the shader-memory commit's own "v0.4" label, not from
   this item — no branch or divergence code exists in the tree, and
   this item stays open. **LANDED 1 Jan 2027 (Stage B / V6)** — the
   record above stands as the audit trail: SOPP branches and
   s_cbranch_* (scc/vcc/exec forms), SOPC scalar compares writing
   SCC, the SOP1 s_*_saveexec_b64 family and s_mov_b64, the
   v_cmp → s_and_saveexec → restore → s_andn2_saveexec → restore
   divergence idiom (acceptance: tests/test_control_flow.py), thread
   identity in VGPRs 0/1/2 and workgroup IDs in the SGPRs after the
   user data at dispatch, and multi-workgroup / multi-wavefront
   dispatch (acceptance: tests/test_dispatch_identity.py). Its
   prerequisites landed with it as Stage B / V5: VOPC vector
   compares writing VCC (plus the CMPX forms writing EXEC) and SMEM
   scalar memory loads/stores (the plain s_load_*/s_store_* forms;
   S_BUFFER_* refused — the V# descriptor fence). Stage B / V7
   (VOP3A FP32 three-operand forms with ABS/NEG/OMOD/CLAMP, the
   FMA-rounds-once vs MAD-rounds-twice distinction pinned by a
   last-bit vector) is core growth in the same landing, not a
   roadmap item of its own.
4. **v0.5 — Neo's signature features.** VOP3P packed FP16 (the
   double-rate math that defines the chip), SDWA; base-compat mode as a
   first-class machine configuration (18 CUs, 800 MHz). **PARTIALLY
   landed 1 Jan 2027 (Stage B / V8): SDWA only** (gfx8 layout, on
   VOP1/VOP2; the gfx9 SDWAB/VOPC form refused). VOP3P remains
   quarantined and absent — the VOP3A decoder now actively refuses
   its 11010011 prefix — and base-compat mode is not built. This
   item therefore stays open, and the tree's version is ruled
   **v0.4.1**, not v0.5.0: item 3 landed in full, item 4 in part
   only (see the README status line, 1 Jan 2027).
5. **Later — graphics.** Vertex/geometry stages, the ID buffer's
   checkerboard contract, export/ROP path — the stages where shadPS4's
   recompiler is the architecture-level reference (principles only).
6. **Hardening.** Per-TU verification corpus: hand-built PM4 streams and
   shader binaries with known-correct results, so every future opcode
   or format correction lands against a failing test first.
   **ESTABLISHED 31 Dec 2026 (Stage A / V4):** `corpus/` +
   `tests/corpus_cases.py` — initial cases cover SOPP/SOP1/SOP2,
   VOP1/VOP2, EXEC masking, FLAT, GLOBAL and a PM4 dispatch end to
   end; it grows one case per new family from here. **Grown
   1 Jan 2027 (Stage B):** one case per Stage B family (VOPC/CMPX,
   SMEM, scalar loop/branch, saveexec, VOP3A FMA, SDWA) — 13 cases.

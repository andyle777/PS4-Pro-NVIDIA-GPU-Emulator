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
                   SGPR/VGPR, EXEC mask, SOPP/SOP1/SOP2 + VOP1/VOP2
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
- GCN opcode numbers (SOP1 s_mov_b32=3, SOP2 s_add_u32=0/s_sub_u32=1,
  SOPP s_nop=0/s_endpgm=1, VOP1 v_mov_b32=1, VOP2 v_add_f32=3,
  v_sub_f32=4, v_mul_f32=7, v_add_i32=25, v_sub_i32=26): GCN3-lineage
  values from memory of the ISA manuals, **to be re-verified line by
  line** against the GCN4 ISA manual in the research pass. The format
  layouts (field positions) are the stable, documented part.
- Timing cycle costs: MODELLED (scalar 1, vector 4), stated as such in
  code, docs and output field names (`cycles_modelled`).

## Roadmap

1. **v0.2 — verification pass.** Research report lands; every
   provisional number confirmed or corrected against the ISA manual
   and PS4-specific sources; corrections land as their own commit with
   the report cited.
2. **v0.3 — memory.** FLAT/global load-store (the wavefront gains a
   memory path; WRITE_DATA's flat dict becomes a real address space),
   buffer resources via user-data SGPRs.
3. **v0.4 — control flow.** Branches (s_branch, s_cbranch_*), EXEC
   save/restore, divergence; per-wavefront thread identity (thread IDs
   in VGPRs at dispatch), multi-wavefront workgroups.
4. **v0.5 — Neo's signature features.** VOP3P packed FP16 (the
   double-rate math that defines the chip), SDWA; base-compat mode as a
   first-class machine configuration (18 CUs, 800 MHz).
5. **Later — graphics.** Vertex/geometry stages, the ID buffer's
   checkerboard contract, export/ROP path — the stages where shadPS4's
   recompiler is the architecture-level reference (principles only).
6. **Hardening.** Per-TU verification corpus: hand-built PM4 streams and
   shader binaries with known-correct results, so every future opcode
   or format correction lands against a failing test first.

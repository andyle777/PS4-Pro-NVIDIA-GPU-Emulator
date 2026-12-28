# Design — PS4 Pro Neo GPU Emulator (Cell-DNA slot 8)

## Place in the stack

Cell-DNA is FLAT, NOT NESTED: each console generation is a sibling
element under the one Aurora PPE dispatcher. The PS2 is present as the
EmotionEngineSPE (slot 5); the PS4 generation is this emulator (slot 8,
PPE-class), ruling by Andy, 28 Dec 2026. The two-layer doctrine applies
here too: the primary layer is the real thing studied directly (public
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

- PM4 IT opcode numbers: CIK PACKET3 table from the public radeon/
  amdgpu headers. Liverpool descends from this command-processor
  lineage; PS4-specific confirmation is a research-pass item.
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
6. **Cell-DNA integration.** The slot-8 bridge: Aurora dispatches a
   "run this shader stream" task to this element and receives stats +
   results, in the estate's marked/fallback-aware style.

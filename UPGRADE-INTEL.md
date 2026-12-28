# Upgrade Intel — PS4 Pro Neo GPU Emulator (standalone)

Compiled 28 Dec 2026 for the v0.2/v0.3 passes. Read-only intel: nothing
in the emulator tree was changed by this document.

**Sources mined**

- **NVIDIA Dev AI Toolkit** (`~/workspace/nvidia-dev-ai-toolkit/`):
  the skill router over `skill_index.json` (641 entries) was queried
  for timing models, device-reporting fidelity, no-GPU correctness
  checking, decoder testing and documentation patterns. Ranked hits
  that carry applicable substance: `gpu-emulation-fusion` (rank 1 on
  the timing and no-GPU queries), `compute-sanitizer-diagnose-cuda-bugs`,
  `doca-devemu`, `aisim-gpu-selection-and-sizing`,
  `aisim-deployment-search` — the same four skills the GPU skill
  upgrade programme (28 Dec) ADAPT-ed with fusion deltas, verified in
  `~/workspace/gpu-skill-upgrade-2026-12-28/REPORT.md` §3.
- **gpu-emulation-fusion skill**
  (`~/workspace/custom-skills/gpu-emulation-fusion/SKILL.md`) — cited
  below as **[FUSION §…]**.
- **Neo research report**
  (`~/workspace/goals/cell-dna-architecture/ps4-neo-research/REPORT.md`)
  — cited below as **[NEO §…]**, with its own source tags ([S1] gfx9
  ISA manual, [S2] gfx8 ISA manual, [S3] shadPS4 headers read directly,
  [S4] AMD KFD header, [S5] kernel vid.h, [S6] OpenGNM, [S7] Digital
  Foundry/Cerny, [S8] fail0verflow, [S10] shadPS4 docs).
- The toolkit's **blueprint pattern library**
  (`~/workspace/nvidia-dev-ai-toolkit/patterns.md`) — cited as
  **[PATTERN n]**.

---

## 1. Applicable upgrades, by theme

### 1.1 Device-profile provenance discipline

Current state: `neo/profile.py` is a flat dict with a good header
comment (documented record cited, the 40-CU claim excluded) but no
per-value provenance — a reader cannot tell which value came from
which source, and nothing machine-checks it.

1. **Per-value-group provenance with an evidence entry, merged
   atomically.** The timing-annex pattern's rule 1: every value group
   cites its donor file/section, and the profile's evidence text
   states plainly whose published values they are — "not card
   measurements, not vendor documents" where that is the truth
   [FUSION §"The timing-annex pattern", step 1]. PantheonSim's profile
   loader enforces this (a non-`unknown` provenance class with no
   evidence entry fails the load), and its merge rule — section +
   provenance keys + evidence entry land together or not at all, with
   a negative test (evidence stripped → load fails) — applies verbatim
   to any Neo profile restructure [FUSION, same section, step 6].
   **Apply:** give `NEO` a `provenance` map (value group → class:
   documented / measured / inferred / modelled) plus an `evidence`
   map (value group → source text: Digital Foundry/Cerny briefing
   [S7], TechPowerUp entry, AMD manuals [S1][S2]), and a profile-load
   test that fails when a documented group lacks evidence.
2. **ABSENT entries are listed, never filled.** "A donor table has
   holes… List ABSENT entries in the extraction; never fill a hole
   with a plausible number" [FUSION, step 5]. **Apply:** the profile
   gains an explicit `absent` list — per-instruction latencies (no
   published Neo table exists), L2 latency, ID-buffer timing — each
   named as absent rather than silently missing, so a future reader
   does not mistake a gap for an oversight or a zero.
3. **The 40-CU exclusion is already the right shape — keep it as the
   worked example.** The research report independently flags the same
   claim UNVERIFIED, "contradicted in shape by Cerny's 36-CU design
   account; model 36" [NEO §4.5, §8]. The profile's exclusion note and
   the report agree; cite [NEO §4.5] in the profile comment so the
   exclusion carries its evidence, not just its assertion.

### 1.2 Timing-annex application

Current state: `neo/timing.py` already follows the pattern's spirit
(modelled costs, labelled, documented clocks). The upgrades are about
hardening it to the pattern's letter.

4. **Name the simulation level on every timing output.** "A number
   from a lower level never answers a question at a higher one…
   Parameters harvested from another simulator are *that simulator's
   published model values*… Land them labelled as modelled"
   [FUSION §"The landscape"]. The AISim ADAPT delta is the same rule
   from the other side: a "Simulation level" section naming the level
   so serving-level estimates are never read as device behaviour
   [GPU upgrade report §3, items 3–4]. **Apply:** `duration_ns` /
   dispatch records carry `level: "functional + modelled timing
   annex"` alongside `cycles_modelled`, and the README states the
   level once, plainly: functional results are bit-level claims;
   durations are modelled, not measured.
5. **Opt-in switch with a tested off-state equivalence.** The
   pattern's consumer rule: one switch, default off; when off, the
   charge expressions reduce to exactly the pre-annex behaviour, and
   "that reducibility… is *tested*, not asserted (equivalence test
   with the switch off, annex merged)" [FUSION, step 2]. **Apply:**
   when the annex is wired into dispatch (today `cycles_for` is
   unconditional), gate it behind an explicit flag/env in the house
   style, and add the equivalence test: same kernel, annex off →
   stats and results identical to v0.1; annex on → only the cycle
   account changes.
6. **Carried, not charged.** "Values the consumer cannot honestly use
   yet… ride in the annex uncharged, labelled as carried. Charging a
   number in a place it does not belong is worse than not charging
   it" [FUSION, step 3]. **Apply:** when per-class costs replace the
   current two-class model, launch latency and any memory latencies
   enter the annex as `carried` fields — present, cited, uncharged —
   until a consumer exists that can charge them honestly.
7. **Charge per instruction issued, and state the consequence.**
   "A fully predicated-off instruction still charges" is the chosen
   basis, stated in the annex docs [FUSION, step 4]. **Apply:** the
   current vector cost (4 cycles per wavefront instruction) already
   charges per issued instruction regardless of EXEC popcount — say
   so explicitly in `timing.py`, one sentence, so the basis is a
   decision on record rather than an accident of the code.
8. **Timing changes need evidence, not benchmark tuning.** mgpusim's
   house rule, generalised by the skill: "justify timing-model
   changes with hardware measurements or published evidence; avoid
   benchmark-specific tuning" [FUSION §"The landscape"]. **Apply:**
   any future change to `CYCLES` lands with its evidence cited in the
   commit and the annex, or not at all.

### 1.3 Device-reporting fidelity

The emulator has no query surface yet (no fake driver), but the
machine already *reports*: profile values, dispatch records, register
state. The fidelity rules apply to all of it.

9. **Profile is the single source of truth; every answer is a derived
   view.** "Profiles are the source of truth for properties; the fake
   driver's answers… are derived views, never independent copies that
   can drift" [FUSION §"Device-reporting fidelity"]. **Apply:**
   `machine.py` and any future reporting read Neo facts (CU count,
   clocks, wavefront size) from `neo/profile.py` / `MODES` — never
   re-state them as literals. (Today `gcn.py` hard-codes `LANES = 64`
   while the profile also carries `wavefront_lanes: 64` — one of them
   must become the derivation, or a consistency test must pin them
   equal.)
10. **Self-consistency is the standard, including the honest software
    answer.** SwiftShader's reference shape: every property agrees
    with every other, and where software differs from hardware it
    confesses (host-visible/host-coherent memory) "instead of aping
    hardware categories it does not have" [FUSION, same section].
    The doca-devemu ADAPT delta carries the same discipline from the
    PCIe side: "reported surface must be self-consistent" [GPU
    upgrade report §3, item 1]. **Apply:** (a) a profile↔machine
    consistency test (mode clocks, CU counts, memory size agree
    everywhere they surface); (b) where the emulator's model differs
    from Neo silicon — unified memory as a flat dict, synchronous
    completion — the docs and field names confess it (the current
    `cycles_modelled` naming is the right instinct; extend it, e.g.
    sync packets logged as no-ops, per [NEO §7 item 4]).
11. **Base-compat mode must report as a base PS4, everywhere.** The
    butterfly's whole point is that base mode presents 18 CUs at
    800 MHz [NEO §4.4; profile `MODES`]. Any future device-query or
    status surface derives from the active mode, so a base-compat
    run can never leak Pro numbers (36 CUs / 911 MHz) through a
    second reporting path — the drift failure rule 9 exists to
    prevent.

### 1.4 Testing and verification patterns

12. **Disassembler round-trip as the decoder's acceptance test.**
    "A disassembler that round-trips: decode → print → re-encode →
    byte-equal. This is the stage's acceptance test and the project's
    most valuable early artefact, because every later stage debugs
    through it" [NEO §6, Stage 0]. **Apply:** before any new opcode
    lands in `gcn.py`, the decoder grows a disassembler and the
    round-trip test; hand-assembled programs (the current test style)
    remain the execution acceptance tests [NEO §6, Stages 1–2].
13. **Differential / cross-check vectors for ISA semantics.** Booth's
    contribution to the fusion map: "ISA-semantics cross-checks (its
    encoders are executable statements of the same semantics a
    simulator's decoders interpret…)" — a second opinion, never
    ground truth [FUSION §"Donor map"]. **Apply:** for each new
    instruction family, add vectors worked from the manuals' own
    examples [S1][S2] (the report's §3 tables are the local source),
    and treat any disagreement between decoder, manual example and
    hand-computed expectation as a finding to resolve, not a test to
    edit.
14. **Clamp untrusted length fields — the PR #35 rule.** "A GPU
    simulator parses *untrusted* binaries… Standing audit question
    for every parser: where does a length or offset field from the
    binary drive an iterator or an index without a bounds check
    against the buffer end? Clamp it there" [FUSION
    §"Device-reporting fidelity"]. **Apply directly to `pm4.decode`:**
    the type-3/type-0 body slicing already raises on truncation
    (good), but two gaps remain — (a) `header3()` and the decoder
    accept count fields without validating them against the stream
    in any *bounded* way before slicing (a corrupt stream of
    0xFFFF-count headers walks the whole buffer packet by packet —
    acceptable, but the audit question should be answered in a
    comment/test); (b) `machine._dispatch` indexes `body[0..2]` for
    dims behind only a length-≥3 check with register fallback —
    after the §2 corrections below, DispatchDirect has a fixed
    4-dword body and should be validated exactly.
15. **Checker-mode design rules, for when correctness tooling is
    added.** Strictly opt-in, interpreter-side; first checker small
    and bounded (Oclgrind PR #122 arithmetic-exception shape);
    "False positives destroy trust faster than missed bugs" —
    validate against known-clean kernels first [FUSION §"The
    correctness layer"]. The compute-sanitizer ADAPT delta adds the
    routing: memcheck/racecheck/initcheck/synccheck are the
    on-hardware forms of the same bug classes, and "a simulator
    finding is about the simulated device until reproduced on
    hardware" [GPU upgrade report §3, item 2]. **Apply:** not a v0.2
    build item — a design fence for the roadmap: any future
    `--check` mode in this emulator follows those rules and carries
    that caveat in its output.
16. **FP32 must be rounded per-operation, and FMA contraction is a
    documented choice.** "FP32 arithmetic via Python floats is
    **not** bit-exact (Python floats are FP64); use `struct`-level
    FP32 rounding after every operation, and treat FMA contraction
    as an explicit, documented choice" [NEO §6, Stage 2]. Current
    `gcn.py` does round via `struct` helpers (`f32`/`bits_of_f32`) —
    the upgrade is the *test*: add last-bit vectors for add/mul
    chains where FP64 intermediate rounding would diverge, so the
    discipline is proven, not just coded. The honest ceiling is
    named in [NEO §7 item 1]: transcendental low bits are not fully
    specified publicly and will differ; that gap stays labelled,
    per [FUSION §"Honest gaps"] (the #729 form of the same law).
17. **Log every synchronisation simplification.** "The reference
    emulator should log every sync packet it no-ops, so the
    simplifications are auditable" [NEO §7 item 4]; `s_waitcnt` as a
    NOP is "the correct first approximation" for a synchronous
    interpreter [NEO §3.4]. **Apply:** `machine.py` currently records
    events — extend that to an explicit `simplifications` log
    (WaitRegMem satisfied immediately, AcquireMem/ReleaseMem no-op,
    s_waitcnt no-op) surfaced in the dispatch record.
18. **One slice at a time, verified the same way every time.**
    "build, existing suite, one targeted test of the new behaviour,
    one equivalence test that the default path is unchanged"
    [FUSION §"Working rules"]. The current suite (4 test files,
    hand-computed expectations) already fits; the upgrade is to make
    the equivalence test a standing requirement for every v0.2+
    change, especially the PM4 header correction in §2 below, which
    changes every packet the machine has ever decoded.
19. **Scan where the scanner can process, record where it cannot.**
    IrohRedux per-file scans with hand-verified findings; where a
    tree cannot be processed, "record that plainly with counts and
    denominators and fall back to build + tests — never present
    unscanned as scanned" [FUSION §"Working rules"]. Applies to this
    Python tree directly (the scanner partially processes Python —
    the v0.1 scan record stands as the baseline format).

### 1.5 Documentation structure

20. **Keep the provisional register — it is the pattern.** DESIGN.md's
    "Provisional register (the honest fence)" is exactly the fusion
    discipline (labelled parameters, absences listed, decisions
    recorded). Upgrades: (a) each provisional entry gains its
    *resolving source* (this intel doc §2 resolves the PM4 entries;
    the GCN entries resolve against [S1]/[S2] via [NEO §3]);
    (b) resolved entries move to a "Resolved" list with the commit
    and source cited — the register becomes the project's audit
    trail, not a permanent disclaimer.
21. **Desired-state plan/apply for standing changes** [PATTERN 1,
    NemoClaw]: profile/annex changes are declared as data diffs
    (plan) before they land (apply) — in practice: annex/profile
    edits land as their own commits with the diff visible, never
    folded into a feature commit. Pairs with **Propose → Validate →
    Revert** [PATTERN 6] for timing-parameter changes: a new cost
    table is validated against the existing suite + equivalence test
    and reverted if the baseline moves unexpectedly.
22. **Standalone presentation.** The emulator is a standalone
    project: its README/DESIGN should present the machine, the
    profile and the roadmap on their own terms (the research
    report's §6 roadmap is written exactly that way — Stages 0–6 for
    a Python reference emulator, no external architecture assumed).
    Provenance citations to [S1]–[S10] replace in-estate references
    as the docs' evidence base.
23. **Licence hygiene for study sources.** shadPS4 is
    GPL-2.0-or-later (LICENSE file is GPL v2 text; SPDX headers read
    GPL-2.0-or-later) — "shadPS4 is a *study source*, not a code
    source" [NEO §5, §8]. **Apply:** the README's credits keep the
    principles-only line, and any future THIRD_PARTY_NOTICES records
    it in those terms [FUSION §"Working rules", licence hygiene].

---

## 2. Exact PM4 corrections supported by the research report

Current code: `neo/pm4.py` uses the **desktop CIK** type-3 header
layout — opcode at bits [29:22], count at bits [15:0] — and the CIK
opcode table. The research report's PS4-authoritative definitions
([S3] shadPS4 headers read directly, cross-checked [S4][S5]) differ
in the header layout itself, one opcode value, several missing
opcodes, the register-write body shape, and the register-block
addressing. Each correction below quotes the report.

### 2.1 Type-3 header layout — the headline correction [NEO §2.1]

> "Type 3 — the 'IT' (indirect table) packets that do all real work.
> shadPS4's definition [S3]: `predicate` = bit 0; `shader_type` =
> bit 1 (0 = graphics, 1 = compute); `opcode` = bits [15:8];
> `count` = bits [29:16] (body dwords − 1); `type` = bits [31:30]
> = 3. The kernel's `vid.h` macros extract the same fields the same
> way [S5]."

**Delta vs `pm4.py`:** `decode()` extracts
`opcode = (header >> 22) & 0xFF` and `count = (header & 0xFFFF) + 1`;
`header3()` assembles `((opcode & 0xFF) << 22) | ((body_dwords - 1)
& 0xFFFF)`. Both are the desktop layout and both are wrong for PS4
streams: under the PS4 definition the opcode sits at bits [15:8]
and the count at bits [29:16], and the header additionally carries
`predicate` (bit 0) and `shader_type` (bit 1), which the current
`Packet` does not model. Every existing PM4 test was assembled with
`header3()` and decoded with the same wrong layout, so the suite
passes while being self-consistently wrong — the correction must
land with the tests re-based on hand-built PS4-layout headers (see
§1 item 18: this is precisely the change the equivalence-test rule
exists to catch).

### 2.2 Type-0 header definition [NEO §2.1, §8]

> "Type 0 — register write. shadPS4's definition: `base` =
> bits [15:0] (register address), `count` = bits [29:16] (body
> dwords − 1), `type` = bits [31:30] = 0 [S3]. *Discrepancy,
> flagged:* some older generic AMD PM4 documentation describes the
> type-0 base as 15 bits with bit 15 acting as a one-register flag.
> The PS4-side definition in shadPS4 uses the full 16-bit base. For
> this build, follow the PS4 definition [S3]…"

> §8: "**Discrepancy noted:** type-0 PM4 header base width —
> 16 bits in the PS4 definition [S3], 15 bits + flag in older
> generic AMD documentation (§2.1). Follow the PS4 definition."

**Delta vs `pm4.py`:** the decoder's count extraction
`((header >> 16) & 0x3FFF) + 1` happens to read bits [29:16]
correctly, but it stores `(header >> 8) & 0xFF` as the packet's
"opcode" — under the PS4 definition that field is the **upper byte
of the 16-bit base register address** (bits [15:8]). Correction:
type-0 packets expose `base = header & 0xFFFF`, `count =
((header >> 16) & 0x3FFF) + 1`; the docstring's hedged type-0
description ("base register in bits [27:8]…") is replaced by the
PS4 definition outright.

### 2.3 Type-1 / type-2 handling [NEO §2.1]

> "Types 1 and 2 exist in the wider PM4 family (type 2 is a no-op
> filler on desktop parts); a minimal PS4 command processor can
> treat anything that is not type 0 or type 3 as an error/skip —
> **UNVERIFIED** that no PS4 title emits type 1/2 packets in
> practice; shadPS4's own header union models only type 0 and
> type 3 [S3]."

**Delta:** current code decodes type 2 as a filler packet and
hard-errors on type 1. The report supports keeping both behaviours
only as *desktop* assumptions, explicitly unverified for PS4
streams. Correction: keep the behaviour, change the claim — the
docstring and the type-1 error message stop asserting PM4-wide
invalidity, and the UNVERIFIED status is recorded in the provisional
register.

### 2.4 Opcode table deltas [NEO §2.2]

The full PS4 table is shadPS4's `PM4ItOpcode` enum [S3],
cross-checked against AMD's KFD header [S4] — "all agree" for the
common values (§2.2 preamble). Against the current CIK table in
`pm4.py`:

- **One value changes: `IT_DRAW_INDEX_2` is 0x27, not 0x36.**
  §2.2's cross-check list names "IT_DRAW_INDEX_2 0x27" among the
  values that agree between [S3] and [S4]; the table lists
  "0x27 | DrawIndex2". The current `IT_DRAW_INDEX_2 = 0x36` is a
  desktop-CIK value and must change.
- **All other current values are confirmed:** Nop 0x10, SetBase
  0x11, ClearState 0x12, DispatchDirect 0x15, DispatchIndirect
  0x16, WriteData 0x37, MemSemaphore 0x39, WaitRegMem 0x3C,
  EventWrite 0x46, EventWriteEop 0x47, DmaData 0x50,
  SetContextReg 0x69, SetShReg 0x76, SetUconfigReg 0x79,
  DrawIndexAuto 0x2D, IndexType 0x2A (§2.2 table + cross-check
  list).
- **Missing opcodes the minimal command processor needs** (§2.2
  table; required-subset reasoning in §2.3): SetConfigReg 0x68,
  SetShRegOffset 0x77, LoadShReg 0x5F, LoadConfigReg 0x60,
  LoadContextReg 0x61, ContextControl 0x28, EventWriteEos 0x48,
  ReleaseMem 0x49, AcquireMem 0x58, CopyData 0x40, IndexBase 0x26,
  IndexBufferSize 0x13, NumInstances 0x2F, IndirectBuffer 0x3F.
  The remaining §2.2 entries (predication, stream-out, CE/DE
  counters, GetLodStats 0x8E, the 0x9C/0x9D count-multi draws) "can
  raise 'unimplemented' on first contact" [NEO §2.3] — they belong
  in the name table, not the executor.

### 2.5 Register-write body shape (Set*Reg family) [NEO §2.3 item 2]

> "Body shape [S3]: first body dword carries `reg_offset` in
> bits [15:0] (offset in dwords from the block's base; bits [31:28]
> are an index on CI-class parts, zero on PS4's generation),
> followed by that many data dwords written to consecutive
> registers. **SetShRegOffset (0x77)** sets a persistent offset
> added to subsequent SH-register writes."

**Delta vs `machine.py`:** `_exec` uses `offset = body[0]` whole.
Correction: `offset = body[0] & 0xFFFF` for every Set*Reg handler,
and a new SetShRegOffset (0x77) handler maintaining the persistent
SH offset. (On real PS4 streams bits [31:28] are zero, so the
current code works by accident; the mask is what makes it correct
by construction.)

### 2.6 DispatchDirect body layout [NEO §2.3 item 5]

> "**DispatchDirect (0x15)** — launch a compute shader. Body [S3]:
> `dim_x`, `dim_y`, `dim_z` (thread-group counts), then a
> dispatch-initiator dword. **DispatchIndirect (0x16)** reads the
> dimensions from memory instead."

**Delta vs `machine.py`:** `_dispatch` reads `body[0..2]` as dims
behind a length check and otherwise falls back to
`SH_COMPUTE_NUM_THREAD_*` registers. Correction: the body is a
fixed 4 dwords — validate `len(body) == 4`, take dims from
body[0..2], record body[3] as the dispatch initiator (it carries
the dispatch-initiator fields the CP acts on; ignoring it silently
is the kind of producer-behaviour gap [NEO §7 item 3] warns about).
The NUM_THREAD register fallback is not part of the PS4 packet
contract and should be removed or explicitly demoted to a
test-harness convenience, labelled as such.

### 2.7 Register blocks: flat image, hardware bases [NEO §2.4]

> "shadPS4 models the GPU register file as one flat image with the
> blocks at fixed dword offsets [S3, S10]: **Config registers**
> from offset **0x2000**. **SH registers** from offset **0x2C00** —
> the per-stage shader blocks. **Context registers** from offset
> **0xA000** — … DbZInfo at 0xA010 and CbColor0Base at 0xA318…"

> "Each shader stage's SH block carries the stage's program
> address split into lo/hi dwords, stored as `address >> 8` —
> i.e. shader code is 256-byte aligned [S6]. The block also
> carries the resource counts (SGPR/VGPR allocation, LDS size,
> wave limits) in the stage's PGM_RSRC registers; an emulator
> needs those to size register files per launch."

> "Each stage has 16 user-data registers,
> SPI_SHADER_USER_DATA_xx_0–15, written through SetShReg at the
> stage's SH block. At launch, the hardware loads user-data values
> into the shader's SGPRs 0–15; how many are actually loaded is
> set by the USER_SGPR field of the stage's SPI_SHADER_PGM_RSRC2
> register [S6]."

**Delta vs `pm4.py`/`machine.py`:** the current `SH_COMPUTE_PGM_LO
= 0x2C` etc. are CIK sh-block-relative indices with no block base,
and the machine keys its register dicts by those bare offsets.
Correction path: (a) introduce the flat register image with block
bases CONFIG 0x2000 / SH 0x2C00 / CONTEXT 0xA000 and express the
compute stage's registers as SH-base + stage offset; (b) the
program-address registers hold `address >> 8` — `_dispatch`'s
`pgm` reconstruction must shift back (`<< 8`) instead of treating
lo/hi as a plain 48-bit address; (c) user-data loading honours
USER_SGPR from PGM_RSRC2 (load only that many of the 16) once
RSRC registers are modelled; (d) the `Shdr` container (magic
0x72646853) is the real-world shader delivery format [NEO §2.4] —
a loader belongs on the roadmap (§3, v0.3) so programs arrive the
way the hardware receives them.

### 2.8 What the report does *not* correct

For the record: the report supports the current module's
truncation-refusal posture (packet bodies are header-declared and
must not be guessed at), the starter set's compute-first ordering
(§2.3's dependency order matches the machine's implemented subset),
and the profile's 36-CU model (§2.7/§4.5 above). The GCN opcode
numbers in DESIGN.md's provisional register are *not* resolved by
§2 — they resolve against [NEO §3]'s format tables in the v0.2
pass, with the §4.1 VOP3P quarantine (gfx9 layout as hypothesis,
isolated decoder, never baked into the core) carried as a standing
fence.

---

## 3. Ranked change list

### v0.2 — correctness of what already exists

1. **PM4 header correction (§2.1 + §2.2).** PS4 type-3 layout
   (opcode [15:8], count [29:16], predicate/shader_type modelled),
   PS4 type-0 layout (base [15:0]); `header3()` rebuilt to match;
   all PM4/machine tests re-based on hand-assembled PS4-layout
   streams. *Why first: every packet decoded today is decoded
   wrong; nothing else in the release can be trusted until this
   lands.* Acceptance: §1 item 18's pattern — existing suite green
   on the new layout + one targeted test per header field.
2. **Opcode table correction (§2.4).** `IT_DRAW_INDEX_2` 0x36 →
   0x27; add the §2.3-required opcodes to the table and name map;
   unimplemented-but-named handling for the rest of the §2.2 table.
3. **Register-write body mask + SetShRegOffset (§2.5).**
   `body[0] & 0xFFFF` in all Set*Reg handlers; persistent SH
   offset state in the machine.
4. **DispatchDirect fixed body (§2.6).** Exactly 4 body dwords,
   initiator recorded; NUM_THREAD fallback removed/demoted.
5. **Profile provenance restructure (§1.1 items 1–2).**
   Provenance + evidence maps, ABSENT list, load-validation test
   with the negative case. (Data-only change; lands after 1–4 so
   the release's code and data stories stay separate [PATTERN 1].)
6. **Timing level labelling (§1.2 items 4, 7).** Level + charge
   basis stated in `timing.py` and dispatch records; no numbers
   change.
7. **Provisional register update (§1.5 item 20).** PM4 entries
   move to Resolved with [NEO §2] cited; type-1/2 UNVERIFIED
   (§2.3) and VOP3P quarantine (§2.8) entered as standing fences.

### v0.3 — the register image and real shader delivery

8. **Flat register image (§2.7).** Block bases 0x2000 / 0x2C00 /
   0xA000; compute stage block expressed in the image; PGM
   address `>> 8` semantics in dispatch; PGM_RSRC resource counts
   read and used to size register files per launch.
9. **USER_SGPR-gated user data (§2.7).** Load exactly USER_SGPR
   of the 16 user-data registers into SGPRs 0–15 at dispatch.
10. **`Shdr` container loader (§2.7).** Parse the header, stage
    register block and input-usage slots [S6]; feed programs to
    dispatch the way the hardware receives them. Acceptance per
    [NEO §6 Stage 4]: a hand-built PM4 stream (SetShReg →
    DispatchDirect → EventWriteEop) runs a memory kernel and the
    EOP event fires, with memory matching the bare-kernel run.
11. **Disassembler + round-trip test (§1.4 item 12)** for the GCN
    decoder, ahead of any new opcode families; VOP3P decoder, if
    built, quarantined per [NEO §4.1].
12. **Synchronisation simplification log (§1.4 item 17)** and the
    PR #35 parser audit (§1.4 item 14) applied to the `Shdr`
    loader and PM4 walker (all length fields clamped/validated
    against buffer ends).
13. **Annex switch + equivalence test (§1.2 item 5)** when the
    first per-class timing costs land; FP32 last-bit vectors
    (§1.4 item 16) alongside any new VALU families.

**Explicitly not ranked** (intel, not roadmap creep): a JIT or
recompiler (research [NEO §6 Stage 6] makes it a study, never a
commitment; the fusion triangle puts JIT behind an interface with
symbol maps from day one *if* it is ever built [FUSION
§"Execution engines"]); checker plugins (§1.4 item 15 — design
fence only); graphics stages ([NEO §6 Stage 5] — after compute
dispatch is proven end-to-end).

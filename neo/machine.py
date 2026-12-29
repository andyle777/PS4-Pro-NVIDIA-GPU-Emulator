"""The Neo machine, v0.1: a PM4 command processor driving the GCN core.

Flow: a PM4 stream sets SH registers (program pointer, thread counts,
user-data SGPRs), then DISPATCH_DIRECT launches the registered program
on the shader core. WRITE_DATA lands in a flat guest-memory dict so
streams can be observed end to end. Events are recorded, not acted on.
Synchronisation packets/instructions the synchronous machine satisfies
trivially are recorded separately, in `Machine.simplifications`
(UPGRADE-INTEL.md item 17).

Register state is one flat image (UPGRADE-INTEL.md section 2.7; v0.3
item 8): a single dict keyed by flat dword address, with the Config
block at 0x2000, the SH block at 0x2C00 and the Context block at
0xA000. Set*Reg packets write at block base + offset; type-0 packets
write at their base directly. `sh_regs` / `context_regs` remain as
block views over the image (offset-keyed, the way the v0.1 code read
them). The uconfig block's base is not in the section 2.7 record, so
uconfig registers keep their own offset-keyed dict rather than being
assigned an invented place in the image.

Named v0.1 limits (DESIGN.md roadmap): one wavefront per dispatch
(workgroup dimensions are recorded from the packet body, per-wavefront
thread identity is not yet injected), programs are supplied by the
harness keyed by their 48-bit PGM address, no graphics pipeline yet.
"""

from . import pm4
from .gcn import ShaderCore
from .timing import (annex_enabled, cycles_by_class, cycles_for,
                    cycles_for_per_class, duration_ns)

FULL_SGPRS = 128   # the wavefront's full scalar register file
FULL_VGPRS = 256   # the wavefront's full vector register file


class _BlockView:
    """An offset-keyed live view of one block of the flat register
    image: reads and writes go to image[block_base + offset]."""

    def __init__(self, image, block_base):
        self._image = image
        self._base = block_base

    def __getitem__(self, offset):
        return self._image[self._base + offset]

    def __setitem__(self, offset, value):
        self._image[self._base + offset] = value

    def __contains__(self, offset):
        return (self._base + offset) in self._image

    def get(self, offset, default=None):
        return self._image.get(self._base + offset, default)

    def keys(self):
        return [a - self._base for a in self._image
                if self._base <= a < self._base + 0x1000]

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def __repr__(self):
        return f"<BlockView base=0x{self._base:04X} {dict(self.items())}>"


class Machine:
    def __init__(self, programs=None, mode="pro", timing_annex=None):
        # timing_annex: the timing annex switch (UPGRADE-INTEL.md
        # section 1.2 item 5). None (default) defers to the
        # NEO_TIMING_ANNEX environment variable, itself default OFF;
        # True/False set the switch explicitly for this machine.
        self.reg_image = {}         # flat dword address -> dword value
        self.sh_regs = _BlockView(self.reg_image, pm4.SH_BLOCK_BASE)
        self.context_regs = _BlockView(self.reg_image, pm4.CONTEXT_BLOCK_BASE)
        self.config_regs = _BlockView(self.reg_image, pm4.CONFIG_BLOCK_BASE)
        self.uconfig_regs = {}      # no sourced block base yet (see header)
        self.memory = {}            # dword address -> dword value
        self.programs = programs or {}   # 48-bit address -> [dwords]
        self.mode = mode
        self.timing_annex = timing_annex
        self.events = []
        self.dispatches = []
        # Synchronisation simplifications (UPGRADE-INTEL.md item 17):
        # every synchronisation packet or instruction this synchronous
        # machine satisfies trivially instead of modelling is logged
        # here -- WaitRegMem satisfied immediately, AcquireMem /
        # ReleaseMem as no-ops, s_waitcnt as a no-op (the last arrives
        # via the dispatch record). The log makes the simplifications
        # auditable; nothing sync-shaped is silently dropped.
        self.simplifications = []
        # Observability: the most recent wavefront's core, exposed the
        # way a debugger reads final register state after a dispatch.
        self.last_core = None

    def register_program(self, address, dwords):
        self.programs[address & 0xFFFFFFFFFFFF] = dwords

    def run_stream(self, stream):
        for pkt in pm4.decode(stream):
            self._exec(pkt)
        return self.dispatches

    def _log_simplification(self, pkt, simplification):
        self.simplifications.append({
            "packet": pkt.name,
            "offset": pkt.offset,
            "body": list(pkt.body),
            "simplification": simplification,
        })

    def _exec(self, pkt):
        if pkt.ptype == 0:
            # Type-0 register write: the base IS a flat-image address.
            for i, v in enumerate(pkt.body):
                self.reg_image[pkt.opcode + i] = v
            return
        if pkt.ptype != 3:
            return
        op, body = pkt.opcode, pkt.body
        if op in (pm4.IT_SET_SH_REG, pm4.IT_SET_UCONFIG_REG,
                  pm4.IT_SET_CONTEXT_REG, pm4.IT_SET_CONFIG_REG):
            # Parser audit (item 14): decode() guarantees at least one
            # body dword, but a Packet built by hand must not index
            # body[0] unchecked either.
            if not body:
                raise ValueError(f"{pkt.name} packet with empty body: "
                                 f"no reg_offset dword")
            offset = body[0] & 0xFFFF  # reg_offset lives in bits [15:0]
            if op == pm4.IT_SET_UCONFIG_REG:
                for i, v in enumerate(body[1:]):
                    self.uconfig_regs[offset + i] = v
            else:
                base = {pm4.IT_SET_SH_REG: pm4.SH_BLOCK_BASE,
                        pm4.IT_SET_CONTEXT_REG: pm4.CONTEXT_BLOCK_BASE,
                        pm4.IT_SET_CONFIG_REG: pm4.CONFIG_BLOCK_BASE}[op]
                for i, v in enumerate(body[1:]):
                    self.reg_image[base + offset + i] = v
        elif op == pm4.IT_WRITE_DATA:
            # body: [control, addr_lo, addr_hi, data...] -- the three
            # leading dwords are indexed, so they are validated first
            # (item 14 audit: no unchecked body index).
            if len(body) < 3:
                raise ValueError(f"WriteData body is {len(body)} dwords, "
                                 f"wants at least 3 (control, addr_lo, addr_hi)")
            addr = body[1] | (body[2] << 32)
            for i, v in enumerate(body[3:]):
                self.memory[(addr >> 2) + i] = v
        elif op in (pm4.IT_EVENT_WRITE, pm4.IT_EVENT_WRITE_EOP):
            self.events.append((pkt.name, list(body)))
        elif op == pm4.IT_DISPATCH_DIRECT:
            self._dispatch(body)
        elif op == pm4.IT_WAIT_REG_MEM:
            # Synchronisation, satisfied immediately: this interpreter
            # is synchronous and every prior packet's effects have
            # landed before this one executes, so the condition the
            # hardware would poll is already true. Logged (item 17).
            self._log_simplification(
                pkt, "satisfied immediately: synchronous interpreter, "
                     "prior packets' effects already landed")
        elif op in (pm4.IT_ACQUIRE_MEM, pm4.IT_RELEASE_MEM):
            # Synchronisation no-ops: there are no caches to flush or
            # in-flight memory operations to order in a synchronous
            # interpreter. Logged (item 17), not silently dropped --
            # these previously fell through to UNHANDLED_.
            self._log_simplification(
                pkt, "no-op: synchronous interpreter, no caches or "
                     "in-flight memory operations to order")
        elif op in (pm4.IT_NOP, pm4.IT_CLEAR_STATE, pm4.IT_SET_BASE,
                    pm4.IT_INDEX_TYPE, pm4.IT_DRAW_INDEX_AUTO, pm4.IT_DRAW_INDEX_2,
                    pm4.IT_DISPATCH_INDIRECT, pm4.IT_DMA_DATA,
                    pm4.IT_MEM_SEMAPHORE):
            self.events.append((pkt.name, list(body)))
        else:
            self.events.append((f"UNHANDLED_{pkt.name}", list(body)))

    def _sh(self, offset):
        return self.reg_image.get(pm4.sh_flat(offset), 0)

    def _dispatch(self, body):
        # The PGM registers hold `address >> 8` (section 2.7): the
        # stored lo/hi pair is shifted back to the program address.
        pgm = pm4.pgm_address_from_words(self._sh(pm4.SH_COMPUTE_PGM_LO),
                                         self._sh(pm4.SH_COMPUTE_PGM_HI))
        # The PS4 DispatchDirect body is a fixed 4 dwords: dim_x, dim_y,
        # dim_z, dispatch initiator. (The NUM_THREAD_* registers are the
        # workgroup size, a different thing; v0.1 conflated them as a
        # fallback -- removed, the packet contract is the body.)
        if len(body) != 4:
            raise ValueError(f"DispatchDirect body is {len(body)} dwords, wants 4")
        dims = (body[0], body[1], body[2])
        if pgm not in self.programs:
            raise KeyError(f"dispatch to unregistered program at 0x{pgm:012X}")
        # Resource counts (item 8): when PGM_RSRC1 was written, its
        # VGPR/SGPR counts size this launch's register files; when it
        # was not, the launch gets the full files. RSRC2's LDS_SIZE is
        # carried in the record, not allocated (no LDS consumer yet).
        rsrc1_flat = pm4.sh_flat(pm4.SH_COMPUTE_PGM_RSRC1)
        rsrc2_flat = pm4.sh_flat(pm4.SH_COMPUTE_PGM_RSRC2)
        if rsrc1_flat in self.reg_image:
            counts = pm4.pgm_rsrc1_counts(self.reg_image[rsrc1_flat])
            sgpr_count, vgpr_count = counts["sgprs"], counts["vgprs"]
        else:
            sgpr_count, vgpr_count = FULL_SGPRS, FULL_VGPRS
        # USER_SGPR-gated user data (item 9): when PGM_RSRC2 was
        # written, exactly its USER_SGPR field of the 16 user-data
        # registers is loaded into SGPRs 0..15 at launch (the field is
        # 5 bits and can name more than 16; the stage has only 16
        # user-data registers, so the load is capped there). When
        # RSRC2 was not written, all 16 load -- the pre-item-9
        # behaviour, kept for streams that never model RSRC2.
        if rsrc2_flat in self.reg_image:
            user_sgpr = min(pm4.pgm_rsrc2_user_sgpr(self.reg_image[rsrc2_flat]), 16)
            lds_size = pm4.pgm_rsrc2_lds_size(self.reg_image[rsrc2_flat])
        else:
            user_sgpr, lds_size = 16, None
        user_data = [self._sh(pm4.SH_COMPUTE_USER_DATA_0 + i)
                     for i in range(user_sgpr)]
        # The core shares this machine's guest memory dict, so a
        # kernel's FLAT/GLOBAL traffic lands in the same address
        # space WriteData writes (one memory, two writers -- the
        # Stage-4 acceptance shape, research report section 6).
        core = ShaderCore(self.programs[pgm], sgpr_init=user_data,
                          sgpr_count=sgpr_count, vgpr_count=vgpr_count,
                          memory=self.memory)
        wf = core.run()
        self.last_core = core
        # Surface the wavefront's synchronisation simplifications in
        # the dispatch record and the machine log (item 17).
        wf_simplifications = [dict(e) for e in wf.simplifications]
        for entry in wf_simplifications:
            self.simplifications.append({**entry, "program": pgm})
        # Timing annex switch (item 13): OFF charges through the
        # original two-class cycles_for() -- the pre-annex charge
        # expressions, unchanged; the record then differs from the
        # pre-annex shape only by the switch's own state flag. ON
        # charges per instruction class and the record additionally
        # carries the per-class breakdown.
        # Either way only the cycle account is annex business -- the
        # wavefront's results and stats are identical (equivalence
        # test: tests/test_annex_switch.py).
        annex = annex_enabled(self.timing_annex)
        if annex:
            cycles = cycles_for_per_class(wf.stats)
        else:
            cycles = cycles_for(wf.stats)
        record = {
            "program": pgm,
            "dims": dims,
            "initiator": body[3],
            "stats": dict(wf.stats),
            "cycles_modelled": cycles,
            "duration_ns_modelled": duration_ns(cycles, self.mode),
            "timing_annex": annex,
            "simplifications": wf_simplifications,
            "resources": {
                "sgprs": sgpr_count,
                "vgprs": vgpr_count,
                "user_sgpr": user_sgpr,
                "lds_size": lds_size,
            },
            "wavefront": wf,
        }
        if annex:
            record["cycles_by_class"] = cycles_by_class(wf.stats)
        self.dispatches.append(record)

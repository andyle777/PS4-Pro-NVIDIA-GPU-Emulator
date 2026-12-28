"""The Neo machine, v0.1: a PM4 command processor driving the GCN core.

Flow: a PM4 stream sets SH registers (program pointer, thread counts,
user-data SGPRs), then DISPATCH_DIRECT launches the registered program
on the shader core. WRITE_DATA lands in a flat guest-memory dict so
streams can be observed end to end. Events are recorded, not acted on.

Named v0.1 limits (DESIGN.md roadmap): one wavefront per dispatch
(workgroup dimensions are recorded from the registers, per-wavefront
thread identity is not yet injected), programs are supplied by the
harness keyed by their 48-bit PGM address, no graphics pipeline yet.
"""

from . import pm4
from .gcn import ShaderCore
from .timing import cycles_for, duration_ns


class Machine:
    def __init__(self, programs=None, mode="pro"):
        self.sh_regs = {}
        self.uconfig_regs = {}
        self.context_regs = {}
        self.memory = {}            # dword address -> dword value
        self.programs = programs or {}   # 48-bit address -> [dwords]
        self.mode = mode
        self.events = []
        self.dispatches = []
        # Observability: the most recent wavefront's core, exposed the
        # way a debugger reads final register state after a dispatch.
        self.last_core = None

    def register_program(self, address, dwords):
        self.programs[address & 0xFFFFFFFFFFFF] = dwords

    def run_stream(self, stream):
        for pkt in pm4.decode(stream):
            self._exec(pkt)
        return self.dispatches

    def _exec(self, pkt):
        if pkt.ptype != 3:
            return
        op, body = pkt.opcode, pkt.body
        if op == pm4.IT_SET_SH_REG:
            offset = body[0] & 0xFFFF  # reg_offset lives in bits [15:0]
            for i, v in enumerate(body[1:]):
                self.sh_regs[offset + i] = v
        elif op == pm4.IT_SET_UCONFIG_REG:
            offset = body[0] & 0xFFFF
            for i, v in enumerate(body[1:]):
                self.uconfig_regs[offset + i] = v
        elif op == pm4.IT_SET_CONTEXT_REG:
            offset = body[0] & 0xFFFF
            for i, v in enumerate(body[1:]):
                self.context_regs[offset + i] = v
        elif op == pm4.IT_WRITE_DATA:
            # body: [control, addr_lo, addr_hi, data...]
            addr = body[1] | (body[2] << 32)
            for i, v in enumerate(body[3:]):
                self.memory[(addr >> 2) + i] = v
        elif op in (pm4.IT_EVENT_WRITE, pm4.IT_EVENT_WRITE_EOP):
            self.events.append((pkt.name, list(body)))
        elif op == pm4.IT_DISPATCH_DIRECT:
            self._dispatch(body)
        elif op in (pm4.IT_NOP, pm4.IT_CLEAR_STATE, pm4.IT_SET_BASE,
                    pm4.IT_INDEX_TYPE, pm4.IT_DRAW_INDEX_AUTO, pm4.IT_DRAW_INDEX_2,
                    pm4.IT_DISPATCH_INDIRECT, pm4.IT_DMA_DATA,
                    pm4.IT_MEM_SEMAPHORE, pm4.IT_WAIT_REG_MEM):
            self.events.append((pkt.name, list(body)))
        else:
            self.events.append((f"UNHANDLED_{pkt.name}", list(body)))

    def _dispatch(self, body):
        r = self.sh_regs
        pgm = (r.get(pm4.SH_COMPUTE_PGM_LO, 0)
               | (r.get(pm4.SH_COMPUTE_PGM_HI, 0) << 32)) & 0xFFFFFFFFFFFF
        # The PS4 DispatchDirect body is a fixed 4 dwords: dim_x, dim_y,
        # dim_z, dispatch initiator. (The NUM_THREAD_* registers are the
        # workgroup size, a different thing; v0.1 conflated them as a
        # fallback -- removed, the packet contract is the body.)
        if len(body) != 4:
            raise ValueError(f"DispatchDirect body is {len(body)} dwords, wants 4")
        dims = (body[0], body[1], body[2])
        if pgm not in self.programs:
            raise KeyError(f"dispatch to unregistered program at 0x{pgm:012X}")
        user_data = [r.get(pm4.SH_COMPUTE_USER_DATA_0 + i, 0) for i in range(16)]
        core = ShaderCore(self.programs[pgm], sgpr_init=user_data)
        wf = core.run()
        self.last_core = core
        cycles = cycles_for(wf.stats)
        self.dispatches.append({
            "program": pgm,
            "dims": dims,
            "initiator": body[3],
            "stats": dict(wf.stats),
            "cycles_modelled": cycles,
            "duration_ns_modelled": duration_ns(cycles, self.mode),
            "wavefront": wf,
        })

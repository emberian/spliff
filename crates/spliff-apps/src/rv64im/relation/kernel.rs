//! Compile one register file, then batch all observable bits through one
//! reverse liveness and fusion pass. Only physical interfaces require ports.
use super::super::symbolic::{self, SsaBit, SsaDag, SsaWord};
use super::*;
use memory::Access;

// Bind a contiguous slice only when a product cannot view the operand
// directly. The schedule copies bits and the matrix enforces the copy.
fn pack(t: &mut TableSpec, x: Word, n: usize) -> Word {
    if x[..n] == bits(x[0])[..n] {
        return x;
    }
    let packed = bits(t.num_wires);
    t.num_wires += n as u32;
    for i in 0..n {
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: packed[i],
            a: x[i],
            b: 0,
        });
    }
    equal(t, &x[..n], &packed[..n]);
    packed
}

#[derive(Clone, Copy, Default)]
pub(super) struct Slot {
    // A nonzero input here denotes the first use of a live-in register.
    pub read: [u32; 2],
    pub input: [u8; 2],
    pub access: Access,
    pub address_bits: u8,
    pub rom_mask: u64,
    pub z: u32,
    pub width: u32,
    pub result: Option<Word>,
    pub aux: u32,
    pub store: Option<Word>,
    pub factor: Option<u64>,
}

pub(super) fn begin(t: &mut TableSpec) {
    // Scratch for gates::arithmetic. The last writes below restore zero.
    t.num_wires += 2;
}
// The runtime allows sliding carries to borrow future output planes.
// The checked emitter requires single assignment except for explicitly
// zeroed scratch. Color only transient definitions, keeping final wire
// numbers (including all links and equations) unchanged.
pub(super) fn finish(t: &mut TableSpec) {
    use BitSliceOp::*;
    let base = t.num_wires;
    let scratch = 2 + t.public_ties;
    let mut last = vec![0; base as usize];
    let mut count = 0;
    for (i, op) in t.forward_schedule.iter().enumerate() {
        match *op {
            Hint { dst, .. }
            | And { dst, .. }
            | Xor { dst, .. }
            | Not { dst, .. }
            | Maj3 { dst, .. } => last[dst as usize] = i,
            SkipAdd { dst_lo, dst_hi, .. } => {
                last[dst_lo as usize] = i;
                last[dst_hi as usize] = i;
            }
            PopCount { dst, ref inputs } => {
                let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                count = count.max(n);
                last[dst as usize..][..n].fill(i);
            }
        }
    }
    let mut tmp: Vec<u32> = vec![];
    let mut map: Vec<_> = (0..base).collect();
    for (i, op) in std::mem::take(&mut t.forward_schedule)
        .into_iter()
        .enumerate()
    {
        let mut mapped = op;
        // Capture all inputs before changing any output mapping.
        match &mut mapped {
            Hint { .. } => {}
            And { a, b, .. } | Xor { a, b, .. } => {
                *a = map[*a as usize];
                *b = map[*b as usize];
            }
            Not { a, .. } => *a = map[*a as usize],
            Maj3 { a, b, c, .. } => {
                *a = map[*a as usize];
                *b = map[*b as usize];
                *c = map[*c as usize];
            }
            SkipAdd { inputs, .. } => *inputs = inputs.map(|x| map[x as usize]),
            PopCount { inputs, .. } => inputs.iter_mut().for_each(|x| *x = map[*x as usize]),
        }
        let mut dst = |w: u32| {
            if (scratch..scratch + 2).contains(&w) {
                return w;
            }
            let cur = &mut map[w as usize];
            if last[w as usize] == i {
                if *cur != w {
                    tmp[(*cur - base) as usize - count] = 0;
                }
                *cur = w;
            } else if *cur == w {
                let j = tmp.iter().position(|&v| v == 0).unwrap_or(tmp.len());
                if j == tmp.len() {
                    tmp.push(w);
                } else {
                    tmp[j] = w;
                }
                *cur = base + (j + count) as u32;
            }
            *cur
        };
        match &mut mapped {
            Hint { dst: w, .. }
            | And { dst: w, .. }
            | Xor { dst: w, .. }
            | Not { dst: w, .. }
            | Maj3 { dst: w, .. } => *w = dst(*w),
            SkipAdd { dst_lo, dst_hi, .. } => {
                *dst_lo = dst(*dst_lo);
                *dst_hi = dst(*dst_hi);
            }
            PopCount { dst: w, inputs } => {
                let start = *w;
                let n = spliff_core::srel::popcount_width(inputs.len()).unwrap() as u32;
                *w = base;
                t.forward_schedule.push(mapped);
                for j in 0..n {
                    t.forward_schedule.push(Xor {
                        dst: dst(start + j),
                        a: base + j,
                        b: 0,
                    });
                }
                continue;
            }
        }
        t.forward_schedule.push(mapped);
    }
    t.num_wires += (count + tmp.len()) as u32;
    for dst in (scratch..scratch + 2).chain(base..t.num_wires) {
        t.forward_schedule.push(Xor { dst, a: 0, b: 0 });
        linear(t, [(dst, 1)]);
    }
}

// A port points into the concatenation of all live roots. Unobserved
// high bits of stores, W instructions and shift counts have no root.
#[derive(Clone, Copy)]
struct PortBits(usize, usize);
impl PortBits {
    fn take(roots: &mut Vec<SsaBit>, word: SsaWord, n: usize) -> Self {
        let p = Self(roots.len(), n);
        roots.extend_from_slice(&word[..n]);
        p
    }
    fn get(self, wires: &[u32]) -> Word {
        let mut v = [0; 64];
        v[..self.1].copy_from_slice(&wires[self.0..self.0 + self.1]);
        v
    }
}

#[derive(Default)]
struct Boundary {
    x: Option<PortBits>,
    y: Option<PortBits>,
    take: Option<usize>,
    result: Option<PortBits>,
}

impl Layout {
    pub(super) fn block(
        self,
        t: &mut TableSpec,
        id: u16,
        links: &mut Vec<WireLink>,
        roms: &mut Vec<ShoutRomSpec>,
        code: &[u8],
        data: &Data,
        starts: &[(u32, u32)],
        insns: &[(usize, Decoded, Option<u64>)],
    ) -> Vec<Slot> {
        let mut dag = SsaDag::new();
        let mut regs: [SsaWord; 32] = [[SsaBit::ZERO; 64]; 32];
        let mut defined = [false; 32];
        defined[0] = true;
        let mut last = [None; 32];
        let mut stores = BTreeMap::new();
        let mut roots = vec![];
        let mut slots = Vec::with_capacity(insns.len());
        let mut pending = Vec::with_capacity(insns.len());
        let actions = memory::actions(insns);
        for (i, &(pc, d, factor)) in insns.iter().enumerate() {
            let mut slot = Slot {
                factor,
                access: actions[i],
                ..Slot::default()
            };
            let mut port = Boundary::default();
            let used = accesses(d.op);
            for (j, reg) in [d.a, d.b].into_iter().enumerate() {
                if used[j]
                    && !defined[reg]
                    && !(j == 1 && factor.is_some())
                    && slot.access != Access::Dead
                {
                    let n = starts
                        .iter()
                        .map(|&(start, _)| data.live[start as usize + i].read[j])
                        .max()
                        .unwrap();
                    if n != 0 {
                        slot.input[j] = n;
                        slot.read[j] = hints(t, n.into());
                        regs[reg] =
                            dag.external_word(extend(bits(slot.read[j]), n as usize, false));
                    }
                    defined[reg] = true;
                }
            }
            let x = regs[d.a];
            let y = factor.map(SsaDag::constant).unwrap_or(regs[d.b]);
            let tag = opcode(d);
            let here = START + pc as u64 * 4;
            let z = match d.op {
                0x63 => {
                    slot.aux = hints(t, self.pc_bits.into());
                    port.take = Some(roots.len());
                    roots.push(symbolic::compare(&mut dag, x, y, d.f));
                    None
                }
                0x67 => {
                    slot.aux = hints(t, self.pc_bits.into());
                    port.x = Some(PortBits::take(&mut roots, x, 64));
                    Some(SsaDag::constant(here + 4))
                }
                3 | 0x23 => {
                    let log = d.f & 3;
                    let n = 8 << log;
                    match slot.access {
                        Access::Dead => None,
                        Access::Forward(source) => {
                            Some(symbolic::extend(stores[&source], n, d.f < 4))
                        }
                        Access::Ram => {
                            port.x = Some(PortBits::take(&mut roots, x, 64));
                            let image = if d.op == 3 {
                                memory::image_port(
                                    t, id, code, data, starts, i, &mut slot, log, roms, links,
                                )
                            } else {
                                None
                            };
                            if slot.access == Access::Ram {
                                if d.op == 3 {
                                    slot.width = n as u32;
                                    slot.z = hints(t, slot.width);
                                }
                                slot.address_bits = if !self.chase
                                    && starts.iter().any(|&(start, _)| {
                                        memory::address(data, start as usize + i) >= 1 << 22
                                    }) {
                                    61
                                } else {
                                    self.address_bits()
                                };
                                slot.aux = hints(t, u32::from(slot.address_bits) + 3 - log);
                            }
                            if d.op == 0x23 {
                                stores.insert(i, y);
                                port.y = Some(PortBits::take(&mut roots, y, n));
                                None
                            } else {
                                let v = image.unwrap_or_else(|| bits(slot.z));
                                Some(dag.external_word(extend(v, n, d.f < 4)))
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                _ if tag & 2048 != 0 || shift::Shift::new(tag).is_some() => {
                    let n = if d.op == 0x3b { 32 } else { 64 };
                    port.x = Some(PortBits::take(&mut roots, x, n));
                    if factor.is_none() {
                        let count = if tag & 2048 == 0 {
                            n.ilog2() as usize
                        } else {
                            n
                        };
                        port.y = Some(PortBits::take(&mut roots, y, count));
                    }
                    slot.width = n as u32;
                    slot.z = hints(t, slot.width);
                    Some(dag.external_word(extend(bits(slot.z), n, true)))
                }
                _ => Some(
                    symbolic::alu(&mut dag, d, here, x, y, SsaDag::constant(d.imm))
                        .expect("validated ALU"),
                ),
            };
            if d.rd != 0 {
                regs[d.rd] = z.unwrap();
                last[d.rd] = Some(i);
                defined[d.rd] = true;
            }
            slots.push(slot);
            pending.push(port);
        }
        for (reg, write) in last.into_iter().enumerate() {
            if let Some(i) = write {
                let width = starts
                    .iter()
                    .map(|&(start, _)| data.live[start as usize + i].write)
                    .max()
                    .unwrap();
                if width != 0 {
                    pending[i].result = Some(PortBits::take(&mut roots, regs[reg], width as usize));
                }
            }
        }

        let wires = dag.lower_into(t, &roots);
        for ((slot, port), &(pc, d, factor)) in slots.iter_mut().zip(pending).zip(insns) {
            slot.result = port.result.map(|p| p.get(&wires));
            if let Some(take) = port.take {
                self.branch(t, pc, d, slot.aux, wires[take]);
                continue;
            }
            let Some(x) = port.x.map(|p| p.get(&wires)) else {
                continue;
            };
            let y = port.y.map(|p| p.get(&wires));
            let tag = opcode(d);
            let word = d.op == 0x3b;
            let width = slot.width as usize;
            let out = bits(slot.z);
            match d.op {
                0x67 => {
                    let mut target = [0; 64];
                    target[2..2 + self.pc_bits as usize]
                        .copy_from_slice(&bits(slot.aux)[..self.pc_bits as usize]);
                    if self.pc_bits <= 14 {
                        target[16] = 1;
                    } else {
                        target = super::add(t, target, constant(START), 0).0;
                    }
                    let imm = constant(d.imm);
                    target[0] = t.num_wires;
                    t.num_wires += 1;
                    t.forward_schedule.push(BitSliceOp::Xor {
                        dst: target[0],
                        a: x[0],
                        b: imm[0],
                    });
                    arithmetic(t, x, imm, 0, false, Some(target), false);
                }
                3 | 0x23 => {
                    slot.store = y;
                    self.check_address(t, slot, d, x);
                }
                _ if tag & 2048 != 0 => {
                    if let Some(c) = factor {
                        slot.aux = multiply::constant_rhs(t, x, out, d.f, c);
                    } else {
                        let y = y.unwrap();
                        let x = if d.f < 4 { pack(t, x, width) } else { x };
                        let y = if d.f < 4 || !word && matches!(d.f, 5 | 7) {
                            pack(t, y, width)
                        } else {
                            y
                        };
                        slot.aux = hints(t, multiply::hints(d.f, word));
                        multiply::result(t, x, y, out, d.f, word, slot.aux, id, links);
                    }
                }
                _ => {
                    let shift = shift::Shift::new(tag).unwrap();
                    slot.aux = hints(t, shift.hints());
                    let packed = pack(t, x, width);
                    shift.constrain(t, packed[0], y.unwrap(), slot.z, slot.aux, id, links);
                }
            }
        }
        slots
    }

    fn branch(self, t: &mut TableSpec, pc: usize, d: Decoded, next: u32, take: u32) {
        // Compare byte displacements, including bit one. A misaligned
        // target is legal only if not taken.
        let mut eq = vec![];
        for i in 0..19 {
            if (pc + 1) >> i & 1 != 0 {
                eq.push((1, 1, i + 2));
            }
            if i < self.pc_bits {
                eq.push((next + u32::from(i), -1, i + 2));
            }
        }
        eq.push((take, -1, 2));
        for i in 0..13 {
            if d.imm >> i & 1 != 0 {
                eq.push((take, if i == 12 { -1 } else { 1 }, i));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }

    pub(super) fn emit(self, r: &mut Row, data: &Data, i: usize, slot: Slot) {
        let d = data.at(i);
        let [x, y, z] = data.trace.operands[i];
        for (j, v) in [x, y].into_iter().enumerate() {
            if slot.input[j] != 0 {
                let n = data.live[i].read[j];
                r.put(
                    if n == 0 {
                        0
                    } else {
                        v & (u64::MAX >> (64 - n))
                    },
                    slot.input[j] as usize,
                );
            }
        }
        if slot.z != 0 {
            let value = if slot.rom_mask != 0 {
                memory::gather(z, slot.rom_mask)
            } else {
                z & (u64::MAX >> (64 - slot.width))
            };
            r.put(value, slot.width as usize);
        }
        if dynamic(d) {
            r.put(data.next(i), self.pc_bits.into());
        } else if matches!(d.op, 3 | 0x23) {
            self.emit_access(r, slot, d, x);
        }
    }
}

// Auxiliary hints follow the DAG, in the same order as the deferred
// product and variable shift checks.
pub(super) fn emit_aux(r: &mut Row, data: &Data, i: usize, slot: Slot) {
    let d = data.at(i);
    let [x, y, _] = data.trace.operands[i];
    let tag = opcode(d);
    if let Some(c) = slot.factor.filter(|_| tag & 2048 != 0) {
        multiply::write_constant(r, x, d.f, c);
    } else if tag & 2048 != 0 {
        let word = d.op == 0x3b;
        multiply::Product::new(x, y, d.f, word).write(d.f, word, |v, n| r.put(v, n));
    } else if let Some(shift) = shift::Shift::new(tag) {
        shift.write(r, x, y);
    }
}

//! One register event per touched register per straight-line block.
//! The fetch and PC links still cover every original instruction.
use super::*;
use spliff_core::srel::ssa::{SsaBit, SsaDag, SsaWord};
use std::array::from_fn;

const REGISTERS: usize = 11;
const MAX_BLOCK: usize = 64;

fn eligible(d: Insn) -> bool {
    use Op::*;
    matches!(
        d.op,
        Mov | Add
            | Sub
            | ReverseSub
            | Neg
            | And
            | Or
            | Xor
            | Hor
            | Left
            | Right
            | Arsh
            | Endian(..)
    )
}

// Keep direct copies and standalone 64-bit weighted adders on the
// compact single-instruction path. Neither has an internal word to fold.
fn block_len(steps: &[Step]) -> usize {
    let d = steps[0].insn;
    if !d.alu32 && d.op == Op::Mov {
        return 0;
    }
    let n = steps
        .iter()
        .take(MAX_BLOCK)
        .take_while(|s| eligible(s.insn))
        .count();
    if n == 1 && !d.alu32 && matches!(d.op, Op::Add | Op::Sub | Op::ReverseSub) {
        0
    } else {
        n
    }
}

pub(super) fn partition(mut steps: &mut [Step], regs: &mut Vec<Access>) {
    while !steps.is_empty() {
        let n = block_len(steps);
        let (part, tail) = steps.split_at_mut(n.max(1));
        steps = tail;
        if n == 0 {
            let s = &mut part[0];
            let d = s.insn;
            if d.reg && d.src != d.dst {
                regs.push(Access {
                    addr: d.src as u64,
                    old: s.y,
                    new: s.y,
                });
            }
            s.dst_row = regs.len() as u32;
            regs.push(Access {
                addr: d.dst as u64,
                old: s.x,
                new: s.z,
            });
            continue;
        }
        let mut events = [None; REGISTERS];
        for s in &mut *part {
            s.block = Some(0);
            let d = s.insn;
            if d.reg {
                events[d.src].get_or_insert(Access {
                    addr: d.src as u64,
                    old: s.y,
                    new: s.y,
                });
            }
            events[d.dst]
                .get_or_insert(Access {
                    addr: d.dst as u64,
                    old: s.x,
                    new: s.x,
                })
                .new = s.z;
        }
        part[0].block = Some(n);
        part[0].dst_row = regs.len() as u32;
        regs.extend(events.into_iter().flatten());
    }
}

impl Step {
    pub(super) fn kernel_op(&self) -> Op {
        // Like a MOV, each fused instruction needs just a +1 PC row.
        // The block binds the register ports separately.
        if self.block.is_some() {
            Op::Mov
        } else {
            self.insn.op
        }
    }

    pub(super) fn equal_branch(&self) -> bool {
        // A zero displacement reveals no branch outcome in the path.
        self.insn.off != 0
            && matches!(
                (self.insn.op, self.taken),
                (Op::Branch(1, _), true) | (Op::Branch(5, _), false)
            )
    }

    fn shift(&self) -> u8 {
        if matches!(self.insn.op, Op::Left | Op::Right | Op::Arsh) {
            self.y as u8 & if self.insn.alu32 { 31 } else { 63 }
        } else {
            0
        }
    }
}

pub(super) fn shape(steps: &[Step]) -> Vec<(u64, u8)> {
    steps[..steps[0].block.unwrap_or_default()]
        .iter()
        .map(|s| (s.insn.raw, s.shift()))
        .collect()
}

struct Input {
    event: usize,
    bit: u32,
    wire: u32,
    len: u32,
}

pub(super) struct Block {
    inputs: Vec<Input>,
    // In exactly the register order used by partition. Read-only events
    // bypass the DAG and must leave both Twist lanes unchanged.
    outputs: Vec<(usize, Option<[u32; 64]>)>,
}

impl Block {
    pub(super) fn build(t: &mut TableSpec, steps: &[Step], version: Version) -> Self {
        use Op::*;
        let mut dag = SsaDag::new();
        let mut regs: [SsaWord; REGISTERS] =
            from_fn(|r| dag.external_word(from_fn(|i| 2 + (64 * r + i) as u32)));
        let mut touched = [false; REGISTERS];
        let mut written = [false; REGISTERS];
        let mut roots = Vec::new();
        let mut shifts = Vec::new();
        for s in steps {
            let d = s.insn;
            let x = regs[d.dst];
            let y = if d.reg {
                touched[d.src] = true;
                regs[d.src]
            } else {
                SsaDag::constant(d.imm)
            };
            touched[d.dst] = true;
            written[d.dst] = true;
            let width = if d.alu32 { 32 } else { 64 };
            let shift = usize::from(s.shift());
            // The key specializes the observed shift. Its source may
            // itself be computed and overwritten within this block.
            if d.reg && matches!(d.op, Left | Right | Arsh) {
                for (i, &b) in y[..if d.alu32 { 5 } else { 6 }].iter().enumerate() {
                    roots.push(b);
                    shifts.push((shift >> i) & 1);
                }
            }
            let mut z = match d.op {
                Mov => y,
                Add => dag.add(x, y),
                Sub => dag.sub(x, y),
                ReverseSub => dag.sub(y, x),
                Neg => dag.sub([SsaBit::ZERO; 64], x),
                And => dag.and_word(x, y),
                Or => dag.or_word(x, y),
                Xor => dag.xor_word(x, y),
                Hor => {
                    let hi = dag.slli(y, 32);
                    dag.or_word(x, hi)
                }
                Left => dag.slli(x, shift),
                Right | Arsh => from_fn(|i| {
                    if i + shift < width {
                        x[i + shift]
                    } else if d.op == Arsh {
                        x[width - 1]
                    } else {
                        SsaBit::ZERO
                    }
                }),
                Endian(be, bytes) => from_fn(|i| {
                    let n = 8 * usize::from(bytes);
                    if i >= n {
                        SsaBit::ZERO
                    } else if be {
                        x[n - 8 - (i & !7) + i % 8]
                    } else {
                        x[i]
                    }
                }),
                _ => unreachable!(),
            };
            if d.alu32 {
                let high = if d.signed_result(version) {
                    z[31]
                } else {
                    SsaBit::ZERO
                };
                z[32..].fill(high);
            }
            regs[d.dst] = z;
        }
        let mut event = [usize::MAX; REGISTERS];
        let mut outputs = vec![];
        for r in 0..REGISTERS {
            if touched[r] {
                event[r] = outputs.len();
                outputs.push((r, None));
                if written[r] {
                    roots.extend(regs[r]);
                }
            }
        }
        let mut inputs: Vec<Input> = vec![];
        let wires = dag.lower_with_inputs(t, &roots, |t, id| {
            let (r, bit) = ((id - 2) as usize / 64, (id - 2) % 64);
            let wire = t.num_wires;
            let event = event[r];
            match inputs.last_mut() {
                Some(p) if p.event == event && p.bit + p.len == bit => p.len += 1,
                _ => inputs.push(Input {
                    event,
                    bit,
                    wire,
                    len: 1,
                }),
            }
            t.forward_schedule.push(BitSliceOp::Hint {
                dst: wire,
                hint_idx: t.num_hints,
            });
            t.num_hints += 1;
            t.num_wires += 1;
            wire
        });
        // The sum of all bit mismatches is zero iff every shift matches.
        if !shifts.is_empty() {
            let mut terms = Vec::with_capacity(2 * shifts.len());
            for (&wire, &bit) in wires.iter().zip(&shifts) {
                if bit == 0 {
                    terms.push((wire, 1));
                } else {
                    terms.extend([(1, 1), (wire, -1)]);
                }
            }
            linear(t, terms);
        }
        let mut results = wires[shifts.len()..].chunks_exact(64);
        for (r, result) in &mut outputs {
            if written[*r] {
                *result = Some(results.next().unwrap().try_into().unwrap());
            }
        }
        Self { inputs, outputs }
    }

    pub(super) fn bind(
        &self,
        w: &mut Witness,
        row: &mut Row,
        at: Port,
        reg: Port,
        events: &[Access],
    ) {
        let Port(table, first, _) = reg;
        let p = |i: usize, wire| Port(table, first + i as u32, wire);
        for input in &self.inputs {
            let Input {
                event,
                bit,
                wire,
                len,
            } = *input;
            let value = events[first as usize + event].old >> bit;
            row.put(value & (u64::MAX >> (64 - len)), len as usize);
            tie(w, p(event, OLD + bit), plus(at, wire as usize), len as u16);
        }
        for (i, (r, out)) in self.outputs.iter().enumerate() {
            pin(
                w,
                p(i, ADDRESS),
                2 * REG_BITS,
                selector(*r as u64, REG_BITS),
            );
            let Some(out) = out else {
                tie(w, p(i, OLD), p(i, NEW), 64);
                continue;
            };
            let mut j = 0;
            while j < 64 {
                let dst = p(i, NEW + j as u32);
                let start = j;
                if out[j] < 2 {
                    let mut value = 0;
                    while j < 64 && out[j] < 2 {
                        value |= u64::from(out[j]) << (j - start);
                        j += 1;
                    }
                    pin(w, dst, (j - start) as u8, value);
                } else {
                    while j < 64 && out[j] == out[start] + (j - start) as u32 {
                        j += 1;
                    }
                    tie(w, dst, plus(at, out[start] as usize), (j - start) as u16);
                }
            }
        }
    }
}

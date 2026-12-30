//! Fixed wiring routes an instruction to its kernel and orders memory
//! operations. No values, effective word addresses or branch decisions
//! from execution are trusted. Each kernel must match a legal ROM tag.
use super::{gates::*, *};
use spliff_core::srel::{Port, WireLink};
use std::{collections::BTreeMap, sync::Arc};

mod kernel;
mod memory;
#[cfg(test)]
mod tests;

// Normalized opcode, funct3, subtract/arithmetic-shift and M flags.
// Tag zero excludes padding, ECALL and unsupported encodings.
pub(super) fn opcode(d: Decoded) -> u32 {
    let Decoded { op, f, high, .. } = d;
    let tag = op | (f << 7);
    match op {
        0x37 | 0x17 | 0x6f => op,
        0x67 if f == 0 => tag,
        0x63 if !matches!(f, 2 | 3) => tag,
        0x03 if f < 7 => tag,
        0x23 if f < 4 => tag,
        0x13 | 0x1b | 0x33 | 0x3b => {
            let word = op & 8 != 0;
            let reg = op & 32 != 0;
            if reg && high == 1 {
                if word && matches!(f, 1..=3) {
                    return 0;
                }
                return tag | 2048;
            }
            if word && !matches!(f, 0 | 1 | 5) {
                return 0;
            }
            if !reg && !matches!(f, 1 | 5) {
                return tag;
            }
            let top = if !reg && !word { high & !1 } else { high };
            match top {
                0 => tag,
                32 if f == 5 || reg && f == 0 => tag | 1024,
                _ => 0,
            }
        }
        _ => 0,
    }
}

pub(super) struct Data {
    pub trace: Trace,
    pub rom: Vec<Decoded>,
    pub final_pc: u64,
}
impl Data {
    fn at(&self, i: usize) -> Decoded {
        self.rom[self.trace.pc[i] as usize]
    }
    fn next(&self, i: usize) -> u64 {
        self.trace
            .pc
            .get(i + 1)
            .copied()
            .map(u64::from)
            .unwrap_or(self.final_pc)
    }
}
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub pc_bits: u8,
    pub time: u8,
    pub rd_bits: u8,
    pub delta_base: u32,
    pub edge: Option<(usize, usize)>,
}

// One contiguous instruction record. Each input contains the read-only
// flag, five-bit index and value of the corresponding register access.
const IMM: u32 = 12;
const RS1: u32 = IMM + 32;
const RS2: u32 = RS1 + 70;
const RESULT: u32 = RS2 + 70;
const PC: u32 = RESULT + 64;

fn links(w: &mut Witness) -> &mut Vec<WireLink> {
    &mut w.srel.hotwire.as_mut().unwrap().bindings
}
fn hints(t: &mut TableSpec, n: u32) -> u32 {
    let base = t.num_wires;
    for i in 0..n {
        t.forward_schedule.push(BitSliceOp::Hint {
            dst: base + i,
            hint_idx: t.num_hints + i,
        });
    }
    t.num_hints += n;
    t.num_wires += n;
    base
}

impl Layout {
    fn next(self) -> u32 {
        PC + u32::from(self.pc_bits)
    }
    fn clock(self) -> u32 {
        self.next() + u32::from(self.pc_bits)
    }
    fn size(self) -> u32 {
        self.clock() + u32::from(self.time)
    }

    pub fn retire(
        self,
        w: &mut Witness,
        t: &mut TableSpec,
        rom: &[Decoded],
        ip: Vec<OneHotChunkSpec>,
        rd: Vec<OneHotChunkSpec>,
        cycles: Vec<OneHotChunkSpec>,
        start: Vec<u32>,
        end: Vec<u32>,
    ) -> u32 {
        let base = hints(t, self.size());
        let write = hints(t, 134);
        let carry = hints(t, 2);
        let p = self.pc_bits as u32;
        decode_pointer(t, &ip, base + PC);
        decode_pointer(t, &rd, write + 1);
        if self.rd_bits < 5 {
            linear(
                t,
                (write + 1 + self.rd_bits as u32..write + 6).map(|i| (i, 1)),
            );
        }
        decode_pointer(t, &cycles, base + self.clock());
        if let Some((_, target)) = self.edge {
            // The omitted coordinate is the branch target.
            for j in 0..p {
                let b = ((target >> j) & 1) as i8;
                linear(
                    t,
                    (0..rom.len())
                        .filter(|&i| i != target)
                        .zip(&end)
                        .map(|(i, &wire)| (wire, ((i >> j) & 1) as i8 - b))
                        .chain([(1, b), (base + self.next() + j, -1)]),
                );
            }
        } else {
            let successor: Vec<_> = ip
                .iter()
                .map(|c| OneHotChunkSpec {
                    base_wire: c.base_wire + end[0] - 2,
                    log_width: c.log_width,
                })
                .collect();
            decode_pointer(t, &successor, base + self.next());
        }
        linear(t, [(base + RS1, 1), (base + RS2, 1)]);
        linear(t, [(write, 1), (1, -1)]);
        let enabled = nonzero(t, extend(bits(write + 1), 5, false));
        let old = write + 6;
        let new = old + 64;
        for j in 0..64 {
            t.constraints.push(SparseRow::product(
                vec![(new + j, 1)],
                base + RESULT + j,
                enabled,
            ));
        }
        memory::update(t, old, self.delta_base, new, carry);

        let mut bindings = vec![WireLink::Pin(Port(0, 0, base + PC), self.pc_bits, 0)];
        let mut cols = vec![vec![0; 1 << p]; 5];
        for (i, &d) in rom.iter().enumerate() {
            for (col, v) in
                cols.iter_mut()
                    .zip([opcode(d), d.rd as u32, d.a as u32, d.b as u32, d.imm as u32])
            {
                col[i] = i64::from(v);
            }
        }
        for (j, (wire, n)) in [
            (base, 12),
            (write + 1, 5),
            (base + RS1 + 1, 5),
            (base + RS2 + 1, 5),
            (base + IMM, 32),
        ]
        .into_iter()
        .enumerate()
        {
            if ip.len() > 1 {
                bindings.push(WireLink::Rom(0, j as u16, wire, n));
            } else {
                // A flat Shout read is a linear combination of PC bits.
                for b in 0..u32::from(n) {
                    linear(
                        t,
                        cols[j]
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| (*v >> b) & 1 == 1)
                            .map(|(i, _)| (ip[0].base_wire + i as u32, 1))
                            .chain([(wire + b, -1)]),
                    );
                }
            }
        }
        w.srel.shout_roms.push(ShoutRomSpec {
            name: "decoded_program".into(),
            log_entries: self.pc_bits,
            value_cols: cols,
            reader_table: 0,
            addr_chunks: ip,
            virtual_out_id: 0,
        });
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![(0, cycles, start, end)],
            bindings,
            virtual_reads: vec![],
        });
        base
    }

    pub fn write_retire(self, out: &mut Planes, rows: &Data) {
        let tr = &rows.trace;
        out.bits(12, |i| opcode(rows.at(i)).into());
        out.bits(32, |i| rows.at(i).imm as u32 as u64);
        for j in 0..2 {
            out.bits(6, |i| ([rows.at(i).a, rows.at(i).b][j] as u64) << 1);
            out.bits(64, |i| tr.operands[i][j]);
        }
        out.bits(64, |i| tr.operands[i][3]);
        out.bits(self.pc_bits.into(), |i| tr.pc[i].into());
        out.bits(self.pc_bits.into(), |i| rows.next(i));
        out.bits(self.time.into(), |i| i as u64);
        out.bits(6, |i| 1 + 2 * rows.at(i).rd as u64);
        out.generated::<2>(|i| {
            let old = tr.operands[i][2];
            [old, old.wrapping_add(tr.delta[i])]
        });
        out.bits(2, |i| memory::carries(tr.operands[i][2], tr.delta[i]));
    }

    pub fn install(
        self,
        w: &mut Witness,
        data: Arc<Data>,
        base: u32,
        code: &[u8],
        public: Vec<u8>,
        chase: bool,
    ) -> Result<()> {
        let n = data.trace.pc.len();
        let reg = memory::registers(w, &data, base, self.size());
        // Twist prefixes are in physical order. A unit increment at one
        // constant address gives exactly the physical index on every read.
        let counter = w.srel.twist_memories.len() as u16;
        w.srel.twist_memories.push(TwistMemSpec {
            name: "retirement_index".into(),
            log_cells: 1,
            block_words: 1,
            accessor_table: 0,
            addr_chunks: vec![OneHotChunkSpec {
                base_wire: 0,
                log_width: 1,
            }],
            delta_wires: vec![(1, 1)],
        });
        links(w).push(WireLink::Memory(counter, base + self.clock(), self.time));
        let ram = memory::ram(w, &data, code, chase, self.time)?;
        let bytes = kernel::byte_ops(w, &data, self.time);
        // The route carries only indices. The address equation enforces
        // the subword lane, and every opcode must match the fetched tag.
        let mut groups = BTreeMap::<(u32, u8), Vec<(u32, usize)>>::new();
        let mut mem = 0;
        let mut pair = 0;
        let mut mul = 0;
        for i in 0..n {
            let d = data.at(i);
            let tag = opcode(d);
            let mut offset = 0;
            let aux = if matches!(d.op, 3 | 0x23) {
                offset = (data.trace.operands[i][0].wrapping_add(d.imm) & 7) as u8;
                mem += 1;
                mem - 1
            } else if tag & 2048 != 0 {
                mul += 1;
                mul - 1
            } else if kernel::is_byte(tag) {
                pair += 1;
                pair - 1
            } else {
                0
            };
            groups
                .entry((tag, offset))
                .or_default()
                .push((i as u32, aux));
        }
        assert_eq!(
            (mem, pair, mul),
            (
                data.trace.mem.len(),
                data.trace.pairs.len(),
                data.trace.m.len()
            )
        );
        let products = multiply::install(w, self.time, data.clone());
        for ((tag, offset), rows) in groups {
            kernel::install(
                w, self, &data, base, tag, offset, rows, ram, bytes, products,
            );
        }

        let id = w.srel.tables.len() as u16;
        let mut exit = table("exit", 0);
        exit.public_ties = 328 * 8;
        exit.num_wires += exit.public_ties;
        for (i, chunk) in blake3::hash(code).as_bytes().chunks_exact(8).enumerate() {
            equal(
                &mut exit,
                &bits(2 + 64 * i as u32),
                &constant(u64::from_le_bytes(chunk.try_into()?)),
            );
        }
        let pc = hints(&mut exit, self.pc_bits.into());
        links(w).push(WireLink::Copy(
            Port(0, n as u32 - 1, base + self.next()),
            Port(id, 0, pc),
            self.pc_bits.into(),
        ));
        let mut eq = vec![(1, 1, 16)];
        eq.extend((0..self.pc_bits).map(|i| (pc + i as u32, 1, i + 2)));
        eq.extend((0..32).map(|i| (258 + i, -1, i as u8)));
        exit.constraints.push(SparseRow::weighted(eq));
        equal(&mut exit, &bits(290)[..32], &[0; 32]);
        equal(&mut exit, &bits(322), &[0; 64]);
        for i in 0..32 {
            links(w).push(WireLink::Copy(
                Port(reg, 3 * n as u32 + i, 8),
                Port(id, 0, 322 + 64 * i),
                64,
            ));
        }
        for i in 0..4 {
            let dst = 2 + 296 * 8 + 64 * i;
            if let Some(r) = ram.filter(|_| !chase) {
                links(w).push(WireLink::Copy(
                    Port(r.id, r.first + mem as u32 + i, r.old),
                    Port(id, 0, dst),
                    64,
                ));
            } else {
                // Either there were no RAM operations or the checked
                // sparse address map excludes the entire output range.
                equal(&mut exit, &bits(dst), &[0; 64]);
            }
        }
        w.output_table(exit, 1, Some(public), 1, move |_, r| {
            r.put(data.final_pc, self.pc_bits.into())
        });
        Ok(())
    }
}

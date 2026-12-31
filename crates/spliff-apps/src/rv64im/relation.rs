//! Compile scheduled basic blocks side by side. A register dependency
//! inside a block is a wire alias. Only edges crossing a block boundary
//! need a copy. Each dynamic control transfer still has a checked target.
use super::{gates::*, *};
use spliff_core::srel::{Port, WireLink};
use std::collections::BTreeMap;

mod kernel;
mod memory;
mod shift;
#[cfg(test)]
mod tests;

// Normalized opcode, funct3, subtract/arithmetic-shift and M flags.
// Tag zero excludes padding, ECALL and unsupported encodings.
#[inline]
pub(super) fn opcode(d: Decoded) -> u32 {
    d.tag
}

pub(super) fn opcode_fields(op: u32, f: u32, high: u32) -> u32 {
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

#[derive(Clone, Copy, Default)]
struct Live {
    read: [u8; 2],
    write: u8,
}

pub(super) struct Data {
    live: Vec<Live>,
    direct: memory::Pages,
    pub trace: Trace,
    pub rom: Vec<Decoded>,
    pub final_pc: u64,
}
impl Data {
    // Propagate demanded low prefixes across block boundaries. The DAG
    // refines these conservative widths to individual bits within a row.
    // Every final register is public, including the temporaries in a
    // truncated loop. Addresses and ordered comparisons use all 64 bits.
    pub(super) fn new(trace: Trace, rom: Vec<Decoded>, final_pc: u64) -> Self {
        let mut live = vec![Live::default(); trace.pc.len()];
        let mut need = [64u8; 32];
        for i in (0..live.len()).rev() {
            let d = rom[trace.pc[i] as usize];
            let write = if d.rd != 0 {
                std::mem::take(&mut need[d.rd])
            } else {
                0
            };
            let word = matches!(d.op, 0x1b | 0x3b);
            let width = if word { 32 } else { 64 };
            let n = write.min(width);
            let sh = (d.imm & 63) as u8;
            let (a, b) = match d.op {
                3 | 0x67 => (64, 0),
                0x23 => (64, 8 << (d.f & 3)),
                0x63 => (64, 64),
                0x33 | 0x3b if d.high == 1 => (width, width),
                0x33 | 0x3b if matches!(d.f, 1 | 5) => (width, if word { 5 } else { 6 }),
                0x13 | 0x1b if d.f == 1 => (n.saturating_sub(sh), 0),
                0x13 | 0x1b if d.f == 5 => ((n + sh).min(width), 0),
                0x13 if d.f == 7 => (n.min(64 - d.imm.leading_zeros() as u8), 0),
                0x13 | 0x33 if matches!(d.f, 2 | 3) => (64, 64),
                0x13 | 0x1b | 0x33 | 0x3b => (n, n),
                _ => (0, 0),
            };
            need[d.a] = need[d.a].max(a);
            if accesses(d.op)[1] {
                need[d.b] = need[d.b].max(b);
            }
            live[i] = Live {
                read: [need[d.a], need[d.b]],
                write,
            };
        }
        Self {
            direct: memory::Pages::new(&trace, rom.len() * 4),
            live,
            trace,
            rom,
            final_pc,
        }
    }

    pub(super) fn at(&self, i: usize) -> Decoded {
        self.rom[self.trace.pc[i] as usize]
    }
    pub(super) fn next(&self, i: usize) -> u64 {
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
    pub image_bytes: u32,
    pub chase: bool,
}

pub(super) fn accesses(op: u32) -> [bool; 3] {
    [
        !matches!(op, 0x37 | 0x17 | 0x6f),
        matches!(op, 0x33 | 0x3b | 0x63 | 0x23),
        !matches!(op, 0x63 | 0x23),
    ]
}

fn links(w: &mut Witness) -> &mut Vec<WireLink> {
    &mut w.srel.hotwire.as_mut().unwrap().bindings
}
pub(super) fn hints(t: &mut TableSpec, n: u32) -> u32 {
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

fn dynamic(d: Decoded) -> bool {
    matches!(d.op, 0x63 | 0x67)
}

fn successor(pc: usize, d: Decoded) -> Option<usize> {
    if opcode(d) == 0 {
        return None;
    }
    if dynamic(d) {
        return Some(0);
    }
    if d.op == 0x6f {
        if d.imm & 3 != 0 {
            return None;
        }
        pc.checked_add_signed((d.imm as i64 / 4) as isize)
    } else {
        Some(pc + 1)
    }
}

type Groups = BTreeMap<(usize, usize), Vec<(u32, u32)>>;

struct Control {
    next: u32,
    ends: Vec<usize>,
}

impl Layout {
    // The verifier key already fixes the decoded slots and their order.
    // Pin each leader and (length - 1) together. Interior PCs are implicit,
    // while a branch or JALR must independently produce the next leader.
    fn retire(self, w: &mut Witness, data: &Data, groups: &Groups) -> Result<Control> {
        let mut blocks = Vec::new();
        for (&(pc, len), starts) in groups {
            let end = pc + len - 1;
            for i in pc..end {
                let d = data.rom[i];
                if dynamic(d) || d.op == 0x6f || successor(i, d) != Some(i + 1) {
                    return Err("invalid block interior".into());
                }
            }
            let d = data.rom[end];
            let direct = successor(end, d)
                .filter(|&j| j < 1 << self.pc_bits)
                .ok_or("illegal instruction or successor")?;
            for &(start, _) in starts {
                blocks.push((start as usize, pc, len, (!dynamic(d)).then_some(direct)));
            }
        }
        blocks.sort_unstable_by_key(|b| b.0);
        let n = blocks.len();
        let p = u32::from(self.pc_bits);
        let order = n.next_power_of_two().ilog2().max(1) as u8;
        let step = 2 + 2 * u32::from(order);
        let clock = step + u32::from(order);
        let pc = clock + u32::from(self.time);
        let next = pc + 2 * p;
        let mut t = table("retire", next + p - 2);
        let cycles = pointer(&mut t, 2, order);
        decode_pointer(&mut t, &cycles, step);
        let mut routes = Routes::default();
        let mut ends = Vec::with_capacity(n);
        let mut count = 0;
        for (i, &(start, leader, len, direct)) in blocks.iter().enumerate() {
            assert_eq!(count, start);
            count += len;
            ends.push(count - 1);
            let value = leader as u64 | ((len - 1) as u64) << p;
            routes.push(WireLink::Pin(
                Port(0, i as u32, pc),
                2 * self.pc_bits,
                value,
            ));
            if let Some(j) = direct {
                routes.push(WireLink::Pin(
                    Port(0, i as u32, next),
                    self.pc_bits,
                    j as u64,
                ));
            }
        }
        assert_eq!(count, data.trace.pc.len());
        stream::install(w, t, n, |i, out| {
            let (start, leader, len, _) = blocks[i];
            out.pointer(i as u64, order);
            out.put(i as u64, order.into());
            out.put(start as u64, self.time.into());
            out.put(leader as u64, p as usize);
            out.put((len - 1) as u64, p as usize);
            out.put(data.next(ends[i]), p as usize);
        });
        // Hotwire coverage alone permits permutations. Twist ties the
        // step to the physical row and sums the pinned lengths exactly.
        let unit = vec![(1, 1)];
        let mut length = unit.clone();
        length.extend((0..p).map(|i| (pc + p + i, 1i64 << i)));
        for (name, delta_wires) in [("block_step", unit), ("retirement_index", length)] {
            w.srel.twist_memories.push(TwistMemSpec {
                name: name.into(),
                log_cells: 1,
                block_words: 1,
                accessor_table: 0,
                addr_chunks: vec![OneHotChunkSpec {
                    base_wire: 0,
                    log_width: 1,
                }],
                delta_wires,
            });
        }
        let mut bindings = vec![
            WireLink::Memory(0, step, order),
            WireLink::Memory(1, clock, self.time),
            WireLink::Pin(
                Port(0, n as u32 - 1, clock),
                self.time,
                (count - blocks[n - 1].2) as u64,
            ),
        ];
        bindings.extend(routes.runs);
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![(
                0,
                cycles,
                (pc..pc + p).collect(),
                (next..next + p).collect(),
            )],
            bindings,
            virtual_reads: vec![],
        });
        Ok(Control { next, ends })
    }
}

#[derive(Default)]
struct Block {
    // First cycle and first memory row for each occurrence.
    starts: Vec<(u32, u32)>,
    slots: Vec<kernel::Slot>,
    id: u16,
}

impl Block {
    fn write(&self, layout: Layout, data: &Data, row: usize, out: &mut Row) {
        // Complete an unused part of a column with a satisfying row.
        // Only actual occurrences have incoming or outgoing bindings.
        let (start, _) = *self.starts.get(row).unwrap_or(&self.starts[0]);
        for (i, &slot) in self.slots.iter().enumerate() {
            layout.emit(out, data, start as usize + i, slot);
        }
        for (i, &slot) in self.slots.iter().enumerate() {
            kernel::emit_aux(out, data, start as usize + i, slot);
        }
    }
}

// Recognize literal setup instructions only. Stop tracking a register
// when the loop can change it. This analysis just proposes coefficients:
// the wiring also binds their reaching definitions to these exact values.
fn invariants(data: &Data) -> [Option<u64>; 32] {
    let mut values = [None; 32];
    values[0] = Some(0);
    let mut seen = vec![false; data.rom.len()];
    let mut first = 0;
    for (i, &pc) in data.trace.pc.iter().enumerate() {
        if seen[pc as usize] {
            first = data.trace.pc[..i].iter().position(|&p| p == pc).unwrap();
            break;
        }
        seen[pc as usize] = true;
    }
    for i in 0..data.trace.pc.len() {
        let d = data.at(i);
        if d.rd != 0 {
            values[d.rd] = if i >= first {
                None
            } else {
                match opcode(d) {
                    0x37 => Some(d.imm),
                    0x13 => values[d.a].map(|x| x.wrapping_add(d.imm)),
                    0x1b => values[d.a].map(|x| x.wrapping_add(d.imm) as i32 as u64),
                    0x93 => values[d.a].map(|x| x << (d.imm & 63)),
                    _ => None,
                }
            };
        }
    }
    values[0] = None;
    values
}

struct Batch {
    t: TableSpec,
    rows: usize,
    blocks: Vec<Block>,
}

impl Batch {
    fn install(mut self, w: &mut Witness, layout: Layout, data: &Data, public: Option<Vec<u8>>) {
        kernel::finish(&mut self.t);
        let emit = |row: usize, out: &mut Row| {
            for block in &self.blocks {
                block.write(layout, data, row, out);
            }
            if public.is_some() {
                out.put(data.final_pc, layout.pc_bits.into());
            }
        };
        let stream = stream::Slabs::new(self.rows, &self.t, emit);
        w.with_outputs(self.t, stream, public, 1);
    }
}

// Each maximal straight-line path is a column group. A jump destination
// also starts a block when reached by fall-through. A truncated last
// occurrence gets its own group, so no instruction past n is executed.
fn groups(data: &Data) -> Groups {
    let mut leaders = vec![false; data.rom.len()];
    for i in 1..data.trace.pc.len() {
        if matches!(data.at(i - 1).op, 0x63 | 0x67 | 0x6f)
            || data.trace.pc[i] as usize != data.trace.pc[i - 1] as usize + 1
        {
            leaders[data.trace.pc[i] as usize] = true;
        }
    }
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    let mut mem = 0;
    let mut i = 0;
    while i < data.trace.pc.len() {
        let start = i;
        let first = mem;
        loop {
            mem += u32::from(matches!(data.at(i).op, 3 | 0x23));
            i += 1;
            if i == data.trace.pc.len() || leaders[data.trace.pc[i] as usize] {
                break;
            }
        }
        groups
            .entry((data.trace.pc[start] as usize, i - start))
            .or_default()
            .push((start as u32, first));
    }
    assert_eq!(mem as usize, data.trace.mem.len());
    groups
}

// Cluster consecutive small control-flow blocks by their entire PC
// sequence. In particular, both arms of a conditional form distinct
// paths. Control retirement and branch constraints stay per block.
type Paths = BTreeMap<Vec<u16>, Vec<(u32, u32)>>;
fn paths(data: &Data, groups: Groups) -> Paths {
    let mut paths = Paths::new();
    let mut short = vec![];
    for ((pc, len), starts) in groups {
        if len <= 12
            && starts.len() >= 128
            && !data.rom[pc..pc + len]
                .iter()
                .any(|&d| opcode(d) & 2048 != 0)
        {
            short.extend(starts.into_iter().map(|(cycle, mem)| (cycle, mem, len)));
        } else {
            paths.insert((pc..pc + len).map(|p| p as u16).collect(), starts);
        }
    }
    short.sort_unstable();
    let mut i = 0;
    while i < short.len() {
        let (start, first, n) = short[i];
        let mut end = start as usize + n;
        i += 1;
        while i < short.len()
            && short[i].0 as usize == end
            && end + short[i].2 - start as usize <= 48
            && data.trace.pc[end] != data.trace.pc[short[i - 1].0 as usize]
        {
            end += short[i].2;
            i += 1;
        }
        paths
            .entry(data.trace.pc[start as usize..end].to_vec())
            .or_default()
            .push((start, first));
    }
    paths
}

impl Layout {
    fn compile(
        self,
        data: &Data,
        groups: Groups,
        code: &[u8],
        roms: &mut Vec<ShoutRomSpec>,
        l: &mut Vec<WireLink>,
    ) -> Vec<Batch> {
        let first = memory::first_table(code, data);
        let groups = paths(data, groups);
        let height = groups.values().map(Vec::len).max().unwrap();
        let constants = invariants(data);
        let mut batches = vec![
            Batch {
                t: table("alu_step", 0),
                rows: height,
                blocks: vec![],
            },
            Batch {
                t: public_table("exit", 328 * 8, 0),
                rows: 1,
                blocks: vec![],
            },
        ];
        // Keep rare blocks off the tall loop table. Cluster by frequency
        // while preserving intra-block aliases. Cap the width of very
        // large collections of sparse paths by sharing typed slots.
        // Never choose a schedule based on unexecuted data bytes
        // that happen to decode as products or register shifts.
        let straight = height == 1
            && (data.trace.pc.len() > 4096
                || data.trace.pc.len() >= 256
                    && data
                        .trace
                        .pc
                        .iter()
                        .filter(|&&pc| {
                            let tag = opcode(data.rom[pc as usize]);
                            tag & 2048 != 0 || shift::Shift::new(tag).is_some()
                        })
                        .take(64)
                        .count()
                        == 64);
        let rare = groups.iter().filter(|(_, s)| s.len() * 4 < height);
        let span = rare.clone().map(|(path, _)| path.len()).sum::<usize>();
        let sparse = rare.clone().map(|(_, s)| s.len()).max().unwrap_or(0);
        let shared = span > 2048;
        if !shared && (span >= 64 || sparse > 4) {
            batches.insert(
                1,
                Batch {
                    t: table("alu_sparse", 0),
                    rows: sparse,
                    blocks: vec![],
                },
            );
        }
        for batch in &mut batches {
            kernel::begin(&mut batch.t);
        }
        // Consecutive visits to short loops can keep their live registers
        // in the same ALU row. Every visit still has its own retire row,
        // dynamic target and RAM edges. Never combine across a gap.
        let copies = |path: &[u16], starts: &[(u32, u32)]| {
            let len = path.len();
            if starts.len() * 4 < height || starts.len() < 256 {
                return 1;
            }
            let product = path
                .iter()
                .any(|&pc| opcode(data.rom[pc as usize]) & 2048 != 0);
            let limit = if product {
                if len <= 12 {
                    4
                } else {
                    1
                }
            } else {
                (384 / len).min(8)
            };
            // Cover whole runs, except for the final truncated run.
            (2..=limit.min(starts.len() / 128))
                .rev()
                .find(|&k| {
                    starts
                        .windows(2)
                        .enumerate()
                        .all(|(i, w)| (i + 1) % k == 0 || w[1].0 - w[0].0 == len as u32)
                })
                .unwrap_or(1)
        };
        let hot: Vec<_> = groups
            .iter()
            .filter(|(_, s)| s.len() * 4 >= height)
            .map(|(path, s)| {
                let k = copies(path, s);
                (s.len() / k, path.len() * k)
            })
            .collect();
        // Choose a height from the actual loop frequencies. A short
        // frequent block can occupy several column groups instead of
        // forcing all wide blocks to repeat their last rows as padding.
        let mut cost = BTreeMap::<usize, usize>::new();
        for &(rows, len) in &hot {
            *cost.entry(rows).or_default() += len;
        }
        batches[0].rows = hot
            .iter()
            .map(|&(n, _)| n)
            .min_by_key(|&h| {
                cost.iter()
                    .map(|(&rows, &len)| rows.div_ceil(h) * h * len)
                    .sum::<usize>()
            })
            .unwrap();
        let mut tails = BTreeMap::<_, Vec<_>>::new();
        for (path, starts) in groups {
            let len = path.len();
            if (straight || shared && starts.len() * 4 < height)
                && !memory::actions(
                    &path
                        .iter()
                        .map(|&i| i as usize)
                        .map(|i| (i, data.rom[i], None))
                        .collect::<Vec<_>>(),
                )
                .iter()
                .any(|a| matches!(a, memory::Access::Forward(_) | memory::Access::Dead))
            {
                for (start, mut mem) in starts {
                    for i in 0..len {
                        let d = data.rom[path[i] as usize];
                        let mode = match d.op {
                            0x17 | 0x63 | 0x67 | 0x6f => path[i] as usize,
                            0x13 | 0x1b | 0x37 | 3 | 0x23 => d.imm as usize,
                            _ => 0,
                        };
                        tails
                            .entry((opcode(d), mode))
                            .or_default()
                            .push((start + i as u32, mem));
                        mem += u32::from(matches!(d.op, 3 | 0x23));
                    }
                }
                continue;
            }
            let cold = starts.len() * 4 < height;
            let repeats = copies(&path, &starts);
            let split = starts.len() / repeats * repeats;
            // A truncated final iteration may make the entire preceding
            // loop live at XLEN. Isolate exceptional visits so the common
            // loop can keep narrow words. Only split when the sparse
            // table can absorb the unrolled tail in a few columns.
            let mut packed = Vec::new();
            let mut tail = starts[split..].to_vec();
            let demand = |i: usize| {
                data.live[i..i + len * repeats]
                    .iter()
                    .map(|l| usize::from(l.write))
                    .sum::<usize>()
            };
            let mut ceiling = usize::MAX;
            if !cold && batches[1].rows > 1 && split / repeats >= 128 {
                let mut costs: Vec<_> = starts[..split]
                    .chunks_exact(repeats)
                    .map(|s| demand(s[0].0 as usize))
                    .collect();
                let mid = costs.len() / 2;
                let common = *costs.select_nth_unstable(mid).1;
                let threshold = common + common / 3;
                let rare = costs.iter().filter(|&&c| c > threshold).count();
                if rare * repeats <= 3 * batches[1].rows && rare * 8 < costs.len() {
                    ceiling = threshold;
                }
            }
            for run in starts[..split].chunks_exact(repeats) {
                if ceiling != usize::MAX && demand(run[0].0 as usize) > ceiling {
                    tail.extend_from_slice(run);
                } else {
                    packed.push(run[0]);
                }
            }
            tail.sort_unstable();
            for (index, visits, copies) in
                [(usize::from(cold), &packed[..], repeats), (1, &tail[..], 1)]
            {
                let batch = &mut batches[index];
                let id = first + index as u16;
                for chunk in visits.chunks(batch.rows) {
                    let insns: Vec<_> = path
                        .iter()
                        .map(|&i| i as usize)
                        .cycle()
                        .take(len * copies)
                        .enumerate()
                        .map(|(off, i)| {
                            let d = data.rom[i];
                            let factor = constants[d.b].filter(|&c| {
                                starts.len() >= 32
                                    && chunk.iter().all(|&(start, _)| {
                                        data.live[start as usize + off].read[1] == 64
                                    })
                                    && (matches!(
                                        opcode(d),
                                        0x833 | 0x9b3 | 0x33 | 0x233 | 0x333 | 0x3b3
                                    ) || opcode(d) == 0xab3 && (1..=65535).contains(&c))
                            });
                            (i, d, factor)
                        })
                        .collect();
                    let slots = self.block(&mut batch.t, id, l, roms, code, data, chunk, &insns);
                    batch.blocks.push(Block {
                        starts: chunk.to_vec(),
                        slots,
                        id,
                    });
                }
            }
        }
        if straight && batches[0].blocks.is_empty() {
            batches[0].rows = tails.values().map(Vec::len).max().unwrap().min(256);
        }
        for starts in tails.values_mut() {
            starts.sort_unstable();
            for chunk in starts.chunks(batches[0].rows) {
                let pc = data.trace.pc[chunk[0].0 as usize] as usize;
                // Use distinct ports even if the first instance happens
                // to read the same register twice.
                let d = Decoded {
                    a: 1,
                    b: 2,
                    ..data.rom[pc]
                };
                let d = Decoded {
                    rd: if accesses(d.op)[2] { 3 } else { 0 },
                    ..d
                };
                let slots = self.block(
                    &mut batches[0].t,
                    first,
                    l,
                    roms,
                    code,
                    data,
                    chunk,
                    &[(pc, d, None)],
                );
                batches[0].blocks.push(Block {
                    starts: chunk.to_vec(),
                    slots,
                    id: first,
                });
            }
        }
        batches
    }
}

// Coalesce each independent wire interval in first-use order. A shared
// producer or a backwards edge terminates the run (strides are positive).
#[derive(Default)]
struct Routes {
    index: BTreeMap<(u16, u32, u16, u32, u16, u64), usize>,
    runs: Vec<WireLink>,
}
// A symbolic word lives entirely in one row, even if individual bits
// refer to different slots. Route maximal contiguous runs and literals.
#[derive(Clone, Copy)]
struct Source(u16, u32, Word);
impl Source {
    fn contiguous(Port(id, row, base): Port) -> Self {
        Self(id, row, bits(base))
    }

    fn runs(self, mut visit: impl FnMut(Port, u32, u8)) {
        let Self(id, row, word) = self;
        let mut i = 0;
        while i < 64 {
            let start = i;
            i += 1;
            while i < 64 && word[i] == word[i - 1] + 1 {
                i += 1;
            }
            visit(Port(id, row, word[start]), start as u32, (i - start) as u8);
        }
    }
    fn copy(self, routes: &mut Routes, Port(id, row, base): Port, width: u8) {
        self.runs(|src, off, n| {
            if off < u32::from(width) {
                routes.push(WireLink::Copy(
                    src,
                    Port(id, row, base + off),
                    n.min(width - off as u8).into(),
                ));
            }
        })
    }
    fn pin(self, routes: &mut Routes, value: u64) {
        self.runs(|src, off, n| {
            routes.push(WireLink::Pin(
                src,
                n,
                (value >> off) & (u64::MAX >> (64 - n)),
            ))
        });
    }
}

impl Routes {
    fn push(&mut self, link: WireLink) {
        self.push_at(0, link)
    }

    // Read-only RAM copies share both endpoints
    // across all loads. Separate interleaved runs by the fetching PC.
    fn push_at(&mut self, pc: u64, link: WireLink) {
        use WireLink::*;
        let key = match link {
            Pin(Port(t, _, w), n, v) => (t, w, 0, 0, n.into(), v),
            Copy(Port(t, _, w), Port(u, _, x), n) => (t, w, u, x, n, pc),
            _ => unreachable!(),
        };
        let next = self.runs.len();
        let index = self.index.entry(key).or_insert(next);
        if *index < next {
            let prev = &mut self.runs[*index];
            match (*prev, link) {
                (Pin(a, n, v), Pin(b, ..)) if b.1 > a.1 => {
                    *prev = PinStride(a, n, v, 2, b.1 - a.1);
                    return;
                }
                (PinStride(a, n, v, k, s), Pin(b, ..))
                    if k < u16::MAX && b.1 == a.1 + s * u32::from(k) =>
                {
                    *prev = PinStride(a, n, v, k + 1, s);
                    return;
                }
                (Copy(a, b, n), Copy(c, d, _)) if c.1 > a.1 && d.1 > b.1 => {
                    *prev = CopyStride(a, b, n, 2, c.1 - a.1, d.1 - b.1);
                    return;
                }
                (CopyStride(a, b, n, k, s, t), Copy(c, d, _))
                    if k < u16::MAX
                        && c.1 == a.1 + s * u32::from(k)
                        && d.1 == b.1 + t * u32::from(k) =>
                {
                    *prev = CopyStride(a, b, n, k + 1, s, t);
                    return;
                }
                _ => {}
            }
        }
        *index = next;
        self.runs.push(link);
    }
}

impl Layout {
    fn wire(
        self,
        data: &Data,
        batches: &[Batch],
        code: &[u8],
        control: &Control,
        ram: Option<memory::Ram>,
        zero: Port,
        l: &mut Vec<WireLink>,
    ) -> [Source; 32] {
        let mut order = vec![];
        for batch in batches {
            for block in &batch.blocks {
                for (row, &(cycle, first)) in block.starts.iter().enumerate() {
                    order.push((cycle, first, block, row as u32));
                }
            }
        }
        order.sort_unstable_by_key(|b| b.0);
        let mut regs = [Source::contiguous(zero); 32];
        let mut routes = Routes::default();
        let mut pinned = [false; 32];
        let mut step = 0;
        let mut ordinal = 0;
        let mut cells = memory::Cells::default();
        let mut physical = ram.map_or(0, |r| r.first);
        for (start, mut mem, block, row) in order {
            let port = |wire| Port(block.id, row, wire);
            for (off, slot) in block.slots.iter().enumerate() {
                let cycle = start + off as u32;
                let d = data.at(cycle as usize);
                let pc = data.trace.pc[cycle as usize] as u64;
                if cycle as usize == control.ends[step] {
                    if dynamic(d) {
                        routes.push(WireLink::Copy(
                            port(slot.aux),
                            Port(0, step as u32, control.next),
                            self.pc_bits.into(),
                        ));
                    }
                    step += 1;
                }
                for (j, reg) in [d.a, d.b].into_iter().enumerate() {
                    let width = slot.input[j];
                    if width != 0 {
                        let wire = slot.read[j];
                        let n = data.live[cycle as usize].read[j];
                        regs[reg].copy(&mut routes, port(wire), n);
                        if n < width {
                            routes.push(WireLink::Pin(port(wire + u32::from(n)), width - n, 0));
                        }
                        if n == 64 {
                            regs[reg] = Source::contiguous(port(wire));
                        }
                    }
                }
                if let Some(c) = slot.factor {
                    if !pinned[d.b] {
                        regs[d.b].pin(&mut routes, c);
                        pinned[d.b] = true;
                    }
                }
                if matches!(d.op, 3 | 0x23) {
                    assert_eq!(mem, ordinal);
                    assert_eq!(data.trace.mem[mem as usize].0, cycle);
                    ordinal += 1;
                    mem += 1;
                    if slot.access == memory::Access::Ram {
                        self.route_access(
                            code,
                            data,
                            cycle,
                            pc,
                            port(slot.aux),
                            slot,
                            ram.unwrap(),
                            &mut physical,
                            &mut cells,
                            &mut routes,
                        );
                    }
                }
                if d.rd != 0 {
                    if let Some(output) = slot.result {
                        regs[d.rd] = Source(block.id, row, output);
                    }
                    pinned[d.rd] = false;
                }
            }
        }
        assert_eq!(ordinal as usize, data.trace.mem.len());
        assert_eq!(physical, ram.map_or(0, |r| r.last));
        assert_eq!(step, control.ends.len());
        l.extend(routes.runs);
        regs
    }

    pub(super) fn install(
        self,
        w: &mut Witness,
        data: Data,
        code: &[u8],
        public: Vec<u8>,
    ) -> Result<()> {
        let groups = groups(&data);
        let control = self.retire(w, &data, &groups)?;
        let mut bindings = vec![];
        let mut batches = self.compile(&data, groups, code, &mut w.srel.shout_roms, &mut bindings);
        let ram = memory::ram(w, &data, code, self, &batches)?;
        links(w).extend(bindings);
        let first = w.srel.tables.len() as u16;
        let id = first + batches.len() as u16 - 1;
        let exit = &mut batches.last_mut().unwrap().t;
        let zero = exit.num_wires;
        exit.num_wires += 64;
        for dst in zero..zero + 64 {
            exit.forward_schedule
                .push(BitSliceOp::Xor { dst, a: 0, b: 0 });
        }
        equal(exit, &bits(zero), &[0; 64]);
        let regs = self.wire(
            &data,
            &batches,
            code,
            &control,
            ram,
            Port(id, 0, zero),
            links(w),
        );
        let exit = &mut batches.last_mut().unwrap().t;
        for (i, chunk) in blake3::hash(code).as_bytes().chunks_exact(8).enumerate() {
            equal(
                exit,
                &bits(2 + 64 * i as u32),
                &constant(u64::from_le_bytes(chunk.try_into()?)),
            );
        }
        let pc = hints(exit, self.pc_bits.into());
        links(w).push(WireLink::Copy(
            Port(0, control.ends.len() as u32 - 1, control.next),
            Port(id, 0, pc),
            self.pc_bits.into(),
        ));
        let mut eq = vec![(1, 1, 16)];
        eq.extend((0..self.pc_bits).map(|i| (pc + i as u32, 1, i + 2)));
        eq.extend((0..32).map(|i| (258 + i, -1, i as u8)));
        exit.constraints.push(SparseRow::weighted(eq));
        equal(exit, &bits(290)[..32], &[0; 32]);
        equal(exit, &bits(322), &[0; 64]);
        for (i, reg) in regs.into_iter().enumerate() {
            reg.runs(|src, off, n| {
                links(w).push(WireLink::Copy(
                    src,
                    Port(id, 0, 322 + 64 * i as u32 + off),
                    n.into(),
                ))
            });
        }
        for i in 0..4 {
            let dst = 2370 + 64 * i;
            if let Some(r) = ram.filter(|_| !self.chase) {
                links(w).push(WireLink::Copy(
                    Port(r.id, r.last + i, r.old),
                    Port(id, 0, dst),
                    64,
                ));
            } else {
                equal(exit, &bits(dst), &[0; 64]);
            }
        }
        // A last occurrence with no outgoing data flow may be absent
        // from every route. Keep the canonical layout when existing
        // endpoints already bind the full height (including strides).
        let mut covered = vec![false; batches.len()];
        let mut mark = |Port(t, row, _): Port| {
            if let Some(i) = t.checked_sub(first) {
                let i = usize::from(i);
                covered[i] |= row as usize == batches[i].rows - 1;
            }
        };
        for &link in links(w).iter() {
            match link.instance(link.repetitions() - 1) {
                Some(WireLink::Copy(a, b, _)) => {
                    mark(a);
                    mark(b);
                }
                Some(WireLink::Pin(a, ..)) => mark(a),
                _ => {}
            }
        }
        let mut public = Some(public);
        for (batch, bound) in batches.into_iter().zip(covered) {
            let output = if batch.t.public_ties != 0 {
                public.take()
            } else {
                None
            };
            if !bound {
                let id = u16::try_from(w.srel.tables.len())?;
                let last = u32::try_from(batch.rows - 1)?;
                links(w).push(WireLink::Pin(Port(id, last, 1), 1, 1));
            }
            batch.install(w, self, &data, output);
        }
        Ok(())
    }
}

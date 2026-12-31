//! Every 64-bit cell has two unsigned 32-bit Twist lanes. Their increments
//! are exact differences, so each prefix stays in [0, 2^32) by induction.
use super::*;

fn twist(w: &mut Witness, id: u16, name: &str, addr: Vec<OneHotChunkSpec>, old: u32, new: u32) {
    for j in [0, 32] {
        let index = w.srel.twist_memories.len() as u16;
        let lane = old + j;
        let next = new + j;
        w.srel.twist_memories.push(TwistMemSpec {
            name: if j == 0 {
                name.into()
            } else {
                format!("{name}_hi")
            },
            log_cells: addr.iter().map(|c| c.log_width).sum(),
            block_words: 2,
            accessor_table: id,
            addr_chunks: addr.clone(),
            delta_wires: (0..32)
                .flat_map(|k| [(next + k, 1i64 << k), (lane + k, -(1i64 << k))])
                .collect(),
        });
        links(w).push(WireLink::Memory(index, lane, 32));
    }
}

#[derive(Clone, Copy)]
pub(super) struct Ram {
    pub id: u16,
    pub first: u32,
    pub old: u32,
    pub last: u32,
}

// Only complete immutable cells bypass Twist. The last four image
// bytes may share a cell with writable memory, even for an aligned LD.
pub(super) fn image_cell(code: &[u8], cell: u64) -> bool {
    cell.wrapping_sub(START / 8) < (code.len() / 8) as u64
}

pub(super) fn first_table(code: &[u8], data: &Data) -> u16 {
    1 + u16::from(
        data.trace
            .mem
            .iter()
            .any(|&(_, a, _, _)| !image_cell(code, a)),
    )
}

// Whole 64 KiB pages are disjoint by the checked address prefix.
// For frequently reused small working sets, pin the remaining address
// bits as well and route each byte from its last writer. Sparse, cold
// and public-output pages retain the two-lane Twist representation.
// This is a public execution schedule, including the selected addresses.
#[derive(Default)]
pub(super) struct Pages(u64);

impl Pages {
    pub(super) fn new(trace: &Trace, image: usize) -> Self {
        let mut hits = [0usize; 64];
        let mut words = std::collections::BTreeSet::new();
        let mut unique = [0usize; 64];
        for &(_, a, _, _) in &trace.mem {
            let page = (a >> 13) as usize;
            if page >= 64 || page == 0x30 || (page > 0 && page * 65536 < START as usize + image) {
                continue;
            }
            hits[page] += 1;
            if unique[page] <= 512 && words.insert(a) {
                unique[page] += 1;
            }
        }
        let mut mask = 0;
        for i in 0..64 {
            if hits[i] >= 1024 && unique[i] <= 512 && hits[i] >= 16 * unique[i] {
                mask |= 1u64 << i;
            }
        }
        Self(mask)
    }

    // Addresses beyond the small Twist map always use exact 64-bit
    // equality. No high bits can be silently truncated.
    fn contains(&self, cell: u64) -> bool {
        cell >= 1 << 19 || self.0 >> (cell >> 13) & 1 != 0
    }
}

#[derive(Default)]
pub(super) struct Cells(BTreeMap<u64, Box<[Port; 64]>>);
impl Cells {
    fn access(
        &mut self,
        a: u64,
        width: usize,
        id: u16,
        row: u32,
        slot: &kernel::Slot,
        routes: &mut Routes,
    ) {
        let offset = (a as usize & 7) * 8;
        if let Some(y) = slot.store {
            let cell = self
                .0
                .entry(a >> 3)
                .or_insert_with(|| Box::new([Port(0, 0, 0); 64]));
            for j in 0..width {
                cell[offset + j] = Port(id, row, y[j]);
            }
        } else {
            let Some(cell) = self.0.get(&(a >> 3)) else {
                routes.push(WireLink::Pin(Port(id, row, slot.z), width as u8, 0));
                return;
            };
            let mut j = 0;
            while j < width {
                let start = j;
                let Port(t, r, w) = cell[offset + j];
                j += 1;
                while j < width && cell[offset + j] == Port(t, r, w + (j - start) as u32) {
                    j += 1;
                }
                routes.push(WireLink::Copy(
                    Port(t, r, w),
                    Port(id, row, slot.z + start as u32),
                    (j - start) as u16,
                ));
            }
        }
    }
}

pub(super) fn ram(
    w: &mut Witness,
    data: &Data,
    code: &[u8],
    layout: Layout,
    batches: &[Batch],
) -> Result<Option<Ram>> {
    if first_table(code, data) == 1 {
        return Ok(None);
    }
    let chase = layout.chase;
    let address_bits = layout.address_bits();
    for &(_, a, _, _) in &data.trace.mem {
        if !chase && data.direct.contains(a) {
            continue;
        }
        let v = layout.encode(a);
        let decoded = if chase {
            ((v >> 1) << 48) | 0x1000 | (v & 1)
        } else {
            v
        };
        if v >> address_bits != 0 || decoded != a {
            return Err("address outside guest RAM map".into());
        }
    }
    let mut skipped = vec![false; data.trace.mem.len()];
    for block in batches.iter().flat_map(|b| &b.blocks) {
        for &(_, first) in &block.starts {
            let mut i = first as usize;
            for s in &block.slots {
                if s.access != Access::None {
                    skipped[i] = s.access != Access::Ram || image_cell(code, data.trace.mem[i].1);
                    i += 1;
                }
            }
        }
    }
    let tail = (START + code.len() as u64) >> 3;
    let init = code.len() % 8 != 0 && data.trace.mem.iter().any(|m| m.1 == tail);
    let initial = if init {
        u32::from_le_bytes(code[code.len() - 4..].try_into()?) as u64
    } else {
        0
    };
    let mut final_words = [0; 4];
    let mut accesses = Vec::new();
    // An elided subword store can change the interpreter's old bytes
    // on disjoint accesses to that same cell. Rebuild just those cells.
    let mut repaired = BTreeMap::new();
    for (&(cycle, a, delta, old), skip) in data.trace.mem.iter().zip(skipped) {
        if !chase && data.direct.contains(a) {
            continue;
        }
        let d = data.at(cycle as usize);
        if skip {
            if d.op == 0x23 {
                repaired.entry(a).or_insert(old);
            }
            continue;
        }
        let (old, new) = if let Some(current) = repaired.get_mut(&a) {
            let before = *current;
            if d.op == 0x23 {
                let shift = address(data, cycle as usize) % 8 * 8;
                let mask = (u64::MAX >> (64 - (8 << d.f))) << shift;
                *current = (before & !mask) | (old.wrapping_add(delta) & mask);
            }
            (before, *current)
        } else {
            (old, old.wrapping_add(delta))
        };
        if let Some(x) = final_words.get_mut(a.wrapping_sub(0x300000 / 8) as usize) {
            *x = new;
        }
        accesses.push((a, old, new));
    }
    let first = usize::from(init);
    let last = first + accesses.len();
    let rows = last + if chase { 0 } else { 4 };
    // Twist already increments by NEW - OLD in each 32-bit lane.
    // Do not witness a second wrapping delta or its two carries.
    let old = 2 + 2 * u32::from(address_bits);
    // In a one-bit chunk the second wire is the address bit itself.
    let mut t = table("ram", old + 128 - 2);
    for i in 0..u32::from(address_bits) {
        let base = 2 + i * 2;
        t.onehot_chunks.push(OneHotChunkSpec {
            base_wire: base,
            log_width: 1,
        });
        linear(&mut t, [(base, 1), (base + 1, 1), (1, -1)]);
    }
    let ptr = t.onehot_chunks.clone();
    let pairs = |a: u64| {
        (0..address_bits).fold(0u64, |pairs, k| {
            pairs | (1 << (2 * k + ((a >> k) & 1) as u8))
        })
    };
    let id = w.srel.tables.len() as u16;
    for i in (0..first).chain(last..rows) {
        let (a, v) = if i < first {
            (tail, initial)
        } else {
            (0x300000 / 8 + (i - last) as u64, 0)
        };
        // Initialization sees zero by the Twist prefix rule. Terminal
        // snapshots read the old value before clearing each distinct cell.
        links(w).push(WireLink::Pin(
            Port(id, i as u32, 2),
            2 * address_bits,
            pairs(a),
        ));
        links(w).push(WireLink::Pin(Port(id, i as u32, old + 64), 64, v));
    }
    stream::install(w, t, rows, move |i, out| {
        let (a, old, new) = if i < first {
            (tail, 0, initial)
        } else if i >= last {
            (0x300000 / 8 + (i - last) as u64, final_words[i - last], 0)
        } else {
            accesses[i - first]
        };
        out.put(pairs(layout.encode(a)), 2 * usize::from(address_bits));
        out.put(old, 64);
        out.put(new, 64);
    });
    twist(w, id, "ram", ptr, old, old + 64);
    Ok(Some(Ram {
        id,
        first: first as u32,
        last: last as u32,
        old,
    }))
}

impl Layout {
    pub(super) fn address_bits(self) -> u8 {
        if self.chase {
            14
        } else {
            19
        }
    }

    fn encode(self, a: u64) -> u64 {
        if self.chase {
            ((a >> 48) << 1) | (a & 1)
        } else {
            a
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) enum Access {
    #[default]
    None,
    Ram,
    Image {
        base: u64,
        bits: u8,
    },
    Forward(usize),
    Dead,
}

pub(super) fn address(data: &Data, i: usize) -> u64 {
    data.trace.operands[i][0].wrapping_add(data.at(i).imm)
}

// Track a single origin at a time. Offsets are modulo 2^64, including
// through SP adjustments. A fresh definition never inherits an origin
// just because the interpreter happened to observe the same value.
pub(super) fn actions(insns: &[(usize, Decoded, Option<u64>)]) -> Vec<Access> {
    let mut result = vec![Access::None; insns.len()];
    let mut bases = std::array::from_fn::<_, 32, _>(|i| (i, 0u64));
    let mut pending: BTreeMap<u64, (u64, usize, bool)> = BTreeMap::new();
    let mut origin = 0;
    for (i, &(pc, d, _)) in insns.iter().enumerate() {
        let (base, offset) = bases[d.a];
        let off = offset.wrapping_add(d.imm);
        if matches!(d.op, 3 | 0x23) {
            let n = 1u64 << (d.f & 3);
            result[i] = Access::Ram;
            if d.op == 0x23 {
                if base != origin {
                    pending.clear();
                    origin = base;
                }
                if let Some(&(size, prev, false)) = pending.get(&off) {
                    if size == n {
                        result[prev] = Access::Dead;
                    }
                }
                pending.retain(|&start, (size, _, _)| {
                    start.wrapping_sub(off) >= n && off.wrapping_sub(start) >= *size
                });
                pending.insert(off, (n, i, false));
            } else {
                for (&start, &mut (size, prev, ref mut observed)) in &mut pending {
                    if base != origin
                        || start.wrapping_sub(off) < n
                        || off.wrapping_sub(start) < size
                    {
                        *observed = true;
                        // A naturally aligned wider store also proves alignment
                        // for a narrower read at that same byte address.
                        if base == origin && start == off && size >= n {
                            result[i] = Access::Forward(prev);
                        }
                    }
                }
            }
        }
        if d.rd != 0 {
            bases[d.rd] = match opcode(d) {
                0x13 => (base, off),
                0x33 if d.b == 0 => bases[d.a],
                0x33 if d.a == 0 => bases[d.b],
                0x37 => (0, d.imm),
                0x17 => (0, (START + 4 * pc as u64).wrapping_add(d.imm)),
                _ => (32 + i, 0),
            };
        }
    }
    result
}

fn value(code: &[u8], addr: u64, log: u32) -> u64 {
    let off = (addr - START) as usize;
    let mut v = [0; 8];
    v[..1 << log].copy_from_slice(&code[off..off + (1 << log)]);
    u64::from_le_bytes(v)
}

// Gather only the bits that cannot be read from literals or the
// address digits. The same packing is used by the key and the stream.
pub(super) fn gather(value: u64, mut mask: u64) -> u64 {
    if mask & mask.wrapping_add(1) == 0 {
        return value & mask;
    }
    let mut out = 0;
    let mut j = 0;
    while mask != 0 {
        out |= ((value >> mask.trailing_zeros()) & 1) << j;
        mask &= mask - 1;
        j += 1;
    }
    out
}

// The schedule proposes a window. A full-width equation checks the
// effective address against base + index * width. No padded address
// is permitted: the last column certifies membership when necessary.
pub(super) fn image_port(
    t: &mut TableSpec,
    id: u16,
    code: &[u8],
    data: &Data,
    starts: &[(u32, u32)],
    off: usize,
    slot: &mut kernel::Slot,
    log: u32,
    roms: &mut Vec<ShoutRomSpec>,
    links: &mut Vec<WireLink>,
) -> Option<Word> {
    let mut base = u64::MAX;
    let mut end = 0;
    for &(start, _) in starts {
        let addr = address(data, start as usize + off);
        if !image_cell(code, addr >> 3) {
            return None;
        }
        base = base.min(addr);
        end = end.max(addr);
    }
    if base == end {
        slot.access = Access::Image { base, bits: 0 };
        return Some(constant(value(code, base, log)));
    }
    let bits = (((end - base) >> log) + 1)
        .next_power_of_two()
        .ilog2()
        .max(2) as u8;
    slot.access = Access::Image { base, bits };
    let index = roms.len() as u16;
    let count = 1usize << bits;
    let valid = count.min(((START + code.len() as u64 - base) >> log) as usize);
    let entries: Vec<_> = (0..valid)
        .map(|i| value(code, base + ((i as u64) << log), log))
        .collect();
    // Compare complete bit columns over the *whole* valid window, not
    // just the indices visited. A column equal to a digit (or its
    // complement) needs no new value wire at all.
    let mut out = constant(entries[0]);
    let mut mask = entries.iter().fold(0u64, |v, &x| v | (entries[0] ^ x));
    let mut aliases = vec![mask; bits as usize];
    for (i, &v) in entries.iter().enumerate() {
        for (j, alias) in aliases.iter_mut().enumerate() {
            *alias &= (entries[0] ^ v) ^ u64::MAX.wrapping_mul((i >> j & 1 == 0) as u64);
        }
    }
    for &alias in &aliases {
        mask &= !alias;
    }
    slot.rom_mask = mask;
    slot.width = mask.count_ones();
    if mask != 0 {
        slot.z = hints(t, slot.width);
    }
    slot.aux = hints(t, 2 * u32::from(bits));
    let mut w = slot.z;
    for (i, b) in out.iter_mut().enumerate() {
        if mask >> i & 1 != 0 {
            *b = w;
            w += 1;
        } else if let Some(j) = aliases.iter().position(|a| a >> i & 1 != 0) {
            *b = slot.aux + 2 * j as u32 + 1 - *b;
        }
    }
    let mut addr_chunks = vec![];
    for i in 0..u32::from(bits) {
        let c = OneHotChunkSpec {
            base_wire: slot.aux + 2 * i,
            log_width: 1,
        };
        t.onehot_chunks.push(c.clone());
        addr_chunks.push(c);
    }
    let mut value_cols = vec![];
    for bit in (0..slot.width).step_by(32) {
        let mut col: Vec<_> = entries
            .iter()
            .map(|&v| (gather(v, mask) >> bit) as u32 as i64)
            .collect();
        col.resize(count, 0);
        links.push(WireLink::Rom(
            index,
            value_cols.len() as u16,
            slot.z + bit,
            (slot.width - bit).min(32) as u8,
        ));
        value_cols.push(col);
    }
    if valid < count {
        links.push(WireLink::Rom(index, value_cols.len() as u16, 1, 1));
        value_cols.push((0..count).map(|j| i64::from(j < valid)).collect());
    }
    if value_cols.is_empty() {
        return Some(out);
    }
    roms.push(ShoutRomSpec {
        name: format!("image_rodata_{index}"),
        log_entries: bits,
        value_cols,
        reader_table: id,
        addr_chunks,
        virtual_out_id: index,
    });
    Some(out)
}

impl Layout {
    pub(super) fn check_address(self, t: &mut TableSpec, s: &kernel::Slot, d: Decoded, x: Word) {
        let log = (d.f & 3) as usize;
        let mut target = [0; 64];
        let mut imm = d.imm;
        match s.access {
            Access::Image { base, bits } => {
                imm = imm.wrapping_sub(base);
                for i in 0..u32::from(bits) {
                    target[log + i as usize] = s.aux + 2 * i + 1;
                }
            }
            Access::Ram => {
                let width = s.address_bits as usize;
                if self.chase {
                    target[3] = s.aux;
                    target[15] = 1;
                    target[51..].copy_from_slice(&bits(s.aux + 1)[..13]);
                } else {
                    target[3..3 + width].copy_from_slice(&bits(s.aux)[..width]);
                }
                target[log..3].copy_from_slice(&bits(s.aux + width as u32)[..3 - log]);
            }
            _ => unreachable!(),
        }
        arithmetic(t, x, constant(imm), 0, false, Some(target), false);
    }

    pub(super) fn emit_access(self, out: &mut Row, s: kernel::Slot, d: Decoded, x: u64) {
        let addr = x.wrapping_add(d.imm);
        let log = d.f & 3;
        match s.access {
            Access::Image { base, bits } => {
                let index = (addr - base) >> log;
                for i in 0..bits {
                    out.select((index >> i & 1) as usize, 2);
                }
            }
            Access::Ram => {
                out.put(self.encode(addr >> 3), s.address_bits.into());
                if log < 3 {
                    out.put((addr & 7) >> log, (3 - log) as usize);
                }
            }
            _ => {}
        }
    }
}

impl Layout {
    // The public schedule fixes a natural byte lane. Bind it to the
    // checked effective address, then copy only the selected interval.
    // The prefix pin excludes every image cell from the mutable path.
    pub(super) fn route_access(
        self,
        code: &[u8],
        data: &Data,
        cycle: u32,
        pc: u64,
        Port(id, row, addr): Port,
        s: &kernel::Slot,
        ram: Ram,
        physical: &mut u32,
        cells: &mut Cells,
        routes: &mut Routes,
    ) {
        let d = data.at(cycle as usize);
        let a = address(data, cycle as usize);
        let log = d.f & 3;
        let width = 8 << log;
        let offset = (a as u32 & 7) * 8;
        let bits = u32::from(s.address_bits);
        let port = |w| Port(id, row, w);
        if log < 3 {
            routes.push(WireLink::Pin(
                port(addr + bits),
                (3 - log) as u8,
                (a & 7) >> log,
            ));
        }
        if !self.chase {
            if data.direct.contains(a >> 3) {
                routes.push(WireLink::Pin(port(addr), s.address_bits, a >> 3));
                cells.access(a, width as usize, id, row, s, routes);
                return;
            }
            let last = START + u64::from(self.image_bytes);
            let cut = if a >> 16 == 0 || (a & !65535) >= last {
                13
            } else {
                0
            };
            routes.push(WireLink::Pin(
                port(addr + cut),
                (bits - cut) as u8,
                a >> (cut + 3),
            ));
            // A single slot may alternate between image and mutable
            // reads. Its image rows pin the exact address and binary value.
            if image_cell(code, a >> 3) {
                assert_eq!(d.op, 3);
                routes.push(WireLink::Pin(port(s.z), width as u8, value(code, a, log)));
                return;
            }
            assert!(d.op == 3 || !(START..last).contains(&a));
        }
        let r = *physical;
        *physical += 1;
        let cell = |off| Port(ram.id, r, ram.old + off);
        for k in 0..u32::from(self.address_bits()) {
            routes.push(WireLink::Copy(
                port(addr + k),
                Port(ram.id, r, 3 + 2 * k),
                1,
            ));
        }
        if d.op == 3 {
            routes.push(WireLink::Copy(cell(offset), port(s.z), width as u16));
            routes.push_at(pc, WireLink::Copy(cell(0), cell(64), 64));
        } else {
            Source(id, row, s.store.unwrap()).runs(|src, off, n| {
                if off < width {
                    routes.push_at(
                        addr.into(),
                        WireLink::Copy(
                            src,
                            cell(64 + offset + off),
                            u32::from(n).min(width - off) as u16,
                        ),
                    );
                }
            });
            for (start, end) in [(0, offset), (offset + width, 64)] {
                if end > start {
                    routes.push_at(
                        pc,
                        WireLink::Copy(cell(start), cell(64 + start), (end - start) as u16),
                    );
                }
            }
        }
    }
}

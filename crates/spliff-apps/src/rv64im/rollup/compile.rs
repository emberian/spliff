//! Specialize the immutable image, never a concrete trace. A bit is either
//! 0/1 or an SSA definition. Branches, indirect jumps and mutable addresses
//! must be static. Unsupported instructions and data-dependent control fail
//! during key construction. Only the public height may index read-only data.
use super::*;
use std::array::from_fn;

type Word = [u32; 64];
fn constant(x: u64) -> Word {
    from_fn(|i| (x >> i & 1) as u32)
}
fn literal(x: Word) -> Option<u64> {
    x.iter()
        .all(|&b| b <= 1)
        .then(|| x.iter().rev().fold(0, |v, &b| v * 2 + b as u64))
}

enum Gate {
    Logic(u32, u32, u32), // funct3, lhs, rhs
    Add(Box<[[u32; 32]; 2]>, u32),
}
struct Program {
    next: u32,
    gates: Vec<(u32, Gate)>,
}
impl Program {
    fn gate(&mut self, op: Gate, n: u32) -> u32 {
        let base = self.next;
        self.next += n;
        self.gates.push((base, op));
        base
    }
    fn logic(&mut self, op: u32, a: Word, b: Word) -> Word {
        from_fn(|i| {
            let (x, y) = (a[i].min(b[i]), a[i].max(b[i]));
            match op {
                4 if x == y => 0,
                6 if x == 1 => 1,
                7 if x == 0 => 0,
                _ if x == 0 || x == y || (op == 7 && x == 1) => y,
                _ => self.gate(Gate::Logic(op, x, y), 1),
            }
        })
    }
    fn add(&mut self, x: Word, mut y: Word, sub: bool) -> Word {
        if let (Some(a), Some(b)) = (literal(x), literal(y)) {
            return constant(if sub {
                a.wrapping_sub(b)
            } else {
                a.wrapping_add(b)
            });
        }
        if !sub && (0..64).all(|i| x[i] == 0 || y[i] == 0) {
            return from_fn(|i| x[i].max(y[i]));
        }
        if sub {
            y = self.logic(4, y, constant(!0));
        }
        let mut carry = sub as u32;
        let mut z = [0; 64];
        for i in [0, 32] {
            let a = x[i..i + 32].try_into().unwrap();
            let b = y[i..i + 32].try_into().unwrap();
            let base = self.gate(Gate::Add(Box::new([a, b]), carry), 33);
            for j in 0..32 {
                z[i + j] = base + j as u32;
            }
            carry = base + 32;
        }
        z
    }

    // Drop dead high halves (notably ADD followed by word shifts or SW).
    // Each live addition has a single integer equation and one carry bit.
    fn lower(self, t: &mut TableSpec, roots: &[u32]) -> Vec<u32> {
        let mut live = vec![false; self.next as usize];
        for &w in roots {
            live[w as usize] = true;
        }
        for (dst, gate) in self.gates.iter().rev() {
            let p = *dst as usize;
            match gate {
                Gate::Logic(_, a, b) if live[p] => {
                    live[*a as usize] = true;
                    live[*b as usize] = true;
                }
                Gate::Add(ab, cin) if live[p..p + 33].contains(&true) => {
                    live[p] = true;
                    live[*cin as usize] = true;
                    for &w in ab.iter().flatten() {
                        live[w as usize] = true;
                    }
                }
                _ => (),
            }
        }
        let mut map: Vec<_> = (0..self.next).collect();
        for (dst, gate) in self.gates {
            let p = dst as usize;
            if !live[p] {
                continue;
            }
            let w = t.num_wires;
            map[p] = w;
            match gate {
                Gate::Logic(op, a, b) => {
                    let (a, b) = (map[a as usize], map[b as usize]);
                    t.num_wires += 1;
                    match op {
                        4 if a == 1 => {
                            t.forward_schedule.push(BitSliceOp::Not { dst: w, a: b });
                            linear(t, [(w, 1), (b, 1), (1, -1)]);
                        }
                        4 => {
                            t.num_wires += 1;
                            t.forward_schedule
                                .push(BitSliceOp::And { dst: w + 1, a, b });
                            t.forward_schedule.push(BitSliceOp::Xor { dst: w, a, b });
                            // Booleanity of w forces w+1 to equal a AND b.
                            linear(t, [(w, 1), (w + 1, 2), (a, -1), (b, -1)]);
                        }
                        6 => {
                            t.forward_schedule
                                .push(BitSliceOp::Maj3 { dst: w, a, b, c: 1 });
                            t.constraints.push(SparseRow::product(
                                vec![(a, 1), (b, 1), (w, -1)],
                                a,
                                b,
                            ));
                        }
                        7 => {
                            t.forward_schedule.push(BitSliceOp::And { dst: w, a, b });
                            t.constraints.push(SparseRow::product(vec![(w, 1)], a, b));
                        }
                        _ => unreachable!(),
                    }
                }
                Gate::Add(ab, cin) => {
                    t.num_wires += 33;
                    let mut c = map[cin as usize];
                    let mut terms = vec![(c, 1, 0), (w + 32, -1, 32)];
                    for i in 0..32 {
                        let [a, b] = [map[ab[0][i] as usize], map[ab[1][i] as usize]];
                        let z = w + i as u32;
                        map[p + i] = z;
                        t.forward_schedule.push(BitSliceOp::SkipAdd {
                            dst_lo: z,
                            dst_hi: w + 32,
                            inputs: [a, a, b, b, c, c, 0],
                        });
                        c = w + 32;
                        terms.extend([(a, 1, i as u8), (b, 1, i as u8), (z, -1, i as u8)]);
                    }
                    map[p + 32] = c;
                    t.constraints.push(SparseRow::weighted(terms));
                }
            }
        }
        roots.iter().map(|&x| map[x as usize]).collect()
    }
}

fn load(cell: Word, addr: u64, width: usize, signed: bool) -> Word {
    let offset = (addr as usize & 7) * 8;
    from_fn(|i| {
        if i < width {
            cell[offset + i]
        } else if signed {
            cell[offset + width - 1]
        } else {
            0
        }
    })
}
fn store(ram: &mut HashMap<u64, Word>, addr: u64, data: &[u32]) {
    let offset = (addr as usize & 7) * 8;
    ram.entry(addr & !7).or_insert([0; 64])[offset..offset + data.len()].copy_from_slice(data);
}

pub(super) struct Image {
    pub table: TableSpec,
    pub cycles: Vec<OneHotChunkSpec>,
    pub rom: ShoutRomSpec,
    pub balances: [[[u32; 32]; 2]; 2],
    pub pcs: Vec<u16>,
}

pub(super) fn image(blocks: usize) -> Result<Image> {
    let bits = blocks.next_power_of_two().ilog2().max(2) as u8;
    let mut t = table("rv64im_block", 0);
    t.public_ties = 25 * 32;
    t.num_wires += t.public_ties;
    let private = t.num_wires;
    // The last 12 hints are the dynamic LWU result. The Shout port
    // constrains the entire limb to the indexed word from this binary.
    t.num_hints = 12 * 32 + CAP_BITS;
    for hint_idx in 0..t.num_hints {
        t.forward_schedule.push(BitSliceOp::Hint {
            dst: t.num_wires,
            hint_idx,
        });
        t.num_wires += 1;
    }
    let height = 2 + 24 * 32;
    // Public height supplies both the Shout address and Hotwire clock
    // without additional hints. Use two binary chunks for the low digit.
    let mut cycles = Vec::new();
    for i in 0..u32::from(bits) {
        let bit = height + i;
        let base = t.num_wires;
        t.num_wires += 2;
        t.forward_schedule
            .push(BitSliceOp::Not { dst: base, a: bit });
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: base + 1,
            a: bit,
            b: 0,
        });
        linear(&mut t, [(bit, 1), (base + 1, -1)]);
        cycles.extend(pointer(&mut t, base, 1));
    }
    linear(
        &mut t,
        (height + u32::from(bits)..height + 32).map(|i| (i, 1)),
    );
    let mut ram = HashMap::new();
    for (i, chunk) in CODE.chunks_exact(8).enumerate() {
        ram.insert(
            START + 8 * i as u64,
            constant(u64::from_le_bytes(chunk.try_into().unwrap())),
        );
    }
    for i in 0..21 {
        let base = match i {
            0..=7 => 2 + 32 * i,
            8..=19 => private + 32 * (i - 8),
            _ => height,
        };
        store(
            &mut ram,
            INPUT + 4 * i as u64,
            &from_fn::<_, 32, _>(|j| base + j as u32),
        );
    }
    let mut pc = START;
    let mut regs = [[0; 64]; 32];
    let mut pcs = Vec::new();
    let mut rom = None;
    let mut g = Program {
        next: t.num_wires,
        gates: vec![],
    };
    loop {
        let i = pc.checked_sub(START).ok_or("bad instruction address")? as usize;
        if i % 4 != 0 || pcs.len() >= 100_000 {
            return Err("invalid guest control flow".into());
        }
        let inst = u32::from_le_bytes(
            CODE.get(i..i + 4)
                .ok_or("fetch outside image")?
                .try_into()?,
        );
        if inst == 0x73 {
            break;
        }
        pcs.push((i / 4) as u16);
        let Decoded {
            op,
            rd,
            a,
            b,
            imm,
            f,
            high,
        } = decode(inst);
        let (x, y) = (regs[a], regs[b]);
        let mut next = pc + 4;
        let val = match op {
            0x37 => constant(imm),
            0x17 => constant(pc.wrapping_add(imm)),
            0x6f => {
                next = pc.wrapping_add(imm);
                constant(pc + 4)
            }
            0x67 if f == 0 => {
                next = literal(x).ok_or("dynamic jump")?.wrapping_add(imm) & !1;
                constant(pc + 4)
            }
            0x63 if f <= 1 => {
                let equal =
                    literal(x).ok_or("dynamic branch")? == literal(y).ok_or("dynamic branch")?;
                if equal == (f == 0) {
                    next = pc.wrapping_add(imm);
                }
                constant(0)
            }
            0x03 | 0x23 if f < 7 && (op == 3 || f < 4) => {
                let width = 8 << (f & 3);
                if let Some(base) = literal(x) {
                    let addr = base.wrapping_add(imm);
                    if addr % (width / 8) as u64 != 0 {
                        return Err("misaligned access".into());
                    }
                    if op == 0x23 {
                        if (START..START + CODE.len() as u64).contains(&addr) {
                            return Err("write to ROM".into());
                        }
                        store(&mut ram, addr, &y[..width]);
                        constant(0)
                    } else {
                        load(
                            *ram.get(&(addr & !7)).unwrap_or(&[0; 64]),
                            addr,
                            width,
                            f < 4,
                        )
                    }
                } else {
                    // LWU indexed by the bottom two height bits.
                    let mut base = x;
                    if op != 3
                        || f != 6
                        || imm != 0
                        || base[2..4] != [height, height + 1]
                        || rom.is_some()
                    {
                        return Err("unsupported dynamic RAM access".into());
                    }
                    base[2..4].fill(0);
                    let addr = literal(base).ok_or("dynamic ROM base")?;
                    let offset = addr.checked_sub(START).ok_or("ROM outside image")? as usize;
                    if offset % 16 != 0 {
                        return Err("misaligned ROM".into());
                    }
                    let data = CODE.get(offset..offset + 16).ok_or("ROM outside image")?;
                    let col: Vec<_> = data
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect();
                    if col.iter().any(|&x| x >= 1 << CAP_BITS) {
                        return Err("cap exceeds limb".into());
                    }
                    let mut value = [0; 64];
                    for j in 0..CAP_BITS {
                        value[j as usize] = private + 384 + j;
                    }
                    rom = Some(ShoutRomSpec {
                        name: "limit".into(),
                        log_entries: 2,
                        value_cols: vec![col],
                        reader_table: 0,
                        addr_chunks: cycles[..2].to_vec(),
                        virtual_out_id: 0,
                    });
                    value
                }
            }
            0x13 | 0x1b | 0x33 => {
                let rhs = if op == 0x33 { y } else { constant(imm) };
                let mut v = match f {
                    0 if op != 0x33 || matches!(high, 0 | 32) => {
                        g.add(x, rhs, op == 0x33 && high == 32)
                    }
                    1 if op == 0x13 && high < 2 => {
                        let s = (imm & 63) as usize;
                        from_fn(|j| if j < s { 0 } else { x[j - s] })
                    }
                    5 if op == 0x13 && high < 2 || op == 0x1b && high == 0 => {
                        let w = if op == 0x1b { 32 } else { 64 };
                        let s = (imm & (w - 1)) as usize;
                        from_fn(|j| if j + s < w as usize { x[j + s] } else { 0 })
                    }
                    4 | 6 | 7 if op == 0x13 || op == 0x33 && high == 0 => g.logic(f, x, rhs),
                    _ => return Err(format!("unsupported instruction {inst:08x} at {pc:x}").into()),
                };
                if op == 0x1b {
                    let sign = v[31];
                    v[32..].fill(sign);
                }
                v
            }
            _ => return Err(format!("unsupported instruction {inst:08x} at {pc:x}").into()),
        };
        if rd != 0 {
            regs[rd] = val;
        }
        pc = next;
    }
    let mut roots = regs[10].to_vec();
    for j in 0..27 {
        let addr = OUTPUT + j * 4;
        roots.extend(
            &load(
                *ram.get(&(addr & !7)).ok_or("missing public output")?,
                addr,
                32,
                false,
            )[..32],
        );
    }
    let roots = g.lower(&mut t, &roots);
    // Success at ECALL plus all 100 public output bytes, in guest order.
    for &bit in &roots[..64] {
        linear(&mut t, [(bit, 1)]);
    }
    for (i, &bit) in roots[64..64 + 800].iter().enumerate() {
        if bit != 2 + i as u32 {
            linear(&mut t, [(bit, 1), (2 + i as u32, -1)]);
        }
    }
    let balances = from_fn(|i| {
        [
            from_fn(|j| private + 256 + (32 * i + j) as u32),
            from_fn(|j| roots[64 + 800 + 32 * i + j]),
        ]
    });
    Ok(Image {
        table: t,
        cycles,
        rom: rom.ok_or("missing ROM read")?,
        balances,
        pcs,
    })
}

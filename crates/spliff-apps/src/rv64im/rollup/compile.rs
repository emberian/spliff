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

    // Success requires every bit of a0 to be zero. Propagate that
    // requirement through ORs. A zero XOR is simply an equality.
    fn success(&self, status: Word) -> Vec<(u32, u32)> {
        let mut zero = vec![false; self.next as usize];
        for w in status {
            zero[w as usize] = true;
        }
        let mut equal = Vec::new();
        for &(dst, ref gate) in self.gates.iter().rev() {
            if !zero[dst as usize] {
                continue;
            }
            match *gate {
                Gate::Logic(6, x, y) => {
                    zero[dst as usize] = false;
                    zero[x as usize] = true;
                    zero[y as usize] = true;
                }
                Gate::Logic(4, x, y) => {
                    zero[dst as usize] = false;
                    equal.push((x, y));
                }
                _ => {}
            }
        }
        equal.extend(
            zero.into_iter()
                .enumerate()
                .skip(1)
                .filter_map(|(w, z)| z.then_some((w as u32, 0))),
        );
        equal
    }

    // Count only live consumers. A complete single-use low sum can
    // feed a three-input addition when neither carry escapes. The
    // intermediate sum then lives only in the forward schedule.
    fn lower(self, t: &mut TableSpec, roots: &[u32]) -> Vec<u32> {
        let mut uses = vec![0u32; self.next as usize];
        for &w in roots {
            uses[w as usize] += 1;
        }
        let mut sums = HashMap::new();
        let mut live = vec![false; self.gates.len()];
        for (k, (dst, gate)) in self.gates.iter().enumerate().rev() {
            let p = *dst as usize;
            match gate {
                Gate::Logic(_, a, b) if uses[p] != 0 => {
                    uses[*a as usize] += 1;
                    uses[*b as usize] += 1;
                }
                Gate::Add(ab, cin) if uses[p..p + 33].iter().any(|&u| u != 0) => {
                    if *cin == 0 && uses[p + 32] == 0 {
                        sums.insert(*dst, k);
                    }
                    uses[*cin as usize] += 1;
                    for &w in ab.iter().flatten() {
                        uses[w as usize] += 1;
                    }
                }
                _ => continue,
            }
            live[k] = true;
        }
        let mut fused = HashMap::new();
        for (k, (dst, gate)) in self.gates.iter().enumerate() {
            let Gate::Add(ab, _) = gate else { continue };
            if !sums.contains_key(dst) {
                continue;
            }
            for (j, input) in ab.iter().enumerate() {
                let first = input[0];
                let Some(&inner) = sums.get(&first) else {
                    continue;
                };
                if fused.contains_key(&inner)
                    || !input
                        .iter()
                        .enumerate()
                        .all(|(i, &w)| w == first + i as u32 && uses[w as usize] == 1)
                {
                    continue;
                }
                let Gate::Add(pair, _) = &self.gates[inner].1 else {
                    unreachable!()
                };
                fused.insert(k, [pair[0], pair[1], ab[1 - j]]);
                live[inner] = false;
                break;
            }
        }
        let mut map: Vec<_> = (0..self.next).collect();
        for (k, (dst, gate)) in self.gates.into_iter().enumerate() {
            if !live[k] {
                continue;
            }
            let p = dst as usize;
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
                            t.forward_schedule.push(BitSliceOp::SkipAdd {
                                dst_lo: w,
                                dst_hi: w + 1,
                                inputs: [a, a, b, b, 0, 0, 0],
                            });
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
                    let three = fused.get(&k);
                    let inputs = three.map_or(&ab[..], |words| &words[..]);
                    t.num_wires += 32 + (inputs.len() - 1) as u32;
                    let mut terms = vec![(map[cin as usize], 1, 0), (w + 32, -1, 32)];
                    let mut carries = [map[cin as usize], 0];
                    for i in 0..32 {
                        let z = w + i as u32;
                        map[p + i] = z;
                        let mut a = map[inputs[0][i] as usize];
                        terms.extend([(a, 1, i as u8), (z, -1, i as u8)]);
                        for (j, word) in inputs[1..].iter().enumerate() {
                            let b = map[word[i] as usize];
                            let c = carries[j];
                            carries[j] = w + 32 + j as u32;
                            t.forward_schedule.push(BitSliceOp::SkipAdd {
                                dst_lo: z,
                                dst_hi: carries[j],
                                inputs: [a, a, b, b, c, c, 0],
                            });
                            terms.push((b, 1, i as u8));
                            a = z;
                        }
                    }
                    map[p + 32] = w + 32;
                    if three.is_some() {
                        // Encode the two overflows as a unique binary
                        // count, even when exactly one adder overflowed.
                        let [a, b] = carries;
                        t.forward_schedule.push(BitSliceOp::SkipAdd {
                            dst_lo: a,
                            dst_hi: b,
                            inputs: [a, a, b, b, 0, 0, 0],
                        });
                        terms.push((b, -1, 33));
                    }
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
    // The last 12 hints are the dynamic LWU result. The Shout port
    // constrains the entire limb to the indexed word from this binary.
    let mut t = public_table("rv64im_block", 25 * 32, 12 * 32 + CAP_BITS);
    let private = 2 + t.public_ties;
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
    for (i, chunk) in CODE.chunks(8).enumerate() {
        let mut cell = [0; 8];
        cell[..chunk.len()].copy_from_slice(chunk);
        ram.insert(START + 8 * i as u64, constant(u64::from_le_bytes(cell)));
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
        let i = usize::try_from(pc.checked_sub(START).ok_or("bad instruction address")?)?;
        if i % 4 != 0 || pcs.len() >= 100_000 {
            return Err("invalid guest control flow".into());
        }
        let inst = u32::from_le_bytes(
            CODE.get(i..)
                .and_then(|tail| tail.get(..4))
                .ok_or("fetch outside image")?
                .try_into()?,
        );
        if inst == 0x73 {
            break;
        }
        pcs.push(u16::try_from(i / 4)?);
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
                    let offset =
                        usize::try_from(addr.checked_sub(START).ok_or("ROM outside image")?)?;
                    if offset % 16 != 0 {
                        return Err("misaligned ROM".into());
                    }
                    let data = CODE
                        .get(offset..)
                        .and_then(|tail| tail.get(..16))
                        .ok_or("ROM outside image")?;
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
    let status = g.success(regs[10]);
    let mut roots = Vec::with_capacity(27 * 32 + 2 * status.len());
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
    roots.extend(status.into_iter().flat_map(|(x, y)| [x, y]));
    let roots = g.lower(&mut t, &roots);
    for pair in roots[27 * 32..].chunks_exact(2) {
        linear(&mut t, [(pair[0], 1), (pair[1], -1)]);
    }
    gates::equal(&mut t, &roots[..800], &(2..802).collect::<Vec<_>>());
    let balances = from_fn(|i| {
        [
            from_fn(|j| private + 256 + (32 * i + j) as u32),
            from_fn(|j| roots[800 + 32 * i + j]),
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

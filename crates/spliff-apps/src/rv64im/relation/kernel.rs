//! Specialize only the opcode and one small constant: the subword lane
//! of a memory access, or the amount of an immediate shift. The ROM tag
//! and the effective address or immediate must select that exact
//! instruction on every row.
use super::*;
use std::array::from_fn;

/// Shifts by a register amount. Only these use the byte table.
pub(super) fn is_byte(tag: u32) -> bool {
    matches!(tag & 127, 0x33 | 0x3b) && tag & 2048 == 0 && matches!(tag >> 7 & 7, 1 | 5)
}
/// SLLI, SRLI, SRAI and their word forms. One kernel per shift amount.
pub(super) fn is_constant_shift(tag: u32) -> bool {
    matches!(tag & 127, 0x13 | 0x1b) && matches!(tag >> 7 & 7, 1 | 5)
}

fn spills(x: u8, s: u8) -> [u8; 2] {
    [
        ((u16::from(x) << s) >> 8) as u8,
        ((u16::from(x) << 8) >> s) as u8,
    ]
}
// Byte, count, the three shifted bytes and the bits spilled to each
// neighbor.
const RECORD: usize = 7;
fn byte_record(pair: (u32, u64, u64), j: usize) -> [u8; RECORD] {
    let (_, a, b) = pair;
    let x = (a >> (8 * j)) as u8;
    let y = (b >> (8 * j)) as u8;
    let s = y & 7;
    let [l, r] = spills(x, s);
    [x, y, x << s, x >> s, ((x as i8) >> s) as u8, l, r]
}

pub(super) fn byte_ops(w: &mut Witness, data: &Arc<Data>, time: u8) -> Option<u16> {
    if data.trace.pairs.is_empty() {
        return None;
    }
    let digit = time.div_ceil(8);
    let mut t = table("byte_ops", 32 + 8 * RECORD as u32 + u32::from(digit));
    let addr = pointer(&mut t, 2, 16);
    decode_pointer(&mut t, &addr, 34);
    let id = w.srel.tables.len() as u16;
    // Two small unsigned Shout limbs carry all five result bytes.
    let mut value_cols = vec![Vec::with_capacity(65536), Vec::with_capacity(65536)];
    for i in 0..65536u64 {
        let v = byte_record((0, i & 255, i >> 8), 0);
        value_cols[0].push(u32::from_le_bytes(v[2..6].try_into().unwrap()).into());
        value_cols[1].push(v[6].into());
    }
    w.srel.shout_roms.push(ShoutRomSpec {
        name: "byte_pair".into(),
        log_entries: 16,
        value_cols,
        reader_table: id,
        addr_chunks: addr,
        virtual_out_id: 1,
    });
    links(w).push(WireLink::Rom(1, 0, 50, 32));
    links(w).push(WireLink::Rom(1, 1, 82, 8));
    let data = data.clone();
    w.packed(t, 8 * data.trace.pairs.len(), move |out| {
        let pair = |i: usize| data.trace.pairs[i / 8];
        out.pointer(16, |i| {
            let (_, x, y) = pair(i);
            let s = 8 * (i % 8);
            (x >> s & 255) | ((y >> s & 255) << 8)
        });
        out.bits(8 * RECORD, |i| {
            let mut b = [0; 8];
            b[..RECORD].copy_from_slice(&byte_record(pair(i), i % 8));
            u64::from_le_bytes(b)
        });
        out.bits(digit.into(), |i| {
            (pair(i).0 >> ((i % 8) * usize::from(digit)) & ((1 << digit) - 1)).into()
        });
    });
    Some(id)
}

fn byte_result(t: &mut TableSpec, layout: Layout, base: u32, tag: u32, x: Word, rhs: Word) -> Word {
    let digit = u32::from(layout.time.div_ceil(8));
    let width = 8 * RECORD as u32 + digit;
    let byte = |j: u32, k: u32| base + width * j + 8 * k;
    let count = extend(rhs, 3, false);
    for j in 0..8 {
        let start = 8 * j as usize;
        equal(t, &bits(byte(j, 0))[..8], &x[start..start + 8]);
        equal(t, &bits(byte(j, 1))[..8], &count[..8]);
        for i in 0..digit {
            let k = digit * j + i;
            let want = if k < layout.time.into() {
                2 + layout.clock() + k
            } else {
                0
            };
            linear(t, [(byte(j, RECORD as u32) + i, 1), (want, -1)]);
        }
    }
    let word = tag & 8 != 0;
    let n = if word { 32 } else { 64 };
    let left = tag >> 7 & 7 == 1;
    let signed = tag & 1024 != 0;
    // Within each byte the discarded bits are the neighboring byte's
    // carry. The two contributions have disjoint support.
    let mut z = from_fn(|i| {
        let (j, b) = ((i / 8) as u32, (i % 8) as u32);
        if i >= n {
            return 0;
        }
        let (a, c) = if left {
            (byte(j, 2) + b, if j == 0 { 0 } else { byte(j - 1, 5) + b })
        } else if j as usize == n / 8 - 1 {
            (byte(j, if signed { 4 } else { 3 }) + b, 0)
        } else {
            (byte(j, 3) + b, byte(j + 1, 6) + b)
        };
        if c == 0 {
            return a;
        }
        let dst = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.push(BitSliceOp::Xor { dst, a, b: c });
        linear(t, [(a, 1), (c, 1), (dst, -1)]);
        dst
    });
    for k in 3..if word { 5 } else { 6 } {
        let moved = from_fn(|i| {
            let src = if left {
                i.wrapping_sub(1 << k)
            } else {
                i + (1 << k)
            };
            if src < n {
                z[src]
            } else if signed {
                z[n - 1]
            } else {
                0
            }
        });
        z = mux(t, rhs[k], moved, z);
    }
    z
}

// The operands and the result are stored wires of this row, so each is
// already a bit. AND and OR are one product row per bit on those wires.
// For XOR the single equation a + b = r + 2p fixes both bits.
fn logic(t: &mut TableSpec, x: Word, y: Word, f: u32) -> Word {
    let out = bits(2 + RESULT);
    for ((a, b), r) in x.into_iter().zip(y).zip(out) {
        match f {
            7 => t.constraints.push(SparseRow::product(vec![(r, 1)], a, b)),
            6 => t
                .constraints
                .push(SparseRow::product(vec![(a, 1), (b, 1), (r, -1)], a, b)),
            4 => {
                let p = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::And { dst: p, a, b });
                linear(t, [(a, 1), (b, 1), (p, -2), (r, -1)]);
            }
            _ => unreachable!(),
        }
    }
    out
}

// The amount comes from the instruction word, so the shift is a fixed
// rewiring of the operand. Bind the six-bit field of the immediate to
// the amount this kernel was built for. The word forms have a five-bit
// field and a legal tag only when the sixth bit is clear.
fn constant_shift(t: &mut TableSpec, x: Word, tag: u32, amount: u8) -> Word {
    let n = if tag & 8 != 0 { 32 } else { 64 };
    let s = usize::from(amount);
    assert!(s < n);
    equal(t, &bits(2 + IMM)[..6], &constant(amount.into())[..6]);
    let left = tag >> 7 & 7 == 1;
    let signed = tag & 1024 != 0;
    from_fn(|i| {
        if i >= n {
            0
        } else if left {
            if i < s {
                0
            } else {
                x[i - s]
            }
        } else if i + s < n {
            x[i + s]
        } else if signed {
            x[n - 1]
        } else {
            0
        }
    })
}

fn branch(t: &mut TableSpec, x: Word, y: Word, f: u32) -> u32 {
    let (diff, lt) = sub(t, x, y);
    if f == 1 {
        return nonzero(t, diff);
    }
    let test = match f & !1 {
        0 => zero(t, diff),
        4 => {
            // Opposite signs reverse the unsigned ordering.
            let sign = xor(t, x[63], y[63]);
            xor(t, lt, sign)
        }
        6 => lt,
        _ => unreachable!(),
    };
    if f & 1 != 0 {
        not(t, test)
    } else {
        test
    }
}

fn pc_value(t: &mut TableSpec, base: u32, p: u8) -> Word {
    let mut index = [0; 64];
    index[2..2 + p as usize].copy_from_slice(&bits(base)[..p as usize]);
    if p <= 14 {
        index[16] = 1;
        index
    } else {
        add(t, index, constant(START), 0).0
    }
}

fn memory_result(
    t: &mut TableSpec,
    base: u32,
    x: Word,
    y: Word,
    imm: Word,
    tag: u32,
    offset: u8,
) -> Word {
    let f = tag >> 7 & 7;
    let width = 8usize << (f & 3);
    let start = offset as usize * 8;
    assert!(start % width == 0 && start + width <= 64);
    let (old, new, addr) = (bits(base), bits(base + 64), bits(base + 128));
    let effective = add(t, x, imm, 0).0;
    let mut want = constant(offset.into());
    want[3..].copy_from_slice(&addr[..61]);
    equal(t, &effective, &want);
    equal(t, &addr[61..], &[0; 3]);
    if tag & 127 == 0x23 {
        let mut cell = old;
        cell[start..start + width].copy_from_slice(&y[..width]);
        equal(t, &new, &cell);
    } else {
        equal(t, &new, &old);
    }
    let mut part = [0; 64];
    part[..width].copy_from_slice(&old[start..start + width]);
    extend(part, width, f < 4)
}

pub(super) fn circuit(
    layout: Layout,
    tag: u32,
    offset: u8,
    id: u16,
    bindings: &mut Vec<WireLink>,
) -> TableSpec {
    let op = tag & 127;
    let f = tag >> 7 & 7;
    let word = matches!(op, 0x1b | 0x3b);
    let extra = if tag & 2048 != 0 {
        multiply::hints(f)
    } else if matches!(op, 3 | 0x23) {
        192 + u32::from(layout.time)
    } else if is_byte(tag) {
        8 * (8 * RECORD as u32 + u32::from(layout.time.div_ceil(8)))
    } else {
        0
    };
    let mut t = table(&format!("isa_{tag:03x}_{offset}"), layout.size() + extra);
    let base = 2 + layout.size();
    let scratch = t.num_wires;
    // Branches, comparisons, SUB and the signed or division M kernels
    // also reuse a plane for the complemented subtrahend.
    let subtracts = op == 0x63
        || (tag & 2048 != 0 && !matches!(f, 0 | 3))
        || (matches!(op, 0x13 | 0x1b | 0x33 | 0x3b)
            && tag & 2048 == 0
            && (matches!(f, 2 | 3) || f == 0 && tag & 1024 != 0));
    let temps = 1 + u32::from(subtracts);
    t.num_wires += temps;
    equal(&mut t, &bits(2)[..12], &constant(tag.into())[..12]);
    let imm = extend(bits(2 + IMM), 32, true);
    let (x, y) = (bits(2 + RS1 + 6), bits(2 + RS2 + 6));
    let rhs = if op & 32 != 0 { y } else { imm };
    let pc = 2 + PC;
    let next = 2 + layout.next();
    let p = layout.pc_bits;
    if op == 0x67 {
        let mut target = add(&mut t, x, imm, 0).0;
        target[0] = 0;
        let dst = pc_value(&mut t, next, p);
        equal(&mut t, &target, &dst);
    } else {
        let take = match op {
            0x6f => 1,
            0x63 => branch(&mut t, x, y, f),
            _ => 0,
        };
        // Indexes are relative to START, in units of four bytes.
        let mut eq = vec![(1, 1, 2), (take, -1, 2)];
        for i in 0..p {
            eq.extend([(pc + i as u32, 1, i + 2), (next + i as u32, -1, i + 2)]);
        }
        if take != 0 {
            for i in 0..32 {
                let v = and(&mut t, take, imm[i]);
                eq.push((v, if i == 31 { -1 } else { 1 }, i as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    let z = match op {
        0x37 => imm,
        0x17 | 0x6f | 0x67 => {
            let lhs = pc_value(&mut t, pc, p);
            add(&mut t, lhs, if op == 0x17 { imm } else { constant(4) }, 0).0
        }
        0x63 => [0; 64],
        3 | 0x23 => {
            let time = layout.time as usize;
            equal(
                &mut t,
                &bits(base + 192)[..time],
                &bits(2 + layout.clock())[..time],
            );
            memory_result(&mut t, base, x, y, imm, tag, offset)
        }
        _ if tag & 2048 != 0 => {
            let operands = if f < 4 {
                [x[0], y[0]]
            } else {
                [base, base + 64]
            };
            multiply::constrain(&mut t, base + multiply::prefix(f), operands, id, bindings);
            multiply::result(&mut t, x, y, f, word, base)
        }
        _ if is_byte(tag) => byte_result(&mut t, layout, base, tag, x, rhs),
        _ if is_constant_shift(tag) => constant_shift(&mut t, x, tag, offset),
        _ if matches!(f, 4 | 6 | 7) => logic(&mut t, x, rhs, f),
        _ if f == 0 && tag & 1024 != 0 => sub(&mut t, x, rhs).0,
        _ if f == 0 => add(&mut t, x, rhs, 0).0,
        _ if f == 2 || f == 3 => {
            let mut z = [0; 64];
            z[0] = branch(&mut t, x, rhs, if f == 2 { 4 } else { 6 });
            z
        }
        _ => unreachable!(),
    };
    let result = if word { extend(z, 32, true) } else { z };
    equal(&mut t, &bits(2 + RESULT), &result);
    for dst in scratch..scratch + temps {
        t.forward_schedule.push(BitSliceOp::Xor { dst, a: 0, b: 0 });
        linear(&mut t, [(dst, 1)]);
    }
    t
}

pub(super) fn install(
    w: &mut Witness,
    layout: Layout,
    data: &Arc<Data>,
    packet: u32,
    tag: u32,
    offset: u8,
    rows: Vec<(u32, u32)>,
    ram: Option<memory::Ram>,
    bytes: Option<u16>,
) {
    let id = w.srel.tables.len() as u16;
    let t = circuit(layout, tag, offset, id, links(w));
    let base = 2 + layout.size();
    let digit = layout.time.div_ceil(8) as usize;
    let record = 8 * RECORD + digit;
    let is_mem = matches!(tag & 127, 3 | 0x23);
    let l = links(w);
    for (row, &(cycle, aux)) in rows.iter().enumerate() {
        let here = |wire| Port(id, row as u32, wire);
        l.push(WireLink::Copy(
            Port(0, cycle, packet),
            here(2),
            layout.size() as u16,
        ));
        if is_mem {
            let r = ram.unwrap();
            l.push(WireLink::Copy(
                here(base),
                Port(r.id, r.first + aux, r.old),
                192 + u16::from(layout.time),
            ));
        } else if is_byte(tag) {
            for j in 0..8 {
                l.push(WireLink::Copy(
                    here(base + (record * j) as u32),
                    Port(bytes.unwrap(), 8 * aux + j as u32, 34),
                    record as u16,
                ));
            }
        }
    }
    let data = data.clone();
    w.table(t, rows.len(), move |i, r| {
        let (cycle, aux) = rows[i];
        let aux = aux as usize;
        let idx = cycle as usize;
        let tr = &data.trace;
        let d = data.at(idx);
        r.put(opcode(d).into(), 12);
        r.put(d.imm as u32 as u64, 32);
        for (k, reg) in [d.a, d.b].into_iter().enumerate() {
            r.put((reg as u64) << 1, 6);
            r.put(tr.operands[idx][k], 64);
        }
        r.put(tr.operands[idx][3], 64);
        r.put(tr.pc[idx].into(), layout.pc_bits.into());
        r.put(data.next(idx), layout.pc_bits.into());
        r.put(cycle.into(), layout.time.into());
        if is_mem {
            let (time, a, delta, old) = tr.mem[aux];
            for v in [old, old.wrapping_add(delta), a] {
                r.put(v, 64);
            }
            r.put(time.into(), layout.time.into());
        } else if tag & 2048 != 0 {
            let [x, y, ..] = tr.operands[idx];
            let product = multiply::Product::new(x, y, d.f, d.op == 0x3b);
            product.write(d.f, |value, bits| r.put(value, bits));
        } else if is_byte(tag) {
            let pair = tr.pairs[aux];
            for j in 0..8 {
                r.bytes(&byte_record(pair, j));
                r.put(
                    (u64::from(pair.0) >> (j * digit)) & ((1 << digit) - 1),
                    digit,
                );
            }
        }
    });
}

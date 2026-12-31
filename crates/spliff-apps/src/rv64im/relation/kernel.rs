//! Specialize only the opcode and one small constant: the subword lane
//! of a memory access, or the amount of an immediate shift. The ROM tag
//! and the effective address or immediate must select that exact
//! instruction on every row.
use super::*;
use std::array::from_fn;

/// SLLI, SRLI, SRAI and their word forms. One kernel per shift amount.
pub(super) fn is_constant_shift(tag: u32) -> bool {
    matches!(tag & 127, 0x13 | 0x1b) && matches!(tag >> 7 & 7, 1 | 5)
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
    layout: Layout,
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
    let clock = base + 128 + u32::from(layout.address_bits());
    let time = layout.time as usize;
    equal(t, &bits(clock)[..time], &bits(2 + layout.clock())[..time]);
    let mut want = constant(offset.into());
    if layout.chase {
        // The sparse map contains only the two lanes of each node.
        want[3] = addr[0];
        want[15] = 1;
        want[51..].copy_from_slice(&addr[1..14]);
    } else {
        want[3..22].copy_from_slice(&addr[..19]);
    }
    arithmetic(t, x, imm, 0, false, Some(want), false);
    if tag & 127 == 0x23 {
        if !layout.chase {
            // The signed slack lo - 8192*hi spans [8192-2^19,8191].
            // With above=0 this covers the words below START. Adding
            // 2^19 + gap instead covers exactly the words above the
            // image. The last partial word depends on the fixed lane.
            let gap = layout.image_bytes.saturating_sub(offset.into()).div_ceil(8);
            let z = clock + u32::from(layout.time);
            let above = z + 19;
            let mut eq = vec![(above, -1, 19)];
            for i in 0..19 {
                eq.extend([
                    (addr[i], 1, i as u8),
                    (z + i as u32, if i < 13 { -1 } else { 1 }, i as u8),
                ]);
                if gap >> i & 1 != 0 {
                    eq.push((above, -1, i as u8));
                }
            }
            t.constraints.push(SparseRow::weighted(eq));
        }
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
        multiply::hints(f, word)
    } else if matches!(op, 3 | 0x23) {
        128 + u32::from(layout.address_bits() + layout.time)
            + if op == 0x23 && !layout.chase { 20 } else { 0 }
    } else {
        shift::Shift::new(tag).map_or(0, shift::Shift::hints)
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
    let adds = subtracts
        || matches!(op, 0x17 | 0x6f | 0x67 | 3 | 0x23)
        || (matches!(op, 0x13 | 0x1b | 0x33 | 0x3b) && tag & 2048 == 0 && f == 0);
    let temps = u32::from(adds) + u32::from(subtracts);
    t.num_wires += temps;
    equal(&mut t, &bits(2)[..12], &constant(tag.into())[..12]);
    let imm = extend(bits(2 + IMM), 32, true);
    let (x, y) = (bits(2 + RS1 + 6), bits(2 + RS2 + 6));
    let [rs1, rs2, _] = accesses(op);
    if !rs1 {
        equal(&mut t, &x, &[0; 64]);
    }
    if !rs2 {
        equal(&mut t, &y, &[0; 64]);
    }
    let result_port = bits(2 + RESULT);
    let rhs = if op & 32 != 0 { y } else { imm };
    let pc = 2 + PC;
    let next = 2 + layout.next();
    let p = layout.pc_bits;
    if op == 0x67 {
        let mut target = pc_value(&mut t, next, p);
        // JALR clears only bit zero. The weighted sum determines that
        // discarded bit and the aligned target simultaneously.
        target[0] = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: target[0],
            a: x[0],
            b: imm[0],
        });
        arithmetic(&mut t, x, imm, 0, false, Some(target), false);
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
            // B and J displacements are sign-extended by the ROM.
            let n = if op == 0x63 { 13 } else { 21 };
            let displacement = if op == 0x63 {
                let out = t.num_wires;
                t.num_wires += n + 1;
                for i in 0..n {
                    t.forward_schedule.push(BitSliceOp::And {
                        dst: out + i,
                        a: take,
                        b: 2 + IMM + i,
                    });
                }
                t.forward_schedule.push(BitSliceOp::Xor {
                    dst: out + n,
                    a: 0,
                    b: 0,
                });
                bindings.push(WireLink::Product {
                    table: id,
                    a: take,
                    b: 2 + IMM,
                    out,
                    a_bits: 1,
                    b_bits: n as u8,
                });
                out
            } else {
                2 + IMM
            };
            for i in 0..n {
                eq.push((displacement + i, if i + 1 == n { -1 } else { 1 }, i as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    let z = match op {
        0x37 => imm,
        0x17 | 0x6f | 0x67 => {
            let lhs = pc_value(&mut t, pc, p);
            arithmetic(
                &mut t,
                lhs,
                if op == 0x17 { imm } else { constant(4) },
                0,
                false,
                Some(result_port),
                false,
            )
            .0
        }
        0x63 => [0; 64],
        3 | 0x23 => memory_result(&mut t, layout, base, x, y, imm, tag, offset),
        _ if tag & 2048 != 0 => {
            multiply::result(&mut t, x, y, result_port, f, word, base, id, bindings)
        }
        _ if shift::Shift::new(tag).is_some() => shift::Shift::new(tag)
            .unwrap()
            .constrain(&mut t, base, id, bindings),
        _ if is_constant_shift(tag) => constant_shift(&mut t, x, tag, offset),
        _ if matches!(f, 4 | 6 | 7) => logic(&mut t, x, rhs, f),
        _ if f == 0 => {
            let sub = tag & 1024 != 0;
            arithmetic(&mut t, x, rhs, u32::from(sub), sub, Some(result_port), word).0
        }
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
) {
    let id = w.srel.tables.len() as u16;
    let t = circuit(layout, tag, offset, id, links(w));
    let base = 2 + layout.size();
    let is_mem = matches!(tag & 127, 3 | 0x23);
    let shift = shift::Shift::new(tag);
    let l = links(w);
    copies(
        l,
        (0, packet),
        (id, 2),
        layout.size() as u16,
        rows.iter()
            .enumerate()
            .map(|(i, &(cycle, _))| (cycle, i as u32)),
    );
    if is_mem {
        let r = ram.unwrap();
        copies(
            l,
            (id, base),
            (r.id, r.old),
            128 + u16::from(layout.address_bits() + layout.time),
            rows.iter()
                .enumerate()
                .map(|(i, &(_, aux))| (i as u32, r.first + aux)),
        );
    }
    let data = data.clone();
    let len = rows.len();
    let emit = move |i: usize, r: &mut Row| {
        let (cycle, aux) = rows[i];
        let idx = cycle as usize;
        let tr = &data.trace;
        let d = data.at(idx);
        layout.write_packet(r, &data, idx);
        if is_mem {
            let (time, a, delta, old) = tr.mem[aux as usize];
            layout.write_memory(r, time, a, old, old.wrapping_add(delta));
            if d.op == 0x23 && !layout.chase {
                let gap = u64::from(layout.image_bytes.saturating_sub(offset.into()).div_ceil(8));
                let above = a >= START / 8 + gap;
                let slack = if above {
                    a.wrapping_sub((1 << 19) + gap)
                } else {
                    a
                };
                let lo = slack & 8191;
                let hi = (lo.wrapping_sub(slack) >> 13) & 63;
                r.put(lo | (hi << 13) | (u64::from(above) << 19), 20);
            }
        } else if tag & 2048 != 0 {
            let [x, y, ..] = tr.operands[idx];
            let product = multiply::Product::new(x, y, d.f, d.op == 0x3b);
            product.write(d.f, d.op == 0x3b, |value, bits| r.put(value, bits));
        } else if let Some(shift) = shift {
            let [x, y, ..] = tr.operands[idx];
            shift.write(r, x, y);
        }
    };
    if t.num_hints <= 320 {
        stream::install::<5>(w, t, len, emit);
    } else if t.num_hints <= 512 {
        stream::install::<8>(w, t, len, emit);
    } else {
        stream::install::<16>(w, t, len, emit);
    }
}

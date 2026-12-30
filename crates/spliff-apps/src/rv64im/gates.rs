//! Wires for an instruction kernel. Only the indices are available during
//! synthesis. Branches on a wire value are always constrained multiplexers.
use super::*;
use std::array::from_fn;

pub(super) type Word = [u32; 64];

pub(super) fn bits(base: u32) -> Word {
    from_fn(|i| base + i as u32)
}
pub(super) fn constant(x: u64) -> Word {
    from_fn(|i| (x >> i & 1) as u32)
}
pub(super) fn extend(x: Word, n: usize, signed: bool) -> Word {
    from_fn(|i| {
        if i < n {
            x[i]
        } else if signed {
            x[n - 1]
        } else {
            0
        }
    })
}
pub(super) fn equal(t: &mut TableSpec, x: &[u32], y: &[u32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.chunks(32).zip(y.chunks(32)) {
        if a != b {
            t.constraints.push(SparseRow::weighted(
                a.iter()
                    .zip(b)
                    .enumerate()
                    .filter(|(_, (i, j))| i != j)
                    .flat_map(|(k, (&i, &j))| [(i, 1, k as u8), (j, -1, k as u8)]),
            ));
        }
    }
}
pub(super) fn and(t: &mut TableSpec, a: u32, b: u32) -> u32 {
    match (a, b) {
        (0, _) | (_, 0) => 0,
        (1, x) | (x, 1) => x,
        _ if a == b => a,
        _ => {
            let dst = t.num_wires;
            t.num_wires += 1;
            t.forward_schedule.push(BitSliceOp::And { dst, a, b });
            t.constraints.push(SparseRow::product(vec![(dst, 1)], a, b));
            dst
        }
    }
}
pub(super) fn not(t: &mut TableSpec, a: u32) -> u32 {
    if a < 2 {
        return 1 - a;
    }
    let dst = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::Not { dst, a });
    linear(t, [(dst, 1), (a, 1), (1, -1)]);
    dst
}
pub(super) fn xor(t: &mut TableSpec, a: u32, b: u32) -> u32 {
    if a == b {
        return 0;
    }
    if a == 0 || b == 0 {
        return a + b;
    }
    if a == 1 || b == 1 {
        return not(t, a.max(b));
    }
    let dst = t.num_wires;
    let p = dst + 1;
    t.num_wires += 2;
    t.forward_schedule.push(BitSliceOp::SkipAdd {
        dst_lo: dst,
        dst_hi: p,
        inputs: [a, a, b, b, 0, 0, 0],
    });
    linear(t, [(a, 1), (b, 1), (p, -2), (dst, -1)]);
    dst
}
pub(super) fn nonzero(t: &mut TableSpec, x: Word) -> u32 {
    // A count is zero exactly when every input is zero. Reduce two
    // 31-bit groups, then their ten digits and the two remaining bits.
    // The five-bit register index already fits the final OR reduction.
    let mut any = 0;
    let mut digits = [0; 12];
    let tail = if x[5..].iter().all(|&w| w == 0) {
        &x[..5]
    } else {
        let mut builder = Builder::new(t);
        let lo = builder.popcount(&x[..31]);
        let hi = builder.popcount(&x[31..62]);
        for (w, bit) in digits.iter_mut().zip(lo.chain(hi)) {
            *w = bit;
        }
        digits[10..].copy_from_slice(&x[62..]);
        let count = builder.popcount(&digits);
        for (w, bit) in digits.iter_mut().zip(count) {
            *w = bit;
        }
        &digits[..4]
    };
    for &b in tail {
        if b == 0 || b == any {
            continue;
        }
        if any == 0 {
            any = b;
            continue;
        }
        let dst = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.push(BitSliceOp::Maj3 {
            dst,
            a: any,
            b,
            c: 1,
        });
        t.constraints.push(SparseRow::product(
            vec![(any, 1), (b, 1), (dst, -1)],
            any,
            b,
        ));
        any = dst;
    }
    any
}
pub(super) fn zero(t: &mut TableSpec, x: Word) -> u32 {
    let nz = nonzero(t, x);
    not(t, nz)
}

// The matrix keeps only the carry at each 32-bit boundary. For
// subtraction the schedule complements y in scratch and the equation
// uses 2^32 - 1 - y directly.
fn arithmetic(t: &mut TableSpec, a: Word, b: Word, mut carry: u32, sub: bool) -> (Word, u32) {
    let scratch = t.num_hints + 2;
    let mut z = [0; 64];
    for start in [0, 32] {
        let base = t.num_wires;
        let cout = base + 32;
        t.num_wires += 33;
        let mut eq = Vec::with_capacity(100);
        eq.extend([(carry, 1, 0), (cout, -1, 32)]);
        if sub {
            eq.extend([(1, 1, 32), (1, -1, 0)]);
        }
        for i in 0..32 {
            let j = start + i;
            let (x, y) = (a[j], b[j]);
            z[j] = base + i as u32;
            let next = if i == 31 { cout } else { scratch };
            let sign = if sub { -1 } else { 1 };
            eq.extend([(x, 1, i as u8), (y, sign, i as u8), (z[j], -1, i as u8)]);
            let y = if sub {
                t.forward_schedule.push(BitSliceOp::Not { dst: scratch + 1, a: y });
                scratch + 1
            } else {
                y
            };
            t.forward_schedule.push(BitSliceOp::SkipAdd {
                dst_lo: z[j],
                dst_hi: next,
                inputs: [x, x, y, y, carry, carry, 0],
            });
            carry = next;
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    (z, carry)
}
pub(super) fn add(t: &mut TableSpec, a: Word, b: Word, carry: u32) -> (Word, u32) {
    arithmetic(t, a, b, carry, false)
}
pub(super) fn sub(t: &mut TableSpec, x: Word, y: Word) -> (Word, u32) {
    let (diff, ge) = arithmetic(t, x, y, 1, true);
    (diff, not(t, ge))
}
pub(super) fn negate_if(t: &mut TableSpec, x: Word, sign: u32) -> Word {
    if sign == 0 {
        return x;
    }
    let flipped = x.map(|b| xor(t, b, sign));
    add(t, flipped, [0; 64], sign).0
}
pub(super) fn mux(t: &mut TableSpec, c: u32, yes: Word, no: Word) -> Word {
    let scratch = t.num_hints + 2;
    from_fn(|i| {
        let (a, b) = (yes[i], no[i]);
        if a == b {
            return a;
        }
        let selected = and(t, c, a);
        if b == 0 {
            return selected;
        }
        // If a and b differ, the third vote selects a exactly when c
        // is set. The matrix checks dst = c*a + b - c*b.
        let dst = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.push(BitSliceOp::Xor { dst: scratch, a: c, b });
        t.forward_schedule.push(BitSliceOp::Maj3 { dst, a, b, c: scratch });
        t.constraints.push(SparseRow::product(
            vec![(selected, 1), (b, 1), (dst, -1)],
            c,
            b,
        ));
        dst
    })
}

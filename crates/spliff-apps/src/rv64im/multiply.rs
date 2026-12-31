//! MUL uses five truncated tiles. High products and division need all
//! six full tiles and forbid carry out of the fourth window.
use super::{gates::*, *};
use spliff_core::srel::WireLink;

const TILES: u32 = 9 + 320;

fn unsigned_full(f: u32, word: bool) -> bool {
    !word && matches!(f, 5 | 7)
}

pub(super) fn hints(f: u32, word: bool) -> u32 {
    match f {
        0 if word => 48 + 32 + 1,
        0 => 6 + 56 + 56 + 32 + 56 + 16,
        3 => 64 + TILES,
        1 | 2 => 128 + TILES,
        _ if unsigned_full(f, word) => 64 + 7 + TILES,
        _ => 192 + 7 + TILES,
    }
}

// A 32-by-32 product could wrap in the link field. Splitting the second
// operand into 24, 24 and 16 bits keeps all six products below 2^56.
// The slices are views of the input wires, in little-endian order.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub a: u32,
    pub b: u32,
    a_bits: u32,
    b_bits: u32,
}
impl Tile {
    pub fn width(self) -> u32 {
        self.a_bits + self.b_bits
    }
    pub fn product(self, p: Product) -> u64 {
        let x = p.a >> self.a & ((1 << self.a_bits) - 1);
        let y = p.b >> self.b & ((1 << self.b_bits) - 1);
        x * y
    }
}

// For the low product, only the lowest 64-a-b bits of either operand
// can reach the output. Still bind the entire bounded product, including
// any high bits discarded by the two window equations.
pub(super) fn tiles(low: bool) -> impl Iterator<Item = Tile> {
    let end = if low { 64u32 } else { 128 };
    [0, 32].into_iter().flat_map(move |a| {
        [0, 24, 48].into_iter().filter_map(move |b| {
            let n = end.saturating_sub(a + b);
            (n > 0).then_some(Tile {
                a,
                b,
                a_bits: 32.min(n),
                b_bits: 24.min(64 - b).min(n),
            })
        })
    })
}

fn constrain(
    t: &mut TableSpec,
    carries: u32,
    lo: Word,
    hi: Option<Word>,
    rem: Option<Word>,
    [a, b]: [u32; 2],
    table_id: u16,
    links: &mut Vec<WireLink>,
) {
    let mut sums = std::array::from_fn::<_, 4, _>(|_| Vec::new());
    let low = hi.is_none();
    let limbs = if low { 2 } else { 4 };
    let mut out = carries + if low { 6 } else { 9 };
    for tile in tiles(low) {
        links.push(WireLink::Product {
            table: table_id,
            a: a + tile.a,
            b: b + tile.b,
            out,
            a_bits: tile.a_bits as u8,
            b_bits: tile.b_bits as u8,
        });
        for bit in 0..tile.width().min(32 * limbs - tile.a - tile.b) {
            let k = tile.a + tile.b + bit;
            sums[(k / 32) as usize].push((out + bit, 1, (k % 32) as u8));
        }
        out += tile.width();
    }
    assert_eq!(out, carries + if low { hints(0, false) } else { TILES });
    // At most seven 32-bit terms including the remainder. Incoming
    // carry <= 6 therefore implies outgoing carry <= 6.
    for (limb, mut eq) in (0..limbs).zip(sums) {
        let half = if limb < 2 { lo } else { hi.unwrap() };
        for i in 0..32 {
            let j = (limb % 2) as usize * 32 + i;
            eq.push((half[j], -1, i as u8));
            if let Some(r) = rem.filter(|_| limb < 2) {
                eq.push((r[j], 1, i as u8));
            }
        }
        for i in 0..3 {
            if limb > 0 {
                eq.push((carries + 3 * (limb - 1) + i, 1, i as u8));
            }
            if limb < 3 {
                eq.push((carries + 3 * limb + i, -1, 32 + i as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
}

// The six tiles start at bits 0, 24, 48, 32, 56 and 80. Slice
// each directly into the three windows with outgoing carries.
fn carries([p, q, r, s, t, u]: [u64; 6], rem: u64) -> u64 {
    let lo = |x: u64| x as u32 as u64;
    let c0 = (lo(rem) + lo(p) + lo(q << 24)) >> 32;
    let c1 = (c0 + (rem >> 32) + (p >> 32) + lo(q >> 8) + lo(r << 16) + lo(s) + lo(t << 24)) >> 32;
    let c2 = (c1 + (q >> 40) + (r >> 16) + (s >> 32) + lo(t >> 8) + lo(u << 16)) >> 32;
    c0 | (c1 << 3) | (c2 << 6)
}

#[derive(Clone, Copy)]
pub(super) struct Product {
    pub a: u64,
    pub b: u64,
    pub rem: u64,
}
impl Product {
    pub fn new(x: u64, y: u64, f: u32, word: bool) -> Self {
        if f < 4 {
            return Self { a: x, b: y, rem: 0 };
        }
        let operand = |v: u64| match (word, matches!(f, 4 | 6)) {
            (false, false) => v,
            (true, false) => v as u32 as u64,
            (false, true) => (v as i64).unsigned_abs(),
            (true, true) => (v as i32).unsigned_abs() as u64,
        };
        let (x, b) = (operand(x), operand(y));
        let (a, rem) = if b == 0 { (!0, x) } else { (x / b, x % b) };
        Self { a, b, rem }
    }
    pub fn write(self, f: u32, word: bool, mut put: impl FnMut(u64, usize)) {
        if f == 0 && word {
            let lo = self.a as u32 as u64 * self.b as u16 as u64;
            let hi = self.a as u16 as u64 * (self.b >> 16) as u16 as u64;
            put(lo, 48);
            put(hi, 32);
            put(((lo as u32 as u64) + ((hi & 65535) << 16)) >> 32, 1);
            return;
        }
        if f >= 4 {
            if unsigned_full(f, word) {
                put(if f == 5 { self.rem } else { self.a }, 64);
            } else {
                for v in [self.a, self.b, self.rem] {
                    put(v, 64);
                }
            }
            put(
                if self.b == 0 {
                    0
                } else {
                    self.a.count_ones().into()
                },
                7,
            );
        } else if f != 0 {
            let p = u128::from(self.a) * u128::from(self.b);
            put(p as u64, 64);
            if f != 3 {
                put((p >> 64) as u64, 64);
            }
        }
        let mut products = [0; 6];
        for (tile, value) in tiles(f == 0).zip(&mut products) {
            *value = tile.product(self);
        }
        let c = carries(products, self.rem);
        if f == 0 {
            put(c & 63, 6);
        } else {
            put(c, 9);
        }
        for (tile, value) in tiles(f == 0).zip(products) {
            put(value, tile.width() as usize);
        }
    }
}

// The upper 16 bits of x cannot contribute to the second term
// of x*y₀ + 2^16*x*y₁ modulo 2^32.
fn mulw(
    t: &mut TableSpec,
    x: Word,
    y: Word,
    out: Word,
    base: u32,
    table: u16,
    links: &mut Vec<WireLink>,
) {
    for (a_bits, b, dst) in [(32, y[0], base), (16, y[16], base + 48)] {
        links.push(WireLink::Product {
            table,
            a: x[0],
            b,
            out: dst,
            a_bits,
            b_bits: 16,
        });
    }
    let mut eq = vec![(base + 80, -1, 32)];
    for i in 0..32 {
        eq.extend([(base + i, 1, i as u8), (out[i as usize], -1, i as u8)]);
        if i >= 16 {
            eq.push((base + 48 + i - 16, 1, i as u8));
        }
    }
    t.constraints.push(SparseRow::weighted(eq));
}

pub(super) fn result(
    t: &mut TableSpec,
    x: Word,
    y: Word,
    out: Word,
    f: u32,
    word: bool,
    base: u32,
    table: u16,
    links: &mut Vec<WireLink>,
) -> Word {
    if f == 0 && word {
        mulw(t, x, y, out, base, table, links);
        return out;
    }
    if f < 4 {
        let halves = match f {
            0 => [out, [0; 64]],
            3 => [bits(base), out],
            _ => [bits(base), bits(base + 64)],
        };
        constrain(
            t,
            if f == 0 {
                base
            } else {
                base + hints(f, word) - TILES
            },
            halves[0],
            (f != 0).then_some(halves[1]),
            None,
            [x[0], y[0]],
            table,
            links,
        );
        if matches!(f, 1 | 2) {
            // Each negative operand subtracts its partner from the
            // high half. The cross term vanishes modulo 2^128.
            let mut high = halves[1];
            let correction = masked(t, x[63], y, table, links);
            if f == 1 {
                high = sub(t, high, correction).0;
                let correction = masked(t, y[63], x, table, links);
                arithmetic(t, high, correction, 1, true, Some(out), false);
            } else {
                arithmetic(t, high, correction, 1, true, Some(out), false);
            }
        }
        return out;
    }
    // In full-width unsigned division the divisor and requested
    // output are already contiguous product operands or sum limbs.
    let (q, b, r) = if unsigned_full(f, word) {
        if f == 5 {
            (out, y, bits(base))
        } else {
            (bits(base), y, out)
        }
    } else {
        (bits(base), bits(base + 64), bits(base + 128))
    };
    let carries = base + hints(f, word) - TILES;
    let signed = matches!(f, 4 | 6);
    let narrow = |v| if word { extend(v, 32, signed) } else { v };
    let (x, y) = (narrow(x), narrow(y));
    let sx = if signed { x[63] } else { 0 };
    let sy = if signed { y[63] } else { 0 };
    let dividend = negate_if(t, x, sx);
    negate_into(t, y, sy, b, false);
    constrain(
        t,
        carries,
        dividend,
        Some([0; 64]),
        Some(r),
        [q[0], b[0]],
        table,
        links,
    );
    let div_zero = zero(t, b);
    let (_, less) = sub(t, r, b);
    linear(t, [(less, 1), (div_zero, 1), (1, -1)]);
    // 0 <= popcount(q) - 64*div_zero <= 64. A nonnegative
    // seven-bit slack therefore forces every quotient bit for b=0.
    linear(
        t,
        q.into_iter()
            .map(|bit| (bit, 1))
            .chain([(div_zero, -64)])
            .chain((0..7).map(|i| (carries - 7 + i, -(1i8 << i)))),
    );
    if f >= 6 {
        negate_into(t, r, sx, out, word)
    } else {
        let different = xor(t, sx, sy);
        let neg = and(t, different, less);
        // MIN/-1 has magnitude 2^(XLEN-1). Reading the low XLEN bits
        // gives MIN, including the word form after sign extension.
        negate_into(t, q, neg, out, word)
    }
    out
}

fn negate_into(t: &mut TableSpec, x: Word, sign: u32, out: Word, word: bool) {
    let n = if word { 32 } else { 64 };
    if sign == 0 {
        equal(t, &x[..n], &out[..n]);
    } else {
        let mut flipped = [0; 64];
        for i in 0..n {
            flipped[i] = xor(t, x[i], sign);
        }
        arithmetic(t, flipped, [0; 64], sign, false, Some(out), word);
    }
}

// Keep the leading zero in each 33-bit product, outside the selected word.
fn masked(
    t: &mut TableSpec,
    sign: u32,
    value: Word,
    table: u16,
    links: &mut Vec<WireLink>,
) -> Word {
    let mut out = [0; 64];
    for start in [0, 32] {
        let dst = t.num_wires;
        t.num_wires += 33;
        links.push(WireLink::Product {
            table,
            a: sign,
            b: value[start],
            out: dst,
            a_bits: 1,
            b_bits: 32,
        });
        for i in 0..32 {
            out[start + i] = dst + i as u32;
            t.forward_schedule.push(BitSliceOp::And {
                dst: out[start + i],
                a: sign,
                b: value[start + i],
            });
        }
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: dst + 32,
            a: 0,
            b: 0,
        });
    }
    out
}

// Loop-invariant RHS. The reaching definition is separately pinned to c.
// Each set bit in c contributes at most one 32-bit shifted limb per
// window. Even with a remainder, the carry is at most popcount(c).
// MUL stops at the second carry. DIVU by a u16 needs no fourth window.
fn carry_layout(f: u32, c: u64) -> (u32, u32) {
    let width = (32 - c.count_ones().leading_zeros()).max(1);
    (width, if f == 3 { 3 } else { 2 })
}

pub(super) fn constant_rhs(t: &mut TableSpec, x: Word, out: Word, f: u32, c: u64) -> u32 {
    use super::relation::hints;
    let div = f == 5;
    let n = if div { 64 - c.leading_zeros() } else { 32 };
    let (width, count) = carry_layout(f, c);
    let base = hints(
        t,
        match f {
            0 => 0,
            5 => 2 * n,
            _ => 64,
        },
    );
    let carry = hints(t, width * count);
    let other = bits(base);
    let (a, lo, hi) = match f {
        0 => (x, out, [0; 64]),
        3 => (x, other, out),
        5 => {
            let mut eq = Vec::new();
            for i in 0..n {
                eq.extend([(base + i, 1, i as u8), (base + n + i, 1, i as u8)]);
                if (c - 1) >> i & 1 != 0 {
                    eq.push((1, -1, i as u8));
                }
            }
            t.constraints.push(SparseRow::weighted(eq));
            (out, x, [0; 64])
        }
        _ => unreachable!(),
    };
    let mut sums = [const { Vec::new() }; 4];
    for (i, wire) in a.into_iter().enumerate() {
        let mut mask = c;
        while mask != 0 {
            let bit = i + mask.trailing_zeros() as usize;
            if f != 0 || bit < 64 {
                sums[bit / 32].push((wire, 1, (bit % 32) as u8));
            }
            mask &= mask - 1;
        }
    }
    let limbs = count as usize + usize::from(f != 0);
    for (k, mut terms) in sums.into_iter().take(limbs).enumerate() {
        let half = if k < 2 { lo } else { hi };
        for i in 0..32 {
            terms.push((half[k % 2 * 32 + i], -1, i as u8));
            if div && k == 0 && i < n as usize {
                terms.push((base + i as u32, 1, i as u8));
            }
        }
        for i in 0..width {
            if k > 0 {
                terms.push((carry + width * (k as u32 - 1) + i, 1, i as u8));
            }
            if k < count as usize {
                terms.push((carry + width * k as u32 + i, -1, 32 + i as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(terms));
    }
    base
}

pub(super) fn write_constant(r: &mut Row, x: u64, f: u32, c: u64) {
    let (a, rem) = if f == 5 {
        let n = 64 - c.leading_zeros() as usize;
        r.put(x % c, n);
        r.put(c - 1 - x % c, n);
        (x / c, x % c)
    } else {
        if f == 3 {
            r.put(x.wrapping_mul(c), 64);
        }
        (x, 0)
    };
    let mut sums = [rem, 0, 0];
    for i in 0..64 {
        let term = u128::from(c & 0u64.wrapping_sub(a >> i & 1)) << i;
        for (k, sum) in sums.iter_mut().enumerate() {
            *sum += (term >> (32 * k)) as u32 as u64;
        }
    }
    let mut carry = 0;
    let (width, count) = carry_layout(f, c);
    for s in sums.into_iter().take(count as usize) {
        carry = (s + carry) >> 32;
        r.put(carry, width as usize);
    }
}

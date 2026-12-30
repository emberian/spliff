//! One unsigned 64 × 64 → 128 product per M instruction. Both high
//! halves and division consume all 128 bits. MULW truncates at writeback.
use super::{gates::*, *};
use spliff_core::srel::{Port, WireLink};

pub(super) const PRODUCT_BITS: u32 = 256;
const CARRIES: u32 = 2 + PRODUCT_BITS;
const CLOCK: u32 = CARRIES + 3 * 6;

// The SREL product primitive has two bit inputs. Collect the schoolbook
// products by weight before reducing, as in the Osaka multiplier. Each
// window sums at most 64 shifted 32-bit slices plus the preceding carry,
// so a carry is at most 63. No carry is discarded at bit 128.
fn product_table(time: u8) -> TableSpec {
    let mut t = table("muldiv", CLOCK - 2 + u32::from(time));
    for limb in 0..4 {
        let mut eq = Vec::new();
        for bit in 0..32 {
            let k: u32 = limb * 32 + bit;
            eq.push((130 + k, -1, bit as u8));
            for j in k.saturating_sub(63)..=k.min(63) {
                eq.push((and(&mut t, 2 + j, 66 + k - j), 1, bit as u8));
            }
        }
        for i in 0..6 {
            if limb > 0 {
                eq.push((CARRIES + 6 * (limb - 1) + i, 1, i as u8));
            }
            if limb < 3 {
                // SREL stores shifts through 34. Move the top three
                // powers of two into the signed coefficient.
                eq.push((CARRIES + 6 * limb + i, -(1i8 << i), 32));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    t
}
fn carries(a: u64, b: u64) -> u64 {
    let mut packed = 0;
    let mut c = 0;
    for j in 0..3 {
        for i in 0..64 {
            let window = (((a as u128) << i) >> (32 * j)) as u32;
            c += u64::from(window) * (b >> i & 1);
        }
        c >>= 32;
        packed |= c << (j * 6);
    }
    packed
}

#[derive(Clone, Copy)]
pub(super) struct Product {
    pub a: u64,
    pub b: u64,
    pub rem: u64,
}
impl Product {
    pub fn new(x: u64, y: u64, f: u32, word: bool) -> Self {
        let operand = |v: u64| match (word, matches!(f, 4 | 6)) {
            (false, false) => v,
            (true, false) => v as u32 as u64,
            (false, true) => (v as i64).unsigned_abs(),
            (true, true) => (v as i32).unsigned_abs() as u64,
        };
        let (x, b) = (operand(x), operand(y));
        let (a, rem) = if f < 4 {
            (x, 0)
        } else if b == 0 {
            (!0, x)
        } else {
            (x / b, x % b)
        };
        Self { a, b, rem }
    }
    pub fn words(self) -> [u64; 4] {
        let p = self.a as u128 * self.b as u128;
        [self.a, self.b, p as u64, (p >> 64) as u64]
    }
}

pub(super) fn install(w: &mut Witness, time: u8, rows: Vec<(u32, Product, Port)>) {
    if rows.is_empty() {
        return;
    }
    let id = w.srel.tables.len() as u16;
    let links = &mut w.srel.hotwire.as_mut().unwrap().bindings;
    for (i, &(cycle, _, src)) in rows.iter().enumerate() {
        links.push(WireLink::Copy(
            src,
            Port(id, i as u32, 2),
            PRODUCT_BITS as u16,
        ));
        links.push(WireLink::Pin(Port(id, i as u32, CLOCK), time, cycle.into()));
    }
    w.packed(product_table(time), rows.len(), move |out| {
        out.generated::<4>(|i| rows[i].1.words());
        out.bits(18, |i| carries(rows[i].1.a, rows[i].1.b));
        out.bits(time as usize, |i| rows[i].0.into());
    });
}

// The caller supplies a contiguous pair of operands and the two product
// limbs, linked to product_table. Division also supplies the remainder.
pub(super) fn result(t: &mut TableSpec, x: Word, y: Word, f: u32, word: bool, base: u32) -> Word {
    let (a, b, lo, hi) = (
        bits(base),
        bits(base + 64),
        bits(base + 128),
        bits(base + 192),
    );
    let signed = matches!(f, 4 | 6);
    let narrow = |v| if word { extend(v, 32, signed) } else { v };
    let (x, y) = (narrow(x), narrow(y));
    if f < 4 {
        equal(t, &a, &x);
        equal(t, &b, &y);
        // In two's complement each negative operand contributes a
        // correction of -2^64 times its partner. The cross term is
        // a multiple of 2^128.
        let mut z = if f == 0 { lo } else { hi };
        if matches!(f, 1 | 2) {
            let correction = y.map(|bit| and(t, x[63], bit));
            z = sub(t, z, correction).0;
        }
        if f == 1 {
            let correction = x.map(|bit| and(t, y[63], bit));
            z = sub(t, z, correction).0;
        }
        return z;
    }
    let q = a;
    let r = bits(base + 256);
    let sx = if signed { x[63] } else { 0 };
    let sy = if signed { y[63] } else { 0 };
    let dividend = negate_if(t, x, sx);
    let divisor = negate_if(t, y, sy);
    equal(t, &b, &divisor);
    equal(t, &hi, &[0; 64]);
    let (sum, overflow) = add(t, lo, r, 0);
    equal(t, &dividend, &sum);
    linear(t, [(overflow, 1)]);
    let div_zero = zero(t, b);
    let (_, less) = sub(t, r, b);
    linear(t, [(less, 1), (div_zero, 1), (1, -1)]);
    // When b=0 the product is zero, so r is already |dividend|.
    // Require the all-ones quotient and suppress its sign correction.
    for bit in q {
        t.constraints
            .push(SparseRow::product(vec![(div_zero, 1)], div_zero, bit));
    }
    if f >= 6 {
        negate_if(t, r, sx)
    } else {
        let different = xor(t, sx, sy);
        let neg = and(t, different, less);
        // MIN/-1 has magnitude 2^(XLEN-1). Reading the low XLEN bits
        // gives MIN, including the word form after sign extension.
        negate_if(t, q, neg)
    }
}

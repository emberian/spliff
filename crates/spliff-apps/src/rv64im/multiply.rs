//! One unsigned 64 × 64 → 128 product per M instruction. Both high
//! halves and division consume all 128 bits. MULW truncates at writeback.
use super::{gates::*, *};
use spliff_core::srel::WireLink;

// MUL uses the two register fields directly. Only division needs a
// separate quotient, divisor magnitude and remainder.
pub(super) fn prefix(f: u32) -> u32 {
    if f < 4 {
        0
    } else {
        192
    }
}
const PRODUCT_HINTS: u32 = 128 + 9 + 320;
pub(super) fn hints(f: u32) -> u32 {
    prefix(f) + PRODUCT_HINTS
}

// A 32-by-32 product could wrap in the link field. Splitting the second
// operand into 24, 24 and 16 bits keeps all six products below 2^56.
// The slices are views of the input wires, in little-endian order.
#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub a: u32,
    pub b: u32,
}
impl Tile {
    pub fn width(self) -> u32 {
        32 + (64 - self.b).min(24)
    }
    pub fn product(self, p: Product) -> u64 {
        let x = p.a >> self.a & 0xffff_ffff;
        let y = p.b >> self.b & 0xff_ffff;
        x * y
    }
}

pub(super) fn tiles() -> impl Iterator<Item = Tile> {
    [0, 32]
        .into_iter()
        .flat_map(|a| [0, 24, 48].map(|b| Tile { a, b }))
}

pub(super) fn constrain(
    t: &mut TableSpec,
    base: u32,
    [a, b]: [u32; 2],
    table_id: u16,
    links: &mut Vec<WireLink>,
) {
    let carries = base + 128;
    let mut sums = std::array::from_fn::<_, 4, _>(|_| Vec::new());
    let mut out = carries + 9;
    for tile in tiles() {
        links.push(WireLink::Product {
            table: table_id,
            a: a + tile.a,
            b: b + tile.b,
            out,
            a_bits: 32,
            b_bits: (tile.width() - 32) as u8,
        });
        for bit in 0..tile.width() {
            let k = tile.a + tile.b + bit;
            sums[(k / 32) as usize].push((out + bit, 1, (k % 32) as u8));
        }
        out += tile.width();
    }
    assert_eq!(out, base + PRODUCT_HINTS);
    // Six 32-bit slices plus an incoming carry <= 5 produce a carry
    // <= 5. No outgoing carry is allowed in the most significant limb.
    for (limb, mut eq) in (0..4).zip(sums) {
        eq.extend((0..32).map(|i| (base + limb * 32 + i, -1, i as u8)));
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

fn carries(products: &[u64; 6]) -> u64 {
    let mut sums = [0u64; 3];
    for (tile, &product) in tiles().zip(products) {
        let partial = u128::from(product) << (tile.a + tile.b);
        for (j, sum) in sums.iter_mut().enumerate() {
            *sum += (partial >> (32 * j)) as u32 as u64;
        }
    }
    let (mut packed, mut carry) = (0, 0);
    for (j, sum) in sums.into_iter().enumerate() {
        carry = (sum + carry) >> 32;
        packed |= carry << (j * 3);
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
        if f < 4 {
            // The low 32 bits of the full product are also the MULW result.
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
    pub fn write(self, f: u32, mut put: impl FnMut(u64, usize)) {
        if f >= 4 {
            for v in [self.a, self.b, self.rem] {
                put(v, 64);
            }
        }
        let p = u128::from(self.a) * u128::from(self.b);
        put(p as u64, 64);
        put((p >> 64) as u64, 64);
        let mut products = [0; 6];
        for (product, tile) in products.iter_mut().zip(tiles()) {
            *product = tile.product(self);
        }
        put(carries(&products), 9);
        for (tile, product) in tiles().zip(products) {
            put(product, tile.width() as usize);
        }
    }
}

// The dividend is already available. Only the carry between its limbs
// needs a wire. Omitting a final carry forces exact integer addition.
fn exact_sum(t: &mut TableSpec, lo: Word, r: Word, dividend: Word) {
    let scratch = t.num_hints + 2;
    let mid = t.num_wires;
    t.num_wires += 1;
    let mut carry = 0;
    for i in 0..32 {
        let dst = if i == 31 { mid } else { scratch };
        t.forward_schedule.push(BitSliceOp::Maj3 {
            dst,
            a: lo[i],
            b: r[i],
            c: carry,
        });
        carry = dst;
    }
    for start in [0, 32] {
        let boundary = if start == 0 { (mid, -1, 32) } else { (mid, 1, 0) };
        let limb = (0..32).flat_map(|i| {
            let j = start + i;
            let shift = i as u8;
            [(lo[j], 1, shift), (r[j], 1, shift), (dividend[j], -1, shift)]
        });
        t.constraints.push(SparseRow::weighted(limb.chain([boundary])));
    }
}

pub(super) fn result(t: &mut TableSpec, x: Word, y: Word, f: u32, word: bool, base: u32) -> Word {
    let product = base + prefix(f);
    let (lo, hi) = (bits(product), bits(product + 64));
    if f < 4 {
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
    let (q, b, r) = (bits(base), bits(base + 64), bits(base + 128));
    let signed = matches!(f, 4 | 6);
    let narrow = |v| if word { extend(v, 32, signed) } else { v };
    let (x, y) = (narrow(x), narrow(y));
    let sx = if signed { x[63] } else { 0 };
    let sy = if signed { y[63] } else { 0 };
    let dividend = negate_if(t, x, sx);
    let divisor = negate_if(t, y, sy);
    equal(t, &b, &divisor);
    equal(t, &hi, &[0; 64]);
    exact_sum(t, lo, r, dividend);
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

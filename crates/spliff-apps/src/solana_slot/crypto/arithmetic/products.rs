//! Karatsuba over radix-2^24 digits. The two evaluations of this plan
//! emit the table once and fill its hints for every multiplication.
use super::*;

const DIGIT: usize = 24;

// A pair of corresponding limbs of a and b. The same width and index
// in the witness scratch space serve both operands.
#[derive(Clone, Copy)]
struct Pair {
    wire: [u32; 2],
    bits: u8,
    index: usize,
}

struct Product {
    a: Pair,
    b: Pair,
    out: u32,
    // Signed powers of two in the expansion of this leaf product.
    shifts: Vec<(usize, i8)>,
}

#[derive(Default)]
pub(super) struct Products {
    sums: Vec<(Pair, Pair, Pair)>,
    products: Vec<Product>,
    pub bits: usize,
}

impl Products {
    pub fn new(bytes: usize) -> Self {
        let mut plan = Self::default();
        let width = 8 * bytes;
        let input: Vec<_> = (0..width)
            .step_by(DIGIT)
            .enumerate()
            .map(|(index, i)| Pair {
                wire: [2 + i as u32, 2 + (width + i) as u32],
                bits: (width - i).min(DIGIT) as u8,
                index,
            })
            .collect();
        // Append hints after the existing a, b, q, r prefix.
        plan.split(&input, &[(0, 1)], 2 + 4 * width, input.len());
        plan
    }

    fn split(&mut self, x: &[Pair], shifts: &[(usize, i8)], base: usize, inputs: usize) {
        if x.len() <= 2 {
            for (i, &a) in x.iter().enumerate() {
                for (j, &b) in x.iter().enumerate() {
                    assert!(a.bits + b.bits <= 59);
                    self.products.push(Product {
                        a,
                        b,
                        out: (base + self.bits) as u32,
                        shifts: shifts
                            .iter()
                            .map(|&(s, c)| (s + DIGIT * (i + j), c))
                            .collect(),
                    });
                    self.bits += usize::from(a.bits + b.bits);
                }
            }
            return;
        }

        // With B = 2^(24h), expand as
        // (1-B) lo*lo' + (B²-B) hi*hi' + B (lo+hi)*(lo'+hi').
        // Add corresponding digits without carrying. An unpaired digit
        // of the longer low half passes through unchanged.
        let h = x.len().div_ceil(2);
        let (lo, hi) = x.split_at(h);
        let mut sum = lo.to_vec();
        for ((dst, &a), &b) in sum.iter_mut().zip(lo).zip(hi) {
            let wire = (base + self.bits) as u32;
            let bits = a.bits.max(b.bits) + 1;
            *dst = Pair {
                wire: [wire, wire + u32::from(bits)],
                bits,
                index: inputs + self.sums.len(),
            };
            self.sums.push((a, b, *dst));
            self.bits += 2 * usize::from(bits);
        }
        let offset = DIGIT * h;
        let middle: Vec<_> = shifts.iter().map(|&(s, c)| (s + offset, c)).collect();
        for (part, shift) in [(lo, 0), (hi, 2 * offset)] {
            let weights: Vec<_> = shifts
                .iter()
                .flat_map(|&(s, c)| [(s + shift, c), (s + offset, -c)])
                .collect();
            self.split(part, &weights, base, inputs);
        }
        self.split(&sum, &middle, base, inputs);
    }

    pub fn links(&self, table: u16, links: &mut Vec<WireLink>) {
        links.extend(self.products.iter().map(|p| WireLink::Product {
            table,
            a: p.a.wire[0],
            b: p.b.wire[1],
            out: p.out,
            a_bits: p.a.bits,
            b_bits: p.b.bits,
        }));
    }

    pub fn constrain(&self, t: &mut TableSpec, columns: &mut [Vec<(u32, i8, u8)>]) {
        for &(a, b, sum) in &self.sums {
            for side in 0..2 {
                t.constraints.push(SparseRow::weighted(
                    [(a, 1), (b, 1), (sum, -1)].into_iter().flat_map(|(v, c)| {
                        (0..v.bits).map(move |bit| (v.wire[side] + u32::from(bit), c, bit))
                    }),
                ));
            }
        }
        // Split the linked output at column boundaries so no large
        // coefficient is needed, even in the 1024-column folded layout.
        for p in &self.products {
            for &(shift, sign) in &p.shifts {
                for bit in 0..usize::from(p.a.bits + p.b.bits) {
                    let k = shift + bit;
                    columns[k / 16].push((p.out + bit as u32, sign, (k % 16) as u8));
                }
            }
        }
    }

    pub fn write(
        &self,
        src: &[u8],
        columns: &mut [i64],
        hints: &mut Row<'_>,
        values: &mut Vec<[u64; 2]>,
    ) {
        let (a, b) = src.split_at(src.len() / 2);
        let digit = |x: &[u8]| x.iter().rev().fold(0u64, |v, &b| (v << 8) | u64::from(b));
        values.clear();
        values.reserve(a.len().div_ceil(3) + self.sums.len());
        for (x, y) in a.chunks(3).zip(b.chunks(3)) {
            values.push([digit(x), digit(y)]);
        }
        for &(x, y, sum) in &self.sums {
            let pair = std::array::from_fn(|side| values[x.index][side] + values[y.index][side]);
            values.push(pair);
            hints.pos = sum.wire[0] as usize - 2;
            for v in pair {
                hints.put(v, sum.bits as usize);
            }
        }
        for p in &self.products {
            let v = values[p.a.index][0] * values[p.b.index][1];
            hints.pos = p.out as usize - 2;
            hints.put(v, usize::from(p.a.bits + p.b.bits));
            for &(shift, sign) in &p.shifts {
                // The shift is 0 or 8. At most three levels of sums
                // make each operand at most 27 bits, so this fits in u64.
                let mut word = v << (shift % 16);
                let mut i = shift / 16;
                for _ in (0..usize::from(p.a.bits + p.b.bits) + shift % 16).step_by(16) {
                    columns[i] += i64::from(sign) * (word & 65535) as i64;
                    word >>= 16;
                    i += 1;
                }
            }
        }
    }
}

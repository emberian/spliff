//! The same Karatsuba plan builds the matrix and fills the product hints.
//! A leaf is shared when an odd split passes a digit through unchanged.
use super::*;

const DIGIT: usize = 26;

#[derive(Clone, Copy)]
struct Pair {
    wire: [u32; 2],
    bits: u8,
    index: usize,
}

#[derive(Clone)]
struct Product {
    a: Pair,
    b: Pair,
    out: u32,
    shifts: Vec<(usize, i8)>,
}

#[derive(Clone)]
pub(super) struct Products {
    inputs: Vec<Pair>,
    sums: Vec<(Pair, Pair, Pair)>,
    products: Vec<Product>,
    pub end: usize,
}

impl Products {
    pub fn new(width: usize, operands: [usize; 2], start: usize) -> Self {
        let square = operands[0] == operands[1];
        let digit = if square { 29 } else { DIGIT };
        let inputs: Vec<_> = (0..width)
            .step_by(digit)
            .enumerate()
            .map(|(index, i)| Pair {
                wire: operands.map(|offset| (2 + offset + i) as u32),
                bits: (width - i).min(digit) as u8,
                index,
            })
            .collect();
        let mut plan = Self {
            inputs: Vec::new(),
            sums: Vec::new(),
            products: Vec::new(),
            end: start,
        };
        if square {
            // The upper triangle suffices. Double cross terms in the
            // column equation, keeping every product link at most 58 bits.
            for (i, &a) in inputs.iter().enumerate() {
                for &b in &inputs[i..] {
                    plan.products.push(Product {
                        a,
                        b,
                        out: (2 + plan.end) as u32,
                        shifts: vec![(digit * (i + b.index), if i == b.index { 1 } else { 2 })],
                    });
                    plan.end += usize::from(a.bits + b.bits);
                }
            }
        } else {
            plan.split(&inputs, &[(0, 1)], inputs.len());
        }
        plan.inputs = inputs;
        // A shared digit can occur at opposite signs at the same power
        // of the radix. Combine first: those terms can extend beyond the
        // actual product width when the top limb is short.
        for p in &mut plan.products {
            p.shifts.retain(|&(_, sign)| sign != 0);
            let bits = usize::from(p.a.bits + p.b.bits);
            assert!(p.shifts.iter().all(|&(shift, _)| shift + bits <= 2 * width));
        }
        plan
    }

    fn split(&mut self, x: &[Pair], shifts: &[(usize, i8)], inputs: usize) {
        // Each sum can grow by one bit. Stop before a further sum could
        // require a 30 x 30 product, and multiply that small block directly.
        if x.len() == 1 || x.iter().any(|p| p.bits == 29) {
            for (i, &a) in x.iter().enumerate() {
                for (j, &b) in x.iter().enumerate() {
                    let p = match self
                        .products
                        .iter_mut()
                        .find(|p| p.a.index == a.index && p.b.index == b.index)
                    {
                        Some(p) => p,
                        None => {
                            assert!(a.bits + b.bits <= 59);
                            self.products.push(Product {
                                a,
                                b,
                                out: (2 + self.end) as u32,
                                shifts: Vec::new(),
                            });
                            self.end += usize::from(a.bits + b.bits);
                            self.products.last_mut().unwrap()
                        }
                    };
                    for &(s, c) in shifts {
                        let shift = s + DIGIT * (i + j);
                        if let Some((_, coeff)) = p.shifts.iter_mut().find(|entry| entry.0 == shift)
                        {
                            *coeff += c;
                        } else {
                            p.shifts.push((shift, c));
                        }
                    }
                }
            }
            return;
        }

        // With B = 2^(DIGIT*h), expand as
        // (1-B) lo*lo' + (B²-B) hi*hi' + B (lo+hi)*(lo'+hi').
        let h = x.len().div_ceil(2);
        let (lo, hi) = x.split_at(h);
        let mut sum = lo.to_vec();
        for ((dst, &a), &b) in sum.iter_mut().zip(lo).zip(hi) {
            let wire = (2 + self.end) as u32;
            let bits = a.bits.max(b.bits) + 1;
            *dst = Pair {
                wire: [wire, wire + u32::from(bits)],
                bits,
                index: inputs + self.sums.len(),
            };
            self.sums.push((a, b, *dst));
            self.end += 2 * usize::from(bits);
        }
        let offset = DIGIT * h;
        for (part, shift) in [(lo, 0), (hi, 2 * offset)] {
            let weights: Vec<_> = shifts
                .iter()
                .flat_map(|&(s, c)| [(s + shift, c), (s + offset, -c)])
                .collect();
            self.split(part, &weights, inputs);
        }
        let middle: Vec<_> = shifts.iter().map(|&(s, c)| (s + offset, c)).collect();
        self.split(&sum, &middle, inputs);
    }

    pub fn scratch_len(&self) -> usize {
        self.inputs.len() + self.sums.len()
    }

    // A shifted leaf supplies at most one radix-65536 digit to any column.
    pub fn column_bound(&self) -> i64 {
        self.products
            .iter()
            .flat_map(|p| &p.shifts)
            .map(|&(_, c)| i64::from(c).abs())
            .sum()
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
        for p in &self.products {
            for &(shift, sign) in &p.shifts {
                for bit in 0..usize::from(p.a.bits + p.b.bits) {
                    let k = shift + bit;
                    columns[k / 16].push((p.out + bit as u32, sign, (k % 16) as u8));
                }
            }
        }
    }

    pub fn write(&self, columns: &mut [i64], hints: &mut Row<'_>, values: &mut Vec<[u64; 2]>) {
        values.clear();
        for pair in &self.inputs {
            values.push(pair.wire.map(|w| {
                let bit = w as usize - 2;
                let mut x = hints.data[bit / 64] >> (bit % 64);
                if bit % 64 + pair.bits as usize > 64 {
                    x |= hints.data[bit / 64 + 1] << (64 - bit % 64);
                }
                x & ((1 << pair.bits) - 1)
            }));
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
            let bits = usize::from(p.a.bits + p.b.bits);
            hints.put(v, bits);
            for &(shift, sign) in &p.shifts {
                // A 58-bit leaf may start as late as bit 14 in a column.
                let mut word = u128::from(v) << (shift % 16);
                let count = (bits + shift % 16).div_ceil(16);
                for column in &mut columns[shift / 16..][..count] {
                    *column += i64::from(sign) * (word & 65535) as i64;
                    word >>= 16;
                }
            }
        }
        hints.pos = self.end;
    }
}

//! Qwen4 arithmetic compiled into a folded, masked SPLF60 opening.
//!
//! Each slab has the same number of rows. Packing unrelated gates next to one
//! another amortizes the commitment even when a layer has just one token.
//! The verifier builds the same slabs with empty hint columns. All wiring
//! across rows, including matrix applications, is transposed onto signed
//! ports *after* the initial commitment. No activation is a public tie.
use crate::Result;
use spliff_core::{
    field::{signed60, P60},
    srel::{SparseRow, WireLink},
    BitSliceOp, HotwireLinkSpec, OneHotChunkSpec, SrelBundle, TableSpec, Transcript, E4,
};
use spliff_prover::TableInputStream;
use spliff_verify::{
    links::protocol::{Projection, SignedColumn},
    VerifierKey,
};
use std::collections::BTreeMap;
use zeroize::Zeroizing;

const N: usize = 4096;
const CONST: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct V {
    id: u32,
    pub(super) n: i64,
}

fn lit(n: i64) -> V {
    V { id: CONST, n }
}

#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
enum Kind {
    Word(u8, bool),
    Rounded(u8),
    Product(u8, u8),
    Rom(u8),
}

struct Slab {
    base: usize,
    next: usize,
    // A dense prefix of each field, plus implicit zero rows.
    fields: Vec<(usize, usize, Zeroizing<Vec<i64>>)>,
    indicator: Option<(usize, usize)>,
}

struct Builder {
    proving: bool,
    spec: TableSpec,
    links: Vec<WireLink>,
    slabs: Vec<Slab>,
    cursors: BTreeMap<Kind, usize>,
    narrowed: BTreeMap<u32, V>,
    ports: Vec<(usize, usize)>,
    terms: Vec<(u32, i64)>,
    ends: Vec<(usize, i64)>,
    error: Option<String>,
}

impl Builder {
    fn new(proving: bool) -> Self {
        Self {
            proving,
            spec: TableSpec {
                name: "qwen4/arithmetic".into(),
                num_wires: 2,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: vec![],
                constraints: vec![],
                forward_schedule: vec![],
            },
            links: vec![],
            slabs: vec![],
            cursors: BTreeMap::new(),
            narrowed: BTreeMap::new(),
            ports: vec![],
            terms: vec![],
            ends: vec![],
            error: None,
        }
    }

    fn fail(&mut self, why: impl Into<String>) {
        if self.error.is_none() {
            self.error = Some(why.into());
        }
    }

    fn slab(&mut self, kind: Kind, layout: &[(u8, bool)], extra: usize) -> (usize, bool) {
        if let Some(&i) = self.cursors.get(&kind) {
            if self.slabs[i].next < N {
                return (i, false);
            }
        }
        let i = self.slabs.len();
        self.cursors.insert(kind, i);
        let mut s = Slab {
            base: self.ports.len(),
            next: 0,
            fields: vec![],
            indicator: None,
        };
        for &(bits, unsigned) in layout {
            // Append a constrained zero sign bit to unsigned ports. A
            // two's-complement column can now also open a nonnegative limb.
            let wire = self.spec.num_wires;
            let width = bits as usize + unsigned as usize;
            assert!((1..=59).contains(&width));
            self.ports.push((wire as usize, width));
            s.fields
                .push((wire as usize, bits as usize, Zeroizing::new(Vec::new())));
            if unsigned {
                self.spec
                    .constraints
                    .push(SparseRow::linear(vec![(wire + u32::from(bits), 1)]));
            }
            self.spec.num_wires += width as u32;
        }
        if extra > 0 {
            s.indicator = Some((self.spec.num_wires as usize, extra));
            self.spec.num_wires += extra as u32;
        }
        self.slabs.push(s);
        (i, true)
    }

    fn append<const M: usize>(&mut self, i: usize, values: [i64; M]) -> [V; M] {
        let s = &mut self.slabs[i];
        let row = s.next;
        s.next += 1;
        std::array::from_fn(|j| {
            let (wire, bits, data) = &mut s.fields[j];
            if self.proving {
                let n = values[j];
                let unsigned = self.ports[s.base + j].1 > *bits;
                let half = 1i64 << (*bits - 1);
                if !(if unsigned { 0..2 * half } else { -half..half }).contains(&n)
                    && self.error.is_none()
                {
                    self.error = Some(format!(
                        "Qwen4 value {n} outside {}{bits} at wire {wire}",
                        if unsigned { "u" } else { "i" }
                    ));
                }
                data.push(n);
            }
            V {
                id: ((s.base + j) * N + row) as u32,
                n: values[j],
            }
        })
    }

    fn word(&mut self, n: i64, bits: u8, unsigned: bool) -> V {
        let (i, _) = self.slab(Kind::Word(bits, unsigned), &[(bits, unsigned)], 0);
        self.append(i, [n])[0]
    }

    fn matrix_input(&mut self, x: V) -> V {
        if x.id == CONST {
            // Authenticated literals go directly into Fold::rhs. CONST is a
            // sentinel shared by every literal, never a cache key.
            if i32::try_from(x.n).is_err() {
                self.fail("matrix literal outside i32");
            }
            return x;
        }
        if self.ports[x.id as usize / N].1 <= 32 {
            return x;
        }
        if let Some(&v) = self.narrowed.get(&x.id) {
            return v;
        }
        let v = self.linear(&[(x, 1)], 0, 32, false);
        self.narrowed.insert(x.id, v);
        v
    }

    fn sign(&mut self, x: V) -> V {
        if x.id == CONST {
            return lit(-i64::from(x.n < 0));
        }
        let (wire, bits) = self.ports[x.id as usize / N];
        let port = (wire + bits - 1, 1);
        let j = self
            .ports
            .iter()
            .rposition(|&p| p == port)
            .unwrap_or_else(|| {
                self.ports.push(port);
                self.ports.len() - 1
            });
        V {
            id: (j * N + x.id as usize % N) as u32,
            n: -i64::from(x.n < 0),
        }
    }

    // sum k_i x_i = rhs. Constant operands are folded here, including
    // coefficients from the authenticated model and the position tables.
    fn eq(&mut self, terms: impl IntoIterator<Item = (V, i64)>, rhs: i64) {
        let mut target = i128::from(rhs);
        let mut check = target;
        for (x, k) in terms {
            check -= i128::from(x.n) * i128::from(k);
            if x.id == CONST {
                target -= i128::from(x.n) * i128::from(k);
            } else if k != 0 {
                self.terms.push((x.id, k));
            }
        }
        if self.proving && check != 0 {
            self.fail(format!(
                "Qwen4 equation {} residual {check}",
                self.ends.len()
            ));
        }
        self.ends.push((self.terms.len(), signed60(target) as i64));
    }

    fn linear(&mut self, terms: &[(V, i64)], offset: i64, bits: u8, unsigned: bool) -> V {
        let n = terms.iter().fold(i128::from(offset), |s, (x, k)| {
            s + i128::from(x.n) * i128::from(*k)
        });
        let y = self.word(n as i64, bits, unsigned);
        self.eq(terms.iter().copied().chain([(y, -1)]), -offset);
        y
    }

    // The hotwire link checks an unsigned product. Return all three ports
    // so the caller can substitute the result directly into its consumer.
    fn product_row(&mut self, x: i64, y: i64, a: u8, b: u8) -> [V; 3] {
        assert!(a + b <= 58);
        let (i, new) = self.slab(
            Kind::Product(a, b),
            &[(a, true), (b, true), (a + b, true)],
            0,
        );
        if new {
            let s = &self.slabs[i];
            let w = |j: usize| s.fields[j].0 as u32;
            self.links.push(WireLink::Product {
                table: 0,
                a: w(0),
                b: w(1),
                out: w(2),
                a_bits: a,
                b_bits: b,
            });
        }
        self.append(i, [x, y, x.wrapping_mul(y)])
    }

    // (x+A)(y+B) = xy + Bx + Ay + AB. Constrain each biased input
    // independently, then subtract the three correction terms in place.
    fn product_terms(&mut self, x: V, y: V, a: u8, b: u8) -> ([(V, i64); 3], i64) {
        let (l, r) = (1i64 << (a - 1), 1i64 << (b - 1));
        let [xx, yy, p] = self.product_row(x.n + l, y.n + r, a, b);
        self.eq([(xx, 1), (x, -1)], l);
        self.eq([(yy, 1), (y, -1)], r);
        ([(p, 1), (x, -r), (y, -l)], -l * r)
    }

    fn product(&mut self, x: V, y: V, a: u8, b: u8) -> V {
        let (terms, offset) = self.product_terms(x, y, a, b);
        self.linear(&terms, offset, a + b, false)
    }

    fn finish(mut self) -> Result<Compiled> {
        if let Some(e) = self.error {
            return Err(e.into());
        }
        let w = self.spec.num_wires;
        self.spec.num_hints = w - 2;
        self.spec.forward_schedule = (2..w)
            .map(|dst| BitSliceOp::Hint {
                dst,
                hint_idx: dst - 2,
            })
            .collect();
        let vk = VerifierKey::from_srel(SrelBundle {
            name: "spliff/qwen4/full/v1".into(),
            tables: vec![self.spec],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: Some(HotwireLinkSpec {
                bindings: self.links,
                regions: vec![],
                virtual_reads: vec![],
            }),
        });
        let mut rows = Packed {
            pitch: (w as usize - 2).div_ceil(64),
            data: Zeroizing::new(Vec::new()),
        };
        if self.proving {
            rows.data.resize(rows.pitch * N, 0);
            for s in &self.slabs {
                for &(wire, bits, ref data) in &s.fields {
                    for (r, &v) in data.iter().enumerate() {
                        rows.put(r, wire - 2, bits, v as u64);
                    }
                }
                if let Some((wire, _)) = s.indicator {
                    // Padding reads use entry zero and its actual ROM outputs.
                    for r in 0..N {
                        rows.put(
                            r,
                            wire - 2 + s.fields[0].2.get(r).copied().unwrap_or(0) as usize,
                            1,
                            1,
                        );
                    }
                }
            }
        }
        Ok(Compiled {
            vk,
            rows,
            ports: self.ports,
            terms: self.terms,
            ends: self.ends,
        })
    }
}

struct Packed {
    pitch: usize,
    data: Zeroizing<Vec<u64>>,
}
impl Packed {
    fn put(&mut self, r: usize, off: usize, bits: usize, v: u64) {
        let i = r * self.pitch + off / 64;
        let x = v & ((1 << bits) - 1);
        self.data[i] |= x << (off % 64);
        if off % 64 + bits > 64 {
            self.data[i + 1] |= x >> (64 - off % 64);
        }
    }
}
impl TableInputStream for Packed {
    fn packed_words(&self) -> Option<&[u64]> {
        Some(&self.data)
    }
    fn total_rows(&self) -> u64 {
        N as u64
    }
    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        public.fill(0);
        hints.fill(0);
        if count == 0 {
            return;
        }
        let pitch = count.div_ceil(32);
        for r in 0..count {
            let base = (r + start as usize) * self.pitch;
            for (w, field) in hints.chunks_exact_mut(pitch).enumerate() {
                field[r / 32] |= (((self.data[base + w / 64] >> (w % 64)) & 1) as u32) << (r % 32);
            }
        }
    }
}

struct Compiled {
    vk: VerifierKey,
    rows: Packed,
    ports: Vec<(usize, usize)>,
    terms: Vec<(u32, i64)>,
    ends: Vec<(usize, i64)>,
}

struct Fold {
    cols: Vec<SignedColumn>,
    rhs: E4,
}
impl Fold {
    fn add(&mut self, x: V, k: E4) {
        if x.id == CONST {
            self.rhs = self.rhs.sub(k.scale(signed60(x.n.into())));
        } else {
            self.add_id(x.id, k);
        }
    }
    fn add_id(&mut self, id: u32, k: E4) {
        let c = &mut self.cols[id as usize / N].weights[id as usize % N];
        *c = c.add(k);
    }
}

impl Compiled {
    fn draw(&self, tr: &mut Transcript) -> Fold {
        let mut f = Fold {
            cols: self
                .ports
                .iter()
                .map(|&(wire, bits)| SignedColumn {
                    table: 0,
                    wire,
                    bits,
                    weights: vec![E4::ZERO; N],
                })
                .collect(),
            rhs: E4::ZERO,
        };
        let mut start = 0;
        for &(end, rhs) in &self.ends {
            let k = tr.draw_e4(b"qwen4/wiring");
            f.rhs = f.rhs.add(k.scale(rhs as u64));
            for &(id, c) in &self.terms[start..end] {
                f.add_id(id, k.scale(signed60(c.into())));
            }
            start = end;
        }
        f
    }
}

use super::fixed::{self, Lut, SCALE};
const Q: i64 = SCALE as i64;

// For d = 2^s > 1, write raw = d*y + r + [y < 0] with signed s-bit r.
// The error belongs to [-d/2,d/2) for positive y and (-d/2,d/2] for
// negative y. At y = 0 both endpoints must be open, so exclude r = -d/2.
// The MSB port of y already opens -[y < 0]. No raw word is needed.
#[derive(Clone, Copy)]
struct Rounded {
    y: V,
    r: V,
    sign: V,
}

impl Rounded {
    fn terms(self, shift: u8) -> [(V, i64); 3] {
        [(self.y, 1 << shift), (self.r, 1), (self.sign, -1)]
    }
}

impl Builder {
    fn rounded(&mut self, raw: i64, shift: u8) -> Rounded {
        if shift == 0 {
            return Rounded {
                y: self.word(raw, 32, false),
                r: lit(0),
                sign: lit(0),
            };
        }
        assert!(shift <= 28);
        let d = 1i64 << shift;
        let y = (raw + d / 2 - i64::from(raw < 0)) >> shift;
        let r = raw - y * d - i64::from(y < 0);
        let (i, new) = self.slab(Kind::Rounded(shift), &[(32, false), (shift, false)], 0);
        if new {
            // popcount(y) + popcount(low bits of r) - msb(r) is in 0..=59
            // except at the forbidden pair, where it is -1. Six local bits
            // suffice. All-zero padding satisfies this row too.
            let count = self.spec.num_wires;
            let slab = &mut self.slabs[i];
            let start = slab.fields[0].0 as u32;
            let mut terms: Vec<_> = (start..count - 1).map(|w| (w, 1)).collect();
            terms.push((count - 1, -1));
            terms.extend((0..6).map(|j| (count + j, -(1i8 << j))));
            self.spec.constraints.push(SparseRow::linear(terms));
            // This count is read only on its own row, never by the projection.
            slab.fields
                .push((count as usize, 6, Zeroizing::new(Vec::new())));
            self.spec.num_wires += 6;
        }
        if self.proving {
            let ones = (y as u32).count_ones() + (r & (d / 2 - 1)).count_ones();
            self.slabs[i].fields[2]
                .2
                .push(i64::from(ones) - i64::from(r < 0));
        }
        let [y, r] = self.append(i, [y, r]);
        Rounded {
            y,
            r,
            sign: self.sign(y),
        }
    }

    // Substitute the same decomposition into a local affine numerator.
    fn round_linear(&mut self, terms: &[(V, i64)], offset: i64, shift: u8) -> V {
        let raw = terms.iter().fold(i128::from(offset), |n, (x, k)| {
            n + i128::from(x.n) * i128::from(*k)
        });
        // All callers have |raw| <= 2^59. Reject an out-of-range hint
        // before narrowing or adding the rounding offset.
        if raw.unsigned_abs() > 1 << 59 {
            self.fail("Qwen4 rounding numerator outside bounds");
            return lit(0);
        }
        let z = self.rounded(raw as i64, shift);
        self.eq(
            terms
                .iter()
                .copied()
                .chain(z.terms(shift).map(|(v, k)| (v, -k))),
            -offset,
        );
        z.y
    }

    // Floor after a half-unit offset. The correction is the signed one-bit
    // MSB (-1 for negatives), so both half-way cases round away from zero.
    fn round(&mut self, x: V, d: i64) -> V {
        assert!(d > 0 && d <= 1 << 26);
        if d == 1 {
            return self.linear(&[(x, 1)], 0, 32, false);
        }
        let sign = if d % 2 == 0 { self.sign(x) } else { lit(0) };
        let t = x.n + d / 2 + sign.n;
        let y = self.word(t.div_euclid(d), 32, false);
        let bits = (d - 1).ilog2() as u8 + 1;
        let r = self.word(t.rem_euclid(d), bits, true);
        self.eq([(x, 1), (sign, 1), (y, -d), (r, -1)], -d / 2);
        if d.count_ones() != 1 {
            self.linear(&[(r, -1)], d - 1, bits, true);
        }
        y
    }

    fn mul(&mut self, x: V, y: V) -> V {
        if x.id == CONST || y.id == CONST {
            let (x, y) = if y.id == CONST { (x, y) } else { (y, x) };
            if y.n == Q {
                return x;
            }
            if y.n == 0 {
                return lit(0);
            }
            // Constants are coefficients of a linear equation. Bound x
            // explicitly when the weight can exceed the Q20 unit interval.
            let x = if y.n.unsigned_abs() >= 1 << 26 {
                self.linear(&[(x, 1)], 0, 28, false)
            } else {
                x
            };
            return self.round_linear(&[(x, y.n)], 0, 20);
        }
        // HC post-gamma channels can exceed 256. A sigmoid's range leaves
        // room for a full signed Q20 input on the other side.
        let (x, y, a, b) = if self.ports[y.id as usize / N].1 <= 23 {
            (x, y, 32, 23)
        } else if self.ports[x.id as usize / N].1 <= 23 {
            (y, x, 32, 23)
        } else {
            (x, y, 29, 29)
        };
        let (terms, offset) = self.product_terms(x, y, a, b);
        self.round_linear(&terms, offset, 20)
    }

    fn accumulate_expert(&mut self, output: &mut [V], weight: V, down: &[V]) {
        // The weight is nonnegative (unsigned product input) and at most
        // one. Its product with a signed i32 therefore rounds into i32.
        self.linear(&[(weight, -1)], Q, 21, true);
        for (sum, &d) in output.iter_mut().zip(down) {
            let bias = 1i64 << 31;
            let [x, p, prod] = self.product_row(d.n + bias, weight.n, 32, 21);
            self.eq([(x, 1), (d, -1)], bias);
            self.eq([(p, 1), (weight, -1)], 0);
            // The sign of d gives the tie correction even at p=0, since
            // (Q/2 - 1) / Q and (Q/2) / Q both floor to zero. Substitute
            // the weighted quotient directly into the next running sum.
            // Each partial sum still has to fit i32 before the next add.
            let sign = self.sign(d);
            let t = d.n * weight.n + Q / 2 + sign.n;
            let rem = self.word(t & (Q - 1), 20, true);
            let next = self.word(sum.n + (t >> 20), 32, false);
            self.eq(
                [
                    (prod, 1),
                    (p, -bias),
                    (sign, 1),
                    (*sum, Q),
                    (next, -Q),
                    (rem, -1),
                ],
                -Q / 2,
            );
            *sum = next;
        }
    }

    fn relu(&mut self, x: V) -> V {
        let sign = self.sign(x);
        let neg = self.product(sign, x, 2, 34);
        self.linear(&[(x, 1), (neg, 1)], 0, 34, false)
    }

    // A high slice shares its sign bit and all its wires with the source.
    fn high(&mut self, x: V, shift: usize) -> V {
        let (wire, bits) = self.ports[x.id as usize / N];
        let port = (wire + shift, bits - shift);
        let j = self
            .ports
            .iter()
            .rposition(|&p| p == port)
            .unwrap_or_else(|| {
                self.ports.push(port);
                self.ports.len() - 1
            });
        V {
            id: (j * N + x.id as usize % N) as u32,
            n: x.n >> shift,
        }
    }
    fn sum_parts(&mut self, products: &[V], offset: i64) -> (V, V) {
        assert!(products.len() <= 8192);
        let high: Vec<_> = products.iter().map(|&p| self.high(p, 30)).collect();
        let low = products.iter().map(|p| p.n & ((1 << 30) - 1)).sum::<i64>() + offset;
        let carry = self.word(low >> 30, 15, true);
        let rem = self.word(low & ((1 << 30) - 1), 30, true);
        self.eq(
            products
                .iter()
                .map(|&x| (x, 1))
                .chain(high.iter().map(|&x| (x, -(1 << 30))))
                .chain([(rem, -1), (carry, -(1 << 30))]),
            -offset,
        );
        let top = self.linear(
            &high
                .into_iter()
                .chain([carry])
                .map(|x| (x, 1))
                .collect::<Vec<_>>(),
            0,
            44,
            false,
        );
        (rem, top)
    }

    fn dot(&mut self, a: &[V], b: &[V]) -> V {
        assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return lit(0);
        }
        // Causal convolution uses constant taps, including zero left padding.
        if b.iter().all(|y| y.id == CONST)
            && b.len() <= 4
            && b.iter().map(|y| y.n.unsigned_abs()).sum::<u64>() < 1 << 28
        {
            let terms: Vec<_> = a.iter().zip(b).map(|(&v, w)| (v, w.n)).collect();
            return self.round_linear(&terms, 0, 20);
        }
        if a.len() == 1 {
            return self.mul(a[0], b[0]);
        }
        let p: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| self.product(x, y, 29, 29))
            .collect();
        let (lo, hi) = self.sum_parts(&p, 0);
        let hi = self.linear(&[(hi, 1)], 0, 27, false);
        let sum = self.linear(&[(lo, 1), (hi, 1 << 30)], 0, 58, false);
        if a.len() < 128 {
            return self.round(sum, Q);
        }
        // PLE correlations can exceed the Q20 destination range. Compare
        // the full quotient against BOTH signed endpoints before clamping.
        let sign = self.sign(sum);
        let t = sum.n + Q / 2 + sign.n;
        let raw = self.word(t >> 20, 39, false);
        let rem = self.word(t & (Q - 1), 20, true);
        self.eq([(sum, 1), (sign, 1), (raw, -Q), (rem, -1)], -Q / 2);
        let lo = self.linear(&[(raw, 1)], -(i32::MIN as i64), 41, false);
        let hi = self.linear(&[(raw, -1)], i32::MAX as i64, 41, false);
        let s = self.sign(lo);
        let l = self.product(s, lo, 2, 41);
        let s = self.sign(hi);
        let h = self.product(s, hi, 2, 41);
        self.linear(&[(raw, 1), (l, 1), (h, -1)], 0, 32, false)
    }

    // Unsigned base-2^22 limbs. The intermediate carries are kept
    // separately so even a 110-bit RMS inequality is over the integers.
    fn digits(&mut self, x: V, count: usize) -> Vec<V> {
        assert!(count <= 2);
        let d: Vec<_> = (0..count)
            .map(|j| self.word((x.n >> (22 * j)) & ((1 << 22) - 1), 22, true))
            .collect();
        self.eq(
            d.iter()
                .enumerate()
                .map(|(i, &v)| (v, 1 << (22 * i)))
                .chain([(x, -1)]),
            0,
        );
        d
    }
    fn wide_mul(&mut self, x: &[V], y: &[V]) -> Vec<V> {
        let mut carry = lit(0);
        let mut z = vec![];
        for k in 0..x.len() + y.len() - 1 {
            let mut terms = vec![(carry, 1)];
            for (i, &a) in x.iter().enumerate().take(k + 1) {
                if let Some(&b) = y.get(k - i) {
                    terms.push((self.product(a, b, 23, 23), 1));
                }
            }
            let total = terms.iter().map(|(x, _)| x.n).sum::<i64>();
            let d = self.word(total & ((1 << 22) - 1), 22, true);
            carry = self.word(total >> 22, 26, true);
            self.eq(terms.into_iter().chain([(d, -1), (carry, -(1 << 22))]), 0);
            z.push(d);
        }
        z.push(self.linear(&[(carry, 1)], 0, 22, true));
        z
    }
    fn ge(&mut self, x: &[V], y: &[V], strict: bool) {
        let mut borrow = lit(strict as i64);
        for i in 0..x.len().max(y.len()) {
            let a = x.get(i).copied().unwrap_or(lit(0));
            let b = y.get(i).copied().unwrap_or(lit(0));
            let t = a.n - b.n - borrow.n;
            let d = self.word(t & ((1 << 22) - 1), 22, true);
            let next = self.word((t < 0) as i64, 1, true);
            self.eq([(a, 1), (b, -1), (borrow, -1), (d, -1), (next, 1 << 22)], 0);
            borrow = next;
        }
        self.eq([(borrow, 1)], 0);
    }
    fn norm(&mut self, x: &[V], l2: bool) -> Vec<V> {
        let n = if l2 { 1 } else { x.len() };
        let squares: Vec<_> = x.iter().map(|&v| self.product(v, v, 29, 29)).collect();
        let (lo, hi) = self.sum_parts(&squares, n as i64 * fixed::EPS as i64);
        let mut d = self.digits(lo, 2);
        // Move the top 8 bits of lo in front of the high limb.
        let rest = self.linear(&[(d[1], 1), (hi, 256)], 0, 52, true);
        let high = self.word(rest.n >> 22, 30, true);
        let low = self.word(rest.n & ((1 << 22) - 1), 22, true);
        self.eq([(rest, 1), (low, -1), (high, -(1 << 22))], 0);
        d[1] = low;
        d.extend(self.digits(high, 2));
        let scale = if self.proving {
            fixed::inverse(&x.iter().map(|v| v.n as i32).collect::<Vec<_>>(), l2) as i64
        } else {
            1
        };
        let s = self.word(scale, 39, true);
        #[cfg(test)]
        mutations::mark("inverse RMS", s);
        self.linear(&[(s, 1)], -1, 39, true);
        let next = self.linear(&[(s, 1)], 1, 40, true);
        let target = [lit(0), lit(0), lit(0), lit(0), lit((n as i64) << 8)];
        let a = self.digits(s, 2);
        let b = self.digits(next, 2);
        for (z, upper) in [(&a, false), (&b, true)] {
            let sq = self.wide_mul(z, z);
            let prod = self.wide_mul(&sq, &d);
            if upper {
                self.ge(&prod, &target, true);
            } else {
                self.ge(&target, &prod, false);
            }
        }
        x.iter()
            .map(|&v| {
                // s = a0 + 2^22 a1. Use (v + 2^28) for both unsigned
                // products. Its bias contributes exactly 2^6 s to the
                // high limb and nothing to the low 22 bits.
                let [u, lo, p] = self.product_row(v.n + (1 << 28), a[0].n, 29, 22);
                let [w, upper, q] = self.product_row(v.n + (1 << 28), a[1].n, 29, 22);
                self.eq([(u, 1), (v, -1)], 1 << 28);
                self.eq([(w, 1), (u, -1)], 0);
                self.eq([(lo, 1), (a[0], -1)], 0);
                self.eq([(upper, 1), (a[1], -1)], 0);
                let carry = self.high(p, 22);
                let hi = self.linear(&[(q, 1), (carry, 1), (s, -64)], 0, 36, false);
                // Bound the upper limb before scaling. The difference
                // from the reconstructed numerator is < 2^57 + 2^59 + 2^27.
                self.round_linear(&[(p, 1), (carry, -(1 << 22)), (hi, 1 << 22)], 0, 28)
            })
            .collect()
    }
}

// Signed powers of two keep each ROM coefficient inside SparseRow's
// compact weight encoding without changing the integer relation.
fn weighted(terms: &mut Vec<(u32, i8, u8)>, wire: u32, k: i64) {
    let mut m = k.unsigned_abs();
    while m != 0 {
        terms.push((wire, k.signum() as i8, m.trailing_zeros() as u8));
        m &= m - 1;
    }
}

impl Builder {
    // x = |x| - 2 [x < 0] |x|. The product row itself supplies
    // both the magnitude and the negative part for SiLU/softplus.
    fn abs(&mut self, x: V) -> (V, V, V) {
        let s = self.sign(x);
        let [a, bit, neg] = self.product_row(x.n.abs(), -s.n, 33, 1);
        self.eq([(s, 1), (bit, 1)], 0);
        self.eq([(a, 1), (neg, -2), (x, -1)], 0);
        (a, s, neg)
    }

    // Returns the indicator of x >= n, where x is a short nonnegative word.
    fn at_least(&mut self, x: V, n: i64) -> V {
        let bits = self.ports[x.id as usize / N].1 as u8;
        let t = self.linear(&[(x, 1)], -n, bits, false);
        let s = self.sign(t);
        self.linear(&[(s, 1)], 1, 1, true)
    }

    fn signed_sqrt(&mut self, x: V) -> V {
        let (a, sign, _) = self.abs(x);
        let live = self.at_least(a, 1);
        let bigger = self.at_least(a, 2);
        let correction = fixed::EPS as i64 - Q;
        let d = self.linear(
            &[(a, Q), (live, correction), (bigger, -correction)],
            0,
            54,
            true,
        );
        let z = self.word((d.n.max(0) as u64).isqrt() as i64, 27, true);
        let sq = self.product(z, z, 28, 28);
        self.linear(&[(d, 1), (sq, -1)], 0, 29, true);
        self.linear(&[(sq, 1), (z, 2), (d, -1)], 0, 29, true);
        let neg = self.product(sign, z, 2, 28);
        self.linear(&[(z, 1), (neg, 2)], 0, 32, false)
    }

    // One 10-bit, one-chunk Shout read. The address, base and slope
    // constraints all use the same 1024 indicators. Entry zero is the
    // origin of the two output columns so that zero-filled padding is valid.
    fn lookup(&mut self, kind: Lut, idx: V) -> (V, V) {
        let sample = |i| i64::from(fixed::sample(kind, i));
        let lo = sample(0);
        let slope = sample(1) - lo;
        let (i, new) = self.slab(
            Kind::Rom(kind as u8),
            &[(10, true), (23, false), (18, false)],
            1024,
        );
        if new {
            let s = &self.slabs[i];
            let start = s.indicator.unwrap().0 as u32;
            self.spec.onehot_chunks.push(OneHotChunkSpec {
                base_wire: start,
                log_width: 10,
            });
            for (j, &(wire, bits, _)) in s.fields.iter().enumerate() {
                let mut terms = vec![];
                for b in 0..bits {
                    terms.push((
                        (wire + b) as u32,
                        if j > 0 && b + 1 == bits { -1 } else { 1 },
                        b as u8,
                    ));
                }
                for a in 0..1024 {
                    let val = [a as i64, sample(a) - lo, sample(a + 1) - sample(a) - slope][j];
                    weighted(&mut terms, start + a as u32, -val);
                }
                self.spec.constraints.push(SparseRow::weighted(terms));
            }
        }
        let a = (idx.n & 1023) as usize;
        let [addr, y, z] = self.append(
            i,
            [a as i64, sample(a) - lo, sample(a + 1) - sample(a) - slope],
        );
        self.eq([(idx, 1), (addr, -1)], 0);
        (
            self.linear(&[(y, 1)], lo, 23, false),
            self.linear(&[(z, 1)], slope, 18, false),
        )
    }

    fn lut(&mut self, kind: Lut, x: V) -> V {
        let (abs, sign, neg) = self.abs(x);
        let hi = self.word(abs.n >> 24, 9, true);
        let idx = self.word((abs.n >> 14) & 1023, 10, true);
        let frac = self.word(abs.n & 16383, 14, true);
        self.eq([(abs, 1), (hi, -(1 << 24)), (idx, -16384), (frac, -1)], 0);
        let (lo, slope) = self.lookup(kind, idx);
        let ([product, a, b], offset) = self.product_terms(frac, slope, 15, 18);
        let y = self.round_linear(&[(lo, 16384), product, a, b], offset, 14);
        let tail = self.at_least(hi, 1);
        let [biased, flag, drop] = self.product_row(y.n + (1 << 22), tail.n, 23, 1);
        self.eq([(biased, 1), (y, -1)], 1 << 22);
        self.eq([(flag, 1), (tail, -1)], 0);
        let base = self.linear(&[(y, 1), (drop, -1), (tail, 1 << 22)], 0, 23, false);
        match kind {
            Lut::Exp => {
                // The graph uses Exp only on decays and nonpositive scores.
                self.linear(&[(x, -1)], 0, 33, true);
                base
            }
            Lut::Sigmoid => {
                let prod = self.product(base, sign, 23, 2);
                self.linear(&[(sign, Q), (prod, -2), (base, -1)], Q, 22, true)
            }
            Lut::Silu | Lut::Softplus => {
                self.linear(&[(base, 1), (abs, 1), (neg, -1)], 0, 32, false)
            }
        }
    }

    fn softmax(&mut self, x: &[V]) -> Vec<V> {
        if x.is_empty() {
            return vec![];
        }
        let mut max = x[0];
        for &v in &x[1..] {
            let diff = self.linear(&[(v, 1), (max, -1)], 0, 33, false);
            let up = self.relu(diff);
            max = self.linear(&[(max, 1), (up, 1)], 0, 32, false);
        }
        let exp: Vec<_> = x
            .iter()
            .map(|&v| {
                let delta = self.linear(&[(v, 1), (max, -1)], 0, 33, false);
                self.lut(Lut::Exp, delta)
            })
            .collect();
        let sum = self.linear(
            &exp.iter().map(|&e| (e, 1)).collect::<Vec<_>>(),
            0,
            29,
            true,
        );
        self.linear(&[(sum, 1)], -1, 29, true);
        exp.into_iter()
            .map(|e| {
                let y = self.word(
                    i64::from(fixed::round_div(
                        i128::from(e.n) * i128::from(Q),
                        sum.n.max(1).into(),
                    )),
                    21,
                    true,
                );
                let p = self.product(y, sum, 22, 30);
                // 0 <= 2*e*Q + sum - 2*y*sum < 2*sum.
                let r = self.linear(&[(e, 2 * Q), (p, -2), (sum, 1)], 0, 30, true);
                self.linear(&[(sum, 2), (r, -1)], -1, 30, true);
                y
            })
            .collect()
    }

    fn rank(&mut self, x: &[V], ids: &[usize]) {
        for (i, &a) in ids.iter().enumerate() {
            for b in 0..x.len() {
                if ids.contains(&b) {
                    if ids.get(i + 1) != Some(&b) {
                        continue;
                    }
                } else if i + 1 != ids.len() {
                    continue;
                }
                self.linear(&[(x[a], 1), (x[b], -1)], -i64::from(b < a), 33, true);
            }
        }
    }
}

use super::prove::Boundary;
use spliff_core::{
    field::{inner60, slots60, sub60, transform_ring60, PM60_D, PM60_RANK},
    Ring60,
};

// Independent module commitment between neighboring layers. The 144
// blinding rings are fresh on every edge and private to both openings.
// Each hidden Q20 field is split into two short digits. The opening checks
// all 26 ring equations in the same masked projection as the model.
struct Edge {
    digits: Vec<V>,
    image: Vec<u64>,
}

fn edge_keys(n: usize) -> impl Iterator<Item = Vec<Ring60>> {
    let mut reader = blake3::Hasher::new_derive_key("spliff/qwen4/boundary/v1")
        .update(&(n as u64).to_le_bytes())
        .finalize_xof();
    let mut data = [0u8; 8192];
    let mut i = data.len();
    (0..PM60_RANK).map(move |_| {
        (0..n)
            .map(|_| {
                std::array::from_fn(|_| loop {
                    if i == data.len() {
                        reader.fill(&mut data);
                        i = 0;
                    }
                    let x =
                        u64::from_le_bytes(data[i..i + 8].try_into().unwrap()) & ((1 << 60) - 1);
                    i += 8;
                    if x < P60 {
                        break x;
                    }
                })
            })
            .collect()
    })
}
fn adjoint(x: &mut Ring60) {
    x[1..].reverse();
    for z in &mut x[1..] {
        *z = sub60(0, *z);
    }
}
impl Edge {
    fn new(b: &mut Builder, values: &[V], boundary: &mut Boundary) -> Self {
        let mut digits: Vec<_> = boundary
            .mask
            .iter()
            .map(|&x| b.word(x, 12, false))
            .collect();
        for &x in values {
            let lo = b.word(x.n & 65535, 16, true);
            let hi = b.word(x.n >> 16, 16, false);
            b.eq([(lo, 1), (hi, 65536), (x, -1)], 0);
            digits.extend([lo, hi]);
        }
        assert_eq!(digits.len() % PM60_D, 0);
        if b.proving && boundary.image.is_empty() {
            let rings = Zeroizing::new(
                digits
                    .as_chunks::<PM60_D>()
                    .0
                    .iter()
                    .map(|chunk| slots60(&chunk.map(|v| v.n)))
                    .collect::<Vec<_>>(),
            );
            boundary.image = edge_keys(rings.len())
                .flat_map(|k| {
                    let mut out = inner60(&k, &rings);
                    transform_ring60(&mut out, true);
                    out
                })
                .collect();
        }
        Self {
            digits,
            image: boundary.image.clone(),
        }
    }
    fn project(&self, tr: &mut Transcript, f: &mut Fold) {
        let n = self.digits.len() / PM60_D;
        let mut a = vec![[[0u64; PM60_D]; 4]; n];
        for (keys, block) in edge_keys(n).zip(self.image.chunks_exact(PM60_D)) {
            let coins: [E4; PM60_D] = std::array::from_fn(|j| {
                let k = tr.draw_e4(b"qwen4/edge");
                f.rhs = f.rhs.add(k.scale(block[j]));
                k
            });
            for j in 0..4 {
                let mut c = coins.map(|v| v.0[j]);
                adjoint(&mut c);
                transform_ring60(&mut c, false);
                for (dst, key) in a.iter_mut().zip(&keys) {
                    let p = inner60(std::slice::from_ref(key), std::slice::from_ref(&c));
                    for (x, y) in dst[j].iter_mut().zip(p) {
                        *x = spliff_core::field::add60(*x, y);
                    }
                }
            }
        }
        for (mut p, chunk) in a.into_iter().zip(self.digits.chunks_exact(PM60_D)) {
            for v in &mut p {
                transform_ring60(v, true);
                adjoint(v);
            }
            for (i, &x) in chunk.iter().enumerate() {
                f.add(x, E4(std::array::from_fn(|j| p[j][i])));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Example(Compiled, Edge);
    impl Projection for Example {
        fn columns(&self) -> usize {
            self.0.ports.len()
        }
        fn wide_panels(&self) -> bool {
            true
        }
        fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, E4)> {
            let mut f = self.0.draw(tr);
            self.1.project(tr, &mut f);
            Some((f.cols, f.rhs))
        }
    }
    fn build(proving: bool, edge: &mut Boundary) -> Result<Example> {
        let mut b = Builder::new(proving);
        let values = [
            -17 * SCALE,
            -(SCALE + 19),
            -17,
            -1,
            0,
            1,
            17,
            SCALE + 19,
            18 * SCALE,
        ];
        let xs: Vec<_> = values
            .iter()
            .map(|&v| b.word(if proving { v.into() } else { 0 }, 32, false))
            .collect();
        let ns = b.norm(&xs, false);
        let sm = b.softmax(&xs);
        let want = fixed::norm(&values, false);
        let prob = fixed::softmax(&values);
        for (i, &x) in xs.iter().enumerate() {
            b.eq([(ns[i], 1)], want[i].into());
            b.eq([(sm[i], 1)], prob[i].into());
            let z = b.signed_sqrt(x);
            b.eq([(z, 1)], fixed::signed_sqrt(values[i]).into());
            for k in [Lut::Silu, Lut::Sigmoid, Lut::Softplus] {
                let z = b.lut(k, x);
                b.eq([(z, 1)], fixed::lut(k, values[i]).into());
            }
        }
        let link = Edge::new(
            &mut b,
            &xs.iter().copied().cycle().take(32).collect::<Vec<_>>(),
            edge,
        );
        Ok(Example(b.finish()?, link))
    }

    #[test]
    fn signed_remainders_and_zero_tie() {
        for s in 0..=28 {
            let mut b = Builder::new(true);
            let d = 1i64 << s;
            for k in [-19, -2, -1, 0, 1, 2, 19] {
                for delta in [-1, 0, 1] {
                    let raw = k * d + d / 2 + delta;
                    let z = b.rounded(raw, s);
                    assert_eq!(z.y.n, i64::from(fixed::rescale(raw, s)));
                    assert_eq!(z.terms(s).iter().map(|(x, c)| x.n * c).sum::<i64>(), raw);
                }
            }
            for y in [i32::MIN, i32::MAX] {
                assert_eq!(b.rounded(i64::from(y) * d, s).y.n, i64::from(y));
            }
            assert!(b.error.is_none());
            assert!(b.ends.is_empty());
            if s == 0 {
                assert_eq!(b.spec.num_wires, 2 + 32);
                continue;
            }
            assert_eq!(b.spec.num_wires, 2 + 32 + u32::from(s) + 6);
            let check = |bits: u128| {
                b.spec.constraints[0]
                    .coefficients()
                    .map(|(w, k)| k * ((bits >> (w - 2)) & 1) as i64)
                    .sum::<i64>()
            };
            assert_eq!(check(0), 0);
            // Check the emitted row with every possible slack at y=0, r=-d/2.
            for count in 0..64u128 {
                assert_ne!(check((1 + 2 * count) << (31 + s)), 0);
            }
            let fields = &b.slabs[0].fields;
            for i in 0..b.slabs[0].next {
                let y = fields[0].2[i] as u32;
                let r = fields[1].2[i] & (d - 1);
                let count = fields[2].2[i];
                assert!((0..64).contains(&count));
                assert_eq!(
                    check(u128::from(y) | ((r as u128) << 32) | ((count as u128) << (32 + s))),
                    0
                );
            }
        }
    }

    #[test]
    fn matrix_inputs_reuse_ports_and_distinguish_literals() {
        let mut b = Builder::new(true);
        let x = b.word(i32::MIN.into(), 32, false);
        for _ in 0..20 {
            assert_eq!(b.matrix_input(x).id, x.id);
        }
        for n in [-1, 0, 1] {
            let v = b.matrix_input(lit(n));
            assert_eq!((v.id, v.n), (CONST, n));
        }
        assert!(b.ends.is_empty());
        let wide = b.word(7, 39, false);
        let narrowed = b.matrix_input(wide);
        assert_ne!(narrowed.id, wide.id);
        assert_eq!(b.matrix_input(wide).id, narrowed.id);
        assert_eq!(b.ends.len(), 1);
        assert!(b.error.is_none());
        let overflow = b.word(1 << 31, 39, false);
        b.matrix_input(overflow);
        assert!(b.error.is_some());
    }

    #[test]
    fn expert_rounds_before_accumulating() {
        let mut b = Builder::new(true);
        let mut sums = [lit(0); 4];
        let mut want = [0i32; 4];
        for w in [0, SCALE / 2, SCALE / 2, SCALE] {
            let values = [-3, -1, 1, 3];
            let down = values.map(|n| b.word(i64::from(n), 32, false));
            let p = b.word(i64::from(w), 21, true);
            b.accumulate_expert(&mut sums, p, &down);
            for i in 0..4 {
                want[i] += fixed::mul(values[i], w);
                assert_eq!(sums[i].n, i64::from(want[i]));
            }
        }
        assert!(b.error.is_none());
        // A later expert cannot hide an overflowing partial sum.
        let mut sum = [lit(i32::MAX.into())];
        b.accumulate_expert(&mut sum, lit(Q), &[lit(1)]);
        assert!(b.error.is_some());
    }

    #[test]
    fn nonlinear_rows() -> Result<()> {
        build(true, &mut Boundary::fresh()?)?;
        Ok(())
    }

    #[test]
    #[ignore = "real folded PCS opening"]
    fn masked_boundary() -> Result<()> {
        let mut edge = Boundary::fresh()?;
        let p = build(true, &mut edge)?;
        let profile = spliff_core::TerminalProfile::CompactZk;
        let proof =
            spliff_prover::folded::prove_projected(&p.0.vk, b"graph", &[&p.0.rows], profile, &p)
                .map_err(|e| format!("prove: {e:?}"))?;
        let check = |v: &Example| {
            spliff_verify::folded::verify_projected(&v.0.vk, b"graph", &proof, profile, vec![N], v)
                .is_some()
        };
        let mut v = build(false, &mut edge)?;
        assert!(check(&v));
        v.1.image[0] ^= 1;
        assert!(!check(&v));
        Ok(())
    }
}

use super::{
    graph::{self, Graph},
    FullQwen4Catalog, FullTrace, LinearTrace, PleConfig, HIDDEN, STREAMS, VOCAB,
};
use spliff_prover::{FusedTableEngine, ProveError};
use std::cell::{Cell, RefCell};

pub(super) type Fetch<'a> = dyn Fn(&str, usize) -> Result<Vec<u8>> + 'a;
type Key = (String, usize, usize);

enum Output {
    Rounded(Vec<Rounded>),
    // The winning dot and all losing slacks. No losing logit is opened.
    Argmax {
        winner: usize,
        raw: V,
        score: V,
        signs: [V; 2],
        slack: Vec<V>,
    },
}
struct Matrix {
    weights: Vec<i16>,
    shifts: Vec<u8>,
    calls: Vec<(Vec<V>, Output)>,
}

struct Program<'a> {
    catalog: &'a FullQwen4Catalog,
    fetch: &'a Fetch<'a>,
    b: RefCell<Builder>,
    route: RefCell<Vec<u8>>,
    cursor: Cell<usize>,
    matrices: RefCell<BTreeMap<Key, Matrix>>,
    trace: RefCell<std::collections::VecDeque<&'a LinearTrace>>,
    winner: Cell<usize>,
    engine: Option<&'a dyn FusedTableEngine>,
}

fn ceiling(limit: i64, shift: u8) -> i64 {
    let d = 1i64 << shift;
    limit * d + d / 2 - i64::from(shift != 0 && limit >= 0)
}

impl Program<'_> {
    fn logits(&self, b: &mut Builder, raw: &[i64], shifts: &[u8]) -> Result<(Vec<V>, Output)> {
        let winner = self.winner.get();
        if raw.len() != VOCAB || winner >= VOCAB {
            return Err("missing requested output token".into());
        }
        let dot = b.word(raw[winner], 59, false);
        let score = b.round(dot, 1 << shifts[winner]);
        let less = b.linear(&[(score, 1)], -1, 32, false);
        let signs = [b.sign(score), b.sign(less)];
        let accelerated = match self
            .engine
            .filter(|_| b.proving)
            .map(|e| e.dominance_raw(raw, shifts, winner, score.n as i32))
        {
            Some(Ok(m)) if m.len() + 1 == VOCAB => Some(m),
            None | Some(Err(ProveError::Unsupported)) => None,
            _ => return Err("invalid device argmax".into()),
        };
        let mut slack = Vec::with_capacity(VOCAB - 1);
        for (j, (&v, &s)) in raw.iter().zip(shifts).enumerate() {
            if j == winner {
                continue;
            }
            let limit = score.n - i64::from(j < winner);
            let m = accelerated
                .as_ref()
                .map_or_else(|| ceiling(limit, s) - v, |a| a[slack.len()]);
            slack.push(b.word(m, 58, true));
        }
        // Graph::argmax below consumes the requested id. The terminal
        // inequality is checked in the projected raw accumulator directly.
        Ok((
            vec![],
            Output::Argmax {
                winner,
                raw: dot,
                score,
                signs,
                slack,
            },
        ))
    }
}

impl Graph<V> for Program<'_> {
    fn config(&self) -> &PleConfig {
        self.catalog.ple()
    }
    fn constant(&self, x: i32) -> V {
        lit(x.into())
    }
    fn add(&self, x: V, y: V) -> V {
        // Reuse a bounded term at the start of a sum.
        if x.id == CONST
            && x.n == 0
            && y.id != CONST
            && self.b.borrow().ports[y.id as usize / N].1 <= 32
        {
            return y;
        }
        self.b.borrow_mut().linear(&[(x, 1), (y, 1)], 0, 32, false)
    }
    fn sub(&self, x: V, y: V) -> V {
        self.b.borrow_mut().linear(&[(x, 1), (y, -1)], 0, 32, false)
    }
    fn mul(&self, x: V, y: V) -> V {
        self.b.borrow_mut().mul(x, y)
    }
    fn accumulate_expert(&self, output: &mut [V], weight: V, down: &[V]) {
        self.b.borrow_mut().accumulate_expert(output, weight, down);
    }
    fn div_int(&self, x: V, n: i32) -> V {
        self.b.borrow_mut().round(x, n.into())
    }
    fn dot(&self, a: &[V], b: &[V]) -> V {
        self.b.borrow_mut().dot(a, b)
    }
    fn lut(&self, kind: Lut, x: V) -> V {
        self.b.borrow_mut().lut(kind, x)
    }
    fn relu(&self, x: V) -> V {
        self.b.borrow_mut().relu(x)
    }
    fn signed_sqrt(&self, x: V) -> V {
        self.b.borrow_mut().signed_sqrt(x)
    }
    fn norm(&self, x: &[V], l2: bool) -> Vec<V> {
        self.b.borrow_mut().norm(x, l2)
    }
    fn softmax(&self, x: &[V]) -> Vec<V> {
        let p = self.b.borrow_mut().softmax(x);
        #[cfg(test)]
        if matches!(x.len(), 1 | 2) {
            mutations::mark("attention score", x[0]);
            mutations::mark("softmax weight", p[0]);
        }
        p
    }
    fn argmax(&self, _x: &[V]) -> Result<u32> {
        Ok(self.winner.get() as u32)
    }
    fn top(&self, x: &[V], k: usize) -> Vec<usize> {
        let mut b = self.b.borrow_mut();
        let mut addresses = self.route.borrow_mut();
        let first = self.cursor.get();
        let ids = if b.proving {
            let mut ids = (0..x.len()).collect::<Vec<_>>();
            ids.sort_unstable_by_key(|&i| (std::cmp::Reverse(x[i].n), i));
            ids.truncate(k);
            addresses.extend(ids.iter().map(|&i| i as u8));
            ids
        } else {
            let bytes = addresses.get(first..first + k).unwrap_or_default();
            if bytes.len() != k
                || bytes
                    .iter()
                    .enumerate()
                    .any(|(i, &j)| j as usize >= x.len() || bytes[..i].contains(&j))
            {
                b.fail("invalid Qwen4 expert addresses");
                (0..k).collect()
            } else {
                bytes.iter().map(|&v| v as usize).collect()
            }
        };
        self.cursor.set(first + k);
        b.rank(x, &ids);
        ids
    }
    fn rope(&self, pos: usize) -> [(V, V); 32] {
        fixed::rope(pos).map(|(a, b)| (lit(a.into()), lit(b.into())))
    }
    fn read(&self, name: &str, first: usize, n: usize) -> Result<Vec<V>> {
        let values = self.catalog.read_from(name, first, n, self.fetch)?;
        Ok(values.into_iter().map(|v| lit(v.into())).collect())
    }
    fn linear(&self, name: &str, first: usize, n: usize, x: &[V]) -> Result<Vec<V>> {
        let mut b = self.b.borrow_mut();
        let mut jobs = self.matrices.borrow_mut();
        if x.is_empty() || x.len() > 8192 {
            return Err(format!("bad matrix input width for {name}").into());
        }
        let key = (name.to_owned(), first, n);
        let head = name == "output.weight";
        let trace = if b.proving {
            self.trace.borrow_mut().pop_front()
        } else {
            None
        };
        let mut raw = vec![0i64; n];
        if let Some(t) = trace {
            if t.name != name
                || t.first_row != first
                || t.raw.len() != n
                || t.raw.iter().any(|x| x.unsigned_abs() >= 1 << 58)
                || !t
                    .input
                    .iter()
                    .map(|&v| i64::from(v))
                    .eq(x.iter().map(|v| v.n))
            {
                return Err(format!("unmatched trace for {name}").into());
            }
            raw.copy_from_slice(&t.raw);
        }
        let job = match jobs.entry(key) {
            std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::btree_map::Entry::Vacant(o) => {
                let mut weights = vec![];
                let mut shifts = vec![];
                for i in (0..n).step_by(8192) {
                    let len = (n - i).min(8192);
                    let (w, s) = self.catalog.matrix_from(name, first + i, len, self.fetch)?;
                    if w.len() != x.len() * len || s.len() != len || s.iter().any(|&s| s > 24) {
                        return Err(format!("bad matrix shape for {name}").into());
                    }
                    if head && b.proving && trace.is_none() {
                        matvec(&w, x, &mut raw[i..i + len]);
                    }
                    if !head {
                        weights.extend(w);
                    }
                    shifts.extend(s);
                }
                o.insert(Matrix {
                    weights,
                    shifts,
                    calls: vec![],
                })
            }
        };
        if job.calls.first().is_some_and(|(v, _)| v.len() != x.len()) {
            return Err(format!("inconsistent matrix input width for {name}").into());
        }
        if b.proving && trace.is_none() && !head {
            matvec(&job.weights, x, &mut raw);
        }
        if let Some(t) = trace {
            if t.shifts != job.shifts
                || !raw
                    .iter()
                    .zip(&job.shifts)
                    .map(|(&x, &s)| fixed::rescale(x, s))
                    .eq(t.output.iter().copied())
            {
                return Err(format!("wrong quantization trace for {name}").into());
            }
        }
        let (y, out) = if head {
            if first != 0 || !job.calls.is_empty() {
                return Err("expected a single vocabulary projection".into());
            }
            self.logits(&mut b, &raw, &job.shifts)?
        } else {
            let rounded: Vec<_> = raw
                .into_iter()
                .zip(&job.shifts)
                .map(|(v, &s)| b.rounded(v, s))
                .collect();
            #[cfg(test)]
            if name.ends_with(".ffn_down_exps.weight") {
                if let Some(z) = rounded.iter().find(|z| z.r.id != CONST) {
                    mutations::mark("down quotient", z.y);
                    mutations::mark("down remainder", z.r);
                }
            }
            let y = rounded.iter().map(|z| z.y).collect();
            (y, Output::Rounded(rounded))
        };
        // At most 8192 * 2^15 * 2^31 = 2^59, including both signed minima.
        // A reconstruction has magnitude <= 2^55 + 2^23 (shift <= 24).
        // Even the head's 58-bit slack plus threshold leaves the difference
        // strictly below P60, so agreement in the field is integer equality.
        let bounded = x.iter().map(|&v| b.matrix_input(v)).collect();
        job.calls.push((bounded, out));
        Ok(y)
    }
}

fn matvec(w: &[i16], x: &[V], raw: &mut [i64]) {
    let dot = |r: &[i16]| r.iter().zip(x).map(|(&w, x)| i64::from(w) * x.n).sum();
    #[cfg(not(target_family = "wasm"))]
    {
        use rayon::prelude::*;
        raw.par_iter_mut()
            .zip(w.par_chunks_exact(x.len()))
            .for_each(|(y, row)| *y = dot(row));
    }
    #[cfg(target_family = "wasm")]
    for (v, row) in raw.iter_mut().zip(w.chunks_exact(x.len())) {
        *v = dot(row);
    }
}

// Transpose in 30-bit digits. At most 8192 terms of magnitude < 2^45
// reach one signed i64 accumulator, including the SIMD128 implementation.
fn transpose(
    w: &[i16],
    r: &[E4],
    cols: usize,
    engine: Option<&dyn FusedTableEngine>,
) -> Option<Vec<E4>> {
    if let Some(e) = engine {
        match e.project_i16(w, r) {
            Ok(v) if v.len() == cols => return Some(v),
            Err(ProveError::Unsupported) => {}
            _ => return None,
        }
    }
    let mut sums = vec![[0i64; 8]; cols];
    for (row, c) in w.chunks_exact(cols).zip(r) {
        let k: [i64; 8] =
            std::array::from_fn(|j| ((c.0[j / 2] >> (30 * (j % 2))) & 0x3fff_ffff) as i64);
        for (s, &x) in sums.iter_mut().zip(row) {
            for j in 0..8 {
                s[j] += k[j] * i64::from(x);
            }
        }
    }
    Some(
        sums.into_iter()
            .map(|s| {
                E4(std::array::from_fn(|j| {
                    signed60(i128::from(s[2 * j]) + (i128::from(s[2 * j + 1]) << 30))
                }))
            })
            .collect(),
    )
}

struct Ports<'a> {
    compiled: Compiled,
    catalog: &'a FullQwen4Catalog,
    fetch: &'a Fetch<'a>,
    jobs: BTreeMap<Key, Matrix>,
    edges: Vec<Edge>,
    engine: Option<&'a dyn FusedTableEngine>,
}

impl Projection for Ports<'_> {
    fn columns(&self) -> usize {
        self.compiled.ports.len()
    }
    fn wide_panels(&self) -> bool {
        true
    }
    fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, E4)> {
        let mut f = self.compiled.draw(tr);
        for e in &self.edges {
            e.project(tr, &mut f);
        }
        for ((name, first, n), matrix) in &self.jobs {
            let cols = matrix.calls.first()?.0.len();
            let r: Vec<_> = (0..*n).map(|_| tr.draw_e4(b"qwen4/output-row")).collect();
            let mut rw = vec![E4::ZERO; cols];
            for (part, c) in r.chunks(8192).enumerate() {
                let i = part * 8192;
                let material;
                let w = if matrix.weights.is_empty() {
                    let (weights, shifts) = self
                        .catalog
                        .matrix_from(name, first + i, c.len(), self.fetch)
                        .ok()?;
                    if shifts != matrix.shifts[i..i + c.len()] {
                        return None;
                    }
                    material = weights;
                    &material[..]
                } else {
                    &matrix.weights[i * cols..(i + c.len()) * cols]
                };
                for (dst, v) in rw.iter_mut().zip(transpose(w, c, cols, self.engine)?) {
                    *dst = dst.add(v);
                }
            }
            for (x, y) in &matrix.calls {
                let alpha = tr.draw_e4(b"qwen4/input-column");
                for (&v, &k) in x.iter().zip(&rw) {
                    f.add(v, E4::ZERO.sub(alpha.mul(k)));
                }
                match y {
                    Output::Rounded(y) => {
                        for ((&z, &k), &shift) in y.iter().zip(&r).zip(&matrix.shifts) {
                            let k = alpha.mul(k);
                            for (v, c) in z.terms(shift) {
                                f.add(v, k.scale(signed60(c.into())));
                            }
                        }
                    }
                    Output::Argmax {
                        winner,
                        raw,
                        score,
                        signs,
                        slack,
                    } => {
                        let mut slacks = slack.iter();
                        for (j, (&k, &shift)) in r.iter().zip(&matrix.shifts).enumerate() {
                            let k = alpha.mul(k);
                            if j == *winner {
                                f.add(*raw, k);
                                continue;
                            }
                            let strict = usize::from(j < *winner);
                            let d = 1i64 << shift;
                            // raw_j = max_dot(score-strict, shift) - slack_j.
                            f.add(*score, k.scale(d as u64));
                            f.add(lit(d / 2 - strict as i64 * d - i64::from(shift != 0)), k);
                            if shift != 0 {
                                f.add(signs[strict], E4::ZERO.sub(k));
                            }
                            f.add(*slacks.next()?, E4::ZERO.sub(k));
                        }
                    }
                }
            }
        }
        Some((f.cols, f.rhs))
    }
}

use spliff_core::TerminalProfile;

pub(super) struct Segment<'a> {
    ports: Ports<'a>,
    pub route: Vec<u8>,
    pub output: Zeroizing<Vec<i64>>,
}

pub(super) struct Setup<'a> {
    pub catalog: &'a FullQwen4Catalog,
    pub fetch: &'a Fetch<'a>,
    pub engine: Option<&'a dyn FusedTableEngine>,
    pub trace: Option<&'a FullTrace>,
    pub tokens: &'a [u32],
    pub layer: usize,
    pub head: Option<(usize, usize)>,
}

// A supplied accelerated trace is an optional witness source. Diagnose
// stale or inconsistent captures even in fields that can be recomputed.
fn same(x: &[V], y: &[i32]) -> bool {
    x.iter().map(|v| v.n).eq(y.iter().copied().map(i64::from))
}
fn same_hc(x: &super::HcTrace<V>, y: &super::HcTrace) -> bool {
    same(&x.norm, &y.norm)
        && same(&x.mixed, &y.mixed)
        && same(&x.inject, &y.inject)
        && same(&x.output, &y.output)
}
fn same_layer(x: &super::FullLayerTrace<V>, y: &super::FullLayerTrace) -> bool {
    macro_rules! fields { ($a:ident,$b:ident,$($v:ident),+) => { $(same(&$a.$v,&$b.$v))&&+ }; }
    let (a, b) = (&x.moe, &y.moe);
    x.layer == y.layer
        && fields!(x, y, input, output)
        && same_hc(&x.attn_hc, &y.attn_hc)
        && same_hc(&x.ffn_hc, &y.ffn_hc)
        && fields!(a, b, router, probabilities, output)
        && a.experts == b.experts
        && a.shared_gate.n == i64::from(b.shared_gate)
        && (match (&x.ple, &y.ple) {
            (Some(a), Some(b)) => a.rows == b.rows && fields!(a, b, embedding, gates, output),
            (None, None) => true,
            _ => false,
        })
        && (match (&x.gdn, &y.gdn) {
            (Some(a), Some(b)) => fields!(a, b, conv, q, k, v, beta, decay, gate, context, output),
            (None, None) => true,
            _ => false,
        })
        && (match (&x.gqa, &y.gqa) {
            (Some(a), Some(b)) => {
                a.selected == b.selected
                    && fields!(a, b, q, k, v, gate, index_q, index_k, context, output)
            }
            (None, None) => true,
            _ => false,
        })
}

#[cfg(test)]
#[path = "circuit_mutations.rs"]
mod mutations;

impl<'a> Setup<'a> {
    pub fn compile(
        &self,
        values: Option<&[i64]>,
        left: Option<&mut Boundary>,
        right: Option<&mut Boundary>,
        routes: Option<&[u8]>,
    ) -> Result<Segment<'a>> {
        let proving = routes.is_none();
        let mut trace = std::collections::VecDeque::new();
        if let Some(t) = self.trace {
            if let Some((pos, _)) = self.head {
                trace.extend(t.tokens[pos].head.linear.iter());
            } else {
                for token in &t.tokens {
                    trace.extend(token.layers[self.layer].linear.iter());
                }
            }
        }
        let g = Program {
            catalog: self.catalog,
            fetch: self.fetch,
            engine: self.engine,
            b: RefCell::new(Builder::new(proving)),
            matrices: RefCell::new(BTreeMap::new()),
            trace: RefCell::new(trace),
            route: RefCell::new(routes.unwrap_or_default().to_vec()),
            cursor: Cell::new(0),
            winner: Cell::new(self.head.map_or(VOCAB, |(_, id)| id)),
        };
        let mut edges = vec![];
        const WIDTH: usize = HIDDEN * STREAMS;
        let mut input = vec![];
        if let Some(edge) = left {
            let mut b = g.b.borrow_mut();
            for i in 0..self.tokens.len() * WIDTH {
                input.push(b.word(values.map_or(0, |v| v[i]), 32, false));
            }
            edges.push(Edge::new(&mut b, &input, edge));
        }
        let mut next = vec![];
        if let Some((pos, id)) = self.head {
            let t = graph::head(&g, &input[pos * WIDTH..][..WIDTH])?;
            if let Some(trace) = self.trace {
                let old = &trace.tokens[pos].head;
                if !same_hc(&t.mixer, &old.mixer)
                    || old.linear.last().is_none_or(|p| p.output != old.logits)
                {
                    return Err("inconsistent Qwen4 output trace".into());
                }
            }
            if t.next_token_id as usize != id
                || !g
                    .matrices
                    .borrow()
                    .contains_key(&("output.weight".to_owned(), 0, VOCAB))
            {
                return Err("unbound Qwen4 head".into());
            }
        } else {
            let mut state = graph::LayerState::default();
            for (i, &token) in self.tokens.iter().enumerate() {
                let row = if self.layer == 0 {
                    g.read("token_embd.weight", token as usize, 1)?
                        .repeat(STREAMS)
                } else {
                    input[i * WIDTH..][..WIDTH].to_vec()
                };
                let t = graph::layer(&g, &mut state, &self.tokens[..=i], self.layer, row)?;
                if let Some(trace) = self.trace {
                    let source = &trace.tokens[i];
                    if !same_layer(&t, &source.layers[self.layer])
                        || (self.layer == 0 && !same(&t.input[..HIDDEN], &source.embedding))
                    {
                        return Err(
                            format!("inconsistent token {i} layer {} trace", self.layer).into()
                        );
                    }
                }
                #[cfg(test)]
                {
                    mutations::mark("HC mixed", t.attn_hc.mixed[0]);
                    mutations::mark("expert mixture", t.moe.output[0]);
                    if let Some(r) = &t.gdn {
                        mutations::mark("GDN recurrence", r.context[0]);
                        mutations::mark("convolution", r.conv[0]);
                    }
                    if let Some(a) = &t.gqa {
                        mutations::mark("RoPE output", a.q[0]);
                    }
                }
                next.extend(t.output);
                if let Some(e) = &g.b.borrow().error {
                    return Err(format!("layer {} token {i}: {e}", self.layer).into());
                }
            }
            edges.push(Edge::new(
                &mut g.b.borrow_mut(),
                &next,
                right.ok_or("missing output commitment")?,
            ));
        }
        let route = g.route.into_inner();
        if route.len() != g.cursor.get() || !g.trace.borrow().is_empty() {
            return Err("unexpected Qwen4 route or trace length".into());
        }
        let compiled = g.b.into_inner().finish()?;
        let ports = Ports {
            compiled,
            edges,
            jobs: g.matrices.into_inner(),
            catalog: self.catalog,
            fetch: self.fetch,
            engine: self.engine,
        };
        let output = Zeroizing::new(next.into_iter().map(|v| v.n).collect());
        Ok(Segment {
            ports,
            route,
            output,
        })
    }
}
impl Segment<'_> {
    pub fn log_geometry(&self, i: usize) {
        let c = &self.ports.compiled;
        let spec = &c.vk.srel.tables[0];
        eprintln!(
            "Qwen4 segment {i}: {} packed bits, {} signed columns, {} wires/row, {} constraints/row, {} wiring equations, {} terms",
            c.rows.pitch * 64 * N, self.ports.columns(), spec.num_wires,
            spec.constraints.len(), c.ends.len(), c.terms.len(),
        );
    }
    pub fn prove(&self, stmt: &[u8], profile: TerminalProfile) -> Result<Vec<u8>> {
        let p = &self.ports;
        spliff_prover::folded::prove_projected_with_engine(
            p.engine,
            &p.compiled.vk,
            stmt,
            &[&p.compiled.rows],
            profile,
            p,
        )
        .map_err(|e| format!("Qwen4 folded opening: {e:?}").into())
    }
    pub fn verify(&self, stmt: &[u8], proof: &[u8], profile: TerminalProfile) -> bool {
        let p = &self.ports;
        spliff_verify::folded::verify_projected(&p.compiled.vk, stmt, proof, profile, vec![N], p)
            .is_some()
    }
}

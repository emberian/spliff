//! Weighted word additions. A Bit has a plane in the executable schedule
//! and an affine expression over final committed wires in the matrix. A
//! temporary value never occurs in the matrix. Scratch is cleared or
//! reused for final outputs before packing. Only the 32 result bits and
//! the overflow digits of an addition survive the intermediate adders.
use super::*;
use BitSliceOp::*;

#[derive(Clone)]
struct Bit {
    plane: u32,
    terms: Vec<(u32, i8)>,
}
impl Bit {
    fn wire(plane: u32) -> Self {
        Self {
            plane,
            terms: vec![(plane, 1)],
        }
    }
}
type Word = [Bit; 32];
const SHA_SINK: usize = 72;
const SHA_TEMPS: u32 = SHA_SINK as u32 + 1;
// A three-input sum uses one partial result and two carry planes.
const ACCOUNT_TEMPS: u32 = 3;
const SHA_OUTPUT_ORDER: [u32; 8] = [0, 4, 1, 2, 3, 5, 6, 7];
fn word(start: u32) -> Word {
    from_fn(|i| Bit::wire(start + i as u32))
}
fn constant(x: u32) -> Word {
    from_fn(|i| Bit::wire((x >> i) & 1))
}

struct Builder {
    t: TableSpec,
    scratch: u32,
    temps: u32,
}
impl Builder {
    fn wire(&mut self) -> u32 {
        let i = self.t.num_wires;
        self.t.num_wires += 1;
        i
    }
    fn emit(&mut self, op: BitSliceOp) {
        self.t.forward_schedule.push(op);
    }
    fn tmp(&self, i: usize) -> u32 {
        // Account XOF borrows two disjoint 128-bit output banks for b,d.
        if self.temps == ACCOUNT_TEMPS && i >= 8 {
            assert!(i < 264);
            return 2 + (i - 8) as u32 + if i >= 136 { 128 } else { 0 };
        }
        // In a variable-block BLAKE3 tree, b may live in output bits
        // 0..128 until feed-forward. Those bits use only a and c.
        let i = if self.temps == 136 && i >= 8 {
            if i < 136 {
                return 2 + (i - 8) as u32;
            }
            i - 128
        } else {
            i
        };
        assert!(i < self.temps as usize);
        self.scratch + i as u32
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        let dst = self.wire();
        self.emit(And { dst, a, b });
        self.t
            .constraints
            .push(SparseRow::product(vec![(dst, 1)], a, b));
        dst
    }
    // Double the population to select its low two bits with SkipAdd.
    fn full(&mut self, dst_lo: u32, dst_hi: u32, a: u32, b: u32, c: u32) {
        self.emit(SkipAdd {
            dst_lo,
            dst_hi,
            inputs: [a, a, b, b, c, c, 0],
        });
    }

    // Each of k-1 serial adders contributes a single carry of weight 2^32.
    // Encode their population in ceil(log2(k)) bits. The one weighted
    // equation uniquely determines both the result and the overflow.
    fn sum(&mut self, inputs: &[&Word], output: Option<u32>) -> Word {
        self.sum_from(inputs, output, 0)
    }

    // A shared prefix leaves its low word at tmp(8..) and its serial
    // carries at tmp(1..=shared). Both branches count those carries.
    fn sum_from(&mut self, inputs: &[&Word], output: Option<u32>, shared: usize) -> Word {
        let n = inputs.len() - 1;
        assert!(shared < n && n <= 7);
        let mut terms = Vec::with_capacity(32 * (inputs.len() + 1) + 3);
        let mut carry = from_fn(|i| if i < shared { self.tmp(i + 1) } else { 0 });
        let result = from_fn(|j| {
            let dst = output.map_or_else(|| self.wire(), |base| base + j as u32);
            let mut a = if shared == 0 {
                inputs[0][j].plane
            } else {
                self.tmp(8 + j)
            };
            for (i, w) in inputs[1..].iter().enumerate().skip(shared) {
                let lo = if i + 1 != n {
                    self.tmp(0)
                } else if dst < 2 + self.t.public_ties {
                    self.tmp(SHA_SINK)
                } else {
                    dst
                };
                let hi = self.tmp(i + 1);
                self.full(lo, hi, a, w[j].plane, carry[i]);
                a = lo;
                carry[i] = hi;
            }
            for w in inputs {
                terms.extend(w[j].terms.iter().map(|&(i, k)| (i, k, j as u8)));
            }
            terms.push((dst, -1, j as u8));
            Bit::wire(dst)
        });
        let lo = self.wire();
        if n <= 3 {
            let hi = if n == 1 { self.tmp(0) } else { self.wire() };
            self.full(lo, hi, carry[0], carry[1], carry[2]);
            if n > 1 {
                terms.push((hi, -1, 33));
            }
        } else {
            let dst_lo = self.wire();
            let dst_hi = self.wire();
            self.emit(SkipAdd {
                dst_lo,
                dst_hi,
                inputs: carry,
            });
            let mut a = carry[0];
            for (i, &b) in carry[1..n].iter().enumerate() {
                let dst = if i + 2 == n { lo } else { self.tmp(0) };
                self.emit(Xor { dst, a, b });
                a = dst;
            }
            terms.extend([(dst_lo, -1, 33), (dst_hi, -1, 34)]);
        }
        terms.push((lo, -1, 32));
        self.t.constraints.push(SparseRow::weighted(terms));
        result
    }

    // Inputs to SHA's Boolean functions are physical bits. The parity
    // a+b+c-2m is a bit iff m is their majority.
    fn sigma(&mut self, x: &Word, [a, b, c]: [usize; 3], shift: bool, tmp: usize) -> Word {
        from_fn(|i| {
            let a = x[(i + a) % 32].plane;
            let b = x[(i + b) % 32].plane;
            let c = if shift && i + c >= 32 {
                0
            } else {
                x[(i + c) % 32].plane
            };
            // Message padding and length bits are fixed for node hashes.
            // Round sigmas (shift=false) still need writable planes.
            if shift && a <= 1 && b <= 1 && c <= 1 {
                return Bit::wire(a ^ b ^ c);
            }
            let plane = self.tmp(tmp + i);
            let m = self.wire();
            self.full(plane, m, a, b, c);
            let terms = vec![(a, 1), (b, 1), (c, 1), (m, -2)];
            self.t
                .constraints
                .push(SparseRow::affine_bit(terms.clone()));
            Bit { plane, terms }
        })
    }

    fn sha(&mut self, src: &[Word], out: u32, words: usize) {
        let mut m = src[8..24].to_vec();
        for i in 16..64 {
            let x = self.sigma(&m[i - 15], [7, 18, 3], true, 8);
            let y = self.sigma(&m[i - 2], [17, 19, 10], true, 40);
            m.push(self.sum(&[&m[i - 16], &x, &m[i - 7], &y], None));
        }
        let mut state: [Word; 8] = src[..8].to_vec().try_into().ok().unwrap();
        for (round, (k, w)) in circuit::K.into_iter().zip(m).enumerate() {
            let [a, b, c, d, e, f, g, h] = state;
            let s = self.sigma(&e, [6, 11, 25], false, 8);
            let t = self.sigma(&a, [2, 13, 22], false, 40);
            let maj = from_fn(|i| {
                let (a, b, c) = (a[i].plane, b[i].plane, c[i].plane);
                let dst = self.wire();
                self.emit(Maj3 { dst, a, b, c });
                self.t.constraints.push(SparseRow::affine_bit(vec![
                    (a, 1),
                    (b, 1),
                    (c, 1),
                    (dst, -2),
                ]));
                Bit::wire(dst)
            });
            let ch = from_fn(|i| {
                let (e, f, g) = (e[i].plane, f[i].plane, g[i].plane);
                // x = e XOR g, then Ch = Maj(f,g,x). The two parity
                // checks pin both carries even after x is overwritten.
                let eg = self.wire();
                let dst = self.wire();
                let x = self.tmp(0);
                self.full(x, eg, e, g, 0);
                self.emit(Maj3 {
                    dst,
                    a: f,
                    b: g,
                    c: x,
                });
                self.t
                    .constraints
                    .push(SparseRow::affine_bit(vec![(e, 1), (g, 1), (eg, -2)]));
                self.t.constraints.push(SparseRow::affine_bit(vec![
                    (e, 1),
                    (f, 1),
                    (g, 2),
                    (eg, -2),
                    (dst, -2),
                ]));
                Bit::wire(dst)
            });
            let k = constant(k);
            let base = [&h, &s, &ch, &k, &w];
            // Both equations still expand all five inputs. The schedule
            // alone shares their sum, overwriting Σ1 after its last read.
            for j in 0..32 {
                let mut low = h[j].plane;
                for i in 1..5 {
                    let high = self.tmp(i);
                    let dst = if i == 4 { s[j].plane } else { self.tmp(0) };
                    self.full(
                        dst,
                        high,
                        low,
                        base[i][j].plane,
                        if j == 0 { 0 } else { high },
                    );
                    low = dst;
                }
            }
            if round == 63 {
                // The two new words are used only by feed-forward.
                self.sum_from(&[&h, &s, &ch, &k, &w, &t, &maj, &src[0]], Some(out), 4);
                if words == 8 {
                    self.sum_from(&[&h, &s, &ch, &k, &w, &d, &src[4]], Some(out + 128), 4);
                }
                for (i, v) in SHA_OUTPUT_ORDER[2..]
                    .iter()
                    .copied()
                    .zip([a, b, c, e, f, g])
                {
                    if (i as usize) < words {
                        self.sum(&[&src[i as usize], &v], Some(out + 32 * i));
                    }
                }
                return;
            }
            let na = self.sum_from(&[&h, &s, &ch, &k, &w, &t, &maj], None, 4);
            let ne = self.sum_from(&[&h, &s, &ch, &k, &w, &d], None, 4);
            state = [na, a, b, c, ne, e, f, g];
        }
    }

    // BLAKE's b and d lanes are chains of rotated XORs. Store a single
    // product per bit and feed the virtual parity into the next equation.
    fn xor(&mut self, a: &Bit, b: &Bit, plane: u32) -> Bit {
        let (x, y) = (a.plane, b.plane);
        let mut terms = a.terms.clone();
        terms.extend_from_slice(&b.terms);
        if x == 0 || y == 0 {
            terms.retain(|&(w, _)| w != 0);
        } else if x == 1 || y == 1 {
            terms = if x == 1 { b } else { a }
                .terms
                .iter()
                .map(|&(w, k)| (w, -k))
                .collect();
            terms.push((1, 1));
        } else {
            let dst = self.wire();
            self.full(plane, dst, x, y, 0);
            terms.push((dst, -2));
            self.t
                .constraints
                .push(SparseRow::affine_bit(terms.clone()));
            return Bit { plane, terms };
        }
        self.emit(Xor {
            dst: plane,
            a: x,
            b: y,
        });
        Bit { plane, terms }
    }
    fn xor_rotate(&mut self, v: &mut [Word], i: usize, j: usize, rot: usize) {
        let start = 8 + ((i / 8) * 4 + i % 4) * 32;
        // Rotate references, not planes. A bit is overwritten only after
        // reading it, even when the previous round used another rotation.
        for k in 0..32 {
            let old = &v[i][k];
            let plane = if (self.scratch..self.scratch + self.temps).contains(&old.plane)
                || (self.temps == 136 && (2..130).contains(&old.plane))
                || (self.temps == ACCOUNT_TEMPS && (2..514).contains(&old.plane))
            {
                old.plane
            } else {
                self.tmp(start + k)
            };
            v[i][k] = self.xor(old, &v[j][k], plane);
        }
        v[i].rotate_left(rot);
    }
    fn blake_rounds(&mut self, src: &[Word], block_len: Option<u32>) -> Vec<Word> {
        let mut v = src[..8].to_vec();
        v.extend(IV[..4].iter().copied().map(constant));
        if let Some(len) = block_len {
            v.extend([0, 0, len, 11].map(constant));
        } else {
            v.extend([26, 27, 24, 25].map(|i| src.get(i).cloned().unwrap_or_else(|| constant(0))));
        }
        let mut m = from_fn::<_, 16, _>(|i| i + 8);
        for round in 0..7 {
            for i in 0..8 {
                let a = i % 4;
                let b = 4 + (a + i / 4) % 4;
                let c = 8 + (a + 2 * (i / 4)) % 4;
                let d = 12 + (a + 3 * (i / 4)) % 4;
                for (k, p, q) in [(0, 16, 12), (1, 8, 7)] {
                    v[a] = self.sum(&[&v[a], &v[b], &src[m[2 * i + k]]], None);
                    self.xor_rotate(&mut v, d, a, p);
                    v[c] = self.sum(&[&v[c], &v[d]], None);
                    // The final diagonal b update is consumed only by
                    // feed-forward. Its two inputs stay live until then.
                    if !(round == 6 && i >= 4 && k == 1) {
                        self.xor_rotate(&mut v, b, c, q);
                    }
                }
            }
            m = PERM.map(|i| m[i]);
        }
        v
    }

    // The destination is itself a bit, so the linear row determines
    // the carry and parity together. No separate affine test is needed.
    fn digest_bit(&mut self, out: u32, a: &Bit, b: &Bit, c: Option<&Bit>) {
        let dst = if out < 2 + self.t.public_ties {
            self.tmp(0)
        } else {
            out
        };
        self.bind_digest(dst, [out], a, b, c);
    }

    // An output may also be the sum of mutually exclusive bit wires.
    fn bind_digest<const N: usize>(
        &mut self,
        dst: u32,
        out: [u32; N],
        a: &Bit,
        b: &Bit,
        c: Option<&Bit>,
    ) {
        let m = self.wire();
        self.full(dst, m, a.plane, b.plane, c.map_or(0, |v| v.plane));
        let mut terms = a.terms.clone();
        terms.extend_from_slice(&b.terms);
        if let Some(c) = c {
            terms.extend_from_slice(&c.terms);
        }
        terms.push((m, -2));
        terms.extend(
            out.into_iter()
                .filter(|&wire| wire != 0)
                .map(|wire| (wire, -1)),
        );
        linear(&mut self.t, terms);
    }

    fn blake(&mut self, src: &[Word], out: u32, block_len: Option<u32>, xof: bool) {
        let v = self.blake_rounds(src, block_len);
        if xof {
            for j in 0..256 {
                self.digest_bit(
                    out + 256 + j as u32,
                    &v[8 + j / 32][j % 32],
                    &src[j / 32][j % 32],
                    None,
                );
            }
        }
        self.blake_digest(&v, |g, i, a, b, c| g.digest_bit(out + i as u32, a, b, c));
    }

    fn blake_digest(
        &mut self,
        v: &[Word],
        mut emit: impl FnMut(&mut Self, usize, &Bit, &Bit, Option<&Bit>),
    ) {
        for j in 0..256 {
            // The tree reuses the low output bank for b. Finish b first.
            let i = if matches!(self.temps, 136 | ACCOUNT_TEMPS) {
                j ^ 128
            } else {
                j
            };
            let (lane, k) = (i / 32, i % 32);
            if lane < 4 {
                emit(self, i, &v[lane][k], &v[8 + lane][k], None);
            } else {
                // Last diagonal pairs b[i] with c[i+1]. Fuse
                // rotr7(b XOR c) XOR d into one three-bit parity.
                let r = (k + 7) % 32;
                emit(
                    self,
                    i,
                    &v[lane][r],
                    &v[8 + (lane + 1) % 4][r],
                    Some(&v[8 + lane][k]),
                );
            }
        }
    }
}

// The five-input population fits exactly in (parity, lo, hi).
pub(super) fn parity5(t: &mut TableSpec, scratch: u32, [a, b, c, d, e]: [u32; 5]) -> u32 {
    let parity = t.num_wires;
    let lo = parity + 1;
    let hi = parity + 2;
    t.num_wires += 3;
    t.forward_schedule.push(SkipAdd {
        dst_lo: lo,
        dst_hi: hi,
        inputs: [a, b, c, d, e, 0, 0],
    });
    let mut v = a;
    for bit in [b, c, d] {
        t.forward_schedule.push(Xor {
            dst: scratch,
            a: v,
            b: bit,
        });
        v = scratch;
    }
    t.forward_schedule.push(Xor {
        dst: parity,
        a: scratch,
        b: e,
    });
    linear(
        t,
        [
            (a, 1),
            (b, 1),
            (c, 1),
            (d, 1),
            (e, 1),
            (parity, -1),
            (lo, -2),
            (hi, -4),
        ],
    );
    parity
}

type Form = Vec<(u32, i8)>;

fn complement(bit: &[(u32, i8)]) -> Form {
    let mut out = vec![(1, 1)];
    out.extend(bit.iter().map(|&(i, c)| (i, -c)));
    out
}

impl Builder {
    fn iota(&mut self, a: u32, i: usize, rc: u64) -> u32 {
        if i < 64 && rc >> i & 1 != 0 {
            let dst = self.tmp(0);
            self.emit(Not { dst, a });
            dst
        } else {
            a
        }
    }

    // Keep the product in the slot that will hold its adder carry.
    // The column parity pass and θ then consume the same product.
    fn chi(&mut self, planes: &[u32], i: usize, dst: u32) {
        let [_, y, z] = neighbors(i);
        self.emit(Not { dst, a: planes[y] });
        self.emit(And {
            dst,
            a: dst,
            b: planes[z],
        });
    }

    fn chi_column(&mut self, planes: &[u32], x: usize, j: usize, rc: u64, bank: u32) -> u32 {
        let sum = self.tmp(1);
        let col = self.wire();
        for y in 0..5 {
            let i = 64 * (x + 5 * y) + j;
            // Within one column the five carries alternate with four
            // physical output bits immediately after the delta carry.
            let p = bank + 320 + (12 * (x * 64 + j) + 1 + 2 * y) as u32;
            self.chi(planes, i, p);
            let mut a = self.iota(planes[i], i, rc);
            if y != 0 {
                self.emit(Xor {
                    dst: sum,
                    a: sum,
                    b: a,
                });
                a = sum;
            }
            self.emit(Xor {
                dst: if y == 4 { col } else { sum },
                a,
                b: p,
            });
        }
        col
    }

    // w = x XOR ((!y) AND z) XOR d. Complementing x absorbs ι.
    // The tag-4 output is the product itself, recovered from w and the
    // one carry m. No product plane is committed.
    fn bind_chi(&mut self, b: &[Form], i: usize, rc: u64, mut out: Form, m: u32) {
        let [x, y, z] = neighbors(i);
        out.push((m, 2));
        if i < 64 && rc >> i & 1 != 0 {
            out.push((1, -1));
            out.extend_from_slice(&b[x]);
        } else {
            out.extend(b[x].iter().map(|&(w, k)| (w, -k)));
        }
        let mut lhs = complement(&b[y]);
        if b[z].len() == 1 {
            self.t
                .constraints
                .push(SparseRow::bilinear_product(out, lhs, b[z].clone()));
        } else {
            // Every B bit appears once as y. Check it there, so the
            // neighboring gate need not repeat the same check on z.
            if b[y].len() != 1 {
                self.t.constraints.push(SparseRow::affine_bit(b[y].clone()));
            }
            lhs.extend_from_slice(&b[z]);
            lhs.extend(out.into_iter().map(|(w, k)| (w, -2 * k)));
            self.t.constraints.push(SparseRow::affine_bit(lhs));
        }
    }
}

fn neighbors(i: usize) -> [usize; 3] {
    let base = i / 320 * 320;
    from_fn(|k| base + (i + 64 * k) % 320)
}

fn rho_pi(x: usize, y: usize, j: usize) -> usize {
    64 * circuit::pi(x, y) + (j + circuit::ROT[x + 5 * y]) % 64
}

// Keep output at 2..1602 for both public ties and private sponge links.
// State between iterations is the input to χ, in ρ/π order.
pub(crate) fn keccak(public_output: bool) -> TableSpec {
    let mut g = Builder::new(
        "keccak-f1600",
        1600,
        1600,
        if public_output { 1600 } else { 0 },
        2,
    );
    let input = |x: usize, y: usize, j: usize| 1602 + (64 * (x + 5 * y) + j) as u32;
    // Each round owns one carry per χ bit. Before a bank is needed,
    // its slots can stage virtual parities, which never enter the matrix.
    // After the initial θ, each boundary stores 320 column parities
    // followed by 320 records of twelve bits each.
    let first = g.t.num_wires + 2 * 320 + 1600;
    let bank = |round: usize| first + 13 * 320 * round as u32;
    let cols: Vec<_> = (0..320)
        .map(|k| {
            let [a, b, c, d, e] = from_fn(|y| input(k / 64, y, k % 64));
            let lo = g.wire();
            let hi = g.wire();
            g.emit(SkipAdd {
                dst_lo: lo,
                dst_hi: hi,
                inputs: [a, b, c, d, e, 0, 0],
            });
            let parity = bank(0) + k as u32;
            let mut x = a;
            for y in [b, c, d, e] {
                g.emit(Xor {
                    dst: parity,
                    a: x,
                    b: y,
                });
                x = parity;
            }
            let terms = vec![(a, 1), (b, 1), (c, 1), (d, 1), (e, 1), (lo, -2), (hi, -4)];
            g.t.constraints.push(SparseRow::affine_bit(terms.clone()));
            Bit {
                plane: parity,
                terms,
            }
        })
        .collect();
    let mut b = vec![Form::new(); 1600];
    let mut planes = [0; 1600];
    for x in 0..5 {
        for j in 0..64 {
            let l = &cols[64 * ((x + 4) % 5) + j];
            let r = &cols[64 * ((x + 1) % 5) + (j + 63) % 64];
            for y in 0..5 {
                let a = input(x, y, j);
                let m = g.wire();
                let pos = rho_pi(x, y, j);
                planes[pos] = bank(1) + pos as u32;
                g.full(planes[pos], m, a, l.plane, r.plane);
                let mut f = vec![(a, 1), (m, -2)];
                f.extend_from_slice(&l.terms);
                f.extend_from_slice(&r.terms);
                b[pos] = f;
            }
        }
    }

    keccak_rounds(g, b, planes, 2, 1600)
}

impl TreeNodes {
    /// A single SHAKE256 block with a 128-bit result. The caller supplies
    /// the 512 message bits in sponge order. Reserve the digest and two
    /// 128-bit selection banks together so they can stage the last θ.
    pub(crate) fn shake_node(mut t: TableSpec, message: &[u32; 512]) -> (TableSpec, u32) {
        let out = t.num_wires;
        t.num_wires += 3 * 128;
        let scratch = t.num_wires;
        t.num_wires += 2;
        let mut g = Builder {
            t,
            scratch,
            temps: 2,
        };
        let mut input = [0; 1600];
        input[..512].copy_from_slice(message);
        input[512..517].fill(1);
        input[1087] = 1;

        // At most two message bits per column. Fold the suffix and the
        // final padding bit into the parity. Stage intermediates above
        // every possible first-round carry, inside the next two banks.
        let tmp = g.t.num_wires + 2 * 320 + 512 + 13 * 320;
        let cols: Vec<_> = (0..320)
            .map(|k| {
                let mut c = Bit::wire(input[k]);
                for y in 1..5 {
                    let a = input[k + 320 * y];
                    if a != 0 {
                        c = g.xor(&c, &Bit::wire(a), tmp + k as u32);
                    }
                }
                c
            })
            .collect();
        let mut b = vec![Form::new(); 1600];
        let mut planes = [0; 1600];
        for x in 0..5 {
            for j in 0..64 {
                let delta = g.xor(
                    &cols[64 * ((x + 4) % 5) + j],
                    &cols[64 * ((x + 1) % 5) + (j + 63) % 64],
                    tmp + 320 + (64 * x + j) as u32,
                );
                for y in 0..5 {
                    let a = input[64 * (x + 5 * y) + j];
                    let pos = rho_pi(x, y, j);
                    let bit = if a == 0 {
                        delta.clone()
                    } else {
                        g.xor(&delta, &Bit::wire(a), tmp + 640 + pos as u32)
                    };
                    planes[pos] = bit.plane;
                    b[pos] = bit.terms;
                }
            }
        }
        (keccak_rounds(g, b, planes, out, 128), out)
    }
}

fn keccak_rounds(
    mut g: Builder,
    mut b: Vec<Form>,
    mut planes: [u32; 1600],
    output: u32,
    width: usize,
) -> TableSpec {
    let first = g.t.num_wires;
    let bank = |round: usize| first + 13 * 320 * round as u32;
    let (&last, rounds) = circuit::RC.split_last().unwrap();
    for (round, &rc) in rounds.iter().enumerate() {
        debug_assert_eq!(g.t.num_wires, bank(round));
        let c: [[u32; 64]; 5] =
            from_fn(|x| from_fn(|j| g.chi_column(&planes, x, j, rc, bank(round))));
        let mut next_planes = [0; 1600];
        let mut next = vec![Form::new(); 1600];
        for x in 0..5 {
            for j in 0..64 {
                let l = c[(x + 4) % 5][j];
                let r = c[(x + 1) % 5][(j + 63) % 64];
                let dc = g.wire();
                let d = g.tmp(1);
                g.full(d, dc, l, r, 0);
                let delta = [(l, 1), (r, 1), (dc, -2)];
                g.t.constraints.push(SparseRow::affine_bit(delta.to_vec()));
                let mut w = [0; 5];
                for y in 0..5 {
                    let i = 64 * (x + 5 * y) + j;
                    let a = g.iota(planes[i], i, rc);
                    let m = g.wire();
                    let pos = rho_pi(x, y, j);
                    let dst = if y != 4 {
                        g.wire()
                    } else if width == 128 && round == 21 {
                        output + (64 * x + j) as u32
                    } else if width == 128 && round == 22 {
                        // The final two output lanes only read x=0..3.
                        // The x=4 parity is still needed for this column.
                        g.tmp(0)
                    } else if round + 2 < 24 {
                        bank(round + 2) + (320 * x + j) as u32
                    } else {
                        // π sends y=4 to x=4. These slots are disjoint
                        // from the x=0 staging slots. In the last
                        // χ, x=2,3 read x=4 before its own carry replaces it.
                        bank(23) + pos as u32
                    };
                    g.full(dst, m, a, m, d);
                    w[y] = dst;
                    next_planes[pos] = dst;
                    let out = if y != 4 {
                        next[pos] = vec![(dst, 1)];
                        let mut f = vec![(dst, 1)];
                        f.extend(delta.map(|(id, k)| (id, -k)));
                        f
                    } else {
                        // Five θ outputs have parity C XOR D. Count
                        // sum(w) + (1-D) + 1 = C + 2q0 + 4q1 in [0,7].
                        // Solve for w4-D. Its Booleanity after adding
                        // D is checked by the *next* χ factors.
                        let lo = g.wire();
                        let hi = g.wire();
                        g.emit(Not { dst: d, a: d });
                        g.emit(SkipAdd {
                            dst_lo: lo,
                            dst_hi: hi,
                            inputs: [w[0], w[1], w[2], w[3], w[4], d, 1],
                        });
                        let mut f = vec![(c[x][j], 1), (lo, 2), (hi, 4), (1, -2)];
                        f.extend(w[..4].iter().map(|&id| (id, -1)));
                        next[pos] = f.clone();
                        next[pos].extend(delta);
                        f
                    };
                    g.bind_chi(&b, i, rc, out, m);
                }
            }
        }
        b = next;
        planes = next_planes;
    }
    debug_assert_eq!(g.t.num_wires, bank(23));
    if width == 128 {
        // π sends every virtual y=4 bit to x=4. The omitted χ gates
        // normally check those bits. Keep their Booleanity explicit.
        for row in b.chunks_exact(320) {
            for bit in &row[256..] {
                g.t.constraints.push(SparseRow::affine_bit(bit.clone()));
            }
        }
    }
    for i in 0..width {
        let a = g.iota(planes[i], i, last);
        let dst = output + i as u32;
        let m = g.wire();
        let p = g.tmp(1);
        g.chi(&planes, i, p);
        g.full(if g.t.public_ties != 0 { p } else { dst }, m, a, p, 0);
        g.bind_chi(&b, i, last, vec![(dst, 1)], m);
    }
    g.finish()
}

pub(super) fn build(hash: Hash) -> TableSpec {
    schedule(hash, 768)
}

pub(super) fn tree(counter: bool) -> TableSpec {
    schedule(Hash::Blake3, if counter { 896 } else { 832 })
}

/// Private 128-bit node compressions sharing one scratch bank.
pub(crate) struct TreeNodes {
    builder: Builder,
    sha: bool,
}

impl TreeNodes {
    pub(crate) fn new(mut t: TableSpec, sha: bool) -> Self {
        let scratch = t.num_wires;
        let temps = if sha { SHA_TEMPS } else { 264 };
        t.num_wires += temps;
        Self {
            builder: Builder { t, scratch, temps },
            sha,
        }
    }

    pub(crate) fn table(&mut self) -> &mut TableSpec {
        &mut self.builder.t
    }

    pub(crate) fn reserve_node(&mut self) -> u32 {
        let base = self.builder.t.num_wires;
        self.builder.t.num_wires += 128;
        base
    }

    /// Inputs are wire IDs for the CV and one block in compression word
    /// order. BLAKE3 nodes are complete 64-byte, single-block root hashes.
    pub(crate) fn compress(&mut self, input: &[u32; 768], out: u32) {
        let g = &mut self.builder;
        assert!(out >= 2 + g.t.public_ties && out + 128 <= g.t.num_wires);
        let src: Vec<Word> = input
            .as_chunks::<32>()
            .0
            .iter()
            .map(|w| w.map(Bit::wire))
            .collect();
        if self.sha {
            g.sha(&src, out, 4);
        } else {
            let v = g.blake_rounds(&src, Some(64));
            for j in 0..128 {
                let dst = out + j as u32;
                g.digest_bit(dst, &v[j / 32][j % 32], &v[8 + j / 32][j % 32], None);
            }
        }
    }

    /// After the last compression the caller can overwrite the scratch
    /// bank with constrained outputs. Only clear the unused prefix.
    pub(crate) fn finish_with_outputs(mut self, bits: u32) -> (TableSpec, u32) {
        let g = &mut self.builder;
        let base = if bits <= g.temps {
            g.temps -= bits;
            g.scratch + g.temps
        } else {
            let base = g.t.num_wires;
            g.t.num_wires += bits;
            base
        };
        (self.finish(), base)
    }

    pub(crate) fn finish(self) -> TableSpec {
        self.builder.finish()
    }
}

/// Append keyed 64-byte hashes sharing one scratch bank. Each input
/// word is a little-endian wire base (zero means a constant zero word).
/// Public bits pair with wire zero. Private bits sum two masked wires
/// whose exclusivity is enforced by the caller's selection links.
pub(crate) fn blake3_keyed_block(
    mut t: TableSpec,
    blocks: impl IntoIterator<Item = ([u8; 32], [u32; 16], [[u32; 2]; 256])>,
) -> TableSpec {
    let scratch = t.num_wires;
    t.num_wires += 264;
    let mut g = Builder {
        t,
        scratch,
        temps: 264,
    };
    for (key, words, out) in blocks {
        let mut src: Vec<_> = key
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| constant(u32::from_le_bytes(bytes)))
            .collect();
        src.extend(words.map(|base| if base == 0 { constant(0) } else { word(base) }));
        // Block length, CHUNK_START | CHUNK_END | ROOT | KEYED_HASH, counter.
        src.extend([64, 1 | 2 | 8 | 16, 0, 0].map(constant));
        let v = g.blake_rounds(&src, None);
        g.blake_digest(&v, |g, i, a, b, c| {
            g.bind_digest(g.tmp(0), out[i], a, b, c);
        });
    }
    g.finish()
}

/// Full 64-byte output with dynamic length, flags and counter.
pub(crate) fn xof_block() -> TableSpec {
    // Keep the full output bank single-assignment for schedule checkers.
    let mut g = Builder::new("blake3_xof", 896, 512, 0, 264);
    let src: Vec<_> = (0..28).map(|i| word(514 + 32 * i)).collect();
    g.blake(&src, 2, None, true);
    g.finish()
}

/// Account trees use unkeyed BLAKE3, at most 64 bytes per block and a
/// chunk or output counter bounded by the u32 row index. Keep all input
/// ports intact and enforce the dead bits locally, even without links.
pub(crate) fn account_xof_block() -> TableSpec {
    let mut g = Builder::new("blake3_xof", 896, 512, 0, ACCOUNT_TEMPS);
    let mut src: Vec<_> = (0..28).map(|i| word(514 + 32 * i)).collect();
    let mut zeros = Vec::new();
    for (index, bits) in [(24, 7), (25, 4), (27, 0)] {
        for bit in &mut src[index][bits..] {
            zeros.push((bit.plane, 1));
            *bit = Bit::wire(0);
        }
    }
    linear(&mut g.t, zeros);
    let v = g.blake_rounds(&src, None);
    // Read b,d before overwriting b with a XOR c. Then finish d XOR CV
    // before overwriting d with c XOR CV. Only the final writes are tied.
    g.blake_digest(&v, |g, i, a, b, c| g.digest_bit(2 + i as u32, a, b, c));
    for i in 0..256 {
        let j = i ^ 128;
        g.digest_bit(
            258 + j as u32,
            &v[8 + j / 32][j % 32],
            &src[j / 32][j % 32],
            None,
        );
    }
    g.finish()
}

impl Builder {
    fn new(name: &str, hints: u32, prefix: u32, public: u32, temps: u32) -> Self {
        let mut t = table(name, hints);
        t.public_ties = public;
        for op in &mut t.forward_schedule {
            if let Hint { dst, .. } = op {
                *dst += prefix;
            }
        }
        t.num_wires += prefix;
        let scratch = t.num_wires;
        t.num_wires += temps;
        Self { t, scratch, temps }
    }

    fn finish(mut self) -> TableSpec {
        for dst in self.scratch..self.scratch + self.temps {
            self.emit(Xor { dst, a: 0, b: 0 });
            linear(&mut self.t, [(dst, 1)]);
        }
        self.t
    }
}

fn schedule(hash: Hash, input: u32) -> TableSpec {
    let dynamic = input != 768;
    let temps = if hash == Hash::Sha256 {
        SHA_TEMPS
    } else if dynamic {
        136
    } else {
        264
    };
    let mut g = Builder::new(
        &format!("{}-weighted", hash.name()),
        input,
        256,
        if dynamic { 0 } else { 256 },
        temps,
    );
    let src: Vec<_> = (0..input / 32).map(|i| word(258 + 32 * i)).collect();
    match hash {
        Hash::Sha256 => g.sha(&src, 2, 8),
        Hash::Blake3 => g.blake(&src, 2, (!dynamic).then_some(64), false),
        _ => unreachable!(),
    }
    g.finish()
}

// One Lamport position. The public key pair and message bit precede the
// secret preimage and the selected digest. The IV, length, flags and
// counter are constants of the single-block BLAKE3 hash.
pub(super) fn lamport() -> TableSpec {
    const MSG: u32 = 2 + 512;
    const SECRET: u32 = MSG + 1;
    const DIGEST: u32 = SECRET + 256;
    let mut g = Builder::new("lamport_blake3", 512, 513, 513, 264);
    let mut src = IV.map(constant).to_vec();
    src.extend((0..8).map(|i| word(SECRET + 32 * i)));
    src.resize(24, constant(0));
    g.blake(&src, DIGEST, Some(32), false);
    for j in 0..256 {
        let pk0 = 2 + j;
        let pk1 = pk0 + 256;
        let selected = g.and(MSG, pk1);
        // digest = pk0 + msg * (pk1 - pk0)
        g.t.constraints.push(SparseRow::product(
            vec![(pk0, 1), (selected, 1), (DIGEST + j, -1)],
            MSG,
            pk0,
        ));
    }
    g.finish()
}

// The emitted schedules evaluate the final digest into disposable scratch
// because their output slots are public. For private compressions redirect
// just these writes. The emitted matrix and all wire numbers stay unchanged.
pub(super) fn private_output(t: &mut TableSpec, hash: Hash) -> Result<()> {
    let scratch = 2 + t.public_ties + t.num_hints;
    if hash == Hash::Sha256 {
        // The dedicated sink receives one low bit for each public bit.
        // No adder carry or intermediate result uses this plane.
        let mut bits = SHA_OUTPUT_ORDER
            .into_iter()
            .flat_map(|w| (0..32).map(move |j| 2 + 32 * w + j));
        for op in &mut t.forward_schedule {
            if let SkipAdd { dst_lo, .. } = op {
                if *dst_lo == scratch + SHA_SINK as u32 {
                    *dst_lo = bits.next().ok_or("extra SHA digest bit")?;
                }
            }
        }
        if bits.next().is_some() {
            return Err("missing SHA digest bit".into());
        }
    } else {
        let n = t
            .forward_schedule
            .len()
            .checked_sub(264 + 256)
            .ok_or("missing BLAKE3 digest")?;
        for (i, op) in t.forward_schedule[n..n + 256].iter_mut().enumerate() {
            match op {
                SkipAdd { dst_lo, .. } if *dst_lo == scratch => *dst_lo = 2 + i as u32,
                _ => return Err("unexpected BLAKE3 feed-forward schedule".into()),
            }
        }
    }
    t.public_ties = 0;
    Ok(())
}

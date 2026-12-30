//! Weighted word additions. A Bit has a plane in the executable schedule
//! and an affine expression over final committed wires in the matrix. A
//! temporary plane never occurs in the matrix. All scratch is cleared
//! before packing. Only the 32 result bits and the overflow digits of an
//! addition survive, regardless of the number of intermediate full adders.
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
        let n = inputs.len() - 1;
        assert!((1..=6).contains(&n));
        let mut terms = Vec::new();
        let mut carry = [0; 7];
        let result = from_fn(|j| {
            let dst = output.map_or_else(|| self.wire(), |base| base + j as u32);
            let mut a = inputs[0][j].plane;
            for (i, w) in inputs.iter().skip(1).enumerate() {
                let lo = if i + 1 == n && output.is_none() {
                    dst
                } else {
                    self.tmp(0)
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

    fn sha(&mut self, src: &[Word], out: u32) {
        let mut m = src[8..24].to_vec();
        for i in 16..64 {
            let x = self.sigma(&m[i - 15], [7, 18, 3], true, 8);
            let y = self.sigma(&m[i - 2], [17, 19, 10], true, 40);
            m.push(self.sum(&[&m[i - 16], &x, &m[i - 7], &y], None));
        }
        let mut state: [Word; 8] = src[..8].to_vec().try_into().ok().unwrap();
        for (k, w) in circuit::K.into_iter().zip(m) {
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
                let ef = self.and(e, f);
                let eg = self.and(e, g);
                let plane = self.tmp(72 + i);
                let x = self.tmp(0);
                self.emit(Xor { dst: x, a: e, b: g });
                self.emit(Maj3 {
                    dst: plane,
                    a: f,
                    b: g,
                    c: x,
                });
                Bit {
                    plane,
                    terms: vec![(g, 1), (ef, 1), (eg, -1)],
                }
            });
            let k = constant(k);
            let na = self.sum(&[&h, &s, &ch, &k, &w, &t, &maj], None);
            let ne = self.sum(&[&h, &s, &ch, &k, &w, &d], None);
            state = [na, a, b, c, ne, e, f, g];
        }
        for i in 0..8 {
            self.sum(&[&src[i], &state[i]], Some(out + 32 * i as u32));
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
            self.emit(And { dst, a: x, b: y });
            terms.push((dst, -2));
            self.t
                .constraints
                .push(SparseRow::affine_bit(terms.clone()));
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
            {
                old.plane
            } else {
                self.tmp(start + k)
            };
            v[i][k] = self.xor(old, &v[j][k], plane);
        }
        v[i].rotate_left(rot);
    }
    fn blake(&mut self, src: &[Word], out: u32, block_len: Option<u32>, xof: bool) {
        let mut v = src[..8].to_vec();
        v.extend(IV[..4].iter().copied().map(constant));
        if let Some(len) = block_len {
            v.extend([0, 0, len, 11].map(constant));
        } else {
            v.extend([26, 27, 24, 25].map(|i| src.get(i).cloned().unwrap_or_else(|| constant(0))));
        }
        let mut m = from_fn::<_, 16, _>(|i| i + 8);
        for _ in 0..7 {
            for i in 0..8 {
                let a = i % 4;
                let b = 4 + (a + i / 4) % 4;
                let c = 8 + (a + 2 * (i / 4)) % 4;
                let d = 12 + (a + 3 * (i / 4)) % 4;
                for (k, p, q) in [(0, 16, 12), (1, 8, 7)] {
                    v[a] = self.sum(&[&v[a], &v[b], &src[m[2 * i + k]]], None);
                    self.xor_rotate(&mut v, d, a, p);
                    v[c] = self.sum(&[&v[c], &v[d]], None);
                    self.xor_rotate(&mut v, b, c, q);
                }
            }
            m = PERM.map(|i| m[i]);
        }
        if xof {
            for j in 0..256 {
                let dst = out + 256 + j as u32;
                let mut bit = self.xor(&v[8 + j / 32][j % 32], &src[j / 32][j % 32], dst);
                bit.terms.push((dst, -1));
                linear(&mut self.t, bit.terms);
            }
        }
        for j in 0..256 {
            // Finish b ^ d before overwriting b with a ^ c.
            let (i, dst) = if block_len.is_none() && out >= 2 + self.t.public_ties {
                (j ^ 128, out + (j ^ 128) as u32)
            } else {
                (j, self.tmp(0))
            };
            let mut bit = self.xor(&v[i / 32][i % 32], &v[8 + i / 32][i % 32], dst);
            bit.terms.push((out + i as u32, -1));
            linear(&mut self.t, bit.terms);
        }
    }
}

// The five-input population fits exactly in (parity, lo, hi).
pub(super) fn parity5(t: &mut TableSpec, [a, b, c, d, e]: [u32; 5]) -> u32 {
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
    for bit in [b, c, d, e] {
        t.forward_schedule.push(Xor {
            dst: parity,
            a: v,
            b: bit,
        });
        v = parity;
    }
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

// One full permutation, in lane order x+5y and little-endian bit order.
// Keep the output at 2..1602 for both public ties and private sponge links.
pub(crate) fn keccak(public_output: bool) -> TableSpec {
    let mut g = Builder::new(
        "keccak-f1600",
        1600,
        1600,
        if public_output { 1600 } else { 0 },
        5,
    );
    let mut state = 1602;
    // Visit the five inputs of each chi together. Inverting rho/pi here
    // keeps just five theta parity planes live in the evaluator.
    let mut source = [0; 25];
    for i in 0..25 {
        let (x, y) = (i % 5, i / 5);
        source[y + 5 * ((2 * x + 3 * y) % 5)] = i;
    }
    for (round, rc) in circuit::RC.into_iter().enumerate() {
        let last = round + 1 == circuit::RC.len();
        let out = if last {
            2
        } else {
            let base = g.t.num_wires;
            g.t.num_wires += 1600;
            base
        };
        let columns: [[u32; 64]; 5] = from_fn(|x| {
            from_fn(|j| {
                let bits = from_fn(|y| state + (64 * (x + 5 * y) + j) as u32);
                parity5(&mut g.t, bits)
            })
        });
        for base in (0..25).step_by(5) {
            for j in 0..64 {
                let b: [Bit; 5] = from_fn(|i| {
                    let lane = source[base + i];
                    let k = (64 + j - circuit::ROT[lane]) % 64;
                    let a = state + (64 * lane + k) as u32;
                    let l = columns[(lane + 4) % 5][k];
                    let r = columns[(lane + 1) % 5][(k + 63) % 64];
                    let m = g.wire();
                    let plane = g.tmp(i);
                    g.full(plane, m, a, l, r);
                    let terms = vec![(a, 1), (l, 1), (r, 1), (m, -2)];
                    g.t.constraints.push(SparseRow::affine_bit(terms.clone()));
                    Bit { plane, terms }
                });
                for i in 0..5 {
                    let (x, y, z) = (&b[i], &b[(i + 1) % 5], &b[(i + 2) % 5]);
                    let dst = out + (64 * (base + i) + j) as u32;
                    let invert = base + i == 0 && rc >> j & 1 != 0;
                    let carry = g.wire();
                    g.emit(Not {
                        dst: carry,
                        a: y.plane,
                    });
                    g.emit(And {
                        dst: carry,
                        a: carry,
                        b: z.plane,
                    });
                    if !(last && public_output) {
                        g.emit(Xor {
                            dst,
                            a: x.plane,
                            b: carry,
                        });
                        if invert {
                            g.emit(Not { dst, a: dst });
                        }
                    }
                    g.emit(And {
                        dst: carry,
                        a: x.plane,
                        b: carry,
                    });
                    // Let u undo iota on dst. For integer p = u - x + 2*carry,
                    // y - z + 2*p is a bit iff p = (!y & z). This forces
                    // u = (x + p) mod 2 and the carry, even for public dst.
                    let mut terms = Vec::with_capacity(15);
                    for (bit, scale) in [(x, -2), (y, 1), (z, -1)] {
                        terms.extend(bit.terms.iter().map(|&(w, k)| (w, scale * k)));
                    }
                    terms.push((carry, 4));
                    if invert {
                        terms.extend([(1, 2), (dst, -2)]);
                    } else {
                        terms.push((dst, 2));
                    }
                    g.t.constraints.push(SparseRow::affine_bit(terms));
                }
            }
        }
        state = out;
    }
    g.finish()
}
pub(super) fn build(hash: Hash) -> TableSpec {
    schedule(hash, 768)
}

pub(super) fn tree(counter: bool) -> TableSpec {
    schedule(Hash::Blake3, if counter { 896 } else { 832 })
}

/// Append one BLAKE3 keyed hash of exactly 64 bytes. Each input word is a
/// little-endian wire base (zero denotes a constant zero word). The key is
/// part of the relation. A public destination is checked in place, a
/// private destination is also computed by the forward schedule.
pub(crate) fn blake3_keyed_block(
    mut t: TableSpec,
    key: &[u8; 32],
    words: [u32; 16],
    out: u32,
) -> TableSpec {
    let scratch = t.num_wires;
    t.num_wires += 264;
    let mut g = Builder {
        t,
        scratch,
        temps: 264,
    };
    let mut src: Vec<_> = key
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| constant(u32::from_le_bytes(bytes)))
        .collect();
    src.extend(words.map(|base| if base == 0 { constant(0) } else { word(base) }));
    // Block length, CHUNK_START | CHUNK_END | ROOT | KEYED_HASH, counter.
    src.extend([64, 1 | 2 | 8 | 16, 0, 0].map(constant));
    g.blake(&src, out, None, false);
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
        104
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
        Hash::Sha256 => g.sha(&src, 2),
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
    let temps = if hash == Hash::Sha256 { 104 } else { 264 };
    let n = t
        .forward_schedule
        .len()
        .checked_sub(temps)
        .ok_or("missing scratch clears")?;
    let mut ops = t.forward_schedule[..n].iter_mut().rev();
    for i in (0..256).rev() {
        // An overflow digit follows each final SHA word.
        if hash == Hash::Sha256 && i % 32 == 31 {
            if !matches!(ops.next(), Some(SkipAdd { .. })) {
                return Err("missing SHA overflow".into());
            }
        }
        match (hash, ops.next()) {
            (Hash::Sha256, Some(SkipAdd { dst_lo: dst, .. }))
            | (Hash::Blake3, Some(Xor { dst, .. }))
                if *dst == scratch =>
            {
                *dst = 2 + i
            }
            _ => return Err("unexpected hash feed-forward schedule".into()),
        }
        if hash == Hash::Blake3 && !matches!(ops.next(), Some(And { .. })) {
            return Err("missing BLAKE3 feed-forward product".into());
        }
    }
    t.public_ties = 0;
    Ok(())
}

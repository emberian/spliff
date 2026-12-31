//! Boolean reference lowering. Its inputs, digest and engine are shared with
//! the compact lowering. Integer full adders use a single linear equation.
use super::*;
use BitSliceOp::*;
type Word = [u32; 32];

struct Gates {
    t: TableSpec,
    fast: bool,
}
impl Gates {
    fn wire(&mut self) -> u32 {
        let w = self.t.num_wires;
        self.t.num_wires += 1;
        w
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        let dst = self.wire();
        self.t.forward_schedule.push(And { dst, a, b });
        self.t
            .constraints
            .push(SparseRow::product(vec![(dst, 1)], a, b));
        dst
    }
    fn not(&mut self, a: u32) -> u32 {
        let dst = self.wire();
        self.t.forward_schedule.push(Not { dst, a });
        linear(&mut self.t, [(1, 1), (a, -1), (dst, -1)]);
        dst
    }
    fn half(&mut self, a: u32, b: u32) -> (u32, u32) {
        match (a, b) {
            (0, x) | (x, 0) => return (x, 0),
            _ if a == b => return (0, a),
            (1, x) | (x, 1) => return (self.not(x), x),
            _ => {}
        }
        let carry = self.and(a, b);
        let dst = self.wire();
        self.t.forward_schedule.push(Xor { dst, a, b });
        linear(&mut self.t, [(a, 1), (b, 1), (carry, -2), (dst, -1)]);
        (dst, carry)
    }
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        self.half(a, b).0
    }
    fn full(&mut self, a: u32, b: u32, c: u32) -> (u32, u32) {
        if b == 0 && c == 0 {
            return (a, 0);
        }
        if a == 0 && c == 0 {
            return (b, 0);
        }
        if a == 0 && b == 0 {
            return (c, 0);
        }
        if self.fast {
            let (p, x) = self.half(a, b);
            let (s, y) = self.half(p, c);
            // The two half adders cannot both produce a carry.
            if x == 0 || y == 0 {
                return (s, x + y);
            }
            let dst = self.wire();
            self.t.forward_schedule.push(Xor { dst, a: x, b: y });
            linear(&mut self.t, [(x, 1), (y, 1), (dst, -1)]);
            return (s, dst);
        }
        let s = self.wire();
        let carry = self.wire();
        // Twice the population count puts its two bits into positions 1 and 2.
        self.t.forward_schedule.push(SkipAdd {
            dst_lo: s,
            dst_hi: carry,
            inputs: [a, a, b, b, c, c, 0],
        });
        linear(&mut self.t, [(a, 1), (b, 1), (c, 1), (s, -1), (carry, -2)]);
        (s, carry)
    }
    fn sum(&mut self, words: &[Word]) -> Word {
        let mut acc = words[0];
        for word in &words[1..] {
            let mut carry = 0;
            for j in 0..32 {
                (acc[j], carry) = self.full(acc[j], word[j], carry);
            }
        }
        acc
    }
    fn sigma(&mut self, w: Word, a: usize, b: usize, c: usize, shift: bool) -> Word {
        from_fn(|i| {
            self.full(
                w[(a + i) % 32],
                w[(b + i) % 32],
                if shift && c + i >= 32 {
                    0
                } else {
                    w[(c + i) % 32]
                },
            )
            .0
        })
    }
    fn sha(&mut self, src: &[Word]) -> Vec<u32> {
        let mut m = src[8..24].to_vec();
        for i in 16..64 {
            let x = self.sigma(m[i - 15], 7, 18, 3, true);
            let y = self.sigma(m[i - 2], 17, 19, 10, true);
            m.push(self.sum(&[m[i - 16], x, m[i - 7], y]));
        }
        let mut v: [Word; 8] = src[..8].try_into().unwrap();
        for (k, w) in K.into_iter().zip(m) {
            let [a, b, c, d, e, f, g, h] = v;
            let ch = from_fn(|i| {
                if self.fast {
                    let x = self.xor(f[i], g[i]);
                    let y = self.and(e[i], x);
                    return self.xor(g[i], y);
                }
                // XNOR(e,f) and OR(e,f) share one full adder. Since
                // ef=e+f-OR(e,f), choice+eg=ef+g needs one product.
                let (eq, or) = self.full(e[i], f[i], 1);
                let dst = self.wire();
                self.t.forward_schedule.push(Maj3 {
                    dst,
                    a: f[i],
                    b: g[i],
                    c: eq,
                });
                self.t.constraints.push(SparseRow::product(
                    vec![(e[i], 1), (f[i], 1), (or, -1), (g[i], 1), (dst, -1)],
                    e[i],
                    g[i],
                ));
                dst
            });
            let maj = from_fn(|i| self.full(a[i], b[i], c[i]).1);
            let s = self.sigma(e, 6, 11, 25, false);
            let t = self.sigma(a, 2, 13, 22, false);
            let common = self.sum(&[h, s, ch, constant(k), w]);
            v = [
                self.sum(&[common, t, maj]),
                a,
                b,
                c,
                self.sum(&[d, common]),
                e,
                f,
                g,
            ];
        }
        (0..8).flat_map(|i| self.sum(&[src[i], v[i]])).collect()
    }
    fn blake(&mut self, src: &[Word]) -> Vec<u32> {
        let mut v = [[0; 32]; 16];
        v[..8].copy_from_slice(&src[..8]);
        for i in 0..4 {
            v[8 + i] = constant(IV[i]);
        }
        v[14] = constant(64);
        v[15] = constant(11);
        let mut m: [Word; 16] = src[8..24].try_into().unwrap();
        for _ in 0..7 {
            for i in 0..8 {
                let a = i % 4;
                let b = 4 + (a + i / 4) % 4;
                let c = 8 + (a + 2 * (i / 4)) % 4;
                let d = 12 + (a + 3 * (i / 4)) % 4;
                for (k, p, q) in [(0, 16, 12), (1, 8, 7)] {
                    v[a] = self.sum(&[v[a], v[b], m[2 * i + k]]);
                    v[d] = from_fn(|j| self.xor(v[d][(j + p) % 32], v[a][(j + p) % 32]));
                    v[c] = self.sum(&[v[c], v[d]]);
                    v[b] = from_fn(|j| self.xor(v[b][(j + q) % 32], v[c][(j + q) % 32]));
                }
            }
            m = PERM.map(|i| m[i]);
        }
        (0..256)
            .map(|i| self.xor(v[i / 32][i % 32], v[8 + i / 32][i % 32]))
            .collect()
    }
    fn simon(&mut self) -> Vec<u32> {
        let mut a: [u32; 64] = from_fn(|i| i as u32 + 2 + self.t.public_ties);
        let mut b = from_fn(|i| i as u32 + 66 + self.t.public_ties);
        for k in SIMON_KEYS {
            let t = from_fn(|j| {
                let and = self.and(a[(j + 63) % 64], a[(j + 56) % 64]);
                let x = self.full(b[j], and, a[(j + 62) % 64]).0;
                self.xor(x, (k >> j) as u32 & 1)
            });
            (a, b) = (t, a);
        }
        [a, b].concat()
    }
    // Write the masked link in the temporary parity plane. Requiring
    // p=x+y-2c to be a bit pins c=x&y. Requiring p+mask-2out to be
    // a bit then pins out=p&mask, without committing p separately.
    fn masked_parity(&mut self, x: u32, y: u32, mask: u32) -> u32 {
        let out = self.wire();
        let c = self.wire();
        self.t.forward_schedule.push(SkipAdd {
            dst_lo: out,
            dst_hi: c,
            inputs: [x, x, y, y, 0, 0, 0],
        });
        self.t.forward_schedule.push(And {
            dst: out,
            a: out,
            b: mask,
        });
        let mut p = vec![(x, 1), (y, 1), (c, -2)];
        self.t.constraints.push(SparseRow::affine_bit(p.clone()));
        p.extend([(mask, 1), (out, -2)]);
        self.t.constraints.push(SparseRow::affine_bit(p));
        out
    }

    fn keccak(&mut self, link_mask: Option<u32>) -> Vec<u32> {
        let mut s: [[u32; 64]; 25] =
            from_fn(|i| from_fn(|j| 2 + self.t.public_ties + (64 * i + j) as u32));
        let rot = ROT;
        let compact = link_mask.is_some();
        let scratch = compact.then(|| self.wire());
        let parity = |g: &mut Self, x, y| {
            if compact {
                g.full(x, y, 0).0
            } else {
                g.xor(x, y)
            }
        };
        {
            let c: [[u32; 64]; 5] = from_fn(|x| {
                from_fn(|j| {
                    if let Some(tmp) = scratch {
                        return super::compact::parity5(
                            &mut self.t,
                            tmp,
                            from_fn(|y| s[x + y * 5][j]),
                        );
                    }
                    let p = self.full(s[x][j], s[x + 5][j], s[x + 10][j]).0;
                    self.full(p, s[x + 15][j], s[x + 20][j]).0
                })
            });
            let mut b = [[0; 64]; 25];
            for x in 0..5 {
                for j in 0..64 {
                    let d = parity(self, c[(x + 4) % 5][j], c[(x + 1) % 5][(j + 63) % 64]);
                    for y in 0..5 {
                        let p = x + 5 * y;
                        b[pi(x, y)][(j + rot[p]) % 64] = parity(self, s[p][j], d);
                    }
                }
            }
            for p in 0..25 {
                let x = p % 5;
                let base = p - x;
                for j in 0..64 {
                    let y = b[base + (x + 1) % 5][j];
                    let z = b[base + (x + 2) % 5][j];
                    let v = if let Some(tmp) = scratch {
                        // (!y & z) = z - y*z. Share the temporary NOT
                        // plane across all 1600 chi bits.
                        let dst = self.wire();
                        self.t.forward_schedule.push(Not { dst: tmp, a: y });
                        self.t.forward_schedule.push(And { dst, a: tmp, b: z });
                        self.t
                            .constraints
                            .push(SparseRow::product(vec![(z, 1), (dst, -1)], y, z));
                        dst
                    } else {
                        let n = self.not(y);
                        self.and(n, z)
                    };
                    s[p][j] = match link_mask {
                        Some(mask) if p != 0 => self.masked_parity(b[p][j], v, mask),
                        _ => parity(self, b[p][j], v),
                    };
                }
            }
            for j in 0..64 {
                if let Some(tmp) = scratch {
                    // The selector sum is one. On its support the
                    // round-constant bit is a sum of disjoint indicators.
                    let mut terms = Vec::new();
                    let mut c = 0;
                    for (i, &rc) in RC.iter().enumerate() {
                        if rc >> j & 1 != 0 {
                            let bit = 1602 + i as u32;
                            terms.push((bit, 1));
                            self.t.forward_schedule.push(Xor {
                                dst: tmp,
                                a: c,
                                b: bit,
                            });
                            c = tmp;
                        }
                    }
                    if c != 0 {
                        let dst_lo = self.wire();
                        let dst_hi = self.wire();
                        let a = s[0][j];
                        self.t.forward_schedule.push(SkipAdd {
                            dst_lo,
                            dst_hi,
                            inputs: [a, a, c, c, 0, 0, 0],
                        });
                        terms.extend([(a, 1), (dst_lo, -1), (dst_hi, -2)]);
                        linear(&mut self.t, terms);
                        s[0][j] = dst_lo;
                    }
                    continue;
                }
                let mut c = 0;
                for (i, &rc) in RC.iter().enumerate() {
                    if rc >> j & 1 != 0 {
                        c = self.xor(c, 1602 + self.t.public_ties + i as u32);
                    }
                }
                s[0][j] = self.xor(s[0][j], c);
            }
        }
        if let Some(mask) = link_mask {
            // Lane zero receives iota before masking.
            for bit in &mut s[0] {
                *bit = self.and(*bit, mask);
            }
        }
        if let Some(dst) = scratch {
            self.t.forward_schedule.push(Xor { dst, a: 0, b: 0 });
            linear(&mut self.t, [(dst, 1)]);
        }
        s.concat()
    }
}

fn constant(v: u32) -> Word {
    from_fn(|j| v >> j & 1)
}
// The low and high bits of b + rot2 + (rot1 & rot8 XOR key)
// determine the next state and one carry. Recover the product from
// these two bits and check its parity directly. The last two rounds
// write the two output halves, in reverse order.
pub(super) fn simon_compact(public: bool) -> TableSpec {
    let mut t = public_table("simon128", 128, 128);
    if !public {
        t.public_ties = 0;
    }
    let mut g = Gates { t, fast: false };
    let tmp = g.wire();
    let mut a: [u32; 64] = from_fn(|j| 130 + j as u32);
    let mut b = from_fn(|j| 194 + j as u32);
    for (round, key) in SIMON_KEYS.into_iter().enumerate() {
        let next = from_fn(|j| {
            let x = a[(j + 63) % 64];
            let y = a[(j + 56) % 64];
            let z = a[(j + 62) % 64];
            let dst = if round < 66 {
                g.wire()
            } else {
                2 + 64 * (67 - round as u32) + j as u32
            };
            let carry = g.wire();
            let flip = (key >> j) & 1 != 0;
            g.t.forward_schedule.push(And {
                dst: tmp,
                a: x,
                b: y,
            });
            if flip {
                g.t.forward_schedule.push(Not { dst: tmp, a: tmp });
            }
            g.t.forward_schedule.push(SkipAdd {
                dst_lo: if public && round >= 66 { tmp } else { dst },
                dst_hi: carry,
                inputs: [b[j], b[j], z, z, tmp, tmp, 0],
            });
            let k = if flip { -2 } else { 2 };
            let mut parity = vec![
                (x, 1),
                (y, 1),
                (b[j], k),
                (z, k),
                (dst, -k),
                (carry, -2 * k),
            ];
            if flip {
                parity.push((1, -2));
            }
            g.t.constraints.push(SparseRow::affine_bit(parity));
            dst
        });
        (a, b) = (next, a);
    }
    g.t.forward_schedule.push(Xor {
        dst: tmp,
        a: 0,
        b: 0,
    });
    linear(&mut g.t, [(tmp, 1)]);
    g.t
}

pub(super) fn build(h: Hash, fast: bool, public: bool) -> TableSpec {
    let (input, output) = match h {
        Hash::Simon128 => (128, 128),
        Hash::Keccak => (1624, 1600),
        _ => (768, 256),
    };
    let mode = if fast { "fastbool" } else { "integer" };
    let ties = if public { output } else { 0 };
    let keep_output = !public || h == Hash::Keccak;
    let name = if h == Hash::Simon128 && public && !fast {
        h.name().to_owned()
    } else {
        format!("{}-{mode}", h.name())
    };
    let t = public_table(&name, ties, input + if keep_output { output } else { 0 });
    let mut g = Gates { t, fast };
    if h == Hash::Keccak {
        linear(
            &mut g.t,
            (1602 + ties..1626 + ties).map(|w| (w, 1)).chain([(1, -1)]),
        );
    }
    let words: Vec<Word> = (0..input / 32)
        .map(|i| from_fn(|j| 2 + ties + i * 32 + j as u32))
        .collect();
    let out = match h {
        Hash::Sha256 => g.sha(&words),
        Hash::Blake3 => g.blake(&words),
        Hash::Simon128 => g.simon(),
        Hash::Keccak => g.keccak(None),
    };
    for (j, w) in out.into_iter().enumerate() {
        let dst = if keep_output {
            2 + input + ties + j as u32
        } else {
            2 + j as u32
        };
        linear(&mut g.t, [(w, 1), (dst, -1)]);
        if public && h == Hash::Keccak {
            g.t.constraints.push(SparseRow::product(
                vec![(2 + j as u32, 1)],
                dst,
                1625 + ties,
            ));
        }
    }
    g.t
}

pub(super) fn chain_rounds(fast: bool, public: bool) -> (TableSpec, spliff_core::HotwireLinkSpec) {
    let compact = !public && !fast;
    let (t, outputs) = if compact {
        // Use the computed chi/iota wires directly as the end of each
        // transition. There is no second 1600-bit output witness.
        let mut t = table("keccak-integer", 1624);
        linear(&mut t, (1602..1626).map(|w| (w, 1)).chain([(1, -1)]));
        let mut g = Gates { t, fast: false };
        let mask = g.not(1625);
        let outputs = g.keccak(Some(mask));
        (g.t, outputs)
    } else {
        let t = build(Hash::Keccak, fast, public);
        let out = 2 + t.public_ties + 1624;
        (t, (out..out + 1600).collect())
    };
    let base = 2 + t.public_ties;
    let mut g = Gates { t, fast: false };
    let prev = g.not(base + 1600);
    let next = (!compact).then(|| g.not(base + 1623));
    let mut start = Vec::new();
    let mut end = Vec::new();
    for (i, wire) in outputs.into_iter().enumerate() {
        start.push(g.and(base + i as u32, prev));
        end.push(next.map_or(wire, |mask| g.and(wire, mask)));
    }
    for i in 0..24 {
        start.push(base + 1600 + i);
        end.push(base + 1600 + (i + 23) % 24);
    }
    let mut pin: Vec<_> = (0..24).map(|i| (base + 1600 + i, i as i8)).collect();
    let bits = 5;
    let base = g.t.num_wires;
    for _ in 0..2 * bits {
        let dst = g.wire();
        g.t.forward_schedule.push(Hint {
            dst,
            hint_idx: g.t.num_hints,
        });
        g.t.num_hints += 1;
    }
    let address = pointer(&mut g.t, base, bits);
    for (c, scale) in address.iter().zip([1, 4, 16]) {
        for i in 0..1 << c.log_width {
            pin.push((c.base_wire + i, -(i as i8) * scale));
        }
    }
    linear(&mut g.t, pin);
    (
        g.t,
        spliff_core::HotwireLinkSpec {
            regions: vec![(0, address, start, end)],
            bindings: Default::default(),
            virtual_reads: vec![],
        },
    )
}

// Extend the single-permutation ABI without changing its round circuit.
// The clock equation ties a 5-bit clock to the round. For a
// batch the clock must instead equal 24 * permutation + round. Validate
// the exact pin before replacing it, including for emitted schedules.
pub(super) fn batch_clock(
    t: &mut TableSpec,
    links: &mut spliff_core::HotwireLinkSpec,
    permutations: usize,
) -> Result<(u8, u8)> {
    let clock_bits = (24 * permutations).next_power_of_two().ilog2() as u8;
    let index_bits = permutations.next_power_of_two().ilog2() as u8;
    if permutations == 1 {
        return Ok((5, 0));
    }
    let sel = 1602 + t.public_ties;
    let addr = &mut links.regions[0].1;
    let mut pin: Vec<_> = (0..24).map(|i| (sel + i, i as i8)).collect();
    if !addr.iter().map(|c| c.log_width).eq([2, 2, 1]) || clock_bits > 34 {
        return Err("Keccak clock ABI".into());
    }
    for (c, scale) in addr.iter().zip([1, 4, 16]) {
        for i in 0..1 << c.log_width {
            pin.push((c.base_wire + i, -(i as i8) * scale));
        }
    }
    // A Lean round may end with linear scratch pins after the clock.
    let pin = SparseRow::linear(pin);
    let row = t
        .constraints
        .iter()
        .rposition(|r| *r == pin)
        .ok_or("Keccak round pin")?;
    let high = t.num_wires;
    let index = high + 2 * (clock_bits - 5) as u32;
    for dst in high..index + index_bits as u32 {
        t.forward_schedule.push(Hint {
            dst,
            hint_idx: t.num_hints,
        });
        t.num_wires += 1;
        t.num_hints += 1;
    }
    addr.extend(pointer(t, high, clock_bits - 5));
    let mut terms: Vec<_> = (0..24).map(|i| (sel + i, i as i8, 0)).collect();
    terms.extend((0..index_bits).map(|i| (index + u32::from(i), 24, i)));
    let mut shift = 0;
    for c in addr {
        terms.extend((1..1 << c.log_width).map(|j| (c.base_wire + j, -(j as i8), shift)));
        shift += c.log_width;
    }
    t.constraints[row] = SparseRow::weighted(terms);
    Ok((clock_bits, index_bits))
}

pub(super) const ROT: [usize; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];
/// Destination lane of π, with lanes numbered x + 5y.
pub(super) fn pi(x: usize, y: usize) -> usize {
    y + 5 * ((2 * x + 3 * y) % 5)
}

pub(crate) fn round(s: &mut [u64; 25], i: usize) {
    let c: [u64; 5] = from_fn(|x| (0..5).fold(0, |z, y| z ^ s[x + 5 * y]));
    let mut b = [0; 25];
    for x in 0..5 {
        let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        for y in 0..5 {
            let p = x + 5 * y;
            b[pi(x, y)] = (s[p] ^ d).rotate_left(ROT[p] as u32);
        }
    }
    for p in 0..25 {
        let (x, y) = (p % 5, p / 5 * 5);
        s[p] = b[p] ^ (!b[y + (x + 1) % 5] & b[y + (x + 2) % 5]);
    }
    s[0] ^= RC[i];
}
pub(super) const RC: [u64; 24] = [
    1,
    0x8082,
    0x800000000000808a,
    0x8000000080008000,
    0x808b,
    0x80000001,
    0x8000000080008081,
    0x8000000000008009,
    0x8a,
    0x88,
    0x80008009,
    0x8000000a,
    0x8000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x80000001,
    0x8000000080008008,
];

pub(super) const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

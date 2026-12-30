use super::*;
use std::array::from_fn;

type Word = [u32; 64];
fn constant(v: u64) -> Word {
    from_fn(|i| (v >> i) as u32 & 1)
}
// One partial sum and up to four serial carries. Their final values are
// cleared after the schedule, so only limb results enter the matrix.
const SCRATCH: u32 = 2 + 768;
const TEMPS: u32 = 5;

fn add(t: &mut TableSpec, args: &[Word]) -> Word {
    let n = args.len() - 1;
    assert!((1..=4).contains(&n));
    let mut out = [0; 64];
    let mut carry = [0; 4];
    let mut previous = None;
    for start in [0, 32] {
        let mut terms = Vec::with_capacity(32 * (args.len() + 1) + 8);
        if let Some(base) = previous {
            terms.extend((0..4).map(|i| (base + i, 1, i as u8)));
        }
        for i in 0..32 {
            let j = start + i;
            let dst = t.num_wires;
            t.num_wires += 1;
            out[j] = dst;
            let mut a = args[0][j];
            for (k, w) in args[1..].iter().enumerate() {
                let b = w[j];
                let c = carry[k];
                let lo = if k + 1 == n { dst } else { SCRATCH };
                let hi = SCRATCH + 1 + k as u32;
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo: lo,
                    dst_hi: hi,
                    inputs: [a, a, b, b, c, c, 0],
                });
                a = lo;
                carry[k] = hi;
            }
            terms.extend(args.iter().map(|w| (w[j], 1, i as u8)));
            terms.push((dst, -1, i as u8));
        }
        // The high limb needs the sum of the individual carries. The
        // weighted equation fixes all four PopCount digits, including zeros.
        let dst = t.num_wires;
        t.num_wires += 4;
        t.forward_schedule.push(BitSliceOp::PopCount {
            dst,
            inputs: carry[..n].to_vec(),
        });
        terms.extend((0..4).map(|i| (dst + i, -1, 32 + i as u8)));
        t.constraints.push(SparseRow::weighted(terms));
        previous = Some(dst);
    }
    out
}

fn majority(t: &mut TableSpec, a: u32, b: u32, c: u32) -> u32 {
    let dst = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::Maj3 { dst, a, b, c });
    t.constraints.push(SparseRow::affine_bit(vec![
        (a, 1),
        (b, 1),
        (c, 1),
        (dst, -2),
    ]));
    dst
}

fn sigma(t: &mut TableSpec, x: Word, a: usize, b: usize, c: usize, shift: bool) -> Word {
    from_fn(|i| {
        full(
            t,
            x[(i + a) % 64],
            x[(i + b) % 64],
            if shift && i + c >= 64 {
                0
            } else {
                x[(i + c) % 64]
            },
        )
        .0
    })
}

// One SHA-512 block for R || A || root. Public bytes start with R,S,
// then the signed root. The leader key is fixed by the slot schedule.
pub(super) fn leader(key: &Digest, l: &Nat) -> TableSpec {
    let mut t = public_table(768);
    t.num_wires += TEMPS;
    let mut m: Vec<Word> = (0..12)
        .map(|j| {
            from_fn(|i| {
                let bit = (7 - i / 8) * 8 + i % 8;
                if (4..8).contains(&j) {
                    u32::from(key[(j - 4) * 8 + bit / 8] >> (bit % 8) & 1)
                } else {
                    2 + (j * 64 + bit) as u32
                }
            })
        })
        .collect();
    m.extend([1 << 63, 0, 0, 768].map(constant));
    for i in 16..80 {
        let s0 = sigma(&mut t, m[i - 15], 1, 8, 7, true);
        let s1 = sigma(&mut t, m[i - 2], 19, 61, 6, true);
        m.push(add(&mut t, &[m[i - 16], s0, m[i - 7], s1]));
    }
    let init = H512_512.map(constant);
    let mut state = init;
    for (k, w) in K64.into_iter().zip(m) {
        let [a, b, c, d, e, f, g, h] = state;
        let ch = from_fn(|i| {
            let ef = and(&mut t, e[i], f[i]);
            let dst = t.num_wires;
            t.num_wires += 1;
            t.forward_schedule.push(BitSliceOp::Xor {
                dst: SCRATCH,
                a: e[i],
                b: g[i],
            });
            t.forward_schedule.push(BitSliceOp::Maj3 {
                dst,
                a: f[i],
                b: g[i],
                c: SCRATCH,
            });
            // Choose = g + e*f - e*g.
            t.constraints.push(SparseRow::product(
                vec![(ef, 1), (g[i], 1), (dst, -1)],
                e[i],
                g[i],
            ));
            dst
        });
        let maj = from_fn(|i| majority(&mut t, a[i], b[i], c[i]));
        let s1 = sigma(&mut t, e, 14, 18, 41, false);
        let s0 = sigma(&mut t, a, 28, 34, 39, false);
        let common = add(&mut t, &[h, s1, ch, constant(k), w]);
        state = [
            add(&mut t, &[common, s0, maj]),
            a,
            b,
            c,
            add(&mut t, &[d, common]),
            e,
            f,
            g,
        ];
    }
    // Preserve a contiguous digest for a single cross-row copy.
    let mut digest = Vec::with_capacity(512);
    for i in 0..8 {
        let out = add(&mut t, &[init[i], state[i]]);
        for byte in out.chunks_exact(8).rev() {
            digest.extend_from_slice(byte);
        }
    }
    let bound = (Nat::from(1u8) << 256usize) - l;
    let mut carry = 0;
    for i in 0..256 {
        carry = majority(&mut t, 258 + i, bound.bit(i as u64) as u32, carry);
    }
    linear(&mut t, [(carry, 1)]);
    for dst in SCRATCH..SCRATCH + TEMPS {
        t.forward_schedule.push(BitSliceOp::Xor { dst, a: 0, b: 0 });
    }
    linear(&mut t, (SCRATCH..SCRATCH + TEMPS).map(|w| (w, 1)));
    for limb in digest.chunks_exact(32) {
        let base = t.num_wires;
        t.num_wires += 32;
        for (i, &a) in limb.iter().enumerate() {
            let dst = base + i as u32;
            t.forward_schedule.push(BitSliceOp::Xor { dst, a, b: 0 });
        }
        t.constraints.push(SparseRow::weighted(
            limb.iter().enumerate().flat_map(|(i, &a)| {
                [(a, 1, i as u8), (base + i as u32, -1, i as u8)]
            }),
        ));
    }
    t
}

// SHA-256 compression CV, message words and output are little-endian
// wires in big-endian word order. Map a byte on the wire to that ABI.
pub(super) fn sha_byte(t: u16, row: usize, base: u32, i: usize) -> Port {
    Port(t, (row + i / 64) as u32, base + 8 * ((i % 64) ^ 3) as u32)
}

const DST: &[u8] = b"BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";
pub(super) struct Xmd {
    start: usize,
    b0: Digest,
    pub bytes: [u8; 256],
    blocks: Vec<Block>,
}
impl Xmd {
    pub fn new(rows: &mut Vec<Block>, msg: &[u8]) -> Self {
        let start = rows.len();
        let suffix = [DST, &[DST.len() as u8]].concat();
        let b0 = sha_chain(rows, IV, 0, &[&[0; 64], msg, &[1, 0, 0], &suffix]);
        let mut bytes = [0; 256];
        let mut x = b0;
        for (i, part) in bytes.chunks_exact_mut(32).enumerate() {
            let b = sha_chain(rows, IV, 0, &[&x, &[i as u8 + 1], &suffix]);
            part.copy_from_slice(&b);
            x = from_fn(|j| b0[j] ^ b[j]);
        }
        Self {
            start,
            b0,
            bytes,
            blocks: rows[start..].to_vec(),
        }
    }

    pub fn bind(&self, c: &Circuit, t: u16, msg: Port, wide: [Port; 4]) {
        let mut off = self.start;
        let b0 = self.start + 2;
        for i in 0..9 {
            let n = if i == 0 { 3 } else { 2 };
            c.pin(Port(t, off as u32, 258), IV.map(u32::to_le_bytes).as_flattened());
            for j in 1..n {
                c.copy(
                    Port(t, (off + j - 1) as u32, 2),
                    Port(t, (off + j) as u32, 258),
                    256,
                );
            }
            // Pin the XMD prefix, counter, DST, SHA padding and bit length.
            // Leave only the vote bytes or the preceding digest variable.
            for j in 0..n * 64 {
                let dst = sha_byte(t, off, 514, j);
                if i == 0 && (64..107).contains(&j) {
                    c.copy(at(msg, 8 * (j - 64)), dst, 8);
                } else if i == 0 || j >= 32 {
                    let block = &self.blocks[off - self.start + j / 64];
                    c.pin(dst, &[block.words[j % 64 / 4].to_be_bytes()[j % 4]]);
                }
            }
            if i > 0 {
                if i == 1 {
                    c.copy(Port(t, b0 as u32, 2), Port(t, off as u32, 514), 256);
                } else {
                    let prev = (i - 2) * 32;
                    // The stored digests are big-endian within each SHA word.
                    let data: [u8; 64] = from_fn(|j| {
                        if j < 32 {
                            self.b0[j ^ 3]
                        } else {
                            self.bytes[prev + ((j - 32) ^ 3)]
                        }
                    });
                    let p = c.row(
                        "votor_xmd_xor",
                        || {
                            let mut t = table("", 512);
                            t.num_wires += 512;
                            for j in 0..256 {
                                let (a, b, dst, p) = (2 + j, 258 + j, 514 + j, 770 + j);
                                t.forward_schedule.push(BitSliceOp::SkipAdd {
                                    dst_lo: dst,
                                    dst_hi: p,
                                    inputs: [a, a, b, b, 0, 0, 0],
                                });
                                linear(&mut t, [(a, 1), (b, 1), (p, -2), (dst, -1)]);
                            }
                            t
                        },
                        &data,
                    );
                    c.copy(Port(t, b0 as u32, 2), p, 256);
                    c.copy(Port(t, (off - 1) as u32, 2), at(p, 256), 256);
                    c.copy(at(p, 512), Port(t, off as u32, 514), 256);
                }
                for j in 0..8 {
                    let k = (i - 1) * 8 + j;
                    c.copy(
                        Port(t, (off + 1) as u32, 2 + 32 * j as u32),
                        at(wide[k / 16], (15 - k % 16) * 32),
                        32,
                    );
                }
            }
            off += n;
        }
    }
}

// FIPS 180-4 sections 4.2.3 and 5.3.5.

const K64: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];
const H512_512: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

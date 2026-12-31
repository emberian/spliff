use super::*;
use std::array::from_fn;

type Word = [u32; 64];
fn constant(v: u64) -> Word {
    from_fn(|i| (v >> i) as u32 & 1)
}

pub(super) const DIGEST: u32 = 2 + 768;
const SCRATCH: u32 = DIGEST + 512;
const TEMP: u32 = SCRATCH + 6;
const TEMPS: u32 = 7;

#[derive(Clone, Copy)]
enum Operand<'a> {
    Input(&'a Word),
    Complement(&'a Word),
    Sigma(&'a Word, [usize; 3], bool),
}
use Operand::*;

impl Operand<'_> {
    // Only the carry of a three-bit parity is committed. Its low bit
    // lives in TEMP until the adder consumes it in this same column.
    fn bit(self, t: &mut TableSpec, j: usize, terms: &mut Vec<(u32, i8, u8)>) -> u32 {
        let shift = (j % 32) as u8;
        match self {
            Input(x) => {
                terms.push((x[j], 1, shift));
                x[j]
            }
            Complement(x) => {
                t.forward_schedule
                    .push(BitSliceOp::Not { dst: TEMP, a: x[j] });
                terms.extend([(1, 1, shift), (x[j], -1, shift)]);
                TEMP
            }
            Sigma(x, [a, b, c], logical) => {
                let a = x[(j + a) % 64];
                let b = x[(j + b) % 64];
                let c = if logical && j + c >= 64 {
                    0
                } else {
                    x[(j + c) % 64]
                };
                if a <= 1 && b <= 1 && c <= 1 {
                    let parity = a ^ b ^ c;
                    terms.push((parity, 1, shift));
                    return parity;
                }
                let carry = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo: TEMP,
                    dst_hi: carry,
                    inputs: [a, a, b, b, c, c, 0],
                });
                let parity = vec![(a, 1), (b, 1), (c, 1), (carry, -2)];
                terms.extend(parity.iter().map(|&(w, k)| (w, k, shift)));
                t.constraints.push(SparseRow::affine_bit(parity));
                TEMP
            }
        }
    }
}

// Each half-word equation binds its result and the population of its
// serial carries. Complement plus the low carry implements subtraction.
fn add(t: &mut TableSpec, args: &[Operand<'_>], digest: Option<u32>) -> Word {
    let n = args.len() - 1;
    assert!(matches!(args[0], Input(_)) && matches!(n, 1 | 3..=5));
    let mut out = [0; 64];
    let mut carry = [0; 5];
    carry[0] = args.iter().filter(|v| matches!(v, Complement(_))).count() as u32;
    assert!(carry[0] <= 1);
    let mut previous = None;
    for start in [0, 32] {
        let mut terms = Vec::with_capacity(384);
        if let Some((base, bits)) = previous {
            terms.extend((0..bits).map(|i| (base + i, 1, i as u8)));
        } else if carry[0] == 1 {
            terms.push((1, 1, 0));
        }
        for j in start..start + 32 {
            let dst = if let Some(base) = digest {
                base + (j ^ 56) as u32
            } else {
                t.num_wires += 1;
                t.num_wires - 1
            };
            out[j] = dst;
            let mut a = args[0].bit(t, j, &mut terms);
            for (k, w) in args[1..].iter().enumerate() {
                let b = w.bit(t, j, &mut terms);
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
            terms.push((dst, -1, (j % 32) as u8));
        }
        let dst = t.num_wires;
        let bits = match n {
            1 => {
                t.forward_schedule.push(BitSliceOp::Xor {
                    dst,
                    a: carry[0],
                    b: 0,
                });
                1
            }
            3 => {
                let [a, b, c, _, _] = carry;
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo: dst,
                    dst_hi: dst + 1,
                    inputs: [a, a, b, b, c, c, 0],
                });
                2
            }
            _ => {
                // Four or five serial carries fit in three digits.
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo: dst + 1,
                    dst_hi: dst + 2,
                    inputs: [carry[0], carry[1], carry[2], carry[3], carry[4], 0, 0],
                });
                let mut a = carry[0];
                for &b in &carry[1..n] {
                    t.forward_schedule.push(BitSliceOp::Xor { dst, a, b });
                    a = dst;
                }
                3
            }
        };
        t.num_wires += bits;
        terms.extend((0..bits).map(|i| (dst + i, -1, 32 + i as u8)));
        t.constraints.push(SparseRow::weighted(terms));
        previous = Some((dst, bits));
    }
    out
}

// One SHA-512 block for R || A || root. Public bytes start with R,S,
// then the signed root. The leader key is fixed by the slot schedule.
pub(super) fn leader(key: &Digest, l: &Nat) -> TableSpec {
    ed25519(key, l, true, 32)
}

// Both layouts use the same 768 input wires. A standalone row starts
// with the public message followed by the private R || S.
pub(super) fn ed25519(key: &Digest, l: &Nat, public: bool, len: usize) -> TableSpec {
    assert!(len <= 32);
    let (mut t, sig, msg) = if public {
        (public_table(768), 2, 514)
    } else {
        (crate::public_table("", 256, 512), 258, 2)
    };
    for i in len * 8..256 {
        linear(&mut t, [(msg + i as u32, 1)]);
    }
    t.num_wires += 512 + TEMPS;
    let mut m: Vec<Word> = (0..13)
        .map(|j| {
            from_fn(|i| {
                let bit = (7 - i / 8) * 8 + i % 8;
                let offset = j * 64 + bit;
                match offset / 8 {
                    0..32 => sig + offset as u32,
                    32..64 => u32::from(key[offset / 8 - 32] >> (bit % 8) & 1),
                    byte if byte < 64 + len => msg + (offset - 512) as u32,
                    byte => u32::from(byte == 64 + len && bit % 8 == 7),
                }
            })
        })
        .collect();
    m.extend([0, 0, (512 + 8 * len) as u64].map(constant));
    for i in 16..80 {
        m.push(add(
            &mut t,
            &[
                Input(&m[i - 16]),
                Sigma(&m[i - 15], [1, 8, 7], true),
                Input(&m[i - 7]),
                Sigma(&m[i - 2], [19, 61, 6], true),
            ],
            None,
        ));
    }
    let init = H512_512.map(constant);
    let mut state = init;
    for (round, (k, w)) in K64.into_iter().zip(m).enumerate() {
        let last = round == K64.len() - 1;
        let [a, b, c, d, e, f, g, h] = state;
        let ch = from_fn(|i| {
            if e[i] == 0 || f[i] == g[i] {
                return g[i];
            }
            if e[i] == 1 {
                return f[i];
            }
            let dst = t.num_wires;
            t.num_wires += 1;
            choose(&mut t, TEMP, dst, e[i], f[i], g[i]);
            dst
        });
        let maj = from_fn(|i| majority(&mut t, a[i], b[i], c[i]));
        // E' = D + T1, so A' = E' - D + T2 modulo 2^64. In the last
        // round absorb IV[4] into K and correct A' by IV[0] - IV[4].
        let k = if last { k.wrapping_add(H512_512[4]) } else { k };
        let next_e = add(
            &mut t,
            &[
                Input(&h),
                Sigma(&e, [14, 18, 41], false),
                Input(&ch),
                Input(&constant(k)),
                Input(&w),
                Input(&d),
            ],
            last.then_some(DIGEST + 4 * 64),
        );
        let correction = constant(H512_512[0].wrapping_sub(H512_512[4]));
        let args = [
            Input(&next_e),
            Complement(&d),
            Sigma(&a, [28, 34, 39], false),
            Input(&maj),
            Input(&correction),
        ];
        let next_a = add(
            &mut t,
            &args[..4 + usize::from(last)],
            last.then_some(DIGEST),
        );
        state = [next_a, a, b, c, next_e, e, f, g];
    }
    canonical(&mut t, sig + 256, 256, l);
    for i in [1, 2, 3, 5, 6, 7] {
        add(
            &mut t,
            &[Input(&init[i]), Input(&state[i])],
            Some(DIGEST + i as u32 * 64),
        );
    }
    for dst in SCRATCH..SCRATCH + TEMPS {
        t.forward_schedule.push(BitSliceOp::Xor { dst, a: 0, b: 0 });
    }
    linear(&mut t, (SCRATCH..SCRATCH + TEMPS).map(|w| (w, 1)));
    t
}

// SHA-256 compression CV, message words and output are little-endian
// wires in big-endian word order. Map a byte on the wire to that ABI.
pub(crate) fn sha_byte(t: u16, row: usize, base: u32, i: usize) -> Port {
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
            c.pin(
                Port(t, off as u32, 258),
                IV.map(u32::to_le_bytes).as_flattened(),
            );
            for j in 1..n {
                c.copy(
                    Port(t, (off + j - 1) as u32, 2),
                    Port(t, (off + j) as u32, 258),
                    256,
                );
            }
            // Pin the XMD prefix, counter, DST, SHA padding and bit length.
            // Leave only the vote bytes or the preceding digest variable.
            for j in 0..n {
                let block = &self.blocks[off - self.start + j];
                let words = block.words.map(u32::to_le_bytes);
                let first = match (i, j) {
                    (0, 1) => {
                        for byte in 0..43 {
                            c.copy(at(msg, 8 * byte), sha_byte(t, off + j, 514, byte), 8);
                        }
                        c.pin(sha_byte(t, off + j, 514, 43), &words[10][..1]);
                        44
                    }
                    (0, _) => 0,
                    (_, 0) => 32,
                    _ => 0,
                };
                c.pin(
                    Port(t, (off + j) as u32, 514 + 8 * first as u32),
                    &words.as_flattened()[first..],
                );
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

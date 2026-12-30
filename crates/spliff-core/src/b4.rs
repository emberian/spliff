//! Public B4 key and the coefficient-domain lift shared by all engines.
use crate::field::{B4Ring, B4_N as N, B4_P1, B4_P2, B4_RANK as R};
use alloc::{vec, vec::Vec};

pub const PRIMES: [u32; 2] = [B4_P1, B4_P2];
pub const ROOTS: [u32; 2] = [949217896, 665670555];
pub const IMAGE: usize = image_words(R);

/// `u32` word count per B4 column image at Module-SIS `rank` (`<= B4_RANK`).
#[inline(always)]
pub const fn image_words(rank: usize) -> usize {
    2 * rank * N
}

/// A reduced multiplier and its Shoup quotient floor(w * 2^32 / p).
#[inline]
pub const fn shoup(w: u32, p: u32) -> [u32; 2] {
    [w, (((w as u64) << 32) / p as u64) as u32]
}

pub fn layout(width: usize) -> Option<(usize, usize)> {
    let k = match width {
        2..=131072 => 128,
        131073..=262144 => 64,
        262145..=524288 => 32,
        _ => return None,
    };
    Some(((65536 / width).clamp(1, 64), k))
}

/// Natural odd-root order, [ring, rank, prime, frequency].
pub fn key(rings: usize) -> Vec<B4Ring> {
    key_tiles(rings, rings.max(1)).next().unwrap_or_default()
}

/// Continue the same rejection stream across tiles. Ring offsets cannot
/// be converted to XOF offsets because a candidate may be rejected.
pub fn key_tiles(rings: usize, tile: usize) -> impl Iterator<Item = Vec<B4Ring>> {
    assert!(tile > 0);
    let mut reader = blake3::Hasher::new_keyed(&[0; 32])
        .update(b"spliff/b4/key")
        .update(&0u64.to_le_bytes())
        .finalize_xof();
    let mut bytes = [0; 4096];
    let mut pos = bytes.len();
    (0..rings).step_by(tile).map(move |start| {
        let mut key = vec![B4Ring::default(); (rings - start).min(tile) * R];
        for ring in &mut key {
            for (p, values) in PRIMES.into_iter().zip([&mut ring.p1, &mut ring.p2]) {
                for v in values {
                    loop {
                        if pos == bytes.len() {
                            reader.fill(&mut bytes);
                            pos = 0;
                        }
                        let x = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
                            & 0x7fffffff;
                        pos += 4;
                        if x < p {
                            *v = x;
                            break;
                        }
                    }
                }
            }
        }
        key
    })
}

const fn powers(inverse: bool) -> [[u32; N]; 2] {
    let mut out = [[1; N]; 2];
    let mut i = 0;
    while i < 2 {
        let p = PRIMES[i] as u64;
        let mut j = 1;
        let mut w = 1;
        while j < N {
            w = w * (ROOTS[i] as u64) % p;
            let e = (j as u8).reverse_bits() as usize;
            if inverse {
                out[i][((N - j) as u8).reverse_bits() as usize] = (p - w) as u32;
            } else {
                out[i][e] = w as u32;
            }
            j += 1;
        }
        i += 1;
    }
    out
}

const FORWARD: [[u32; N]; 2] = powers(false);
const INVERSE: [[u32; N]; 2] = powers(true);

fn bit_reverse(a: &mut [u32; N]) {
    for i in 0..N {
        let j = (i as u8).reverse_bits() as usize;
        if i < j {
            a.swap(i, j);
        }
    }
}

fn ntt<const P: u32>(a: &mut [u32; N], prime: usize, inverse: bool) {
    let mul = |x: u32, y: u32| (u64::from(x) * u64::from(y) % u64::from(P)) as u32;
    if inverse {
        bit_reverse(a);
    }
    for step in 0..8 {
        let n = if inverse { 128 >> step } else { 1 << step };
        let half = N / (2 * n);
        for (i, pair) in a.chunks_exact_mut(2 * half).enumerate() {
            let w = if inverse {
                INVERSE[prime][n + i]
            } else {
                FORWARD[prime][n + i]
            };
            let (lo, hi) = pair.split_at_mut(half);
            for (x, y) in lo.iter_mut().zip(hi) {
                let b = if inverse { *y } else { mul(*y, w) };
                let sum = *x + b;
                let diff = if *x >= b { *x - b } else { *x + P - b };
                *x = if sum >= P { sum - P } else { sum };
                *y = if inverse { mul(diff, w) } else { diff };
            }
        }
    }
    if inverse {
        for v in a {
            *v = mul(*v, P - (P - 1) / N as u32);
        }
    } else {
        bit_reverse(a);
    }
}

pub fn transform(r: &mut B4Ring, inverse: bool) {
    ntt::<B4_P1>(&mut r.p1, 0, inverse);
    ntt::<B4_P2>(&mut r.p2, 1, inverse);
}

/// Transform up to one ring of signed coefficients, zero-padding a short tail.
pub fn spectrum(coefficients: impl Iterator<Item = i32>) -> B4Ring {
    let mut ring = B4Ring::default();
    for (i, v) in coefficients.take(N).enumerate() {
        ring.p1[i] = i64::from(v).rem_euclid(i64::from(B4_P1)) as u32;
        ring.p2[i] = i64::from(v).rem_euclid(i64::from(B4_P2)) as u32;
    }
    transform(&mut ring, false);
    ring
}

/// Spectra of the B4 key in its native primes and, for the integer
/// bridge, the same least nonnegative coefficients in the opposite primes.
pub struct BlockKey {
    pub native: Vec<B4Ring>,
    #[cfg(feature = "std")]
    pub cross: Vec<B4Ring>,
}

impl BlockKey {
    pub fn new(rings: usize) -> Self {
        let native = key(rings);
        #[cfg(feature = "std")]
        let cross = native
            .iter()
            .copied()
            .map(|mut r| {
                transform(&mut r, true);
                let mut swapped = B4Ring {
                    p1: r.p2.map(|v| v % B4_P1),
                    p2: r.p1,
                };
                transform(&mut swapped, false);
                swapped
            })
            .collect();
        Self {
            native,
            #[cfg(feature = "std")]
            cross,
        }
    }

    pub fn rings(&self) -> usize {
        self.native.len() / R
    }

    /// Recover just one polynomial in coefficient order, on demand.
    pub fn poly(&self, col: usize, rank: usize, prime: usize) -> [u32; N] {
        let a = &self.native[col * R + rank];
        match prime {
            0 => {
                let mut coeff = a.p1;
                ntt::<B4_P1>(&mut coeff, 0, true);
                coeff
            }
            1 => {
                let mut coeff = a.p2;
                ntt::<B4_P2>(&mut coeff, 1, true);
                coeff
            }
            _ => panic!("invalid B4 prime index"),
        }
    }

    pub fn lift_image(cm: &[B4Ring]) -> Option<Vec<u32>> {
        if cm.len() != R {
            return None;
        }
        let mut out = Vec::with_capacity(IMAGE);
        for mut r in cm.iter().copied() {
            if r.p1.iter().any(|&x| x >= B4_P1) || r.p2.iter().any(|&x| x >= B4_P2) {
                return None;
            }
            transform(&mut r, true);
            out.extend(r.p1);
            out.extend(r.p2);
        }
        Some(out)
    }
}

/// Two odd-root tables for the 32-lane binary NTT on CUDA and Metal.
pub const TWIDDLE_WORDS: usize = 48 * 32 * 2;
/// Odd powers of a primitive 512th root, `W[j] = w(psi^(2*j+1))`.
pub fn simd_twiddles(roots: [u32; 2]) -> [u32; TWIDDLE_WORDS] {
    let mut table = [0; TWIDDLE_WORDS];
    for ((p, psi), t) in [B4_P1, B4_P2]
        .into_iter()
        .zip(roots)
        .zip(table.chunks_mut(TWIDDLE_WORDS / 2))
    {
        let mut powers = [1; 512];
        for i in 1..512 {
            powers[i] = (powers[i - 1] as u64 * psi as u64 % p as u64) as u32;
        }
        assert_eq!(powers[256], p - 1);
        // One warp-wide row per register. Lanes 0..15 enumerate low
        // nibbles and lanes 16..31 enumerate high nibbles. Both reads
        // are register shuffles, independent of the data in memory.
        for lane in 0..32usize {
            for j in 0..8 {
                let mut sum = 0u64;
                for i in 0..4 {
                    if lane & (1 << i) != 0 {
                        let bit = (lane / 16) * 4 + i;
                        sum += powers[(32 * (2 * j + 1) * bit) % 512] as u64;
                    }
                }
                t[32 * j + lane] = (sum % p as u64) as u32;
            }
            let rev = (lane as u8).reverse_bits() as usize >> 3;
            for stage in 0..5 {
                let half = 8 << stage;
                for j in 0..4 {
                    let slot = (4 * rev + j) % half;
                    let a = powers[(128 / half) * (2 * slot + 1)];
                    let off = 32 * (8 + stage * 8 + 2 * j) + lane;
                    [t[off], t[off + 32]] = shoup(a, p);
                }
            }
        }
    }
    table
}

/// Direct word-oriented input for compact Stage 1 measurements.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum CompactHash {
    Sha256,
    Blake3,
    Simon128,
    Keccak,
}
impl CompactHash {
    pub fn input_words(self) -> usize {
        match self {
            Self::Sha256 | Self::Blake3 => 24,
            Self::Simon128 => 4,
            Self::Keccak => 50,
        }
    }
    pub fn dimensions(self) -> (usize, usize) {
        match self {
            Self::Sha256 => (20272, 48 * 65 + 64 * 162 + 8),
            Self::Blake3 => (15472, 112 * 66 + 256),
            Self::Simon128 => (128 + 68 * 128, 68 * 128),
            Self::Keccak => (1600 + 24 * 1600, 24 * 1600),
        }
    }
}

/// Packed row boundaries need not be word or ring aligned. Each descriptor
/// spans at most 32 consecutive rings so a SIMD group can keep one key
/// per lane. Overlapping or invalid metadata simply uses dense B4.
#[derive(Default)]
pub struct OneHotPlan {
    pub chunks: Vec<[u32; 2]>,
    pub mask: Vec<u32>,
    pub powers: Vec<u32>,
}
impl OneHotPlan {
    /// The packed width must fit the public B4 layout.
    pub fn new(spec: &crate::TableSpec, pack: usize) -> Self {
        let stride = (pack * spec.num_wires as usize).div_ceil(256) * 8;
        assert!((1..=64).contains(&pack) && stride <= 16384);
        if spec.onehot_chunks.is_empty() {
            return Self::default();
        }
        let mut mask = vec![0u32; stride];
        let mut chunks = Vec::new();
        let width = spec.num_wires;
        for chunk in &spec.onehot_chunks {
            let Some(len) = 1u32.checked_shl(chunk.log_width.into()) else {
                return Self::default();
            };
            if len > width || chunk.base_wire > width - len {
                return Self::default();
            }
            for row in 0..pack as u32 {
                let base = row * width + chunk.base_wire;
                let mut start = base;
                while start < base + len {
                    let size = (base + len - start).min(8192 - (start % 256));
                    chunks.push([start, size]);
                    for bit in start..start + size {
                        let w = &mut mask[bit as usize / 32];
                        let b = 1 << (bit % 32);
                        if *w & b != 0 {
                            return Self::default();
                        }
                        *w |= b;
                    }
                    start += size;
                }
            }
        }
        let mut powers = vec![0; 2048];
        for (prime, p) in PRIMES.into_iter().enumerate() {
            let mut x = 1u64;
            for i in 0..512 {
                let off = 4 * i + 2 * prime;
                powers[off..off + 2].copy_from_slice(&shoup(x as u32, p));
                x = x * u64::from(ROOTS[prime]) % u64::from(p);
            }
        }
        Self {
            chunks,
            mask,
            powers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn key_tile_boundaries() {
        assert!(key(0).is_empty());
        assert!(key_tiles(7, 3).flatten().collect::<Vec<_>>() == key(7));
    }
    #[test]
    fn odd_root_order() {
        let mut a = B4Ring::default();
        a.p1[1] = 1;
        a.p2[1] = 1;
        let original = a;
        transform(&mut a, false);
        for (i, f) in [&a.p1, &a.p2].into_iter().enumerate() {
            let p = PRIMES[i] as u64;
            let mut w = ROOTS[i] as u64;
            let step = w * w % p;
            for &y in f {
                assert_eq!(y as u64, w);
                w = w * step % p;
            }
        }
        transform(&mut a, true);
        assert_eq!(a, original);
        let mut k = key(2);
        let b = BlockKey::new(2);
        assert_eq!(b.rings(), 2);
        assert_eq!(k, b.native);
        for (i, x) in k.iter_mut().enumerate() {
            transform(x, true);
            assert_eq!(x.p1, b.poly(i / R, i % R, 0));
            assert_eq!(x.p2, b.poly(i / R, i % R, 1));
            #[cfg(feature = "std")]
            {
                let mut swapped = b.cross[i];
                transform(&mut swapped, true);
                assert_eq!(swapped.p1, x.p2.map(|v| v % B4_P1));
                assert_eq!(swapped.p2, x.p1);
            }
        }
    }
}

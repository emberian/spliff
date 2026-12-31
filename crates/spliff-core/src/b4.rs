//! Public B4 key and the coefficient-domain lift shared by all engines.
use crate::field::{B4Ring, B4_N as N, B4_P1, B4_P2, B4_RANK as R};
use alloc::{vec, vec::Vec};

pub const PRIMES: [u32; 2] = [B4_P1, B4_P2];
pub const ROOTS: [u32; 2] = [949217896, 665670555];
pub const IMAGE: usize = image_words(R);

/// `u32` word count per B4 column image at Module-SIS `rank` (`<= B4_RANK`).
#[inline(always)]
pub const fn image_words(rank: usize) -> usize {
    assert!(rank <= R);
    2 * rank * N
}

/// A reduced multiplier and its Shoup quotient floor(w * 2^32 / p).
#[inline]
pub const fn shoup(w: u32, p: u32) -> [u32; 2] {
    assert!(w < p);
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
    let mut pos = bytes.len() / 4;
    // Even nth() and skip() must advance the rejection stream through
    // skipped tiles. A stateful map over tile indices can skip that work.
    let mut remaining = rings;
    core::iter::from_fn(move || {
        let n = remaining.min(tile);
        if n == 0 {
            return None;
        }
        remaining -= n;
        let mut key = vec![B4Ring::default(); n.checked_mul(R).expect("B4 tile size")];
        for ring in &mut key {
            for (p, values) in PRIMES.into_iter().zip([&mut ring.p1, &mut ring.p2]) {
                for v in values {
                    loop {
                        if pos == bytes.len() / 4 {
                            reader.fill(&mut bytes);
                            pos = 0;
                        }
                        let x = u32::from_le_bytes(bytes.as_chunks::<4>().0[pos]) & 0x7fff_ffff;
                        pos += 1;
                        if x < p {
                            *v = x;
                            break;
                        }
                    }
                }
            }
        }
        Some(key)
    })
}

type Powers = [[[u32; 2]; N]; 2];

const fn powers(inverse: bool) -> Powers {
    let mut out = [[[0; 2]; N]; 2];
    let mut i = 0;
    while i < 2 {
        let p = PRIMES[i] as u64;
        let mut j = 1;
        let mut w = 1;
        while j < N {
            w = w * (ROOTS[i] as u64) % p;
            let (e, v) = if inverse { (N - j, p - w) } else { (j, w) };
            out[i][(e as u8).reverse_bits() as usize] = shoup(v as u32, PRIMES[i]);
            j += 1;
        }
        i += 1;
    }
    out
}

static FORWARD: Powers = powers(false);
static INVERSE: Powers = powers(true);

#[inline(always)]
fn reduce<const P: u32>(x: u32) -> u32 {
    x.wrapping_sub(P & ((x >= P) as u32).wrapping_neg())
}

#[inline(always)]
fn mul_root<const P: u32>(x: u32, [w, quotient]: [u32; 2]) -> u32 {
    // Shoup's estimate is at most one low. The residual is below
    // 2P < 2^32, so only the quotient estimate needs a wide product.
    let q = ((u64::from(x) * u64::from(quotient)) >> 32) as u32;
    reduce::<P>(x.wrapping_mul(w).wrapping_sub(q.wrapping_mul(P)))
}

fn bit_reverse(a: &mut [u32; N]) {
    // Sixteen eight-bit palindromes stay in place. Each other index
    // appears in exactly one pair.
    const SWAPS: [(u8, u8); (N - 16) / 2] = {
        let mut pairs = [(0, 0); (N - 16) / 2];
        let (mut i, mut n) = (0, 0);
        while i < N {
            let j = (i as u8).reverse_bits();
            if (i as u8) < j {
                pairs[n] = (i as u8, j);
                n += 1;
            }
            i += 1;
        }
        assert!(n == pairs.len());
        pairs
    };
    for &(i, j) in &SWAPS {
        a.swap(usize::from(i), usize::from(j));
    }
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    target_arch = "x86_64"
))]
mod simd;

// Number stages by forward order. The inverse visits the same groups
// in reverse, with the Shoup multiplication after the subtraction.
#[inline(always)]
fn stages<const INV: bool>(
    a: &mut [u32; N],
    roots: &[[u32; 2]; N],
    steps: core::ops::Range<usize>,
    mut group: impl FnMut(&mut [u32], &mut [u32], [u32; 2]),
) {
    for i in 0..steps.len() {
        let step = if INV {
            steps.end - 1 - i
        } else {
            steps.start + i
        };
        let n = 1 << step;
        let half = 128 >> step;
        for (pair, &w) in a.chunks_exact_mut(2 * half).zip(&roots[n..2 * n]) {
            let (lo, hi) = pair.split_at_mut(half);
            group(lo, hi, w);
        }
    }
}

#[inline]
fn scalar<const P: u32, const INV: bool>(
    a: &mut [u32; N],
    roots: &[[u32; 2]; N],
    steps: core::ops::Range<usize>,
) {
    stages::<INV>(a, roots, steps, |lo, hi, w| {
        for (x, y) in lo.iter_mut().zip(hi) {
            let b = if INV { *y } else { mul_root::<P>(*y, w) };
            // Shoup accepts the entire u32 range, including this lazy difference.
            let diff = *x + P - b;
            *x = reduce::<P>(*x + b);
            *y = if INV {
                mul_root::<P>(diff, w)
            } else {
                reduce::<P>(diff)
            };
        }
    });
}

#[inline]
fn wide<const P: u32, const INV: bool>(a: &mut [u32; N], roots: &[[u32; 2]; N]) {
    #[cfg(target_arch = "x86_64")]
    if crate::field::avx2() {
        // SAFETY: the feature check includes OS support for AVX2.
        return unsafe { simd::wide::<P, INV>(a, roots) };
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    simd::wide::<P, INV>(a, roots);
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    scalar::<P, INV>(a, roots, 0..6);
}

fn ntt<const P: u32>(a: &mut [u32; N], prime: usize, inverse: bool) {
    if inverse {
        bit_reverse(a);
        scalar::<P, true>(a, &INVERSE[prime], 6..8);
        wide::<P, true>(a, &INVERSE[prime]);
        // P = 1 mod 256. Choose k so (v + kP)/256 is integral, then
        // split P = 1 + 256m to keep every operation in 32-bit lanes.
        const { assert!(N == 256 && P % 256 == 1 && P < 1 << 31) };
        for v in a {
            let k = v.wrapping_neg() & 255;
            *v = ((*v + 255) >> 8) + k * (P >> 8);
        }
    } else {
        wide::<P, false>(a, &FORWARD[prime]);
        scalar::<P, false>(a, &FORWARD[prime], 6..8);
        bit_reverse(a);
    }
}

pub fn transform(r: &mut B4Ring, inverse: bool) {
    ntt::<B4_P1>(&mut r.p1, 0, inverse);
    ntt::<B4_P2>(&mut r.p2, 1, inverse);
}

/// Transform up to one ring of signed coefficients, zero-padding a short tail.
pub fn spectrum(coefficients: impl Iterator<Item = i32>) -> B4Ring {
    // Every i32 magnitude is below twice either prime.
    fn residue<const P: u32>(v: i32) -> u32 {
        let mag = reduce::<P>(v.unsigned_abs());
        let sign = (v >> 31) as u32;
        (mag & !sign) | (reduce::<P>(P - mag) & sign)
    }
    let mut ring = B4Ring::default();
    for (i, v) in coefficients.take(N).enumerate() {
        ring.p1[i] = residue::<B4_P1>(v);
        ring.p2[i] = residue::<B4_P2>(v);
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
        let cross = {
            let swap = |mut r: B4Ring| {
                transform(&mut r, true);
                let mut swapped = B4Ring {
                    p1: r.p2.map(reduce::<B4_P1>),
                    p2: r.p1,
                };
                transform(&mut swapped, false);
                swapped
            };
            #[cfg(not(target_family = "wasm"))]
            if rings >= 16 {
                use rayon::prelude::*;
                // Indexed collection preserves the rejection stream's order.
                let cross = native.par_iter().copied().map(swap).collect();
                return Self { native, cross };
            }
            native.iter().copied().map(swap).collect()
        };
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
        let a = &self.native.as_chunks::<R>().0[col][rank];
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
        assert!((1..=64).contains(&pack) && spec.num_wires as usize <= 524288 / pack);
        let stride = (pack * spec.num_wires as usize).div_ceil(N) * 8;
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
                    let end = start + size;
                    let mut bit = start;
                    while bit < end {
                        let offset = bit % 32;
                        let n = (end - bit).min(32 - offset);
                        let w = &mut mask[bit as usize / 32];
                        let b = (u32::MAX >> (32 - n)) << offset;
                        if *w & b != 0 {
                            return Self::default();
                        }
                        *w |= b;
                        bit += n;
                    }
                    start = end;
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
    fn unaligned_onehot_masks_span_words_and_tiles() {
        let mut table = crate::TableSpec {
            name: Default::default(),
            num_wires: 8251,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![crate::OneHotChunkSpec {
                base_wire: 31,
                log_width: 13,
            }],
            constraints: Vec::new(),
            forward_schedule: Vec::new(),
        };
        let plan = OneHotPlan::new(&table, 3);
        let mut expected = vec![0u32; (3usize * 8251).div_ceil(256) * 8];
        for base in [31usize, 31 + 8251, 31 + 2 * 8251] {
            for i in base..base + 8192 {
                expected[i / 32] |= 1 << (i % 32);
            }
        }
        assert_eq!(plan.mask, expected);
        assert_eq!(plan.chunks.len(), 6);
        table.onehot_chunks.push(crate::OneHotChunkSpec {
            base_wire: 30,
            log_width: 1,
        });
        assert!(OneHotPlan::new(&table, 3).chunks.is_empty());
    }

    #[test]
    fn key_tile_boundaries() {
        assert!(key(0).is_empty());
        assert!(key_tiles(7, 3).flatten().collect::<Vec<_>>() == key(7));
        assert_eq!(key_tiles(7, 3).nth(2).unwrap(), &key(7)[6 * R..]);
    }
    #[test]
    fn wide_stages_match_scalar() {
        fn check<const P: u32, const INV: bool>(mut a: [u32; N], roots: &[[u32; 2]; N]) {
            let mut expected = a;
            scalar::<P, INV>(&mut expected, roots, 0..6);
            wide::<P, INV>(&mut a, roots);
            assert_eq!(a, expected);
        }
        for mut r in key(1) {
            for (values, p) in [(&mut r.p1, B4_P1), (&mut r.p2, B4_P2)] {
                values[..4].copy_from_slice(&[0, 1, p - 2, p - 1]);
                values[128..132].copy_from_slice(&[p - 1, p - 2, 1, 0]);
            }
            check::<B4_P1, false>(r.p1, &FORWARD[0]);
            check::<B4_P1, true>(r.p1, &INVERSE[0]);
            check::<B4_P2, false>(r.p2, &FORWARD[1]);
            check::<B4_P2, true>(r.p2, &INVERSE[1]);
        }
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn parallel_cross_keeps_column_order() {
        let key = BlockKey::new(16);
        assert_eq!(key.cross.len(), 16 * R);
        for (mut native, mut cross) in key.native.into_iter().zip(key.cross) {
            transform(&mut native, true);
            transform(&mut cross, true);
            assert_eq!(cross.p1, native.p2.map(|v| v % B4_P1));
            assert_eq!(cross.p2, native.p1);
        }
    }

    #[test]
    fn signed_spectrum_roundtrip() {
        let v = [i32::MIN, -(B4_P2 as i32), -1, 0, 1, B4_P1 as i32, i32::MAX];
        let mut a = spectrum(v.into_iter().cycle());
        transform(&mut a, true);
        for (p, coeffs) in PRIMES.into_iter().zip([a.p1, a.p2]) {
            for (x, y) in v.into_iter().cycle().zip(coeffs) {
                assert_eq!(y, x.rem_euclid(p as i32) as u32);
            }
        }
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

//! Radix-2 negacyclic transforms. The SIMD dimension is the column,
//! so even the last stage has full vectors and needs no lane shuffles.
use super::Isa;
use spliff_core::{field::B4_RANK as R, B4Ring, PrivacyMode, B4_N as N};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub use spliff_core::b4::PRIMES as P;
use spliff_core::b4::{shoup, ROOTS as PSI};
pub const SLOTS: usize = R * N;
// The stage widths and both SIMD quotient bounds depend on these limits.
const _: () = assert!(N == 256 && P[0] < 1 << 31 && P[1] < 1 << 31);

fn rev(i: usize) -> usize {
    (i as u8).reverse_bits() as usize
}
/// Paired multiplier and floor(w * 2^32 / p). Shared verbatim with Metal.
pub struct Plan {
    pub twiddle: Vec<[u32; 2]>,
    pub key: Vec<[u32; 2]>,
    pub ranks: usize,
}

impl Plan {
    /// The input key is in natural odd-root order, [ring][rank].
    pub fn new(key: &[B4Ring]) -> Self {
        Self::for_rank(key, R)
    }

    /// Build a plan keeping only the first `ranks` (`1..=B4_RANK`) rows per key ring.
    pub fn for_rank(key: &[B4Ring], ranks: usize) -> Self {
        assert!(ranks >= 1 && ranks <= R && key.len() % R == 0);
        let rings = key.len() / R;
        let slots = ranks * N;
        let mut twiddle = vec![[0; 2]; 2 * N];
        let mut factors = vec![[0; 2]; rings * slots * 2];
        for (prime, p) in P.into_iter().enumerate() {
            let mut power = 1;
            for i in 0..N {
                twiddle[prime * N + rev(i)] = shoup(power, p);
                power = (power as u64 * PSI[prime] as u64 % p as u64) as u32;
            }
            assert_eq!(power, p - 1);
            for ring in 0..rings {
                for rank in 0..ranks {
                    let k = &key[ring * R + rank];
                    let a = if prime == 0 { &k.p1 } else { &k.p2 };
                    for f in 0..N {
                        factors[(ring * 2 + prime) * slots + rank * N + f] = shoup(a[rev(f)], p);
                    }
                }
            }
        }
        Self {
            twiddle,
            key: factors,
            ranks,
        }
    }
    #[cfg(test)]
    pub(super) fn commit(&self, isa: Isa, w: &[u32], stride: usize, active: &[u32]) -> Vec<B4Ring> {
        self.commit_with_privacy(isa, w, stride, active, PrivacyMode::default())
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(super) fn commit_with_privacy(
        &self,
        isa: Isa,
        w: &[u32],
        stride: usize,
        active: &[u32],
        privacy: PrivacyMode,
    ) -> Vec<B4Ring> {
        let mut out = Vec::new();
        self.commit_into(isa, w, stride, active, &mut out, privacy);
        out
    }

    pub(super) fn commit_into(
        &self,
        isa: Isa,
        w: &[u32],
        stride: usize,
        active: &[u32],
        out: &mut Vec<B4Ring>,
        privacy: PrivacyMode,
    ) {
        let slots = self.ranks * N;
        assert!(stride > 0 && stride.is_multiple_of(8) && w.len().is_multiple_of(stride));
        assert!(active
            .iter()
            .all(|&r| (r as usize) < stride / 8 && (r as usize) < self.key.len() / (2 * slots)));
        out.resize(w.len() / stride * self.ranks, B4Ring::default());
        match isa {
            Isa::Scalar => scalar(self, w, stride, active, out, privacy),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => unsafe { neon(self, w, stride, active, out, privacy) },
            #[cfg(target_arch = "x86_64")]
            Isa::Zen => unsafe { zen(self, w, stride, active, out, privacy) },
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { avx2(self, w, stride, active, out, privacy) },
            #[cfg(target_arch = "x86_64")]
            Isa::Alder => unsafe { alder(self, w, stride, active, out, privacy) },
        }
    }
}

// Apply a word unpacker to the eight packed words in a ring.
// The Zen path below instead transposes the whole ring at once.
macro_rules! by_word {
    ($lanes:literal, $mask:ty, $unpack:expr) => {
        |columns: [&[u32; 8]; $lanes], masks: &mut [$mask; N]| {
            let unpack = $unpack;
            for (j, dst) in masks.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                unpack(columns.map(|column| column[j]), dst);
            }
        }
    };
}

// A singleton X^b evaluates to ψ^((2f+1)b). Cache the spectra in
// butterfly order so a gathered lane feeds the same vector MAC as an NTT.
// Row N is the all-zero spectrum for missing lanes and padding.
fn monomials() -> &'static [Vec<[u32; N]>; 2] {
    static TABLE: std::sync::OnceLock<[Vec<[u32; N]>; 2]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|q| {
            let mut powers = [1; 2 * N];
            for i in 1..2 * N {
                powers[i] = (u64::from(powers[i - 1]) * u64::from(PSI[q]) % u64::from(P[q])) as u32;
            }
            let mut table = vec![[0; N]; N + 1];
            for (b, row) in table[..N].iter_mut().enumerate() {
                for (f, x) in row.iter_mut().enumerate() {
                    *x = powers[((2 * rev(f) + 1) * b) % (2 * N)];
                }
            }
            table
        })
    })
}

// Return early on dense input. This also handles partially covered rings
// and packed folds which carry no selector metadata.
#[inline]
fn singleton_lanes<const L: usize>(columns: [&[u32; 8]; L]) -> Option<[usize; L]> {
    let mut ids = [N; L];
    for (id, column) in ids.iter_mut().zip(columns) {
        for (j, &x) in column.iter().enumerate() {
            if x != 0 {
                if *id != N || !x.is_power_of_two() {
                    return None;
                }
                *id = j * 32 + x.trailing_zeros() as usize;
            }
        }
    }
    Some(ids)
}

macro_rules! transform {
    ($plan:ident,$w:ident,$stride:ident,$active:ident,$out:ident,$privacy:ident,
     $lanes:literal,$ty:ty,$empty:expr,$unpack:expr,$gather:expr,$select:expr,
     $store:expr,$splat:expr,$add:expr,$sub:expr,$mul:expr $(, $mac:expr)?) => {{
        let unpack = $unpack;
        let gather = $gather;
        let select = $select;
        let store = $store;
        let splat = $splat;
        let add = $add;
        let sub = $sub;
        let mul = $mul;
        #[allow(unused_variables)]
        let mac = |acc, x, t, p| add(acc, mul(x, t, p), p);
        $(let mac = $mac;)?
        let cols = $w.len() / $stride;
        let ranks = $plan.ranks;
        let slots = ranks * N;
        let zero = splat(0);
        // Keep the native alignment of each SIMD variant. The largest
        // accumulator is too large for small worker stacks.
        thread_local! {
            static ACC: std::cell::Cell<Vec<$ty>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let mut acc = ACC.take();
        acc.resize(2 * slots, zero);
        let mut masks = [$empty; N];
        let mut x: [$ty; N] = [zero; N];
        for first in (0..cols).step_by($lanes) {
            if first != 0 {
                acc.fill(zero);
            }
            let count = (cols - first).min($lanes);
            for &ring in $active {
                let r = ring as usize;
                // Check each ring slice once. Repeat the last live column
                // for a short batch, storing only the first 'count' lanes.
                let columns: [&[u32; 8]; $lanes] = std::array::from_fn(|l| {
                    let start = (first + l.min(count - 1)) * $stride + r * 8;
                    $w[start..].first_chunk().unwrap()
                });
                let ids = if $privacy == PrivacyMode::ZkStructuralZeroSkip {
                    if columns.iter().all(|c| **c == [0; 8]) {
                        continue;
                    }
                    singleton_lanes(columns)
                } else {
                    None
                };
                if ids.is_none() {
                    unpack(columns, &mut masks);
                }
                for (prime, modulus) in P.into_iter().enumerate() {
                    let p = splat(modulus);
                    if let Some(ids) = ids {
                        let table = &monomials()[prime];
                        let spectra = ids.map(|b| &table[b]);
                        for (f, dst) in x.iter_mut().enumerate() {
                            *dst = gather(spectra.map(|row| row[f]));
                        }
                    } else {
                        // Fuse stages 0 and 1. For the bit-reversed twiddles
                        // u=t[1], v=t[2], h=t[3], u²=-1, uv=h and -uh=v.
                        // Thus v(b+ud)=vb+hd and h(b-ud)=hb+vd. Every
                        // operand is a bit times a constant, even in stage 1.
                        let [u, v, h] = [1, 2, 3].map(|i| splat($plan.twiddle[prime * N + i][0]));
                        const Q: usize = N / 4;
                        for j in 0..Q {
                            let a = select(masks[j], splat(1));
                            let b = masks[j + Q];
                            let c = select(masks[j + 2 * Q], u);
                            let d = masks[j + 3 * Q];
                            let plus = add(a, c, p);
                            let minus = sub(a, c, p);
                            let even = add(select(b, v), select(d, h), p);
                            let odd = add(select(b, h), select(d, v), p);
                            x[j] = add(plus, even, p);
                            x[j + Q] = sub(plus, even, p);
                            x[j + 2 * Q] = add(minus, odd, p);
                            x[j + 3 * Q] = sub(minus, odd, p);
                        }
                        // Fixed butterfly widths let LLVM unroll short
                        // stages and prove both indices in range.
                        let tw = &$plan.twiddle[prime * N..][..N];
                        macro_rules! stage {
                            ($half:literal) => {{
                                const M: usize = N / (2 * $half);
                                let blocks = x.as_chunks_mut::<{ 2 * $half }>().0;
                                for (block, &t) in blocks.iter_mut().zip(&tw[M..2 * M]) {
                                    for j in 0..$half {
                                        let a = block[j];
                                        let b = mul(block[j + $half], t, p);
                                        block[j] = add(a, b, p);
                                        block[j + $half] = sub(a, b, p);
                                    }
                                }
                            }};
                        }
                        stage!(32);
                        stage!(16);
                        stage!(8);
                        stage!(4);
                        stage!(2);
                        stage!(1);
                    }
                    let base = (r * 2 + prime) * slots;
                    let key = &$plan.key[base..base + slots];
                    let sums = &mut acc[prime * slots..(prime + 1) * slots];
                    for (dst, factors) in sums.chunks_exact_mut(N).zip(key.chunks_exact(N)) {
                        for f in 0..N {
                            dst[f] = mac(dst[f], x[f], factors[f], p);
                        }
                    }
                }
            }
            for rank in 0..ranks {
                for f in 0..N {
                    let a = store(acc[rank * N + f], P[0]);
                    let b = store(acc[slots + rank * N + f], P[1]);
                    for l in 0..count {
                        let dst = &mut $out[(first + l) * ranks + rank];
                        dst.p1[rev(f)] = a[l];
                        dst.p2[rev(f)] = b[l];
                    }
                }
            }
        }
        if $privacy == PrivacyMode::ZkConstantTime {
            crate::wipe(&mut acc);
        } else {
            // resize must initialize the next batch even on a reused worker.
            acc.clear();
        }
        ACC.set(acc);
    }};
}

fn scalar(
    plan: &Plan,
    w: &[u32],
    stride: usize,
    active: &[u32],
    out: &mut [B4Ring],
    privacy: PrivacyMode,
) {
    transform!(
        plan,
        w,
        stride,
        active,
        out,
        privacy,
        1,
        u32,
        0u32,
        by_word!(1, u32, |[word]: [u32; 1], dst: &mut [u32; 32]| {
            for (i, mask) in dst.iter_mut().enumerate() {
                *mask = 0u32.wrapping_sub((word >> i) & 1);
            }
        }),
        |[x]: [u32; 1]| x,
        |mask, t| mask & t,
        |a, _| [a],
        |x| x,
        |a: u32, b: u32, p: u32| (a + b).min((a + b).wrapping_sub(p)),
        |a: u32, b: u32, p: u32| a.wrapping_sub(b).min(a + p - b),
        |a: u32, t: [u32; 2], p: u32| {
            // Use the same Shoup quotient as the vector kernels. For
            // a < p the estimate is low by at most one and 2p < 2^32.
            let q = ((u64::from(a) * u64::from(t[1])) >> 32) as u32;
            let r = a.wrapping_mul(t[0]).wrapping_sub(q.wrapping_mul(p));
            r.min(r.wrapping_sub(p))
        }
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(
    plan: &Plan,
    w: &[u32],
    stride: usize,
    active: &[u32],
    out: &mut [B4Ring],
    privacy: PrivacyMode,
) {
    let red = |a, p| vminq_u32(a, vsubq_u32(a, p));
    transform!(
        plan,
        w,
        stride,
        active,
        out,
        privacy,
        4,
        uint32x4_t,
        vdupq_n_u32(0),
        by_word!(
            4,
            uint32x4_t,
            |words: [u32; 4], dst: &mut [uint32x4_t; 32]| {
                let x = vld1q_u32(words.as_ptr());
                let mut bit = vdupq_n_u32(1);
                for mask in dst {
                    *mask = vtstq_u32(x, bit);
                    bit = vshlq_n_u32::<1>(bit);
                }
            }
        ),
        |x| std::mem::transmute::<[u32; 4], uint32x4_t>(x),
        |mask, t| vandq_u32(mask, t),
        |a, _| std::mem::transmute::<uint32x4_t, [u32; 4]>(a),
        |x| vdupq_n_u32(x),
        |a, b, p| red(vaddq_u32(a, b), p),
        |a, b, p| red(vsubq_u32(vaddq_u32(a, p), b), p),
        |a, t: [u32; 2], p| {
            // t[1] >> 1 is floor(w * 2^31 / p). SQDMULH returns
            // floor(a * (t[1] >> 1) / 2^31) without saturation. Since
            // a < p < 2^31 the estimate is low by at most one.
            let q = vqdmulhq_n_s32(vreinterpretq_s32_u32(a), (t[1] >> 1) as i32);
            let r = vmlsq_u32(vmulq_n_u32(a, t[0]), vreinterpretq_u32_s32(q), p);
            red(r, p)
        }
    );
}

#[cfg(target_arch = "x86_64")]
macro_rules! transform_256 {
    ($plan:ident, $w:ident, $stride:ident, $active:ident, $out:ident, $privacy:ident, $unpack:expr) => {{
        let red = |a, p| _mm256_min_epu32(a, _mm256_sub_epi32(a, p));
        transform!(
            $plan,
            $w,
            $stride,
            $active,
            $out,
            $privacy,
            8,
            __m256i,
            _mm256_setzero_si256(),
            by_word!(8, __m256i, $unpack),
            |x| std::mem::transmute::<[u32; 8], __m256i>(x),
            |mask, t| _mm256_and_si256(mask, t),
            |a, _| std::mem::transmute::<__m256i, [u32; 8]>(a),
            |x: u32| _mm256_set1_epi32(x as i32),
            |a, b, p| red(_mm256_add_epi32(a, b), p),
            |a, b, p| red(_mm256_sub_epi32(_mm256_add_epi32(a, p), b), p),
            |a, t: [u32; 2], p| {
                let z = _mm256_set1_epi32(t[1] as i32);
                let lo = _mm256_srli_epi64::<32>(_mm256_mul_epu32(a, z));
                let hi = _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), z);
                let q = _mm256_blend_epi32::<0xaa>(lo, hi);
                let u = _mm256_mullo_epi32(a, _mm256_set1_epi32(t[0] as i32));
                red(_mm256_sub_epi32(u, _mm256_mullo_epi32(q, p)), p)
            }
        );
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(
    plan: &Plan,
    w: &[u32],
    stride: usize,
    active: &[u32],
    out: &mut [B4Ring],
    privacy: PrivacyMode,
) {
    transform_256!(
        plan,
        w,
        stride,
        active,
        out,
        privacy,
        |words: [u32; 8], dst: &mut [__m256i; 32]| {
            let mut x = _mm256_loadu_si256(words.as_ptr().cast());
            for mask in dst.iter_mut().rev() {
                *mask = _mm256_srai_epi32::<31>(x);
                x = _mm256_add_epi32(x, x);
            }
        }
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
unsafe fn alder(
    plan: &Plan,
    w: &[u32],
    stride: usize,
    active: &[u32],
    out: &mut [B4Ring],
    privacy: PrivacyMode,
) {
    // Eight identical matrix rows broadcast one bit to all bits in a
    // byte. Each shuffle then expands one of the four masks per lane.
    let indices =
        _mm256_broadcastsi128_si256(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0c0c0c0c));
    transform_256!(
        plan,
        w,
        stride,
        active,
        out,
        privacy,
        |words: [u32; 8], dst: &mut [__m256i; 32]| {
            let x = _mm256_loadu_si256(words.as_ptr().cast());
            let mut bit = _mm256_set1_epi8(1);
            for i in 0..8 {
                let bytes = _mm256_gf2p8affine_epi64_epi8::<0>(x, bit);
                for j in 0..4 {
                    let idx = _mm256_add_epi8(indices, _mm256_set1_epi8(j as i8));
                    dst[8 * j + i] = _mm256_shuffle_epi8(bytes, idx);
                }
                bit = _mm256_add_epi8(bit, bit);
            }
        }
    );
}

// Process a complete ring with eight contiguous loads. Interleave the
// columns in reverse order: GFNI uses the most significant byte of
// each matrix for output bit zero. The unit vectors then transpose
// each group of eight bytes into eight AVX-512 lane masks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
#[inline(never)]
unsafe fn zen_masks(columns: [&[u32; 8]; 8], dst: &mut [__mmask8; N]) {
    let x = columns.map(|c| _mm256_loadu_si256(c.as_ptr().cast()));
    let basis = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    // Unpacks operate on independent 128-bit halves. The same shuffle
    // therefore produces masks for bytes j and j+16 of every column.
    for (i, pair) in [
        [0, 1, 2, 3].map(|j| _mm256_unpacklo_epi8(x[7 - 2 * j], x[6 - 2 * j])),
        [0, 1, 2, 3].map(|j| _mm256_unpackhi_epi8(x[7 - 2 * j], x[6 - 2 * j])),
    ]
    .into_iter()
    .enumerate()
    {
        for (j, [lo, hi]) in [
            [0, 2].map(|k| _mm256_unpacklo_epi16(pair[k], pair[k + 1])),
            [0, 2].map(|k| _mm256_unpackhi_epi16(pair[k], pair[k + 1])),
        ]
        .into_iter()
        .enumerate()
        {
            for (k, matrix) in [_mm256_unpacklo_epi32(lo, hi), _mm256_unpackhi_epi32(lo, hi)]
                .into_iter()
                .enumerate()
            {
                let masks = _mm256_gf2p8affine_epi64_epi8::<0>(basis, matrix);
                let offset = 16 * (4 * i + 2 * j + k);
                let dst = dst.as_mut_ptr().add(offset);
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(masks));
                _mm_storeu_si128(dst.add(N / 2).cast(), _mm256_extracti128_si256::<1>(masks));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512ifma,gfni")]
unsafe fn zen(
    plan: &Plan,
    w: &[u32],
    stride: usize,
    active: &[u32],
    out: &mut [B4Ring],
    privacy: PrivacyMode,
) {
    assert!(active.len() <= crate::panel::MAX_WIDTH / N);
    let zero = _mm512_setzero_si512();
    let red = |a, p| _mm512_min_epu64(a, _mm512_sub_epi64(a, p));
    // high52(a * (shoup32 << 20)) = high32(a * shoup32).
    // Accumulate the two low products modulo 2^52. The true residue sum
    // for at most 2048 active rings is < 2048*2p < 2^43. Thus discarding
    // high bits once at the output recovers it exactly, even after u64 wrap.
    let mac = |acc, a, t: [u32; 2], p| {
        let q = _mm512_madd52hi_epu64(zero, a, _mm512_set1_epi64((t[1] as i64) << 20));
        let u = _mm512_madd52lo_epu64(acc, a, _mm512_set1_epi64(t[0] as i64));
        _mm512_madd52lo_epu64(u, q, _mm512_sub_epi64(zero, p))
    };
    transform!(
        plan,
        w,
        stride,
        active,
        out,
        privacy,
        8,
        __m512i,
        0u8,
        zen_masks,
        |x| _mm512_cvtepu32_epi64(std::mem::transmute::<[u32; 8], __m256i>(x)),
        |mask, t| _mm512_maskz_mov_epi64(mask, t),
        |a, modulus: u32| {
            // For x < 2^52, multiplying by floor(2^52 / p) gives a
            // quotient at most one low. The product q*p fits in 52 bits.
            let x = _mm512_and_si512(a, _mm512_set1_epi64((1 << 52) - 1));
            let p = _mm512_set1_epi64(i64::from(modulus));
            let reciprocal = _mm512_set1_epi64((1i64 << 52) / i64::from(modulus));
            let q = _mm512_madd52hi_epu64(zero, x, reciprocal);
            let r = _mm512_sub_epi64(x, _mm512_madd52lo_epu64(zero, q, p));
            std::mem::transmute::<__m256i, [u32; 8]>(_mm512_cvtepi64_epi32(red(r, p)))
        },
        |x: u32| _mm512_set1_epi64(x as i64),
        // Keep the transform in [0, 2p). This is still below 2^32,
        // so the Shoup estimate is at most one low even in the final MAC.
        |a, b, p| red(_mm512_add_epi64(a, b), _mm512_add_epi64(p, p)),
        |a, b, p| {
            let twice = _mm512_add_epi64(p, p);
            red(_mm512_sub_epi64(_mm512_add_epi64(a, twice), b), twice)
        },
        |a, t: [u32; 2], p| {
            let q = _mm512_srli_epi64::<32>(_mm512_mul_epu32(a, _mm512_set1_epi32(t[1] as i32)));
            let u = _mm512_mul_epu32(a, _mm512_set1_epi32(t[0] as i32));
            _mm512_sub_epi64(u, _mm512_mul_epu32(q, p))
        },
        mac
    );
}

// Count over the original selector interval, before any device splits it
// into shorter descriptors. Padding may have weight zero.
pub(super) fn selector_weight<const BITS: usize>(
    start: usize,
    len: usize,
    word: impl Fn(usize) -> u64,
) -> usize {
    selector::<BITS>(start, len, word).0
}

// In the weight-only path the unused position calculation drops out.
#[inline]
fn selector<const BITS: usize>(
    start: usize,
    len: usize,
    word: impl Fn(usize) -> u64,
) -> (usize, usize) {
    let end = start + len;
    let mut count = 0;
    let mut bit = 0;
    for i in start / BITS..end.div_ceil(BITS) {
        let lo = start.saturating_sub(i * BITS);
        let hi = (end - i * BITS).min(BITS);
        let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
        let x = word(i) & mask;
        count += x.count_ones() as usize;
        let present = 0usize.wrapping_sub(usize::from(x != 0));
        bit |= (i * BITS + x.trailing_zeros() as usize) & present;
    }
    (count, bit)
}

/// Check complete selectors in packed columns before binding a panel.
/// With a live row count, require one bit per live row and zero in padding.
/// Without one, a column may be padding and at most one bit may be set.
pub fn check_selectors(
    spec: &spliff_core::TableSpec,
    w: &[u32],
    stride: usize,
    pack: usize,
    live_rows: Option<usize>,
) {
    visit_selectors(spec, w, stride, pack, live_rows, |_, _| {});
}

pub(super) fn visit_selectors(
    spec: &spliff_core::TableSpec,
    w: &[u32],
    stride: usize,
    pack: usize,
    live_rows: Option<usize>,
    mut visit: impl FnMut(usize, usize),
) {
    if spec.onehot_chunks.is_empty() {
        return;
    }
    let width = spec.num_wires as usize;
    assert!(pack > 0 && stride > 0 && w.len().is_multiple_of(stride));
    assert!(width.checked_mul(pack).is_some_and(|n| n.div_ceil(32) <= stride));
    if let Some(rows) = live_rows {
        assert!(rows.div_ceil(pack) <= w.len() / stride);
    }
    for chunk in &spec.onehot_chunks {
        let base = chunk.base_wire as usize;
        let len = 1usize
            .checked_shl(chunk.log_width.into())
            .expect("selector width");
        assert!(base < width && len <= width - base, "selector outside row");
        let mut valid = true;
        for (col, line) in w.chunks_exact(stride).enumerate() {
            for row in 0..pack {
                let (n, bit) = selector::<32>(row * width + base, len, |i| u64::from(line[i]));
                if live_rows.is_some_and(|rows| col * pack + row < rows) {
                    visit(col, bit);
                }
                valid &= match live_rows {
                    Some(rows) => n == usize::from(col * pack + row < rows),
                    None => n <= 1,
                };
            }
        }
        assert!(valid, "invalid one-hot selector");
    }
}

#[inline]
pub(super) fn sign_at(pos: &[u32], neg: &[u32], bit: usize) -> i32 {
    let (word, shift) = (bit / 32, bit % 32);
    ((pos[word] >> shift) & 1) as i32 - ((neg[word] >> shift) & 1) as i32
}

/// Decode dense words and ring-local indices for sparse projection.
/// Each plan segment may have at most one selected bit per column.
#[derive(Default)]
pub struct Selectors {
    pub dense: Vec<u32>,
    pub indices: Vec<(usize, Vec<u16>)>,
}

impl Selectors {
    pub fn new(w: &[u32], hot: &spliff_core::b4::OneHotPlan) -> Option<Self> {
        if hot.chunks.is_empty() {
            return None;
        }
        let stride = hot.mask.len();
        assert!(stride > 0 && w.len().is_multiple_of(stride));
        let mut dense = w.to_vec();
        for line in dense.chunks_exact_mut(stride) {
            for (x, m) in line.iter_mut().zip(&hot.mask) {
                *x &= !m;
            }
        }
        let mut indices = Vec::with_capacity(hot.chunks.len());
        let mut counts = zeroize::Zeroizing::new(vec![0u32; w.len() / stride]);
        for &[start, len] in &hot.chunks {
            let end = start.checked_add(len).expect("selector range") as usize;
            assert!(end.div_ceil(32) <= stride);
            let mut first = start as usize;
            counts.fill(0);
            while first < end {
                let ring = first / 256;
                let last = end.min(256 * (ring + 1));
                let mut pos = vec![0u16; counts.len()];
                for (c, line) in w.chunks_exact(stride).enumerate() {
                    let (n, bit) = selector::<32>(first, last - first, |j| u64::from(line[j]));
                    counts[c] += n as u32;
                    pos[c] = if n == 0 { N as u16 } else { (bit % N) as u16 };
                }
                indices.push((ring, pos));
                first = last;
            }
            assert!(counts.iter().fold(0, |acc, &n| acc | n) <= 1, "multi-hot selector");
        }
        Some(Self { dense, indices })
    }

    /// Structural-skip projection. Each live index selects one word per sign
    /// plane. The addresses depend on the witness.
    pub fn project(&self, masks: &[u32], hot: &spliff_core::b4::OneHotPlan) -> Vec<i32> {
        let stride = hot.mask.len();
        assert!(stride > 0 && masks.len().is_multiple_of(2 * stride));
        assert!(self.dense.len().is_multiple_of(stride));
        let cols = self.dense.len() / stride;
        if cols == 0 {
            return Vec::new();
        }
        let mut selected = Vec::new();
        for (r, ids) in &self.indices {
            assert_eq!(ids.len(), cols);
            for (col, &b) in ids.iter().enumerate() {
                if b < N as u16 {
                    selected.push((col, r * N + usize::from(b)));
                }
            }
        }
        let mut y = Vec::new();
        let plan = crate::panel::CompactProjection::from_mask(stride, &hot.mask, |_| true);
        plan.project(
            Isa::detect(),
            masks,
            &self.dense,
            &selected,
            &mut Vec::new(),
            &mut y,
        );
        y
    }
}

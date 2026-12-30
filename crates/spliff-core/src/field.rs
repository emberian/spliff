//! Algebraic rings for the two-stage zero-carry engine:
//! 1. Stage-1 bulk `{0,1}` commitment ring `B4`: `X^256 + 1` full-splitting (degree-1 slots)
//!    over `p1, p2 ≡ 1 (mod 512)` (`6` `u32` NTT MACs per witness bit).
//! 2. Stage-2 `B=1` succinct closure & link field `PM60`: `P60 = 2^60 - 399`,
//!    `R_60 = Z_{P60}[X]/(X^64 + 1) ≅ (F_{P60}[X]/(X^8 - ζ_16^{2s+1}))^8` (`Slot8 = F_{P60^8}`).
//!    - Characteristic `1.15e18` (`0` wrap on `|(A_blk Z)_j| <= 2^58 < P60/2` -> `0` carry bridge!).
//!    - Deterministic Lyubashevsky-Seiler unit invertibility for all nonzero `||f||_∞ <= 63` (`m_leaf = 1`).
//!    - `240`-bit `E4` subfield for `Shout` / `Twist` / `Hotwire` sumchecks.

use core::num::Wrapping as W;

/// Single outer prime `P60 = 2^60 - 399 = 1,152,921,504,606,846,577`.
pub const P60: u64 = (1u64 << 60) - 399;
/// Primitive 16th root of unity mod `P60` (`ZETA16^8 ≡ -1 mod P60`).
pub const ZETA16: u64 = 155_081_206_635_847_819;
/// Cyclotomic degree `d = 64` for `R_60 = Z_{P60}[X]/(X^64 + 1)`.
pub const PM60_D: usize = 64;
/// Number of irreducible degree-8 `Slot8` factors (`64 / 8 = 8`).
pub const PM60_SLOTS: usize = 8;
/// Height of the shared PM60 key. Each profile uses a prefix of the rows.
pub const PM60_RANK: usize = 26;

/// Stage-1 full-splitting 31-bit NTT prime 1: `2^31 - 2^27 + 1 = 2,013,265,921` (`512 | p1 - 1`).
pub const B4_P1: u32 = 2_013_265_921;
/// Stage-1 full-splitting 31-bit NTT prime 2: `2^31 - 2^24 + 1 = 2,130,706,433` (`512 | p2 - 1`).
pub const B4_P2: u32 = 2_130_706_433;
/// Stage-1 ring degree `256` (`256` bits = `32 B` per ring).
pub const B4_N: usize = 256;
/// Every Stage-1 image contains six rows (1,536 coordinates per prime).
pub const B4_RANK: usize = 6;

/// All arities use the same key and image layout on every backend.
#[inline(always)]
pub const fn b4_rank_for_k(_k: usize) -> usize {
    B4_RANK
}

/// Element of `R_60 = Z_{P60}[X]/(X^64 + 1)` (either coefficient or `Slot8` domain).
pub type Ring60 = [u64; PM60_D];

/// Element of `F_{P60^8} = F_{P60}[X]/(X^8 - ZETA16)` (canonical extension field for sumchecks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C, align(64))]
pub struct Slot8(pub [u64; 8]);

/// Degree-4 irreducible subfield `E4 = F_{P60}[T]/(T^4 - ZETA16) ⊂ Slot8` (`240`-bit field,
/// four canonical limbs, half the wire size of `Slot8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C, align(32))]
pub struct E4(pub [u64; 4]);

impl zeroize::DefaultIsZeroes for E4 {}

/// Stage-1 ring element over `Z_{p1}[X]/(X^256+1) × Z_{p2}[X]/(X^256+1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct B4Ring {
    pub p1: [u32; B4_N],
    pub p2: [u32; B4_N],
}

impl zeroize::DefaultIsZeroes for B4Ring {}

impl Default for B4Ring {
    fn default() -> Self {
        Self {
            p1: [0; B4_N],
            p2: [0; B4_N],
        }
    }
}

/// Reduce a value below 2P60 with a single conditional subtraction.
#[inline(always)]
pub const fn canon60(x: u64) -> u64 {
    x.wrapping_sub(P60 & ((x >= P60) as u64).wrapping_neg())
}

#[inline(always)]
pub const fn add60(a: u64, b: u64) -> u64 {
    canon60(a + b)
}

#[inline(always)]
pub const fn sub60(a: u64, b: u64) -> u64 {
    let (diff, borrow) = a.overflowing_sub(b);
    diff.wrapping_add(P60 & (borrow as u64).wrapping_neg())
}

// Take four i32s across the call boundary. With two i64 parameters
// LLVM recognizes a high multiply and lowers it back to __multi3.
#[cfg(any(test, target_arch = "wasm32"))]
#[inline(never)]
const fn high64(al: u32, ah: u32, bl: u32, bh: u32) -> u64 {
    let (al, ah, bl, bh) = (al as u64, ah as u64, bl as u64, bh as u64);
    // Each partial cross product plus a 32-bit carry fits in u64.
    let m = ah * bl + ((al * bl) >> 32);
    let t = al * bh + (m as u32 as u64);
    ah * bh + (m >> 32) + (t >> 32)
}

/// Exact 64-by-64 widening multiply, including on Wasm.
#[inline(always)]
pub const fn wide_mul(a: u64, b: u64) -> u128 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        (a as u128) * (b as u128)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let hi = high64(a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32);
        ((hi as u128) << 64) | (a.wrapping_mul(b) as u128)
    }
}

// The multiplier fits in 13 bits. Two 32-bit limbs avoid another
// high64 call when reducing a product on Wasm.
#[cfg(any(test, target_arch = "wasm32"))]
#[inline(always)]
const fn fold_wasm(x: u128) -> u128 {
    let hi = (x >> 64) as u64;
    let a = hi as u32 as u64 * (16 * 399);
    let b = (hi >> 32) * (16 * 399);
    x as u64 as u128 + a as u128 + ((b as u128) << 32)
}

/// Reduction of a full-width `u128` modulo `P60 = 2^60 - 399`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
pub const fn red128_p60(x: u128) -> u64 {
    const MASK: u64 = (1 << 60) - 1;
    #[cfg(not(target_arch = "wasm32"))]
    let y = x as u64 as u128 + wide_mul((x >> 64) as u64, 16 * 399);
    #[cfg(target_arch = "wasm32")]
    let y = fold_wasm(x);
    // y < 2^77. A second fold gives < 2^60 + 399 * 2^17 < 2P.
    canon60((y as u64 & MASK) + ((y >> 60) as u64) * 399)
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
pub const fn mul60(a: u64, b: u64) -> u64 {
    red128_p60(wide_mul(a, b))
}

/// `x mod P60` in `[0, P60)`. Reduces the magnitude and negates it under
/// a mask: a 128-bit division would take time that depends on `x`.
#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
#[cfg_attr(target_arch = "wasm32", inline)]
pub const fn signed60(x: i128) -> u64 {
    let sign = (x >> 127) as u128;
    // The magnitude, which is 2^127 for the minimum.
    let r = red128_p60(((x as u128) ^ sign).wrapping_sub(sign));
    let negated = canon60(P60 - r);
    let mask = sign as u64;
    (r & !mask) | (negated & mask)
}

impl Slot8 {
    pub const ZERO: Self = Self([0; 8]);
    pub const ONE: Self = Self([1, 0, 0, 0, 0, 0, 0, 0]);

    #[inline(always)]
    pub const fn from_scalar(c: u64) -> Self {
        Self([c, 0, 0, 0, 0, 0, 0, 0])
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn add(self, rhs: Self) -> Self {
        let mut out = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = add60(self.0[i], rhs.0[i]);
            i += 1;
        }
        Self(out)
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn sub(self, rhs: Self) -> Self {
        let mut out = [0u64; 8];
        let mut i = 0;
        while i < 8 {
            out[i] = sub60(self.0[i], rhs.0[i]);
            i += 1;
        }
        Self(out)
    }

    /// Multiply in F_P60[X]/(X^8 - twist). Three Karatsuba levels use
    /// 27 wide products before the twist reduction on every target.
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn mul_twisted(self, rhs: Self, twist: u64) -> Self {
        let a = eval8(self.0, core::ops::Add::add);
        let b = eval8(rhs.0, core::ops::Add::add);
        let p = core::array::from_fn(|i| W(wide_mul(a[i], b[i])));
        Self(fold8(interpolate(p), twist))
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn mul(self, rhs: Self) -> Self {
        self.mul_twisted(rhs, ZETA16)
    }
}

impl E4 {
    pub const ZERO: Self = Self([0; 4]);
    pub const ONE: Self = Self([1, 0, 0, 0]);

    #[inline(always)]
    pub const fn from_scalar(c: u64) -> Self {
        Self([c, 0, 0, 0])
    }

    /// Pack two `E4` elements into one `Slot8` wire slot without data loss.
    #[inline(always)]
    pub const fn pack_pair(a: Self, b: Self) -> Slot8 {
        Slot8([
            a.0[0], a.0[1], a.0[2], a.0[3], b.0[0], b.0[1], b.0[2], b.0[3],
        ])
    }

    #[inline(always)]
    pub const fn unpack_pair(s: Slot8) -> (Self, Self) {
        (
            Self([s.0[0], s.0[1], s.0[2], s.0[3]]),
            Self([s.0[4], s.0[5], s.0[6], s.0[7]]),
        )
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn add(self, rhs: Self) -> Self {
        Self([
            add60(self.0[0], rhs.0[0]),
            add60(self.0[1], rhs.0[1]),
            add60(self.0[2], rhs.0[2]),
            add60(self.0[3], rhs.0[3]),
        ])
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn sub(self, rhs: Self) -> Self {
        Self([
            sub60(self.0[0], rhs.0[0]),
            sub60(self.0[1], rhs.0[1]),
            sub60(self.0[2], rhs.0[2]),
            sub60(self.0[3], rhs.0[3]),
        ])
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn scale(self, k: u64) -> Self {
        Self([
            mul60(self.0[0], k),
            mul60(self.0[1], k),
            mul60(self.0[2], k),
            mul60(self.0[3], k),
        ])
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn mul(self, rhs: Self) -> Self {
        Self::from_products(self.products(rhs))
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        self.mul(self)
    }

    /// Sum products of canonical E4 values, sharing the Karatsuba
    /// interpolation and modular reductions across each batch.
    #[inline]
    pub fn sum_products(pairs: impl Iterator<Item = (Self, Self)>) -> Self {
        let mut sum = Self::ZERO;
        let mut leaves = [W(0u128); 9];
        let mut n = 0;
        for (a, b) in pairs {
            for (dst, v) in leaves.iter_mut().zip(a.products(b)) {
                *dst += v;
            }
            n += 1;
            // Interpolation is linear modulo 2^128. A recovered coefficient
            // has at most 4 * 64 products < 2^120. Only the middle one
            // reaches that count and it has no twist term to add.
            if n == 64 {
                sum = sum.add(Self::from_products(leaves));
                leaves = [W(0); 9];
                n = 0;
            }
        }
        if n != 0 {
            sum = sum.add(Self::from_products(leaves));
        }
        sum
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn products(self, rhs: Self) -> [W<u128>; 9] {
        // Each leaf sums at most four residues (< 2^62) before multiplication.
        let a = eval4(self.0, core::ops::Add::add);
        let b = eval4(rhs.0, core::ops::Add::add);
        core::array::from_fn(|i| W(wide_mul(a[i], b[i])))
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    fn from_products(leaves: [W<u128>; 9]) -> Self {
        let p = interpolate4(&leaves).map(|v| v.0);
        Self([
            red128_p60(p[0] + wide_mul(red128_p60(p[4]), ZETA16)),
            red128_p60(p[1] + wide_mul(red128_p60(p[5]), ZETA16)),
            red128_p60(p[2] + wide_mul(red128_p60(p[6]), ZETA16)),
            red128_p60(p[3]),
        ])
    }

    pub fn inv(self) -> Option<Self> {
        let mut norm = self;
        let mut adj = Self::ONE;
        for stride in [1, 2] {
            let mut conj = norm;
            let mut j = stride;
            while j < 4 {
                conj.0[j] = sub60(0, norm.0[j]);
                j += 2 * stride;
            }
            adj = adj.mul(conj);
            norm = norm.mul(conj);
        }
        (norm.0[0] != 0).then(|| adj.scale(pow60(norm.0[0], P60 - 2)))
    }

    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline)]
    pub fn dot(self, rhs: Self) -> u64 {
        red128_p60(
            wide_mul(self.0[0], rhs.0[0])
                + wide_mul(self.0[1], rhs.0[1])
                + wide_mul(self.0[2], rhs.0[2])
                + wide_mul(self.0[3], rhs.0[3]),
        )
    }
}

/// Modular exponentiation for a public exponent.
pub const fn pow60(mut a: u64, mut k: u64) -> u64 {
    let mut x = 1;
    while k != 0 {
        if k & 1 != 0 {
            x = mul60(x, a)
        }
        a = mul60(a, a);
        k >>= 1;
    }
    x
}

/// Precomputed Shoup multiplier for repeated products by a fixed PM60 root.
#[derive(Clone, Copy)]
pub struct Twiddle60(u64, u64);

impl Twiddle60 {
    pub const fn new(w: u64) -> Self {
        assert!(w < P60);
        Self(w, (((w as u128) << 64) / P60 as u128) as u64)
    }

    /// Return v*w modulo P in [0,2P). The high half of
    /// v * floor(2^64 w / P) underestimates floor(v w / P) by at
    /// most one, so the low half of v w - q P recovers the entire residue.
    #[inline(always)]
    pub fn mul_lazy(self, v: u64) -> u64 {
        let q = (wide_mul(v, self.1) >> 64) as u64;
        v.wrapping_mul(self.0).wrapping_sub(q.wrapping_mul(P60))
    }
}

const fn roots(inverse: bool) -> [Twiddle60; 8] {
    let mut a = [Twiddle60::new(0); 8];
    let mut i = 0;
    while i < 8 {
        let e = [0, 4, 2, 6, 1, 5, 3, 7][i];
        a[i] = Twiddle60::new(pow60(ZETA16, if inverse { 16 - e } else { e }));
        i += 1
    }
    a
}
const FWD: [Twiddle60; 8] = roots(false);
const INV: [Twiddle60; 8] = roots(true);
pub const TWISTS: [u64; 8] = {
    let mut a = [0; 8];
    let mut i = 0;
    while i < 8 {
        a[i] = pow60(ZETA16, [1, 9, 5, 13, 3, 11, 7, 15][i]);
        i += 1
    }
    a
};

// Use the native high multiply for each Shoup product, and NEON pairs
// or fixed-size arrays (four lanes for AVX2) for the independent butterflies.
#[cfg(not(target_arch = "wasm32"))]
const LANES: usize = if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
    4
} else {
    2
};

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn stage<const N: usize, const INVERSE: bool>(x: &mut Ring60) {
    for (i, block) in x.chunks_exact_mut(N * 2).enumerate() {
        let w = if INVERSE {
            INV[32 / N + i]
        } else {
            FWD[32 / N + i]
        };
        let bias = (N as u64 / 8) * P60;
        let (left, right) = block.split_at_mut(N);
        let (left, _) = left.as_chunks_mut::<LANES>();
        let (right, _) = right.as_chunks_mut::<LANES>();
        for (x, y) in left.iter_mut().zip(right) {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                use core::arch::aarch64::*;
                // SAFETY: x and y are disjoint pairs. Each load and store
                // covers exactly two u64s and requires no extra alignment.
                unsafe {
                    let a = vld1q_u64(x.as_ptr());
                    let b = vld1q_u64(y.as_ptr());
                    let v = if INVERSE {
                        vsubq_u64(vaddq_u64(a, vdupq_n_u64(bias)), b)
                    } else {
                        b
                    };
                    let t = [
                        w.mul_lazy(vgetq_lane_u64::<0>(v)),
                        w.mul_lazy(vgetq_lane_u64::<1>(v)),
                    ];
                    let t = vld1q_u64(t.as_ptr());
                    if INVERSE {
                        vst1q_u64(x.as_mut_ptr(), vaddq_u64(a, b));
                        vst1q_u64(y.as_mut_ptr(), t);
                    } else {
                        vst1q_u64(x.as_mut_ptr(), vaddq_u64(a, t));
                        vst1q_u64(
                            y.as_mut_ptr(),
                            vsubq_u64(vaddq_u64(a, vdupq_n_u64(2 * P60)), t),
                        );
                    }
                }
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            {
                let (a, b) = (*x, *y);
                if INVERSE {
                    *x = core::array::from_fn(|j| a[j] + b[j]);
                    *y = core::array::from_fn(|j| w.mul_lazy(a[j] + bias - b[j]));
                } else {
                    let t = b.map(|v| w.mul_lazy(v));
                    *x = core::array::from_fn(|j| a[j] + t[j]);
                    *y = core::array::from_fn(|j| a[j] + 2 * P60 - t[j]);
                }
            }
        }
    }
}

// Inverse inputs to the stages are below P, 2P and 4P respectively.
// Forward bounds grow by at most 2P per stage. Only canonicalize once.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn portable_stages(x: &mut Ring60, inverse: bool) {
    if inverse {
        stage::<8, true>(x);
        stage::<16, true>(x);
        stage::<32, true>(x);
    } else {
        stage::<32, false>(x);
        stage::<16, false>(x);
        stage::<8, false>(x);
    }
}

/// Share one runtime-stride butterfly across all six Wasm stages.
#[cfg(target_arch = "wasm32")]
fn portable_stages(x: &mut Ring60, inverse: bool) {
    let table = if inverse { &INV } else { &FWD };
    for step in 0..3usize {
        let n = if inverse {
            8usize << step
        } else {
            32usize >> step
        };
        let bias = (n as u64 / 8) * P60;
        let blocks = 32 / n;
        for i in 0..blocks {
            let w = table[blocks + i];
            let base = i * 2 * n;
            let (left, right) = x[base..base + 2 * n].split_at_mut(n);
            for (a, b) in left.iter_mut().zip(right) {
                if inverse {
                    let t = w.mul_lazy(*a + bias - *b);
                    *a += *b;
                    *b = t;
                } else {
                    let t = w.mul_lazy(*b);
                    *b = *a + 2 * P60 - t;
                    *a += t;
                }
            }
        }
    }
}

// Both transforms leave their forward outputs below 8P. One fold
// using 2^60 = 399 mod P and one conditional subtraction suffice.
#[inline(always)]
fn reduce_lazy(x: u64) -> u64 {
    canon60((x & ((1 << 60) - 1)) + (x >> 60) * 399)
}

// For x < 8P, add 0..7 multiples of P = 1 mod 8 to divide exactly.
// The sum is below 15P, so the quotient is below 2P.
#[inline(always)]
fn div8_lazy(x: u64) -> u64 {
    (x + (x.wrapping_neg() & 7) * P60) >> 3
}

pub fn transform_ring60(x: &mut Ring60, inverse: bool) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the feature checks include the required OS register state.
    unsafe {
        if x86::ifma() {
            x86::transform_ifma(x, inverse);
        } else if x86::avx2() {
            x86::transform_avx2(x, inverse);
        } else {
            portable_stages(x, inverse);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    portable_stages(x, inverse);
    if inverse {
        for a in x {
            *a = canon60(div8_lazy(*a));
        }
    } else {
        for a in x {
            *a = reduce_lazy(*a);
        }
    }
}

/// Transform the first 64 signed coefficients, reducing the full i64 range.
pub fn slots60(x: &[i64]) -> Ring60 {
    let mut r = core::array::from_fn(|i| {
        // The signed high digit is in -8..=7 and 2^60 = 399 mod P.
        // A negative fold needs one addition, a positive one at most
        // one subtraction. Neither correction needs a sign branch.
        let v = (x[i] & ((1 << 60) - 1)) + (x[i] >> 60) * 399;
        canon60((v + ((v >> 63) & P60 as i64)) as u64)
    });
    transform_ring60(&mut r, false);
    r
}

// The largest leaf is a product of two sums of eight residues (< 2^63).
// Accumulate and interpolate in Z/2^128, so intermediate wrap is intentional.
// Each recovered coefficient is an ordinary nonnegative sum of at most
// 32 * 8 products < 2^120, hence is exact even in the last bit.
pub(crate) const INNER_TILE: usize = 32;

#[inline(always)]
fn eval4<T: Copy>([a, b, c, d]: [T; 4], add: impl Fn(T, T) -> T) -> [T; 9] {
    let ab = add(a, b);
    let cd = add(c, d);
    [a, b, ab, c, d, cd, add(a, c), add(b, d), add(ab, cd)]
}

#[inline(always)]
pub(crate) fn eval8<T: Copy>(v: [T; 8], add: impl Fn(T, T) -> T) -> [T; 27] {
    let four = |a, b, c, d| eval4([a, b, c, d], &add);
    let [a, b, c, d, e, f, g, h] = v;
    let mut leaves = [a; 27];
    leaves[..9].copy_from_slice(&four(a, b, c, d));
    leaves[9..18].copy_from_slice(&four(e, f, g, h));
    leaves[18..].copy_from_slice(&four(add(a, e), add(b, f), add(c, g), add(d, h)));
    leaves
}

#[cfg_attr(not(target_arch = "wasm32"), inline(always))]
fn interpolate4(p: &[W<u128>]) -> [W<u128>; 7] {
    let lo = [p[0], p[2] - p[0] - p[1], p[1]];
    let hi = [p[3], p[5] - p[3] - p[4], p[4]];
    let mid = [p[6], p[8] - p[6] - p[7], p[7]];
    [
        lo[0],
        lo[1],
        lo[2] + mid[0] - lo[0] - hi[0],
        mid[1] - lo[1] - hi[1],
        hi[0] + mid[2] - lo[2] - hi[2],
        hi[1],
        hi[2],
    ]
}
#[inline(always)]
pub(crate) fn interpolate(p: [W<u128>; 27]) -> [u128; 15] {
    let lo = interpolate4(&p[..9]);
    let hi = interpolate4(&p[9..18]);
    let mid = interpolate4(&p[18..]);
    let mut c = [W(0); 15];
    for i in 0..7 {
        c[i] += lo[i];
        c[i + 4] += mid[i] - lo[i] - hi[i];
        c[i + 8] += hi[i];
    }
    c.map(|v| v.0)
}

#[inline(always)]
pub(crate) fn fold8(p: [u128; 15], twist: u64) -> [u64; 8] {
    let mut out = [0; 8];
    // For k < 7, p[k] has at most 32 * 7 products. The twist adds one.
    for k in 0..7 {
        out[k] = red128_p60(p[k] + wide_mul(twist, red128_p60(p[k + 8])));
    }
    out[7] = red128_p60(p[7]);
    out
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod contract;
pub use contract::contract_e4;
pub mod ntt16;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
#[inline]
fn accumulate(out: &mut Ring60, slot: usize, p: [W<u128>; 27]) {
    let z = fold8(interpolate(p), TWISTS[slot]);
    for j in 0..8 {
        out[8 * slot + j] = add60(out[8 * slot + j], z[j]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use crate::wasm::inner60;
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub fn inner60(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    assert_eq!(a.len(), b.len());
    if let ([x], [y]) = (a, b) {
        let mut out = [0; PM60_D];
        for (i, z) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let a = Slot8(x.as_chunks::<8>().0[i]);
            let b = Slot8(y.as_chunks::<8>().0[i]);
            *z = a.mul_twisted(b, TWISTS[i]).0;
        }
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: dispatch checks the CPU and OS support required by each kernel.
    unsafe {
        if x86::ifma() {
            return x86::inner_ifma(a, b);
        }
        if x86::avx2() {
            return x86::inner_avx2(a, b);
        }
    }
    // Lane transfers to scalar multipliers can outweigh the paired adds.
    // The NEON butterflies are independent of this choice.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if cfg!(any(not(target_vendor = "apple"), feature = "neon-pairs")) {
        return neon::inner(a, b);
    }
    inner_scalar(a, b)
}

#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
fn inner_scalar(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    let mut out = [0; PM60_D];
    for (xs, ys) in a.chunks(INNER_TILE).zip(b.chunks(INNER_TILE)) {
        for i in 0..PM60_SLOTS {
            let mut acc = [W(0u128); 27];
            for (x, y) in xs.iter().zip(ys) {
                let u = eval8(x[8 * i..8 * i + 8].try_into().unwrap(), core::ops::Add::add);
                let v = eval8(y[8 * i..8 * i + 8].try_into().unwrap(), core::ops::Add::add);
                for k in 0..27 {
                    acc[k] += W(wide_mul(u[k], v[k]));
                }
            }
            accumulate(&mut out, i, acc);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e4_sum_products_at_batch_boundaries() {
        for n in [0, 1, 63, 64, 65, 128, 139] {
            let max = E4([P60 - 1; 4]);
            let pairs = (0..n).map(|i| {
                let a = E4(core::array::from_fn(|j| pow60(17, i + j as u64)));
                (a, max.sub(a))
            });
            for v in [
                pairs.collect::<alloc::vec::Vec<_>>(),
                alloc::vec![(max, max); n as usize],
            ] {
                assert_eq!(
                    E4::sum_products(v.iter().copied()),
                    v.iter().fold(E4::ZERO, |s, &(a, b)| s.add(a.mul(b)))
                );
            }
        }
    }

    #[test]
    fn high_limb_carries() {
        let edges = [0, 1, u32::MAX as u64, 1 << 32, P60 - 1, 1 << 63, u64::MAX];
        for a in edges {
            for b in edges {
                let x = (u128::from(a) << 64) | u128::from(b);
                assert_eq!(fold_wasm(x), u128::from(b) + u128::from(a) * (16 * 399));
                let hi = high64(a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32);
                assert_eq!(u128::from(hi), (u128::from(a) * u128::from(b)) >> 64);
            }
        }
    }

    #[test]
    fn signed_reduction_matches_euclidean_remainder() {
        let p = P60 as i128;
        let mut cases = alloc::vec![i128::MIN, i128::MIN + 1, i128::MAX, i128::MAX - 1];
        for k in [0i128, 1, 2, 1 << 59, 1 << 60, 1 << 63, 1 << 64, 1 << 66, 1 << 126] {
            for d in -2..=2 {
                let kp = k.wrapping_mul(p);
                cases.extend([kp + d, -kp + d, k + d, -k + d]);
            }
        }
        let mut x = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c834u128;
        for i in 0..20_000 {
            x ^= x << 23;
            x ^= x >> 37;
            x ^= x << 51;
            // Every magnitude, from a few bits to all 128.
            cases.push((x as i128) >> (i % 128));
        }
        for v in cases {
            assert_eq!(signed60(v), v.rem_euclid(p) as u64, "{v}");
        }
    }

    #[test]
    fn arithmetic() {
        for x in [0, 1, P60 as u128 - 1, P60 as u128, 1 << 120, u128::MAX] {
            assert_eq!(red128_p60(x) as u128, x % P60 as u128)
        }
        let a = core::array::from_fn(|i| pow60(31, i as u64));
        let mut b = a;
        transform_ring60(&mut b, false);
        let mut c = inner60(&[b; 45], &[b; 45]);
        transform_ring60(&mut c, true);
        let mut expected = [0; 64];
        for i in 0..64 {
            for j in 0..64 {
                let x = mul60(45, mul60(a[i], a[j]));
                let t = &mut expected[(i + j) % 64];
                *t = if i + j >= 64 {
                    sub60(*t, x)
                } else {
                    add60(*t, x)
                };
            }
        }
        assert_eq!(c, expected);
        transform_ring60(&mut b, true);
        assert_eq!(a, b);
    }
}

impl Slot8 {
    #[inline]
    pub fn scale(self, k: u64) -> Self {
        Self(self.0.map(|x| mul60(x, k)))
    }

    /// Invert via three relative norms down the tower X^8, X^4, X^2.
    pub fn inv_twisted(self, twist: u64) -> Option<Self> {
        let mut norm = self;
        let mut adj = Self::ONE;
        for stride in [1, 2, 4] {
            let mut conjugate = norm;
            for j in (stride..8).step_by(2 * stride) {
                conjugate.0[j] = sub60(0, norm.0[j]);
            }
            adj = adj.mul_twisted(conjugate, twist);
            norm = norm.mul_twisted(conjugate, twist);
        }
        (norm.0[0] != 0).then(|| adj.scale(pow60(norm.0[0], P60 - 2)))
    }

    pub fn inv(self) -> Option<Self> {
        self.inv_twisted(ZETA16)
    }
}

/// Returns the inverse in coefficient order. Reject zero and out-of-alphabet inputs.
pub fn invert_quinary_unit(c: &[i8; PM60_D]) -> Option<Ring60> {
    if c.iter().any(|x| x.unsigned_abs() > 2) {
        return None;
    }
    let mut x = slots60(&c.map(i64::from));
    for (slot, twist) in x.chunks_exact_mut(8).zip(TWISTS) {
        let a = Slot8((*slot).try_into().ok()?);
        slot.copy_from_slice(&a.inv_twisted(twist)?.0);
    }
    transform_ring60(&mut x, true);
    Some(x)
}

/// Multilinear extension of the indicator x < total_rows. r[0] is the
/// low bit. At each new high bit the lower-prefix test is needed only
/// when that bit agrees. Handles full cubes and the empty point.
pub fn lt_prefix_mle(total_rows: u64, r: &[Slot8]) -> Slot8 {
    if r.len() < 64 && total_rows >= 1u64 << r.len() {
        return Slot8::ONE;
    }
    let mut lt = Slot8::ZERO;
    for (i, &x) in r.iter().enumerate() {
        lt = if i < 64 && (total_rows >> i) & 1 != 0 {
            Slot8::ONE.sub(x).add(x.mul(lt))
        } else {
            Slot8::ONE.sub(x).mul(lt)
        };
    }
    lt
}

#[cfg(test)]
mod field_tests {
    use super::*;

    #[test]
    fn inverse_and_slot_order() {
        assert_eq!(Slot8::ZERO.inv(), None);
        assert_eq!(invert_quinary_unit(&[0; 64]), None);
        assert_eq!(invert_quinary_unit(&[3; 64]), None);
        let mut x = [0; 64];
        x[8] = 1;
        transform_ring60(&mut x, false);
        for (s, t) in x.chunks_exact(8).zip(TWISTS) {
            assert_eq!(s, Slot8::from_scalar(t).0);
        }
        for i in 0..64 {
            let c = crate::Transcript::draw_quinary_unit(&[i; 32]);
            let mut inv = invert_quinary_unit(&c).unwrap();
            transform_ring60(&mut inv, false);
            let mut xy = inner60(&[inv], &[slots60(&c.map(i64::from))]);
            transform_ring60(&mut xy, true);
            assert_eq!(xy[0], 1);
            assert_eq!(xy[1..], [0; 63]);
        }
    }

    #[test]
    fn prefix_exact() {
        let r: [Slot8; 5] =
            core::array::from_fn(|i| Slot8(core::array::from_fn(|j| (i * 8 + j + 3) as u64)));
        for n in 0..=r.len() {
            let mut expected = Slot8::ZERO;
            for t in 0..=1 << n {
                assert_eq!(lt_prefix_mle(t, &r[..n]), expected);
                let mut eq = Slot8::ONE;
                for (i, &x) in r[..n].iter().enumerate() {
                    eq = eq.mul(if t >> i & 1 == 0 {
                        Slot8::ONE.sub(x)
                    } else {
                        x
                    });
                }
                expected = expected.add(eq);
            }
        }
        assert_eq!(lt_prefix_mle(u64::MAX, &[Slot8::ONE; 64]), Slot8::ZERO);
    }
}

#[cfg(test)]
mod differential;

//! Pair slots or adjacent NTT evaluations in two SIMD lanes.
use crate::field::{
    accumulate, eval8, fold128, ntt16::Spectrum, red128_p60, Ring60, INNER_TILE, P60, PM60_D,
};
use core::arch::wasm32::*;
use core::num::Wrapping as W;

#[inline]
pub(crate) fn normalize_wasm<const DIV8: bool>(values: &mut [u64]) {
    let p = u64x2_splat(P60);
    let times_399 = |v| {
        let digits = i32x4_shuffle::<0, 2, 1, 3>(v, v);
        i64x2_extmul_low_u32x4(digits, u32x4_splat(399))
    };
    let (pairs, tail) = values.as_chunks_mut::<2>();
    debug_assert!(tail.is_empty());
    for pair in pairs {
        // SAFETY: each pair contains exactly 16 bytes, with no alignment requirement.
        let x = unsafe { v128_load(pair.as_ptr().cast()) };
        let y = if DIV8 {
            // k = -x mod 8. For x < 8P, x + k*2^60 fits in u64.
            let k = v128_and(i64x2_sub(i64x2_splat(0), x), u64x2_splat(7));
            let t = i64x2_add(x, i64x2_shl(k, 60));
            u64x2_shr(i64x2_sub(t, times_399(k)), 3)
        } else {
            let lo = v128_and(x, u64x2_splat((1 << 60) - 1));
            i64x2_add(lo, times_399(u64x2_shr(x, 60)))
        };
        // Both paths yield y < 2P, so the signed comparison is exact.
        let reduced = i64x2_sub(y, v128_and(p, i64x2_ge(y, p)));
        // SAFETY: write back to the same complete pair.
        unsafe { v128_store(pair.as_mut_ptr().cast(), reduced) };
    }
}

#[inline(never)]
fn eval(a: &[u64; 16]) -> [v128; 27] {
    let p = a.as_ptr().cast::<v128>();
    let mut s = [i64x2_splat(0); 8];
    for i in 0..4 {
        // SAFETY: the two slots each contain four unaligned 16-byte pairs.
        let (x, y) = unsafe { (v128_load(p.add(i)), v128_load(p.add(i + 4))) };
        s[i * 2] = i64x2_shuffle::<0, 2>(x, y);
        s[i * 2 + 1] = i64x2_shuffle::<1, 3>(x, y);
    }
    eval8(s, |a, b| i64x2_add(a, b))
}

#[inline(always)]
fn mac(acc: &mut [v128; 3], x: v128, y: v128) {
    let a = i32x4_shuffle::<0, 2, 1, 3>(x, x);
    let b = i32x4_shuffle::<0, 2, 1, 3>(y, y);
    let c = i32x4_shuffle::<1, 3, 0, 2>(y, y);
    mac_packed(acc, a, b, c);
}

#[inline(always)]
pub(crate) fn mac_packed(acc: &mut [v128; 3], a: v128, b: v128, c: v128) {
    let ll = i64x2_extmul_low_u32x4(a, b);
    let hh = i64x2_extmul_high_u32x4(a, b);
    let t = i64x2_add(i64x2_extmul_low_u32x4(a, c), i64x2_extmul_high_u32x4(a, c));
    let m = i64x2_add(t, u64x2_shr(ll, 32));
    let mask = u64x2_splat(0xffffffff);
    acc[0] = i64x2_add(acc[0], v128_and(ll, mask));
    acc[1] = i64x2_add(acc[1], v128_and(m, mask));
    acc[2] = i64x2_add(acc[2], i64x2_add(hh, u64x2_shr(m, 32)));
}

#[inline(always)]
pub(crate) fn lane_sum(acc: [v128; 3], lane: usize) -> u128 {
    let [l, m, h] = acc.map(|x| {
        if lane == 0 {
            u64x2_extract_lane::<0>(x) as u128
        } else {
            u64x2_extract_lane::<1>(x) as u128
        }
    });
    (l + (m << 32)).wrapping_add(h << 64)
}

// Group the low halves and high halves once, outside the row loop.
pub(crate) fn pack_spectrum(f: &[u64; 2 * PM60_D]) -> Spectrum {
    let mut result = [i64x2_splat(0); PM60_D];
    for (i, pair) in result.iter_mut().enumerate() {
        // SAFETY: each load covers two consecutive words within f.
        let v = unsafe { v128_load(f.as_ptr().add(2 * i).cast()) };
        *pair = i32x4_shuffle::<0, 2, 1, 3>(v, v);
    }
    result
}

// For canonical inputs each high digit is below 2^56 and each
// low/middle digit below 2^32, so 256 MACs fit in each u64 lane.
pub(crate) struct Pointwise([v128; 3 * PM60_D]);

impl Pointwise {
    pub(crate) fn new() -> Self {
        // A flat array lets LLVM clear the whole buffer with memory.fill.
        Self([i64x2_splat(0); 3 * PM60_D])
    }

    pub(crate) fn add(&mut self, row: &[Spectrum], input: &[Spectrum]) {
        // Keep two independent triples live across a block of columns.
        let sums = self.0.as_chunks_mut::<3>().0;
        for (xs, ys) in row.chunks(16).zip(input.chunks(16)) {
            for (i, pair) in sums.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let mut acc = *pair;
                for (a, b) in xs.iter().zip(ys) {
                    for j in 0..2 {
                        let k = 2 * i + j;
                        let y = b[k];
                        mac_packed(&mut acc[j], a[k], y, i32x4_shuffle::<2, 3, 0, 1>(y, y));
                    }
                }
                *pair = acc;
            }
        }
    }

    pub(crate) fn fold(&mut self) {
        // The next 256 low digits add less than 2^40 to a residue below 2P.
        for sum in self.0.as_chunks_mut::<3>().0 {
            let lo = u64x2(fold128(lane_sum(*sum, 0)), fold128(lane_sum(*sum, 1)));
            *sum = [lo, i64x2_splat(0), i64x2_splat(0)];
        }
    }

    #[inline(never)]
    pub(crate) fn reduce(&self) -> [u64; 2 * PM60_D] {
        let mut f = [0; 2 * PM60_D];
        for (pair, &sum) in f.chunks_exact_mut(2).zip(self.0.as_chunks::<3>().0) {
            pair[0] = red128_p60(lane_sum(sum, 0));
            pair[1] = red128_p60(lane_sum(sum, 1));
        }
        f
    }
}

#[inline(never)]
fn finish(out: &mut Ring60, slot: usize, acc: &[[v128; 3]; 27], lane: usize) {
    let p = core::array::from_fn(|k| W(lane_sum(acc[k], lane)));
    accumulate(out, slot, p);
}

#[inline(never)]
pub fn inner60(a: &[Ring60], b: &[Ring60]) -> Ring60 {
    assert_eq!(a.len(), b.len());
    let mut out = [0; PM60_D];
    for (xs, ys) in a.chunks(INNER_TILE).zip(b.chunks(INNER_TILE)) {
        for i in (0..8).step_by(2) {
            let mut acc = [[i64x2_splat(0); 3]; 27];
            for (x, y) in xs.iter().zip(ys) {
                let u = eval(&x.as_chunks::<16>().0[i / 2]);
                let v = eval(&y.as_chunks::<16>().0[i / 2]);
                for k in 0..27 {
                    mac(&mut acc[k], u[k], v[k]);
                }
            }
            finish(&mut out, i, &acc, 0);
            finish(&mut out, i + 1, &acc, 1);
        }
    }
    out
}

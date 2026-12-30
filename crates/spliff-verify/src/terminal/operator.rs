//! Fixed-point negacyclic FFT for the terminal challenge.
use spliff_core::field::PM60_D;

const QUARTER: [i64; 33] = [
    1073741824, 1072448455, 1068571464, 1062120190, 1053110176, 1041563127, 1027506862, 1010975242,
    992008094, 970651112, 946955747, 920979082, 892783698, 862437520, 830013654, 795590213,
    759250125, 721080937, 681174602, 639627258, 596538995, 552013618, 506158392, 459083786,
    410903207, 361732726, 311690799, 260897982, 209476638, 157550647, 105245103, 52686014, 0,
];
const COS: [i64; 128] = {
    let mut table = [0; 128];
    let mut j = 0;
    while j < 64 {
        table[j] = if j > 32 { -QUARTER[64 - j] } else { QUARTER[j] };
        table[j + 64] = -table[j];
        j += 1;
    }
    table
};

// A split of X^(2N) - w^2 produces A + w B and A - w B. The
// first split fixes k = 1 mod 4. Each subsequent split fixes the
// next bit of k, so the blocks are in bit-reversed order.
const ROOTS: [(i64, i64); 32] = {
    let mut roots = [(0, 0); 32];
    let mut n = 16;
    while n > 0 {
        let mut i = 0usize;
        while i < 16 / n {
            let e = n + 4 * (i.reverse_bits() >> (usize::BITS - 4));
            roots[16 / n + i] = (COS[e], COS[e + 32]);
            i += 1;
        }
        n /= 2;
    }
    roots
};

const SCALE: i64 = 1 << 18;
type Complex = (i64, i64);

#[inline(always)]
fn stage<const N: usize>(x: &mut [Complex; 32]) {
    for (i, block) in x.chunks_exact_mut(2 * N).enumerate() {
        let (u, v) = ROOTS[16 / N + i];
        let (a, b) = block.split_at_mut(N);
        for (left, right) in a.iter_mut().zip(b) {
            let (ar, ai) = *left;
            let (br, bi) = *right;
            let re = (br * u - bi * v + (1 << 29)) >> 30;
            let im = (br * v + bi * u + (1 << 29)) >> 30;
            *left = (ar + re, ai + im);
            *right = (ar - re, ai - im);
        }
    }
}

fn peak_squared(c: &[i8; PM60_D]) -> i64 {
    // X^32 = -i at exp(-pi i k/64), k = 1 mod 4. The other half
    // of the first radix-2 stage is its conjugate, so omit it.
    // Fuse the next split with the load. Its root is (u, -u),
    // so two real products suffice. Cancel the Q18 input scale
    // before rounding the Q30 product to Q18.
    let mut x = [(0, 0); 32];
    let rotate = |v: i64| (v * QUARTER[16] + (1 << 11)) >> 12;
    for i in 0..16 {
        let ar = i64::from(c[i]) * SCALE;
        let ai = -i64::from(c[i + 32]) * SCALE;
        let br = i64::from(c[i + 16]);
        let bi = -i64::from(c[i + 48]);
        let re = rotate(br + bi);
        let im = rotate(bi - br);
        x[i] = (ar + re, ai + im);
        x[i + 16] = (ar - re, ai - im);
    }
    stage::<8>(&mut x);
    stage::<4>(&mut x);
    stage::<2>(&mut x);
    stage::<1>(&mut x);
    x.into_iter()
        .map(|(re, im)| re * re + im * im)
        .max()
        .unwrap()
}

/// Bound the maximum over all odd 128th roots. The fast decision agrees
/// with the conservative Q30 direct sum, including its treatment of ties.
///
/// In Q18 units, after the exact first split E_0 = 0. At step d = 1..5
/// each input uses 2^d coefficients, hence its exact magnitude is at most
/// 2^(d+25). Rounding both coordinates costs <1 in Euclidean norm, and
/// the Q30 root has complex error <2^-30. Thus
/// E_d <= (2 + 2^-30) E_(d-1) + 2^(d-5) + 1, giving E_5 < 37.
/// Even for i8::MIN the complex product before shifting is bounded by
/// (2^30 + 37)(2^30 + 1), and the final square by (2^31 + 37)^2.
/// Both fit i64. The reference's root error and its safety margin
/// each cost at most 8192 / 4096 = 2 more Q18 units.
pub fn operator_bound(c: &[i8; PM60_D], max_op: i128) -> bool {
    if max_op <= 0 {
        return max_op == 0 && *c == [0; PM60_D];
    }
    if max_op > 8192 {
        return true;
    }
    let limit = max_op as i64 * SCALE;
    let peak = peak_squared(c);
    if peak <= (limit - 41).pow(2) {
        true
    } else if peak > (limit + 41).pow(2) {
        false
    } else {
        direct(c, max_op)
    }
}

// Resolve only the narrow uncertainty interval using the original sum.
// Each Q30 coordinate of a root is rounded to nearest, so the complex
// error of the sum is strictly less than ||c||_1 for nonzero c.
#[cold]
fn direct(c: &[i8; PM60_D], max_op: i128) -> bool {
    let cos = |i: usize| COS[i & 127];
    // operator_bound calls this only for max_op <= 8192. The Q30
    // components and the adjusted threshold all fit in signed 44 bits.
    let square = |v: i64| spliff_core::field::wide_mul(v.unsigned_abs(), v.unsigned_abs());
    let margin = c.iter().map(|v| i64::from(v.unsigned_abs())).sum::<i64>();
    let limit = square(((max_op as i64) << 30) - margin);
    for k in (1..64).step_by(2) {
        let (mut re, mut im) = (0i64, 0i64);
        for (i, &v) in c.iter().enumerate() {
            re += i64::from(v) * cos(k * i);
            im += i64::from(v) * cos(k * i + 32);
        }
        if square(re) + square(im) > limit {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_direct_10000() {
        let mut rng = blake3::Hasher::new_keyed(&[43; 32]).finalize_xof();
        let mut bytes = [0u8; PM60_D];
        for i in 0..10_000 {
            rng.fill(&mut bytes);
            let radius = [3, 5, 8, 15, 31, 127][i % 6];
            let c = bytes.map(|v| (i16::from(v) % (2 * radius + 1) - radius) as i8);
            for bound in [80, 160] {
                assert_eq!(operator_bound(&c, bound), direct(&c, bound), "{i}, {bound}");
            }
            // Compare the peaks even when both profile bounds reject
            // early. The integer square roots here are both in Q30.
            let peak = (1..64)
                .step_by(2)
                .map(|k| {
                    let component = |phase: usize| {
                        c.iter()
                            .enumerate()
                            .map(|(j, &v)| i128::from(v) * i128::from(COS[(k * j + phase) & 127]))
                            .sum::<i128>()
                    };
                    component(0).pow(2) + component(32).pow(2)
                })
                .max()
                .unwrap()
                .isqrt();
            let fast = (i128::from(peak_squared(&c)) << 24).isqrt();
            assert!(peak.abs_diff(fast) <= 39 << 12);
            for bound in [peak >> 30, (peak >> 30) + 1] {
                assert_eq!(operator_bound(&c, bound), direct(&c, bound), "{i}, {bound}");
            }
        }
    }

    #[test]
    fn fft_boundary_and_full_range() {
        for (limit, a, b) in [(80, 48, -64), (160, 96, -128)] {
            for j in 0..32 {
                for delta in [-1, 0, 1] {
                    let mut c = [0; PM60_D];
                    c[j] = a + delta;
                    c[j + 32] = b;
                    assert_eq!(operator_bound(&c, limit), direct(&c, limit));
                    assert_eq!(operator_bound(&c, limit), delta < 0);
                }
            }
        }
        let worst = [i8::MIN; PM60_D];
        for bound in [1, 80, 160, 5215, 5216, 8192] {
            assert_eq!(operator_bound(&worst, bound), direct(&worst, bound));
        }
        assert!(operator_bound(&worst, i128::MAX));
        assert!(!operator_bound(&worst, i128::MIN));
        assert!(operator_bound(&[0; PM60_D], 0));
        assert!(!operator_bound(&worst, 0));
    }
}

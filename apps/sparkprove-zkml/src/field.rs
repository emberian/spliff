//! One prime for the negacyclic commitments and the arithmetic circuit.
//! 512 | (p - 1), 3 | (p - 1), and 5 is a non-cube.
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};
pub const P: u64 = (1 << 61) - 49663;
pub const ZERO: F = F([0; 3]);
pub const ONE: F = F([1, 0, 0]);
#[inline(always)]
pub fn red(x: u64) -> u64 {
    if x >= P {
        x - P
    } else {
        x
    }
}
#[inline(always)]
pub fn reduce_u128(v: u128) -> u64 {
    const M: u128 = (1 << 61) - 1;
    let y = (v & M) + (v >> 61) * 49663;
    let z = (y & M) + (y >> 61) * 49663;
    red((z & M) as u64 + (z >> 61) as u64 * 49663)
}
#[inline(always)]
fn reduce(v: u128) -> u64 {
    const M: u128 = (1 << 61) - 1;
    let y = (v & M) + (v >> 61) * 49663;
    red((y & M) as u64 + (y >> 61) as u64 * 49663)
}
#[inline(always)]
pub fn mul(x: u64, y: u64) -> u64 {
    #[cfg(target_arch = "wasm32")]
    return crate::simd::mul61(x, y);
    #[cfg(not(target_arch = "wasm32"))]
    reduce(x as u128 * y as u128)
}
pub fn pow(mut x: u64, mut n: u64) -> u64 {
    let mut v = 1;
    while n > 0 {
        if n & 1 == 1 {
            v = mul(v, x)
        }
        x = mul(x, x);
        n >>= 1;
    }
    v
}
pub fn signed(x: i64) -> u64 {
    if x < 0 {
        P - x.unsigned_abs()
    } else {
        x as u64
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct F(pub [u64; 3]);
impl F {
    pub fn base(a: u64) -> Self {
        Self([a, 0, 0])
    }
    pub fn times(self, n: i64) -> Self {
        match n {
            0 => ZERO,
            1 => self,
            -1 => -self,
            #[cfg(target_arch = "wasm32")]
            x if x < 0 => -self.scale(x.unsigned_abs()),
            _ => self.scale(signed(n)),
        }
    }
    // Add every lane on the public schedule, including zero bits.
    #[inline(always)]
    pub fn bit(self, word: u32, i: usize) -> Self {
        let mask = 0u64.wrapping_sub(u64::from((word >> i) & 1));
        Self(self.0.map(|x| x & mask))
    }
    pub fn scale(self, x: u64) -> Self {
        #[cfg(target_arch = "wasm32")]
        if x < 1 << 31 {
            return Self(self.0.map(|a| {
                let lo = (a & 0x7fffffff) * x;
                let hi = (a >> 31) * x;
                let y = (lo & ((1 << 61) - 1))
                    + ((hi & 0x3fffffff) << 31)
                    + ((lo >> 61) + (hi >> 30)) * 49663;
                red((y & ((1 << 61) - 1)) + (y >> 61) * 49663)
            }));
        }
        Self(self.0.map(|a| mul(a, x)))
    }
    pub fn lerp(self, b: F, r: F) -> Self {
        self + (b - self) * r
    }
}
impl Add for F {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self(std::array::from_fn(|i| red(self.0[i] + r.0[i])))
    }
}
impl Sub for F {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        Self(std::array::from_fn(|i| red(self.0[i] + P - r.0[i])))
    }
}
impl Neg for F {
    type Output = Self;
    fn neg(self) -> Self {
        ZERO - self
    }
}
impl AddAssign for F {
    fn add_assign(&mut self, r: Self) {
        *self = *self + r
    }
}
impl SubAssign for F {
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r
    }
}
impl Mul for F {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        #[cfg(target_arch = "wasm32")]
        return crate::simd::cubic(self, r);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let [a, b, c] = self.0.map(u128::from);
            let [x, y, z] = r.0.map(u128::from);
            Self(
                [
                    a * x + 5 * (b * z + c * y),
                    a * y + b * x + 5 * c * z,
                    a * z + b * y + c * x,
                ]
                .map(reduce),
            )
        }
    }
}
// The low bit is eliminated first throughout the protocol.
pub fn eq(r: &[F]) -> Vec<F> {
    if r.len() >= 15 {
        use rayon::prelude::*;
        let mid = r.len() / 2;
        let low = eq(&r[..mid]);
        let high = eq(&r[mid..]);
        let mut t = vec![ZERO; 1 << r.len()];
        t.par_chunks_exact_mut(low.len())
            .zip(high)
            .for_each(|(row, v)| {
                for (x, &a) in row.iter_mut().zip(&low) {
                    *x = v * a;
                }
            });
        return t;
    }
    let mut t = vec![ONE];
    for &v in r {
        let n = t.len();
        t.resize(n * 2, ZERO);
        for j in 0..n {
            let b = t[j] * v;
            t[j + n] = b;
            t[j] -= b;
        }
    }
    t
}
pub fn log(n: usize) -> usize {
    n.next_power_of_two().trailing_zeros() as usize
}
#[cfg(test)]
#[test]
fn parameters() {
    let d = (P - 1) >> (P - 1).trailing_zeros();
    for a in [2, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        let mut x = pow(a, d);
        if x == 1 {
            continue;
        }
        for _ in 1..(P - 1).trailing_zeros() {
            if x == P - 1 {
                break;
            }
            x = mul(x, x);
        }
        assert_eq!(x, P - 1);
    }
    assert_eq!((P - 1) % 1536, 0);
    assert_ne!(pow(5, (P - 1) / 3), 1);
}

#[test]
fn reduction_and_cubic() {
    let mut r = crate::transcript::Coins::new(&[9; 32]);
    for _ in 0..10000 {
        let a = r.f();
        let b = r.f();
        let c = r.f();
        let [x, y, z] = a.0.map(u128::from);
        let [i, j, k] = b.0.map(u128::from);
        assert_eq!(
            (a * b).0,
            [
                x * i + 5 * (y * k + z * j),
                x * j + y * i + 5 * z * k,
                x * k + y * j + z * i
            ]
            .map(|s| (s % P as u128) as u64)
        );
        assert_eq!((a * b) * c, a * (b * c));
    }
}

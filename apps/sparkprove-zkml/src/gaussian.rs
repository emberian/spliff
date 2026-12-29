//! Integer convolution sampler. Widths are stored as the exact variance
//! of the ideal convolution, including the low digit at every scale.
use crypto_bigint::{U256, U512};
use std::io::Read;
use subtle::{Choice, ConditionallySelectable, ConstantTimeLess};
include!("cdt.rs");

#[derive(Clone, Copy, Debug)]
pub struct Width(pub u128);
impl Width {
    pub const BASE: Self = Self(64);
    #[cfg(test)]
    pub fn covering(min_variance: u128) -> Self {
        let mut v = 64;
        while v < min_variance {
            v = 9 * v + 64;
        }
        assert!(v < (1u128 << 112));
        Self(v)
    }
}

// One thread in the equality test replays the same randomness across
// schedules. No replay source or switch is compiled into the CLI.
#[cfg(test)]
thread_local! {
    pub static REPLAY: std::cell::RefCell<Option<blake3::OutputReader>> = const {std::cell::RefCell::new(None)};
}

pub fn entropy() -> [u8; 32] {
    #[cfg(test)]
    if let Some(seed) = REPLAY.with_borrow_mut(|reader| {
        reader.as_mut().map(|r| {
            let mut seed = [0; 32];
            r.fill(&mut seed);
            seed
        })
    }) {
        return seed;
    }
    let mut seed = [0; 32];
    std::fs::File::open("/dev/urandom")
        .unwrap()
        .read_exact(&mut seed)
        .unwrap();
    seed
}
pub struct Masks {
    stream: blake3::OutputReader,
    buf: [u8; 8192],
    pos: usize,
    signs: u64,
    remaining: u8,
}
impl Masks {
    pub fn new() -> Self {
        Self::with_seed(&entropy())
    }
    fn with_seed(seed: &[u8; 32]) -> Self {
        let mut h = blake3::Hasher::new_keyed(seed);
        h.update(b"sparkprove/masks/v3");
        Self {
            stream: h.finalize_xof(),
            buf: [0; 8192],
            pos: 8192,
            signs: 0,
            remaining: 0,
        }
    }
    fn word(&mut self) -> u128 {
        if self.pos == self.buf.len() {
            self.stream.fill(&mut self.buf);
            self.pos = 0;
        }
        let i = self.pos;
        self.pos += 16;
        u128::from_le_bytes(self.buf[i..self.pos].try_into().unwrap())
    }
    #[inline(always)]
    fn base(&mut self) -> i64 {
        if self.remaining == 0 {
            self.signs = self.word() as u64;
            self.remaining = 64;
        }
        let sign = -((self.signs & 1) as i64);
        self.signs >>= 1;
        self.remaining -= 1;
        let x = self.word();
        let mut mag = 0;
        for &(cut, live) in &CUTS {
            // Unsigned 128-bit subtraction, including the low-word borrow.
            let borrow = x.overflowing_sub(cut).1;
            mag += ((!borrow as u64) & live) as i64;
        }
        (mag ^ sign) - sign
    }
    pub fn fill_discrete_gaussian(&mut self, out: &mut [i64], width: Width) {
        // Convolve independent digits. At radix three the smallest conditional
        // variance on the integer fibre is 64/10. No scaling of a single
        // digit (which would leave gaps in the support).
        for z in out {
            let mut v = 64;
            let mut x = self.base();
            while v < width.0 {
                x = 3 * x + self.base();
                v = 9 * v + 64;
            }
            *z = x;
        }
    }
    // Convolve with radix three, then radix two. A radix-two step leaves
    // conditional variance at least 64/5 on the integer fibre, more than a
    // radix-three step, so both orders of magnitude share one smoothing bound.
    pub fn fill_convolved(&mut self, out: &mut [i64], threes: u32, twos: u32) {
        for z in out {
            let mut x = self.base();
            for _ in 0..threes {
                x = 3 * x + self.base();
            }
            for _ in 0..twos {
                x = 2 * x + self.base();
            }
            *z = x;
        }
    }
    pub fn accept(&mut self, ratio: Ratio) -> bool {
        let (limit, all) = ratio.threshold();
        (self.word() < limit) | all
    }
}

// Signed Q192 in two's complement. Divide *after* each complete dot
// product. Divisors, shifts and iteration counts depend on public sizes.
pub struct Ratio(U256);
const UNIT: U256 = U256::from_words([0, 0, 0, 1]);
fn fixed_mul(a: U256, b: U256) -> U256 {
    U256::shr_vartime_wide(a.mul_wide(&b), 192).0
}
impl Ratio {
    // Starts at ln M = num / den. With variance alpha^2 |shift|^2 the bound
    // 12 / alpha + 1 / (2 alpha^2) covers all but the 2^-103 tail of <z, shift>.
    pub fn new(num: u64, den: u64) -> Self {
        assert!(den != 0 && num / den < 64);
        Self(
            UNIT.wrapping_mul(&U256::from(num))
                .wrapping_div(&U256::from(den)),
        )
    }
    pub fn add(&mut self, z: &[i64], shift: &[i64], sigma: Width) {
        assert_eq!(z.len(), shift.len());
        let mut num = 0i128;
        for (&x, &v) in z.iter().zip(shift) {
            let v = i128::from(v);
            num = num
                .checked_add(v.checked_mul(2 * i128::from(x) - v).unwrap())
                .unwrap();
        }
        let sign = Choice::from((num < 0) as u8);
        let abs = U512::from_u128(num.unsigned_abs()).shl_vartime(192);
        let term = abs.wrapping_div(&U512::from_u128(2 * sigma.0)).split().1;
        self.0 = self
            .0
            .wrapping_add(&U256::conditional_select(&term, &term.wrapping_neg(), sign));
    }
    fn threshold(self) -> (u128, bool) {
        // exp(-x) for 0 <= x < 89. Above 89 the Q128 threshold is zero.
        // Reduce by 1024, evaluate 40 Taylor terms in reverse and square
        // ten times. Guard bits survive both the polynomial and squarings.
        let nonneg = self.0.ct_lt(&U256::ONE.shl_vartime(255));
        let small = self.0.ct_lt(&UNIT.wrapping_mul(&U256::from(89u64)));
        let x = U256::conditional_select(&U256::ZERO, &self.0, small).shr_vartime(10);
        let mut p = UNIT;
        for i in (1u64..=40).rev() {
            p = UNIT.wrapping_sub(&fixed_mul(x, p).wrapping_div(&U256::from(i)));
        }
        for _ in 0..10 {
            p = fixed_mul(p, p);
        }
        let y = U256::conditional_select(&U256::ZERO, &p, small);
        let limbs = y.as_words();
        (
            limbs[1] as u128 | ((limbs[2] as u128) << 64),
            bool::from(!nonneg) | (limbs[3] != 0),
        )
    }
}
#[no_mangle]
unsafe extern "C" fn spark_seed(out: *mut u8) {
    std::ptr::copy_nonoverlapping(entropy().as_ptr(), out, 32);
}

// Called only on the prover's buffers, one independent stream per stripe.
// The cap derives the public schedule and its exact variance from the shape.
#[no_mangle]
unsafe extern "C" fn spark_noise(
    out: *mut i64,
    n: usize,
    threes: u32,
    twos: u32,
    seed: *const [u8; 32],
) {
    let dst = std::slice::from_raw_parts_mut(out, n);
    Masks::with_seed(&*seed).fill_convolved(dst, threes, twos);
}

#[no_mangle]
unsafe extern "C" fn spark_accept(
    z: *const i64,
    shift: *const i64,
    n: usize,
    variance: u64,
    log_m_num: u64,
    log_m_den: u64,
) -> bool {
    let mut ratio = Ratio::new(log_m_num, log_m_den);
    ratio.add(
        std::slice::from_raw_parts(z, n),
        std::slice::from_raw_parts(shift, n),
        Width(u128::from(variance)),
    );
    Masks::new().accept(ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn table_and_rejection() {
        assert!(WEIGHTS.windows(2).all(|x| x[0] >= x[1]));
        assert_eq!(WEIGHTS[111], 0);
        assert_eq!(
            Ratio::new(289, 288).threshold(),
            (124748977931616604560320392510944734677, false)
        );
        assert_eq!(Ratio(UNIT.wrapping_neg()).threshold(), (0, true));
        assert_eq!(
            Ratio(UNIT.wrapping_mul(&U256::from(89u64))).threshold(),
            (0, false)
        );
        let mut a = Ratio::new(289, 288);
        a.add(&[10], &[2], Width::BASE);
        assert_eq!(
            a.threshold(),
            (94165468850436937569743147340904151261, false)
        );
    }
    // The mixed schedule has the variance of its recurrence, and its radix-three
    // prefix is the same stream as the single-radix sampler.
    #[test]
    fn mixed_radix_schedule() {
        let seed = [91; 32];
        let (mut a, mut b) = (vec![0; 4096], vec![0; 4096]);
        Masks::with_seed(&seed).fill_convolved(&mut a, 3, 0);
        Masks::with_seed(&seed).fill_discrete_gaussian(&mut b, Width(64 * (9 * 9 * 9 + 9 * 9 + 9 + 1)));
        assert_eq!(a, b);
        let mut x = vec![0i64; 1 << 18];
        Masks::with_seed(&seed).fill_convolved(&mut x, 2, 3);
        let variance = ((64 * 9 + 64) * 9 + 64) as f64;
        let variance = ((variance * 4. + 64.) * 4. + 64.) * 4. + 64.;
        let n = x.len() as f64;
        let mean = x.iter().sum::<i64>() as f64 / n;
        let second = x.iter().map(|&v| (v * v) as f64).sum::<f64>() / n;
        // Six standard errors of each estimate.
        assert!(mean.abs() < 6. * (variance / n).sqrt());
        assert!((second / variance - 1.).abs() < 6. * (2. / n).sqrt());
    }
}

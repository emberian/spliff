//! Rice bitstream codec with a bounded unary quotient.

use alloc::vec::Vec;

use crate::field::{transform_ring60, Ring60, P60, PM60_D, PM60_RANK};

/// Experimental parameter sets. The tag selects the entire parameter tuple.
/// Direct and folded receipts all end in a single opening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum TerminalProfile {
    CompactZk = 1,
    #[default]
    ZeroAbortZk = 2,
    StatisticalLhlZk = 3,
    /// Same parameters as StatisticalLhlZk, with a distinct legacy wire tag.
    StatisticalLhlZk72 = 4,
}

impl TerminalProfile {
    pub fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::CompactZk),
            2 => Some(Self::ZeroAbortZk),
            3 => Some(Self::StatisticalLhlZk),
            4 => Some(Self::StatisticalLhlZk72),
            _ => None,
        }
    }
    pub const fn rank(self) -> usize {
        match self {
            Self::CompactZk => 22,
            Self::ZeroAbortZk => 24,
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 => 26,
        }
    }
    pub const fn secret_rings(self) -> usize {
        match self {
            Self::CompactZk => 24,
            Self::ZeroAbortZk => 26,
            // Both statistical tags use the same three-tie salt budget.
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 => 78,
        }
    }
    pub const fn rice(self, columns: u8) -> u32 {
        // A PCS leaf includes the digit vector and low root digits.
        // Both folded families share one response width for every profile.
        if matches!(columns, 3 | 5) {
            return 26;
        }
        match self {
            Self::CompactZk => 24,
            Self::ZeroAbortZk => 25,
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 => 26,
        }
    }
}

pub const DEFAULT_RICE_K: u32 = TerminalProfile::ZeroAbortZk.rice(1);
pub const DROP_T: u32 = 18;

/// Round in coefficient order, with the last interval wrapping to zero.
/// Since q = 2^60 - 399, the wrapped residual is still at most half a step.
pub fn high_bits(x: u64, drop: u32) -> u64 {
    ((x + (1 << (drop - 1))) >> drop) & ((1 << (60 - drop)) - 1)
}

/// Wire roots are 42-bit indices. Multiplication requires decompression
/// before the forward transform. Rounding slot values would amplify error.
pub fn compress_root(mut slots: Ring60) -> Ring60 {
    transform_ring60(&mut slots, true);
    slots.map(|x| high_bits(x, DROP_T))
}

pub fn expand_root(high: &Ring60) -> Ring60 {
    let mut coeff = high.map(|x| x << DROP_T);
    transform_ring60(&mut coeff, false);
    coeff
}

pub fn centered(x: u64) -> i64 {
    x as i64 - (x > P60 / 2) as i64 * P60 as i64
}

/// Each of the 128 bits is used once, in little-endian order.
pub fn mod4_label(digest: &[u8; 32]) -> [i8; PM60_D] {
    core::array::from_fn(|i| ((digest[i / 4] >> (2 * (i % 4))) & 3) as i8)
}

/// Uniform 4-bit mod-4 lift (`|c_j| <= 31`, `32` bytes) across every profile so
/// every 2-fork difference satisfies `||c - c'||_inf <= 62 <= 63`, strictly within
/// `Spliff.SingleRingZeroBridge.p60_lyubashevsky_seiler`.
pub fn pack_lift(_profile: TerminalProfile, c: &[i8; PM60_D]) -> Option<Vec<u8>> {
    let mut out = alloc::vec![0; 32];
    for (i, &v) in c.iter().enumerate() {
        if v.unsigned_abs() > 31 {
            return None;
        }
        out[i / 2] |= ((v >> 2) as u8 & 15) << (4 * (i % 2));
    }
    Some(out)
}

pub fn unpack_lift<'a>(
    _profile: TerminalProfile,
    digest: &[u8; 32],
    bytes: &'a [u8],
) -> Option<([i8; PM60_D], &'a [u8])> {
    let (lift, rest) = bytes.split_at_checked(32)?;
    let mut c = mod4_label(digest);
    for (i, v) in c.iter_mut().enumerate() {
        let h = (lift[i / 2] >> (4 * (i % 2))) & 15;
        let sign = h >> 3;
        *v += ((h as i8) - 16 * sign as i8) * 4;
        if *v == -32 {
            return None;
        }
    }
    Some((c, rest))
}

/// Given the unrounded verifier image, the common cases are its nearest
/// bin and its runner-up. A sorted list of exceptional carries handles
/// larger Gaussian errors without silently clipping or restarting.
fn adjacent(x: u64, high: u64, drop: u32) -> i64 {
    if centered(crate::field::sub60(x, high << drop)) >= 0 {
        1
    } else {
        -1
    }
}

const _: () = assert!(PM60_RANK * PM60_D <= 1 << 11); // 11-bit exception index

pub fn pack_hint(base: &[Ring60], target: &[Ring60], drop: u32) -> Option<Vec<u8>> {
    if base.len() != target.len() || base.len() > PM60_RANK {
        return None;
    }
    let count = base.len() * 8;
    let mut hint = alloc::vec![0; count+2];
    let bins = 1i64 << (60 - drop);
    for (i, (&x, &w)) in base
        .iter()
        .flatten()
        .zip(target.iter().flatten())
        .enumerate()
    {
        let h = high_bits(x, drop);
        let d = ((w as i64 - h as i64 + bins / 2) & (bins - 1)) - bins / 2;
        if d == 0 {
            continue;
        }
        if d == adjacent(x, h, drop) {
            hint[i / 8] |= 1 << (i % 8);
        } else {
            if !(-16..16).contains(&d) {
                return None;
            }
            let entry = (i as u16) | ((d as u16) << 11);
            hint.extend(entry.to_le_bytes());
        }
    }
    let n = ((hint.len() - count - 2) / 2) as u16;
    hint[count..count + 2].copy_from_slice(&n.to_le_bytes());
    Some(hint)
}

pub fn split_hint(bytes: &[u8], rank: usize) -> Option<(&[u8], &[u8])> {
    if rank > PM60_RANK {
        return None;
    }
    let n = rank * 8;
    let count = u16::from_le_bytes(bytes.get(n..n + 2)?.try_into().ok()?) as usize;
    if count > rank * PM60_D {
        return None;
    }
    bytes.split_at_checked(n + 2 + count * 2)
}

/// Replace each coefficient by the recovered high bits, accumulating
/// ||round(w) - (A z1 - c 2^18 T1)||² with a centered reduction modulo q.
/// Reducing this difference modulo the bin width would erase the carries.
pub fn use_hint(base: &mut [Ring60], hint: &[u8], drop: u32) -> Option<u128> {
    if !split_hint(hint, base.len())?.1.is_empty() {
        return None;
    }
    let mut exceptions = hint[base.len() * 8 + 2..]
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .peekable();
    let mut norm = 0u128;
    let mask = (1u64 << (60 - drop)) - 1;
    for (i, x) in base.iter_mut().flatten().enumerate() {
        let h = high_bits(*x, drop);
        let bit = (hint[i / 8] >> (i % 8)) & 1;
        let d = if exceptions
            .peek()
            .is_some_and(|&v| usize::from(v & 2047) == i)
        {
            let d = i64::from((exceptions.next()? as i16) >> 11);
            if bit != 0 || d == 0 || d == adjacent(*x, h, drop) {
                return None;
            }
            d
        } else {
            i64::from(bit) * adjacent(*x, h, drop)
        };
        let w = (h as i64 + d) as u64 & mask;
        let z = centered(crate::field::sub60(w << drop, *x));
        norm += crate::field::wide_mul(z.unsigned_abs(), z.unsigned_abs());
        *x = w;
    }
    exceptions.next().is_none().then_some(norm)
}

pub const MAX_UNARY_Q: u32 = 24;

/// ZigZag + `k`-bit remainder + unary quotient Rice encoder with strict zero tail padding.
pub fn rice_pack(coords: &[i64], k: u32) -> Option<Vec<u8>> {
    if k >= 64 {
        return None;
    }
    let mut out = Vec::with_capacity(coords.len().checked_mul(k as usize + 2)?.div_ceil(8));
    let mut acc: u128 = 0;
    let mut bits: u32 = 0;
    let low_mask: u64 = (1u64 << k) - 1;
    for &x in coords {
        let zz = ((x << 1) ^ (x >> 63)) as u64;
        let lo = zz & low_mask;
        let q = zz >> k;
        if q > u64::from(MAX_UNARY_Q) {
            return None;
        }
        acc |= (lo as u128) << bits;
        bits += k;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
        // `q` ones followed by one zero bit
        let unary: u128 = if q == 0 { 0 } else { (1u128 << q) - 1 };
        acc |= unary << bits;
        bits += q as u32 + 1;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push(acc as u8);
    }
    Some(out)
}

/// Fast `trailing_zeros()` Rice decoder checking exact length, zero padding, `l_inf`, and `l_2^2`.
pub fn rice_unpack(
    bytes: &[u8],
    count: usize,
    k: u32,
    max_abs: i64,
    max_norm_sq: u128,
) -> Option<Vec<i64>> {
    rice_unpack_with_norm(bytes, count, k, max_abs, max_norm_sq).map(|(coords, _)| coords)
}

/// Carry the checked partial norm into the omitted-error check.
pub fn rice_unpack_with_norm(
    mut bytes: &[u8],
    count: usize,
    k: u32,
    max_abs: i64,
    max_norm_sq: u128,
) -> Option<(Vec<i64>, u128)> {
    if k >= 64 || max_abs < 0 || count.checked_mul(k as usize + 1)?.div_ceil(8) > bytes.len() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    let mut skip = 0u32;
    let low_mask = (1u64 << k) - 1;
    let mut norm_sq = 0u128;

    for _ in 0..count {
        let (lo, q) = if k <= 32 && bytes.len() >= 8 {
            // One unaligned word covers the entire code even with seven
            // pending bits: 7 + 32 + MAX_UNARY_Q + 1 = 64.
            let w = u64::from_le_bytes(bytes[..8].try_into().ok()?) >> skip;
            (w & low_mask, (!(w >> k)).trailing_zeros())
        } else {
            // Larger k or the last few bytes. Zero extension is only for
            // lookahead: the unary terminator must be in the input.
            let n = bytes.len().min(12);
            let mut window = [0; 16];
            window[..n].copy_from_slice(&bytes[..n]);
            // The low bits span at most nine bytes. The unary run
            // starts at bit <= 70 and needs at most 25 further bits.
            let lo = u64::from_le_bytes(window[..8].try_into().ok()?);
            let w = if skip == 0 {
                lo
            } else {
                (lo >> skip) | (u64::from(window[8]) << (64 - skip))
            };
            let start = (skip + k) as usize;
            let tail = u32::from_le_bytes(window[start / 8..][..4].try_into().ok()?);
            let q = (!(tail >> (start & 7))).trailing_zeros();
            if skip + k + q + 1 > 8 * n as u32 || u64::from(q) > u64::MAX >> k {
                return None;
            }
            (w & low_mask, q)
        };
        let used = skip + k + q + 1;
        let zz = lo | ((q as u64) << k);
        let x = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
        if (q > MAX_UNARY_Q) | (x.unsigned_abs() > max_abs as u64) {
            return None;
        }
        bytes = &bytes[(used / 8) as usize..];
        skip = used & 7;
        let abs = x.unsigned_abs();
        norm_sq = norm_sq.checked_add(crate::field::wide_mul(abs, abs))?;
        out.push(x);
    }

    let padded = if skip == 0 {
        bytes.is_empty()
    } else {
        bytes.len() == 1 && bytes[0] >> skip == 0
    };
    (padded && norm_sq <= max_norm_sq).then_some((out, norm_sq))
}

/// Bucketed cumulative distribution table with a within-bucket rejection
/// correction. This sampler is variable time. Use a fresh secret XOF stream
/// for every proof, independent of the public transcript.
#[cfg(feature = "std")]
pub struct DiscreteGaussian {
    cdf: [f64; 192],
    sigma: f64,
    bucket: u64,
    stream: blake3::OutputReader,
    entropy: [u8; 4096],
    pos: usize,
}

#[cfg(feature = "std")]
impl DiscreteGaussian {
    /// A power-of-two sigma, with 16 buckets per standard deviation.
    pub fn new(log_sigma: u32, stream: blake3::OutputReader) -> Option<Self> {
        if !(4..=52).contains(&log_sigma) {
            return None;
        }
        let mut total = 0.0;
        let mut cdf = core::array::from_fn(|i| {
            total += (-0.5 * (i * i) as f64 / 256.0).exp();
            total
        });
        for p in &mut cdf {
            *p /= total;
        }
        Some(Self {
            cdf,
            sigma: (1u64 << log_sigma) as f64,
            bucket: 1 << (log_sigma - 4),
            stream,
            entropy: [0; 4096],
            pos: 4096,
        })
    }
    fn word(&mut self) -> u64 {
        if self.pos == self.entropy.len() {
            self.stream.fill(&mut self.entropy);
            self.pos = 0;
        }
        self.pos += 8;
        u64::from_le_bytes(self.entropy[self.pos - 8..self.pos].try_into().unwrap())
    }
    pub fn unit(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn sample(&mut self) -> i64 {
        loop {
            let u = self.unit();
            let j = self.cdf.partition_point(|&p| p <= u);
            let bits = self.word();
            let x = j as u64 * self.bucket + (bits & (self.bucket - 1));
            let t = x as f64 / self.sigma;
            let accept = if x == 0 {
                0.5
            } else {
                (0.5 * ((j * j) as f64 / 256.0 - t * t)).exp()
            };
            if self.unit() < accept {
                return if bits >> 63 == 0 {
                    x as i64
                } else {
                    -(x as i64)
                };
            }
        }
    }

    /// Fixed-work discretized Gaussian for the terminal. Choose a uniform
    /// residue modulo sigma/4, then draw along that progression. Its mass
    /// is 4 sqrt(2 pi) up to Poisson terms starting at exp(-32 pi^2).
    /// The Q63 recurrence and 64-bit threshold introduce rounding error.
    /// There are no secret-indexed table lookups or rejection loops.
    pub fn sample_fixed(&mut self) -> i64 {
        self.fixed_batch::<1>()[0]
    }

    /// Interleave four independent recurrence chains. Consumes the same
    /// two consecutive stream words per draw as repeated sample_fixed().
    pub fn fill_fixed(&mut self, dst: &mut [i64]) {
        let (groups, tail) = dst.as_chunks_mut::<4>();
        for group in groups {
            *group = self.fixed_batch();
        }
        for sample in tail {
            *sample = self.sample_fixed();
        }
    }

    fn fixed_batch<const N: usize>(&mut self) -> [i64; N] {
        const ONE: u64 = 1 << 63;
        const DECAY: u64 = 8664556174609911609; // exp(-1/16) in Q63
        const MASS: u64 = 11559782567510551730; // 4 sqrt(2 pi) in Q60
        #[inline]
        const fn mul(x: u64, y: u64) -> u64 {
            ((x as u128 * y as u128 + (1 << 62)) >> 63) as u64
        }
        // Horner series for exp(-x) with 0 <= x <= 3/32.
        fn exp_neg(x: u64) -> u64 {
            let mut acc = ONE;
            for i in (1..=12).rev() {
                acc = ONE - mul(x, acc) / i;
            }
            acc
        }
        let step = self.bucket * 4;

        // Even starting both factors at their maximal Q63 value, the
        // rounded recurrence reaches weight zero after 39 updates.
        const STEPS: usize = 39;
        // This is an upper bound by monotonicity of rounded unsigned
        // multiplication. Zero is absorbing, so the old steps 39..48
        // cannot change the sampled interval.
        const _: () = {
            let (mut w, mut r) = (ONE, ONE);
            let mut j = 0;
            while j < STEPS {
                w = mul(w, r);
                r = mul(r, DECAY);
                j += 1;
            }
            assert!(w == 0);
        };
        // The ratio starts at exp(-x) with x >= 1/32 and stays below
        // ONE, so it can be doubled exactly. Round the high half using
        // the top bit of the low half, as in mul(a,b).
        #[inline(always)]
        fn advance(a: u64, b: u64) -> u64 {
            let p = u128::from(a) * u128::from(b << 1);
            (p >> 64) as u64 + ((p as u64) >> 63)
        }
        let inputs: [_; N] = core::array::from_fn(|_| {
            let residue = self.word() & (step - 1);
            let u = (u128::from(self.word()) * u128::from(MASS)) >> 61;
            (residue, u as i128)
        });
        let t = inputs.map(|(r, _)| r << (63 - step.ilog2()));
        let mut remaining = inputs.map(|(_, u)| u);
        let mut selected = [0i64; N];
        for (offset, direction) in [(t, 1i64), (t.map(|v| ONE - v), -1)] {
            let mut weight = offset.map(|x| exp_neg(mul(x, x) >> 5));
            let mut ratio = offset.map(|x| exp_neg((ONE >> 5) + (x >> 4)));
            // Count completed intervals. After crossing u, every
            // subsequent subtraction contributes -1. If the first
            // direction already crossed, ignore the second entirely.
            let eligible = remaining.map(|v| v >= 0);
            let mut count = [STEPS as i64; N];
            for _ in 0..STEPS {
                for i in 0..N {
                    remaining[i] -= i128::from(weight[i]);
                    count[i] += (remaining[i] >> 127) as i64;
                    weight[i] = advance(weight[i], ratio[i]);
                    ratio[i] = advance(ratio[i], DECAY);
                }
            }
            for i in 0..N {
                let index = direction * count[i] - i64::from(direction < 0);
                selected[i] |= index & -i64::from(eligible[i] & (count[i] < STEPS as i64));
            }
        }
        core::array::from_fn(|i| inputs[i].0 as i64 + selected[i] * step as i64)
    }

    /// -log(U) in Q62. Normalize the random word to [1/2,1) and
    /// evaluate 2 atanh((1-u)/(1+u)) with a fixed number of terms.
    pub fn neg_log_q62(&mut self) -> u128 {
        const ONE: u128 = 1 << 62;
        const LN2: u128 = 3196577161300663914;
        let word = self.word();
        let n = word.leading_zeros();
        let u = (u128::from(word) << n) >> 2;
        let u = u + u128::from(word == 0) * ONE;
        let x = ((ONE - u) << 62) / (ONE + u);
        let x2 = (x * x) >> 62;
        let mut power = x;
        let mut sum = 0;
        for i in 0..21 {
            sum += power / (2 * i + 1);
            power = (power * x2) >> 62;
        }
        u128::from(n) * LN2 + 2 * sum
    }

    /// Gaussian rejection for z=y+shift. Check the shift with integers
    /// before evaluating the likelihood ratio.
    pub fn accept(&mut self, shift_sq: u128, delta: i128) -> bool {
        let variance = self.sigma * self.sigma;
        shift_sq <= (variance as u128) / 144
            && self.unit() < ((delta as f64) / (2.0 * variance) - 1.5).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rice_tail_crosses_word_boundary() {
        for k in 0..64 {
            // Include the longest legal unary run that still fits u64.
            let q = u64::from(MAX_UNARY_Q).min(u64::MAX >> k);
            let z = (q << k) | ((1u64 << k) - 1);
            let x = ((z >> 1) as i64) ^ -((z & 1) as i64);
            for pad in 0..8 {
                let mut data = alloc::vec![0; pad];
                data.push(if x == i64::MIN { i64::MAX } else { x });
                let bytes = rice_pack(&data, k).unwrap();
                assert_eq!(
                    rice_unpack(&bytes, data.len(), k, i64::MAX, u128::MAX),
                    Some(data.clone())
                );
                assert!(rice_unpack(
                    &bytes[..bytes.len() - 1],
                    data.len(),
                    k,
                    i64::MAX,
                    u128::MAX
                )
                .is_none());
            }
        }
    }

    #[test]
    fn rice_is_canonical() {
        for k in [0, 1, 12, 36, 59, 63] {
            let input = [0, 1, -1, 9, -9];
            let mut b = rice_pack(&input, k).unwrap();
            assert_eq!(rice_unpack(&b, 5, k, 9, 164).unwrap(), input);
            assert_eq!(rice_unpack(&b, 5, k, 9, 163), None);
            assert_eq!(rice_unpack(&b, 5, k, 8, 164), None);
            b.push(0);
            assert_eq!(rice_unpack(&b, 5, k, 9, 164), None);
        }
        assert_eq!(rice_unpack(&[0x80], 1, 0, 100, 999), None);
        assert_eq!(rice_pack(&[i64::MIN], 0), None);
        assert_eq!(rice_pack(&[0], 64), None);
        assert_eq!(rice_unpack(&[], usize::MAX, 0, 0, 0), None);
    }

    #[cfg(feature = "std")]
    #[test]
    fn fixed_batches_match_full_interval_scan() {
        // Original Q63 recurrence and 48 intervals in each direction.
        fn reference(g: &mut DiscreteGaussian) -> i64 {
            const ONE: u64 = 1 << 63;
            const DECAY: u64 = 8664556174609911609; // exp(-1/16) in Q63
            const MASS: u64 = 11559782567510551730; // 4 sqrt(2 pi) in Q60
            #[inline]
            fn mul(x: u64, y: u64) -> u64 {
                ((u128::from(x) * u128::from(y) + (1 << 62)) >> 63) as u64
            }
            // Horner series for exp(-x) with 0 <= x <= 3/32.
            fn exp_neg(x: u64) -> u64 {
                let mut acc = ONE;
                for i in (1..=12).rev() {
                    acc = ONE - mul(x, acc) / i;
                }
                acc
            }
            let step = g.bucket * 4;
            let residue = g.word() & (step - 1);
            let u = (u128::from(g.word()) * u128::from(MASS)) >> 61;
            let t = residue << (63 - step.ilog2());
            let mut cumulative = 0u128;
            let mut selected = 0i64;
            for (offset, direction) in [(t, 1i64), (ONE - t, -1)] {
                let mut weight = exp_neg(mul(offset, offset) >> 5);
                let mut ratio = exp_neg((ONE >> 5) + (offset >> 4));
                for j in 0..48 {
                    let next = cumulative + u128::from(weight);
                    let index = direction * j - i64::from(direction < 0);
                    selected |= -i64::from((cumulative <= u) & (u < next)) & index;
                    cumulative = next;
                    weight = mul(weight, ratio);
                    ratio = mul(ratio, DECAY);
                }
            }
            residue as i64 + selected * step as i64
        }

        for k in [4, 16, 24, 25, 26, 29, 30, 52] {
            let make = || {
                DiscreteGaussian::new(k, blake3::Hasher::new_keyed(&[k as u8; 32]).finalize_xof())
                    .unwrap()
            };
            let (mut scalar, mut batch) = (make(), make());
            for n in [1, 2, 3, 4, 5, 511, 2048] {
                let mut values = alloc::vec![0;n];
                batch.fill_fixed(&mut values);
                for v in values {
                    assert_eq!(v, reference(&mut scalar));
                }
                assert_eq!(scalar.word(), batch.word());
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn fixed_sampler_and_log() {
        let mut g =
            DiscreteGaussian::new(16, blake3::Hasher::new_keyed(&[5; 32]).finalize_xof()).unwrap();
        let mut reference =
            DiscreteGaussian::new(16, blake3::Hasher::new_keyed(&[5; 32]).finalize_xof()).unwrap();
        for _ in 0..256 {
            let word = reference.word();
            let expected = -((word as f64) / (1u128 << 64) as f64).ln();
            assert!((g.neg_log_q62() as f64 / (1u64 << 62) as f64 - expected).abs() < 2e-15);
        }
        let mut mean = 0.;
        let mut variance = 0.;
        for _ in 0..8192 {
            let v = g.sample_fixed() as f64 / 65536.;
            mean += v;
            variance += v * v;
        }
        assert!(mean.abs() / 8192. < 0.05);
        assert!((0.95..1.05).contains(&(variance / 8192.)));
    }

    #[cfg(feature = "std")]
    #[test]
    fn bucket_sampler_and_shift_limit() {
        let mut g =
            DiscreteGaussian::new(12, blake3::Hasher::new_keyed(&[4; 32]).finalize_xof()).unwrap();
        let mut sum = 0i64;
        let mut norm = 0i64;
        for _ in 0..32768 {
            let v = g.sample();
            sum += v;
            norm += v * v;
        }
        assert!(sum.abs() < 4096 * 1024);
        assert!((0.95..1.05).contains(&(norm as f64 / (32768. * 4096. * 4096.))));
        assert!(!g.accept((1 << 24) / 144 + 1, 0));
    }
}

#[cfg(test)]
mod opening_tests {
    use super::*;
    use crate::field::{sub60, transform_ring60};
    use TerminalProfile::*;
    #[test]
    fn signed_lifts_and_malformed_minimum() {
        for profile in [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72] {
            for c in -31..=31 {
                let digest = [((c & 3) as u8) * 85; 32];
                let packed = pack_lift(profile, &[c; 64]).unwrap();
                assert_eq!(packed.len(), 32);
                assert_eq!(unpack_lift(profile, &digest, &packed).unwrap().0, [c; 64]);
                assert!(unpack_lift(profile, &digest, &packed[1..]).is_none());
            }
            assert!(pack_lift(profile, &[-32; 64]).is_none());
            assert!(pack_lift(profile, &[32; 64]).is_none());
            assert!(unpack_lift(profile, &[0; 32], &[0x88; 32]).is_none());
        }
    }
    #[test]
    fn root_and_hint_wrap_in_coefficient_order() {
        let values = [
            0,
            1,
            1 << 17,
            (1 << 17) - 1,
            P60 - 1,
            P60 - (1 << 17),
            P60 - (1 << 17) - 1,
        ];
        let mut slots = core::array::from_fn(|i| values[i % values.len()]);
        let coeff = slots;
        transform_ring60(&mut slots, false);
        let mut decoded = expand_root(&compress_root(slots));
        transform_ring60(&mut decoded, true);
        for (x, y) in coeff.into_iter().zip(decoded) {
            assert!(centered(sub60(x, y)).abs() <= 1 << 17);
        }
        let drop = 26;
        let mut base = [[0; 64]];
        base[0][1] = P60 - 1;
        base[0][2] = (1 << drop) - 1;
        let mut target = [[0; 64]];
        target[0][0] = (1 << (60 - drop)) - 1;
        target[0][1] = 1;
        target[0][2] = 2;
        target[0][3] = 1;
        let mut hint = pack_hint(&base, &target, drop).unwrap();
        let expected = base[0]
            .iter()
            .zip(target[0])
            .map(|(&x, y)| i128::from(centered(sub60(y << drop, x))).pow(2) as u128)
            .sum();
        let mut recovered = base;
        assert_eq!(use_hint(&mut recovered, &hint, drop), Some(expected));
        assert_eq!(recovered, target);
        hint[0] |= 1;
        assert_eq!(use_hint(&mut base, &hint, drop), None);
        hint[0] &= !1;
        hint[10..12].copy_from_slice(&(1u16 << 11).to_le_bytes());
        assert_eq!(use_hint(&mut base, &hint, drop), None);
    }
}

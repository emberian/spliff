//! Rice bitstream codec with a bounded unary quotient.

use alloc::vec::Vec;
#[cfg(feature = "std")]
use zeroize::Zeroizing;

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
    /// Three-party co-SPLIFF direct receipts only. Rejection-sampled
    /// response of three summed Gaussians, statistically hidden root.
    /// The ordinary parser and `from_tag` do not accept this tag.
    CoSpliffZk = 5,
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
    /// The three-party tag, parsed only by the co-SPLIFF entry points.
    pub fn from_co_spliff_tag(tag: u8) -> Option<Self> {
        (tag == Self::CoSpliffZk as u8).then_some(Self::CoSpliffZk)
    }
    pub const fn rank(self) -> usize {
        match self {
            Self::CompactZk => 22,
            Self::ZeroAbortZk => 24,
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 | Self::CoSpliffZk => 26,
        }
    }
    pub const fn secret_rings(self) -> usize {
        match self {
            Self::CompactZk => 24,
            Self::ZeroAbortZk => 26,
            // Both statistical tags use the same three-tie salt budget.
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 => 78,
            // Free rings only: they enter the root and no published
            // relation. Tie masks and Libra pads are counted separately.
            Self::CoSpliffZk => 109,
        }
    }
    pub const fn rice(self, columns: u8) -> u32 {
        // This exponent also sets the Whiteout sampler width. Its norm
        // check includes folded digits, blind bank and error, even when
        // the LogUp leaf needs only one column.
        if matches!(columns, 3 | 5) {
            return 26;
        }
        match self {
            Self::CompactZk => 24,
            Self::ZeroAbortZk => 25,
            Self::StatisticalLhlZk | Self::StatisticalLhlZk72 => 26,
            // Three parties each add a Gaussian of width 2^29.
            Self::CoSpliffZk => 30,
        }
    }
}

pub const DROP_T: u32 = 18;

/// Round a canonical coefficient, dropping 1 to 60 low bits.
/// Since q = 2^60 - 399, the wrapped residual is still at most half a step.
pub fn high_bits(x: u64, drop: u32) -> u64 {
    assert!((1..=60).contains(&drop));
    ((x + (1 << (drop - 1))) >> drop) & ((1 << (60 - drop)) - 1)
}

/// Wire roots are 42-bit indices. Multiplication requires decompression
/// before the forward transform. Rounding slot values would amplify error.
pub fn compress_root(mut slots: Ring60) -> Ring60 {
    transform_ring60(&mut slots, true);
    slots.map(|x| high_bits(x, DROP_T))
}

/// Expand the 42-bit coefficient indices produced by `compress_root` or the wire reader.
pub fn expand_root(high: &Ring60) -> Ring60 {
    let mut coeff = high.map(|x| x << DROP_T);
    transform_ring60(&mut coeff, false);
    coeff
}

pub fn centered(x: u64) -> i64 {
    x as i64 - (x > P60 / 2) as i64 * P60 as i64
}

/// Use the first 128 digest bits in little-endian order.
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

// Rounding up gives a negative residual, even when the index wraps to
// zero. For a single bin the sign is determined by the field midpoint.
fn adjacent(x: u64, drop: u32) -> i64 {
    let negative = if drop == 60 {
        x > P60 / 2
    } else {
        (x >> (drop - 1)) & 1 != 0
    };
    1 - 2 * i64::from(negative)
}

fn hint_delta(w: u64, h: u64, bins: i64) -> i64 {
    ((w as i64 - h as i64 + bins / 2) & (bins - 1)) - bins / 2
}

const _: () = assert!(PM60_RANK * PM60_D <= 1 << 11); // 11-bit exception index

pub fn pack_hint(base: &[Ring60], target: &[Ring60], drop: u32) -> Option<Vec<u8>> {
    if !(1..=60).contains(&drop) || base.len() != target.len() || base.len() > PM60_RANK {
        return None;
    }
    let count = base.len() * 8;
    let mut hint = alloc::vec![0; count + 2];
    let bins = 1i64 << (60 - drop);
    for (i, (&x, &w)) in base
        .iter()
        .flatten()
        .zip(target.iter().flatten())
        .enumerate()
    {
        if x >= P60 || w >= bins as u64 {
            return None;
        }
        let h = high_bits(x, drop);
        let d = hint_delta(w, h, bins);
        if d == 0 {
            continue;
        }
        if d == adjacent(x, drop) {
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
    if !(1..=60).contains(&drop) || !split_hint(hint, base.len())?.1.is_empty() {
        return None;
    }
    let mut exceptions = hint[base.len() * 8 + 2..]
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes);
    let mut next = exceptions.next();
    let mut norm = 0u128;
    let mask = (1u64 << (60 - drop)) - 1;
    for (i, x) in base.iter_mut().flatten().enumerate() {
        if *x >= P60 {
            return None;
        }
        let h = high_bits(*x, drop);
        let bit = (hint[i / 8] >> (i % 8)) & 1;
        let d = if let Some(entry) = next.filter(|&v| usize::from(v & 2047) == i) {
            next = exceptions.next();
            let d = i64::from((entry as i16) >> 11);
            if bit != 0 || d == 0 || d == adjacent(*x, drop) {
                return None;
            }
            d
        } else {
            i64::from(bit) * adjacent(*x, drop)
        };
        let w = (h as i64 + d) as u64 & mask;
        // With fewer than 32 bins, distinct signed five-bit deltas can
        // encode the same target. Accept only the encoder's representative.
        if mask < 31 && hint_delta(w, h, (mask + 1) as i64) != d {
            return None;
        }
        let z = centered(crate::field::sub60(crate::field::canon60(w << drop), *x));
        norm = norm.checked_add(crate::field::wide_mul(z.unsigned_abs(), z.unsigned_abs()))?;
        *x = w;
    }
    next.is_none().then_some(norm)
}

pub const MAX_UNARY_Q: u32 = 24;

// The byte count can fit on a 32-bit target even when the bit count does not.
fn rice_bytes(count: usize, bits: u32) -> Option<usize> {
    let n = (count as u64).checked_mul(u64::from(bits))?;
    usize::try_from(n.div_ceil(8)).ok()
}

/// ZigZag + `k`-bit remainder + unary quotient Rice encoder with strict zero tail padding.
pub fn rice_pack(coords: &[i64], k: u32) -> Option<Vec<u8>> {
    if k >= 64 {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(rice_bytes(coords.len(), k + 3)?)
        .ok()?;
    let mut acc = 0u64;
    let mut bits: u32 = 0;
    // Each append has fewer than 64 bits, so a crossing always leaves
    // at least one bit of the new code in the word being flushed.
    let mut append = |code: u64, len: u32| {
        acc |= code << bits;
        bits += len;
        if bits >= 64 {
            out.extend_from_slice(&acc.to_le_bytes());
            bits -= 64;
            acc = code >> (len - bits);
        }
    };
    let low_mask: u64 = (1u64 << k) - 1;
    for &x in coords {
        let zz = ((x << 1) ^ (x >> 63)) as u64;
        let lo = zz & low_mask;
        let q = zz >> k;
        if q > u64::from(MAX_UNARY_Q) {
            return None;
        }
        let unary = (1u64 << q) - 1;
        if k + MAX_UNARY_Q + 1 < 64 {
            append(lo | (unary << k), k + q as u32 + 1);
        } else {
            append(lo, k);
            append(unary, q as u32 + 1);
        }
    }
    out.extend_from_slice(&acc.to_le_bytes()[..bits.div_ceil(8) as usize]);
    Some(out)
}

/// Word-at-a-time Rice decoder checking exact length, zero padding, `l_inf`, and `l_2^2`.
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
    if k >= 64 || max_abs < 0 || rice_bytes(count, k + 1)? > bytes.len() {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    let mut skip = 0u32;
    let low_mask = (1u64 << k) - 1;
    let mut norm_sq = 0u128;

    let mut push = |word: u64, q: u32| {
        let zz = (word & low_mask) | (u64::from(q) << k);
        let x = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
        let abs = x.unsigned_abs();
        if (q > MAX_UNARY_Q) | (abs > max_abs as u64) {
            return None;
        }
        // The usual response bound fits u32. A single i64.mul suffices
        // on Wasm, where a full widening product needs several multiplies.
        let square = if max_abs <= i64::from(u32::MAX) {
            u128::from(abs * abs)
        } else {
            crate::field::wide_mul(abs, abs)
        };
        norm_sq = norm_sq.checked_add(square)?;
        out.push(x);
        Some(())
    };

    // Load both words before decoding either value. Even at bit offset 7,
    // the first code ends by bit 64 and the pair by bit 121.
    let mut left = count;
    while k <= 32 && left >= 2 && bytes.len() >= 16 {
        let lo = u64::from_le_bytes(*bytes.first_chunk()?);
        let hi = u64::from_le_bytes(*bytes[8..].first_chunk()?);
        let first = lo >> skip;
        let q = (first >> k).trailing_ones();
        push(first, q)?;
        let next = skip + k + q + 1;
        // 1 <= next <= 64. Split the shift so even next == 64 is valid.
        let second = ((lo >> 1) >> (next - 1)) | (hi << (64 - next));
        let q = (second >> k).trailing_ones();
        push(second, q)?;
        let used = next + k + q + 1;
        bytes = &bytes[(used / 8) as usize..];
        skip = used & 7;
        left -= 2;
    }

    // Larger k or the last few bytes. Zero extension is only for
    // lookahead. The unary terminator must be in the input.
    for _ in 0..left {
        let n = bytes.len().min(12);
        let mut window = [0; 16];
        window[..n].copy_from_slice(&bytes[..n]);
        // The low bits span at most nine bytes. The unary run
        // starts at bit <= 70 and needs at most 25 further bits.
        let lo = u64::from_le_bytes(*window.first_chunk()?);
        let word = if skip == 0 {
            lo
        } else {
            (lo >> skip) | (u64::from(window[8]) << (64 - skip))
        };
        let start = (skip + k) as usize;
        let tail = u32::from_le_bytes(*window[start / 8..].first_chunk()?);
        let q = (tail >> (start & 7)).trailing_ones();
        let used = skip + k + q + 1;
        if used > 8 * n as u32 || u64::from(q) > u64::MAX >> k {
            return None;
        }
        push(word, q)?;
        bytes = &bytes[(used / 8) as usize..];
        skip = used & 7;
    }

    let padded = if skip == 0 {
        bytes.is_empty()
    } else {
        bytes.len() == 1 && bytes[0] >> skip == 0
    };
    (padded && norm_sq <= max_norm_sq).then_some((out, norm_sq))
}

/// Q127 arithmetic for the fixed-work Gaussian.
#[cfg(feature = "std")]
pub(crate) mod fixed {
    pub const ONE: u128 = 1 << 127;
    /// exp(-1/16) in Q127.
    pub const DECAY: u128 = 159832850265308889904695081996280803007;
    /// 4 sqrt(2 pi) in Q123, the mass of one progression in Q123 weights.
    pub const MASS: u128 = 106620175285298127452718589299709918091;
    /// exp(-50^2/32) < 2^-112: the dropped tail of either direction.
    pub const STEPS: usize = 50;

    /// floor(a b / 2^128).
    #[inline(always)]
    pub const fn mulhi(a: u128, b: u128) -> u128 {
        use crate::field::wide_mul;
        let (al, ah) = (a as u64, (a >> 64) as u64);
        let (bl, bh) = (b as u64, (b >> 64) as u64);
        // Fold one carry at a time. A 64-bit product plus a single
        // 64-bit limb fits in u128, so neither cross term can wrap.
        let m = wide_mul(ah, bl) + (wide_mul(al, bl) >> 64);
        let n = wide_mul(al, bh) + (m as u64 as u128);
        wide_mul(ah, bh) + (m >> 64) + (n >> 64)
    }

    /// Precomputed `ceil(2^128 / i)` for divisors `2..=22` (entries 0 and 1 unused).
    const RECIP: [u128; 23] = {
        let mut table = [0u128; 23];
        let mut i = 2u128;
        while i <= 22 {
            table[i as usize] = u128::MAX / i + 1;
            i += 1;
        }
        table
    };

    /// Horner series for exp(-x), 0 <= x <= 3/32 in Q127. The omitted
    /// term (3/32)^23/23! is below 2^-150.
    #[inline(always)]
    pub fn exp_neg(x: u128) -> u128 {
        debug_assert!(x <= 3 * (ONE >> 5));
        let x2 = x << 1;
        let mut acc = ONE;
        for &recip in RECIP[2..].iter().rev() {
            // v <= x <= 3 * 2^122. With i * recip = 2^128 + e and
            // e <= 21, e * v < 2^128, so mulhi gives floor(v / i) exactly.
            let v = mulhi(x2, acc);
            acc = ONE - mulhi(v, recip);
        }
        ONE - mulhi(x2, acc)
    }
}

/// Use a fresh secret XOF stream for every proof, independent of the
/// public transcript. The reader and buffered entropy are wiped on drop.
/// Only the fixed-work methods avoid rejection sampling.
#[cfg(feature = "std")]
pub struct DiscreteGaussian {
    sigma: f64,
    bucket: u64,
    stream: Zeroizing<blake3::OutputReader>,
    entropy: Zeroizing<[u8; 4096]>,
    pos: usize,
}

#[cfg(feature = "std")]
impl DiscreteGaussian {
    /// A power-of-two sigma, with 16 buckets per standard deviation.
    pub fn new(log_sigma: u32, stream: blake3::OutputReader) -> Option<Self> {
        let stream = Zeroizing::new(stream);
        if !(4..=52).contains(&log_sigma) {
            return None;
        }
        Some(Self {
            sigma: (1u64 << log_sigma) as f64,
            bucket: 1 << (log_sigma - 4),
            stream,
            entropy: Zeroizing::new([0; 4096]),
            pos: 4096,
        })
    }
    fn word(&mut self) -> u64 {
        if self.pos == self.entropy.len() {
            self.stream.fill(&mut self.entropy[..]);
            self.pos = 0;
        }
        let word = self.entropy.as_chunks::<8>().0[self.pos / 8];
        self.pos += 8;
        u64::from_le_bytes(word)
    }
    pub fn unit(&mut self) -> f64 {
        (self.word() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Variable-time bucket selection and within-bucket rejection.
    pub fn sample(&mut self) -> i64 {
        // All sigmas use the same 16 buckets per standard deviation.
        static CDF: std::sync::OnceLock<[f64; 192]> = std::sync::OnceLock::new();
        let cdf = CDF.get_or_init(|| {
            let mut total = 0.0;
            let sums: [f64; 192] = core::array::from_fn(|i| {
                total += (-0.5 * (i * i) as f64 / 256.0).exp();
                total
            });
            sums.map(|p| p / total)
        });
        loop {
            let u = self.unit();
            let j = cdf.partition_point(|&p| p <= u);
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
    /// Weights are Q127, the threshold has 128 random bits, and each
    /// direction scans `STEPS` intervals. Rounding, the 128-bit grid
    /// and the truncated tail (below 2^-112 of the mass) leave each draw
    /// within 2^-110 of the exact law in total variation.
    /// There are no secret-indexed table lookups or rejection loops.
    pub fn sample_fixed(&mut self) -> i64 {
        self.fixed_batch::<1>()[0]
    }

    /// Interleave four independent recurrence chains. Consumes the same
    /// three consecutive stream words per draw as repeated sample_fixed().
    pub fn fill_fixed(&mut self, dst: &mut [i64]) {
        #[cfg(not(target_family = "wasm"))]
        if dst.len() >= 2048 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            const CHUNK: usize = 512;
            const BYTES: u64 = 3 * 8;
            // The keyed XOF is seekable. Partition its output by draw index,
            // including any unread bytes in the parent's entropy buffer.
            let start = self.stream.position() - (self.entropy.len() - self.pos) as u64;
            let end = (dst.len() as u64)
                .checked_mul(BYTES)
                .and_then(|n| start.checked_add(n))
                .expect("Gaussian stream exhausted");
            let log_sigma = self.bucket.ilog2() + 4;
            dst.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(i, chunk)| {
                    let mut stream = (*self.stream).clone();
                    stream.set_position(start + (i * CHUNK) as u64 * BYTES);
                    Self::new(log_sigma, stream).unwrap().fill_serial(chunk);
                });
            self.stream.set_position(end);
            self.pos = self.entropy.len();
            return;
        }
        self.fill_serial(dst);
    }

    fn fill_serial(&mut self, dst: &mut [i64]) {
        let (groups, tail) = dst.as_chunks_mut::<4>();
        for group in groups {
            *group = self.fixed_batch();
        }
        for sample in tail {
            *sample = self.sample_fixed();
        }
    }

    /// Two consecutive stream words, low word first.
    pub fn wide(&mut self) -> u128 {
        let low = u128::from(self.word());
        low | (u128::from(self.word()) << 64)
    }

    /// -ln(U) in Q100 for a uniform 128-bit U, within 2^-93.
    pub fn neg_log_q100(&mut self) -> i128 {
        crate::q100::neg_log(self.wide())
    }

    fn fixed_batch<const N: usize>(&mut self) -> [i64; N] {
        use fixed::*;
        let step = self.bucket * 4;
        let inputs: [_; N] = core::array::from_fn(|_| {
            let residue = self.word() & (step - 1);
            (residue, mulhi(self.wide(), MASS) as i128)
        });
        // Offsets are Q126 so that the reflected offset 1 - t may equal one.
        let t = inputs.map(|(r, _)| u128::from(r) << (126 - step.ilog2()));
        let mut remaining = inputs.map(|(_, u)| u);
        let mut selected = [0i64; N];
        // The signs of the secret masks must not affect the work per batch.
        for (offset, direction) in [(t, 1i64), (t.map(|v| (ONE >> 1) - v), -1)] {
            let mut weight = offset.map(|x| exp_neg(mulhi(x << 1, x << 1) >> 4));
            let mut ratio = offset.map(|x| exp_neg((ONE >> 5) + (x >> 3)));
            // Count completed intervals. After crossing u, every
            // subsequent subtraction contributes -1. If the first
            // direction already crossed, ignore the second entirely.
            let eligible = remaining.map(|v| v >= 0);
            let mut count = [STEPS as i64; N];
            for _ in 0..STEPS {
                for i in 0..N {
                    remaining[i] -= (weight[i] >> 4) as i128;
                    count[i] += (remaining[i] >> 127) as i64;
                    weight[i] = mulhi(weight[i], ratio[i] << 1);
                    ratio[i] = mulhi(ratio[i] << 1, DECAY);
                }
            }
            for i in 0..N {
                let index = direction * count[i] - i64::from(direction < 0);
                selected[i] |= index & -i64::from(eligible[i] & (count[i] < STEPS as i64));
            }
        }
        core::array::from_fn(|i| inputs[i].0 as i64 + selected[i] * step as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receipt_profile_parameters() {
        for (tag, rank, secret, k) in [
            (1, 22, 24, 24),
            (2, 24, 26, 25),
            (3, 26, 78, 26),
            (4, 26, 78, 26),
            (5, 26, 109, 30),
        ] {
            let ordinary = TerminalProfile::from_tag(tag);
            let co = TerminalProfile::from_co_spliff_tag(tag);
            assert_eq!(ordinary.is_some(), tag < 5);
            assert_eq!(co.is_some(), tag == 5);
            let profile = ordinary.or(co).unwrap();
            assert_eq!(
                (profile.rank(), profile.secret_rings(), profile.rice(1)),
                (rank, secret, k)
            );
            assert_eq!((profile.rice(3), profile.rice(5)), (26, 26));
        }
    }

    #[test]
    fn rice_bytes_match_bit_order_at_flush_boundaries() {
        for k in 0..64 {
            let mut expected = Vec::new();
            let mut coords = Vec::new();
            let mut bit = 0usize;
            for i in 0u64..40 {
                let q = (i % 25).min(u64::MAX >> k);
                let lo = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) & ((1u64 << k) - 1);
                let zz = lo | (q << k);
                coords.push(((zz >> 1) as i64) ^ -((zz & 1) as i64));
                for j in 0..k + q as u32 + 1 {
                    if bit % 8 == 0 {
                        expected.push(0u8);
                    }
                    let one = if j < k {
                        lo >> j & 1 != 0
                    } else {
                        j - k < q as u32
                    };
                    expected[bit / 8] |= u8::from(one) << (bit % 8);
                    bit += 1;
                }
                assert_eq!(rice_pack(&coords, k).unwrap(), expected);
                if k <= 32 {
                    let norm = coords.iter().map(|&v| i128::from(v).pow(2) as u128).sum();
                    let (got, sq) =
                        rice_unpack_with_norm(&expected, coords.len(), k, i64::MAX, norm).unwrap();
                    assert_eq!(got, coords);
                    assert_eq!(sq, norm);
                }
            }
        }
    }

    #[test]
    fn rice_pair_at_bit_64_and_invalid_runs() {
        // Two codes consume 71 bits. At offset seven the next code
        // consumes exactly the rest of the first word.
        let input = [2 << 31, 3 << 31, 24 << 31, -7, 23, -1];
        let mut bytes = rice_pack(&input, 32).unwrap();
        assert_eq!(
            rice_unpack(&bytes, 6, 32, i64::MAX, u128::MAX).unwrap(),
            input
        );
        bytes[15] |= 0x80;
        assert_eq!(rice_unpack(&bytes, 6, 32, i64::MAX, u128::MAX), None);
        assert_eq!(rice_unpack(&[255; 16], 2, 32, i64::MAX, u128::MAX), None);
        let large = rice_pack(&[i64::MAX; 5], 63).unwrap();
        assert_eq!(rice_unpack(&large, 5, 63, i64::MAX, u128::MAX), None);
    }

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
    fn fixed_arithmetic_matches_wide_product_and_division() {
        use super::fixed::*;
        let mut g = DiscreteGaussian::new(25, blake3::Hasher::new().finalize_xof()).unwrap();
        for _ in 0..1024 {
            let (a, b) = (g.wide(), g.wide());
            assert_eq!(mulhi(a, b), crate::q100::wide(a, b).0);
            for x in [0, a % (3 << 122), 3 << 122] {
                let mut acc = ONE;
                for i in (2..=22).rev() {
                    acc = ONE - crate::q100::wide(x << 1, acc).0 / i;
                }
                assert_eq!(exp_neg(x), ONE - crate::q100::wide(x << 1, acc).0);
            }
        }
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn fixed_chunks_preserve_buffered_stream_and_tail() {
        let draw = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut stream = blake3::Hasher::new_keyed(&[5; 32]).finalize_xof();
                stream.set_position(17);
                let mut g = DiscreteGaussian::new(25, stream).unwrap();
                let mut out = Vec::new();
                for n in [2047, 2048, 2049, 2563] {
                    let start = out.len();
                    out.resize(start + n, 0);
                    g.fill_fixed(&mut out[start..]);
                    out.push(g.word() as i64);
                }
                out
            })
        };
        assert_eq!(draw(1), draw(3));
    }

    #[cfg(feature = "std")]
    #[test]
    fn fixed_batches_match_full_interval_scan() {
        use super::fixed::*;
        // The same Q127 recurrence as an explicit cumulative scan.
        fn reference(g: &mut DiscreteGaussian) -> i64 {
            let step = g.bucket * 4;
            let residue = g.word() & (step - 1);
            let u = mulhi(g.wide(), MASS);
            let t = u128::from(residue) << (126 - step.ilog2());
            let mut cumulative = 0u128;
            let mut selected = 0i64;
            for (offset, direction) in [(t, 1i64), ((ONE >> 1) - t, -1)] {
                let mut weight = exp_neg(mulhi(offset << 1, offset << 1) >> 4);
                let mut ratio = exp_neg((ONE >> 5) + (offset >> 3));
                for j in 0..STEPS as i64 {
                    let next = cumulative + (weight >> 4);
                    let index = direction * j - i64::from(direction < 0);
                    selected |= -i64::from((cumulative <= u) & (u < next)) & index;
                    cumulative = next;
                    weight = mulhi(weight, ratio << 1);
                    ratio = mulhi(ratio << 1, DECAY);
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
    fn fixed_weights_sum_to_the_progression_mass() {
        use super::fixed::*;
        // Each residue's two-sided Q123 weights must sum to MASS up to the
        // accumulated rounding (below 2^-116 of the mass) and the dropped
        // tails, so that a threshold beyond the scan has probability
        // below 2^-110. This is the per-draw distance stated on sample_fixed.
        assert_eq!(mulhi(ONE, ONE), ONE >> 1);
        assert_eq!(mulhi(u128::MAX, u128::MAX), u128::MAX - 1);
        assert_eq!(exp_neg(0), ONE);
        // exp(-1/16) from the series agrees with the tabulated constant.
        assert!(exp_neg(ONE >> 4).abs_diff(DECAY) < 1 << 6);
        for t in [0u128, 1, ONE >> 3, ONE >> 2, (ONE >> 1) - 1, 3 * (ONE >> 3)] {
            let mut total = 0u128;
            for offset in [t, (ONE >> 1) - t] {
                let mut weight = exp_neg(mulhi(offset << 1, offset << 1) >> 4);
                let mut ratio = exp_neg((ONE >> 5) + (offset >> 3));
                for _ in 0..STEPS {
                    total += weight >> 4;
                    weight = mulhi(weight, ratio << 1);
                    ratio = mulhi(ratio << 1, DECAY);
                }
            }
            assert!(total <= MASS + (1 << 12));
            assert!(MASS - total.min(MASS) < 1 << 16, "{t}: {}", MASS - total.min(MASS));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn fixed_sampler_moments() {
        let mut g =
            DiscreteGaussian::new(16, blake3::Hasher::new_keyed(&[5; 32]).finalize_xof()).unwrap();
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
    }
}

#[cfg(test)]
mod opening_tests {
    use super::*;
    use crate::field::{sub60, transform_ring60};
    use TerminalProfile::*;

    #[test]
    fn hint_direction_matches_centered_residual() {
        for drop in 1..=60 {
            let half = 1u64 << (drop - 1);
            for x in [0, half - 1, half, P60 / 2, P60 / 2 + 1, P60 - half, P60 - 1] {
                let rounded = high_bits(x, drop) << drop;
                let residual = centered(sub60(x, crate::field::canon60(rounded)));
                assert_eq!(adjacent(x, drop), if residual < 0 { -1 } else { 1 });
            }
        }
    }

    #[test]
    fn reject_invalid_hint_inputs_and_norm_overflow() {
        let mut base = [[0; PM60_D]];
        let mut hint = [0u8; 10];
        for drop in [0, 61, u32::MAX] {
            assert!(pack_hint(&base, &base, drop).is_none());
            assert!(use_hint(&mut base, &hint, drop).is_none());
        }
        let mut bad = base;
        bad[0][0] = 1 << (60 - DROP_T);
        assert!(pack_hint(&base, &bad, DROP_T).is_none());
        bad[0][0] = P60;
        assert!(pack_hint(&bad, &base, DROP_T).is_none());
        assert!(use_hint(&mut bad, &hint, DROP_T).is_none());
        hint[0] = 1;
        assert!(use_hint(&mut base, &hint, 60).is_none());

        // Each coefficient contributes nearly 2^118 at half a turn.
        let mut large = [[0; PM60_D]; PM60_RANK];
        let target = [[1; PM60_D]; PM60_RANK];
        let hint = pack_hint(&large, &target, 59).unwrap();
        assert!(use_hint(&mut large, &hint, 59).is_none());
    }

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

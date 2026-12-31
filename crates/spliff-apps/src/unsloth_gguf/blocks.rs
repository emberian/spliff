//! GGML block layouts in file order. Exposes both the exact integer products
//! `sc*q` (for reference dot checks) and the factored unsigned fields `q`,
//! `scales` and `min` (for the coefficient ROM). No floating-point scale
//! enters a port.
use super::{Kind, Result};

pub(crate) const IQ4_CODES: [i16; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn half(b: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    let exp = (bits >> 10) & 31;
    let m = u32::from(bits & 1023);
    let x = match exp {
        0 => m as f32 * (1. / 16777216.),
        31 => f32::from_bits(0x7f800000 | m << 13),
        _ => f32::from_bits((u32::from(exp) + 112) << 23 | m << 13),
    };
    if bits >> 15 == 0 {
        x
    } else {
        -x
    }
}

/// Each table row shares X = x + 128 among 1024 weights. For signed
/// formats q and s also have power-of-two offsets Q and S, respectively.
/// U = C + sum((q-Q) * x) is unsigned, so a single scale product suffices.
#[derive(Clone, Copy)]
pub(super) struct BlockShape {
    pub q_bits: usize,
    pub groups: usize,
    pub scale_bits: usize,
    pub q_offset: i32,
    pub scale_offset: i32,
    pub u_bits: usize,
    pub center: i32,
}

impl BlockShape {
    pub fn for_kind(kind: Kind) -> Self {
        // Q6 can attain +16 * 32 * 128 exactly. IQ4's largest absolute
        // code is 127, so its centered subtotal fits in just 20 bits.
        let (q_bits, groups, scale_bits, q_offset, scale_offset, u_bits, center) = match kind {
            Kind::Q4 => (4, 8, 6, 0, 0, 17, 1 << 16),
            Kind::Q5 => (5, 8, 6, 0, 0, 18, 1 << 17),
            Kind::Q6 => (6, 16, 8, 32, 128, 18, 1 << 16),
            Kind::Iq4Xs => (8, 8, 6, 128, 32, 20, 1 << 19),
            Kind::Q8 => (8, 0, 0, 128, 0, 0, 0),
            _ => unreachable!(),
        };
        Self {
            q_bits,
            groups,
            scale_bits,
            q_offset,
            scale_offset,
            u_bits,
            center,
        }
    }

    pub fn has_min(self) -> bool {
        self.q_offset == 0
    }

    pub fn coeff_bits(self, n: usize) -> usize {
        n * self.q_bits + self.groups * self.scale_bits + if self.has_min() { 48 } else { 0 }
    }

    pub fn group_bits(self) -> usize {
        2 * self.u_bits + self.scale_bits + if self.has_min() { 19 } else { 0 }
    }
}

pub(super) struct Block {
    w: [i16; 256],
    min: [u8; 8],
    d: f32,
    dmin: f32,
}

pub(crate) struct Fields {
    /// Unsigned quantized values (`q` for Q4/Q5, `q+32` for Q6, `LUT+128` for IQ4_XS, `byte+128` for Q8).
    pub q: [u8; 256],
    /// Unsigned group scales (`scale` for Q4/Q5, `scale+32` for IQ4_XS, `scale+128` for Q6).
    pub scales: [u8; 16],
    pub min: [u8; 8],
}

pub(super) struct Activation {
    x: [i8; 256],
    len: usize,
    pub d: f32,
    pub sums: [i32; 8],
}

impl Activation {
    pub fn new(len: usize, d: f32, value: impl Fn(usize) -> i8) -> Self {
        let mut x = [0; 256];
        for (i, dst) in x[..len].iter_mut().enumerate() {
            *dst = value(i);
        }
        let mut sums = [0; 8];
        for (sum, part) in sums.iter_mut().zip(x[..len].chunks_exact(32)) {
            *sum = part.iter().map(|&v| i32::from(v)).sum();
        }
        Self { x, len, d, sums }
    }

    pub fn x(&self) -> &[i8] {
        &self.x[..self.len]
    }

    pub fn parse(raw: &[u8], q8: bool) -> Result<Self> {
        let (d, bytes) = match (q8, raw.len()) {
            (true, 34) => (half(raw), &raw[2..]),
            (false, 292) => (f32::from_le_bytes(raw[..4].try_into()?), &raw[4..260]),
            _ => return Err("wrong activation size".into()),
        };
        if !d.is_finite() {
            return Err("nonfinite activation".into());
        }
        let a = Self::new(bytes.len(), d, |i| bytes[i] as i8);
        if !q8 {
            for (part, sum) in a.x().chunks_exact(16).zip(raw[260..].chunks_exact(2)) {
                if part.iter().map(|&v| i16::from(v)).sum::<i16>()
                    != i16::from_le_bytes(sum.try_into()?)
                {
                    return Err("Q8_K bsums mismatch".into());
                }
            }
        }
        Ok(a)
    }
}

impl Fields {
    #[inline]
    pub fn decode(kind: Kind, b: &[u8]) -> Self {
        use Kind::*;
        debug_assert_eq!(b.len(), kind.layout().1);
        let mut q = [0u8; 256];
        let mut scales = [0u8; 16];
        let mut min = [0; 8];
        match kind {
            Q4 | Q5 => {
                let s = &b[4..16];
                let qb = &b[b.len() - 128..];
                for j in 0..8 {
                    let (scale, m) = if j < 4 {
                        (s[j] & 63, s[4 + j] & 63)
                    } else {
                        (
                            (s[4 + j] & 15) | (s[j - 4] >> 6) << 4,
                            (s[4 + j] >> 4) | (s[j] >> 6) << 4,
                        )
                    };
                    scales[j] = scale;
                    min[j] = m;
                    for i in 0..32 {
                        let low = (qb[32 * (j / 2) + i] >> (4 * (j % 2))) & 15;
                        let high = if kind == Q5 { (b[16 + i] >> j) & 1 } else { 0 };
                        let qi = low | high << 4;
                        q[32 * j + i] = qi;
                    }
                }
            }
            Q6 => {
                for j in 0..16 {
                    scales[j] = b[192 + j] ^ 128;
                }
                for (i, dst) in q.iter_mut().enumerate() {
                    let group = i / 128;
                    let quadrant = i / 32 % 4;
                    let low = (b[group * 64 + i % 64] >> (4 * (quadrant / 2))) & 15;
                    let high = (b[128 + group * 32 + i % 32] >> (2 * quadrant)) & 3;
                    *dst = low | high << 4;
                }
            }
            Iq4Xs => {
                let high = u16::from_le_bytes([b[2], b[3]]);
                for j in 0..8 {
                    let low = (b[4 + j / 2] >> (4 * (j % 2))) & 15;
                    let s_raw = (u16::from(low) | ((high >> (2 * j)) & 3) << 4) as u8;
                    scales[j] = s_raw;
                    for i in 0..32 {
                        let code = (b[8 + j * 16 + i % 16] >> (4 * (i / 16))) & 15;
                        let lut = IQ4_CODES[code as usize];
                        q[j * 32 + i] = (lut + 128) as u8;
                    }
                }
            }
            Q8 => {
                for (i, &byte) in b[2..].iter().enumerate() {
                    q[i] = byte ^ 128;
                }
            }
            _ => unreachable!("projection types checked by Model::matrix"),
        }
        Self { q, scales, min }
    }
}

impl Block {
    pub(super) fn integer(&self, index: usize) -> i16 {
        self.w[index]
    }

    pub(super) fn coefficient(&self, i: usize) -> f32 {
        self.d * f32::from(self.w[i]) - self.dmin * f32::from(self.min[i / 32])
    }

    /// Scalar audit path. Projection witnesses use the unsigned fields directly.
    pub fn decode(kind: Kind, b: &[u8]) -> Self {
        let Fields { q, scales, min } = Fields::decode(kind, b);
        let mut w = [0; 256];
        for i in 0..kind.layout().0 {
            let v = i16::from(q[i]);
            w[i] = match kind {
                Kind::Q4 | Kind::Q5 => v * i16::from(scales[i / 32]),
                Kind::Q6 => (v - 32) * (i16::from(scales[i / 16]) - 128),
                Kind::Iq4Xs => (v - 128) * (i16::from(scales[i / 32]) - 32),
                Kind::Q8 => v - 128,
                _ => unreachable!(),
            };
        }
        let d = half(if kind == Kind::Q6 { &b[208..] } else { b });
        let dmin = if matches!(kind, Kind::Q4 | Kind::Q5) {
            half(&b[2..])
        } else {
            0.
        };
        Self { w, min, d, dmin }
    }

    pub fn dot(&self, a: &Activation) -> [i32; 2] {
        let mut acc = 0;
        let mut min = 0;
        for (j, x) in a.x().chunks_exact(32).enumerate() {
            let mut sum = 0;
            for (i, &v) in x.iter().enumerate() {
                acc += i32::from(self.w[j * 32 + i]) * i32::from(v);
                sum += i32::from(v);
            }
            min += i32::from(self.min[j]) * sum;
        }
        [acc, min]
    }

    pub fn scaled(&self, a: &Activation) -> f32 {
        let [acc, min] = self.dot(a);
        (self.d * acc as f32 - self.dmin * min as f32) * a.d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packing_extremes() {
        let x = Activation::new(256, 1., |_| -128);
        for (kind, q) in [(Kind::Q4, 15), (Kind::Q5, 31)] {
            let b = Block::decode(kind, &vec![255; kind.layout().1]);
            assert_eq!(b.dot(&x), [-128 * 256 * 63 * q, -128 * 256 * 63]);
        }
        let mut raw = [0; 210];
        raw[192..208].fill(128);
        assert_eq!(
            Block::decode(Kind::Q6, &raw).dot(&x),
            [-128 * 256 * 4096, 0]
        );
        assert_eq!(
            Block::decode(Kind::Iq4Xs, &[0; 136]).dot(&x),
            [-128 * 256 * 4064, 0]
        );
        let mut bad = [0; 292];
        bad[4] = 255;
        assert!(Activation::parse(&bad, false).is_err());
        bad[260..262].copy_from_slice(&(-1i16).to_le_bytes());
        assert!(Activation::parse(&bad, false).is_ok());
        assert_eq!(half(&[1, 0]), 2f32.powi(-24));
    }
}

//! GGML block layouts in file order. Exposes both the exact integer products
//! `sc*q` (for reference dot checks) and the factored unsigned fields `q`,
//! `scales` and `min` (for compact circuit pinning). No floating-point scale
//! enters a port.
use super::{Kind, Result};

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

pub(super) struct Block {
    pub w: [i16; 256],
    /// Unsigned quantized values (`q` for Q4/Q5, `q+32` for Q6, `LUT+128` for IQ4_XS, `byte+128` for Q8).
    pub q: [u8; 256],
    /// Unsigned group scales (`scale` for Q4/Q5, `scale+32` for IQ4_XS, `scale+128` for Q6).
    pub scales: [u8; 16],
    pub min: [u8; 8],
    d: f32,
    dmin: f32,
}

pub(super) struct Activation {
    pub x: Vec<i8>,
    pub d: f32,
}

impl Activation {
    pub fn parse(raw: &[u8], q8: bool) -> Result<Self> {
        let (d, bytes) = match (q8, raw.len()) {
            (true, 34) => (half(raw), &raw[2..]),
            (false, 292) => (f32::from_le_bytes(raw[..4].try_into()?), &raw[4..260]),
            _ => return Err("wrong activation size".into()),
        };
        if !d.is_finite() {
            return Err("nonfinite activation".into());
        }
        let x: Vec<_> = bytes.iter().map(|&b| b as i8).collect();
        if !q8 {
            for (part, sum) in x.chunks_exact(16).zip(raw[260..].chunks_exact(2)) {
                if part.iter().map(|&v| i16::from(v)).sum::<i16>()
                    != i16::from_le_bytes(sum.try_into()?)
                {
                    return Err("Q8_K bsums mismatch".into());
                }
            }
        }
        Ok(Self { x, d })
    }
}

impl Block {
    pub fn decode(kind: Kind, b: &[u8]) -> Self {
        use Kind::*;
        debug_assert_eq!(b.len(), kind.layout().1);
        let mut w = [0; 256];
        let mut q = [0u8; 256];
        let mut scales = [0u8; 16];
        let mut min = [0; 8];
        let mut d = half(b);
        let mut dmin = 0.;
        match kind {
            Q4 | Q5 => {
                dmin = half(&b[2..]);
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
                        w[32 * j + i] = i16::from(scale) * i16::from(qi);
                    }
                }
            }
            Q6 => {
                d = half(&b[208..]);
                for j in 0..16 {
                    scales[j] = b[192 + j] ^ 128;
                }
                for (i, dst) in w.iter_mut().enumerate() {
                    let group = i / 128;
                    let quadrant = i / 32 % 4;
                    let low = (b[group * 64 + i % 64] >> (4 * (quadrant / 2))) & 15;
                    let high = (b[128 + group * 32 + i % 32] >> (2 * quadrant)) & 3;
                    let qi = low | high << 4;
                    q[i] = qi;
                    *dst = (i16::from(qi) - 32) * i16::from(b[192 + i / 16] as i8);
                }
            }
            Iq4Xs => {
                const LUT: [i16; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                let high = u16::from_le_bytes([b[2], b[3]]);
                for j in 0..8 {
                    let low = (b[4 + j / 2] >> (4 * (j % 2))) & 15;
                    let s_raw = (u16::from(low) | ((high >> (2 * j)) & 3) << 4) as u8;
                    scales[j] = s_raw;
                    let scale = i16::from(s_raw) - 32;
                    for i in 0..32 {
                        let code = (b[8 + j * 16 + i % 16] >> (4 * (i / 16))) & 15;
                        let lut = LUT[code as usize];
                        q[j * 32 + i] = (lut + 128) as u8;
                        w[j * 32 + i] = lut * scale;
                    }
                }
            }
            Q8 => {
                for (i, &byte) in b[2..].iter().enumerate() {
                    q[i] = byte ^ 128;
                    w[i] = i16::from(byte as i8);
                }
            }
            _ => unreachable!("projection types checked by Model::matrix"),
        }
        Self {
            w,
            q,
            scales,
            min,
            d,
            dmin,
        }
    }

    pub fn dot(&self, a: &Activation) -> [i32; 2] {
        let mut acc = 0;
        let mut min = 0;
        for (j, x) in a.x.chunks_exact(32).enumerate() {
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
        let x = Activation {
            x: vec![-128; 256],
            d: 1.,
        };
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

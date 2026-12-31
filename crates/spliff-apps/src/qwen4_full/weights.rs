//! GGML half scales are exact multiples of 2^-24, including subnormals.
//! Decode on the integer lattice before choosing one exponent per output row.
use super::*;
use crate::unsloth_gguf::{
    blocks::{Fields, IQ4_CODES},
    Kind,
};
use rayon::prelude::*;

#[inline]
fn half(b: &[u8]) -> i32 {
    let u = u16::from_le_bytes([b[0], b[1]]);
    let e = (u >> 10) & 31;
    let m = i32::from(u & 1023);
    let x = if e == 0 { m } else { (m + 1024) << (e - 1) };
    if u & 0x8000 == 0 {
        x
    } else {
        -x
    }
}

fn single(bits: u32, shift: i32) -> i32 {
    let exponent = ((bits >> 23) & 255) as i32 - shift;
    let m = i64::from((bits & 0x7fffff) | 0x800000);
    let value = match exponent {
        ..=101 => 0,
        102..=125 => (m + (1 << (125 - exponent))) >> (126 - exponent),
        126..=133 => m << (exponent - 126),
        _ => i64::MAX,
    };
    (if bits >> 31 == 0 { value } else { -value }).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn decode(kind: Kind, raw: &[u8], out: &mut [i32]) {
    use Kind::*;
    match kind {
        F32 => {
            for (x, &b) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *x = single(u32::from_le_bytes(b), 0);
            }
        }
        Bf16 => {
            for (x, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *x = single(u32::from(u16::from_le_bytes(b)) << 16, 0);
            }
        }
        F16 => {
            for (x, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *x = half(b);
            }
        }
        Q8 => {
            for (x, b) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<34>().0)
            {
                let d = half(b);
                for i in 0..32 {
                    x[i] = d * i32::from(b[2 + i] as i8);
                }
            }
        }
        Iq4Nl => {
            for (x, b) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<18>().0)
            {
                let d = half(b);
                for i in 0..32 {
                    let code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
                    x[i] = d * i32::from(IQ4_CODES[code as usize]);
                }
            }
        }
        Q4 | Q5 | Q6 | Iq4Xs => {
            for (x, b) in out
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(raw.chunks_exact(kind.layout().1))
            {
                let Fields { q, scales, min } = Fields::decode(kind, b);
                let d = half(if kind == Q6 { &b[208..] } else { b });
                match kind {
                    Q4 | Q5 => {
                        let m = half(&b[2..]);
                        for j in 0..8 {
                            let s = d * i32::from(scales[j]);
                            let c = m * i32::from(min[j]);
                            for i in j * 32..j * 32 + 32 {
                                x[i] = s * i32::from(q[i]) - c;
                            }
                        }
                    }
                    Q6 => {
                        for i in 0..256 {
                            x[i] = d * (i32::from(scales[i / 16]) - 128) * (i32::from(q[i]) - 32);
                        }
                    }
                    Iq4Xs => {
                        for i in 0..256 {
                            x[i] = d * (i32::from(scales[i / 32]) - 32) * (i32::from(q[i]) - 128);
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

fn quantize(row: &[i32], dst: &mut [i16]) -> u8 {
    let peak = row.iter().map(|x| x.unsigned_abs()).max().unwrap();
    let mut drop = (32 - peak.leading_zeros()).saturating_sub(15);
    if drop > 0 && (peak + (1 << (drop - 1))) >> drop > 32767 {
        drop += 1;
    }
    let bias = (1 << drop) >> 1;
    for (z, &x) in dst.iter_mut().zip(row) {
        *z = (((x.unsigned_abs() + bias) >> drop) as i16) * (x.signum() as i16);
    }
    (24 - drop) as u8
}

impl FullQwen4Catalog {
    pub(super) fn bytes_from(
        &self,
        name: &str,
        first: usize,
        rows: usize,
        mut get: impl FnMut(&str, usize) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let pages = self.pages(name, first, rows)?;
        let t = self.tensor(name)?;
        let mut out = Vec::new();
        for page in pages {
            let data = get(name, page)?;
            self.verify_page(name, page, &data)?;
            let base = t.page_rows() * page;
            let start = first.saturating_sub(base) * t.row_bytes();
            let end = (first + rows - base).min(t.page_rows()) * t.row_bytes();
            if start == 0 && end == data.len() && out.is_empty() {
                out = data;
            } else {
                out.extend(&data[start..end]);
            }
        }
        Ok(out)
    }
    /// Fetch complete raw pages by (name, page number). Verify them before
    /// extracting the requested rows and decoding Q20 values.
    pub fn read_from(
        &self,
        name: &str,
        first: usize,
        rows: usize,
        get: impl FnMut(&str, usize) -> Result<Vec<u8>>,
    ) -> Result<Vec<i32>> {
        let raw = self.bytes_from(name, first, rows, get)?;
        Ok(self.tensor(name)?.values(&raw))
    }
    /// The flattened row-major matrix and one right shift per output.
    /// The provider supplies raw bytes and need not be trusted.
    pub fn matrix_from(
        &self,
        name: &str,
        first: usize,
        rows: usize,
        get: impl FnMut(&str, usize) -> Result<Vec<u8>>,
    ) -> Result<(Vec<i16>, Vec<u8>)> {
        let raw = self.bytes_from(name, first, rows, get)?;
        Ok(self.tensor(name)?.matrix(&raw))
    }
}

impl TensorOpening {
    /// Verify and derive a page of circuit-ready weights with just the model root.
    pub fn matrix(
        &self,
        root: [u8; 32],
        name: &str,
        page: usize,
        raw: &[u8],
    ) -> Result<(Vec<i16>, Vec<u8>)> {
        self.verify(root, name, page, raw)?;
        Ok(self.info.matrix(raw))
    }

    /// Verify and decode a page of Q20 values, e.g. embeddings, norms or biases.
    pub fn values(&self, root: [u8; 32], name: &str, page: usize, raw: &[u8]) -> Result<Vec<i32>> {
        self.verify(root, name, page, raw)?;
        Ok(self.info.values(raw))
    }
}

impl TensorInfo {
    fn values(&self, raw: &[u8]) -> Vec<i32> {
        let rows = raw.len() / self.row_bytes();
        // Some decay constants exceed the signed Q24 range.
        if self.kind() == Kind::F32 {
            return raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| single(u32::from_le_bytes(b), 4))
                .collect();
        }
        let mut out = vec![0; self.dims[0] * rows];
        decode(self.kind(), raw, &mut out);
        for x in &mut out {
            *x = fixed::rescale(*x as i64, 4);
        }
        out
    }

    fn matrix(&self, raw: &[u8]) -> (Vec<i16>, Vec<u8>) {
        let rows = raw.len() / self.row_bytes();
        let cols = self.dims[0];
        let mut out = vec![0; cols * rows];
        let mut shifts = vec![0; rows];
        let kind = self.kind();
        out.par_chunks_exact_mut(cols)
            .zip(shifts.par_iter_mut())
            .zip(raw.par_chunks_exact(self.row_bytes()))
            .for_each_init(
                || vec![0i32; cols],
                |scratch, ((dst, shift), data)| {
                    decode(kind, data, scratch);
                    *shift = quantize(scratch, dst);
                },
            );
        (out, shifts)
    }
}

pub(super) fn float_row(t: &TensorInfo, raw: &[u8], dst: &mut [f64]) {
    match t.kind() {
        Kind::F32 => {
            for (x, &b) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
                *x = f64::from(f32::from_le_bytes(b));
            }
        }
        Kind::Bf16 => {
            for (x, &[a, b]) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *x = f64::from(f32::from_le_bytes([0, 0, a, b]));
            }
        }
        k => {
            let mut scratch = [0; 8192];
            decode(k, raw, &mut scratch[..dst.len()]);
            for (x, &v) in dst.iter_mut().zip(&scratch) {
                *x = f64::from(v) / 16777216.;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_scales_and_codes() {
        assert_eq!(half(&[1, 0]), 1);
        assert_eq!(half(&[1, 128]), -1);
        assert_eq!(half(&[0, 60]), 1 << 24);
        assert_eq!(single((-237f32).to_bits(), 4), -237 * SCALE);
        assert_eq!(single(2f32.powi(-25).to_bits(), 0), 1);
        assert_eq!(single((-2f32.powi(-25)).to_bits(), 0), -1);

        let mut row = [0; 32];
        let mut iq = [0; 18];
        iq[0] = 1;
        iq[2] = 0xf0;
        decode(Kind::Iq4Nl, &iq, &mut row);
        assert_eq!((row[0], row[16]), (-127, 113));

        let mut q8 = [0; 34];
        q8[0] = 1;
        q8[1] = 128;
        q8[2] = 128;
        q8[3] = 127;
        decode(Kind::Q8, &q8, &mut row);
        assert_eq!((row[0], row[1]), (128, -127));
    }

    #[test]
    fn row_exponents_respect_rounding_carry() {
        for v in [
            0,
            1,
            32767,
            32768,
            65534,
            65535,
            1 << 24,
            i32::MAX,
            i32::MIN,
        ] {
            let mut dst = [0; 3];
            let shift = quantize(&[v, -1, 1], &mut dst);
            let drop = 24 - shift;
            assert_eq!(i32::from(dst[0]), fixed::rescale(i64::from(v), drop));
            if drop > 0 {
                assert!(fixed::rescale(i64::from(v), drop - 1).unsigned_abs() >= 32768);
            }
        }
    }
}

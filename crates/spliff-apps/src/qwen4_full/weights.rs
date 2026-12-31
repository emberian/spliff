//! GGML half scales are exact multiples of 2^-24, including subnormals.
//! Decode on the integer lattice before choosing one exponent per output row.
use super::*;
use crate::unsloth_gguf::{
    blocks::{Fields, IQ4_CODES},
    Kind,
};
use rayon::prelude::*;
use spliff_core::{field::signed60, E4};

#[inline]
fn half(b: &[u8]) -> Result<i64> {
    let u = u16::from_le_bytes([b[0], b[1]]);
    let e = (u >> 10) & 31;
    // Keep the scale and products wide until the final signed Q24
    // conversion. Reject nonfinite and out-of-range scales even for q=0.
    if e >= 22 {
        return Err("GGUF half scale exceeds Q24 range".into());
    }
    let m = i64::from(u & 1023);
    let x = if e == 0 { m } else { (m + 1024) << (e - 1) };
    Ok(if u & 0x8000 == 0 { x } else { -x })
}

fn single(bits: u32, shift: i32) -> Result<i32> {
    let exponent = i32::from(((bits >> 23) & 255) as u8) - shift;
    let m = i64::from((bits & 0x7fffff) | 0x800000);
    let value = match exponent {
        ..=101 => 0,
        102..=125 => (m + (1 << (125 - exponent))) >> (126 - exponent),
        126..=134 => m << (exponent - 126),
        _ => return Err("GGUF float exceeds fixed-point range".into()),
    };
    Ok(i32::try_from(if bits >> 31 == 0 { value } else { -value })?)
}

fn decode(kind: Kind, raw: &[u8], out: &mut [i32]) -> Result<()> {
    use Kind::*;
    match kind {
        F32 => {
            for (x, &b) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *x = single(u32::from_le_bytes(b), 0)?;
            }
        }
        Bf16 => {
            for (x, &b) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *x = single(u32::from(u16::from_le_bytes(b)) << 16, 0)?;
            }
        }
        F16 => {
            for (x, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *x = i32::try_from(half(b)?)?;
            }
        }
        Q8 => {
            for (x, b) in out
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(raw.as_chunks::<34>().0)
            {
                let d = half(b)?;
                // Prove the entire block fits before the vectorizable loop.
                // An unusual large scale may still fit for the actual codes.
                if d.unsigned_abs() <= i32::MAX as u64 / 128 {
                    for i in 0..32 {
                        x[i] = d as i32 * i32::from(b[2 + i] as i8);
                    }
                } else {
                    for i in 0..32 {
                        x[i] = i32::try_from(d * i64::from(b[2 + i] as i8))?;
                    }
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
                let d = half(b)?;
                for i in 0..32 {
                    let code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
                    x[i] = i32::try_from(d * i64::from(IQ4_CODES[code as usize]))?;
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
                let d = half(if kind == Q6 { &b[208..] } else { b })?;
                match kind {
                    Q4 | Q5 => {
                        let m = half(&b[2..])?;
                        for j in 0..8 {
                            let s = d * i64::from(scales[j]);
                            let c = m * i64::from(min[j]);
                            let max_code = if kind == Q4 { 15 } else { 31 };
                            if s.unsigned_abs() * max_code + c.unsigned_abs() <= i32::MAX as u64 {
                                for i in j * 32..j * 32 + 32 {
                                    x[i] = s as i32 * i32::from(q[i]) - c as i32;
                                }
                            } else {
                                for i in j * 32..j * 32 + 32 {
                                    x[i] = i32::try_from(s * i64::from(q[i]) - c)?;
                                }
                            }
                        }
                    }
                    Q6 => {
                        for i in 0..256 {
                            x[i] = i32::try_from(
                                d * (i64::from(scales[i / 16]) - 128) * (i64::from(q[i]) - 32),
                            )?;
                        }
                    }
                    Iq4Xs => {
                        for i in 0..256 {
                            x[i] = i32::try_from(
                                d * (i64::from(scales[i / 32]) - 32) * (i64::from(q[i]) - 128),
                            )?;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    Ok(())
}

fn row_drop(row: &[i32]) -> u32 {
    let peak = row.iter().map(|x| x.unsigned_abs()).max().unwrap();
    let mut drop = (32 - peak.leading_zeros()).saturating_sub(15);
    if drop > 0 && (peak + (1 << (drop - 1))) >> drop > 32767 {
        drop += 1;
    }
    drop
}

#[inline]
fn round_weight(x: i32, drop: u32) -> i16 {
    let mag = ((x.unsigned_abs() + ((1 << drop) >> 1)) >> drop) as i16;
    if x < 0 {
        -mag
    } else {
        mag
    }
}

fn quantize(row: &[i32], dst: &mut [i16]) -> u8 {
    let drop = row_drop(row);
    for (z, &x) in dst.iter_mut().zip(row) {
        *z = round_weight(x, drop);
    }
    (24 - drop) as u8
}

// A row's largest magnitude determines its exponent, including a possible
// rounding carry. Keep only a small tile of Q24 rows and round each weight
// before contraction. Moving the scale outside this sum changes the graph.
fn project_rows(t: &TensorInfo, data: &[u8], coins: &[E4], shifts: &mut [u8]) -> Result<Vec<E4>> {
    const TILE: usize = 8;
    let cols = t.dims[0];
    let stride = t.row_bytes();
    let kind = t.kind();
    let mut scratch = vec![0i32; TILE * cols];
    let mut sums = vec![[0i64; 8]; cols];
    for ((raw, r), s) in data
        .chunks(TILE * stride)
        .zip(coins.chunks(TILE))
        .zip(shifts.chunks_mut(TILE))
    {
        let mut digits = [[0i32; 8]; TILE];
        let mut drops = [0; TILE];
        for (i, row) in raw.chunks_exact(stride).enumerate() {
            let dst = &mut scratch[i * cols..][..cols];
            decode(kind, row, dst)?;
            drops[i] = row_drop(dst);
            s[i] = (24 - drops[i]) as u8;
            digits[i] =
                std::array::from_fn(|j| ((r[i].0[j / 2] >> (30 * (j % 2))) & 0x3fff_ffff) as i32);
        }
        // At most 8192 products below 2^45 per signed accumulator. Keep
        // all four pairs hot across the tile, then reduce once per column.
        for (col, sum) in sums.iter_mut().enumerate() {
            let mut acc = *sum;
            for i in 0..r.len() {
                let w = i64::from(round_weight(scratch[i * cols + col], drops[i]));
                for j in 0..8 {
                    acc[j] += w * i64::from(digits[i][j]);
                }
            }
            *sum = acc;
        }
    }
    Ok(sums
        .into_iter()
        .map(|s| {
            E4(std::array::from_fn(|i| {
                signed60(i128::from(s[2 * i]) + (i128::from(s[2 * i + 1]) << 30))
            }))
        })
        .collect())
}

impl FullQwen4Catalog {
    /// The host may be a single-threaded Wasm page import. Fetch on the
    /// calling thread and parallelize disjoint row ranges within each page.
    pub(super) fn project_from(
        &self,
        name: &str,
        first: usize,
        coins: &[E4],
        mut get: impl FnMut(&str, usize) -> Result<Vec<u8>>,
    ) -> Result<(Vec<E4>, Vec<u8>)> {
        let t = self.tensor(name)?;
        let mut out = vec![E4::ZERO; t.dims[0]];
        let mut shifts = vec![0; coins.len()];
        for page in self.pages(name, first, coins.len())? {
            let bytes = get(name, page)?;
            self.verify_page(name, page, &bytes)?;
            let base = t.page_rows() * page;
            let start = base.max(first);
            let end = (base + t.page_rows()).min(first + coins.len());
            let range = start - first..end - first;
            let data = &bytes[(start - base) * t.row_bytes()..(end - base) * t.row_bytes()];
            let r = &coins[range.clone()];
            let s = &mut shifts[range];
            let mut merge = |partial: Vec<E4>| {
                for (dst, x) in out.iter_mut().zip(partial) {
                    *dst = dst.add(x);
                }
            };
            #[cfg(not(target_family = "wasm"))]
            if rayon::current_num_threads() > 1 && r.len() >= 128 {
                let chunk = r
                    .len()
                    .div_ceil(rayon::current_num_threads())
                    .max(64)
                    .next_multiple_of(8);
                let parts: Result<Vec<_>> = data
                    .par_chunks(chunk * t.row_bytes())
                    .zip(r.par_chunks(chunk))
                    .zip(s.par_chunks_mut(chunk))
                    .map(|((d, r), s)| project_rows(t, d, r, s))
                    .collect();
                for partial in parts? {
                    merge(partial);
                }
                continue;
            }
            merge(project_rows(t, data, r, s)?);
        }
        Ok((out, shifts))
    }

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
        self.tensor(name)?.values(&raw)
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
        self.tensor(name)?.matrix(&raw)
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
        self.info.matrix(raw)
    }

    /// Verify and decode a page of Q20 values, e.g. embeddings, norms or biases.
    pub fn values(&self, root: [u8; 32], name: &str, page: usize, raw: &[u8]) -> Result<Vec<i32>> {
        self.verify(root, name, page, raw)?;
        self.info.values(raw)
    }
}

impl TensorInfo {
    fn values(&self, raw: &[u8]) -> Result<Vec<i32>> {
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
        decode(self.kind(), raw, &mut out)?;
        for x in &mut out {
            *x = fixed::rescale(*x as i64, 4);
        }
        Ok(out)
    }

    fn matrix(&self, raw: &[u8]) -> Result<(Vec<i16>, Vec<u8>)> {
        let rows = raw.len() / self.row_bytes();
        let cols = self.dims[0];
        let mut out = vec![0; cols * rows];
        let mut shifts = vec![0; rows];
        let kind = self.kind();
        out.par_chunks_exact_mut(cols)
            .zip(shifts.par_iter_mut())
            .zip(raw.par_chunks_exact(self.row_bytes()))
            .try_for_each_init(
                || vec![0i32; cols],
                |scratch, ((dst, shift), data)| -> Result<()> {
                    decode(kind, data, scratch)?;
                    *shift = quantize(scratch, dst);
                    Ok(())
                },
            )?;
        Ok((out, shifts))
    }
}

pub(super) fn float_row(t: &TensorInfo, raw: &[u8], dst: &mut [f64]) -> Result<()> {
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
            decode(k, raw, &mut scratch[..dst.len()])?;
            for (x, &v) in dst.iter_mut().zip(&scratch) {
                *x = f64::from(v) / 16777216.;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_overflowing_scales_and_products() {
        for e in [22u16, 30, 31] {
            assert!(half(&(e << 10).to_le_bytes()).is_err());
        }
        assert!(single(f32::INFINITY.to_bits(), 0).is_err());
        assert!(single(128f32.to_bits(), 0).is_err());
        let mut raw = [0xff; 144];
        raw[..4].copy_from_slice(&[0, 60, 0, 0]);
        assert!(decode(Kind::Q4, &raw, &mut [0; 256]).is_err());
        let mut q8 = [0; 34];
        q8[..3].copy_from_slice(&[0, 64, 127]);
        assert!(decode(Kind::Q8, &q8, &mut [0; 32]).is_err());
    }

    #[test]
    fn signed_scales_and_codes() -> Result<()> {
        assert_eq!(half(&[1, 0])?, 1);
        assert_eq!(half(&[1, 128])?, -1);
        assert_eq!(half(&[0, 60])?, 1 << 24);
        assert_eq!(single((-237f32).to_bits(), 4)?, -237 * SCALE);
        assert_eq!(single(2f32.powi(-25).to_bits(), 0)?, 1);
        assert_eq!(single((-2f32.powi(-25)).to_bits(), 0)?, -1);

        let mut row = [0; 32];
        let mut iq = [0; 18];
        iq[0] = 1;
        iq[2] = 0xf0;
        decode(Kind::Iq4Nl, &iq, &mut row)?;
        assert_eq!((row[0], row[16]), (-127, 113));

        let mut q8 = [0; 34];
        q8[0] = 1;
        q8[1] = 128;
        q8[2] = 128;
        q8[3] = 127;
        decode(Kind::Q8, &q8, &mut row)?;
        assert_eq!((row[0], row[1]), (128, -127));
        Ok(())
    }

    #[test]
    fn tiled_projection_matches_materialized_rows() -> Result<()> {
        use spliff_core::field::P60;
        // Two blocks per row, different scales, negative codes, and a
        // partial last tile. Compare all four limbs against a wide dot.
        for kind in [
            Kind::Q4,
            Kind::Q5,
            Kind::Q6,
            Kind::Q8,
            Kind::Iq4Xs,
            Kind::Iq4Nl,
        ] {
            let (width, stride) = kind.layout();
            let t = TensorInfo {
                name: String::new(),
                dims: vec![2 * width, 19],
                ggml_type: kind as u32,
                shard: 0,
                offset: 0,
            };
            let mut raw: Vec<_> = (0..t.row_bytes() * t.rows())
                .map(|i| (i * 73 + i / 3) as u8)
                .collect();
            for (i, b) in raw.chunks_exact_mut(stride).enumerate() {
                let off = if kind == Kind::Q6 { 208 } else { 0 };
                b[off..off + 2].copy_from_slice(&[i as u8, [1, 148, 24][i % 3]]);
                if matches!(kind, Kind::Q4 | Kind::Q5) {
                    b[2..4].copy_from_slice(&[0, 17]);
                }
            }
            let coins: Vec<_> = (0..19u64)
                .map(|i| E4([P60 - 1 - i, i, 1 << 30, i * 0x123456789abc]))
                .collect();
            let (matrix, shifts) = t.matrix(&raw)?;
            let mut actual = vec![0; coins.len()];
            let projection = project_rows(&t, &raw, &coins, &mut actual)?;
            assert_eq!(actual, shifts);
            for (col, x) in projection.iter().enumerate() {
                let expected = E4(std::array::from_fn(|j| {
                    signed60(
                        matrix
                            .chunks_exact(t.dims[0])
                            .zip(&coins)
                            .map(|(row, k)| i128::from(row[col]) * i128::from(k.0[j]))
                            .sum(),
                    )
                }));
                assert_eq!(x, &expected, "{kind:?} column {col}");
            }
        }
        Ok(())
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

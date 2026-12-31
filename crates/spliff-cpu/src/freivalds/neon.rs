use spliff_verify::links::fold::{Row, TAU};
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(super) unsafe fn transpose(src: &[i8], inputs: usize, rows: usize, dst: &mut [i8]) {
    // Each stage exchanges one bit of the column index with a row bit.
    // Put even and odd results in separate halves so the next stage
    // again pairs adjacent registers. After four stages x[k] is column k.
    macro_rules! trn {
        ($x:ident, $even:ident, $odd:ident) => {{
            let prev = $x;
            for k in 0..8 {
                let (a, b) = (prev[2 * k], prev[2 * k + 1]);
                $x[k] = $even(a, b);
                $x[k + 8] = $odd(a, b);
            }
        }};
    }

    // Reuse nearby source cache lines while writing up to 64 bytes
    // of each destination column before moving to the next strip.
    for start in (0..rows).step_by(64) {
        for (i, columns) in dst.chunks_exact_mut(16 * rows).enumerate() {
            for j in (start..rows.min(start + 64)).step_by(16) {
                let p = src.as_ptr().add(j * inputs + 16 * i);
                let mut x: [_; 16] = std::array::from_fn(|r| vld1q_u8(p.add(r * inputs).cast()));
                trn!(x, vtrn1q_u8, vtrn2q_u8);
                let mut x = x.map(|v| vreinterpretq_u16_u8(v));
                trn!(x, vtrn1q_u16, vtrn2q_u16);
                let mut x = x.map(|v| vreinterpretq_u32_u16(v));
                trn!(x, vtrn1q_u32, vtrn2q_u32);
                let mut x = x.map(|v| vreinterpretq_u64_u32(v));
                trn!(x, vtrn1q_u64, vtrn2q_u64);
                for (k, v) in x.into_iter().enumerate() {
                    vst1q_u8(
                        columns.as_mut_ptr().add(k * rows + j).cast(),
                        vreinterpretq_u8_u64(v),
                    );
                }
            }
        }
    }
}

/// Four signed challenge bytes per SDOT lane, shared by all channel strips.
pub struct IntegerFold<'a> {
    quads: Vec<[i32; TAU]>,
    tail: &'a [Row],
}

impl<'a> IntegerFold<'a> {
    pub fn new(alpha: &'a [Row]) -> Option<Self> {
        if !crate::Isa::dotprod()
            || !(1..=65536).contains(&alpha.len())
            || alpha
                .as_flattened()
                .iter()
                .any(|&a| i8::try_from(a).is_err())
        {
            return None;
        }
        let (rows, tail) = alpha.as_chunks::<4>();
        let quads = rows
            .iter()
            .map(|group| std::array::from_fn(|j| i32::from_ne_bytes(group.map(|r| r[j] as u8))))
            .collect();
        Some(Self { quads, tail })
    }

    /// Fold 64 contiguous channels. Every sum fits i32 even at 65536 * 128 * 128.
    pub fn bytes(&self, x: &[i8], stride: usize, dst: &mut [[i32; TAU]; 64]) {
        let full = self.quads.len() * 4;
        let rows = full + self.tail.len();
        assert!(stride >= 64 && x.len() >= 64 && rows - 1 <= (x.len() - 64) / stride);
        // SAFETY: construction checks dotprod and the bound covers all
        // four 16-byte loads in every complete row.
        unsafe { contract_bytes(x, stride, &self.quads, dst) };
        for (i, row) in self.tail.iter().enumerate() {
            for (sums, &value) in dst.iter_mut().zip(&x[(full + i) * stride..]) {
                for (sum, &a) in sums.iter_mut().zip(row) {
                    *sum += i32::from(value) * i32::from(a);
                }
            }
        }
    }
}

// Six challenges by 16 channels use 24 accumulator registers. Each
// pair of ZIP stages groups four successive rows of a channel for SDOT.
#[target_feature(enable = "neon,dotprod")]
unsafe fn contract_bytes(
    x: &[i8],
    stride: usize,
    quads: &[[i32; TAU]],
    dst: &mut [[i32; TAU]; 64],
) {
    const BATCH: usize = 6;
    const { assert!(TAU % BATCH == 0) };
    for (block, tile) in dst.chunks_exact_mut(16).enumerate() {
        for start in (0..TAU).step_by(BATCH) {
            let mut sums = [[vdupq_n_s32(0); 4]; BATCH];
            for (i, quad) in quads.iter().enumerate() {
                let p = x.as_ptr().add(4 * i * stride + block * 16);
                let a = vld1q_s8(p);
                let b = vld1q_s8(p.add(stride));
                let c = vld1q_s8(p.add(2 * stride));
                let d = vld1q_s8(p.add(3 * stride));
                let ab0 = vreinterpretq_s16_s8(vzip1q_s8(a, b));
                let ab1 = vreinterpretq_s16_s8(vzip2q_s8(a, b));
                let cd0 = vreinterpretq_s16_s8(vzip1q_s8(c, d));
                let cd1 = vreinterpretq_s16_s8(vzip2q_s8(c, d));
                let data = [
                    vreinterpretq_s8_s16(vzip1q_s16(ab0, cd0)),
                    vreinterpretq_s8_s16(vzip2q_s16(ab0, cd0)),
                    vreinterpretq_s8_s16(vzip1q_s16(ab1, cd1)),
                    vreinterpretq_s8_s16(vzip2q_s16(ab1, cd1)),
                ];
                for j in 0..BATCH {
                    let coeff = vreinterpretq_s8_s32(vdupq_n_s32(quad[start + j]));
                    for k in 0..4 {
                        sums[j][k] = vdotq_s32(sums[j][k], data[k], coeff);
                    }
                }
            }
            for (j, vectors) in sums.into_iter().enumerate() {
                // Four vectors hold 16 consecutive signed channel sums.
                let lanes: [i32; 16] = std::mem::transmute(vectors);
                for (row, value) in tile.iter_mut().zip(lanes) {
                    row[start + j] = value;
                }
            }
        }
    }
}

#[test]
fn signed_byte_strips_match_scalar() {
    assert!(IntegerFold::new(&[]).is_none());
    assert!(IntegerFold::new(&[[128; TAU]]).is_none());
    assert!(IntegerFold::new(&[[-129; TAU]]).is_none());
    if !crate::Isa::dotprod() {
        assert!(IntegerFold::new(&[[1; TAU]]).is_none());
        return;
    }
    for n in [1, 3, 4, 64, 65, 66, 67, 513] {
        let alpha: Vec<Row> = (0..n)
            .map(|i| std::array::from_fn(|j| (i * 31 + j * 47 + 128) as i8 as i16))
            .collect();
        let x: Vec<_> = (0..n * 67).map(|i| (i * 37 + 17) as i8).collect();
        let mut dst = [[i32::MAX; TAU]; 64];
        IntegerFold::new(&alpha)
            .unwrap()
            .bytes(&x[3..], 67, &mut dst);
        for (k, row) in dst.iter().enumerate() {
            for t in 0..TAU {
                let want: i32 = alpha
                    .iter()
                    .enumerate()
                    .map(|(i, a)| i32::from(a[t]) * i32::from(x[3 + 67 * i + k]))
                    .sum();
                assert_eq!(row[t], want, "rows={n} channel={k} challenge={t}");
            }
        }
    }
}

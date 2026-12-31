//! Integer folds on Apple Silicon and the legacy striped Bin1 SGEMM.
//! Only the latter expands a witness stripe to f32.
use rayon::prelude::*;
use zeroize::Zeroizing;

#[cfg(target_arch = "aarch64")]
mod integer;
#[cfg(target_arch = "aarch64")]
pub use integer::{native_m2_max, IntegerFold};

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const MAX_WIDTH: usize = 524_288;
const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

fn unpack(src: &[u32], dest: &mut [f32]) {
    assert_eq!(dest.len(), src.len() * 32);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: exact output length above, four floats per store.
        return unsafe { unpack_neon(src, dest) };
    }
    for (&bits, dst) in src.iter().zip(dest.chunks_exact_mut(32)) {
        for (i, x) in dst.iter_mut().enumerate() {
            *x = ((bits >> i) & 1) as f32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_neon(src: &[u32], dest: &mut [f32]) {
    let one = vdupq_n_u32(1f32.to_bits());
    let masks = bit_masks();
    for (&bits, dst) in src.iter().zip(dest.chunks_exact_mut(32)) {
        let x = vdupq_n_u32(bits);
        for (i, m) in masks.iter().enumerate() {
            let lanes = vandq_u32(vtstq_u32(x, *m), one);
            vst1q_f32(dst.as_mut_ptr().add(4 * i), vreinterpretq_f32_u32(lanes));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn bit_masks() -> [uint32x4_t; 8] {
    std::array::from_fn(|i| {
        let bit = 1u32 << (4 * i);
        vld1q_u32([bit, bit << 1, bit << 2, bit << 3].as_ptr())
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_signed(pos: &[u32], neg: &[u32], j: &mut [f32]) {
    let masks = bit_masks();
    let one = vdupq_n_u32(1f32.to_bits());
    // Equal bits cancel. Select -1 only when the negative mask is set.
    for ((&a, &b), dst) in pos.iter().zip(neg).zip(j.chunks_exact_mut(32)) {
        let diff = vdupq_n_u32(a ^ b);
        let neg = vdupq_n_u32(b);
        for (i, m) in masks.iter().enumerate() {
            let sign = vshlq_n_u32::<31>(vtstq_u32(neg, *m));
            let lanes = vandq_u32(vtstq_u32(diff, *m), vorrq_u32(one, sign));
            vst1q_f32(dst.as_mut_ptr().add(4 * i), vreinterpretq_f32_u32(lanes));
        }
    }
}

/// Public J, expanded once per table. W is never expanded beyond a stripe.
pub struct Projection {
    stride: usize,
    rows: usize,
    j: Vec<f32>,
}

impl Projection {
    pub fn new(stride: usize, masks: &[u32]) -> Self {
        Self::build(stride, masks, true)
    }

    /// Expand on this thread when a caller holds a shared initialization
    /// lock or is serving a Rayon worker from a scoped device thread.
    pub fn new_serial(stride: usize, masks: &[u32]) -> Self {
        Self::build(stride, masks, false)
    }

    fn build(stride: usize, masks: &[u32], parallel: bool) -> Self {
        assert!((1..=MAX_WIDTH / 32).contains(&stride));
        let rows = masks.len() / (2 * stride);
        assert!(rows <= 4096 && masks.len() == 2 * stride * rows);
        let mut j = vec![0.; rows * stride * 32];
        let (pos, neg) = masks.split_at(rows * stride);
        let expand = |dst: &mut [f32], pos: &[u32], neg: &[u32]| {
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: each mask word has exactly 32 output lanes.
                return unsafe { unpack_signed(pos, neg, dst) };
            }
            for ((&a, &b), lanes) in pos.iter().zip(neg).zip(dst.chunks_exact_mut(32)) {
                for (i, x) in lanes.iter_mut().enumerate() {
                    *x = ((a >> i) & 1) as f32 - ((b >> i) & 1) as f32;
                }
            }
        };
        const WORDS: usize = 4096;
        if parallel && pos.len() >= 2 * WORDS {
            j.par_chunks_mut(WORDS * 32)
                .zip(pos.par_chunks(WORDS))
                .zip(neg.par_chunks(WORDS))
                .for_each(|((dst, a), b)| expand(dst, a, b));
        } else {
            expand(&mut j, pos, neg);
        }
        Self { stride, rows, j }
    }

    pub fn project(&self, w: &[u32]) -> Vec<i32> {
        let mut out = Vec::new();
        self.project_into(w, &mut Default::default(), &mut out);
        out
    }

    pub fn project_into(
        &self,
        w: &[u32],
        scratch: &mut ProjectionScratch,
        out: &mut Vec<i32>,
    ) {
        self.multiply(0, self.stride, w, scratch);
        out.clear();
        out.extend(scratch.y.iter().map(|&x| x as i32));
    }

    // A physical panel can start or end inside a low tensor factor.
    fn multiply(&self, offset: usize, len: usize, w: &[u32], scratch: &mut ProjectionScratch) {
        assert!(len > 0 && len <= self.stride && offset <= self.stride - len);
        let n = w.len() / len;
        assert!((1..=1024).contains(&n) && n * len == w.len());
        let y = &mut scratch.y;
        y.resize(self.rows * n, 0.);
        if self.rows != 0 {
            // SAFETY: J[rows,m], stripe[n,k], Y[rows,n]. start + k <= m.
            // |partial sum| <= m <= 524288 for every accumulation order.
            stripes(w, len, &mut scratch.stripe, |start, k, wf| unsafe {
                cblas_sgemm(
                    ROW_MAJOR,
                    NO_TRANS,
                    TRANS,
                    self.rows as i32,
                    n as i32,
                    k as i32,
                    1.,
                    self.j.as_ptr().add(offset * 32 + start),
                    (self.stride * 32) as i32,
                    wf.as_ptr(),
                    k as i32,
                    if start == 0 { 0. } else { 1. },
                    y.as_mut_ptr(),
                    n as i32,
                );
            });
        }
    }
}

#[derive(Default)]
pub struct ProjectionScratch {
    y: Vec<f32>,
    stripe: Vec<f32>,
}

impl zeroize::Zeroize for ProjectionScratch {
    fn zeroize(&mut self) {
        for buf in [&mut self.y, &mut self.stripe] {
            if !buf.is_empty() {
                zeroize::Zeroize::zeroize(buf);
            }
        }
    }
}

impl Drop for ProjectionScratch {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(self);
    }
}

fn stripes(w: &[u32], stride: usize, wf: &mut Vec<f32>, mut run: impl FnMut(usize, usize, &[f32])) {
    let n = w.len() / stride;
    let words = stride.min(8192 / n);
    wf.resize(words * 32 * n, 0.); // 1 MiB maximum
    for start in (0..stride).step_by(words) {
        let len = (stride - start).min(words);
        for (col, dst) in w.chunks_exact(stride).zip(wf.chunks_exact_mut(len * 32)) {
            unpack(&col[start..start + len], dst);
        }
        run(start * 32, len * 32, wf);
    }
}

pub fn fold(w: &[u32], stride: usize, alpha: &[i8]) -> Vec<i32> {
    let n = alpha.len();
    assert!(
        (1..=1024).contains(&n)
            && (1..=MAX_WIDTH / 32).contains(&stride)
            && w.len() == n * stride
    );
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: w contains n whole columns and each 32-lane output fits.
        let mut z = vec![0; stride * 32];
        unsafe { fold_neon(w, stride, alpha, &mut z) };
        return z;
    }
    let alpha: Vec<_> = alpha.iter().map(|&x| x as f32).collect();
    let mut z = Zeroizing::new(vec![0f32; stride * 32]);
    let mut scratch = Zeroizing::new(Vec::new());
    // SAFETY: alpha[1,n] W[n,k], output Z[start..start+k].
    // Signed byte weights bound all partial sums by 1024*128 < 2^24.
    stripes(w, stride, &mut scratch, |start, k, wf| unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            1,
            k as i32,
            n as i32,
            1.,
            alpha.as_ptr(),
            n as i32,
            wf.as_ptr(),
            k as i32,
            0.,
            z.as_mut_ptr().add(start),
            k as i32,
        );
    });
    z.iter().map(|&x| x as i32).collect()
}

// SGEMM has only one output row here. Accumulate a word in registers
// instead of unpacking W a second time. |sum| <= 1024 * 128.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
/// # Safety
/// NEON must be available and `w` must contain `alpha.len()` whole
/// columns of `stride` words, with room for `stride * 32` outputs.
pub unsafe fn fold_neon(w: &[u32], stride: usize, alpha: &[i8], z: &mut [i32]) {
    let masks = bit_masks();
    for (word, dst) in z.chunks_exact_mut(32).enumerate() {
        let mut sums = [vdupq_n_s32(0); 8];
        for (col, &a) in w.chunks_exact(stride).zip(alpha) {
            let x = vdupq_n_u32(col[word]);
            let weight = vdupq_n_s32(i32::from(a));
            for (sum, &mask) in sums.iter_mut().zip(&masks) {
                let live = vreinterpretq_s32_u32(vtstq_u32(x, mask));
                *sum = vaddq_s32(*sum, vandq_s32(live, weight));
            }
        }
        for (i, &sum) in sums.iter().enumerate() {
            vst1q_s32(dst.as_mut_ptr().add(4 * i), sum);
        }
    }
}

/// Project each low-factor interval exactly in f32, then apply the two
/// public outer signs in i64. No expanded copy of the tensor or witness.
#[cfg(target_arch = "aarch64")]
pub(crate) fn tensor(
    fl: &spliff_verify::folded::FoldedLayout,
    tables: &[Vec<u64>],
    j: &spliff_verify::tensor_bin1::TensorBin1,
) -> Option<Vec<i32>> {
    use spliff_verify::tensor_bin1::R;
    let k = fl.k;
    let n3 = 1usize << j.l3;
    let low = Projection {
        stride: n3 / 32,
        rows: R,
        j: j.b3.iter().map(|&x| f32::from(x)).collect(),
    };
    assert!(n3 >= 64 && n3 <= MAX_WIDTH && low.j.len() == R * n3);
    let mut scratch = ProjectionScratch::default();
    let max_span = fl.w_rings.iter().copied().max()?.min(n3 / 64);
    let mut words = Zeroizing::new(vec![0u32; 2 * max_span * k]);
    let mut sums = Zeroizing::new(vec![0i64; R * k]);
    for (t, table) in tables.iter().enumerate() {
        let wr = fl.w_rings[t];
        for (p, panel) in table.chunks_exact(k * wr).enumerate() {
            let mut first = 0;
            while first < wr {
                let base = fl.j_base(t, p) + (first * 64) as u64;
                let i3 = base as usize & (n3 - 1);
                let span = (wr - first).min((n3 - i3) / 64);
                let words = &mut words[..2 * span * k];
                for (dst, col) in words.chunks_exact_mut(2 * span).zip(panel.chunks_exact(wr)) {
                    for (pair, &word) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&col[first..]) {
                        *pair = [word as u32, (word >> 32) as u32];
                    }
                }
                low.multiply(i3 / 32, 2 * span, words, &mut scratch);
                let i1 = (base >> (j.l2 + j.l3)) as usize;
                let i2 = (base >> j.l3) as usize & ((1 << j.l2) - 1);
                for (r, (dst, dots)) in sums.chunks_mut(k).zip(scratch.y.chunks(k)).enumerate() {
                    let sign = j.s1[(r << j.l1) + i1] * j.s2[(r << j.l2) + i2];
                    if sign != 0 {
                        for (y, &x) in dst.iter_mut().zip(dots) {
                            *y += i64::from(sign) * x as i64;
                        }
                    }
                }
                first += span;
            }
        }
    }
    let mut out = vec![0; k * R];
    for (a, col) in out.chunks_exact_mut(R).enumerate() {
        for (v, row) in col.iter_mut().zip(sums.chunks_exact(k)) {
            *v = i32::try_from(row[a]).ok()?;
        }
    }
    Some(out)
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn wide_signed_projection_matches_popcount() {
        for (rows, cols, stride) in [(1024, 128, 67), (4096, 19, 3)] {
            let mut state = 17u32;
            let mut words = |n| {
                (0..n)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        state
                    })
                    .collect::<Vec<_>>()
            };
            let masks = words(2 * rows * stride);
            let w = words(cols * stride);
            let y = Projection::new(stride, &masks).project(&w);
            assert_eq!(y.len(), rows * cols);
            let (pos, neg) = masks.split_at(rows * stride);
            for (r, row) in y.chunks_exact(cols).enumerate() {
                for (&v, col) in row.iter().zip(w.chunks_exact(stride)) {
                    let mut want = 0;
                    for (i, &x) in col.iter().enumerate() {
                        want += (x & pos[r * stride + i]).count_ones() as i32;
                        want -= (x & neg[r * stride + i]).count_ones() as i32;
                    }
                    assert_eq!(v, want);
                }
            }
        }
    }
}

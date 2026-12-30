//! Expand at most one witness stripe to f32 per Bin1 multiply. Accelerate
//! selects the execution units. A single signed fold on ARM consumes
//! packed words directly, after the transcript has supplied its weights.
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
        assert!((1..=crate::panel::MAX_WIDTH / 32).contains(&stride));
        let rows = masks.len() / (2 * stride);
        assert!(rows <= 256 && masks.len() == 2 * stride * rows);
        let mut j = vec![0.; rows * stride * 32];
        let (pos, neg) = masks.split_at(rows * stride);
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: both mask halves contain exactly j.len()/32 words.
            unsafe {
                unpack_signed(pos, neg, &mut j);
            }
            return Self { stride, rows, j };
        }
        unpack(pos, &mut j);
        let mut tmp = vec![0.; stride * 32];
        for (src, dst) in neg
            .chunks_exact(stride)
            .zip(j.chunks_exact_mut(stride * 32))
        {
            unpack(src, &mut tmp);
            for (v, x) in dst.iter_mut().zip(&tmp) {
                *v -= x;
            }
        }
        Self { stride, rows, j }
    }

    pub fn project(&self, w: &[u32]) -> Vec<i32> {
        let mut out = Vec::new();
        self.project_into(w, &mut Default::default(), &mut out);
        out
    }

    pub(super) fn project_into(
        &self,
        w: &[u32],
        scratch: &mut ProjectionScratch,
        out: &mut Vec<i32>,
    ) {
        let n = w.len() / self.stride;
        assert!((1..=1024).contains(&n) && n * self.stride == w.len());
        let y = &mut scratch.y;
        y.resize(self.rows * n, 0.);
        if self.rows != 0 {
            // SAFETY: J[rows,m], stripe[n,k], Y[rows,n]. start + k <= m.
            // |partial sum| <= m <= 524288 for every accumulation order.
            stripes(w, self.stride, &mut scratch.stripe, |start, k, wf| unsafe {
                cblas_sgemm(
                    ROW_MAJOR,
                    NO_TRANS,
                    TRANS,
                    self.rows as i32,
                    n as i32,
                    k as i32,
                    1.,
                    self.j.as_ptr().add(start),
                    (self.stride * 32) as i32,
                    wf.as_ptr(),
                    k as i32,
                    if start == 0 { 0. } else { 1. },
                    y.as_mut_ptr(),
                    n as i32,
                );
            });
        }
        out.clear();
        out.extend(y.iter().map(|&x| x as i32));
    }
}

#[derive(Default)]
pub(super) struct ProjectionScratch {
    y: Vec<f32>,
    stripe: Vec<f32>,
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
            && (1..=crate::panel::MAX_WIDTH / 32).contains(&stride)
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
    let mut z = vec![0f32; stride * 32];
    // SAFETY: alpha[1,n] W[n,k], output Z[start..start+k].
    // Signed byte weights bound all partial sums by 1024*128 < 2^24.
    stripes(w, stride, &mut Vec::new(), |start, k, wf| unsafe {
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
    z.into_iter().map(|x| x as i32).collect()
}

// SGEMM has only one output row here. Accumulate a word in registers
// instead of unpacking W a second time. |sum| <= 1024 * 128.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fold_neon(w: &[u32], stride: usize, alpha: &[i8], z: &mut [i32]) {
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_at_bounds_and_across_stripes() {
        for (k, m) in [(1, 2048), (1024, 1), (19, 77), (128, 1904), (65, 257)] {
            let mut w = vec![!0u32; k * m];
            let mut j = vec![0; 4 * m];
            j[..m].fill(!0);
            j[3 * m..].fill(!0);
            let alpha = vec![127; k];
            let y = Projection::new(m, &j).project(&w);
            let z = fold(&w, m, &alpha);
            assert_eq!(y[..k], vec![32 * m as i32; k]);
            assert_eq!(y[k..], vec![-32 * m as i32; k]);
            assert_eq!(z, vec![127 * k as i32; 32 * m]);
            for (i, x) in w.iter_mut().chain(&mut j).enumerate() {
                *x = (i as u32).wrapping_mul(0x9e3779b9);
            }
            let alpha: Vec<i8> = (0..k).map(|x| x.wrapping_mul(99) as i8).collect();
            let y = Projection::new(m, &j).project(&w);
            let z = fold(&w, m, &alpha);
            let u = crate::product::counts(crate::Isa::Scalar, &j, &w, m);
            assert_eq!(
                y,
                (0..2 * k).map(|i| u[i] - u[i + 2 * k]).collect::<Vec<_>>()
            );
            assert_eq!(z, crate::product::fold(crate::Isa::Scalar, &w, m, &alpha));
        }
    }
}

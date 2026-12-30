//! Host kernels for B4 tensor projection.

pub(super) type Update = fn(&mut [i32], &[u64], u64, u64);

pub(super) fn select_update() -> Update {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512vpopcntdq")
        {
            // SAFETY: both CPU and OS support the vector popcount.
            return |y, x, live, neg| unsafe { vector(y, x, live, neg) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected above.
            return |y, x, live, neg| unsafe { avx2(y, x, live, neg) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        |y, x, live, neg| tiled(y, x, live, neg, crate::binary::projection_counts_neon)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    update
}

// popcount((x xor neg) & live) - popcount(neg) is the signed dot.
// The bias is shared across all columns and removed once per panel.
#[inline(always)]
fn update(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    for (y, &x) in dst.iter_mut().zip(src) {
        *y += ((x ^ neg) & live).count_ones() as i32;
    }
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
fn tiled(
    dst: &mut [i32],
    src: &[u64],
    live: u64,
    neg: u64,
    count: impl Fn(&[u64; 8], u64, u64) -> [i32; 8],
) {
    let n = src.len().min(dst.len()) / 8 * 8;
    for (out, row) in dst[..n]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<8>().0)
    {
        for (v, c) in out.iter_mut().zip(count(row, live, neg)) {
            *v += c;
        }
    }
    update(&mut dst[n..], &src[n..], live, neg);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn vector(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    tiled(dst, src, live, neg, |row, live, neg| {
        // SAFETY: this kernel requires the same two CPU features.
        unsafe { crate::binary::projection_counts(row, live, neg) }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(dst: &mut [i32], src: &[u64], live: u64, neg: u64) {
    tiled(dst, src, live, neg, |row, live, neg| {
        // SAFETY: this kernel requires AVX2.
        unsafe { crate::binary::projection_counts_avx2(core::slice::from_ref(row), &[[live, neg]]) }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_projection_with_bias() {
        let x: Vec<_> = (0..37u64)
            .map(|i| i.wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        for (pos, neg) in [(0, u64::MAX), (0x15551, 0xaa0a), (!0x345, 0x345)] {
            let mut got = vec![11; x.len()];
            select_update()(&mut got, &x, pos | neg, neg);
            for (&v, &word) in got.iter().zip(&x) {
                assert_eq!(
                    v - neg.count_ones() as i32,
                    11 + (word & pos).count_ones() as i32 - (word & neg).count_ones() as i32
                );
            }
        }
    }
}

//! Run independent widening products on the integer and NEON pipelines.
use super::{Pointwise, Spectrum};
use core::arch::aarch64::*;

pub(super) fn add(dst: &mut Pointwise, row: &[Spectrum], input: &[Spectrum]) {
    // Two 32-column tiles occupy 64 KiB. Each pass consumes a contiguous
    // 64-byte group, with six scalar accumulators and one NEON pair.
    for (xs, ys) in row.chunks(32).zip(input.chunks(32)) {
        for (i, out) in dst.0.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let (head, tail) = out.split_at_mut(6);
            let mut sums: [u128; 6] = head.try_into().unwrap();
            // SAFETY: NEON is enabled. Each vector is exactly two u64s
            // and the value conversions need no pointer alignment.
            unsafe {
                let [mut lo, mut mid, mut hi] = [vdupq_n_u64(0); 3];
                for (a, b) in xs.iter().zip(ys) {
                    let a = &a.as_chunks::<8>().0[i];
                    let b = &b.as_chunks::<8>().0[i];
                    for k in 0..6 {
                        sums[k] += u128::from(a[k]) * u128::from(b[k]);
                    }
                    let x = core::mem::transmute::<[u64; 2], uint64x2_t>([a[6], a[7]]);
                    let y = core::mem::transmute::<[u64; 2], uint64x2_t>([b[6], b[7]]);
                    let (l, h) = (vmovn_u64(x), vshrn_n_u64::<32>(x));
                    let (r, g) = (vmovn_u64(y), vshrn_n_u64::<32>(y));
                    // Base 2^32. Both cross products use 32 x 28 bits,
                    // so their sum plus the low carry fits in 61 bits.
                    let low = vmull_u32(l, r);
                    let cross = vmlal_u32(vmull_u32(l, g), h, r);
                    let middle = vsraq_n_u64::<32>(cross, low);
                    lo = vaddw_u32(lo, vmovn_u64(low));
                    mid = vaddw_u32(mid, vmovn_u64(middle));
                    hi = vsraq_n_u64::<32>(vmlal_u32(hi, h, g), middle);
                }
                // Per product the top digit is < 2^56. Sum the three
                // digits independently and propagate carries only once.
                let [lo, mid, hi] = [lo, mid, hi].map(|v| core::mem::transmute::<_, [u64; 2]>(v));
                for k in 0..2 {
                    tail[k] +=
                        u128::from(lo[k]) + (u128::from(mid[k]) << 32) + (u128::from(hi[k]) << 64);
                }
            }
            head.copy_from_slice(&sums);
        }
    }
}

#[cfg(all(test, feature = "std"))]
#[test]
fn pointwise_full_block_comparison() {
    use super::{MAX_COLUMNS, P60};
    use core::hint::black_box;
    use std::time::Instant;

    let mut seed = 0x7a73_aa59_d825_2de7u64;
    let mut block = || {
        (0..MAX_COLUMNS)
            .map(|_| {
                core::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed % P60
                })
            })
            .collect::<Vec<Spectrum>>()
    };
    let (a, b) = (block(), block());
    let mut expected = Pointwise::new();
    expected.scalar(&a, &b);
    let mut got = Pointwise::new();
    got.add(&a, &b);
    assert_eq!(got.0, expected.0);

    // Timings are diagnostic only. A busy CI machine must not make
    // arithmetic tests flaky.
    if std::env::var_os("SPLIFF_TIME_POINTWISE").is_none() {
        return;
    }
    let sample = |kernel: fn(&mut Pointwise, &[Spectrum], &[Spectrum])| {
        let start = Instant::now();
        for _ in 0..16 {
            let mut acc = Pointwise::new();
            kernel(&mut acc, black_box(&a), black_box(&b));
            black_box(&acc);
        }
        start.elapsed().as_nanos() / 16
    };
    let mut times = [[0; 15]; 2];
    for i in 0..15 {
        for j in [i % 2, 1 - i % 2] {
            times[j][i] = sample([Pointwise::scalar, Pointwise::add][j]);
        }
    }
    let [scalar, neon] = times.map(|mut v| {
        v.sort_unstable();
        v[7]
    });
    eprintln!("Pointwise median ns per block, scalar {scalar}, NEON {neon}");
}

//! Public Bin1 evaluation. A full lookup table costs 768 bytes per input
//! bit. Keep only a cache-sized stripe per worker and seek the same XOF to
//! that stripe in each of the 256 rows.
use crate::{contract::subsets, field::*};
use rayon::prelude::*;

pub fn bin1_verifier_dot(seed: &[u8; 32], h: usize, jy: &[F], rows: &[F]) -> F {
    const STRIPE: usize = 1024;
    assert_eq!(jy.len(), 256);
    assert_eq!(rows.len(), h);
    assert_eq!(h % 64, 0);
    let stream = blake3::Hasher::new_keyed(seed).finalize_xof();
    rows.par_chunks(STRIPE)
        .enumerate()
        .map(|(i, stripe)| {
            let tabs: Vec<_> = stripe.chunks_exact(8).map(subsets).collect();
            let mut reader = stream.clone();
            let mut buf = [0u8; STRIPE / 4];
            let used = &mut buf[..stripe.len() / 4];
            let mut total = ZERO;
            for (b, &weight) in jy.iter().enumerate() {
                reader.set_position(((b * h + i * STRIPE) / 4) as u64);
                reader.fill(used);
                // Each 16-byte chunk holds two masks for the same 64 bits.
                // Reduce once per row. Each unsigned sum is below 2^68.
                let mut plus = [0u128; 3];
                let mut minus = [0u128; 3];
                for (group, masks) in tabs.chunks_exact(8).zip(used.chunks_exact(16)) {
                    for j in 0..8 {
                        let a = group[j][masks[j] as usize];
                        let b = group[j][masks[j + 8] as usize];
                        for k in 0..3 {
                            plus[k] += a.0[k] as u128;
                            minus[k] += b.0[k] as u128;
                        }
                    }
                }
                total += weight * (F(plus.map(reduce_u128)) - F(minus.map(reduce_u128)));
            }
            total
        })
        .reduce(|| ZERO, |a, b| a + b)
}

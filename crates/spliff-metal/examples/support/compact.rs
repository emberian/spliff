use spliff_core::{
    b4::{key, spectrum, CompactHash, PRIMES},
    field::{B4_N, B4_RANK},
    B4Ring,
};
use spliff_prover::FoldedTableState;

pub fn input(hash: CompactHash, rows: usize) -> Vec<u32> {
    (0..rows * hash.input_words())
        .map(|i| {
            (i as u32 + 1)
                .wrapping_mul(0x9e3779b9)
                .rotate_left((i % 31) as u32)
        })
        .collect()
}

/// Recommit the signed fold without imposing the direct proof's quotient bound.
pub fn verify_folded_b4(state: &FoldedTableState) {
    let mut check = [B4Ring::default(); B4_RANK];
    let key = key(state.folded_z.len().div_ceil(B4_N));
    for (block, keys) in state.folded_z.chunks(B4_N).zip(key.chunks_exact(B4_RANK)) {
        let values = spectrum(block.iter().copied());
        for (out, k) in check.iter_mut().zip(keys) {
            for (dst, a, b, p) in [
                (&mut out.p1, &values.p1, &k.p1, PRIMES[0]),
                (&mut out.p2, &values.p2, &k.p2, PRIMES[1]),
            ] {
                for i in 0..B4_N {
                    dst[i] = ((u64::from(dst[i]) + u64::from(a[i]) * u64::from(b[i]))
                        % u64::from(p)) as u32;
                }
            }
        }
    }
    assert!(state.folded_b4_cm == check);
}

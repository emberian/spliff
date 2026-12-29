//! An input v = b*x is used twice, by its selection equation and a
//! Freivalds input. Both openings must read sum(2^j bit_j) - 128*b.
//! Physical order is [feature block, token, 32 features, 8 bits] so a
//! token never keeps another token's ring live.
use crate::positive_cone::Cone;

/// The generic packer owns the ordinary bit planes. Routed columns are
/// written exactly once, directly into disjoint token-local ring slices.
/// The public schedule touches every row, including unselected experts.
pub fn pack(c: &Cone, bits: &mut [u32], public: bool) {
    use rayon::prelude::*;
    let d = c.lanes();
    let mut routed = vec![false; c.cells.len()];
    for col in &c.routed_banks {
        routed[col.first..][..col.width].fill(true);
    }
    crate::backend::ordinary(c, bits, &routed);
    let mut jobs = Vec::with_capacity(c.routed_banks.len());
    let mut rest = bits;
    let mut cursor = 0;
    for col in &c.routed_banks {
        let at = col.start / 256 * d * 8;
        let n = col.width.div_ceil(32) * d * 8;
        let (dst, tail) = rest[at - cursor..].split_at_mut(n);
        jobs.push((col, dst));
        cursor = at + n;
        rest = tail;
    }
    jobs.into_par_iter().for_each(|(col, dst)| {
        dst.fill(0);
        for (t, row) in c.values.chunks_exact(c.cells.len()).enumerate() {
            let bit = row[col.selector];
            if !public && bit == 0 {
                continue;
            }
            for (j, x) in row[col.first..][..col.width].chunks_exact(4).enumerate() {
                // The logical trace already stores v = bit*x. Gating the
                // offset as well gives bit*(x+128), including x = -128.
                let bytes = std::array::from_fn(|k| (x[k] + 128 * bit) as u8);
                dst[(j / 8 * d + t) * 8 + j % 8] = u32::from_le_bytes(bytes);
            }
        }
    });
}

// Count real tokens only. Also coalesce rank copies of each input ring,
// counting a group as skipped iff every rank of the expert was skipped.
pub fn report(c: &Cone, bits: &[u32], live: Option<&[u8]>) {
    if c.routed_banks.is_empty() {
        return;
    }
    let mut groups = std::collections::BTreeMap::new();
    for col in &c.routed_banks {
        let bank = &c.gemms[col.gemm];
        let expert = (col.first - bank.inputs[0][0].i as usize) / col.width;
        let id = bank.matrices[expert];
        for j in 0..col.width.div_ceil(32) {
            let used = groups.entry((id, j)).or_insert(0u128);
            for t in 0..c.tokens.len() {
                let i = (col.start / 256 + j) * c.lanes() + t;
                let skip = match live {
                    Some(mask) => mask[i] == 0,
                    None => bits[i * 8..][..8].iter().all(|&x| x == 0),
                };
                if !skip {
                    *used |= 1 << t;
                }
            }
        }
    }
    let total = groups.len() * c.tokens.len();
    let zero = total
        - groups
            .values()
            .map(|x| x.count_ones() as usize)
            .sum::<usize>();
    println!(
        "expert_groups={total} expert_groups_skipped={zero} expert_skip_pct={:.6}",
        100. * zero as f64 / total as f64
    );
}

#[cfg(test)]
mod tests {
    use super::pack;
    use crate::moe_transformer::{run, Model, Shape};
    use crate::positive_cone::Mode;

    #[test]
    fn routed_bytes_cover_signed_range_and_have_no_inactive_sign() {
        let m = Model::new(Shape::SMALL, Some([91; 32]));
        let (_, mut c) = run(&m, &[3, 4], 1, Mode::Prove, None);
        let col = &c.routed_banks[0];
        let mut bits = vec![0; c.bits * c.lanes() / 32];
        let i = col.start * c.lanes() / 32;
        for x in -128..=127 {
            for b in 0..=1 {
                c.values[col.selector] = b;
                c.values[col.first] = x * b;
                pack(&c, &mut bits, true);
                let byte = (bits[i] & 255) as i32;
                assert_eq!(byte, b * (x + 128));
                assert_eq!(byte - 128 * b, x * b);
            }
        }
    }

    #[test]
    fn every_gate_up_and_down_ring_is_token_local() {
        for (d, n) in [(16, 1), (32, 32), (64, 33), (64, 65)] {
            let sh = Shape {
                d,
                experts: 8,
                k: 3,
                ..Shape::SMALL
            };
            let m = Model::new(sh, Some([28; 32]));
            let (_, c) = run(&m, &vec![3; n], 1, Mode::Prove, None);
            let mut bits = vec![0; c.bits * c.lanes() / 32];
            let mut reference = bits.clone();
            crate::metal::activations_into(&c, &mut reference);
            c.pack_routed(&mut reference);
            for public in [false, true] {
                pack(&c, &mut bits, public);
                assert!(bits == reference, "packed trace differs");
            }
            assert_eq!(c.routed_banks.len(), 3 * sh.k * sh.experts);
            for col in &c.routed_banks {
                assert_eq!(col.start % 256, 0);
                for t in 0..c.lanes() {
                    let at = t * c.cells.len();
                    let b = if t < n {
                        c.values[at + col.selector]
                    } else {
                        0
                    };
                    for j in 0..d.div_ceil(32) * 32 {
                        let ring = (col.start / 256 + j / 32) * c.lanes() + t;
                        let byte = bits[ring * 8 + j % 32 / 4].to_le_bytes()[j % 4];
                        if b == 0 || j >= d {
                            assert_eq!(byte, 0);
                        } else {
                            assert_eq!(i32::from(byte) - 128, c.values[at + col.first + j]);
                        }
                    }
                }
            }
        }
    }
}

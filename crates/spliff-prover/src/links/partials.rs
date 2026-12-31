//! Four Russians contraction for link openings. A shared wire plan handles
//! independently weighted limbs and irregular bit groups in both layouts.
use super::*;

/// Only the first 2^n entries are live for n weights. The caller can
/// reuse the table for a shorter final group without clearing it.
pub(super) fn subset_sums(table: &mut [F; 256], weights: impl Iterator<Item = F>) {
    table[0] = F::ZERO;
    for (i, x) in weights.enumerate() {
        let size = 1 << i;
        let (lo, hi) = table.split_at_mut(size);
        hi[0] = x;
        for j in 1..size {
            hi[j] = lo[j].add(x);
        }
    }
}

// Like the binary slot transform, this indexes by witness bytes. It
// is not a constant-time primitive for the streaming CPU backend.
#[inline]
fn accumulate(
    table: &mut [F; 256],
    group: &[(usize, F)],
    sums: &mut [F],
    pack: impl Fn(usize) -> u8,
) {
    // For one-hot planes most bytes are zero or a single bit. A singleton
    // is already a weight, so defer the table until two bits coincide.
    let mut ready = false;
    for (col, sum) in sums.iter_mut().enumerate() {
        let byte = pack(col);
        if byte == 0 {
            continue;
        }
        if !ready {
            if byte.is_power_of_two() {
                *sum = sum.add(group[byte.trailing_zeros() as usize].1);
                continue;
            }
            subset_sums(table, group.iter().map(|&(_, x)| x));
            ready = true;
        }
        *sum = sum.add(table[byte as usize]);
    }
}

// Eight binary bytes, first byte becomes bit zero.
#[inline]
pub(super) fn pack8(bytes: [u8; 8]) -> u8 {
    (u64::from_le_bytes(bytes).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[cfg(test)]
fn contract(columns: &[Vec<u64>], weights: &[(usize, F)]) -> Vec<F> {
    contract_rows(
        columns.len(),
        weights,
        |a, i| bit(&columns[a], i),
        |a, i, bits| word_slice(&columns[a], i, bits),
    )
}

/// Factor the high row challenges out of each panel. Both matrix layouts
/// reuse one plan per table, including at unaligned panel boundaries.
pub(crate) fn packed(op: &protocol::Opening, l: &Layout, tables: &[Vec<u64>]) -> Vec<F> {
    panels(op, l, |t, u, i, bits| {
        let stride = op.weights[t].len().div_ceil(64);
        word_slice(&tables[t], u * stride * 64 + i, bits)
    })
}

pub(super) fn matrix(op: &protocol::Opening, m: &Matrix<'_>) -> Vec<F> {
    panels(op, m.l, |t, u, i, bits| {
        word_slice(&m.w[u % m.l.k], m.index(t, u) + i, bits)
    })
}

fn panels(
    op: &protocol::Opening,
    l: &Layout,
    read: impl Fn(usize, usize, usize, usize) -> u64 + Sync,
) -> Vec<F> {
    let mut sums = vec![F::ZERO; l.k];
    for (t, ws) in op.weights.iter().enumerate() {
        let weights: Vec<_> = ws
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, w)| w != F::ZERO)
            .collect();
        if weights.is_empty() {
            continue;
        }
        let plan = Plan::new(&weights);
        let high = eq_table(&op.r[l.k.ilog2() as usize..protocol::row_log(l, t)]);
        let batch = (1024 / l.k).max(1);
        let count = l.n[t].div_ceil(l.k);
        let term = high[..count]
            .par_chunks(batch)
            .enumerate()
            .map(|(block, coeff)| {
                let first = block * batch * l.k;
                let mut part = vec![F::ZERO; coeff.len() * l.k];
                plan.apply(
                    &mut part,
                    |a, i| read(t, first + a, i, 1) as u8,
                    |a, i, bits| read(t, first + a, i, bits),
                );
                if coeff == [F::ONE] {
                    return part;
                }
                let mut out = vec![F::ZERO; l.k];
                for (a, value) in out.iter_mut().enumerate() {
                    *value = F::sum_products(
                        part[a..]
                            .iter()
                            .step_by(l.k)
                            .zip(coeff)
                            .filter_map(|(&w, &h)| (w != F::ZERO).then_some((w, h))),
                    );
                }
                out
            })
            .reduce_with(poly::plus)
            .unwrap();
        sums = poly::plus(sums, term);
    }
    sums
}

/// Each limb is a little-endian run with independent field weight.
/// Reduce once per 16 terms even for a full 64-bit input word
/// (16 * 2^64 * P60 < 2^128).
#[inline]
pub(crate) fn limb_dot(limbs: &[(usize, usize, F)], read: impl Fn(usize, usize) -> u64) -> F {
    if let &[(i, bits, c)] = limbs {
        let x = read(i, bits);
        return if c == F::ONE && bits < 60 {
            F::from_scalar(x)
        } else {
            c.scale(x)
        };
    }
    let mut sum = F::ZERO;
    for group in limbs.chunks(16) {
        let mut acc = [0u128; 4];
        for &(i, bits, c) in group {
            let x = u128::from(read(i, bits));
            for (dst, v) in acc.iter_mut().zip(c.0) {
                *dst += x * u128::from(v);
            }
        }
        sum = sum.add(F(acc.map(spliff_core::field::red128_p60)));
    }
    sum
}

struct Plan {
    limbs: Vec<(usize, usize, F)>,
    rest: Vec<(usize, F)>,
}

impl Plan {
    // Find actual doubling runs after all overlapping ports have been
    // combined. Stop at an independent coin even for adjacent copy limbs.
    fn new(mut rows: &[(usize, F)]) -> Self {
        let mut limbs = Vec::new();
        let mut rest = Vec::new();
        while let Some(&(i, c)) = rows.first() {
            let mut n = 1;
            while n < rows.len().min(64)
                && rows[n].0 == i + n
                && rows[n].1 == rows[n - 1].1.add(rows[n - 1].1)
            {
                n += 1;
            }
            if n >= 8 {
                limbs.push((i, n, c));
            } else {
                rest.extend_from_slice(&rows[..n]);
            }
            rows = &rows[n..];
        }
        Self { limbs, rest }
    }
    fn apply(
        &self,
        sums: &mut [F],
        bit: impl Fn(usize, usize) -> u8,
        read: impl Fn(usize, usize, usize) -> u64,
    ) {
        let Self { limbs, rest } = self;
        let k = sums.len();
        if !limbs.is_empty() {
            for (a, dst) in sums.iter_mut().enumerate() {
                *dst = limb_dot(limbs, |i, bits| read(a, i, bits));
            }
        }
        if k < 16 || rest.len() < 4 {
            for (a, dst) in sums.iter_mut().enumerate() {
                for &(i, x) in rest {
                    if bit(a, i) != 0 {
                        *dst = dst.add(x);
                    }
                }
            }
            return;
        }
        let mut table = [F::ZERO; 256];
        // Use a smaller table when fewer columns
        // share its construction cost.
        let width = if k >= 256 { 8 } else { 4 };
        for group in rest.chunks(width) {
            let start = group[0].0;
            if group.iter().enumerate().all(|(j, &(i, _))| i == start + j) {
                accumulate(&mut table, group, sums, |a| {
                    read(a, start, group.len()) as u8
                });
            } else if group.len() == 8 {
                let ids: [usize; 8] = std::array::from_fn(|i| group[i].0);
                accumulate(&mut table, group, sums, |a| pack8(ids.map(|i| bit(a, i))));
            } else {
                accumulate(&mut table, group, sums, |a| {
                    group
                        .iter()
                        .rev()
                        .fold(0, |v, &(i, _)| (v << 1) | bit(a, i))
                });
            }
        }
    }
}

pub(crate) fn contract_rows(
    k: usize,
    weights: &[(usize, F)],
    bit: impl Fn(usize, usize) -> u8 + Sync,
    read: impl Fn(usize, usize, usize) -> u64 + Sync,
) -> Vec<F> {
    let plan = Plan::new(weights);
    let mut sums = vec![F::ZERO; k];
    // Split by live rows. A worker only revisits a cache-sized tile,
    // even when the address columns cover hundreds of thousands of rows.
    if k >= 4096 {
        sums.par_chunks_mut(1024).enumerate().for_each(|(j, dst)| {
            let first = j * 1024;
            plan.apply(
                dst,
                |u, i| bit(first + u, i),
                |u, i, n| read(first + u, i, n),
            );
        });
    } else {
        plan.apply(&mut sums, bit, read);
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_limbs_cross_word_and_reduction_boundaries() {
        let mut tr = Transcript::new(&[5; 32], &[23; 32]);
        let max = F([spliff_core::field::P60 - 1; 4]);
        let limbs = vec![(0, 64, max); 17];
        assert_eq!(
            limb_dot(&limbs, |_, _| u64::MAX),
            max.scale(u64::MAX).scale(17)
        );

        let mut weights = Vec::new();
        for width in [32, 32, 32, 32, 32, 32, 32, 32, 64, 7, 1] {
            let mut w = tr.draw_e4(b"limb");
            for _ in 0..width {
                weights.push((61 + weights.len(), w));
                w = w.add(w);
            }
        }
        let columns: Vec<_> = (0..257)
            .map(|_| {
                (0..7)
                    .map(|_| tr.draw_u64_p60(b"word") | (15 << 60))
                    .collect()
            })
            .collect();
        let sums = contract(&columns, &weights);
        for (col, value) in columns.iter().zip(sums) {
            let expected =
                weights.iter().fold(
                    F::ZERO,
                    |acc, &(i, w)| {
                        if bit(col, i) != 0 {
                            acc.add(w)
                        } else {
                            acc
                        }
                    },
                );
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn packed_panels_match_the_verifier_opening() {
        let s = SrelBundle {
            name: "partial columns".into(),
            tables: [329, 131]
                .map(|num_wires| spliff_core::TableSpec {
                    name: String::new(),
                    num_wires,
                    public_ties: 0,
                    num_hints: 0,
                    onehot_chunks: vec![],
                    constraints: vec![],
                    forward_schedule: vec![],
                })
                .to_vec(),
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        };
        let l = crate::links::test_layout(&s, &[257, 77], &[]);
        let mut tr = Transcript::new(&[17; 32], &[99; 32]);
        let mut columns = vec![vec![0; l.m]; l.k];
        let mut tables = vec![];
        let mut op = protocol::Opening {
            r: (0..l.row_bits).map(|_| tr.draw_e4(b"row")).collect(),
            weights: vec![],
            z: vec![],
            z_pad: 0,
        };
        for (t, spec) in s.tables.iter().enumerate() {
            let width = spec.num_wires as usize;
            let stride = width.div_ceil(64);
            let mut words = vec![0; l.n[t].next_multiple_of(l.k) * stride];
            for u in 0..l.n[t] {
                let start = l.offsets[t] + u / l.k * width;
                for i in 0..width {
                    let b = ((u * 73 + i * 59 + u * i) >> 4) & 1;
                    columns[u % l.k][start + i] = b as u8;
                    words[u * stride + i / 64] |= (b as u64) << (i % 64);
                }
            }
            tables.push(words);
            // Force windows crossing u64 boundaries and scattered groups.
            op.weights.push(
                (0..width)
                    .map(|i| {
                        if i < 4 || (t == 1 && i % 3 == 0) {
                            F::ZERO
                        } else {
                            tr.draw_e4(b"wire")
                        }
                    })
                    .collect(),
            );
        }
        let mut expected = vec![F::ZERO; l.k];
        op.visit(&l, |i, x| {
            for (sum, col) in expected.iter_mut().zip(&columns) {
                if col[i] != 0 {
                    *sum = sum.add(x);
                }
            }
        });
        assert_eq!(packed(&op, &l, &tables), expected);
        let mut m = Matrix::new(&s, &l);
        m.w = pack(&columns);
        assert_eq!(matrix(&op, &m), expected);
    }

    fn pack(columns: &[Vec<u8>]) -> Vec<Vec<u64>> {
        columns
            .iter()
            .map(|col| {
                col.chunks(64)
                    .map(|xs| xs.iter().rev().fold(0u64, |x, &b| 2 * x + u64::from(b)))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn one_hot_bytes_across_reused_tables() {
        let mut tr = Transcript::new(&[31; 32], &[17; 32]);
        let weights: Vec<_> = (0..24).map(|i| (i, tr.draw_e4(b"weights"))).collect();
        let columns: Vec<_> = (0..256)
            .map(|c| {
                let mut col = vec![0; 24];
                col[..8].fill(1);
                col[8 + c % 8] = 1;
                // Only the last column needs the third group's table.
                if c == 255 {
                    col[16] = 1;
                    col[23] = 1;
                }
                col
            })
            .collect();
        let first = weights[..8].iter().fold(F::ZERO, |s, &(_, x)| s.add(x));
        let result = contract(&pack(&columns), &weights);
        for c in 0..256 {
            let mut expected = first.add(weights[8 + c % 8].1);
            if c == 255 {
                expected = expected.add(weights[16].1).add(weights[23].1);
            }
            assert_eq!(result[c], expected);
        }
    }

    #[test]
    fn partials_match_sparse_column_sums() {
        let mut tr = Transcript::new(&[51; 32], &[27; 32]);
        let weights: Vec<_> = (0..523)
            .map(|i| {
                let row = match i {
                    0..16 => i,
                    16..24 => i + 45, // unaligned byte crossing bit 64
                    _ => (i * 59) % 547,
                };
                (row, tr.draw_e4(b"partial"))
            })
            .collect();
        let columns: Vec<Vec<_>> = (0usize..256)
            .map(|c| {
                (0..547)
                    .map(|i| {
                        let byte = match i / 8 {
                            0 => c,
                            1 => c + 128,
                            _ => (c + i / 8) * 115 + i * c,
                        };
                        ((byte >> (i % 8)) & 1) as u8
                    })
                    .collect()
            })
            .collect();
        let packed = pack(&columns);
        for k in [1, 8, 16, 64, 128, 256] {
            for n in [0, 1, 7, 8, 16, 17, 256, 257, 523] {
                let got = contract(&packed[..k], &weights[..n]);
                for (col, &sum) in columns[..k].iter().zip(&got) {
                    let mut expected = F::ZERO;
                    for &(i, w) in &weights[..n] {
                        if col[i] == 1 {
                            expected = expected.add(w);
                        }
                    }
                    assert_eq!(sum, expected, "K={k}, entries={n}");
                }
                assert_eq!(got.len(), k);
            }
        }
    }
}

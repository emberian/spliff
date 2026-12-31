//! The coefficient variables select the low six bits of b3. Until they
//! are bound, a whole group of Z rings has the same left polynomial
//! eta[k] b3[k,lo,:]. Contract its signed witnesses before sumcheck.
//! The remaining rounds need the transpose, including every padded ring.

use super::*;

pub(super) struct Projection<'a> {
    j: &'a TensorBin1,
    eta: &'a [E4; BIN1_R],
}

struct Ring<'a> {
    hi: usize,
    mid: usize,
    z: &'a [Row],
}

const WIDTH: usize = PM60_D * TAU;
const ROWS: usize = 64;

// A legal base-181 pair has magnitude at most 90 * (181 + 1).
// Two such values fit i16 and 2^17 fit i32 even with identical signs.
const MAX_RINGS: usize = 1 << 17;
const MAX_Z: usize = Z_HALF as usize * (Z_BASE as usize + 1);
const _: () = assert!(2 * MAX_Z <= i16::MAX as usize && MAX_RINGS * MAX_Z <= i32::MAX as usize);

fn contract(j: &TensorBin1, rings: &[Ring<'_>], first: usize, sums: &mut [[i32; WIDTH]]) {
    // Partition a cache-sized window by public sign. Pairwise i16 adds
    // before widening halve the conversions and allow one update of the
    // i32 accumulator per four nonzero rings.
    const WINDOW: usize = 96;
    for tile in rings.chunks(WINDOW) {
        for (k, dst) in (first..).zip(&mut *sums) {
            let s1 = &j.s1[k << j.l1..(k + 1) << j.l1];
            let s2 = &j.s2[k << j.l2..(k + 1) << j.l2];
            let mut by_sign = [[&[0i16; WIDTH]; WINDOW]; 2];
            let mut counts = [0; 2];
            for ring in tile {
                let sign = s1[ring.hi] * s2[ring.mid];
                if sign == 0 {
                    continue;
                }
                let z = ring.z.as_flattened();
                if let Some(full) = z.first_chunk::<WIDTH>() {
                    let i = usize::from(sign < 0);
                    by_sign[i][counts[i]] = full;
                    counts[i] += 1;
                } else {
                    for (a, &v) in dst.iter_mut().zip(z) {
                        *a += i32::from(sign) * i32::from(v);
                    }
                }
            }
            for (dir, src) in [
                (1, &by_sign[0][..counts[0]]),
                (-1, &by_sign[1][..counts[1]]),
            ] {
                let (groups, tail) = src.as_chunks::<4>();
                for &[a, b, c, d] in groups {
                    for i in 0..WIDTH {
                        dst[i] += dir * (i32::from(a[i] + b[i]) + i32::from(c[i] + d[i]));
                    }
                }
                for r in tail {
                    for i in 0..WIDTH {
                        dst[i] += dir * i32::from(r[i]);
                    }
                }
            }
        }
    }
}

impl<'a> Projection<'a> {
    pub(super) fn new(j: &'a TensorBin1, eta: &'a [E4; BIN1_R]) -> Self {
        Self { j, eta }
    }

    // Small domains can cross an outer factor within one ring.
    pub(super) fn ring(&self, x: u64) -> [E4; PM60_D] {
        let mut out = [E4::ZERO; PM60_D];
        for (r, &e) in self.eta.iter().enumerate() {
            for (c, dst) in out.iter_mut().enumerate() {
                match j_entry(self.j, r, x + c as u64) {
                    1 => *dst = dst.add(e),
                    -1 => *dst = dst.sub(e),
                    _ => {}
                }
            }
        }
        out
    }

    fn indices(&self, x: u64) -> (usize, usize, usize) {
        let j = self.j;
        let hi = (x >> (j.l3 + j.l2)) as usize;
        let mid = (x >> j.l3) as usize & ((1 << j.l2) - 1);
        let lo = (x as usize & ((1 << j.l3) - 1)) / PM60_D;
        (hi, mid, lo)
    }

    pub(super) fn coefficients(
        &self,
        fl: &FoldedLayout,
        tables: &[Vec<Row>],
        weights: &[E4; TAU],
        privacy: PrivacyMode,
    ) -> Vec<CoeffRow> {
        let sparse = privacy == PrivacyMode::ZkStructuralZeroSkip;
        let j = self.j;
        if j.l3 < 6 {
            // These small domains have at most 2048 rings. Include
            // padded rings now so completion is just a reshape.
            let mut out = Vec::new();
            for (t, table) in tables.iter().enumerate() {
                let nw = table.len() / fl.p_cnt[t];
                let wr = fl.w_pad_rings[t];
                out.par_extend((0..fl.p_pad[t] * wr).into_par_iter().map(|i| {
                    let (p, w) = (i / wr, i % wr * PM60_D);
                    let x = fl.j_base(t, p) + w as u64;
                    let mut row = self.ring(x).map(|e| [e, E4::ZERO]);
                    if p < fl.p_cnt[t] && w < nw {
                        for (pair, z) in row.iter_mut().zip(&table[p * nw + w..(p + 1) * nw]) {
                            if !sparse || *z != [0; TAU] {
                                pair[1] = z_dot(z, weights);
                            }
                        }
                    }
                    row
                }));
            }
            return out;
        }

        // beta_j and the batch scalar are common to all tables. The
        // table and panel bits are already included in the J address.
        let groups = 1 << (j.l3 - 6);
        let mut rings: Vec<Vec<Ring<'_>>> = (0..groups).map(|_| Vec::new()).collect();
        for (t, table) in tables.iter().enumerate() {
            let nw = table.len() / fl.p_cnt[t];
            for (p, panel) in table.chunks_exact(nw).enumerate() {
                for (w, z) in panel.chunks(PM60_D).enumerate() {
                    // Filter once, before every projection row visits the ring.
                    if sparse && z.iter().all(|row| *row == [0; TAU]) {
                        continue;
                    }
                    let (hi, mid, lo) = self.indices(fl.j_base(t, p) + (w * PM60_D) as u64);
                    rings[lo].push(Ring { hi, mid, z });
                }
            }
        }
        let mut out = vec![[[E4::ZERO; 2]; PM60_D]; groups * BIN1_R];
        out.par_chunks_mut(ROWS)
            .enumerate()
            .for_each_init(Vec::new, |sums, (i, rows)| {
                let lo = i * ROWS / BIN1_R;
                let first = i * ROWS % BIN1_R;
                for (k, row) in (first..).zip(&mut *rows) {
                    let start = (k << j.l3) + lo * PM60_D;
                    let e = self.eta[k];
                    let neg = E4::ZERO.sub(e);
                    for (pair, &b) in row.iter_mut().zip(&j.b3[start..]) {
                        pair[0] = match b {
                            1 => e,
                            -1 => neg,
                            _ => E4::ZERO,
                        };
                    }
                }
                if rings[lo].is_empty() {
                    return;
                }
                sums.resize(rows.len(), [0i32; WIDTH]);
                for tile in rings[lo].chunks(MAX_RINGS) {
                    sums.fill([0; WIDTH]);
                    contract(j, tile, first, sums);
                    for (row, sum) in rows.iter_mut().zip(sums.iter()) {
                        for (pair, z) in row.iter_mut().zip(sum.as_chunks::<TAU>().0) {
                            if !sparse || *z != [0; TAU] {
                                pair[1] = pair[1].add(z_dot(z, weights));
                            }
                        }
                    }
                }
            });
        out
    }

    pub(super) fn complete(&self, fl: &FoldedLayout, rows: Vec<CoeffRow>) -> Vec<Vec<E4>> {
        // The six left folds have already computed eta[k] <b3[k,lo],eq>.
        let folded: Vec<_> = rows.into_iter().map(|row| row[0][0]).collect();
        if self.j.l3 < 6 {
            let mut live = folded.into_iter();
            return fl
                .w_pad_rings
                .iter()
                .enumerate()
                .map(|(t, &wr)| live.by_ref().take(wr * fl.p_pad[t]).collect())
                .collect();
        }
        let a = masks(&self.j.s1);
        let b = masks(&self.j.s2);
        fl.w_pad_rings
            .iter()
            .enumerate()
            .map(|(t, &wr)| {
                (0..fl.p_pad[t] * wr)
                    .into_par_iter()
                    .map(|i| {
                        let x = fl.j_base(t, i / wr) + (i % wr * PM60_D) as u64;
                        let (hi, mid, lo) = self.indices(x);
                        let v = &folded[lo * BIN1_R..][..BIN1_R];
                        let mut sum = [0i128; 4];
                        for ((&[an, am], &[bn, bm]), block) in
                            a[hi].iter().zip(&b[mid]).zip(v.as_chunks::<64>().0)
                        {
                            let nz = an & bn;
                            let flip = am ^ bm;
                            let mut pos = nz & !flip;
                            let mut neg = nz & flip;
                            while pos != 0 {
                                let e = block[pos.trailing_zeros() as usize];
                                for (s, x) in sum.iter_mut().zip(e.0) {
                                    *s += i128::from(x);
                                }
                                pos &= pos - 1;
                            }
                            while neg != 0 {
                                let e = block[neg.trailing_zeros() as usize];
                                for (s, x) in sum.iter_mut().zip(e.0) {
                                    *s -= i128::from(x);
                                }
                                neg &= neg - 1;
                            }
                        }
                        E4(sum.map(signed60))
                    })
                    .collect()
            })
            .collect()
    }
}

/// Transpose 64 rows of each outer factor into nonzero and negative masks.
fn masks(axis: &[i8]) -> Vec<[[u64; 2]; BIN1_R / 64]> {
    let width = axis.len() / BIN1_R;
    let mut masks = vec![[[0; 2]; BIN1_R / 64]; width];
    for (k, row) in axis.chunks_exact(width).enumerate() {
        for (m, &x) in masks.iter_mut().zip(row) {
            m[k / 64][0] |= u64::from(x != 0) << (k % 64);
            m[k / 64][1] |= u64::from(x < 0) << (k % 64);
        }
    }
    masks
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::TableSpec;

    #[test]
    fn coefficient_rounds_and_padded_transpose_match_scalar() {
        let mut tr = Transcript::new(&[42; 32], &[7; 32]);
        for (width, panels, log) in [(513, 33, 17), (513, 65, 18), (4097, 65, 21)] {
            let s = SrelBundle {
                name: "ragged".into(),
                tables: [width, 95]
                    .map(|num_wires| TableSpec {
                        name: format!("w-{num_wires}"),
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
            let layout = crate::links::test_layout(&s, &[129, 128 * panels - 1], &[]);
            let fl = FoldedLayout::new(&s, &layout).unwrap();
            assert_eq!(fl.log_j, log);
            let j = TensorBin1::new(&mut tr, log).unwrap();
            let eta = core::array::from_fn(|_| tr.draw_e4(b"eta"));
            let weights = core::array::from_fn(|_| tr.draw_e4(b"weights"));
            let projection = Projection::new(&j, &eta);
            let mut tables = Vec::new();
            let mut direct = Vec::new();
            for (t, spec) in s.tables.iter().enumerate() {
                let nw = spec.num_wires as usize;
                let z: Vec<Row> = (0..fl.p_cnt[t] * nw)
                    .map(|i| {
                        core::array::from_fn(|c| {
                            ((i * 211 + c * 547) % (2 * MAX_Z + 1)) as i16 - MAX_Z as i16
                        })
                    })
                    .collect();
                for p in 0..fl.p_pad[t] {
                    for w in 0..fl.w_pad_rings[t] {
                        let first = w * PM60_D;
                        let x = fl.j_base(t, p) + first as u64;
                        let mut row = projection.ring(x).map(|e| [e, E4::ZERO]);
                        if p < fl.p_cnt[t] && first < nw {
                            for (pair, v) in row.iter_mut().zip(&z[p * nw + first..(p + 1) * nw]) {
                                pair[1] = z_dot(v, &weights);
                            }
                        }
                        direct.push(row);
                    }
                }
                tables.push(z);
            }
            let mut compressed =
                projection.coefficients(&fl, &tables, &weights, PrivacyMode::default());
            if j.l3 >= 6 {
                assert_eq!(compressed.len(), BIN1_R << (j.l3 - 6));
            }
            for round in 0..6 {
                let n = PM60_D >> round;
                let grid = |rows: &[CoeffRow]| {
                    rows.iter()
                        .map(|r| prefix_grid(&r[..n]))
                        .fold(ProductGrid::default(), ProductGrid::add)
                };
                assert_eq!(grid(&compressed), grid(&direct), "log {log}, round {round}");
                let x = tr.draw_e4(b"bind");
                for row in direct.iter_mut().chain(&mut compressed) {
                    bind_pairs(&mut row[..n], x);
                }
            }
            let folded = projection.complete(&fl, compressed);
            assert!(folded
                .into_iter()
                .flatten()
                .eq(direct.iter().map(|row| row[0][0])));
        }
    }

    #[test]
    fn signed_accumulators_at_their_limits() {
        let mut tr = Transcript::new(&[17; 32], &[2; 32]);
        let mut j = TensorBin1::new(&mut tr, 18).unwrap();
        j.s1[0] = 1;
        j.s2[0] = -1;
        let full = [[-(MAX_Z as i16); TAU]; PM60_D];
        let rings: Vec<_> = (0..MAX_RINGS)
            .map(|i| Ring {
                hi: 0,
                mid: 0,
                z: if i < 8 { &full } else { &full[..1] },
            })
            .collect();
        let mut out = [[0; WIDTH]];
        contract(&j, &rings, 0, &mut out);
        assert_eq!(out[0][0], (MAX_RINGS * MAX_Z) as i32);
        assert_eq!(out[0][WIDTH - 1], (8 * MAX_Z) as i32);

        let e = E4([P60 - 1, P60 - 2, 1, 1 << 30]);
        for v in [i16::MIN, i16::MAX] {
            let n = (1 << 16) + 1;
            let sum = weighted_rings(
                (0..n).map(|i| (i, e)),
                &|_| [i32::from(v); PM60_D],
                PrivacyMode::default(),
            );
            assert_eq!(sum, [e.scale(signed60(n as i128 * i128::from(v))); PM60_D]);
        }
    }
}

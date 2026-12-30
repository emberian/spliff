//! Compress the Z digit and column axes while all 4096 positions in a
//! chunk bind the same low bits. For basis b the left side is B_b(i),
//! the right side is sum_j beta_b[j] Z[j,i] in either digit layout.
//! After the last local challenge, recover each plane before any higher
//! variable can mix it with another chunk.

use super::*;
use crate::pcs::RING_CHUNK;
use digits::Planes;

#[inline]
fn accumulate<T: Copy + Into<i32> + PartialEq + Default>(
    sums: &mut [[i64; 8]],
    planes: &[[T; PM60_D]],
    weights: &[Weight; PM60_D],
    sparse: bool,
) {
    for (sum, plane) in sums.iter_mut().zip(planes) {
        if sparse && *plane == [T::default(); PM60_D] {
            continue;
        }
        for (&e, &digit) in weights.iter().zip(plane) {
            e.add(sum, digit.into());
        }
    }
}

pub(super) struct Basis {
    pub pack: usize,
    pub panel: Vec<E4>,
    pub column: usize,
    pub term: usize,
}

pub(super) struct ZTable<'a> {
    pub digits: &'a digits::ZDigits,
    pub privacy: PrivacyMode,
    pub projected: Option<&'a [E4]>,
    pub wpr: usize,
    pub basis: &'a [Basis],
    pub weights: &'a [[E4; TAU]],
}

impl ZTable<'_> {
    pub fn pairs(
        &self,
        first: usize,
        j: &[E4],
        left: &[E4],
        eq: &[Weight; PM60_D],
        rows: &mut Vec<[E4; 2]>,
    ) {
        let sparse = self.privacy == PrivacyMode::ZkStructuralZeroSkip;
        rows.clear();
        rows.resize(self.weights.len() * RING_CHUNK, [E4::ZERO; 2]);
        for r in 0..RING_CHUNK {
            let i = first + r;
            let (p, w) = (i / self.wpr, i % self.wpr);
            rows[r][0] = j[i];
            for basis in self.basis {
                if let Some(&panel) = basis.panel.get(p) {
                    if panel == E4::ZERO {
                        continue;
                    }
                    let base = basis.term + (p % basis.pack) * self.wpr + w;
                    let dst = &mut rows[basis.column * RING_CHUNK + r][0];
                    *dst = dst.add(panel.mul(left[base]));
                }
            }
            // A padded ring contributes its full left value before it
            // mixes with neighboring live rings.
            let Some(ring) = self.digits.ring(p, w) else {
                continue;
            };
            let stride = j.len();
            let z: [E4; TAU] = match (ring, self.projected) {
                (Planes::Single(_), Some(values)) => {
                    core::array::from_fn(|c| values[c * stride + i])
                }
                (Planes::Split(_), Some(values)) => core::array::from_fn(|c| {
                    let lo = 2 * c * stride + i;
                    values[lo].add(values[lo + stride].scale(Z_BASE))
                }),
                (Planes::Single(v), None) => {
                    let mut acc = [[0; 8]; TAU];
                    accumulate(&mut acc, v, eq, sparse);
                    acc.map(Weight::finish)
                }
                (Planes::Split(v), None) => {
                    let mut acc = [[0; 8]; TAU];
                    for (a, [lo, hi]) in acc.iter_mut().zip(v.as_chunks::<2>().0) {
                        if sparse && *hi == [0; PM60_D] {
                            if *lo != [0; PM60_D] {
                                for (&e, &d) in eq.iter().zip(lo) {
                                    e.add(a, i32::from(d));
                                }
                            }
                            continue;
                        }
                        for (c, &e) in eq.iter().enumerate() {
                            e.add(a, i32::from(lo[c]) + Z_BASE as i32 * i32::from(hi[c]));
                        }
                    }
                    acc.map(Weight::finish)
                }
            };
            if sparse && z == [E4::ZERO; TAU] {
                continue;
            }
            for (b, weights) in self.weights.iter().enumerate() {
                rows[b * RING_CHUNK + r][1] =
                    E4::sum_products(z.iter().copied().zip(weights.iter().copied()));
            }
        }
    }

    pub fn restore(
        &self,
        first: usize,
        bound: &[[E4; 2]],
        eq_ring: &[E4],
        eq: &[[Weight; PM60_D]],
        out: &mut [[E4; 2]],
    ) {
        let sparse = self.privacy == PrivacyMode::ZkStructuralZeroSkip;
        let digits = out.len() / TAU;
        if let Some(values) = self.projected {
            // The device already bound the six coefficient variables.
            let stride = values.len() / out.len();
            for (dst, plane) in out.iter_mut().zip(values.chunks_exact(stride)) {
                dst[1] =
                    E4::sum_products(eq_ring.iter().copied().zip(plane[first..].iter().copied()));
            }
        } else {
            // At most 2^18 products of a 30-bit limb and a digit with
            // magnitude below 2^14. The signed sum fits in 62 bits.
            const _: () = assert!(RING_CHUNK * PM60_D <= 1 << 18);
            let mut acc = [[0; 8]; 2 * TAU];
            for (r, weights) in eq.iter().enumerate() {
                let i = first + r;
                match self.digits.ring(i / self.wpr, i % self.wpr) {
                    Some(Planes::Single(v)) => accumulate(&mut acc, v, weights, sparse),
                    Some(Planes::Split(v)) => accumulate(&mut acc, v, weights, sparse),
                    None => (),
                }
            }
            for (dst, &sum) in out.iter_mut().zip(&acc) {
                dst[1] = Weight::finish(sum);
            }
        }
        for (j, group) in out.chunks_exact_mut(digits).enumerate() {
            let v = E4::sum_products(self.weights.iter().zip(bound).map(|(w, b)| (w[j], b[0])));
            group[0][0] = v;
            if digits == 2 {
                group[1][0] = v.scale(Z_BASE);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rounds_restore_all_digit_planes() {
        check_restore(1);
        check_restore(2);
    }

    fn check_restore(n: usize) {
        let mut tr = Transcript::new(&[81; 32], &[6; 32]);
        let nw = 129;
        let wpr = 4;
        let live = 11;
        let wires: Vec<Row> = (0..live * nw)
            .map(|i| core::array::from_fn(|c| ((i * 781 + c * 53) % 32513) as i16 - 16256))
            .collect();
        let weights: [[E4; TAU]; 2] =
            core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_e4(b"tau")));
        let j: Vec<_> = (0..RING_CHUNK).map(|_| tr.draw_e4(b"j")).collect();
        let left: Vec<_> = (0..3 * wpr).map(|_| tr.draw_e4(b"left")).collect();
        let panel: Vec<_> = (0..live).map(|_| tr.draw_e4(b"panel")).collect();
        let basis = [
            Basis {
                pack: 2,
                panel: panel.clone(),
                column: 1,
                term: 0,
            },
            Basis {
                pack: 1,
                panel: vec![E4::ONE; RING_CHUNK / wpr],
                column: 1,
                term: 2 * wpr,
            },
        ];
        let digits = digits::ZDigits::new(&wires, nw, n).unwrap();
        let table = ZTable {
            digits: &digits,
            privacy: PrivacyMode::default(),
            projected: None,
            wpr,
            basis: &basis,
            weights: &weights,
        };
        let eq: [E4; PM60_D] = core::array::from_fn(|_| tr.draw_e4(b"eq"));
        let mut rows = Vec::new();
        table.pairs(0, &j, &left, &eq.map(Weight::new), &mut rows);
        let mut direct = vec![[E4::ZERO; 2]; n * TAU * RING_CHUNK];
        for (d, plane) in direct.chunks_exact_mut(RING_CHUNK).enumerate() {
            for (i, pair) in plane.iter_mut().enumerate() {
                let (p, w) = (i / wpr, i % wpr);
                let v = left[2 * wpr + w].add(
                    panel
                        .get(p)
                        .copied()
                        .unwrap_or_default()
                        .mul(left[i % (2 * wpr)]),
                );
                pair[0] = j[i]
                    .mul(weights[0][d / n])
                    .add(v.mul(weights[1][d / n]))
                    .scale(if d % n == 0 { 1 } else { Z_BASE });
                if p < live && w * PM60_D < nw {
                    for (&e, row) in eq.iter().zip(&wires[p * nw + w * PM60_D..(p + 1) * nw]) {
                        let digit = if n == 1 {
                            i32::from(row[d])
                        } else {
                            decomp_z_181(row[d / n]).unwrap()[d % n]
                        };
                        pair[1] = pair[1].add(e.scale(signed60(i128::from(digit))));
                    }
                }
            }
        }
        let projected: Vec<_> = direct.iter().map(|v| v[1]).collect();
        let device = ZTable {
            projected: Some(&projected),
            ..table
        };
        let mut other = Vec::new();
        device.pairs(0, &j, &left, &eq.map(Weight::new), &mut other);
        assert_eq!(other, rows);
        let dense = ZTable {
            privacy: PrivacyMode::ZkConstantTime,
            ..table
        };
        dense.pairs(0, &j, &left, &eq.map(Weight::new), &mut other);
        assert_eq!(other, rows);
        let mut point = vec![];
        for _ in 0..RING_CHUNK.ilog2() {
            assert_eq!(prefix_grid(&rows), prefix_grid(&direct));
            let x = tr.draw_e4(b"bind");
            bind_prefix(&mut rows, x);
            bind_prefix(&mut direct, x);
            point.push(x);
        }
        let eq_full: Vec<_> = eq_e4(&point)
            .into_iter()
            .map(|x| eq.map(|v| Weight::new(x.mul(v))))
            .collect();
        let eq_ring = eq_e4(&point);
        let mut out = vec![[E4::ZERO; 2]; n * TAU];
        table.restore(0, &rows, &eq_ring, &eq_full, &mut out);
        assert_eq!(out, direct);
        out.fill([E4::ZERO; 2]);
        device.restore(0, &rows, &eq_ring, &[], &mut out);
        assert_eq!(out, direct);
    }
}

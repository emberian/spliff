//! Compress the Z digit and column axes while all 4096 positions in a
//! chunk bind the same low bits. For basis b the left side is B_b(i),
//! the right side is sum_j beta_b[j] (W[2j,i] + 181 W[2j+1,i]).
//! After the last local challenge, recover each plane before any higher
//! variable can mix it with another chunk.

use super::*;
use crate::pcs::RING_CHUNK;

pub(super) struct Basis {
    pub pack: usize,
    pub panel: Vec<E4>,
    pub column: usize,
    pub term: usize,
}

pub(super) struct ZTable<'a> {
    pub z: &'a [Row],
    pub nw: usize,
    pub wpr: usize,
    pub basis: &'a [Basis],
    pub weights: &'a [[E4; TAU]],
}

impl ZTable<'_> {
    fn ring(&self, i: usize) -> &[Row] {
        let p = i / self.wpr;
        let w = i % self.wpr * PM60_D;
        if p >= self.z.len() / self.nw || w >= self.nw {
            return &[];
        }
        let start = p * self.nw;
        &self.z[start + w..start + (w + PM60_D).min(self.nw)]
    }

    pub fn pairs(
        &self,
        first: usize,
        j: &[E4],
        left: &[E4],
        eq: &[Weight; PM60_D],
    ) -> Vec<[E4; 2]> {
        let mut rows = vec![[E4::ZERO; 2]; self.weights.len() * RING_CHUNK];
        for r in 0..RING_CHUNK {
            let i = first + r;
            let (p, w) = (i / self.wpr, i % self.wpr);
            rows[r][0] = j[i];
            for basis in self.basis {
                if let Some(&panel) = basis.panel.get(p) {
                    let base = basis.term + (p % basis.pack) * self.wpr + w;
                    let dst = &mut rows[basis.column * RING_CHUNK + r][0];
                    *dst = dst.add(panel.mul(left[base]));
                }
            }
            // A padded ring contributes its full left value before it
            // mixes with neighboring live rings.
            let ring = self.ring(i);
            if ring.is_empty() {
                continue;
            }
            let mut acc = [[0; 8]; TAU];
            for (v, &e) in ring.iter().zip(eq) {
                for (a, &z) in acc.iter_mut().zip(v) {
                    e.add(a, i32::from(z));
                }
            }
            let z = acc.map(Weight::finish);
            for (b, weights) in self.weights.iter().enumerate() {
                rows[b * RING_CHUNK + r][1] =
                    E4::sum_products(z.iter().copied().zip(weights.iter().copied()));
            }
        }
        rows
    }

    pub fn restore(
        &self,
        first: usize,
        bound: &[[E4; 2]],
        eq: &[[Weight; PM60_D]],
    ) -> [[E4; 2]; 2 * TAU] {
        // Each base-181 digit has magnitude <= 90. Even 2^18
        // coefficients times a 30-bit limb fit comfortably in i64.
        let mut acc = [[0; 8]; 2 * TAU];
        for (r, weights) in eq.iter().enumerate() {
            for (v, &e) in self.ring(first + r).iter().zip(weights) {
                for (pair, &z) in acc.as_chunks_mut::<2>().0.iter_mut().zip(v) {
                    let [lo, hi] = decomp_z_181(z).expect("checked Z");
                    e.add(&mut pair[0], lo);
                    e.add(&mut pair[1], hi);
                }
            }
        }
        let mut out = acc.map(|a| [E4::ZERO, Weight::finish(a)]);
        for (j, pair) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = E4::sum_products(self.weights.iter().zip(bound).map(|(w, b)| (w[j], b[0])));
            pair[0][0] = v;
            pair[1][0] = v.scale(Z_BASE);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rounds_restore_all_digit_planes() {
        let mut tr = Transcript::new(&[81; 32], &[6; 32]);
        let nw = 129;
        let wpr = 4;
        let live = 11;
        let wires: Vec<Row> = (0..live * nw)
            .map(|i| core::array::from_fn(|c| ((i * 781 + c * 53) % 32761) as i16 - 16380))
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
        let table = ZTable {
            z: &wires,
            nw,
            wpr,
            basis: &basis,
            weights: &weights,
        };
        let eq: [E4; PM60_D] = core::array::from_fn(|_| tr.draw_e4(b"eq"));
        let mut rows = table.pairs(0, &j, &left, &eq.map(Weight::new));
        let mut direct = vec![[E4::ZERO; 2]; 2 * TAU * RING_CHUNK];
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
                    .mul(weights[0][d / 2])
                    .add(v.mul(weights[1][d / 2]))
                    .scale(if d % 2 == 0 { 1 } else { Z_BASE });
                if p < live && w * PM60_D < nw {
                    for (&e, row) in eq.iter().zip(&wires[p * nw + w * PM60_D..(p + 1) * nw]) {
                        let digit = decomp_z_181(row[d / 2]).unwrap()[d % 2];
                        pair[1] = pair[1].add(e.scale(signed60(i128::from(digit))));
                    }
                }
            }
        }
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
        assert_eq!(table.restore(0, &rows, &eq_full).as_slice(), direct);
    }
}

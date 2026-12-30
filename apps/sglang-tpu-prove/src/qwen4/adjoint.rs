//! Public transpose for the dense and selected INT8 products in Q4ROWS01.
//!
//! For row weights O, token/rank weights T and matrix weights G, the claim
//! sum G[g] T[t] O[o] Y[g,t,o] has two reductions. The first sums over
//! (g,e,i), multiplying sum_o O[o] W[g,e,o,i] by
//! G[g] sum_t T[t] S[g,t,e] X[g,t,i]. Dense S is one at e=0. For routed
//! inputs a second sum over (g,t) multiplies the projected one-hot rank
//! by the projected input. A third product splits that rank into its
//! row and column, leaving two linear forms on the 16-bit factors.
//! This component evaluates those forms. It does not check a transcript.
use crate::{
    descriptor::{Geometry, COLUMN_BYTES, ROUTER_BYTES},
    field::{eq, F, ONE, ZERO},
};

pub struct Points {
    pub output: [F; 18],
    pub item: [F; 9],
    pub group: [F; 10],
    // Input coordinate, expert and group of the first product endpoint.
    pub product: [F; 31],
    // Token/rank and group of the second product endpoint.
    pub selection: [F; 19],
    pub factors: [F; 19],
}

#[derive(Debug, PartialEq)]
pub struct ProjectionForms {
    pub weights: F,
    pub dense_inputs: F,
    pub dense_bias: F,
    pub rank_row: F,
    pub rank_col: F,
    pub routed_inputs: F,
    pub routed_bias: F,
    pub products: F,
}

pub(super) fn at(r: &[F], mut index: u64) -> F {
    let mut y = ONE;
    for &x in r {
        y = y * if index & 1 == 0 { ONE - x } else { x };
        index >>= 1;
    }
    debug_assert_eq!(index, 0);
    y
}

// Add the nonzero bit offset using two carry states. The low address
// for a signed product can be byte aligned but unaligned to 32 bits.
pub(super) fn span(p: &[F], start: u64, bits: usize, signed: bool, axes: &[&[F]]) -> F {
    let coords = axes.iter().flat_map(|a| a.iter()).map(|&x| [ONE - x, x]);
    weighted_span(p, start, bits, signed, coords)
}

pub(super) fn weighted_span(
    p: &[F],
    start: u64,
    bits: usize,
    signed: bool,
    coords: impl IntoIterator<Item = [F; 2]>,
) -> F {
    let low = bits.ilog2() as usize;
    let mut carry = [ZERO; 2];
    for i in 0..bits {
        let j = (start as usize & (bits - 1)) + i;
        let factor = at(&p[..low], (j % bits) as u64).scale(1 << i);
        if signed && i + 1 == bits {
            carry[j / bits] -= factor;
        } else {
            carry[j / bits] += factor;
        }
    }
    let mut base = start >> low;
    let mut pos = low;
    for weights in coords {
        let y = p[pos];
        let mut next = [ZERO; 2];
        for (c, v) in carry.into_iter().enumerate() {
            let digit = (base & 1) as usize + c;
            for (a, w) in weights.into_iter().enumerate() {
                let k = digit + a;
                next[k >> 1] += v * w * if k & 1 == 0 { ONE - y } else { y };
            }
        }
        carry = next;
        pos += 1;
        base >>= 1;
    }
    let mut total = carry[0] * at(&p[pos..], base);
    if carry[1] != ZERO {
        total += carry[1] * at(&p[pos..], base + 1);
    }
    total
}

// Split an incomplete most-significant axis into aligned dyadic intervals.
// The 248320-row vocabulary is the only non-power-of-two matrix height.
fn rows(p: &[F], start: u64, bits: usize, inner: &[F], outer: &[F], count: u32) -> F {
    let mut first = 0u32;
    let mut total = ZERO;
    while first < count {
        let log = (count - first).ilog2() as usize;
        let fixed = at(&outer[log..], (first >> log) as u64);
        let off = (u64::from(first) << inner.len()) * bits as u64;
        total += fixed * span(p, start + off, bits, true, &[inner, &outer[..log]]);
        first += 1 << log;
    }
    total
}

// The eight pairs of selectors occupy exactly 256 consecutive bits.
// Contract their three rank coordinates and both four-bit expert axes
// once for each possible starting byte, keeping the carry to the next
// 256-bit word. The 64 token weights are shared by all 40 layers.
fn selector_weights(p: &[F], point: &Points, base: u64) -> [[F; 2]; 40] {
    let lo = eq(&p[..8]);
    let hi = crate::freivalds_zk::Eq::new(&p[8..]);
    let expert = [eq(&point.product[17..21]), eq(&point.product[13..17])];
    let rank = eq(&point.factors[..3]);
    let item = eq(&point.item[..3]);
    let select = eq(&point.selection[..3]);
    let mut table = [[[ZERO; 2]; 2]; 32];
    for (r, &w) in rank.iter().enumerate() {
        let weights = [w * item[r] * select[r], w];
        for side in 0..2 {
            for (j, &digit) in expert[side].iter().enumerate() {
                let weight = weights[side] * digit;
                for (shift, dst) in table.iter_mut().enumerate() {
                    let pos = 8 * shift + 32 * r + 16 * side + j;
                    dst[side][pos / 256] += lo[pos % 256] * weight;
                }
            }
        }
    }
    let tokens = eq(&point.factors[3..9]);
    let item = eq(&point.item[3..9]);
    let select = eq(&point.selection[3..9]);
    let left: [F; 64] = std::array::from_fn(|j| tokens[j] * item[j] * select[j]);
    std::array::from_fn(|layer| {
        let mut sum = [ZERO; 2];
        for j in 0..64 {
            let byte = base + (64 * layer + j) as u64 * ROUTER_BYTES;
            let start = (byte >> 5) as usize;
            let (a, b) = (hi.at(start), hi.at(start + 1));
            let [[x, y], [u, v]] = table[byte as usize % 32];
            sum[0] += left[j] * (a * x + b * y);
            sum[1] += tokens[j] * (a * u + b * v);
        }
        sum
    })
}

impl Points {
    pub fn contract(&self, g: &Geometry, p: &[F; 38]) -> ProjectionForms {
        let online = g.weight_columns() * COLUMN_BYTES * 8;
        let selectors = selector_weights(p, self, online / 8 + g.projection_bytes);
        let mut out = ProjectionForms {
            weights: ZERO,
            dense_inputs: ZERO,
            dense_bias: ZERO,
            rank_row: ZERO,
            rank_col: ZERO,
            routed_inputs: ZERO,
            routed_bias: ZERO,
            products: ZERO,
        };
        let mix = eq(&self.group);
        let groups = eq(&self.product[21..]);
        let routed = eq(&self.selection[9..]);
        let expert = &self.product[13..21];
        let factor_groups = eq(&self.factors[9..]);
        let mut router = 0;
        for (i, m) in g.trace.projections.iter().enumerate() {
            let l = m.width.ilog2() as usize;
            let width = &self.product[..l];
            let input_scale = at(&self.product[l..13], 0);
            let o = &self.output[..m.rows.next_power_of_two().ilog2() as usize];
            let x = online + 8 * m.inputs;
            let y = online + 8 * m.products;
            let w = 8 * m.weight;
            if m.experts == 1 {
                let s = groups[i] * input_scale * at(expert, 0);
                let items = &self.item[..6];
                out.weights += s * rows(p, w, 8, width, o, m.rows);
                out.dense_inputs += s * mix[i] * span(p, x, 8, false, &[width, items]);
                out.dense_bias -= (s * mix[i]).scale(128);
            } else {
                let s = groups[i] * input_scale;
                out.weights += s * span(p, w, 4, true, &[width, o, expert]);
                out.routed_inputs +=
                    routed[i] * input_scale * span(p, x, 8, false, &[width, &self.selection[..9]]);
                out.routed_bias -= (routed[i] * input_scale).scale(128);
                let [row, col] = selectors[router / 2];
                out.rank_row += factor_groups[i] * groups[i] * mix[i] * routed[i] * row;
                out.rank_col += factor_groups[i] * col;
                router += 1;
            }
            let item_bits = if m.experts == 1 { 6 } else { 9 };
            if m.rows.is_power_of_two() {
                out.products += mix[i] * span(p, y, 32, true, &[o, &self.item[..item_bits]]);
            } else {
                for j in 0..64 {
                    out.products += mix[i]
                        * at(&self.item[..6], j)
                        * rows(p, y + 32 * j * u64::from(m.rows), 32, &[], o, m.rows);
                }
            }
        }
        assert_eq!(router, g.trace.routers.len() * 2);
        out
    }
}

// Contract both masked bitness endpoints over the separately padded
// streams. Coordinates n and n+1 are in the mask opening. Process the
// index bound from low to high to avoid a 2^38 equality table on Wasm.
pub fn bitness(n: u64, sr: &[F], br: &[F], p: &[F]) -> [F; 3] {
    assert_eq!(sr.len(), br.len());
    assert!(p.len() <= br.len() && n < (1u64 << br.len()));
    let mut less = [ZERO; 3];
    let mut all = [ONE; 3];
    for (i, (&s, &b)) in sr.iter().zip(br).enumerate() {
        let x = p.get(i).copied().unwrap_or(ZERO);
        let left = (ONE - b) * (ONE - x);
        let right = b * x;
        let lo = [(ONE - s) * left, left, ONE - b];
        let hi = [s * right, right, b];
        for k in 0..3 {
            less[k] = if (n >> i) & 1 == 0 {
                less[k] * lo[k]
            } else {
                all[k] * lo[k] + less[k] * hi[k]
            };
            all[k] = all[k] * (lo[k] + hi[k]);
        }
    }
    less
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        descriptor::{geometry, layout},
        transcript::Coins,
    };
    fn point<const N: usize>(rng: &mut Coins) -> [F; N] {
        std::array::from_fn(|_| rng.f())
    }

    #[test]
    fn bounded_endpoints_match_direct_weights() {
        let mut rng = Coins::new(&[203; 32]);
        let (s, b, p) = (
            point::<13>(&mut rng),
            point::<13>(&mut rng),
            point::<13>(&mut rng),
        );
        let (es, eb, ep) = (eq(&s), eq(&b), eq(&p));
        for n in [1, 134, 4096, 8123] {
            let mut expected = [ZERO; 3];
            for i in 0..n {
                expected[0] += es[i] * eb[i] * ep[i];
                expected[1] += eb[i] * ep[i];
                expected[2] += eb[i];
            }
            assert_eq!(bitness(n as u64, &s, &b, &p), expected);
        }
        let n = geometry(&layout()).padded_bits();
        for i in [n - 1, n, n + 1] {
            let v: [F; 38] = std::array::from_fn(|j| if (i >> j) & 1 == 0 { ZERO } else { ONE });
            assert_eq!(bitness(n, &v, &v, &v), [if i < n { ONE } else { ZERO }; 3]);
        }
    }

    #[test]
    fn shifted_signed_rows_match_bit_expansion() {
        let mut rng = Coins::new(&[77; 32]);
        let p = point::<18>(&mut rng);
        let x = point::<4>(&mut rng);
        let y = point::<6>(&mut rng);
        let weights = eq(&p);
        for (start, bits) in [(0, 4), (107, 8), (1464, 32)] {
            let mut want = ZERO;
            for (row, &a) in eq(&y)[..47].iter().enumerate() {
                for (i, b) in eq(&x).into_iter().enumerate() {
                    for k in 0..bits {
                        let at = start + (16 * row + i) * bits + k;
                        let sign = if k + 1 == bits { -1 } else { 1 };
                        want += (a * b * weights[at]).times(sign << k);
                    }
                }
            }
            assert_eq!(rows(&p, start as u64, bits, &x, &y, 47), want);
        }
    }

    #[test]
    fn full_weight_and_trace_offsets() {
        let g = geometry(&layout());
        let mut rng = Coins::new(&[19; 32]);
        let points = Points {
            output: point(&mut rng),
            item: point(&mut rng),
            group: point(&mut rng),
            product: point(&mut rng),
            selection: point(&mut rng),
            factors: point(&mut rng),
        };
        let online = g.weight_columns() * COLUMN_BYTES * 8;
        let eval = |addr: u64| {
            points.contract(
                &g,
                &std::array::from_fn(|i| if (addr >> i) & 1 == 1 { ONE } else { ZERO }),
            )
        };
        let (i, m) = g
            .trace
            .projections
            .iter()
            .enumerate()
            .rev()
            .find(|(_, m)| m.experts > 1)
            .unwrap();
        let (expert, row, col) = (255u64, 897u64, 511u64);
        let addr = m.weight * 8 + 4 * ((expert * m.rows as u64 + row) * m.width as u64 + col);
        let a = at(&points.product[..13], col)
            * at(&points.product[13..21], expert)
            * at(&points.product[21..], i as u64);
        assert_eq!(
            eval(addr + 3).weights,
            (a * at(&points.output[..11], row)).times(-8)
        );
        let j = 63 * 8 + 6;
        let v = eval(online + 8 * m.inputs + 8 * (j * m.width as u64 + col) + 7);
        assert_eq!(
            v.routed_inputs,
            (at(&points.selection[..9], j)
                * at(&points.selection[9..], i as u64)
                * at(&points.product[..13], col))
            .scale(128)
        );
        let addr = online + 8 * (g.projection_bytes + 2559 * ROUTER_BYTES) + 6 * 32;
        let scale = at(&points.factors[..9], j) * at(&points.factors[9..], i as u64);
        let left = scale
            * at(&points.product[21..], i as u64)
            * at(&points.group, i as u64)
            * at(&points.selection[9..], i as u64)
            * at(&points.item, j)
            * at(&points.selection[..9], j);
        // Both routed projections use the same rank coordinates.
        let other = i as u64 - 1;
        let left2 = at(&points.factors[..9], j)
            * at(&points.factors[9..], other)
            * at(&points.product[21..], other)
            * at(&points.group, other)
            * at(&points.selection[9..], other)
            * at(&points.item, j)
            * at(&points.selection[..9], j);
        assert_eq!(
            eval(addr + 13).rank_row,
            (left + left2) * at(&points.product[17..21], 13)
        );
        let right = scale + at(&points.factors[..9], j) * at(&points.factors[9..], other);
        assert_eq!(
            eval(addr + 16 + 5).rank_col,
            right * at(&points.product[13..17], 5)
        );
        let h = g.trace.projections.last().unwrap();
        let at_last = online + 8 * h.products + 32 * (64 * 248320 - 1) + 31;
        let b = at(&points.group, g.trace.projections.len() as u64 - 1)
            * at(&points.output, 248319)
            * at(&points.item[..6], 63);
        assert_eq!(eval(at_last).products, -b.scale(1 << 31));
        assert_eq!(eval(at_last + 1).products, ZERO);
    }
}

// Cross-platform test vector for a prepared public layout. Its fixed coins
// are solely for component tests. No witness or proof bytes are read.
pub fn component_digest(
    g: &Geometry,
    router: &crate::positive_cone::Cone,
    ids: &[u32; 64],
) -> [u8; 32] {
    use crate::{q4_choice_adjoint::ChoicePoint, transcript::Coins};
    fn point<const N: usize>(r: &mut Coins) -> [F; N] {
        std::array::from_fn(|_| r.f())
    }
    let mut r = Coins::new(blake3::hash(b"Q4TEXT02 transpose component vector").as_bytes());
    let p = point(&mut r);
    let projections = Points {
        output: point(&mut r),
        item: point(&mut r),
        group: point(&mut r),
        product: point(&mut r),
        selection: point(&mut r),
        factors: point(&mut r),
    }
    .contract(g, &p);
    let q = ChoicePoint {
        row: point(&mut r),
        gate: point(&mut r),
        product_row: point(&mut r),
        product: point(&mut r),
        expert: point(&mut r),
        rank: point(&mut r),
        token: point(&mut r),
        score: point(&mut r),
        score_endpoint: point(&mut r),
        mix: point(&mut r),
    };
    let routes = q.routers(router, g, &p);
    let choices = q.greedy(g, ids[48..].try_into().unwrap(), &p);
    let endpoints = bitness(
        g.padded_bits(),
        &point::<38>(&mut r),
        &point::<38>(&mut r),
        &p,
    );
    let mut h = blake3::Hasher::new();
    for v in [
        endpoints[0],
        endpoints[1],
        endpoints[2],
        projections.weights,
        projections.dense_inputs,
        projections.dense_bias,
        projections.rank_row,
        projections.rank_col,
        projections.routed_inputs,
        projections.routed_bias,
        projections.products,
        routes.bits,
        routes.constant,
        choices.bits,
        choices.constant,
    ] {
        for limb in v.0 {
            h.update(&limb.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

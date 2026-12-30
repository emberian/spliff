//! Prover for the digit range check in `spliff_verify::range`.
//!
//! The widest tree levels are streamed from the signed digits. Beyond the
//! frontier each round binds the first coordinates on demand instead of
//! keeping one pair of extension fractions per input pair.

use crate::{
    pcs::{E4Sink, RingReader},
    stage1::RangeTree,
    FusedTableEngine, ProveError,
};
use rayon::prelude::*;
use spliff_core::{field::*, Transcript, E4};
use spliff_verify::{
    pcs::e4_sc_next,
    range::{interpolate, join, mix, Claim, Fraction, Shape},
    tensor_bin1::eq_e4,
};

type Pair = [Fraction; 2];

fn fold(a: Pair, b: Pair, x: E4) -> Pair {
    core::array::from_fn(|i| interpolate(a[i], b[i], x))
}

/// Numerator plus `m` times denominator of the joined pair.
fn product([[x, a], [y, b]]: Pair, m: E4) -> E4 {
    x.mul(b).add(a.mul(y.add(m.mul(b))))
}

enum Round<'a> {
    Host(&'a (dyn Fn(usize) -> Pair + Sync)),
    Device(&'a mut dyn RangeTree),
}

/// One round on the cofactor of the equality polynomial. The cofactor is a
/// quadratic fixed by its value at 0, its leading term and the running claim.
fn round(
    source: Round<'_>,
    point: &[E4],
    m: E4,
    claim: &mut E4,
    tr: &mut Transcript,
    sink: &mut E4Sink,
) -> Result<E4, ProveError> {
    let (&first, rest) = point.split_first().ok_or(ProveError::Layout)?;
    let (lo, hi) = rest.split_at(rest.len().div_ceil(2));
    let low = eq_e4(lo);
    let high = eq_e4(hi);
    let len = low.len() * high.len();
    let [zero, leading] = match source {
        Round::Device(tree) => tree.quadratic(&low, &high, m, false)?,
        Round::Host(read) => (0..len)
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                let a = read(2 * i);
                let b = read(2 * i + 1);
                let w = low[i % low.len()].mul(high[i / low.len()]);
                let diff = core::array::from_fn(|k| core::array::from_fn(|l| b[k][l].sub(a[k][l])));
                [product(a, m).mul(w), product(diff, m).mul(w)]
            })
            .reduce(|| [E4::ZERO; 2], |a, b| [a[0].add(b[0]), a[1].add(b[1])]),
    };
    // The verifier rejects a zero coordinate, so there is no second form.
    let one = claim
        .sub(E4::ONE.sub(first).mul(zero))
        .mul(first.inv().ok_or(ProveError::Sumcheck)?);
    let two = one.add(one).sub(zero).add(leading).add(leading);
    for y in [zero, two] {
        sink.push_e4(y);
        tr.absorb_e4(&y);
    }
    let x = tr.draw_e4(b"range/sc");
    *claim = e4_sc_next(zero.add(one), zero, two, x);
    Ok(x)
}

/// The fraction of the subtree of height `h` whose first leaf is `i`.
fn node(data: &[i16], start: usize, counts: &[i64], pole: E4, i: usize, h: usize) -> Fraction {
    if h == 0 {
        let j = i.wrapping_sub(start);
        let (n, v) = if j < counts.len() {
            (-counts[j], j as i64 - counts.len() as i64 / 2)
        } else {
            (1, i64::from(data[i]))
        };
        return [
            E4::from_scalar(signed60(n.into())),
            pole.add(E4::from_scalar(signed60(v.into()))),
        ];
    }
    let a = node(data, start, counts, pole, i, h - 1);
    let b = node(data, start, counts, pole, i + (1 << (h - 1)), h - 1);
    if h == 1 && i.wrapping_sub(start) >= counts.len() {
        [a[1].add(b[1]), a[1].mul(b[1])]
    } else {
        join(a, b)
    }
}

/// Balanced digits of a multiplicity, one per plane.
pub(crate) fn count_digits(shape: &Shape, count: u64) -> Option<Vec<i32>> {
    let half = 1u64 << (shape.bits - 1);
    let offset = (0..shape.planes).fold(0, |x, p| x + (half << (shape.bits * p)));
    let shifted = count.checked_add(offset)?;
    (shifted >> (shape.bits * shape.planes) == 0).then(|| {
        (0..shape.planes)
            .map(|p| ((shifted >> (shape.bits * p)) & (2 * half - 1)) as i32 - half as i32)
            .collect()
    })
}

/// Count every digit the check covers, including the zeros of the padding
/// and of the higher multiplicity planes, and return the plane rings.
/// A digit outside the table is an error: no multiplicities would cancel it.
/// `lenient` leaves such digits uncounted instead, for tests that continue
/// from a vector the check must refuse.
pub(crate) fn multiplicities(
    shape: &Shape,
    rings: usize,
    get: &RingReader<'_>,
    lenient: bool,
) -> Result<Vec<[i32; PM60_D]>, ProveError> {
    let size = 1usize << shape.bits;
    let half = size as i32 / 2;
    let table = Shape::table_rings(shape.bits);
    let hist = shape.hist..shape.hist + shape.hist_rings();
    let chunk = rings.div_ceil(rayon::current_num_threads().clamp(1, 32)).max(1);
    let mut counts = (0..rings.div_ceil(chunk))
        .into_par_iter()
        .map(|part| {
            let mut bins = vec![0u64; size];
            for r in (part * chunk..rings.min((part + 1) * chunk)).filter(|r| !hist.contains(r)) {
                for v in get(r) {
                    let bin = v
                        .checked_add(half)
                        .and_then(|i| bins.get_mut(usize::try_from(i).ok()?));
                    match bin {
                        Some(bin) => *bin += 1,
                        None if lenient => {}
                        None => return Err(ProveError::Layout),
                    }
                }
            }
            Ok(bins)
        })
        .try_reduce(
            || vec![0u64; size],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                Ok(a)
            },
        )?;
    let live = (rings - hist.len()) * PM60_D;
    counts[half as usize] += (1u64 << shape.log) - size as u64 - live as u64;
    let mut out = vec![[0i32; PM60_D]; shape.hist_rings()];
    for (t, &count) in counts.iter().enumerate() {
        let digits = count_digits(shape, count).ok_or(ProveError::Layout)?;
        for (p, d) in digits.into_iter().enumerate() {
            out[p * table + t / PM60_D][t % PM60_D] = d;
        }
    }
    Ok(out)
}

/// Prove that every coefficient of the `rings` committed rings outside the
/// multiplicity segment is a table digit. `get` reads the committed vector,
/// including the multiplicity planes written by [multiplicities]. With
/// `strict` unset the prover keeps going when its own level check fails.
pub(crate) fn prove(
    device: Option<&dyn FusedTableEngine>,
    shape: &Shape,
    rings: usize,
    get: &RingReader<'_>,
    tr: &mut Transcript,
    sink: &mut E4Sink,
    strict: bool,
) -> Result<Claim, ProveError> {
    let pole = tr.draw_e4(b"range/pole");
    let size = 1usize << shape.bits;
    let table = Shape::table_rings(shape.bits);
    let start = shape.hist * PM60_D;
    let hist = shape.hist..shape.hist + shape.hist_rings();
    if rings > 1 << (shape.log - 6) || hist.end > rings {
        return Err(ProveError::Layout);
    }
    let mut data = vec![0i16; 1 << shape.log];
    data[..rings * PM60_D]
        .par_chunks_mut(PM60_D)
        .enumerate()
        .filter(|(r, _)| !hist.contains(r))
        .try_for_each(|(r, dst)| {
            for (d, v) in dst.iter_mut().zip(get(r)) {
                *d = i16::try_from(v).map_err(|_| ProveError::Layout)?;
            }
            Ok(())
        })?;
    let counts: Vec<i64> = (0..table)
        .flat_map(|j| {
            let planes: Vec<_> = (0..shape.planes)
                .map(|p| get(shape.hist + p * table + j))
                .collect();
            (0..PM60_D).map(move |c| {
                planes
                    .iter()
                    .enumerate()
                    .fold(0i64, |x, (p, ring)| x + (i64::from(ring[c]) << (shape.bits * p)))
            })
        })
        .collect();
    const FRONTIER: usize = 20;
    let squared = pole.mul(pole);
    let top = (shape.log - 1).min(FRONTIER);
    // Aligned blocks of leaves are either inside the table or disjoint from it.
    let outside = |first: usize, len: usize| first + len <= start || first >= start + size;
    let read = |depth: usize, i: usize, at: &[E4]| -> Pair {
        let height = shape.log - depth - 1;
        if height == 0 && outside(i * 2 * at.len(), 2 * at.len()) {
            // The numerator is one. Collapse the scalar digits directly.
            let mut sums = [[0i128; 4]; 2];
            for (x, ab) in at.iter().zip(data[i * 2 * at.len()..].chunks_exact(2)) {
                for k in 0..2 {
                    for l in 0..4 {
                        sums[k][l] += i128::from(ab[k]) * i128::from(x.0[l]);
                    }
                }
            }
            return sums.map(|s| [E4::ONE, pole.add(E4(s.map(signed60)))]);
        }
        if height == 1 && outside(i * 4 * at.len(), 4 * at.len()) {
            // (r+a)(r+b) = r² + (a+b)r + ab. Fold the small signed
            // coefficients first.
            let mut sums = [[[0i128; 4]; 2]; 2];
            for (w, ab) in at.iter().zip(data[i * 4 * at.len()..].chunks_exact(4)) {
                for k in 0..2 {
                    let a = i128::from(ab[k * 2]);
                    let b = i128::from(ab[k * 2 + 1]);
                    for l in 0..4 {
                        sums[k][0][l] += (a + b) * i128::from(w.0[l]);
                        sums[k][1][l] += (a * b) * i128::from(w.0[l]);
                    }
                }
            }
            return sums.map(|coeff| {
                let [sum, prod] = coeff.map(|x| E4(x.map(signed60)));
                [pole.add(pole).add(sum), squared.add(pole.mul(sum)).add(prod)]
            });
        }
        let mut acc = [[E4::ZERO; 2]; 2];
        for (j, &w) in at.iter().enumerate() {
            let offset = (i * at.len() + j) << (height + 1);
            for (k, dst) in acc.iter_mut().enumerate() {
                let a = node(&data, start, &counts, pole, offset + (k << height), height);
                if at.len() == 1 {
                    *dst = a;
                } else {
                    for l in 0..2 {
                        dst[l] = dst[l].add(w.mul(a[l]));
                    }
                }
            }
        }
        acc
    };
    let mut device = match device.map(|engine| engine.b4_range_tree(&data, start, &counts, pole)) {
        Some(Ok(tree)) => Some(tree),
        Some(Err(ProveError::Unsupported)) | None => None,
        Some(Err(e)) => return Err(e),
    };
    if std::env::var_os("SPLIFF_FOLDED_TIMINGS").is_some() {
        eprintln!("range device={} digits={}", device.is_some(), data.len());
    }
    let mut levels = if device.is_some() {
        Vec::new()
    } else {
        vec![(0..1usize << top)
            .into_par_iter()
            .map(|i| read(top, i, &[E4::ONE]))
            .collect::<Vec<Pair>>()]
    };
    while levels.last().is_some_and(|v| v.len() > 1) {
        let next = levels
            .last()
            .unwrap()
            .par_chunks_exact(2)
            .map(|ab| core::array::from_fn(|i| join(ab[i][0], ab[i][1])))
            .collect();
        levels.push(next);
    }
    let mut point = Vec::new();
    let mut val = [E4::ZERO; 2];
    for depth in 0..shape.log {
        let m = if depth == 0 {
            E4::ZERO
        } else {
            tr.draw_e4(b"range/mix")
        };
        let mut claim = mix(val, m);
        let mut next = Vec::with_capacity(depth + 1);
        next.push(E4::ZERO);
        let mut n = 1 << depth;
        let mut current = if let Some(tree) = &mut device {
            tree.layer(depth)?;
            while n > 512 {
                let x = round(
                    Round::Device(&mut **tree),
                    &point[next.len() - 1..],
                    m,
                    &mut claim,
                    tr,
                    sink,
                )?;
                tree.bind(x)?;
                next.push(x);
                n /= 2;
            }
            let tail = tree.pairs()?;
            if tail.len() != n {
                return Err(ProveError::Layout);
            }
            tail
        } else if let Some(level) = levels.pop() {
            level
        } else {
            let mut at = vec![E4::ONE];
            while n > 1 << FRONTIER {
                let x = round(
                    Round::Host(&|i| read(depth, i, &at)),
                    &point[next.len() - 1..],
                    m,
                    &mut claim,
                    tr,
                    sink,
                )?;
                next.push(x);
                at = eq_e4(&next[1..]);
                n /= 2;
            }
            (0..n)
                .into_par_iter()
                .map(|i| read(depth, i, &at))
                .collect()
        };
        let mut tmp = Vec::new();
        while n > 1 {
            let x = round(
                Round::Host(&|i| current[i]),
                &point[next.len() - 1..],
                m,
                &mut claim,
                tr,
                sink,
            )?;
            next.push(x);
            current
                .par_chunks_exact(2)
                .with_min_len(256)
                .map(|a| fold(a[0], a[1], x))
                .collect_into_vec(&mut tmp);
            std::mem::swap(&mut current, &mut tmp);
            n /= 2;
        }
        let [left, right] = current[0];
        if strict && mix(join(left, right), m) != claim {
            return Err(ProveError::Sumcheck);
        }
        for y in left.into_iter().chain(right) {
            sink.push_e4(y);
            tr.absorb_e4(&y);
        }
        next[0] = tr.draw_e4(b"range/child");
        val = interpolate(left, right, next[0]);
        point = next;
    }
    Ok(shape.finish(tr, point, val, pole))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_verify::pcs::E4Cursor;

    fn vector(shape: &Shape, rings: usize, seed: u8) -> Vec<[i32; PM60_D]> {
        let mut tr = Transcript::new(&[seed; 32], &[9; 32]);
        let size = 1u64 << shape.bits;
        let mut w: Vec<[i32; PM60_D]> = (0..rings)
            .map(|r| {
                core::array::from_fn(|_| {
                    if r % 5 == 0 {
                        -(size as i32) / 2
                    } else {
                        (tr.draw_u64_p60(b"digit") % size) as i32 - size as i32 / 2
                    }
                })
            })
            .collect();
        let planes = multiplicities(shape, rings, &|i| w[i], false).unwrap();
        w[shape.hist..shape.hist + planes.len()].copy_from_slice(&planes);
        w
    }

    fn check(shape: &Shape, w: &[[i32; PM60_D]]) -> Result<bool, ProveError> {
        let mut tr = Transcript::new(&[1; 32], &[2; 32]);
        let mut sink = E4Sink::default();
        let claim = prove(None, shape, w.len(), &|i| w[i], &mut tr.clone(), &mut sink, true)?;
        let packed = sink.finish();
        let mut cursor = E4Cursor::new(&packed);
        let Some(got) = shape.verify(&mut tr, &mut cursor) else {
            return Ok(false);
        };
        assert!(cursor.finish().is_some());
        assert_eq!(got.point, claim.point);
        assert_eq!(got.target, claim.target);
        // The reduced claim is the inner product with the ring weights.
        let (weights, basis) = got.ring_weights(shape);
        let sum = w.iter().zip(&weights).fold(E4::ZERO, |sum, (ring, &weight)| {
            let inner = ring.iter().zip(&basis).fold(E4::ZERO, |x, (&v, b)| {
                x.add(b.scale(signed60(v.into())))
            });
            sum.add(weight.mul(inner))
        });
        // The verifier's formula is the multilinear extension of exactly
        // these weights, zero on the padding.
        let x: Vec<E4> = (0..shape.log).map(|_| tr.draw_e4(b"x")).collect();
        let rows = eq_e4(&x[6..]);
        let inner = spliff_verify::pcs::e4_dot(&basis, &eq_e4(&x[..6]));
        let extension = spliff_verify::pcs::e4_dot(&weights, &rows[..weights.len()]).mul(inner);
        assert_eq!(got.eval(shape, &x), extension, "{shape:?}");
        Ok(sum == got.target)
    }

    #[test]
    fn range_prover_matches_verifier_across_the_frontier() {
        for (bits, planes, hist, rings) in [
            (6, 2, 0, 16),
            (8, 2, 4, 12),
            (12, 2, 64, 200),
            (12, 2, 128, 1500),
            (15, 2, 2048, 3100),
            (12, 3, 0, 70_000),
        ] {
            let shape = Shape::new(bits, planes, hist, rings).unwrap();
            let w = vector(&shape, rings, bits as u8);
            assert!(matches!(check(&shape, &w), Ok(true)), "{shape:?}");
        }
    }

    #[test]
    fn range_prover_cannot_cover_a_digit_outside_the_table() {
        let shape = Shape::new(12, 2, 64, 200).unwrap();
        let mut w = vector(&shape, 200, 3);
        w[7][11] = 2048;
        assert!(multiplicities(&shape, 200, &|i| w[i], false).is_err());
        assert!(multiplicities(&shape, 200, &|i| w[i], true).is_ok());
        assert!(matches!(check(&shape, &w), Err(ProveError::Sumcheck)));
        w[7][11] = -2049;
        assert!(matches!(check(&shape, &w), Err(ProveError::Sumcheck)));
    }
}

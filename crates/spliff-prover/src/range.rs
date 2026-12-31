//! Sumcheck over the actual signed digit planes. A logical coefficient
//! occupies eight consecutive entries, so the first two rounds need only
//! sixteen and 256 pattern buckets. Accumulate public weights by addition
//! before evaluating the polynomial on each distinct pattern.
use crate::pcs::E4Sink;
use rayon::prelude::*;
use spliff_core::{field::E4Products, Transcript, E4};
use spliff_verify::{
    pcs::layers::Linear,
    range::{self, p2, p4, Vanish},
    tensor_bin1::eq_e4,
};

mod packed;

/// Replay the validated radix-four codes of a large source. A code
/// represents eight consecutive signed digits of one coefficient.
#[derive(Clone, Copy)]
pub(crate) struct CodeSource<'a> {
    pub len: usize,
    pub read: &'a (dyn Fn(usize) -> [u16; 64] + Sync + 'a),
}

type Grid = [E4; 10];

fn plus(mut a: Grid, b: Grid) -> Grid {
    for (x, y) in a.iter_mut().zip(b) {
        *x = x.add(y);
    }
    a
}

#[inline]
fn lerp(a: E4, b: E4, x: E4) -> E4 {
    a.add(x.mul(b.sub(a)))
}

struct Mask<'a> {
    pads: &'a [E4],
    prefix: E4,
    rounds: usize,
    claim: E4,
    r: Vec<E4>,
}
impl Mask<'_> {
    fn send(&mut self, tr: &mut Transcript, sink: &mut E4Sink, mut grid: Grid) -> Option<E4> {
        let _span = spliff_verify::profile::Span::new("libra");
        let i = self.r.len();
        let d = range::degree(i, false);
        let remain = self.rounds - i - 1;
        let (pads, tail) = self.pads.split_at_checked(d)?;
        let eval = |x| {
            range::basis(x, d, 0)
                .zip(pads)
                .fold(self.prefix, |s, (b, &p)| s.add(b.mul(p)))
        };
        for (t, y) in grid[..=d].iter_mut().enumerate() {
            *y = y.add(eval(E4::from_scalar(t as u64)).scale(1 << remain));
            if t != 1 {
                sink.push_e4(*y);
            }
        }
        if grid[0].add(grid[1]) != self.claim {
            return None;
        }
        let (x, c) = range::bind(tr, self.claim, &mut grid[..=d])?;
        self.prefix = eval(x);
        self.pads = tail;
        self.claim = c;
        self.r.push(x);
        Some(x)
    }
}

// The high half of a code selects the odd value. Build each level
// once and reuse the last one for the third grid and its bind.
fn extend_table<const N: usize>(values: &[E4], x: E4) -> [E4; N] {
    debug_assert_eq!(values.len() * values.len(), N);
    core::array::from_fn(|k| lerp(values[k % values.len()], values[k / values.len()], x))
}

fn alphabet() -> [E4; 4] {
    let minus_one = E4::ZERO.sub(E4::ONE);
    [minus_one.add(minus_one), minus_one, E4::ZERO, E4::ONE]
}

#[derive(Clone, Copy, Default)]
struct Item {
    l: E4,
    w: E4,
    eq: E4,
}
impl Item {
    fn fold(self, b: Self, x: E4) -> Self {
        Self {
            l: lerp(self.l, b.l, x),
            w: lerp(self.w, b.w, x),
            eq: lerp(self.eq, b.eq, x),
        }
    }
}

fn code(v: &[i8]) -> usize {
    v.iter()
        .enumerate()
        .fold(0, |s, (i, &d)| s | (((d + 2) as usize) << (2 * i)))
}

fn factors(v: &Vanish, r: &[E4]) -> (E4, E4, E4) {
    let l = spliff_verify::folded::pow_eq_e4(E4::from_scalar(4), r);
    let eq = v.beta.mul(range::eq_points(&v.tau[..3], r));
    (l, eq, v.sign.mul(r[0]).mul(r[1]).mul(r[2]))
}

/// In round zero, the binary subset of the signed pair table has
/// codes 10, 11, 14, 15. Both off-diagonal pairs contribute t(t-1).
fn binary_xor(group: &[[E4; 2]]) -> E4 {
    group[code(&[0, 1])][1].add(group[code(&[1, 0])][1])
}

type Bucket = [E4; 2];

fn merge(dst: &mut Bucket, [l, eq]: Bucket) {
    dst[0] = dst[0].add(l);
    dst[1] = dst[1].add(eq);
}

// The first two rounds use the same high-coordinate weights. Reduce
// four-digit buckets once, then marginalize the low and high nibbles.
fn buckets(digits: &[i8], items: &[Item]) -> ([Bucket; 64], Vec<Bucket>) {
    const SIZE: usize = 2 * 256;
    let workers = items.len().div_ceil(8192).min(rayon::current_num_threads());
    let block = items.len().div_ceil(workers);
    let mut sums = vec![[E4::ZERO; 2]; SIZE * workers];
    sums.par_chunks_exact_mut(SIZE)
        .zip(items.par_chunks(block))
        .enumerate()
        .for_each(|(j, (dst, rows))| {
            for (i, row) in rows.iter().enumerate() {
                let off = (j * block + i) * 8;
                let d = digits.get(off..off + 8).unwrap_or(&[0; 8]);
                let w = [row.l, row.eq];
                merge(&mut dst[code(&d[..4])], w);
                merge(&mut dst[256 + code(&d[4..])], w);
            }
        });
    let (total, rest) = sums.split_at_mut(SIZE);
    for part in rest.chunks_exact(SIZE) {
        for (dst, &v) in total.iter_mut().zip(part) {
            merge(dst, v);
        }
    }
    let pairs = marginalize(total);
    sums.truncate(SIZE);
    (pairs, sums)
}

fn marginalize(total: &[Bucket]) -> [Bucket; 64] {
    let mut pairs = [[E4::ZERO; 2]; 64];
    for (dst, group) in pairs.chunks_exact_mut(32).zip(total.chunks_exact(256)) {
        for (k, &w) in group.iter().enumerate() {
            merge(&mut dst[k & 15], w);
            merge(&mut dst[16 + (k >> 4)], w);
        }
    }
    pairs
}

// P4(2b-a) in code order (a+2) + 4(b+2). Eight pairs vanish.
// An endpoint shift changes even the diagonal pairs.
fn quartic_at_two(group: &[Bucket]) -> E4 {
    let w = |k: usize| group[k][1];
    w(1).add(w(7))
        .add(w(8))
        .add(w(14))
        .scale(24)
        .add(w(2).add(w(13)).scale(120))
        .add(w(3).add(w(12)).scale(360))
}

fn prefix(
    buckets: &[Bucket],
    values: &[E4],
    v: &Vanish,
    r: &[E4],
    shift: E4,
    q: E4,
    degree: usize,
) -> Grid {
    let count = values.len() * values.len();
    let mut grid = [E4::ZERO; 10];
    let mut patterns = [[E4::ZERO; 3]; 256];
    let patterns = &mut patterns[..count];
    for (t, y) in grid[..=degree].iter_mut().enumerate() {
        let x = E4::from_scalar(t as u64);
        let xt = p2(x);
        let delta = shift.add(q.mul(xt));
        let boolean = r.is_empty() && t <= 1;
        let sparse = r.is_empty() && degree == 5 && t == 2;
        for (k, dst) in patterns.iter_mut().enumerate() {
            let lo = values[k % values.len()];
            let hi = values[k / values.len()];
            let u = lo.add(hi.sub(lo).scale(t as u64));
            let w = u.add(delta);
            // The binary pair's unshifted contribution is in the XOR
            // bucket. The correction is P2(u+d)-P2(u) = d(2u+d-1).
            let sign = if r.is_empty() && (k & 0b1010) == 0b1010 {
                delta.mul(u.add(w).sub(E4::ONE))
            } else {
                p2(w)
            };
            *dst = [w, if boolean || sparse { E4::ZERO } else { p4(w) }, sign];
        }
        for (j, group) in buckets.chunks_exact(count).enumerate() {
            let mut pt = [E4::ZERO; 3];
            pt[..r.len()].copy_from_slice(r);
            pt[r.len()] = x;
            for (k, p) in pt[r.len() + 1..].iter_mut().enumerate() {
                *p = E4::from_scalar((j as u64 >> k) & 1);
            }
            let (l, a, b) = factors(v, &pt);
            let dot = |weight: usize, col: usize| {
                E4::sum_products(
                    group
                        .iter()
                        .zip(patterns.iter())
                        .map(|(w, p)| (w[weight], p[col])),
                )
            };
            *y = y.add(dot(0, 0).mul(l));
            if !boolean {
                let four = if sparse {
                    quartic_at_two(group)
                } else {
                    dot(1, 1)
                };
                *y = y.add(four.mul(a));
            }
            if b != E4::ZERO {
                let mut two = dot(1, 2);
                if r.is_empty() {
                    two = two.add(binary_xor(group).mul(xt));
                }
                *y = y.add(two.mul(b));
            }
        }
    }
    grid
}

// At each pair eq(t) is the common linear factor eq(tau_i,t)
// times the sum of the two endpoint weights. Thus the vanishing
// terms need only five and three samples. L(t) W(t) is quadratic.
// Extrapolate once per round, after accumulating across all pairs.
#[derive(Default)]
struct Terms {
    linear: [E4; 3],
    binary: [E4; 3],
    quartic: [E4; 5],
}

// At a pair with W(t) = w + t*d, z(t) = W(t)(W(t)+1) has constant
// second difference 2d². P4 = z² - 2z and P2 = z - 2W. Cache both
// endpoints of the first coefficient round in the 16-bit lookup table.
#[derive(Clone, Copy)]
struct Sample {
    w: E4,
    z: E4,
    four: E4,
}

impl Sample {
    #[inline]
    fn new(w: E4) -> Self {
        let z = w.square().add(w);
        Self {
            w,
            z,
            four: z.square().sub(z.add(z)),
        }
    }
}

#[derive(Default)]
struct Sums {
    linear: [E4Products; 3],
    binary: [E4Products; 3],
    quartic: [E4Products; 5],
}

impl Sums {
    #[inline]
    fn add_pair(&mut self, [x, y]: [Sample; 2], [l, r]: [E4; 2], eq: E4, binary: bool) {
        let step = y.w.sub(x.w);
        let w2 = y.w.add(step);
        self.linear[0].push(l, x.w);
        self.linear[1].push(r, y.w);
        self.linear[2].push(r.add(r.sub(l)), w2);
        self.quartic[0].push(eq, x.four);
        self.quartic[1].push(eq, y.four);
        let sq = step.square();
        let dd = sq.add(sq);
        let mut delta = y.z.sub(x.z).add(dd);
        let mut z = y.z.add(delta);
        if binary {
            self.binary[0].push(eq, x.z.sub(x.w.add(x.w)));
            self.binary[1].push(eq, y.z.sub(y.w.add(y.w)));
            self.binary[2].push(eq, z.sub(w2.add(w2)));
        }
        for dst in &mut self.quartic[2..] {
            dst.push(eq, z.square().sub(z.add(z)));
            delta = delta.add(dd);
            z = z.add(delta);
        }
    }

    fn finish(self) -> Terms {
        Terms {
            linear: self.linear.map(E4Products::finish),
            binary: self.binary.map(E4Products::finish),
            quartic: self.quartic.map(E4Products::finish),
        }
    }
}

impl Terms {
    fn merge(mut self, other: Self) -> Self {
        for (x, y) in self
            .linear
            .iter_mut()
            .chain(&mut self.binary)
            .chain(&mut self.quartic)
            .zip(
                other
                    .linear
                    .into_iter()
                    .chain(other.binary)
                    .chain(other.quartic),
            )
        {
            *x = x.add(y);
        }
        self
    }

    fn grid(self, a: E4, b: E4, tau: E4) -> Grid {
        let quadratic = |[u, v, w]: [E4; 3]| {
            let d = w.sub(v).sub(v.sub(u));
            let mut out = [u, v, w, E4::ZERO, E4::ZERO, E4::ZERO];
            for i in 3..6 {
                out[i] = out[i - 1].add(out[i - 1].sub(out[i - 2])).add(d);
            }
            out
        };
        let l = quadratic(self.linear);
        let two = quadratic(self.binary);
        let q = self.quartic;
        let last = q[0]
            .add(q[4].sub(q[1]).scale(5))
            .add(q[2].sub(q[3]).scale(10));
        let mut result = Grid::default();
        let mut eq = E4::ONE.sub(tau);
        let step = tau.sub(eq);
        for (i, four) in q.into_iter().chain([last]).enumerate() {
            result[i] = l[i].add(eq.mul(a.mul(four).add(b.mul(two[i]))));
            eq = eq.add(step);
        }
        result
    }
}

fn tail_grid(items: &[Item], a: E4, b: E4, tau: E4) -> Grid {
    items
        .par_chunks(4096)
        .map(|rows| {
            let mut poly = Sums::default();
            for &[u, v] in rows.as_chunks::<2>().0 {
                poly.add_pair(
                    [Sample::new(u.w), Sample::new(v.w)],
                    [u.l, v.l],
                    u.eq.add(v.eq),
                    b != E4::ZERO,
                );
            }
            poly.finish()
        })
        .reduce(Terms::default, Terms::merge)
        .grid(a, b, tau)
}

pub(crate) fn prove(
    routes: crate::folded::routes::Routes,
    engine: Option<&dyn crate::FusedTableEngine>,
    resident: Option<&dyn crate::stage1::DigitsHandle>,
    privacy: spliff_core::PrivacyMode,
    tr: &mut Transcript,
    sink: &mut E4Sink,
    linear: &Linear<'_>,
    v: &Vanish,
    digits: &[i8],
    codes: Option<CodeSource<'_>>,
    pads: &[E4],
) -> Option<(Vec<E4>, E4, E4)> {
    let shape = linear.shape;
    debug_assert!(!shape.leaf());
    let mut mask = Mask {
        pads,
        prefix: E4::ZERO,
        rounds: shape.rounds(),
        claim: linear.target,
        r: Vec::with_capacity(shape.rounds()),
    };
    let q = pads[shape.masks() - 1];
    let mut timer = spliff_verify::profile::Span::new("range_weights");
    let dense_weights = codes.is_none();
    let high = if dense_weights {
        eq_e4(&linear.point[6..])
    } else {
        Vec::new()
    };
    let low = eq_e4(&linear.point[..6]);
    let tau_lo = eq_e4(&v.tau[3..9]);
    let tau_hi = if dense_weights {
        eq_e4(&v.tau[9..])
    } else {
        Vec::new()
    };
    let device_range = match resident.filter(|_| engine.is_some()).map(|h| {
        if codes.is_some() {
            return h.range_from_points(linear, &low, &tau_lo, &v.tau[9..]);
        }
        h.range(crate::stage1::Radix4Weights {
            linear,
            high: &high,
            low: &low,
            tau_hi: &tau_hi,
            tau_lo: &tau_lo,
        })
    }) {
        Some(Ok(p)) if p.quads().len() == 512 => Some(p),
        None | Some(Err(crate::ProveError::Unsupported)) => None,
        _ => return None,
    };
    let mut recovered = zeroize::Zeroizing::new(Vec::new());
    let digits = if device_range.is_none() && digits.is_empty() && codes.is_none() {
        recovered.resize(shape.size * 64, 0);
        resident?.download(&mut recovered).ok()?;
        &recovered[..]
    } else {
        digits
    };
    // Amortize the 16-bit histogram on large structural-mode inputs.
    let mut packed = (device_range.is_none()
        && privacy == spliff_core::PrivacyMode::ZkStructuralZeroSkip
        && shape.data >= 4096)
        .then(|| match codes {
            None => packed::Packed::new(digits, linear, &high, &tau_hi),
            Some(source) => packed::Packed::from_codes(source, linear, v),
        });
    let host_path = if codes.is_some() {
        "host_replay"
    } else if !recovered.is_empty() {
        "host_download"
    } else if packed.is_some() {
        "host_packed"
    } else {
        "host_dense"
    };
    let mut reason = if privacy != spliff_core::PrivacyMode::ZkStructuralZeroSkip {
        "constant_time"
    } else if engine.is_none() {
        "no_engine"
    } else if resident.is_none() {
        "no_resident_digits"
    } else {
        "unsupported"
    };
    if device_range.is_some() {
        routes.event("range_buckets", "resident", "accepted");
    } else {
        routes.event("range_buckets", host_path, reason);
    }
    let mut items = if device_range.is_some() || packed.is_some() {
        Vec::new()
    } else {
        vec![Item::default(); tau_hi.len() * 64]
    };
    items.par_chunks_mut(64).enumerate().for_each(|(i, chunk)| {
        let s = if i < shape.data {
            high[i].mul(linear.scale)
        } else {
            E4::ZERO
        };
        for (k, row) in chunk.iter_mut().enumerate() {
            row.eq = tau_hi[i].mul(tau_lo[k]);
            row.l = if i < shape.data {
                s.mul(low[k])
            } else {
                linear.pads.get(i - shape.data).map_or(E4::ZERO, |a| a[k])
            };
        }
    });
    sink.reserve(shape.masks());
    timer.next("buckets");
    let (even_odd, quads) = match (&device_range, &mut packed) {
        (Some(p), _) => (marginalize(p.quads()), p.quads().to_vec()),
        (_, Some(p)) => p.buckets(linear, &low, &tau_lo),
        _ => buckets(digits, &items),
    };
    timer.next("prefix");
    let digits4 = alphabet();
    let grid = prefix(
        &even_odd,
        &digits4,
        v,
        &[],
        E4::ZERO,
        q,
        range::degree(0, false),
    );
    let first = mask.send(tr, sink, grid)?;
    let shift = q.mul(p2(first));
    let pairs = extend_table::<16>(&digits4, first);
    let grid = prefix(&quads, &pairs, v, &mask.r, shift, E4::ZERO, 5);
    drop(quads);
    mask.send(tr, sink, grid)?;
    timer.next("third");
    let halves = extend_table::<256>(&pairs, mask.r[1]);
    let pairs = |i: usize| {
        let d = digits.get(8 * i..8 * i + 8).unwrap_or(&[0; 8]);
        [
            halves[code(&d[..4])].add(shift),
            halves[code(&d[4..])].add(shift),
        ]
    };
    let factors_at = |x| factors(v, &[first, mask.r[1], x]);
    let fs: [_; 6] = core::array::from_fn(|i| factors_at(E4::from_scalar(i as u64)));
    if let Some(device) =
        engine.filter(|_| device_range.is_some() || (codes.is_none() && resident.is_none()))
    {
        let input = crate::stage1::Radix4Tail {
            digits,
            linear,
            high: &high,
            low: &low,
            tau_hi: &tau_hi,
            tau_lo: &tau_lo,
            table: halves.map(|v| v.add(shift)),
            factors: fs.map(|(l, a, b)| [l, a, b]),
        };
        let mut fixed = None;
        let mut bind = |values: [E4; 6]| {
            let mut grid = Grid::default();
            grid[..6].copy_from_slice(&values);
            let x = mask.send(tr, sink, grid)?;
            let (l, a, b) = *fixed.get_or_insert_with(|| factors(v, &mask.r));
            Some([x, l, a, b])
        };
        let prepared = device_range.is_some();
        // The device call covers round three through the final bind.
        timer.next("device_range_tail");
        let result = match device_range {
            Some(p) => p.tail(&input.table, &input.factors, &mut bind),
            None => device.radix4_tail(&input, &mut bind),
        };
        match result {
            Ok(w) if mask.r.len() == mask.rounds => {
                let path = if prepared { "resident" } else { "engine_tail" };
                routes.event("range_tail", path, "accepted");
                sink.push_e4(w);
                return Some((mask.r, mask.claim, w));
            }
            Err(crate::ProveError::Unsupported) if mask.r.len() == 2 && !prepared => {
                timer.next("third");
                reason = "unsupported";
            }
            _ => return None,
        }
    }
    routes.event("range_tail", host_path, reason);
    let grid = if let Some(p) = &packed {
        p.third(&halves.map(|v| v.add(shift)), &fs)
    } else {
        items
            .par_chunks(4096)
            .enumerate()
            .map(|(j, rows)| {
                let mut grid = [E4::ZERO; 10];
                for (i, row) in rows.iter().enumerate() {
                    let [mut w, y] = pairs(j * 4096 + i);
                    let step = y.sub(w);
                    for (dst, (l, a, b)) in grid.iter_mut().zip(fs) {
                        *dst = dst
                            .add(row.l.mul(l).mul(w))
                            .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                        w = w.add(step);
                    }
                }
                grid
            })
            .reduce(|| [E4::ZERO; 10], plus)
    };
    let x = mask.send(tr, sink, grid)?;
    let (l, a, b) = factors(v, &mask.r);
    timer.next("tail");
    if let Some(p) = packed {
        items = p.coefficients(
            &halves.map(|v| v.add(shift)),
            linear,
            v,
            &high,
            &tau_hi,
            low,
            tau_lo,
            &mut mask,
            tr,
            sink,
        )?;
    } else {
        items.par_iter_mut().enumerate().for_each(|(i, item)| {
            let [u, v] = pairs(i);
            item.w = lerp(u, v, x);
            item.l = item.l.mul(l);
        });
    }
    while items.len() > 1 {
        let grid = tail_grid(&items, a, b, v.tau[mask.r.len()]);
        let x = mask.send(tr, sink, grid)?;
        let half = items.len() / 2;
        for i in 0..half {
            items[i] = items[2 * i].fold(items[2 * i + 1], x);
        }
        items.truncate(half);
    }
    let w = items[0].w;
    sink.push_e4(w);
    Some((mask.r, mask.claim, w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::field::signed60;
    #[test]
    fn tail_matches_six_direct_evaluations() {
        let mut tr = Transcript::cascade();
        let mut draw = || tr.draw_e4(b"pair");
        for tau in [E4::ZERO, E4::ONE, draw()] {
            for b in [E4::ZERO, draw()] {
                let a = draw();
                let mut items = Vec::new();
                for _ in 0..17 {
                    let eq = draw();
                    for bit in [E4::ONE.sub(tau), tau] {
                        items.push(Item {
                            l: draw(),
                            w: draw(),
                            eq: eq.mul(bit),
                        });
                    }
                }
                let grid = tail_grid(&items, a, b, tau);
                for (i, &actual) in grid[..6].iter().enumerate() {
                    let x = E4::from_scalar(i as u64);
                    let want = items.chunks_exact(2).fold(E4::ZERO, |acc, p| {
                        let t = p[0].fold(p[1], x);
                        acc.add(t.l.mul(t.w))
                            .add(t.eq.mul(a.mul(p4(t.w)).add(b.mul(p2(t.w)))))
                    });
                    assert_eq!(actual, want);
                }
            }
        }
    }

    #[test]
    fn packed_matches_dense_transcript_with_gaps_and_pads() {
        use spliff_core::PrivacyMode;
        use spliff_verify::pcs::{
            draw_e4_vec,
            layers::{vars, Shape},
        };
        for (n, narrow) in [(4097, true), (16385, false)] {
            let shape = Shape::new(n, narrow).unwrap();
            let mut tr = Transcript::cascade();
            let point = draw_e4_vec(&mut tr, b"point", vars(n));
            let mut linear = Linear::new(shape, &point, tr.draw_e4(b"scale"), E4::ZERO);
            let v = Vanish::draw(&mut tr, vars(shape.size), narrow);
            let pads = draw_e4_vec(&mut tr, b"pads", shape.masks());
            let mut digits = vec![0i8; shape.size * 64];
            let weights = eq_e4(&point);
            let mut target = E4::ZERO;
            for (i, d) in digits.chunks_exact_mut(8).enumerate() {
                let code = if (i / 64) % 3 != 1 {
                    if narrow {
                        0xc000
                    } else {
                        0x8000
                    }
                } else {
                    (i * 137 & if narrow { 0x7fff } else { 0xffff })
                        | if narrow { 0x8000 } else { 0 }
                };
                for (j, k) in d.iter_mut().enumerate() {
                    *k = ((code >> (2 * j)) & 3) as i8 - 2;
                }
                let w = if i < 64 * n {
                    weights[i].mul(linear.scale)
                } else {
                    linear.pads.as_flattened()[i - 64 * n]
                };
                target = target.add(w.scale(signed60(code as i128 - 43690)));
            }
            linear.target = target;
            let codes: Vec<[u16; 64]> = digits
                .chunks_exact(512)
                .map(|ring| core::array::from_fn(|i| code(&ring[8 * i..8 * i + 8]) as u16))
                .collect();
            let run = |privacy, compact| {
                let mut tr = tr.clone();
                let mut sink = E4Sink::default();
                let read = |i: usize| codes[i];
                let end = prove(
                    crate::folded::routes::Routes::default(),
                    None,
                    None,
                    privacy,
                    &mut tr,
                    &mut sink,
                    &linear,
                    &v,
                    if compact { &[] } else { &digits },
                    if compact {
                        Some(CodeSource {
                            len: codes.len(),
                            read: &read,
                        })
                    } else {
                        None
                    },
                    &pads,
                )
                .unwrap();
                (end, sink.finish(), tr.squeeze_digest(b"next"))
            };
            let expected = run(PrivacyMode::ZkConstantTime, false);
            assert_eq!(expected, run(PrivacyMode::ZkStructuralZeroSkip, false));
            assert_eq!(expected, run(PrivacyMode::ZkStructuralZeroSkip, true));
        }
    }

    #[test]
    fn second_prefix_matches_dense_with_zero_padding() {
        let mut tr = Transcript::new(&[1; 32], &[9; 32]);
        let digits: Vec<_> = (0..256)
            .flat_map(|i| (0..8).map(move |k| (((i >> (2 * (k % 4))) + k / 4) % 4) as i8 - 2))
            .collect();
        let items: Vec<_> = (0..257)
            .map(|_| Item {
                l: tr.draw_e4(b"l"),
                eq: tr.draw_e4(b"eq"),
                w: E4::ZERO,
            })
            .collect();
        let (_, quads) = buckets(&digits, &items);
        let r = tr.draw_e4(b"r");
        let values = extend_table::<16>(&alphabet(), r);
        let v = Vanish::draw(&mut tr, 3, true);
        for shift in [E4::ZERO, p2(r).mul(tr.draw_e4(b"q"))] {
            let grid = prefix(&quads, &values, &v, &[r], shift, E4::ZERO, 5);
            for (t, &y) in grid[..=5].iter().enumerate() {
                let x = E4::from_scalar(t as u64);
                let mut dense = E4::ZERO;
                for (i, row) in items.iter().enumerate() {
                    let d = digits.get(8 * i..8 * i + 8).unwrap_or(&[0; 8]);
                    for (j, quad) in d.chunks_exact(4).enumerate() {
                        let at = |i: usize| E4::from_scalar(signed60(quad[i].into()));
                        let w = lerp(lerp(at(0), at(1), r), lerp(at(2), at(3), r), x).add(shift);
                        let (l, a, b) = factors(&v, &[r, x, E4::from_scalar(j as u64)]);
                        dense = dense
                            .add(row.l.mul(l).mul(w))
                            .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                    }
                }
                assert_eq!(y, dense);
            }
        }
    }

    #[test]
    fn xor_and_quaternary_buckets_match_dense_with_endpoint_pad() {
        let digits: Vec<i8> = (-2..=1)
            .flat_map(|a| (-2..=1).flat_map(move |b| [a, b, a, b, a, b, a, b]))
            .collect();
        let items: Vec<_> = (0..16)
            .map(|i| Item {
                l: E4([i + 1, 2, 3, 4]),
                eq: E4([7, 1, i, 9]),
                w: E4::ZERO,
            })
            .collect();
        let v = Vanish {
            tau: vec![E4([4, 5, 6, 1]); 3],
            beta: E4([2, 0, 5, 3]),
            sign: E4([3, 7, 13, 17]),
        };
        let (pairs, _) = buckets(&digits, &items);
        for (q, degree) in [(E4::ZERO, 5), (E4([7, 5, 3, 1]), 9)] {
            let grid = prefix(&pairs, &alphabet(), &v, &[], E4::ZERO, q, degree);
            for (t, &value) in grid[..=degree].iter().enumerate() {
                let x = E4::from_scalar(t as u64);
                let mut dense = E4::ZERO;
                for (row, d) in items.iter().zip(digits.chunks_exact(8)) {
                    for (j, pair) in d.chunks_exact(2).enumerate() {
                        let (l, a, b) = factors(
                            &v,
                            &[
                                x,
                                E4::from_scalar((j & 1) as u64),
                                E4::from_scalar((j >> 1) as u64),
                            ],
                        );
                        let z = i128::from(pair[0]) + t as i128 * i128::from(pair[1] - pair[0]);
                        let w = E4::from_scalar(signed60(z)).add(q.mul(p2(x)));
                        dense = dense
                            .add(row.l.mul(l).mul(w))
                            .add(row.eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                    }
                }
                assert_eq!(value, dense);
            }
        }
    }
}

/// Private fraction tree. Each row holds the numerator and denominator
/// of the even child followed by those of the odd child.
pub(crate) mod logup {
    use super::*;
    use spliff_core::field::{signed60, PM60_D};
    use spliff_verify::pcs::layers::logup::{Layout, Tree, RADIX};
    use zeroize::Zeroizing;

    type Pair = [E4; 4];
    type Level = Zeroizing<Vec<Pair>>;

    // Keep the committed digits in their original representation. The
    // lowest level accounts for half the tree and is cheap to regenerate.
    struct Bottom<'a> {
        layout: Layout,
        data: &'a [i32],
        gamma: E4,
        high: E4,
    }

    impl Bottom<'_> {
        #[inline]
        fn row(&self, i: usize) -> Pair {
            let (digits, counts) = self.data.split_at(self.layout.digits * PM60_D);
            if i < digits.len() / 2 {
                let den = |x: i32| self.gamma.add(E4::from_scalar(signed60(x.into())));
                return [
                    E4::ONE,
                    den(digits[2 * i]),
                    self.high,
                    den(digits[2 * i + 1]),
                ];
            }
            let base = 2 * i - digits.len();
            if base >= self.layout.bins {
                return [E4::ZERO, self.gamma, E4::ZERO, self.gamma];
            }
            let mut pair = [E4::ZERO; 4];
            for (k, dst) in pair.chunks_exact_mut(2).enumerate() {
                let j = base + k;
                let (v, weight) = self.layout.bin(j, self.high);
                let m = i64::from(counts[2 * j]) + RADIX as i64 * i64::from(counts[2 * j + 1]);
                dst[0] = weight.scale(signed60(-i128::from(m)));
                dst[1] = self.gamma.add(v);
            }
            pair
        }
    }

    pub(crate) struct Fractions<'a> {
        bottom: Option<Bottom<'a>>,
        levels: Vec<Level>,
        rows: Level,
        point: Vec<E4>,
        prefix: E4,
        mix: E4,
    }

    #[inline]
    fn numerator([a, b, c, d]: Pair) -> E4 {
        a.mul(d).add(c.mul(b))
    }

    impl<'a> Fractions<'a> {
        pub fn new(layout: Layout, data: &'a [i32], (gamma, high): (E4, E4)) -> Self {
            let bottom = Bottom {
                layout,
                data,
                gamma,
                high,
            };
            let mut levels: Vec<Level> = Vec::with_capacity(layout.depth - 1);
            for d in (0..layout.depth - 1).rev() {
                let mut parent = Zeroizing::new(vec![[E4::ZERO; 4]; 1 << d]);
                let child = levels.last();
                parent
                    .par_iter_mut()
                    .with_min_len(256)
                    .enumerate()
                    .for_each(|(j, dst)| {
                        for i in 0..2 {
                            let k = 2 * j + i;
                            let row = child.map_or_else(|| bottom.row(k), |v| v[k]);
                            dst[2 * i] = numerator(row);
                            dst[2 * i + 1] = row[1].mul(row[3]);
                        }
                    });
                levels.push(parent);
            }
            Self {
                bottom: Some(bottom),
                levels,
                rows: Zeroizing::new(Vec::new()),
                point: Vec::new(),
                prefix: E4::ONE,
                mix: E4::ZERO,
            }
        }
    }

    impl Tree for Fractions<'_> {
        fn start(&mut self, point: &[E4], mix: E4) -> Option<()> {
            // Mix once per row. This linear change of variables commutes
            // with every bind and is undone before blinding the children.
            let premix = |row: &mut Pair| row[0] = row[0].add(mix.mul(row[1]));
            self.rows = if let Some(mut v) = self.levels.pop() {
                v.par_iter_mut().with_min_len(1024).for_each(premix);
                v
            } else {
                let bottom = self.bottom.take()?;
                // Truncating to one row retained up to 16 MiB. Drop that
                // allocation before constructing the 32 MiB bottom level.
                self.rows = Zeroizing::new(Vec::new());
                let mut v = Zeroizing::new(vec![[E4::ZERO; 4]; 1 << (bottom.layout.depth - 1)]);
                v.par_iter_mut()
                    .with_min_len(1024)
                    .enumerate()
                    .for_each(|(i, row)| {
                        *row = bottom.row(i);
                        premix(row);
                    });
                v
            };
            self.point.clear();
            self.point.extend_from_slice(point);
            self.prefix = E4::ONE;
            self.mix = mix;
            (self.rows.len() == 1 << point.len()).then_some(())
        }

        fn grid(&self) -> [E4; 4] {
            // Factor eq into the bound prefix, current variable and
            // untouched suffix. Only the quadratic part varies by row.
            let (&t, rest) = self.point.split_first().unwrap();
            // One low table shared across all tiles, one high weight per tile.
            let (lo, hi) = rest.split_at(rest.len().min(10));
            let low = eq_e4(lo);
            let high = eq_e4(hi);
            let [zero, one, leading] = self
                .rows
                .par_chunks(2048)
                .zip(high.par_iter())
                .map(|(rows, &h)| {
                    let mut sums: [E4Products; 3] = core::array::from_fn(|_| E4Products::default());
                    for (&[a, b], &w) in rows.as_chunks::<2>().0.iter().zip(&low) {
                        sums[0].push(w, numerator(a));
                        sums[1].push(w, numerator(b));
                        sums[2].push(w, numerator(core::array::from_fn(|i| b[i].sub(a[i]))));
                    }
                    sums.map(|s| h.mul(s.finish()))
                })
                .reduce(
                    || [E4::ZERO; 3],
                    |a, b| core::array::from_fn(|i| a[i].add(b[i])),
                );
            // Q(x) = Q(0) + x (Q(1)-Q(0)) + x (x-1) leading.
            let second = leading.add(leading);
            let two = one.add(one.sub(zero)).add(second);
            let three = two.add(two.sub(one)).add(second);
            let mut weight = E4::ONE.sub(t);
            let step = t.sub(weight);
            [zero, one, two, three].map(|v| {
                let value = self.prefix.mul(weight).mul(v);
                weight = weight.add(step);
                value
            })
        }

        fn bind(&mut self, x: E4) {
            let t = self.point.remove(0);
            self.prefix = self.prefix.mul(range::eq_points(&[t], &[x]));
            let n = self.rows.len() / 2;
            // Compact only after all workers have read their tile. The
            // zeroizing Vec also wipes spare capacity when the level ends.
            const TILE: usize = 1024;
            self.rows.par_chunks_mut(TILE).for_each(|tile| {
                for j in 0..tile.len() / 2 {
                    tile[j] = core::array::from_fn(|i| lerp(tile[2 * j][i], tile[2 * j + 1][i], x));
                }
            });
            for start in (TILE..self.rows.len()).step_by(TILE) {
                self.rows.copy_within(start..start + TILE / 2, start / 2);
            }
            self.rows.truncate(n);
        }

        fn children(&self) -> Pair {
            let [a, b, c, d] = self.rows[0];
            [a.sub(self.mix.mul(b)), b, c, d]
        }
    }

    #[test]
    fn logup_grids_match_dense_cubic_and_raw_children() {
        use spliff_verify::pcs::layers::{logup::combine, Shape};

        let layout = Layout::new(Shape::new(1, true).unwrap());
        let data: Vec<_> = (0..layout.rings() * PM60_D)
            .map(|i| (i % 17) as i32 - 8)
            .collect();
        let mut tr = Transcript::cascade();
        let mut draw = || tr.draw_e4(b"test");
        let mut tree = Fractions::new(layout, &data, (draw(), draw()));
        let mut point = Vec::new();
        for depth in 0..layout.depth {
            let mix = draw();
            let mut rows = if let Some(level) = tree.levels.last() {
                level.to_vec()
            } else {
                let leaf = tree.bottom.as_ref().unwrap();
                (0..1 << depth).map(|i| leaf.row(i)).collect()
            };
            tree.start(&point, mix).unwrap();
            let mut eq = eq_e4(&point);
            for _ in 0..depth {
                let expected = core::array::from_fn(|k| {
                    let x = E4::from_scalar(k as u64);
                    let mut sum = E4::ZERO;
                    for i in 0..rows.len() / 2 {
                        let w = lerp(eq[2 * i], eq[2 * i + 1], x);
                        let v =
                            core::array::from_fn(|j| lerp(rows[2 * i][j], rows[2 * i + 1][j], x));
                        sum = sum.add(w.mul(combine(v, mix)));
                    }
                    sum
                });
                assert_eq!(tree.grid(), expected);
                let x = draw();
                tree.bind(x);
                let n = rows.len() / 2;
                for i in 0..n {
                    rows[i] = core::array::from_fn(|j| lerp(rows[2 * i][j], rows[2 * i + 1][j], x));
                    eq[i] = lerp(eq[2 * i], eq[2 * i + 1], x);
                }
                rows.truncate(n);
                eq.truncate(n);
            }
            assert_eq!(tree.children(), rows[0]);
            point.push(draw());
        }
    }
}

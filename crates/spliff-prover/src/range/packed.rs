//! Structural-mode radix reduction. Rows are interchangeable only through
//! the six coefficient rounds. Restore their original positions before
//! binding any ring variable.
use super::*;
use spliff_verify::pcs::layers::PLANES;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use neon::{encode_neon as encode, Table as Weights};
#[cfg(target_arch = "x86_64")]
mod x86;

const CODES: usize = 1 << 16;
const WIDTH: usize = 64;

// Each lane can hold sixteen canonical residues. Keep the counters
// separate so the two weights of one pattern occupy one cache line.
#[derive(Clone, Copy, Default)]
struct BucketSum([[u64; 4]; 2]);

impl BucketSum {
    #[inline(always)]
    fn push(&mut self, weights: Bucket, count: &mut u8) {
        for (dst, w) in self.0.iter_mut().zip(weights) {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: both arrays contain two complete pairs of u64s.
            unsafe {
                use std::arch::aarch64::*;
                for i in [0, 2] {
                    let x = dst.as_mut_ptr().add(i);
                    vst1q_u64(x, vaddq_u64(vld1q_u64(x), vld1q_u64(w.0.as_ptr().add(i))));
                }
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            for (d, v) in dst.iter_mut().zip(w.0) {
                *d += v;
            }
        }
        self.carry(count);
    }

    #[inline(always)]
    fn carry(&mut self, count: &mut u8) {
        *count += 1;
        if *count == 16 {
            self.0 = self.finish().map(|v| v.0);
            *count = 1;
        }
    }

    #[inline]
    fn finish(self) -> Bucket {
        use spliff_core::field::canon60;
        self.0
            .map(|limbs| E4(limbs.map(|v| canon60((v & ((1 << 60) - 1)) + (v >> 60) * 399))))
    }
}

#[test]
fn bucket_carries_match_canonical_sums() {
    use spliff_core::field::P60;
    let mut bucket = BucketSum::default();
    let mut count = 0;
    let mut want = [E4::ZERO; 2];
    for i in 0..257 {
        let pair = [E4([P60 - 1; 4]), E4([0, P60 - 1 - i, i, P60 / 2])];
        bucket.push(pair, &mut count);
        merge(&mut want, pair);
        assert_eq!(bucket.finish(), want);
    }
}

// Preserve the order of repeated codes across the carry at 16.
// BucketSum::push already adds both weights with NEON on AArch64.
#[inline]
fn scatter(
    hist: &mut [BucketSum],
    counts: &mut [u8],
    codes: &[u16; WIDTH],
    l: &[E4; WIDTH],
    eq: &[E4; WIDTH],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: keep the ISA transition outside all 64 updates.
        return unsafe { x86::scatter(hist, counts, codes, l, eq) };
    }
    for (k, &id) in codes.iter().enumerate() {
        hist[id as usize].push([l[k], eq[k]], &mut counts[id as usize]);
    }
}

// Prepare each public table once, outside the parallel row loop. Later
// rounds halve the width, so the last few products can use scalar E4.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
struct Weights<'a> {
    values: &'a [E4],
    #[cfg(target_arch = "x86_64")]
    table: Option<x86::Table>,
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
impl<'a> Weights<'a> {
    fn new(values: &'a [E4]) -> Self {
        Self {
            values,
            #[cfg(target_arch = "x86_64")]
            table: x86::Table::new(values),
        }
    }

    #[inline]
    fn fill(&self, row: E4, dst: &mut [E4]) {
        let dst = &mut dst[..self.values.len()];
        #[cfg(target_arch = "x86_64")]
        if let Some(table) = &self.table {
            return table.fill(row, dst);
        }
        for (d, &w) in dst.iter_mut().zip(self.values) {
            *d = row.mul(w);
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn encode(ring: &[i8; WIDTH * PLANES]) -> [u16; WIDTH] {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: dispatch on the required ISA and read exactly one ring.
    unsafe {
        if is_x86_feature_detected!("avx512bw") {
            return x86::encode_avx512(ring);
        }
        if is_x86_feature_detected!("avx2") {
            return x86::encode_avx2(ring);
        }
    }
    core::array::from_fn(|k| code(&ring[k * PLANES..][..PLANES]) as u16)
}

#[derive(Clone, Copy)]
struct Row {
    index: usize,
    l: E4,
    eq: E4,
    codes: [u16; WIDTH],
}

// Factoring by low and high index bits avoids two padded, ring-sized
// E4 vectors while the original digit codes are live.
struct Point {
    lo: Vec<E4>,
    hi: Vec<E4>,
}
impl Point {
    fn new(r: &[E4]) -> Self {
        let (lo, hi) = r.split_at(r.len() / 2);
        Self {
            lo: eq_e4(lo),
            hi: eq_e4(hi),
        }
    }
    fn at(&self, i: usize) -> E4 {
        self.lo[i % self.lo.len()].mul(self.hi[i / self.lo.len()])
    }
    fn len(&self) -> usize {
        self.lo.len() * self.hi.len()
    }
}

// Each unbound coefficient indexes a consecutive block of codes. The
// challenges already bound are its low bits, in little-endian order.
#[inline]
fn contracted(codes: &[u16; WIDTH], i: usize, prefix: &[E4], bound: &[Sample]) -> E4 {
    E4::sum_products(
        prefix
            .iter()
            .zip(&codes[i * prefix.len()..])
            .map(|(&e, &k)| (e, bound[k as usize].w)),
    )
}

struct Stream<'a> {
    codes: CodeSource<'a>,
    live: Vec<usize>,
    high: Point,
    tau: Point,
}

pub(super) struct Packed<'a> {
    stream: Option<Stream<'a>>,
    rows: Vec<Row>,
    hist: Vec<Bucket>,
}

impl<'a> Packed<'a> {
    pub(super) fn from_codes(codes: CodeSource<'a>, linear: &Linear<'_>, v: &Vanish) -> Self {
        let n = linear.shape.data;
        let high = Point::new(&linear.point[6..]);
        let tau = Point::new(&v.tau[9..]);
        let zero = if linear.shape.narrow { 0xc000 } else { 0x8000 };
        let live = (0..codes.len)
            .into_par_iter()
            .filter(|&i| i >= n || (codes.read)(i) != [zero; WIDTH])
            .collect();
        let missing = (0..n)
            .into_par_iter()
            .filter(|&i| (codes.read)(i) == [zero; WIDTH])
            .map(|i| [high.at(i), tau.at(i)])
            .reduce(
                || [E4::ZERO; 2],
                |mut a, b| {
                    merge(&mut a, b);
                    a
                },
            );
        let padding = E4::ONE.sub(spliff_verify::folded::lt_prefix_e4(codes.len, &v.tau[9..]));
        Self {
            stream: Some(Stream {
                codes,
                live,
                high,
                tau,
            }),
            rows: vec![
                Row {
                    index: 0,
                    l: missing[0].mul(linear.scale),
                    eq: missing[1],
                    codes: [zero; WIDTH],
                },
                Row {
                    index: 0,
                    l: E4::ZERO,
                    eq: padding,
                    codes: [0xaaaa; WIDTH],
                },
            ],
            hist: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.rows.len() + self.stream.as_ref().map_or(0, |s| s.live.len())
    }

    fn codes(&self, j: usize) -> [u16; WIDTH] {
        if let Some(s) = &self.stream {
            if let Some(&i) = s.live.get(j) {
                return (s.codes.read)(i);
            }
            return self.rows[j - s.live.len()].codes;
        }
        self.rows[j].codes
    }

    fn weights(&self, j: usize, linear: &Linear<'_>) -> (usize, E4, E4) {
        let row = if let Some(s) = &self.stream {
            if let Some(&i) = s.live.get(j) {
                let l = if i < linear.shape.data {
                    s.high.at(i).mul(linear.scale)
                } else {
                    E4::ZERO
                };
                return (i, l, s.tau.at(i));
            }
            &self.rows[j - s.live.len()]
        } else {
            &self.rows[j]
        };
        (row.index, row.l, row.eq)
    }

    fn materialize(&self, bound: &[Sample], challenges: &[E4]) -> Vec<E4> {
        if let &[x] = challenges {
            if self.stream.is_some() {
                return Vec::new();
            }
            return self
                .rows
                .par_iter()
                .map(|row| {
                    let at = |i: usize| bound[row.codes[i] as usize].w;
                    core::array::from_fn(|j| lerp(at(2 * j), at(2 * j + 1), x))
                })
                .collect::<Vec<[E4; WIDTH / 2]>>()
                .into_flattened();
        }
        debug_assert_eq!(challenges.len(), 3);
        let prefix = eq_e4(challenges);
        (0..self.len())
            .into_par_iter()
            .map(|j| {
                let codes = self.codes(j);
                core::array::from_fn(|i| contracted(&codes, i, &prefix, bound))
            })
            .collect::<Vec<[E4; 8]>>()
            .into_flattened()
    }

    pub(super) fn new(digits: &[i8], linear: &Linear<'_>, high: &[E4], tau_hi: &[E4]) -> Self {
        let n = linear.shape.data;
        let zero = if linear.shape.narrow { 0xc000 } else { 0x8000 };
        let mut rows: Vec<_> = digits
            .par_chunks_exact(WIDTH * PLANES)
            .enumerate()
            .filter_map(|(i, ring)| {
                let codes = encode(ring.try_into().unwrap());
                if i < n && codes == [zero; WIDTH] {
                    return None;
                }
                Some(Row {
                    index: i,
                    l: if i < n {
                        high[i].mul(linear.scale)
                    } else {
                        E4::ZERO
                    },
                    eq: tau_hi[i],
                    codes,
                })
            })
            .collect();
        // A zero logical coefficient is a nonzero digit pattern. Outer
        // multilinear padding instead has eight literal zero digits. Both
        // contribute after the endpoint shift. Sum their weights separately.
        let mut missing = [E4::ZERO; 2];
        let mut live = rows.iter().peekable();
        for i in 0..n {
            if live.peek().is_some_and(|r| r.index == i) {
                live.next();
            } else {
                merge(&mut missing, [high[i], tau_hi[i]]);
            }
        }
        rows.push(Row {
            index: 0,
            l: missing[0].mul(linear.scale),
            eq: missing[1],
            codes: [zero; WIDTH],
        });
        rows.push(Row {
            index: 0,
            l: E4::ZERO,
            eq: spliff_verify::pcs::e4_sum(&tau_hi[digits.len() / (WIDTH * PLANES)..]),
            codes: [0xaaaa; WIDTH],
        });
        Self {
            stream: None,
            rows,
            hist: Vec::new(),
        }
    }

    // Each worker accumulates a private 4 MiB table. Marginalizing its
    // two byte positions gives exactly the existing two-round prefix.
    pub(super) fn buckets(
        &mut self,
        linear: &Linear<'_>,
        low: &[E4],
        tau_lo: &[E4],
    ) -> ([Bucket; 64], Vec<Bucket>) {
        let workers = self
            .len()
            .div_ceil(4096)
            .min(rayon::current_num_threads())
            .min(16);
        let n = linear.shape.data;
        let low = Weights::new(low);
        let tau_lo = Weights::new(tau_lo);
        let len = self.len();
        self.hist = (0..workers)
            .into_par_iter()
            .map(|worker| {
                let mut hist = vec![BucketSum::default(); CODES];
                let mut counts = vec![0u8; CODES];
                let mut left = [E4::ZERO; WIDTH];
                let mut eq = [E4::ZERO; WIDTH];
                for j in worker * len / workers..(worker + 1) * len / workers {
                    let (index, weight, tau) = self.weights(j, linear);
                    let l = if index < n {
                        low.fill(weight, &mut left);
                        &left
                    } else {
                        &linear.pads[index - n]
                    };
                    tau_lo.fill(tau, &mut eq);
                    scatter(&mut hist, &mut counts, &self.codes(j), l, &eq);
                }
                hist.into_iter().map(BucketSum::finish).collect::<Vec<_>>()
            })
            .reduce_with(|mut a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    merge(dst, src);
                }
                a
            })
            .unwrap();
        let mut quads = vec![[E4::ZERO; 2]; 512];
        for (k, &w) in self.hist.iter().enumerate() {
            merge(&mut quads[k & 255], w);
            merge(&mut quads[256 + (k >> 8)], w);
        }
        (marginalize(&quads), quads)
    }

    pub(super) fn third(&self, table: &[E4; 256], fs: &[(E4, E4, E4); 6]) -> Grid {
        self.hist
            .par_chunks(1024)
            .enumerate()
            .map(|(j, chunk)| {
                let mut grid = Grid::default();
                for (i, &[l, eq]) in chunk.iter().enumerate() {
                    if l == E4::ZERO && eq == E4::ZERO {
                        continue;
                    }
                    let k = j * 1024 + i;
                    let mut w = table[k & 255];
                    let step = table[k >> 8].sub(w);
                    for (dst, &(s, a, b)) in grid.iter_mut().zip(fs) {
                        *dst = dst
                            .add(l.mul(s).mul(w))
                            .add(eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                        w = w.add(step);
                    }
                }
                grid
            })
            .reduce(Grid::default, plus)
    }

    pub(super) fn coefficients(
        self,
        table: &[E4; 256],
        linear: &Linear<'_>,
        v: &Vanish,
        high: &[E4],
        tau_hi: &[E4],
        mut low: Vec<E4>,
        mut tau_lo: Vec<E4>,
        mask: &mut Mask<'_>,
        tr: &mut Transcript,
        sink: &mut E4Sink,
    ) -> Option<Vec<Item>> {
        let (scale, a, b) = factors(v, &mask.r);
        let x = mask.r[2];
        let bound: Vec<_> = (0..CODES)
            .map(|k| Sample::new(lerp(table[k & 255], table[k >> 8], x)))
            .collect();
        // Only W varies independently across all coefficients. Keep L
        // and eq factored, with the small pad bank as the exception.
        // Normally digit-backed rows cache after one bind and streamed
        // rows replay throughout. Pitch 8 caches both after three binds.
        let pitch = crate::stage1::range_pitch(32);
        let mut values: Vec<E4> = Vec::new();
        let n = linear.shape.data;
        let mut pads = linear.pads.clone();
        for k in &mut low {
            *k = k.mul(scale);
        }
        for k in pads.as_flattened_mut() {
            *k = k.mul(scale);
        }
        let mut width = WIDTH;
        while width > 1 {
            let mut eq = [E4::ZERO; WIDTH / 2];
            for j in 0..width / 2 {
                eq[j] = tau_lo[2 * j].add(tau_lo[2 * j + 1]);
            }
            let left = Weights::new(&low[..width]);
            let right = Weights::new(&eq[..width / 2]);
            let prefix = eq_e4(&mask.r[3..]);
            let poly = (0..self.len().div_ceil(128))
                .into_par_iter()
                .map(|block| {
                    let mut poly = Sums::default();
                    let mut ls = [E4::ZERO; WIDTH];
                    let mut eqs = [E4::ZERO; WIDTH / 2];
                    for j in 128 * block..(128 * block + 128).min(self.len()) {
                        let (index, weight, tau) = self.weights(j, linear);
                        let l = if index < n {
                            left.fill(weight, &mut ls);
                            &ls
                        } else {
                            &pads[index - n]
                        };
                        right.fill(tau, &mut eqs);
                        let codes = values.is_empty().then(|| self.codes(j));
                        let at = |i: usize| match &codes {
                            None => Sample::new(values[j * pitch + i]),
                            Some(c) if width == WIDTH => bound[c[i] as usize],
                            Some(c) => Sample::new(contracted(c, i, &prefix, &bound)),
                        };
                        for j in 0..width / 2 {
                            let i = j * 2;
                            poly.add_pair(
                                [at(i), at(i + 1)],
                                [l[i], l[i + 1]],
                                eqs[j],
                                b != E4::ZERO,
                            );
                        }
                    }
                    poly.finish()
                })
                .reduce(Terms::default, Terms::merge);
            let grid = poly.grid(a, b, v.tau[mask.r.len()]);
            let x = mask.send(tr, sink, grid)?;
            let bind = |w: &mut [E4]| {
                for j in 0..width / 2 {
                    w[j] = lerp(w[2 * j], w[2 * j + 1], x);
                }
            };
            if width / 2 == pitch {
                values = self.materialize(&bound, &mask.r[3..]);
            } else if !values.is_empty() {
                values.par_chunks_exact_mut(pitch).for_each(bind);
            }
            bind(&mut low);
            bind(&mut tau_lo);
            for pad in &mut pads {
                bind(pad);
            }
            width /= 2;
        }
        if let Some(stream) = self.stream {
            let coeff = low[0].mul(linear.scale);
            let prefix = eq_e4(&mask.r[3..]);
            let zero = bound[self.rows[0].codes[0] as usize].w;
            let pad = bound[0xaaaa].w;
            let item = |i: usize| {
                let w = if i >= stream.codes.len {
                    pad
                } else if !values.is_empty() {
                    // Live indices are sorted and include every pad ring.
                    // A missing index is a logical zero, never outer padding.
                    stream
                        .live
                        .binary_search(&i)
                        .map_or(zero, |j| values[j * pitch])
                } else {
                    let row = (stream.codes.read)(i);
                    if row == self.rows[0].codes {
                        zero
                    } else {
                        contracted(&row, 0, &prefix, &bound)
                    }
                };
                Item {
                    l: if i < n {
                        stream.high.at(i).mul(coeff)
                    } else {
                        pads.get(i - n).map_or(E4::ZERO, |row| row[0])
                    },
                    w,
                    eq: stream.tau.at(i).mul(tau_lo[0]),
                }
            };
            // A padded table of three E4s per ring can consume several
            // GiB. Replay complete pairs until the remaining table fits
            // in 384 MiB. Keep the dense transcript and original order.
            let limit = if cfg!(test) { 4096 } else { 1 << 22 };
            let mut len = stream.tau.len();
            let mut early = Vec::new();
            fn replay(i: usize, coins: &[E4], read: &impl Fn(usize) -> Item) -> Item {
                match coins.split_last() {
                    None => read(i),
                    Some((&x, rest)) => {
                        replay(2 * i, rest, read).fold(replay(2 * i + 1, rest, read), x)
                    }
                }
            }
            while len > limit {
                let poly = (0..len / 2)
                    .into_par_iter()
                    .fold(Sums::default, |mut sum, i| {
                        let u = replay(2 * i, &early, &item);
                        let v = replay(2 * i + 1, &early, &item);
                        sum.add_pair(
                            [Sample::new(u.w), Sample::new(v.w)],
                            [u.l, v.l],
                            u.eq.add(v.eq),
                            b != E4::ZERO,
                        );
                        sum
                    })
                    .map(Sums::finish)
                    .reduce(Terms::default, Terms::merge);
                let grid = poly.grid(a, b, v.tau[mask.r.len()]);
                early.push(mask.send(tr, sink, grid)?);
                len /= 2;
            }
            return Some(
                (0..len)
                    .into_par_iter()
                    .map(|i| replay(i, &early, &item))
                    .collect(),
            );
        }
        let end = self.rows.len() - 2;
        let zero = values[end * pitch];
        let pad = values[(end + 1) * pitch];
        let coeff = low[0].mul(linear.scale);
        let mut items: Vec<_> = tau_hi
            .par_iter()
            .enumerate()
            .map(|(i, &t)| Item {
                l: if i < n {
                    high[i].mul(coeff)
                } else {
                    pads.get(i - n).map_or(E4::ZERO, |row| row[0])
                },
                w: if i < n { zero } else { pad },
                eq: t.mul(tau_lo[0]),
            })
            .collect();
        for (r, w) in self.rows[..end].iter().zip(values.chunks_exact(pitch)) {
            items[r.index].w = w[0];
        }
        Some(items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::P60;
    use spliff_verify::pcs::layers::Shape;

    #[test]
    fn eight_values_match_three_binds_for_digits_and_codes() {
        use spliff_verify::pcs::{draw_e4_vec, layers::vars};
        let shape = Shape::new(8, true).unwrap();
        let len = shape.size / PLANES;
        let mut tr = Transcript::cascade();
        let point = draw_e4_vec(&mut tr, b"point", vars(shape.data));
        let linear = Linear::new(shape, &point, E4::ONE, E4::ZERO);
        let v = Vanish::draw(&mut tr, vars(shape.size), true);
        let r = draw_e4_vec(&mut tr, b"bind", 3);
        let read = |i: usize| {
            if i % 3 == 0 || i >= shape.data {
                [0xc000u16; WIDTH]
            } else {
                core::array::from_fn(|j| 0x8000 | (i * WIDTH + j) as u16)
            }
        };
        let digits: Vec<_> = (0..len)
            .flat_map(read)
            .flat_map(|k| (0..PLANES).map(move |j| ((k >> (2 * j)) & 3) as i8 - 2))
            .collect();
        let packed = Packed::new(&digits, &linear, &eq_e4(&point[6..]), &eq_e4(&v.tau[9..]));
        let stream = Packed::from_codes(CodeSource { len, read: &read }, &linear, &v);
        // Skip three zero data rows, retain zero pad rings and two aggregate rows.
        assert_eq!(packed.len(), len - 3 + 2);
        let bound: Vec<_> = (0..CODES as u64)
            .map(|k| Sample::new(E4([k, k * k, k + 7, 1])))
            .collect();
        assert!(stream.materialize(&bound, &r[..1]).is_empty());
        let early = packed.materialize(&bound, &r[..1]);
        let expected: Vec<_> = early
            .chunks_exact(4)
            .map(|w| lerp(lerp(w[0], w[1], r[1]), lerp(w[2], w[3], r[1]), r[2]))
            .collect();
        assert_eq!(expected.len(), 8 * packed.len());
        assert_eq!(packed.materialize(&bound, &r), expected);
        assert_eq!(stream.materialize(&bound, &r), expected);
    }

    #[test]
    fn histogram_keeps_logical_zero_and_outer_padding_distinct() {
        let n = 65;
        let weight = |i: usize| E4([P60 - 1, i as u64, P60 / 2, i as u64 * 33]);
        let high: Vec<_> = (0..n).map(weight).collect();
        let tau: Vec<_> = (0..128).map(|i| weight(3 * i)).collect();
        let low: Vec<_> = (0..WIDTH).map(|k| weight(5 * k)).collect();
        let tau_lo: Vec<_> = (0..WIDTH).map(|k| weight(9 * k)).collect();
        for narrow in [false, true] {
            let linear = Linear {
                shape: Shape::new(n, narrow).unwrap(),
                point: &[],
                scale: weight(100),
                pads: vec![core::array::from_fn(weight)],
                target: E4::ZERO,
            };
            let mut digits = vec![-2; (n + 1) * WIDTH * PLANES];
            for (i, ring) in digits.chunks_exact_mut(WIDTH * PLANES).enumerate() {
                for (k, d) in ring.chunks_exact_mut(PLANES).enumerate() {
                    d[7] = i8::from(narrow);
                    if i % 3 != 0 {
                        d[0] = (k % 4) as i8 - 2;
                        d[3] = (i % 4) as i8 - 2;
                    }
                }
            }
            let mut p = Packed::new(&digits, &linear, &high, &tau);
            p.buckets(&linear, &low, &tau_lo);
            let mut want = vec![[E4::ZERO; 2]; CODES];
            for (i, &t) in tau.iter().enumerate() {
                for k in 0..WIDTH {
                    let start = (i * WIDTH + k) * PLANES;
                    let id = code(digits.get(start..start + PLANES).unwrap_or(&[0; PLANES]));
                    let l = if i < n {
                        high[i].mul(linear.scale).mul(low[k])
                    } else if i == n {
                        linear.pads[0][k]
                    } else {
                        E4::ZERO
                    };
                    merge(&mut want[id], [l, t.mul(tau_lo[k])]);
                }
            }
            for (got, expected) in p.hist.iter().zip(want) {
                assert_eq!(*got, expected);
            }
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn bench_range_weights() {
        use std::{hint::black_box, time::Instant};
        let mut tr = Transcript::cascade();
        let base = core::array::from_fn::<_, 6, _>(|_| tr.draw_e4(b"base"));
        let low = eq_e4(&base);
        let table = Weights::new(&low);
        let rows: Vec<_> = (0..32768).map(|_| tr.draw_e4(b"row")).collect();
        let mut ring = [-2; WIDTH * PLANES];
        for (i, d) in ring.iter_mut().enumerate() {
            *d += (i * i.wrapping_add(7) / 11 % 4) as i8;
        }
        for i in 0..9 {
            for simd in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                for _ in 0..262144 {
                    let r = black_box(&ring);
                    let codes = if simd {
                        encode(r)
                    } else {
                        core::array::from_fn(|k| code(&r[k * PLANES..][..PLANES]) as u16)
                    };
                    black_box(codes);
                }
                let encode = start.elapsed();
                let mut dst = [E4::ZERO; WIDTH];
                let start = Instant::now();
                for &x in &rows {
                    if simd {
                        table.fill(x, &mut dst);
                    } else {
                        for (v, &y) in dst.iter_mut().zip(&low) {
                            *v = x.mul(y);
                        }
                    }
                    black_box(&dst);
                }
                eprintln!(
                    "simd={simd} encode_us={} products_us={}",
                    encode.as_micros(),
                    start.elapsed().as_micros()
                );
            }
        }
    }
}

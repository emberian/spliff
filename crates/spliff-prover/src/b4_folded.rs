//! Engine-backed columns for a single unlinked table. All challenge
//! generation and the terminal opening are shared with the PM60 fold.
use crate::{folded::RingOp, pcs::E4Sink, FusedTableEngine, ProveError, TableInputStream};
use rayon::prelude::*;
use spliff_core::{
    b4::{self, PRIMES},
    field::*,
    PrivacyMode, TerminalProfile, Transcript,
};
use spliff_verify::{
    b4_folded::{
        self as protocol, Fraction, Lookup, Shape, Weights, AUX, B, CHUNKS, C_BASE, C_DIGITS, HIST,
        Q_BASE, T_BASE,
    },
    folded::FoldedLayout,
    links::fold::{Row, TAU},
    tensor_bin1::eq_e4,
    VerifierKey,
};

pub fn prove_b4_standalone_with_engine(
    engine: &dyn FusedTableEngine,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    crate::folded::prove_with_width(
        Some(engine),
        vk,
        statement,
        streams,
        privacy,
        profile,
        false,
        true,
    )
}

type DigitRing = [i32; PM60_D];

fn split(mut v: i64, base: i64) -> [i32; 3] {
    let mut out = [0; 3];
    for x in &mut out[..2] {
        let d = (v + base / 2).rem_euclid(base) - base / 2;
        *x = d as i32;
        v = (v - d) / base;
    }
    out[2] = i32::try_from(v).expect("bounded high digit");
    out
}

pub(crate) struct Columns {
    data: Vec<u32>,
    image_words: usize,
}
impl Columns {
    pub(crate) fn compute(
        engine: &dyn FusedTableEngine,
        privacy: PrivacyMode,
        fl: &FoldedLayout,
        shape: &Shape,
        words: &[u64],
    ) -> Result<Self, ProveError> {
        let stride = shape.stride();
        let group = shape.pack * stride;
        let image_words = shape.image_words();
        let len = shape.groups * fl.k * image_words;
        let mut images = match engine.packed_b4(fl, words, privacy) {
            Ok(v) if v.len() == len => v,
            Ok(_) => return Err(ProveError::Layout),
            Err(ProveError::Unsupported) => Vec::new(),
            Err(e) => return Err(e),
        };
        if images.is_empty() {
            images.resize(len, 0);
            // Engines tile the same key rejection stream across each column.
            // Keep the expanded bit input bounded even when K is large.
            let batch = (8 * 1024 * 1024 / group).clamp(1, 128);
            let fill = |(i, dst): (usize, &mut [u32])| -> Result<(), ProveError> {
                let start = i * batch;
                let n_cols = dst.len() / image_words;
                let cols: Vec<_> = (start..start + n_cols)
                    .map(|u| {
                        let mut column = vec![0u8; group];
                        for (lane, row) in column.chunks_exact_mut(stride).enumerate() {
                            let p = (u / fl.k) * shape.pack + lane;
                            let idx = (p * fl.k + u % fl.k) * fl.w_rings[0];
                            if let Some(src) = words.get(idx..idx + fl.w_rings[0]) {
                                for (chunk, &word) in row.chunks_exact_mut(64).zip(src) {
                                    for (b, v) in chunk.iter_mut().enumerate() {
                                        *v = (word >> b) as u8 & 1;
                                    }
                                }
                            }
                        }
                        column
                    })
                    .collect();
                let cm = engine.commit_binary(&cols, &[], privacy)?;
                if cm.len() != dst.len() {
                    return Err(ProveError::Layout);
                }
                dst.copy_from_slice(&cm);
                Ok(())
            };
            images
                .chunks_mut(batch * image_words)
                .enumerate()
                .try_for_each(fill)?;
        }
        Self::from_images(images, shape, fl)
    }

    pub(crate) fn from_images(
        mut images: Vec<u32>,
        shape: &Shape,
        fl: &FoldedLayout,
    ) -> Result<Self, ProveError> {
        let image_words = shape.image_words();
        let cols = shape.groups * fl.k;
        if images.len() != cols * image_words {
            return Err(ProveError::Layout);
        }
        images.par_chunks_exact_mut(2 * B4_N).try_for_each(|r| {
            let mut a = B4Ring {
                p1: r[..B4_N].try_into().unwrap(),
                p2: r[B4_N..].try_into().unwrap(),
            };
            if a.p1.iter().any(|&x| x >= B4_P1) || a.p2.iter().any(|&x| x >= B4_P2) {
                return Err(ProveError::Bridge(crate::bridge::BridgeError::NonCanonical));
            }
            b4::transform(&mut a, true);
            r[..B4_N].copy_from_slice(&a.p1);
            r[B4_N..].copy_from_slice(&a.p2);
            Ok(())
        })?;
        Ok(Self {
            data: images,
            image_words,
        })
    }
    pub(crate) fn ring(&self, i: usize) -> DigitRing {
        let n = self.data.len() / self.image_words;
        let plane = i / n;
        let start = (i % n) * self.image_words + (plane / C_DIGITS) * PM60_D;
        core::array::from_fn(|c| split(i64::from(self.data[start + c]), C_BASE)[plane % C_DIGITS])
    }
}

// CRT is applied to the two transforms of the *same* split polynomial.
// Each integer contraction is far inside (-p1*p2/2,p1*p2/2).
fn centered(x: u32, y: u32) -> i64 {
    const P: i64 = B4_P1 as i64;
    const Q: i64 = B4_P2 as i64;
    const INV: i64 = {
        let (mut a, mut t, mut n) = (P, 1, Q - 2);
        while n != 0 {
            if n & 1 != 0 {
                t = t * a % Q;
            }
            a = a * a % Q;
            n >>= 1;
        }
        t
    };
    let x = i64::from(x);
    let v = x + P * ((i64::from(y) - x) * INV).rem_euclid(Q);
    if v > P * Q / 2 {
        v - P * Q
    } else {
        v
    }
}

fn contraction(keys: &[[B4Ring; 2]], z: &[B4Ring], poly: usize, rank: usize) -> [[i64; B4_N]; 2] {
    core::array::from_fn(|d| {
        let mut a = [0u128; B4_N];
        let mut b = [0u128; B4_N];
        for (k, w) in keys[poly..].iter().step_by(rank * 2).zip(z) {
            for i in 0..B4_N {
                a[i] += u128::from(u64::from(k[d].p1[i]) * u64::from(w.p1[i]));
                b[i] += u128::from(u64::from(k[d].p2[i]) * u64::from(w.p2[i]));
            }
        }
        let mut v = B4Ring {
            p1: a.map(|x| (x % B4_P1 as u128) as u32),
            p2: b.map(|x| (x % B4_P2 as u128) as u32),
        };
        b4::transform(&mut v, true);
        core::array::from_fn(|i| centered(v.p1[i], v.p2[i]))
    })
}

pub(crate) struct Responses {
    aux: Vec<[i32; AUX]>,
    hist: Vec<i64>,
}
impl Responses {
    pub(crate) fn new(
        shape: &Shape,
        cm: &Columns,
        z: &[Row],
        alpha: &[Row],
    ) -> Result<Self, ProveError> {
        let stride = shape.stride() / B4_N;
        let rank = shape.rank();
        let image_words = shape.image_words();
        let key = b4::key(shape.pack * stride);
        let keys: Vec<_> = key
            .into_par_iter()
            .flat_map_iter(|mut a| {
                b4::transform(&mut a, true);
                [a.p1, a.p2].map(|coeff| {
                    [0, 15].map(|shift| {
                        b4::spectrum(coeff.iter().map(|&x| {
                            if shift == 0 {
                                (x & 32767) as i32
                            } else {
                                (x >> 15) as i32
                            }
                        }))
                    })
                })
            })
            .collect();
        let mut aux = vec![[0; AUX]; shape.groups * TAU * image_words];
        aux.par_chunks_mut(image_words)
            .enumerate()
            .try_for_each(|(j, out)| {
                let g = j / TAU;
                let t = j % TAU;
                let freq: Vec<_> = (0..shape.pack * stride)
                    .map(|block| {
                        let p = g * shape.pack + block / stride;
                        let first = block % stride * B4_N;
                        let start = p * shape.width + first;
                        let end = ((p + 1) * shape.width).min(start + B4_N);
                        b4::spectrum(
                            z.get(start..end)
                                .unwrap_or_default()
                                .iter()
                                .map(|v| i32::from(v[t])),
                        )
                    })
                    .collect();
                for (poly, dst) in out.chunks_mut(B4_N).enumerate() {
                    let p = i64::from(PRIMES[poly % 2]);
                    let [mut lo, hi] = contraction(&keys, &freq, poly, rank);
                    for (a, row) in alpha.iter().enumerate() {
                        let start = (g * alpha.len() + a) * image_words + poly * B4_N;
                        for (d, &v) in lo.iter_mut().zip(&cm.data[start..]) {
                            *d -= i64::from(row[t]) * i64::from(v);
                        }
                    }
                    for i in 0..B4_N {
                        let q0 = (lo[i] + B / 2).rem_euclid(B) - B / 2;
                        let carry = (lo[i] - q0) / B;
                        let q = hi[i] + carry - (p / B) * q0;
                        if q % p != 0 {
                            return Err(ProveError::Bridge(crate::bridge::BridgeError::Residue {
                                index: poly * B4_N + i,
                            }));
                        }
                        let [a, b, c] = split(carry, T_BASE);
                        let q1 = q / p;
                        let d = (q1 + Q_BASE / 2).rem_euclid(Q_BASE) - Q_BASE / 2;
                        let e = (q1 - d) / Q_BASE;
                        dst[i] = [
                            q0 as i32,
                            d as i32,
                            i32::try_from(e).map_err(|_| ProveError::Layout)?,
                            a,
                            b,
                            c,
                        ];
                    }
                }
                Ok(())
            })?;
        // Bound memory by the worker count. Each shard visits a disjoint
        // interval of every source, so only the final 32K-bin merge is shared.
        let z = z.as_flattened();
        let aux_digits = aux.as_flattened();
        let count = cm.data.len() * C_DIGITS + z.len() + aux_digits.len();
        let shards = rayon::current_num_threads()
            .min(32)
            .min(count.div_ceil(1 << 18))
            .max(1);
        let mut hist = (0..shards)
            .into_par_iter()
            .map(|i| {
                let part = |len: usize| i * len / shards..(i + 1) * len / shards;
                let mut bins = vec![0i64; B as usize];
                let mut add = |v: i32| -> Result<(), ProveError> {
                    let i = (i64::from(v) + B / 2) as usize;
                    *bins
                        .get_mut(i)
                        .ok_or(ProveError::Bridge(crate::bridge::BridgeError::Wrap))? += 1;
                    Ok(())
                };
                for &v in &cm.data[part(cm.data.len())] {
                    for d in split(i64::from(v), C_BASE) {
                        add(d)?;
                    }
                }
                for &v in &z[part(z.len())] {
                    add(i32::from(v))?;
                }
                for &v in &aux_digits[part(aux_digits.len())] {
                    add(v)?;
                }
                Ok::<_, ProveError>(bins)
            })
            .try_reduce_with(|mut a, b| {
                for (dst, v) in a.iter_mut().zip(b) {
                    *dst += v;
                }
                Ok(a)
            })
            .ok_or(ProveError::Layout)??;
        hist[B as usize / 2] += (1i64 << shape.log) - B - count as i64;
        Ok(Self { aux, hist })
    }

    pub(crate) fn ring(&self, shape: &Shape, fl: &FoldedLayout, z: &[Row], i: usize) -> DigitRing {
        let j = i.wrapping_sub(shape.z.offset);
        if j < shape.z.len {
            let stride = fl.w_pad_rings[0];
            let p = j / stride % fl.p_pad[0];
            let t = j / stride / fl.p_pad[0];
            let start = j % stride * PM60_D;
            let mut ring = [0; PM60_D];
            if p < fl.p_cnt[0] && start < shape.width {
                for (dst, x) in ring
                    .iter_mut()
                    .zip(&z[p * shape.width + start..(p + 1) * shape.width])
                {
                    *dst = i32::from(x[t]);
                }
            }
            return ring;
        }
        let j = i.wrapping_sub(shape.aux.offset);
        if j < shape.aux.len {
            let k = TAU.next_power_of_two();
            let plane = j / k / shape.groups;
            let t = j % k;
            if t < TAU {
                let start =
                    (j / k % shape.groups * TAU + t) * shape.image_words() + plane / AUX * PM60_D;
                return core::array::from_fn(|c| self.aux[start + c][plane % AUX]);
            }
        }
        let j = i.wrapping_sub(shape.hist.offset);
        if j < shape.hist.len {
            return core::array::from_fn(|c| split(self.hist[j % HIST * PM60_D + c], B)[j / HIST]);
        }
        [0; PM60_D]
    }
}

type Pair = [Fraction; 2];

fn fold(a: Pair, b: Pair, x: E4) -> Pair {
    core::array::from_fn(|i| protocol::interpolate(a[i], b[i], x))
}
fn product([[x, a], [y, b]]: Pair, m: E4) -> E4 {
    x.mul(b).add(a.mul(y.add(m.mul(b))))
}

enum Round<'a> {
    Host(&'a (dyn Fn(usize) -> Pair + Sync)),
    Device(&'a mut dyn crate::stage1::RangeTree),
}

// For each layer prove sum eq(point,i) * (N(i) + mix * D(i)), then
// interpolate the two child claims along their low bit. The equality
// polynomial factors out of each round's quadratic before interpolation.
fn lookup_round(
    source: Round<'_>,
    point: &[E4],
    m: E4,
    claim: &mut E4,
    eq: &mut E4,
    tr: &mut Transcript,
    sink: &mut E4Sink,
) -> Result<E4, ProveError> {
    let (&first, rest) = point.split_first().ok_or(ProveError::Layout)?;
    let (lo, hi) = rest.split_at(rest.len().div_ceil(2));
    let low = eq_e4(lo);
    let high = eq_e4(hi);
    let len = low.len() * high.len();
    // A quadratic is fixed by its leading term, one endpoint and
    // the previous claim. Swap endpoints when the weight of 1 is zero.
    // The leading term is invariant under that swap.
    let swap = usize::from(first == E4::ZERO);
    let [endpoint, leading] = match source {
        Round::Device(tree) => tree.quadratic(&low, &high, m, swap != 0)?,
        Round::Host(read) => (0..len)
            .into_par_iter()
            .with_min_len(256)
            .map(|i| {
                let a = read(2 * i + swap);
                let b = read(2 * i + 1 - swap);
                let w = low[i % low.len()].mul(high[i / low.len()]);
                let diff = core::array::from_fn(|k| core::array::from_fn(|l| b[k][l].sub(a[k][l])));
                [product(a, m).mul(w), product(diff, m).mul(w)]
            })
            .reduce(|| [E4::ZERO; 2], |a, b| [a[0].add(b[0]), a[1].add(b[1])]),
    }
    .map(|x| x.mul(*eq));
    let e0 = E4::ONE.sub(first);
    let (a, b) = if swap == 1 {
        (*claim, endpoint)
    } else {
        (
            endpoint,
            claim
                .sub(e0.mul(endpoint))
                .mul(first.inv().ok_or(ProveError::Sumcheck)?),
        )
    };
    let c = b.add(b).sub(a).add(leading).add(leading);
    let slope = first.sub(e0);
    let zero = a.mul(e0);
    let one = b.mul(first);
    let two = c.mul(first.add(slope));
    let diff = c.sub(b);
    let three = c
        .add(diff)
        .add(diff.sub(b.sub(a)))
        .mul(first.add(slope).add(slope));
    if zero.add(one) != *claim {
        return Err(ProveError::Sumcheck);
    }
    for y in [zero, two, three] {
        sink.push_e4(y);
        tr.absorb_e4(&y);
    }
    let x = tr.draw_e4(b"b4/lookup-sc");
    *claim = protocol::cubic([zero, one, two, three], x);
    *eq = eq.mul(e0.add(slope.mul(x)));
    Ok(x)
}

fn lookup_node(
    data: &[i16],
    start: usize,
    counts: &[i64],
    challenge: E4,
    i: usize,
    h: usize,
) -> Fraction {
    if h == 0 {
        let j = i.wrapping_sub(start);
        let (n, v) = if j < counts.len() {
            (-counts[j], j as i64 - B / 2)
        } else {
            (1, i64::from(data[i]))
        };
        return [
            E4::from_scalar(signed60(n.into())),
            challenge.add(E4::from_scalar(signed60(v.into()))),
        ];
    }
    let a = lookup_node(data, start, counts, challenge, i, h - 1);
    let b = lookup_node(data, start, counts, challenge, i + (1 << (h - 1)), h - 1);
    if h == 1 && i.wrapping_sub(start) >= counts.len() {
        [a[1].add(b[1]), a[1].mul(b[1])]
    } else {
        protocol::join(a, b)
    }
}

pub(crate) fn lookup(
    engine: &dyn FusedTableEngine,
    shape: &Shape,
    fl: &FoldedLayout,
    get: &crate::pcs::RingReader<'_>,
    tr: &mut Transcript,
    sink: &mut E4Sink,
) -> Result<Lookup, ProveError> {
    let challenge = tr.draw_e4(b"b4/lookup-pole");
    let mut data = vec![0i16; 1 << shape.log];
    let offsets = shape.segments(fl);
    for (&seg, &offset) in shape.lookup[..3].iter().zip(&offsets) {
        data[seg.offset * PM60_D..][..seg.len * PM60_D]
            .par_chunks_mut(PM60_D)
            .enumerate()
            .for_each(|(r, dst)| {
                dst.copy_from_slice(&get(offset + r).map(|x| x as i16));
            });
    }
    let start = shape.lookup[3].offset * PM60_D;
    let counts: Vec<_> = (0..HIST)
        .flat_map(|i| {
            let lo = get(offsets[3] + i);
            let hi = get(offsets[3] + HIST + i);
            core::array::from_fn::<_, PM60_D, _>(|c| i64::from(lo[c]) + B * i64::from(hi[c]))
        })
        .collect();
    // Stream the widest layers from the digit array. Beyond the
    // frontier bind the first coordinates on demand instead of keeping
    // one pair of extension fractions per input pair.
    const FRONTIER: usize = 20;
    let squared = challenge.mul(challenge);
    let top = (shape.log - 1).min(FRONTIER);
    let read = |depth: usize, i: usize, at: &[E4]| -> Pair {
        let height = shape.log - depth - 1;
        if height == 0 && (i * 2 * at.len()).wrapping_sub(start) >= counts.len() {
            // The numerator is identically one outside the aligned
            // multiplicity table. Collapse the scalar digits directly.
            let mut sums = [[0i128; 4]; 2];
            let offset = i * 2 * at.len();
            for (x, ab) in at.iter().zip(data[offset..].chunks_exact(2)) {
                for k in 0..2 {
                    for l in 0..4 {
                        sums[k][l] += i128::from(ab[k]) * i128::from(x.0[l]);
                    }
                }
            }
            return sums.map(|s| [E4::ONE, challenge.add(E4(s.map(signed60)))]);
        }
        if height == 1 && (i * 4 * at.len()).wrapping_sub(start) >= counts.len() {
            // (r+a)(r+b) = r² + (a+b)r + ab. Fold the small signed
            // coefficients first. At most 32 products per accumulator.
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
                [
                    challenge.add(challenge).add(sum),
                    squared.add(challenge.mul(sum)).add(prod),
                ]
            });
        }
        let mut acc = [[E4::ZERO; 2]; 2];
        for (j, &w) in at.iter().enumerate() {
            let offset = (i * at.len() + j) << (height + 1);
            for (k, dst) in acc.iter_mut().enumerate() {
                let a = lookup_node(
                    &data,
                    start,
                    &counts,
                    challenge,
                    offset + (k << height),
                    height,
                );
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
    let mut device = match engine.b4_range_tree(&data, start, &counts, challenge) {
        Ok(tree) => Some(tree),
        Err(ProveError::Unsupported) => None,
        Err(e) => return Err(e),
    };
    if std::env::var_os("SPLIFF_FOLDED_TIMINGS").is_some() {
        eprintln!("folded range_device={} digits={}", device.is_some(), data.len());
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
            .map(|ab| core::array::from_fn(|i| protocol::join(ab[i][0], ab[i][1])))
            .collect();
        levels.push(next);
    }
    let mut point = Vec::new();
    let mut val = [E4::ZERO; 2];
    for depth in 0..shape.log {
        let m = if depth == 0 {
            E4::ZERO
        } else {
            tr.draw_e4(b"b4/lookup-mix")
        };
        let mut eq = E4::ONE;
        let mut claim = protocol::mix(val, m);
        let mut next = Vec::with_capacity(depth + 1);
        let mut n = 1 << depth;
        let mut current = if let Some(tree) = &mut device {
            tree.layer(depth)?;
            while n > 512 {
                let x = lookup_round(
                    Round::Device(&mut **tree),
                    &point[next.len()..],
                    m,
                    &mut claim,
                    &mut eq,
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
                let x = lookup_round(
                    Round::Host(&|i| read(depth, i, &at)),
                    &point[next.len()..],
                    m,
                    &mut claim,
                    &mut eq,
                    tr,
                    sink,
                )?;
                next.push(x);
                at = eq_e4(&next);
                n /= 2;
            }
            (0..n)
                .into_par_iter()
                .map(|i| read(depth, i, &at))
                .collect()
        };
        let mut tmp = Vec::new();
        while n > 1 {
            let x = lookup_round(
                Round::Host(&|i| current[i]),
                &point[next.len()..],
                m,
                &mut claim,
                &mut eq,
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
        if eq.mul(protocol::mix(protocol::join(left, right), m)) != claim {
            return Err(ProveError::Sumcheck);
        }
        for y in left.into_iter().chain(right) {
            sink.push_e4(y);
            tr.absorb_e4(&y);
        }
        let x = tr.draw_e4(b"b4/lookup-child");
        val = protocol::interpolate(left, right, x);
        next.insert(0, x);
        point = next;
    }
    Ok(Lookup::finish(shape, tr, point, val, challenge))
}

// Transpose negacyclic multiplication against the randomly weighted
// output. Mix ranks and primes before the convolution with u.
fn adjoint(polys: &[B4Ring], w: &Weights, u: &[E4; PM60_D]) -> [[E4; PM60_D]; CHUNKS] {
    let mut shifted = [[E4::ZERO; PM60_D]; CHUNKS];
    for (s, chunk) in shifted.iter_mut().enumerate() {
        let mut sums = [[0i128; 4]; PM60_D];
        for (k, a) in polys.iter().enumerate() {
            for (i, poly) in [&a.p1, &a.p2].into_iter().enumerate() {
                for (d, coeff) in poly.chunks_exact(PM60_D).enumerate() {
                    let r = (2 * k + i) * CHUNKS + (s + d) % CHUNKS;
                    let sign = if s + d < CHUNKS { 1 } else { -1 };
                    for (dst, &v) in sums.iter_mut().zip(coeff) {
                        let lo = sign * i128::from(v & 32767);
                        let hi = sign * i128::from(v >> 15);
                        for l in 0..4 {
                            dst[l] += lo * i128::from(w.lo[r].0[l]) + hi * i128::from(w.hi[r].0[l]);
                        }
                    }
                }
            }
        }
        *chunk = sums.map(|x| E4(x.map(signed60)));
    }
    core::array::from_fn(|k| {
        core::array::from_fn(|i| {
            let mut sum = E4::ZERO;
            for d in 0..PM60_D {
                let s = k + (d + i) / PM60_D;
                let term = shifted[s % CHUNKS][d].mul(u[(d + i) % PM60_D]);
                sum = if s < CHUNKS {
                    sum.add(term)
                } else {
                    sum.sub(term)
                };
            }
            sum
        })
    })
}

pub(crate) fn linear_ops(
    ops: &mut Vec<RingOp>,
    shape: &Shape,
    fl: &FoldedLayout,
    check: &Lookup,
    w: &Weights,
    panel: &[E4],
    alpha_bc: &[E4],
    beta: &[E4; TAU],
    u: &[E4; PM60_D],
    factor: E4,
    gamma: E4,
) {
    let b = eq_e4(&check.point[..6]).try_into().unwrap();
    let mut entries = Vec::new();
    for (start, seg, scale) in check.segments(shape, fl) {
        let v = scale.mul(factor).mul(seg.prefix_weight(&check.point[6..]));
        let local = eq_e4(&check.point[6..6 + seg.log_align]);
        entries.extend((0..seg.len).map(|i| (start + i, local[i].mul(v))));
    }
    ops.push(RingOp::Sparse { entries, b });
    let factor = factor.mul(gamma);
    let [c, z, q, _] = shape.segments(fl);
    let mut entries = Vec::with_capacity(shape.c_len + shape.aux.len);
    for r in 0..shape.rings() {
        for (d, weight) in w.c(r).into_iter().enumerate() {
            for (g, &p) in panel.iter().enumerate() {
                let scale = factor.mul(weight).mul(p);
                let start = c + ((r * C_DIGITS + d) * shape.groups + g) * fl.k;
                entries.extend(
                    alpha_bc
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (start + i, scale.mul(v))),
                );
            }
        }
        for (d, weight) in w.aux(r).into_iter().enumerate() {
            for (g, &p) in panel.iter().enumerate() {
                let scale = factor.mul(weight).mul(p);
                let start = q + ((r * AUX + d) * shape.groups + g) * TAU.next_power_of_two();
                entries.extend(
                    beta.iter()
                        .enumerate()
                        .map(|(i, &v)| (start + i, scale.mul(v))),
                );
            }
        }
    }
    ops.push(RingOp::Sparse { entries, b: *u });
    let stride = shape.stride() / B4_N;
    let key = protocol::coefficients(stride * shape.pack);
    let wr = fl.w_pad_rings[0];
    let base: Vec<_> = key
        .par_chunks_exact(B4_RANK)
        .map(|polys| adjoint(polys, w, u))
        .collect();
    for lane in 0..shape.pack {
        let mut blocks = Vec::new();
        for (j, &b) in beta.iter().enumerate() {
            for p in (lane..fl.p_cnt[0]).step_by(shape.pack) {
                blocks.push((
                    (j * fl.p_pad[0] + p) * wr,
                    factor.mul(b).mul(panel[p / shape.pack]),
                ));
            }
        }
        let cols = wr.min(stride * CHUNKS);
        ops.push(RingOp::MatrixBlocks {
            seg_off: z,
            cols,
            blocks,
            base: base[lane * stride..].as_flattened()[..cols].to_vec(),
        });
    }
}

// A 1024-column fold reuses the same sign for all columns. Transpose
// each panel by 64-bit words and accumulate whole slices of Y at once.
// The three tensor factors are public. Never branch on a witness bit.
pub(crate) fn project(
    fl: &FoldedLayout,
    words: &[u64],
    j: &spliff_verify::tensor_bin1::TensorBin1,
) -> Option<Vec<i32>> {
    use spliff_verify::tensor_bin1::R;
    if j.l3 < 6 {
        return None;
    }
    let wr = fl.w_rings[0];
    let k = fl.k;
    let masks = crate::folded::bin1_masks(j);
    let mut y = vec![0i32; R * k];
    let n3 = 1usize << (j.l3 - 6);
    let mut x = vec![0u64; wr * k];
    let update = update_row as fn(&mut [i32], &[u64], u64, u64);
    #[cfg(target_arch = "x86_64")]
    let update: fn(&mut [i32], &[u64], u64, u64) = if std::is_x86_feature_detected!("popcnt") {
        // SAFETY: POPCNT was detected once before entering the panel loop.
        |dst, src, p, n| unsafe { update_popcnt(dst, src, p, n) }
    } else {
        update
    };
    for p in 0..fl.p_cnt[0] {
        let rows = &words[p * k * wr..][..k * wr];
        x.par_chunks_mut(k).enumerate().for_each(|(w, dst)| {
            for (v, row) in dst.iter_mut().zip(rows.chunks_exact(wr)) {
                *v = row[w];
            }
        });
        let base = fl.j_base(0, p) as usize / 64;
        y.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
            for (w, col) in x.chunks_exact(k).enumerate() {
                let i = base + w;
                let mid = i / n3;
                let sign = j.s1[(r << j.l1) + (mid >> j.l2)]
                    * j.s2[(r << j.l2) + (mid & ((1 << j.l2) - 1))];
                if sign != 0 {
                    let [a, b] = masks[r * n3 + i % n3];
                    if sign == 1 {
                        update(row, col, a, b)
                    } else {
                        update(row, col, b, a)
                    }
                }
            }
        });
    }
    let mut out = vec![0; R * k];
    out.par_chunks_mut(R).enumerate().for_each(|(a, col)| {
        for (v, row) in col.iter_mut().zip(y.chunks_exact(k)) {
            *v = row[a];
        }
    });
    Some(out)
}

#[inline(always)]
fn update_row(dst: &mut [i32], src: &[u64], pos: u64, neg: u64) {
    for (y, &x) in dst.iter_mut().zip(src) {
        *y += (x & pos).count_ones() as i32 - (x & neg).count_ones() as i32;
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn update_popcnt(dst: &mut [i32], src: &[u64], pos: u64, neg: u64) {
    update_row(dst, src, pos, neg)
}

//! Standalone B4 column commitments. The two coefficient identities are
//! A0 Z - C Alpha - q0 - B t = 0 and A1 Z + t - h q0 - p q1 = 0.
//! Here B = 2^15, A = A0 + B A1, p = 1 + B h, Q = q0 + B q1.
//! Adding B times the second identity to the first cancels the carry.
//! Both identities are checked before any reduction back to a B4 prime.
use crate::{
    folded::{self, FoldedLayout},
    links::fold::{Layout, TAU},
    pcs::{e4_dot, pack_aligned, AlignedSeg, E4Cursor},
    tensor_bin1::eq_e4,
    terminal, VerifierKey,
};
use alloc::{vec, vec::Vec};
use spliff_core::{
    b4::{self, PRIMES},
    field::*,
    SpliffProof, SrelBundle, Transcript,
};

pub const DOMAIN: &[u8] = b"folded/b4/split/v1";
pub const B: i64 = 32768;
pub const C_BASE: i64 = 2048;
pub const T_BASE: i64 = 4096;
pub const Q_BASE: i64 = 512;
pub const C_DIGITS: usize = 3;
pub const AUX: usize = 6;
pub const RINGS: usize = b4::IMAGE / PM60_D;
pub const CHUNKS: usize = B4_N / PM60_D;
pub const HIST: usize = B as usize / PM60_D;
const MAX_WIDTH: usize = 32768;
const MAX_PACK: usize = 32;
const MAX_K: usize = 1024;
const LIMIT: i128 = 1 << 14;

// Bound the full residual, including the worst allowed reconstructed
// digits on both sides. C need not be canonical here. Its class modulo
// each prime is what the column commitment fixes.
pub const fn residual_bounds() -> (i128, i128) {
    let m = (MAX_PACK * MAX_WIDTH) as i128;
    let p = B4_P2 as i128;
    let b = B as i128;
    let c = C_BASE as i128;
    let t = T_BASE as i128;
    let q = Q_BASE as i128;
    let lo = m * (b - 1) + MAX_K as i128 * 127 * (1 + c + c * c) + 1 + b * (1 + t + t * t);
    let hi = m * (p / b) + (1 + t + t * t) + p / b + p * (1 + q);
    (lo * LIMIT, hi * LIMIT)
}
const _: () = {
    let (lo, hi) = residual_bounds();
    assert!(lo < (P60 / 2) as i128 && hi < (P60 / 2) as i128);
    assert!(B4_P1 as i64 % B == 1 && B4_P2 as i64 % B == 1);
};

pub fn eligible(s: &SrelBundle, n: usize) -> bool {
    s.tables.len() == 1
        && !s.has_link_protocol()
        && s.twist_memories.is_empty()
        && s.shout_roms.is_empty()
        && (1..=65536).contains(&n)
        && (2..=MAX_WIDTH).contains(&(s.tables[0].num_wires as usize))
}

pub fn layout(s: &SrelBundle, n: usize, stmt: &[u8]) -> Option<(Layout, Shape)> {
    if !eligible(s, n) {
        return None;
    }
    let mut l = folded::single_table_layout(s, vec![n], stmt)?;
    l.k = n.next_power_of_two().min(MAX_K);
    if s.tables[0]
        .constraints
        .iter()
        .any(|row| !row.folded_headroom_ok(l.k))
    {
        return None;
    }
    let rank = b4_rank_for_k(l.k);
    let rings = rank * 2 * CHUNKS;
    let width = s.tables[0].num_wires as usize;
    let panels = n.div_ceil(l.k);
    l.m = panels * width;
    let pp = panels.next_power_of_two();
    let pack = pp.min(MAX_PACK);
    let groups = pp / pack;
    let c_len = groups * l.k * rings * C_DIGITS;
    let z_len = pp * width.div_ceil(PM60_D).next_power_of_two() * TAU;
    let aux_len = groups * TAU.next_power_of_two() * rings * AUX;
    let (segs, total) = pack_aligned(&[z_len, aux_len, 2 * HIST]);
    // The committed Z tensor needs power-of-two wire and panel strides.
    // The lookup only needs aligned *intervals* of that tensor. When
    // whole-segment alignment costs a round, split the three sources into
    // descending powers of two. Both ends of each copy are then aligned.
    let lengths = [c_len, z_len, aux_len];
    let (whole, size) = pack_aligned(&[c_len, z_len, aux_len, HIST]);
    let live = c_len + z_len + aux_len + HIST;
    let split = live.next_power_of_two() < size.next_power_of_two();
    let (lookup, table) = if split {
        let mut pieces = Vec::new();
        for (src, &len) in lengths.iter().enumerate() {
            let mut start = 0;
            while start < len {
                let n = 1usize << (len - start).ilog2();
                pieces.push((src, start, n));
                start += n;
            }
        }
        let mut sizes: Vec<_> = pieces.iter().map(|x| x.2).collect();
        sizes.push(HIST);
        let (mut slots, used) = pack_aligned(&sizes);
        debug_assert_eq!(used, live);
        let table = slots.pop()?;
        (
            pieces
                .into_iter()
                .zip(slots)
                .map(|((src, start, _), seg)| (src, start, seg))
                .collect(),
            table,
        )
    } else {
        ((0..3).map(|i| (i, 0, whole[i])).collect(), whole[3])
    };
    Some((
        l,
        Shape {
            rank,
            pack,
            groups,
            width,
            c_len,
            z: segs[0],
            aux: segs[1],
            hist: segs[2],
            total,
            lookup,
            table,
            log: (live.next_power_of_two() * PM60_D).ilog2() as usize,
        },
    ))
}

#[derive(Clone, Debug)]
pub struct Shape {
    pub rank: usize,
    pub pack: usize,
    pub groups: usize,
    pub width: usize,
    pub c_len: usize,
    pub z: AlignedSeg,
    pub aux: AlignedSeg,
    pub hist: AlignedSeg,
    pub total: usize,
    // (source index, offset within source, destination in lookup)
    lookup: Vec<(usize, usize, AlignedSeg)>,
    pub table: AlignedSeg,
    pub log: usize,
}
impl Shape {
    /// All arities use the complete backend image.
    pub const fn rank(&self) -> usize {
        self.rank
    }
    pub const fn image_words(&self) -> usize {
        b4::image_words(self.rank)
    }
    pub const fn rings(&self) -> usize {
        self.rank * 2 * CHUNKS
    }
    pub fn stride(&self) -> usize {
        self.width.div_ceil(B4_N) * B4_N
    }
    pub fn lookup_pole(&self, tr: &mut Transcript) -> E4 {
        tr.draw_e4(if self.lookup.len() == 3 {
            b"b4/lookup-pole"
        } else {
            b"b4/lookup-pole/split"
        })
    }
    pub fn copies(&self, fl: &FoldedLayout) -> impl Iterator<Item = (usize, AlignedSeg)> + '_ {
        let offsets = self.segments(fl);
        self.lookup
            .iter()
            .map(move |&(src, start, seg)| (offsets[src] + start, seg))
    }
    pub fn segments(&self, fl: &FoldedLayout) -> [usize; 4] {
        let z = fl.w0_z_levels[0].0.offset;
        [
            fl.w0_c_levels[0].0.offset,
            z + self.z.offset,
            z + self.aux.offset,
            z + self.hist.offset,
        ]
    }
}

pub(crate) fn verify(
    vk: &VerifierKey,
    statement: &[u8],
    p: &SpliffProof,
    summary: Option<&mut terminal::OpeningSummary>,
) -> Option<()> {
    let [table] = p.tables.as_slice() else {
        return None;
    };
    let (l, shape) = layout(
        &vk.srel,
        usize::try_from(table.active_rows).ok()?,
        statement,
    )?;
    folded::verify_schedule::<false>(vk, statement, p, summary, l, false, Some(shape))
}

// The four 64-coefficient pieces of each polynomial need independent
// weights. The low and high identities share no equation multiplier.
pub struct Weights {
    pub lo: Vec<E4>,
    pub hi: Vec<E4>,
}
impl Weights {
    pub fn draw(tr: &mut Transcript, rings: usize) -> Self {
        Self {
            lo: (0..rings).map(|_| tr.draw_e4(b"b4/lo")).collect(),
            hi: (0..rings).map(|_| tr.draw_e4(b"b4/hi")).collect(),
        }
    }
    pub fn c(&self, r: usize) -> [E4; C_DIGITS] {
        [1, C_BASE, C_BASE * C_BASE].map(|k| E4::ZERO.sub(self.lo[r].scale(k as u64)))
    }
    pub fn aux(&self, r: usize) -> [E4; AUX] {
        let p = PRIMES[r / CHUNKS % 2] as u64;
        let lo = self.lo[r];
        let hi = self.hi[r];
        let q0 = E4::ZERO.sub(lo.add(hi.scale(p / B as u64)));
        let q1 = E4::ZERO.sub(hi.scale(p));
        let t = hi.sub(lo.scale(B as u64));
        [
            q0,
            q1,
            q1.scale(Q_BASE as u64),
            t,
            t.scale(T_BASE as u64),
            t.scale((T_BASE * T_BASE) as u64),
        ]
    }
}

/// Public coefficient key shared across groups. Keep the prefix for a
/// prepared verifier. A different panel count can use a shorter prefix.
pub fn coefficients(rings: usize) -> Vec<B4Ring> {
    let mut key = b4::key(rings);
    for k in &mut key {
        b4::transform(k, true);
    }
    key
}

fn key_eval(
    key: &[B4Ring],
    weights: &Weights,
    u: &[E4; PM60_D],
    x: &[E4; PM60_D],
    row_point: &[E4],
    lane: &[E4],
    shape: &Shape,
) -> E4 {
    // A displacement d and input index i contribute to (d+i)%64.
    // Carrying into the next chunk also changes the sign at X^256.
    let mut kernel = [[E4::ZERO; PM60_D]; 2];
    for d in 0..PM60_D {
        for i in 0..PM60_D {
            let v = &mut kernel[(d + i) / PM60_D][d];
            *v = v.add(x[i].mul(u[(d + i) % PM60_D]));
        }
    }
    // Each row weight factors into a 64-coefficient chunk weight and a
    // polynomial weight. Fold the chunk and carry sums into the public
    // weights once. Short polynomials have only one or two live chunks.
    let (chunk_bits, poly_bits) = row_point.split_at(row_point.len().min(CHUNKS.ilog2() as usize));
    let chunks = eq_e4(chunk_bits);
    let rows = eq_e4(poly_bits);
    const _: () = assert!(4 * B4_RANK * B4_N <= 1 << 16);
    let mut factors = Vec::with_capacity(shape.rank * 2 * B4_N);
    for base in (0..shape.rings()).step_by(CHUNKS) {
        for chunk in 0..CHUNKS {
            let coefficients = [&weights.lo, &weights.hi].map(|plane| {
                [0, 1].map(|carry| {
                    let mut sum = E4::ZERO;
                    for (i, &weight) in chunks.iter().enumerate() {
                        let idx = i + chunk + carry;
                        let term = weight.mul(plane[base + idx % CHUNKS]);
                        sum = if idx < CHUNKS {
                            sum.add(term)
                        } else {
                            sum.sub(term)
                        };
                    }
                    sum
                })
            });
            for d in 0..PM60_D {
                factors
                    .push(coefficients.map(|[a, b]| a.mul(kernel[0][d]).add(b.mul(kernel[1][d]))));
            }
        }
    }
    let stride = shape.stride() / B4_N;
    let mut sum = E4::ZERO;
    for (j, &panel) in lane.iter().enumerate() {
        let start = j * stride * B4_RANK;
        for (polys, &row) in key[start..].chunks_exact(B4_RANK).take(stride).zip(&rows) {
            // Each prime contributes two digits below 2^16. Even the low
            // half sums at most 4 * B4_RANK * B4_N products below 2^48.
            let mut lo = [0u64; 4];
            let mut hi = [0u64; 4];
            let mut blocks = factors.chunks_exact(B4_N);
            for poly in &polys[..shape.rank] {
                for plane in [&poly.p1, &poly.p2] {
                    for (&v, pair) in plane.iter().zip(blocks.next().unwrap()) {
                        for (digit, e) in [v & 32767, v >> 15].into_iter().zip(pair) {
                            for limb in 0..4 {
                                let w = e.0[limb];
                                lo[limb] += u64::from(w as u32) * u64::from(digit);
                                hi[limb] += (w >> 32) * u64::from(digit);
                            }
                        }
                    }
                }
            }
            let dot = E4(core::array::from_fn(|i| {
                red128_p60(u128::from(lo[i]) + (u128::from(hi[i]) << 32))
            }));
            sum = sum.add(panel.mul(row).mul(dot));
        }
    }
    sum
}

impl Weights {
    pub(crate) fn eval(
        &self,
        vk: &VerifierKey,
        shape: &Shape,
        fl: &FoldedLayout,
        eq_cp: &[E4],
        alpha_bc: &[E4],
        beta: &[E4; TAU],
        u: &[E4; PM60_D],
        x: &[E4; PM60_D],
        r_c: &[E4],
        r_z: &[E4],
        pc: E4,
        pz: E4,
    ) -> E4 {
        let c_stride = fl.k * shape.groups;
        let c_log = c_stride.ilog2() as usize;
        let a = e4_dot(alpha_bc, &eq_e4(&r_c[..fl.log_k]));
        let group = e4_dot(eq_cp, &eq_e4(&r_c[fl.log_k..c_log]));
        let planes = eq_e4(&r_c[c_log..]);
        let c = (0..shape.rings()).fold(E4::ZERO, |v, r| {
            v.add(e4_dot(&self.c(r), &planes[r * C_DIGITS..][..C_DIGITS]))
        });
        let mut sum = pc.mul(c).mul(a).mul(group);

        let q = &r_z[..shape.aux.log_align];
        let lt = TAU.next_power_of_two().ilog2() as usize;
        let log = lt + shape.groups.ilog2() as usize;
        let tau = e4_dot(beta, &eq_e4(&q[..lt])[..TAU]);
        let q_groups = e4_dot(eq_cp, &eq_e4(&q[lt..log]));
        let planes = eq_e4(&q[log..]);
        let aux = (0..shape.rings()).fold(E4::ZERO, |v, r| {
            v.add(e4_dot(&self.aux(r), &planes[r * AUX..][..AUX]))
        });
        sum = sum.add(
            pz.mul(shape.aux.prefix_weight(r_z))
                .mul(aux)
                .mul(tau)
                .mul(q_groups),
        );
        sum = sum.mul(e4_dot(u, x));

        let wr = fl.w_pad_rings[0].ilog2() as usize;
        let z = &r_z[..shape.z.log_align];
        let panels = eq_e4(&z[wr..wr + fl.p_bits]);
        let tau = e4_dot(beta, &eq_e4(&z[wr + fl.p_bits..])[..TAU]);
        let mut lane = vec![E4::ZERO; shape.pack];
        for p in 0..fl.p_cnt[0] {
            lane[p % shape.pack] = lane[p % shape.pack].add(panels[p].mul(eq_cp[p / shape.pack]));
        }
        let rings = shape.pack * shape.stride() / B4_N;
        let need = rings * B4_RANK;
        #[cfg(feature = "std")]
        let az = {
            let guard = {
                let r = vk.b4_coefficients.read().unwrap_or_else(|e| e.into_inner());
                if r.len() >= need {
                    r
                } else {
                    drop(r);
                    let grown = coefficients(rings);
                    {
                        let mut w = vk
                            .b4_coefficients
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        if w.len() < need {
                            *w = grown;
                        }
                    }
                    vk.b4_coefficients.read().unwrap_or_else(|e| e.into_inner())
                }
            };
            key_eval(&guard, self, u, x, &z[..wr], &lane, shape)
        };
        #[cfg(not(feature = "std"))]
        let az = {
            if vk.b4_coefficients.borrow().len() < need {
                *vk.b4_coefficients.borrow_mut() = coefficients(rings);
            }
            let guard = vk.b4_coefficients.borrow();
            key_eval(&guard, self, u, x, &z[..wr], &lane, shape)
        };
        sum.add(pz.mul(shape.z.prefix_weight(r_z)).mul(tau).mul(az))
    }
}

// Logarithmic derivative lookup. A committed multiplicity for each of the
// 32768 possible signed digits enters the same rational sum with a minus
// sign. A digit outside this interval would contribute an uncancelled pole.
// The number of entries is strictly smaller than the characteristic.
pub type Fraction = [E4; 2];
pub fn join(a: Fraction, b: Fraction) -> Fraction {
    [a[0].mul(b[1]).add(a[1].mul(b[0])), a[1].mul(b[1])]
}
pub fn mix(a: Fraction, m: E4) -> E4 {
    a[0].add(m.mul(a[1]))
}
pub fn interpolate(a: Fraction, b: Fraction, x: E4) -> Fraction {
    core::array::from_fn(|i| a[i].add(x.mul(b[i].sub(a[i]))))
}
pub fn cubic([a, b, c, d]: [E4; 4], x: E4) -> E4 {
    let v = b.sub(a);
    let w = c.sub(b).sub(v);
    let t = d.sub(c).sub(c.sub(b)).sub(w);
    let x1 = x.sub(E4::ONE);
    let x2 = x1.sub(E4::ONE);
    // P60 = 1 mod 6
    let third = t.scale((2 * P60 + 1) / 3);
    a.add(x.mul(v.add(x1.mul(w.add(x2.mul(third)).scale((P60 + 1) / 2)))))
}

pub struct Lookup {
    pub point: Vec<E4>,
    pub scale: E4,
    pub target: E4,
}
pub fn eq_dot(a: &[E4], b: &[E4], len: usize) -> E4 {
    let mut prod = E4::ONE;
    let mut prefix = E4::ZERO;
    for (i, (&u, &v)) in a.iter().zip(b).enumerate() {
        let left = E4::ONE.sub(u).mul(E4::ONE.sub(v));
        let right = u.mul(v);
        prefix = if len >> i & 1 == 0 {
            prefix.mul(left)
        } else {
            prod.mul(left).add(prefix.mul(right))
        };
        prod = prod.mul(left.add(right));
    }
    if len == 1 << a.len() {
        prod
    } else {
        prefix
    }
}
impl Lookup {
    pub fn finish(
        shape: &Shape,
        tr: &mut Transcript,
        point: Vec<E4>,
        v: Fraction,
        challenge: E4,
    ) -> Self {
        let scale = tr.draw_e4(b"b4/lookup-mix");
        let table = shape.table;
        let mask = table.prefix_weight(&point[6..]);
        let index = point[..15]
            .iter()
            .enumerate()
            .fold(E4::ZERO, |x, (i, &b)| x.add(b.scale(1 << i)));
        let fixed = index
            .sub(E4::from_scalar(B as u64 / 2))
            .mul(mask)
            .add(challenge);
        let target = v[0].sub(E4::ONE.sub(mask)).add(scale.mul(v[1].sub(fixed)));
        Self {
            point,
            scale,
            target,
        }
    }
    pub fn segments<'a>(
        &self,
        shape: &'a Shape,
        fl: &FoldedLayout,
    ) -> impl Iterator<Item = (usize, AlignedSeg, E4)> + 'a {
        let h = shape.segments(fl)[3];
        let scale = self.scale;
        shape
            .copies(fl)
            .map(move |(src, seg)| (src, seg, scale))
            .chain([
                (h, shape.table, E4::ZERO.sub(E4::ONE)),
                (h + HIST, shape.table, E4::from_scalar(P60 - B as u64)),
            ])
    }
    pub fn eval(&self, shape: &Shape, fl: &FoldedLayout, r: &[E4]) -> E4 {
        self.segments(shape, fl)
            .fold(E4::ZERO, |sum, (offset, seg, w)| {
                let bits = 6 + seg.log_align;
                let to = AlignedSeg { offset, ..seg };
                let h = seg
                    .prefix_weight(&self.point[6..])
                    .mul(to.prefix_weight(&r[6..]));
                sum.add(
                    w.mul(h)
                        .mul(eq_dot(&self.point[..bits], &r[..bits], seg.len * PM60_D)),
                )
            })
    }
    pub(crate) fn verify(
        shape: &Shape,
        tr: &mut Transcript,
        cursor: &mut E4Cursor<'_>,
    ) -> Option<Self> {
        let challenge = shape.lookup_pole(tr);
        let mut point = Vec::new();
        let mut v = [E4::ZERO; 2];
        for depth in 0..shape.log {
            let m = if depth == 0 {
                E4::ZERO
            } else {
                tr.draw_e4(b"b4/lookup-mix")
            };
            let mut claim = mix(v, m);
            let mut next = Vec::with_capacity(depth + 1);
            for _ in 0..depth {
                let a = cursor.next_e4()?;
                let c = cursor.next_e4()?;
                let d = cursor.next_e4()?;
                for y in [a, c, d] {
                    tr.absorb_e4(&y);
                }
                let x = tr.draw_e4(b"b4/lookup-sc");
                claim = cubic([a, claim.sub(a), c, d], x);
                next.push(x);
            }
            let left = [cursor.next_e4()?, cursor.next_e4()?];
            let right = [cursor.next_e4()?, cursor.next_e4()?];
            if eq_dot(&point, &next, 1 << depth).mul(mix(join(left, right), m)) != claim {
                return None;
            }
            for y in left.into_iter().chain(right) {
                tr.absorb_e4(&y);
            }
            let x = tr.draw_e4(b"b4/lookup-child");
            v = interpolate(left, right, x);
            next.insert(0, x);
            point = next;
        }
        Some(Self::finish(shape, tr, point, v, challenge))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b4_folded_no_wrap() {
        let (lo, hi) = residual_bounds();
        assert!(lo.max(hi) < i128::from(P60 / 2));
        for i in 0..4 {
            let grid = [2, 9, 28, 81].map(E4::from_scalar);
            assert_eq!(cubic(grid, E4::from_scalar(i)), grid[i as usize]);
        }
    }

    fn rank_relation() -> SrelBundle {
        SrelBundle {
            name: alloc::string::String::from("rank_check"),
            tables: vec![spliff_core::TableSpec {
                name: alloc::string::String::from("t"),
                num_wires: 256,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: vec![],
                constraints: vec![],
                forward_schedule: vec![],
            }],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        }
    }

    #[test]
    fn key_eval_matches_individual_signed_shifts() {
        let mut tr = Transcript::cascade();
        let lane = [tr.draw_e4(b"panel"), tr.draw_e4(b"panel")];
        let mut s = rank_relation();
        for width in [64, 128, 256, 513] {
            s.tables[0].num_wires = width;
            let (_, shape) = layout(&s, 1025, &[]).unwrap();
            let stride = shape.stride() / B4_N;
            let key = coefficients(shape.pack * stride);
            let weights = Weights::draw(&mut tr, shape.rings());
            let bits = (width as usize)
                .div_ceil(PM60_D)
                .next_power_of_two()
                .ilog2();
            let point: Vec<_> = (0..bits).map(|_| tr.draw_e4(b"row")).collect();
            for shift in [0, 63] {
                let mut x = [E4::ZERO; PM60_D];
                let mut u = [E4::ZERO; PM60_D];
                x[shift] = E4::ONE;
                u[1] = E4::ONE;
                let mut expected = E4::ZERO;
                for (p, panel) in lane.iter().enumerate() {
                    for (r, row) in eq_e4(&point).into_iter().take(stride * CHUNKS).enumerate() {
                        let start = (p * stride + r / CHUNKS) * B4_RANK;
                        for (k, poly) in key[start..start + shape.rank].iter().enumerate() {
                            for (prime, plane) in [&poly.p1, &poly.p2].into_iter().enumerate() {
                                for (i, &v) in plane.iter().enumerate() {
                                    let degree = i + r % CHUNKS * PM60_D + shift;
                                    if degree % PM60_D != 1 {
                                        continue;
                                    }
                                    let slot = (2 * k + prime) * CHUNKS + degree % B4_N / PM60_D;
                                    let term = weights.lo[slot]
                                        .scale(u64::from(v & 32767))
                                        .add(weights.hi[slot].scale(u64::from(v >> 15)))
                                        .mul(row)
                                        .mul(*panel);
                                    expected = if degree < B4_N {
                                        expected.add(term)
                                    } else {
                                        expected.sub(term)
                                    };
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    key_eval(&key, &weights, &u, &x, &point, &lane, &shape),
                    expected
                );
            }
        }
    }

    #[test]
    fn full_b4_image_at_every_arity() {
        let s = rank_relation();
        let mut large = s.clone();
        large.tables[0].num_wires = 20562;
        let (l, shape) = layout(&large, 65536, &[]).unwrap();
        let fl = FoldedLayout::for_schedule(&large, &l, Some(&shape)).unwrap();
        assert_eq!(shape.log, 26);
        let mut used = vec![false; 1 << (shape.log - 6)];
        let mut next = shape.segments(&fl);
        let starts = next;
        for (&(src, _, _), (from, seg)) in shape.lookup.iter().zip(shape.copies(&fl)) {
            assert_eq!(next[src], from);
            assert_eq!(from % seg.align, 0);
            next[src] += seg.len;
            for live in &mut used[seg.offset..][..seg.len] {
                assert!(!core::mem::replace(live, true));
            }
        }
        for (i, len) in [shape.c_len, shape.z.len, shape.aux.len]
            .into_iter()
            .enumerate()
        {
            assert_eq!(next[i] - starts[i], len);
        }
        assert!(used[shape.table.offset..][..HIST].iter().all(|&x| !x));
        for n in [32, 64, 128, 256, 512, 1024] {
            let (l, shape) = layout(&s, n, &[]).unwrap();
            assert_eq!(l.k, n);
            assert_eq!(shape.rank(), 6);
            assert_eq!(shape.rings(), 48);
            assert_eq!(shape.image_words(), 3072);
            assert_eq!(shape.c_len, n * RINGS * C_DIGITS);
        }
    }
}

//! Standalone B4 column commitments. The two coefficient identities are
//! A0 Z - C Alpha - q0 - B t = 0 and A1 Z + t - h q0 - p q1 = 0.
//! Here B = 2^15, A = A0 + B A1, p = 1 + B h, Q = q0 + B q1.
//! Adding B times the second identity to the first cancels the carry.
//! Both identities are checked before any reduction back to a B4 prime.
use crate::{
    folded::{self, FoldedLayout},
    links::fold::{Layout, TAU},
    pcs::{e4_dot, pack_aligned, AlignedSeg},
    tensor_bin1::eq_e4,
    terminal, VerifierKey,
};
use alloc::{vec, vec::Vec};
use spliff_core::{
    b4::{self, PRIMES},
    field::*,
    SpliffProof, SrelBundle, Transcript,
};

pub const DOMAIN: &[u8] = b"folded/b4/hiding/v4";
pub const B: i64 = 32768;
pub const C_BASE: i64 = 2048;
pub const T_BASE: i64 = 4096;
pub const Q_BASE: i64 = 512;
pub const C_DIGITS: usize = 3;
pub const AUX: usize = 6;
pub const RINGS: usize = b4::IMAGE / PM60_D;
pub const CHUNKS: usize = B4_N / PM60_D;
pub const MAX_WIDTH: usize = 131_072;
const MAX_PACK: usize = 32;
const MAX_STACK: usize = 1 << 20;
const MAX_K: usize = 1024;
const LIMIT: i128 = 1 << 14;

/// Honest B4 folds must fit the single response digit on either side of zero.
pub fn response_fits(z: i16) -> bool {
    z.unsigned_abs() < LIMIT as u16
}

// Bound the full residual, including the worst allowed reconstructed
// digits on both sides. C need not be canonical here. Its class modulo
// each prime is what the column commitment fixes.
pub const fn residual_bounds() -> (i128, i128) {
    let m = MAX_STACK as i128;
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

/// A panel occupies whole B4 polynomials, including the last partial one.
/// The layout and device paths must agree on the same power-of-two pack.
pub fn panel_pack(wire_rings: usize, panels: usize) -> Option<usize> {
    if !(1..=MAX_WIDTH / PM60_D).contains(&wire_rings) || !(1..=64).contains(&panels) {
        return None;
    }
    let stride = wire_rings.div_ceil(CHUNKS) * B4_N;
    let capacity = 1 << (MAX_STACK / stride).ilog2();
    Some(panels.next_power_of_two().min(MAX_PACK).min(capacity))
}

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
    let pack = panel_pack(width.div_ceil(PM60_D), panels)?;
    let groups = pp / pack;
    let c_len = groups * l.k * rings * C_DIGITS;
    let z_len = pp * width.div_ceil(PM60_D).next_power_of_two() * TAU;
    let aux_len = groups * TAU.next_power_of_two() * rings * AUX;
    let (segs, total) = pack_aligned(&[z_len, aux_len]);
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
            total,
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
    pub total: usize,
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
    pub fn segments(&self, fl: &FoldedLayout) -> [usize; 3] {
        let z = fl.w0_z_levels[0].0.offset;
        [
            fl.w0_c_levels[0].0.offset,
            z + self.z.offset,
            z + self.aux.offset,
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
    let rows = vec![usize::try_from(table.active_rows).ok()?];
    folded::verify_schedule::<false>(vk, statement, p, summary, rows, false, true)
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
    inverse(&mut key);
    key
}

fn inverse(key: &mut [B4Ring]) {
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if key.len() >= 128 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        key.par_iter_mut()
            .with_min_len(16)
            .for_each(|k| b4::transform(k, true));
        return;
    }
    for k in key {
        b4::transform(k, true);
    }
}

// Each column has two prime planes and two digits per coefficient.
// Interleave four columns so a single load of a challenge factor feeds
// four independent dots. The split key has the original key's byte size.
const DIGITS: usize = 4 * B4_RANK * B4_N;
pub(crate) type SplitKey = Vec<[u16; 4]>;
type Factor = [[u32; 4]; 2];

fn split_key(rings: usize) -> SplitKey {
    let mut out = vec![[0; 4]; rings.div_ceil(4) * DIGITS];
    // Consume the same rejection stream as coefficients(), with bounded
    // scratch even when the verifier retains the full prefix on Wasm.
    for (dst, mut tile) in out
        .chunks_mut(32 * DIGITS)
        .zip(b4::key_tiles(rings.next_multiple_of(4), 128))
    {
        inverse(&mut tile);
        for (block, polys) in dst.chunks_exact_mut(DIGITS).zip(tile.chunks(4 * B4_RANK)) {
            for (i, col) in polys.chunks_exact(B4_RANK).enumerate() {
                let planes = col.iter().flat_map(|p| [&p.p1, &p.p2]);
                for (pair, &v) in block.chunks_exact_mut(2).zip(planes.flatten()) {
                    pair[0][i] = (v & 32767) as u16;
                    pair[1][i] = (v >> 15) as u16;
                }
            }
        }
    }
    out
}

// At most DIGITS products of a 16-bit key digit and a 32-bit half
// per lane. Combine the halves and reduce only after the entire dot.
const _: () = assert!(DIGITS <= 1 << 16);
fn combine([lo, hi]: [[u64; 4]; 2]) -> E4 {
    E4(core::array::from_fn(|i| {
        red128_p60(u128::from(lo[i]) + (u128::from(hi[i]) << 32))
    }))
}

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn contract_scalar(key: &[[u16; 4]], factors: &[Factor]) -> [E4; 4] {
    let mut sums = [[[0u64; 4]; 2]; 4];
    for (digits, factor) in key.iter().zip(factors) {
        for (sum, &d) in sums.iter_mut().zip(digits) {
            for (half, part) in sum.iter_mut().zip(factor) {
                for (dst, &v) in half.iter_mut().zip(part) {
                    *dst += u64::from(d) * u64::from(v);
                }
            }
        }
    }
    sums.map(combine)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn contract(key: &[[u16; 4]], factors: &[Factor]) -> [E4; 4] {
    use core::arch::aarch64::*;
    // SAFETY: NEON is enabled, each load spans one complete array and
    // each pair of accumulators has the layout of four u64 lanes.
    unsafe {
        let mut sums = [[[vdupq_n_u64(0); 2]; 2]; 4];
        for (digits, factor) in key.iter().zip(factors) {
            let d = vmovl_u16(vld1_u16(digits.as_ptr()));
            for j in 0..2 {
                let w = vld1q_u32(factor[j].as_ptr());
                macro_rules! mac {
                    ($i:literal) => {{
                        let [a, b] = &mut sums[$i][j];
                        *a = vmlal_laneq_u32::<$i>(*a, vget_low_u32(w), d);
                        *b = vmlal_high_laneq_u32::<$i>(*b, w, d);
                    }};
                }
                mac!(0);
                mac!(1);
                mac!(2);
                mac!(3);
            }
        }
        sums.map(|s| combine(core::mem::transmute(s)))
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn contract(key: &[[u16; 4]], factors: &[Factor]) -> [E4; 4] {
    use core::arch::wasm32::*;
    let mut sums = [[[i64x2_splat(0); 2]; 2]; 4];
    for (digits, factor) in key.iter().zip(factors) {
        for j in 0..2 {
            // SAFETY: a half contains exactly 16 bytes.
            let w = unsafe { v128_load(factor[j].as_ptr().cast()) };
            for (sum, &digit) in sums.iter_mut().zip(digits) {
                let d = u32x4_splat(u32::from(digit));
                let [a, b] = &mut sum[j];
                *a = i64x2_add(*a, i64x2_extmul_low_u32x4(w, d));
                *b = i64x2_add(*b, i64x2_extmul_high_u32x4(w, d));
            }
        }
    }
    // SAFETY: each vector contains two initialized u64 lanes.
    sums.map(|s| combine(unsafe { core::mem::transmute(s) }))
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
fn contract(key: &[[u16; 4]], factors: &[Factor]) -> [E4; 4] {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime dispatch includes OS support for YMM registers.
        return unsafe { contract_avx2(key, factors) };
    }
    contract_scalar(key, factors)
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn contract_avx2(key: &[[u16; 4]], factors: &[Factor]) -> [E4; 4] {
    use core::arch::x86_64::*;
    let mut sums = [[_mm256_setzero_si256(); 2]; 4];
    for (digits, factor) in key.iter().zip(factors) {
        for j in 0..2 {
            // SAFETY: a half contains exactly 16 bytes.
            let w = _mm256_cvtepu32_epi64(unsafe { _mm_loadu_si128(factor[j].as_ptr().cast()) });
            for (sum, &digit) in sums.iter_mut().zip(digits) {
                let d = _mm256_set1_epi32(i32::from(digit));
                sum[j] = _mm256_add_epi64(sum[j], _mm256_mul_epu32(w, d));
            }
        }
    }
    // SAFETY: each vector contains four initialized u64 lanes.
    sums.map(|s| combine(unsafe { core::mem::transmute(s) }))
}

fn key_eval(
    key: &[[u16; 4]],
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
        let split = PM60_D - d;
        kernel[0][d] = e4_dot(&x[..split], &u[d..]);
        kernel[1][d] = e4_dot(&x[split..], &u[..d]);
    }
    // Each row weight factors into a 64-coefficient chunk weight and a
    // polynomial weight. Fold the chunk and carry sums into the public
    // weights once. Short polynomials have only one or two live chunks.
    let (chunk_bits, poly_bits) = row_point.split_at(row_point.len().min(CHUNKS.ilog2() as usize));
    let chunks = eq_e4(chunk_bits);
    let rows = eq_e4(poly_bits);
    let mut factors = Vec::with_capacity(DIGITS);
    for base in (0..shape.rings()).step_by(CHUNKS) {
        // The carry for each chunk is the next chunk's weight. The final
        // carry wraps to the negative of the first weight at X^256.
        let weights: [[E4; 2]; CHUNKS] = core::array::from_fn(|chunk| {
            [&weights.lo, &weights.hi].map(|plane| {
                let mut sum = E4::ZERO;
                for (i, &weight) in chunks.iter().enumerate() {
                    let idx = i + chunk;
                    let term = weight.mul(plane[base + idx % CHUNKS]);
                    sum = if idx < CHUNKS { sum.add(term) } else { sum.sub(term) };
                }
                sum
            })
        });
        for chunk in 0..CHUNKS {
            let next = if chunk + 1 == CHUNKS {
                weights[0].map(|v| E4::ZERO.sub(v))
            } else {
                weights[chunk + 1]
            };
            for d in 0..PM60_D {
                for i in 0..2 {
                    let a = weights[chunk][i].mul(kernel[0][d]);
                    let v = a.add(next[i].mul(kernel[1][d]));
                    factors.push([v.0.map(|x| x as u32), v.0.map(|x| (x >> 32) as u32)]);
                }
            }
        }
    }
    let stride = shape.stride() / B4_N;
    let count = lane.len() * stride;
    let key = &key[..count.div_ceil(4) * DIGITS];
    let evaluate = |(block, digits): (usize, &[[u16; 4]])| {
        let dots = contract(digits, &factors);
        let mut sum = E4::ZERO;
        for (i, dot) in dots.into_iter().take(count - 4 * block).enumerate() {
            let index = 4 * block + i;
            sum = sum.add(lane[index / stride].mul(rows[index % stride]).mul(dot));
        }
        sum
    };
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if count >= 16 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        return key
            .par_chunks_exact(DIGITS)
            .enumerate()
            .map(evaluate)
            .reduce(|| E4::ZERO, E4::add);
    }
    key.chunks_exact(DIGITS)
        .enumerate()
        .map(evaluate)
        .fold(E4::ZERO, E4::add)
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
        let need = rings.div_ceil(4) * DIGITS;
        #[cfg(feature = "std")]
        let az = {
            // Drop the lock before entering Rayon. A worker can also
            // serve another verification that needs a wider key.
            let mut key = vk
                .b4_coefficients
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if key.len() < need {
                let grown = split_key(rings);
                let mut cache = vk
                    .b4_coefficients
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if cache.len() < need {
                    *cache = std::sync::Arc::new(grown);
                }
                key = cache.clone();
            }
            key_eval(&key, self, u, x, &z[..wr], &lane, shape)
        };
        #[cfg(not(feature = "std"))]
        let az = {
            if vk.b4_coefficients.borrow().len() < need {
                *vk.b4_coefficients.borrow_mut() = split_key(rings);
            }
            let guard = vk.b4_coefficients.borrow();
            key_eval(&guard, self, u, x, &z[..wr], &lane, shape)
        };
        sum.add(pz.mul(shape.z.prefix_weight(r_z)).mul(tau).mul(az))
    }
}

pub use crate::range::eq_prefix as eq_dot;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b4_folded_no_wrap() {
        let (lo, hi) = residual_bounds();
        assert!(lo.max(hi) < i128::from(P60 / 2));
    }

    #[test]
    fn padded_stacks_preserve_the_residual_bound() {
        let mut s = rank_relation();
        for (width, pack) in [
            (32_768, 32),
            (32_769, 16),
            (65_536, 16),
            (65_537, 8),
            (102_724, 8),
            (131_072, 8),
        ] {
            s.tables[0].num_wires = width;
            for panels in [1, 3, 9, 32, 63, 64] {
                let (_, shape) = layout(&s, panels * MAX_K, &[]).unwrap();
                assert_eq!(shape.pack, pack.min(panels.next_power_of_two()));
                assert_eq!(shape.groups * shape.pack, panels.next_power_of_two());
                assert!(shape.pack * shape.stride() <= 1 << 20);
            }
        }
        s.tables[0].num_wires = MAX_WIDTH as u32 + 1;
        assert!(layout(&s, 65536, &[]).is_none());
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
                    key_eval(
                        &split_key(shape.pack * stride),
                        &weights,
                        &u,
                        &x,
                        &point,
                        &lane,
                        &shape
                    ),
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
        let [c, z, q] = shape.segments(&fl);
        assert!(c + shape.c_len <= fl.w0_total);
        assert!(z + shape.z.len <= q || q + shape.aux.len <= z);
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

#[test]
fn bridge_limb_contraction_matches_scalar() {
    let mut tr = Transcript::cascade();
    let factors: Vec<_> = (0..DIGITS)
        .map(|_| {
            let v = tr.draw_e4(b"weight").0;
            [v.map(|x| x as u32), v.map(|x| (x >> 32) as u32)]
        })
        .collect();
    let key = split_key(3);
    assert_eq!(contract(&key, &factors), contract_scalar(&key, &factors));
    // The cache can grow within its last block, or serve a shorter prefix.
    assert_eq!(key, split_key(4));
    assert_eq!(key, split_key(5)[..DIGITS]);
}

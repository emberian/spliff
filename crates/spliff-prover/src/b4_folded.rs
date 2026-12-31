//! Engine-backed B4 columns, stacked independently per table. All challenge
//! generation and the terminal opening are shared with the PM60 fold.
use crate::{folded::RingOp, FusedTableEngine, ProveError, TableInputStream};
use rayon::prelude::*;
use spliff_core::{
    b4::{self, PRIMES},
    field::*,
    PrivacyMode, TerminalProfile,
};
use spliff_verify::{
    b4_folded::{
        self as protocol, Shape, Weights, AUX, B, CHUNKS, C_BASE, C_DIGITS, Q_BASE, T_BASE,
    },
    folded::FoldedLayout,
    links::fold::{Row, TAU},
    VerifierKey,
};
use zeroize::Zeroizing;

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
        None,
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
    data: Zeroizing<Vec<u32>>,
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
        let group = shape.pack.checked_mul(stride).ok_or(ProveError::Layout)?;
        let image_words = shape.image_words();
        let columns = fl
            .c_panels(shape.table)
            .checked_mul(fl.k)
            .ok_or(ProveError::Layout)?;
        let len = columns.checked_mul(image_words).ok_or(ProveError::Layout)?;
        let wr = fl.w_rings[shape.table];
        if group == 0
            || len == 0
            || wr > stride / 64
            || fl.p_cnt[shape.table]
                .checked_mul(fl.k)
                .and_then(|n| n.checked_mul(wr))
                != Some(words.len())
        {
            return Err(ProveError::Layout);
        }
        // The native stack kernels consume one table at a time. Keep
        // the global K and pass only the current table's packing axes.
        let local;
        let geometry = if fl.n.len() == 1 {
            fl
        } else {
            let t = shape.table;
            local = FoldedLayout {
                n: vec![fl.n[t]],
                w_rings: vec![wr],
                c_pack: vec![shape.pack],
                p_cnt: vec![fl.p_cnt[t]],
                p_pad: vec![fl.p_pad[t]],
                ..fl.clone()
            };
            &local
        };
        match engine.packed_b4(geometry, words, privacy) {
            Ok(v) => return Self::from_images(v, shape, fl),
            Err(ProveError::Unsupported) => {}
            Err(e) => return Err(e),
        }
        // Stack panels as whole words. Only legacy engines need one byte
        // per bit, and their expanded input stays within 8 MiB per batch.
        let mut images = Zeroizing::new(vec![0; len]);
        let batch = (8 * 1024 * 1024 / group).clamp(1, 128).min(columns);
        let mut packed = Zeroizing::new(vec![vec![0u64; group / 64]; batch]);
        let mut legacy = Zeroizing::new(Vec::new());
        for (i, dst) in images.chunks_mut(batch * image_words).enumerate() {
            let cols = &mut packed[..dst.len() / image_words];
            for (u, col) in (i * batch..).zip(cols.iter_mut()) {
                for (lane, row) in col.chunks_exact_mut(stride / 64).enumerate() {
                    let p = (u / fl.k) * shape.pack + lane;
                    if p < fl.p_cnt[shape.table] {
                        let idx = (p * fl.k + u % fl.k) * wr;
                        row[..wr].copy_from_slice(&words[idx..idx + wr]);
                    } else {
                        row[..wr].fill(0);
                    }
                }
            }
            let cm = Zeroizing::new(
                match engine.commit_binary_packed(cols, group, &[], privacy) {
                    Err(ProveError::Unsupported) => {
                        if legacy.is_empty() {
                            legacy.resize_with(batch, || vec![0u8; group]);
                        }
                        let bytes = &mut legacy[..cols.len()];
                        bytes
                            .par_iter_mut()
                            .zip(cols.par_iter())
                            .for_each(|(out, col)| {
                                for (bits, &word) in out.chunks_exact_mut(64).zip(col) {
                                    for (b, v) in bits.iter_mut().enumerate() {
                                        *v = (word >> b) as u8 & 1;
                                    }
                                }
                            });
                        engine.commit_binary(bytes, &[], privacy)?
                    }
                    result => result?,
                },
            );
            if cm.len() != dst.len() {
                return Err(ProveError::Layout);
            }
            dst.copy_from_slice(&cm);
        }
        Self::from_images(std::mem::take(&mut *images), shape, fl)
    }

    pub(crate) fn from_images(
        images: Vec<u32>,
        shape: &Shape,
        fl: &FoldedLayout,
    ) -> Result<Self, ProveError> {
        let image_words = shape.image_words();
        let mut images = Zeroizing::new(images);
        let cols = fl
            .c_panels(shape.table)
            .checked_mul(fl.k)
            .ok_or(ProveError::Layout)?;
        if images.is_empty() || cols.checked_mul(image_words) != Some(images.len()) {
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
        // Kernels emit only live groups. The multilinear group axis
        // also contains wholly empty groups, whose images are zero.
        let padded = shape
            .groups
            .checked_mul(fl.k)
            .and_then(|n| n.checked_mul(image_words))
            .ok_or(ProveError::Layout)?;
        images.resize(padded, 0);
        Ok(Self {
            data: images,
            image_words,
        })
    }
    pub(crate) fn ring(&self, i: usize) -> DigitRing {
        let n = self.data.len() / self.image_words;
        let plane = i / n;
        let start = (i % n) * self.image_words + (plane / C_DIGITS) * PM60_D;
        // Adding half a digit at each lower position incorporates all
        // balanced carries before masking. Canonical images are < 2^31.
        const BIAS: u32 = (C_BASE * (C_BASE + 1) / 2) as u32;
        let d = plane % C_DIGITS;
        let shift = C_BASE.ilog2() * d as u32;
        let offset = if d < 2 { C_BASE as i32 / 2 } else { 0 };
        let row = self.data[start..].first_chunk::<PM60_D>().unwrap();
        row.map(|v| (((v + BIAS) >> shift) & (C_BASE as u32 - 1)) as i32 - offset)
    }
}

use crate::bridge::centered;

type Split = [B4Ring; 2];

// Public only. Keep the longest prefix, transposed so each polynomial
// streams consecutive key rings. Never retain a witness across proofs.
fn split_key(blocks: usize) -> std::sync::Arc<Vec<Split>> {
    use std::sync::{Arc, Mutex};
    static CACHE: Mutex<Option<Arc<Vec<Split>>>> = Mutex::new(None);
    let len = blocks * 2 * B4_RANK;
    if let Some(k) = CACHE.lock().unwrap().as_ref().filter(|k| k.len() >= len) {
        return k.clone();
    }
    // No lock across Rayon calls, including when proving concurrently.
    let mut raw = b4::key(blocks);
    raw.par_iter_mut().for_each(|r| b4::transform(r, true));
    let key = Arc::new(
        (0..len)
            .into_par_iter()
            .map(|i| {
                let poly = i / blocks;
                let r = &raw[i % blocks * B4_RANK + poly / 2];
                let a = if poly % 2 == 0 { &r.p1 } else { &r.p2 };
                [
                    b4::spectrum(a.iter().map(|x| (x & 32767) as i32)),
                    b4::spectrum(a.iter().map(|x| (x >> 15) as i32)),
                ]
            })
            .collect::<Vec<_>>(),
    );
    let mut slot = CACHE.lock().unwrap();
    if slot.as_ref().is_none_or(|k| k.len() < len) {
        *slot = Some(key.clone());
    }
    key
}

// Four products of canonical 31-bit residues fit in a u64. Split only
// the group sums so the inner loop uses SIMD widening multiplies without
// carry chains. Both accumulators stay below 2^43 for <=4096 blocks.
#[inline(always)]
fn dot<const P: u32>(keys: &[Split], z: &[B4Ring], d: usize) -> [u32; B4_N] {
    #[inline(always)]
    fn plane<const Q: u32>(r: &B4Ring) -> &[u32; B4_N] {
        if Q == B4_P1 {
            &r.p1
        } else {
            &r.p2
        }
    }
    let plane = plane::<P>;
    let mut low = [0u64; B4_N];
    let mut high = [0u64; B4_N];
    let (k4, kr) = keys.as_chunks::<4>();
    let (z4, zr) = z.as_chunks::<4>();
    for (k, w) in k4.iter().zip(z4) {
        let a = k.each_ref().map(|x| plane(&x[d]));
        let b = w.each_ref().map(plane);
        for i in 0..B4_N {
            let mut v = 0u64;
            for j in 0..4 {
                v += u64::from(a[j][i]) * u64::from(b[j][i]);
            }
            low[i] += v & 0xffff_ffff;
            high[i] += v >> 32;
        }
    }
    for (k, w) in kr.iter().zip(zr) {
        let a = plane(&k[d]);
        let b = plane(w);
        for i in 0..B4_N {
            let v = u64::from(a[i]) * u64::from(b[i]);
            low[i] += v & 0xffff_ffff;
            high[i] += v >> 32;
        }
    }
    let p = u64::from(P);
    core::array::from_fn(|i| ((((high[i] % p) << 32) + low[i]) % p) as u32)
}

#[inline]
fn contraction(keys: &[Split], z: &[B4Ring]) -> Split {
    core::array::from_fn(|d| B4Ring {
        p1: dot::<B4_P1>(keys, z, d),
        p2: dot::<B4_P2>(keys, z, d),
    })
}

fn host_contractions(shape: &Shape, z: &[Row], privacy: PrivacyMode) -> Vec<Split> {
    let stride = shape.stride() / B4_N;
    let blocks = shape.pack * stride;
    let key = split_key(blocks);
    let pitch = key.len() / (2 * B4_RANK);
    let mut out = vec![[B4Ring::default(); 2]; shape.groups * TAU * shape.rank() * 2];
    out.par_chunks_mut(shape.rank() * 2)
        .enumerate()
        .for_each_init(
            || Zeroizing::new(Vec::with_capacity(blocks)),
            |freq, (j, polys)| {
                let g = j / TAU;
                let t = j % TAU;
                // Each Z spectrum is shared by both split digits and every rank.
                freq.clear();
                let mut live = 0;
                freq.extend((0..blocks).map(|block| {
                    let p = g * shape.pack + block / stride;
                    let start = p * shape.width + block % stride * B4_N;
                    let end = ((p + 1) * shape.width).min(start + B4_N);
                    match z.get(start..end) {
                        Some(v)
                            if privacy == PrivacyMode::ZkConstantTime
                                || v.iter().any(|row| row[t] != 0) =>
                        {
                            live = block + 1;
                            b4::spectrum(v.iter().map(|row| i32::from(row[t])))
                        }
                        _ => B4Ring::default(),
                    }
                }));
                if live == 0 {
                    return;
                }
                polys.par_iter_mut().enumerate().for_each(|(poly, dst)| {
                    *dst = contraction(&key[poly * pitch..][..live], &freq[..live]);
                });
            },
        );
    out
}

fn image_response(cm: &Columns, alpha: &[Row]) -> Vec<[i64; B4_N]> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if alpha.len() == 1024 {
        if let Some(fold) = crate::accelerate::IntegerFold::new(alpha) {
            return fold.images(&cm.data, cm.image_words);
        }
    }
    // Three alpha rows share each load of the C image. The three
    // 256-coefficient accumulators fit in L1 and are already in the
    // [group, tau, polynomial] order used by the quotient pass.
    const _: () = assert!(TAU.is_multiple_of(3));
    let n = cm.data.len() / alpha.len() / B4_N * TAU;
    let polys = cm.image_words / B4_N;
    let mut out = vec![[0i64; B4_N]; n];
    out.par_chunks_exact_mut(3 * polys)
        .enumerate()
        .for_each(|(i, rows)| {
            let group = i / (TAU / 3);
            let t = i * 3 % TAU;
            let (x, rest) = rows.split_at_mut(polys);
            let (y, z) = rest.split_at_mut(polys);
            for poly in 0..polys {
                let (x, y, z) = (&mut x[poly], &mut y[poly], &mut z[poly]);
                for (a, row) in alpha.iter().enumerate() {
                    let start = (group * alpha.len() + a) * cm.image_words + poly * B4_N;
                    let input = &cm.data[start..start + B4_N];
                    let weights = [row[t], row[t + 1], row[t + 2]].map(i64::from);
                    for j in 0..B4_N {
                        let v = i64::from(input[j]);
                        x[j] += weights[0] * v;
                        y[j] += weights[1] * v;
                        z[j] += weights[2] * v;
                    }
                }
            }
        });
    out
}

// B4 uses one signed digit. Fail the attempt before any contractions,
// without resampling a witness-dependent challenge.
fn check_response(z: &[Row]) -> Result<(), ProveError> {
    // Scan every coordinate even if an earlier wire overflowed.
    let fits = z
        .par_iter()
        .map(|row| {
            row.iter()
                .fold(true, |ok, &x| ok & protocol::response_fits(x))
        })
        .reduce(|| true, |a, b| a & b);
    if !fits {
        return Err(ProveError::InvalidRow);
    }
    Ok(())
}

pub(crate) struct Responses {
    aux: Zeroizing<Vec<[DigitRing; AUX]>>,
}
impl Responses {
    pub(crate) fn new(
        shape: &Shape,
        cm: &Columns,
        z: &[Row],
        alpha: &[Row],
        privacy: PrivacyMode,
        device: impl FnOnce() -> Result<Vec<Split>, ProveError>,
    ) -> Result<Self, ProveError> {
        check_response(z)?;
        let count = shape
            .groups
            .checked_mul(shape.image_words())
            .ok_or(ProveError::Layout)?;
        if alpha.is_empty() || count.checked_mul(alpha.len()) != Some(cm.data.len()) {
            return Err(ProveError::Layout);
        }
        let len = count.checked_mul(TAU).ok_or(ProveError::Layout)?;
        std::alloc::Layout::array::<[i32; AUX]>(len).map_err(|_| ProveError::Layout)?;
        let mut host = None;
        let mut spectra = Zeroizing::new(rayon::in_place_scope(|scope| {
            let slot = &mut host;
            scope.spawn(move |_| {
                *slot = Some(Zeroizing::new(image_response(cm, alpha)));
            });
            match device() {
                Err(ProveError::Unsupported) => Ok(host_contractions(shape, z, privacy)),
                Ok(mut live) => {
                    // The final group may be partial. Only completely
                    // absent groups have identically zero contractions.
                    let groups = z.len().div_ceil(shape.width * shape.pack);
                    if live.len() != groups * TAU * shape.rank() * 2 || groups > shape.groups {
                        return Err(ProveError::Layout);
                    }
                    live.resize(len / B4_N, [B4Ring::default(); 2]);
                    Ok(live)
                }
                Err(err) => Err(err),
            }
        })?);
        let image = host.ok_or(ProveError::Layout)?;
        if spectra.len() != len / B4_N {
            return Err(ProveError::Layout);
        }
        let mut aux = Zeroizing::new(vec![[[0; PM60_D]; AUX]; len / PM60_D]);
        aux.par_chunks_exact_mut(CHUNKS)
            .zip(spectra.par_iter_mut())
            .enumerate()
            .try_for_each(|(index, (dst, pair))| {
                let poly = index % (2 * shape.rank());
                let p = i64::from(PRIMES[poly % 2]);
                if pair
                    .iter()
                    .any(|v| v.p1.iter().any(|&x| x >= B4_P1) || v.p2.iter().any(|&x| x >= B4_P2))
                {
                    return Err(ProveError::Bridge(crate::bridge::BridgeError::NonCanonical));
                }
                let [mut lo, hi] = pair.each_mut().map(|v| {
                    b4::transform(v, true);
                    core::array::from_fn::<_, B4_N, _>(|i| centered(v.p1[i], v.p2[i]))
                });
                for i in 0..B4_N {
                    lo[i] -= image[index][i];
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
                    let digits = [
                        q0 as i32,
                        d as i32,
                        i32::try_from(e).map_err(|_| ProveError::Layout)?,
                        a,
                        b,
                        c,
                    ];
                    for (plane, value) in dst[i / PM60_D].iter_mut().zip(digits) {
                        plane[i % PM60_D] = value;
                    }
                }
                Ok(())
            })?;
        Ok(Self { aux })
    }

    pub(crate) fn ring(&self, shape: &Shape, fl: &FoldedLayout, z: &[Row], i: usize) -> DigitRing {
        let j = i.wrapping_sub(shape.z.offset);
        if j < shape.z.len {
            let stride = fl.w_pad_rings[shape.table];
            let p = j / stride % fl.p_pad[shape.table];
            let t = j / stride / fl.p_pad[shape.table];
            let start = j % stride * PM60_D;
            let mut ring = [0; PM60_D];
            if p < fl.p_cnt[shape.table] && start < shape.width {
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
                return self.aux[start / PM60_D][plane % AUX];
            }
        }
        [0; PM60_D]
    }
}

mod host;

// Transpose negacyclic multiplication against the randomly weighted
// output. Mix ranks and primes before the convolution with u.
fn shifted_key(polys: &[B4Ring], w: &Weights) -> [E4; B4_N] {
    let mut shifted = [E4::ZERO; B4_N];
    for (s, chunk) in shifted.as_chunks_mut::<PM60_D>().0.iter_mut().enumerate() {
        // Two signed 16-bit magnitudes per prime, chunk and rank.
        // 96 products of 30 x 16 bits fit comfortably in each lane.
        use crate::folded::Weight;
        let mut sums = [[0i64; 8]; PM60_D];
        for (k, a) in polys.iter().enumerate() {
            for (i, poly) in [&a.p1, &a.p2].into_iter().enumerate() {
                for (d, coeff) in poly.chunks_exact(PM60_D).enumerate() {
                    let r = (2 * k + i) * CHUNKS + (s + d) % CHUNKS;
                    let sign = if s + d < CHUNKS { 1 } else { -1 };
                    let lo = Weight::new(w.lo[r]);
                    let hi = Weight::new(w.hi[r]);
                    for (dst, &v) in sums.iter_mut().zip(coeff) {
                        lo.add(dst, sign * (v & 32767) as i32);
                        hi.add(dst, sign * (v >> 15) as i32);
                    }
                }
            }
        }
        *chunk = sums.map(Weight::finish);
    }
    shifted
}

fn adjoint(shifted: &[E4; B4_N], u: &[E4; PM60_D]) -> [E4; B4_N] {
    core::array::from_fn(|i| {
        let (k, c) = (i / PM60_D, i % PM60_D);
        E4::sum_products((0..PM60_D).map(|d| {
            let s = k + (d + c) / PM60_D;
            let x = shifted[s % CHUNKS * PM60_D + d];
            (
                if s < CHUNKS { x } else { E4::ZERO.sub(x) },
                u[(d + c) % PM60_D],
            )
        }))
    })
}

// Each table uses a prefix of the same public rejection stream. The
// widest stack need not belong to the first table in a linked bundle.
pub(crate) fn linear_key(shapes: &[Shape]) -> Vec<B4Ring> {
    let blocks = shapes
        .iter()
        .map(|shape| shape.stride() / B4_N * shape.pack)
        .max()
        .unwrap_or(0);
    protocol::coefficients(blocks)
}

pub(crate) fn linear_ops(
    ops: &mut Vec<RingOp>,
    shape: &Shape,
    fl: &FoldedLayout,
    w: &Weights,
    panel: &[E4],
    alpha_bc: &[E4],
    beta: &[E4; TAU],
    u: &[E4; PM60_D],
    factor: E4,
    prepared_key: &[B4Ring],
    device: Option<&dyn crate::stage1::DigitsHandle>,
) -> Result<(), ProveError> {
    let [c, z, q] = shape.segments(fl);
    // Factor the column challenge out of every C and quotient block.
    // The basis is reused for every rank, digit and panel group.
    for (seg_off, columns, digits, pitch) in [
        (c, alpha_bc, C_DIGITS, fl.k),
        (q, beta.as_slice(), AUX, TAU.next_power_of_two()),
    ] {
        let mut blocks = Vec::with_capacity(shape.rings() * digits * shape.groups);
        for r in 0..shape.rings() {
            let weights = if digits == C_DIGITS {
                &w.c(r)[..]
            } else {
                &w.aux(r)[..]
            };
            for &weight in weights {
                let scale = factor.mul(weight);
                for &p in panel {
                    blocks.push((blocks.len() * pitch, scale.mul(p)));
                }
            }
        }
        ops.push(RingOp::MatrixBlocks {
            seg_off,
            cols: columns.len(),
            blocks,
            base: columns.iter().map(|&x| u.map(|v| x.mul(v))).collect(),
        });
    }
    let stride = shape.stride() / B4_N;
    let key = prepared_key
        .get(..stride * shape.pack * B4_RANK)
        .ok_or(ProveError::Layout)?;
    let wr = fl.w_pad_rings[shape.table];
    let shifted: Vec<_> = key
        .par_chunks_exact(B4_RANK)
        .map(|p| shifted_key(p, w))
        .collect();
    let base = match device.map(|gpu| gpu.b4_adjoint(&shifted, u)) {
        None | Some(Err(ProveError::Unsupported)) => {
            shifted.par_iter().map(|v| adjoint(v, u)).collect()
        }
        Some(result) => result?,
    };
    if base.len() != shifted.len() {
        return Err(ProveError::Layout);
    }
    for lane in 0..shape.pack {
        let mut blocks = Vec::new();
        for (j, &b) in beta.iter().enumerate() {
            for p in (lane..fl.p_cnt[shape.table]).step_by(shape.pack) {
                blocks.push((
                    (j * fl.p_pad[shape.table] + p) * wr,
                    factor.mul(b).mul(panel[p / shape.pack]),
                ));
            }
        }
        let cols = wr.min(stride * CHUNKS);
        ops.push(RingOp::MatrixBlocks {
            seg_off: z,
            cols,
            blocks,
            base: base[lane * stride..].as_flattened().as_chunks::<PM60_D>().0[..cols].to_vec(),
        });
    }
    Ok(())
}

/// One signed digit per Z column lets all three linear operators use
/// the same block contraction. Expand only the public panel weights.
pub(crate) fn matrices<'a>(
    ops: &'a mut [RingOp],
    z: crate::stage1::W0Z,
) -> Option<Vec<crate::stage1::W0Matrix<'a>>> {
    use crate::stage1::W0Matrix;
    ops.iter_mut()
        .map(|op| {
            Some(match op {
                RingOp::Sparse { entries, b } => W0Matrix {
                    base: core::slice::from_ref(b),
                    blocks: entries.clone(),
                },
                RingOp::MatrixBlocks {
                    seg_off,
                    cols,
                    blocks,
                    base,
                } => W0Matrix {
                    base: base.get(..*cols)?,
                    blocks: blocks.iter().map(|&(i, w)| (*seg_off + i, w)).collect(),
                },
                RingOp::TensorZ {
                    t: 0,
                    pack: 1,
                    panel_w,
                    wire_w,
                    tau_w,
                    scale,
                } => {
                    wire_w.resize(z.panel * PM60_D, E4::ZERO);
                    let mut blocks = Vec::with_capacity(TAU * panel_w.len());
                    for (j, &tau) in tau_w.iter().enumerate() {
                        let weight = tau.mul(*scale);
                        for (p, &panel) in panel_w.iter().enumerate() {
                            if panel != E4::ZERO {
                                blocks
                                    .push((z.start + j * z.plane + p * z.panel, weight.mul(panel)));
                            }
                        }
                    }
                    W0Matrix {
                        base: wire_w.as_chunks::<PM60_D>().0,
                        blocks,
                    }
                }
                _ => return None,
            })
        })
        .collect()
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
    let update = host::select_update();
    for p in 0..fl.p_cnt[0] {
        let rows = &words[p * k * wr..][..k * wr];
        x.par_chunks_mut(k).enumerate().for_each(|(w, dst)| {
            for (v, row) in dst.iter_mut().zip(rows.chunks_exact(wr)) {
                *v = row[w];
            }
        });
        let base = fl.j_base(0, p) as usize / 64;
        y.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
            let mut bias = 0;
            for (w, col) in x.chunks_exact(k).enumerate() {
                let i = base + w;
                let mid = i / n3;
                let sign = j.s1[(r << j.l1) + (mid >> j.l2)]
                    * j.s2[(r << j.l2) + (mid & ((1 << j.l2) - 1))];
                if sign != 0 {
                    let [a, b] = masks[r * n3 + i % n3];
                    let neg = if sign == 1 { b } else { a };
                    bias += neg.count_ones() as i32;
                    update(row, col, a | b, neg);
                }
            }
            for v in row {
                *v -= bias;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_digit_response_bound() {
        let mut z = [[0; TAU]; 2];
        for v in [-16383, -16381, 16381, 16383] {
            z[1][TAU - 1] = v;
            check_response(&z).unwrap();
        }
        for v in [i16::MIN, -16384, 16384, i16::MAX] {
            z[1][TAU - 1] = v;
            assert!(matches!(check_response(&z), Err(ProveError::InvalidRow)));
        }
    }

    #[test]
    fn full_panel_fold_rejects_overflow_before_encoding() {
        let mut z = [[0; TAU]; 1];
        for sign in [-1, 1] {
            let mut alpha = vec![[16 * sign; TAU]; 1024];
            crate::binary::fold_word(&mut z, &alpha, |_| 1).unwrap();
            assert_eq!(z[0][0], 16384 * sign);
            assert!(matches!(check_response(&z), Err(ProveError::InvalidRow)));
            alpha.fill([127 * sign; TAU]);
            assert!(crate::binary::fold_word(&mut z, &alpha, |_| 1).is_none());
        }
    }

    #[test]
    fn column_digits_match_balanced_division() {
        let row = [0, 1, 1023, 1024, 2047, 2048, B4_P1 - 1, B4_P2 - 1];
        let columns = Columns {
            data: Zeroizing::new(row.repeat(PM60_D / row.len())),
            image_words: PM60_D,
        };
        for d in 0..C_DIGITS {
            let ring = columns.ring(d);
            for (i, x) in ring.into_iter().enumerate() {
                assert_eq!(x, split(i64::from(row[i % row.len()]), C_BASE)[d]);
            }
        }
    }

    #[test]
    fn shifted_key_matches_signed_schoolbook() {
        let key = [B4Ring {
            p1: [B4_P1 - 1; B4_N],
            p2: [B4_P2 - 1; B4_N],
        }; B4_RANK];
        let mut tr = spliff_core::Transcript::cascade();
        let w = Weights::draw(&mut tr, 2 * B4_RANK * CHUNKS);
        let got = shifted_key(&key, &w);
        for (i, value) in got.into_iter().enumerate() {
            let mut expected = E4::ZERO;
            for (k, ring) in key.iter().enumerate() {
                for (p, poly) in [&ring.p1, &ring.p2].into_iter().enumerate() {
                    for d in 0..CHUNKS {
                        let s = i / PM60_D + d;
                        let r = (k * 2 + p) * CHUNKS + s % CHUNKS;
                        let x = u64::from(poly[d * PM60_D + i % PM60_D]);
                        let term = w.lo[r].scale(x & 32767).add(w.hi[r].scale(x >> 15));
                        expected = if s < CHUNKS {
                            expected.add(term)
                        } else {
                            expected.sub(term)
                        };
                    }
                }
            }
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn grouped_contractions_match_wide_products() {
        let max = B4Ring {
            p1: [B4_P1 - 1; B4_N],
            p2: [B4_P2 - 1; B4_N],
        };
        let mut key = vec![[max; 2]; 4096];
        let mut freq = vec![max; key.len()];
        for n in [1, 2, 3, 4, 5, 257, 4096] {
            key[n - 1][0].p1[42] = 91;
            freq[n - 1].p2[0] = 17;
            let got = contraction(&key[..n], &freq[..n]);
            for d in 0..2 {
                for i in 0..B4_N {
                    let (mut a, mut b) = (0u128, 0u128);
                    for j in 0..n {
                        a += u128::from(key[j][d].p1[i]) * u128::from(freq[j].p1[i]);
                        b += u128::from(key[j][d].p2[i]) * u128::from(freq[j].p2[i]);
                    }
                    assert_eq!(got[d].p1[i], (a % u128::from(B4_P1)) as u32);
                    assert_eq!(got[d].p2[i], (b % u128::from(B4_P2)) as u32);
                }
            }
        }
    }
}

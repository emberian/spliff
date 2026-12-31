//! Dense, expert-major co-inference panels. The routing permutation here
//! is public. The Qwen relation reuses the stable buckets and opens all
//! bindings against the folded witness.
use crate::Result;
use rayon::prelude::*;
use spliff_core::{
    field::signed60,
    srel::{Port, WireLink},
    BitSliceOp, HotwireLinkSpec, TableSpec, E4,
};
use spliff_prover::TableInputStream;
use spliff_verify::links::fold::{Row, TAU};
use std::{cmp::Reverse, ops::Range};
use zeroize::Zeroize;

mod mixture;
use mixture::MARGIN_WORDS;

pub const HIDDEN: usize = 2048;
pub const INTER: usize = 512;
pub const EXPERTS: usize = 256;
pub const TOP: usize = 8;
pub const SHARED: usize = EXPERTS;
pub(super) const HEADER: u32 = 192;
pub(super) const X: u32 = HEADER + 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Call {
    pub token: u16,
    pub rank: u8,
    pub expert: u16,
}

impl Call {
    pub fn key(self) -> u64 {
        u64::from(self.token) | (u64::from(self.rank) << 16) | (u64::from(self.expert) << 24)
    }
}

/// Token-major top-eight decisions and their stable counting sort.
/// Only the shared expert has an extra call for every token.
pub struct Buckets {
    winners: Vec<[u8; TOP]>,
    calls: Vec<Call>,
    offsets: [usize; EXPERTS + 2],
}

impl Buckets {
    pub fn route(scores: &[i32]) -> Result<Self> {
        if scores.is_empty()
            || !scores.len().is_multiple_of(EXPERTS)
            || scores.len() / EXPERTS > 1 << 16
        {
            return Err("router score shape".into());
        }
        let winners: Vec<[u8; TOP]> = scores
            .par_chunks_exact(EXPERTS)
            .map(|row| {
                let mut ids: [u8; EXPERTS] = std::array::from_fn(|i| i as u8);
                let key = |&e: &u8| (Reverse(row[e as usize]), e);
                ids.select_nth_unstable_by_key(TOP, key);
                ids[..TOP].sort_unstable_by_key(key);
                ids[..TOP].try_into().unwrap()
            })
            .collect();
        Self::from_winners(winners)
    }

    pub(super) fn from_winners(winners: Vec<[u8; TOP]>) -> Result<Self> {
        if winners.is_empty()
            || winners.len() > 65536
            || winners
                .iter()
                .any(|ids| ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id)))
        {
            return Err("invalid or duplicate router winner".into());
        }
        let mut offsets = [0; EXPERTS + 2];
        for &id in winners.as_flattened() {
            offsets[usize::from(id) + 1] += 1;
        }
        offsets[SHARED + 1] = winners.len();
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut next = offsets;
        let mut calls = vec![
            Call {
                token: 0,
                rank: 0,
                expert: 0
            };
            offsets[SHARED + 1]
        ];
        for (t, ids) in winners.iter().enumerate() {
            for (rank, e) in ids
                .iter()
                .copied()
                .map(usize::from)
                .chain([SHARED])
                .enumerate()
            {
                calls[next[e]] = Call {
                    token: t as u16,
                    rank: rank as u8,
                    expert: e as u16,
                };
                next[e] += 1;
            }
        }
        debug_assert_eq!(next[..=SHARED], offsets[1..]);
        Ok(Self {
            winners,
            calls,
            offsets,
        })
    }

    pub fn winners(&self) -> &[[u8; TOP]] {
        &self.winners
    }
    pub fn calls(&self) -> &[Call] {
        &self.calls
    }
    pub fn range(&self, expert: usize) -> Range<usize> {
        self.offsets[expert]..self.offsets[expert + 1]
    }

    /// For public routing, wire the chronological router table (0) to
    /// the dense call table (1). Each output belongs to the same physical
    /// row as its input and pinned (token, rank, expert) coordinate.
    /// Check the actual values locally before returning the bindings.
    /// The standalone Qwen relation also opens the scores and margins.
    pub fn links(&self, router: &Panels<'_>, grouped: &Panels<'_>) -> Result<HotwireLinkSpec> {
        if router.inputs != HIDDEN
            || grouped.inputs != HIDDEN + INTER
            || router.keys.len() != self.winners.len()
            || grouped.keys.len() != self.calls.len()
        {
            return Err("wrong dense table shape".into());
        }
        for ((&header, &ids), scores) in router
            .keys
            .iter()
            .zip(&self.winners)
            .zip(router.y.chunks_exact(EXPERTS))
        {
            let key = |i: usize| (Reverse(scores[i]), i);
            let cutoff = key(ids[TOP - 1] as usize);
            if header != u64::from_le_bytes(ids)
                || !ids
                    .windows(2)
                    .all(|p| key(p[0] as usize) < key(p[1] as usize))
                || (0..EXPERTS).filter(|&i| key(i) <= cutoff).count() != TOP
            {
                return Err("inconsistent top-eight route".into());
            }
        }
        for (i, &call) in self.calls.iter().enumerate() {
            let token = u32::from(call.token);
            if grouped.keys[i] != call.key()
                || grouped.x[i * grouped.inputs..][..HIDDEN]
                    != router.x[token as usize * HIDDEN..][..HIDDEN]
            {
                return Err("inconsistent grouped projection row".into());
            }
        }
        let mut bindings = Vec::with_capacity(self.calls.len() * 3);
        self.bind(&mut bindings, 0, 0);
        Ok(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings,
        })
    }

    pub(super) fn bind(&self, bindings: &mut Vec<WireLink>, first_token: u32, first_call: u32) {
        for (i, &call) in self.calls.iter().enumerate() {
            let token = first_token + u32::from(call.token);
            let row = first_call + i as u32;
            bindings.push(WireLink::Pin(Port(1, row, HEADER), 64, call.key()));
            if call.rank < TOP as u8 {
                bindings.push(WireLink::Copy(
                    Port(0, token, HEADER + 8 * u32::from(call.rank)),
                    Port(1, row, HEADER + 24),
                    8,
                ));
            }
            bindings.push(WireLink::Copy(
                Port(0, token, X),
                Port(1, row, X),
                (8 * HIDDEN) as u16,
            ));
        }
    }
}

#[inline]
pub(super) fn transpose64(tile: &mut [u64; 64]) {
    let (lo, hi) = tile.split_at_mut(32);
    crate::planes::transpose_pair(lo.try_into().unwrap());
    crate::planes::transpose_pair(hi.try_into().unwrap());
    for (x, y) in lo.iter_mut().zip(hi) {
        let moved = ((*x >> 32) ^ *y) & 0xffff_ffff;
        *x ^= moved << 32;
        *y ^= moved;
    }
}

/// Rows start with a 64-bit routing header and signed byte inputs.
/// Ordinary accumulators are i24. In the reduced layout only gate/up
/// remain in each call. A separate token table holds i28 mixtures.
pub struct Panels<'a> {
    keys: &'a [u64],
    x: &'a [i8],
    y: &'a [i32],
    inputs: usize,
    outputs: usize,
    margins: Option<Vec<[u64; MARGIN_WORDS]>>,
}

impl<'a> Panels<'a> {
    pub fn new(keys: &'a [u64], x: &'a [i8], y: &'a [i32]) -> Result<Self> {
        let n = keys.len();
        let limit = if x.is_empty() { 1 << 27 } else { 1 << 23 };
        if n == 0
            || !x.len().is_multiple_of(n)
            || !y.len().is_multiple_of(n)
            || !matches!(
                (x.len() / n, y.len() / n),
                (HIDDEN, EXPERTS) | (2560, 3072 | 1024) | (0, HIDDEN)
            )
            || y.par_chunks(16384)
                .any(|chunk| chunk.iter().any(|&v| !(-limit..limit).contains(&v)))
        {
            return Err("invalid dense panel shape or accumulator".into());
        }
        Ok(Self {
            keys,
            x,
            y,
            inputs: x.len() / n,
            outputs: y.len() / n,
            margins: None,
        })
    }

    fn hints(&self) -> usize {
        64 + 8 * self.inputs
            + if self.margins.is_some() {
                MARGIN_WORDS * 64
            } else if self.inputs == 0 {
                28 * self.outputs
            } else {
                24 * self.outputs
            }
    }

    pub fn spec(&self) -> TableSpec {
        let hints = self.hints() as u32;
        TableSpec {
            name: if self.margins.is_some() {
                "co-inference/dense/ranked".into()
            } else {
                format!("co-inference/dense/{}x{}", self.inputs, self.outputs)
            },
            num_wires: HEADER + hints,
            public_ties: 0,
            num_hints: hints,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: (0..hints)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: HEADER + hint_idx,
                    hint_idx,
                })
                .collect(),
        }
    }
}

impl TableInputStream for Panels<'_> {
    fn total_rows(&self) -> u64 {
        self.keys.len() as u64
    }

    fn dense_rows(&self) -> Option<spliff_prover::DenseRows<'_>> {
        Some(spliff_prover::DenseRows {
            keys: self.keys,
            x: self.x,
            y: self.y,
        })
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], dst: &mut [u32]) {
        assert!(
            public.is_empty()
                && start <= self.total_rows()
                && n <= self.keys.len() - start as usize
        );
        let pitch = n.div_ceil(32);
        assert_eq!(dst.len(), pitch * self.hints());
        // Metal supplies StorageModeShared here. Store the two words of
        // each plane directly, including an odd final u32, without staging
        // or assuming that a device buffer is aligned for u64 accesses.
        if n == 0 {
            return;
        }
        let (header, fields) = dst.split_at_mut(64 * pitch);
        let (x, y) = fields.split_at_mut(self.inputs * 8 * pitch);
        let first = start as usize;
        pack::<64>(header, n, |i, _| self.keys[first + i]);
        let pack_x = |offset: usize, dst: &mut [u32]| {
            pack::<64>(dst, n, |i, k| {
                let pos = (first + i) * self.inputs + offset + k * 8;
                let bytes: [i8; 8] = self.x[pos..pos + 8].try_into().unwrap();
                u64::from_le_bytes(bytes.map(|v| v as u8))
            });
        };
        if let Some(margins) = &self.margins {
            pack_x(0, x);
            pack::<64>(y, n, |i, k| margins[first + i][k]);
            return;
        }
        let bits = if self.inputs == 0 { 28 } else { 24 };
        let pack_y = |offset: usize, dst: &mut [u32]| {
            let load = |i: usize, k: usize| {
                let pos = (first + i) * self.outputs + offset + k * 2;
                u64::from(self.y[pos] as u32) | (u64::from(self.y[pos + 1] as u32) << 32)
            };
            if bits == 28 {
                pack::<56>(dst, n, load);
            } else {
                pack::<48>(dst, n, load);
            }
        };
        // Multi-panel device batches can divide the work across channels.
        // A CPU worker already owns its core. Avoid waiting on the caller's
        // Rayon pool from a scoped CompositeEngine feeder.
        if n >= 512 && self.outputs >= 1024 {
            std::thread::scope(|s| {
                // Keep four similar-sized strips on the reduced tables.
                let strip = if self.outputs == 3072 { 1024 } else { 512 };
                for (i, part) in y.chunks_mut(strip * bits * pitch).enumerate() {
                    let write = &pack_y;
                    s.spawn(move || write(i * strip, part));
                }
                if self.outputs == 1024 {
                    let mid = self.inputs / 2;
                    let (lo, hi) = x.split_at_mut(mid * 8 * pitch);
                    s.spawn(move || pack_x(mid, hi));
                    pack_x(0, lo);
                } else {
                    pack_x(0, x);
                }
            });
        } else {
            pack_x(0, x);
            pack_y(0, y);
        }
    }
}

// One full 64-bit word or two signed accumulators per tile.
// The public length and output pitch determine every destination.
fn pack<const BITS: usize>(dst: &mut [u32], n: usize, load: impl Fn(usize, usize) -> u64) {
    let pitch = n.div_ceil(32);
    let mut tile = [0; 64];
    // A full resident layer can span 36,864 rows. Keep nearby channels
    // of a bounded row slab in cache instead of striding across the whole
    // activation matrix for every pair of output channels.
    for start in (0..n).step_by(512) {
        let end = (start + 512).min(n);
        for (block, planes) in dst.chunks_exact_mut(BITS * pitch).enumerate() {
            for group in (start..end).step_by(64) {
                let live = (n - group).min(64);
                for (i, v) in tile[..live].iter_mut().enumerate() {
                    *v = load(group + i, block);
                }
                tile[live..].fill(0);
                transpose64(&mut tile);
                let mut write = |wire: usize, values: &[u64]| {
                    for (j, &word) in values.iter().enumerate() {
                        let offset = (wire + j) * pitch + group / 32;
                        planes[offset] = word as u32;
                        if live > 32 {
                            planes[offset + 1] = (word >> 32) as u32;
                        }
                    }
                };
                if BITS == 64 {
                    write(0, &tile);
                } else {
                    write(0, &tile[..BITS / 2]);
                    write(BITS / 2, &tile[32..32 + BITS / 2]);
                }
            }
        }
    }
    tile.zeroize();
}

impl Panels<'_> {
    /// Evaluate all 18 integer folds for a single, possibly skewed,
    /// bucket. For the concatenated projection V is [R_gate/up W_gate/up,
    /// R_down W_down]. The caller supplies fresh masks after binding the
    /// panels. Check every expert separately to avoid cancellation.
    pub fn check_bucket(&self, range: Range<usize>, alpha: &[Row], v: &[E4], r: &[E4]) -> bool {
        if range.end > self.keys.len()
            || range.is_empty()
            || range.len() > 65536
            || range.len() != alpha.len()
            || self.inputs == 0
            || (if self.outputs == 2 * INTER {
                HIDDEN
            } else {
                self.inputs
            }) != v.len()
            || self.outputs != r.len()
            || alpha
                .as_flattened()
                .iter()
                .any(|&a| !(-127..=127).contains(&a))
        {
            return false;
        }
        let x = &self.x[range.start * self.inputs..range.end * self.inputs];
        let y = &self.y[range.start * self.outputs..range.end * self.outputs];
        let mut residual = [[0i128; 4]; TAU];
        // Routed experts normally occupy one task. Split the router,
        // shared expert and skewed buckets across independent channels.
        // Each coefficient participates in just one field multiplication.
        if alpha.len() >= 512 {
            const STRIP: usize = 256;
            let nx = v.len().div_ceil(STRIP);
            residual = (0..nx + r.len().div_ceil(STRIP))
                .into_par_iter()
                .map(|i| {
                    let mut acc = [[0i128; 4]; TAU];
                    if i < nx {
                        let k = i * STRIP;
                        contract_inputs(
                            &mut acc,
                            &x[k..],
                            self.inputs,
                            alpha,
                            &v[k..(k + STRIP).min(v.len())],
                        );
                    } else {
                        let k = (i - nx) * STRIP;
                        contract(
                            &mut acc,
                            &y[k..],
                            self.outputs,
                            alpha,
                            &r[k..(k + STRIP).min(r.len())],
                            -1,
                        );
                    }
                    acc
                })
                .reduce_with(|mut a, b| {
                    for (x, y) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
                        *x += y;
                    }
                    a
                })
                .unwrap();
        } else {
            contract_inputs(&mut residual, x, self.inputs, alpha, v);
            contract(&mut residual, y, self.outputs, alpha, r, -1);
        }
        residual.into_iter().all(|row| row.map(signed60) == [0; 4])
    }
}

fn contract_inputs(out: &mut [[i128; 4]; TAU], x: &[i8], stride: usize, alpha: &[Row], v: &[E4]) {
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", not(target_os = "macos"))
    ))]
    use spliff_cpu::freivalds::IntegerFold;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    use spliff_prover::accelerate::IntegerFold;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if alpha.len() >= 64 && v.len().is_multiple_of(64) {
        if let Some(fold) = IntegerFold::new(alpha) {
            let mut tile = zeroize::Zeroizing::new([[0i32; TAU]; 64]);
            for (block, coeff) in v.chunks_exact(64).enumerate() {
                fold.bytes(&x[block * 64..], stride, &mut tile);
                add_folded(out, &*tile, coeff, 1);
            }
            return;
        }
    }
    contract(out, x, stride, alpha, v, 1);
}

fn add_folded<T: Copy + Into<i128>>(
    out: &mut [[i128; 4]; TAU],
    folded: &[[T; TAU]],
    coeff: &[E4],
    sign: i128,
) {
    for (z, k) in folded.iter().zip(coeff) {
        for (d, &a) in out.iter_mut().zip(z) {
            let value = a.into() * sign;
            for (limb, &x) in d.iter_mut().zip(&k.0) {
                *limb += value * i128::from(x);
            }
        }
    }
}

// Process small strips of channels so the integer accumulators stay in
// L1. At most 2^16 rows times 127 times 2^27 fits i64. Multiplication
// by a 60-bit limb and summation over < 8192 channels fit signed i128.
fn contract<T: Copy + Into<i32>>(
    out: &mut [[i128; 4]; TAU],
    data: &[T],
    stride: usize,
    alpha: &[Row],
    coeff: &[E4],
    sign: i128,
) {
    const TILE: usize = 64;
    let mut folded = [[0i64; TAU]; TILE];
    for (block, c) in coeff.chunks(TILE).enumerate() {
        folded.fill([0; TAU]);
        for (row, a) in data.chunks(stride).zip(alpha) {
            let a = a.map(i32::from);
            for (dst, &x) in folded.iter_mut().zip(&row[block * TILE..][..c.len()]) {
                let x = x.into();
                for j in 0..TAU {
                    dst[j] += i64::from(x) * i64::from(a[j]);
                }
            }
        }
        add_folded(out, &folded, c, sign);
    }
    folded.zeroize();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_skew_and_shared_have_exact_multiplicity() -> Result<()> {
        let mut scores = vec![i32::MIN; 4096 * EXPERTS];
        scores[255] = i32::MAX;
        let b = Buckets::route(&scores)?;
        assert_eq!(b.winners()[0], [255, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(b.winners()[1], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(b.range(7).len(), 4095);
        assert!(b.range(8).is_empty());
        assert_eq!(b.range(255).len(), 1);
        assert_eq!(b.range(SHARED), 32768..36864);
        let mut seen = vec![0; 4096 * (TOP + 1)];
        for e in 0..=SHARED {
            let calls = &b.calls()[b.range(e)];
            assert!(calls.windows(2).all(|w| w[0].token < w[1].token));
            for c in calls {
                assert_eq!(usize::from(c.expert), e);
                seen[c.token as usize * (TOP + 1) + c.rank as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
        assert!(Buckets::route(&[]).is_err());
        assert!(Buckets::route(&scores[1..]).is_err());
        Ok(())
    }

    #[test]
    fn grouped_links_reject_wrong_keys_inputs_and_cutoff() -> Result<()> {
        let mut scores = vec![0; EXPERTS];
        let b = Buckets::route(&scores)?;
        let keys = [u64::from_le_bytes(b.winners()[0])];
        let x = vec![1; HIDDEN];
        let mut grouped_keys: Vec<_> = b.calls().iter().map(|c| c.key()).collect();
        let mut inputs = vec![1; (HIDDEN + INTER) * (TOP + 1)];
        let output = vec![0; (HIDDEN + 2 * INTER) * (TOP + 1)];
        let check = |scores: &[i32], grouped_keys: &[u64], inputs: &[i8]| {
            let a = Panels::new(&keys, &x, scores)?;
            let b_rows = Panels::new(grouped_keys, inputs, &output)?;
            b.links(&a, &b_rows)
        };
        assert_eq!(
            check(&scores, &grouped_keys, &inputs)?.bindings.len(),
            3 * TOP + 2
        );
        grouped_keys.swap(1, 2);
        assert!(check(&scores, &grouped_keys, &inputs).is_err());
        grouped_keys.swap(1, 2);
        inputs[2] = 0;
        assert!(check(&scores, &grouped_keys, &inputs).is_err());
        inputs[2] = 1;
        scores[254] = 1;
        assert!(check(&scores, &grouped_keys, &inputs).is_err());
        Ok(())
    }

    #[test]
    fn plane_tails_offsets_and_signed_extremes() -> Result<()> {
        const N: usize = 1030;
        let keys: Vec<_> = (0..N)
            .map(|i| (i as u64).wrapping_mul(0xa0a1_a2a3_a4a5_a6a7))
            .collect();
        let x: Vec<_> = (0..N * 2560).map(|i| (i / 2560 + i * 31) as i8).collect();
        let y: Vec<_> = (0..N * 3072)
            .map(|i| [-8388608, 8388607, -1, 0, 1][i % 5])
            .collect();
        let panel = Panels::new(&keys, &x, &y)?;
        for n in [1usize, 31, 32, 33, 63, 64, 65, 513, 1027] {
            let pitch = n.div_ceil(32);
            let mut dst = vec![!0; pitch * panel.spec().num_hints as usize];
            panel.fill_batch(3, n, &mut [], &mut dst);
            let read = |row: usize, start: usize, width: usize| -> u64 {
                (0..width)
                    .map(|j| u64::from(dst[(start + j) * pitch + row / 32] >> (row % 32) & 1) << j)
                    .sum()
            };
            for row in 0..n {
                assert_eq!(read(row, 0, 64), keys[row + 3]);
                for j in [0, 7, 8, 2047, 2559] {
                    assert_eq!(read(row, 64 + j * 8, 8) as i8, x[(row + 3) * 2560 + j]);
                }
                for j in [0, 1, 2, 1023, 1024, 2048, 3071] {
                    assert_eq!(
                        (read(row, 64 + 8 * 2560 + j * 24, 24) as i32) << 8 >> 8,
                        y[(row + 3) * 3072 + j]
                    );
                }
            }
            if n % 32 != 0 {
                assert!(dst
                    .chunks_exact(pitch)
                    .all(|p| p[pitch - 1] >> (n % 32) == 0));
            }
        }
        Ok(())
    }

    #[test]
    fn signed_input_folds_match_integer_residual() {
        let v: Vec<_> = (0..HIDDEN)
            .map(|i| E4([i as u64, 7, 0, spliff_core::P60 - 1]))
            .collect();
        for k in [63, 64, 129, 1024] {
            let x: Vec<_> = (0..HIDDEN * k)
                .map(|i| (i * 79 + i / HIDDEN) as i8)
                .collect();
            let alpha: Vec<Row> = (0..k)
                .map(|i| std::array::from_fn(|j| ((i * 31 + j) % 255) as i16 - 127))
                .collect();
            let mut got = [[0; 4]; TAU];
            let mut want = got;
            contract_inputs(&mut got, &x, HIDDEN, &alpha, &v);
            contract(&mut want, &x, HIDDEN, &alpha, &v, 1);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn shared_bucket_checks_last_channel_and_unaligned_start() -> Result<()> {
        let n = 514;
        let (inputs, outputs) = (HIDDEN + INTER, HIDDEN + 2 * INTER);
        let keys = vec![0; n];
        let mut x = vec![0; n * inputs];
        let mut y = vec![0; n * outputs];
        let mut alpha = vec![[0; TAU]; n - 1];
        let mut r = vec![E4::ZERO; outputs];
        let mut v = vec![E4::ZERO; inputs];
        r[outputs - 1] = E4([1, 3, 5, 7]);
        v[inputs - 1] = r[outputs - 1].scale(signed60(-7));
        x[n * inputs - 1] = -128;
        y[n * outputs - 1] = 896;
        alpha[n - 2][TAU - 1] = -127;
        let check = |y: &[i32]| -> Result<bool> {
            Ok(Panels::new(&keys, &x, y)?.check_bucket(1..n, &alpha, &v, &r))
        };
        assert!(check(&y)?);
        y[n * outputs - 1] += 1;
        assert!(!check(&y)?);
        Ok(())
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn signed_byte_strips_match_integer_contraction() {
        let v: Vec<_> = (0..64)
            .map(|i| E4([spliff_core::P60 - 1, i, 0, 12345]))
            .collect();
        for n in [64, 65, 513] {
            let alpha: Vec<Row> = (0..n)
                .map(|i| std::array::from_fn(|j| ((i + 47 * j) % 255) as i16 - 127))
                .collect();
            let x: Vec<_> = (0..n * 67).map(|i| (i * 37) as i8).collect();
            let mut got = [[0; 4]; TAU];
            let mut want = got;
            contract_inputs(&mut got, &x[3..], 67, &alpha, &v);
            contract(&mut want, &x[3..], 67, &alpha, &v, 1);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn projection_detects_corrupted_last_challenge() -> Result<()> {
        let x = vec![-128; 2 * HIDDEN];
        let mut y = vec![0; 2 * EXPERTS];
        y[0] = 1024;
        y[EXPERTS] = 1024;
        let mut alpha = [[0; TAU]; 2];
        alpha[1][TAU - 1] = -127;
        let mut r = vec![E4::ZERO; EXPERTS];
        r[0] = E4([3, 7, 131, 2057]);
        let mut v = vec![E4::ZERO; HIDDEN];
        v[0] = r[0].scale(signed60(-8));
        let check = |y: &[i32]| -> Result<bool> {
            Ok(Panels::new(&[0, 1], &x, y)?.check_bucket(0..2, &alpha, &v, &r))
        };
        assert!(check(&y)?);
        y[EXPERTS] += 1;
        assert!(!check(&y)?);
        y[0] = 1 << 23;
        assert!(check(&y).is_err());
        Ok(())
    }
}

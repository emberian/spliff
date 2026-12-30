//! PM60 terminal opening. Key columns and linear maps are in slot order.
//! Rounding, the response norm and signed challenge bounds use coefficients.
use crate::sumcheck::{Rows, Targets};
use alloc::vec::Vec;
use spliff_core::wire::TieRings;
pub use spliff_core::TerminalProfile;
use spliff_core::{
    codec::{expand_root, split_hint, unpack_lift, use_hint},
    field::*,
    transcript::{BEGIN_DOMAIN, NONCE_DOMAIN},
    SpliffProof, Transcript,
};

/// Reserve columns for the largest profile, including dedicated Libra pads and the identity block.
pub const BLIND: usize = 128 + PM60_RANK;

/// Expand by input column so a single prefix serves any smaller dimension.
/// The last RANK columns form the identity (the error part of the mask).
pub fn expand(digest: &[u8; 32], cols: usize) -> Vec<Ring60> {
    let mut reader = blake3::Hasher::new_keyed(digest)
        .update(b"spliff/pm60/terminal-key/v2")
        .finalize_xof();
    let mut buf = [0; 8192];
    let mut pos = buf.len();
    let mut key = alloc::vec![[0;PM60_D];cols*PM60_RANK];
    for c in 0..cols {
        for row in 0..PM60_RANK {
            for x in &mut key[row * cols + c] {
                loop {
                    if pos == buf.len() {
                        reader.fill(&mut buf);
                        pos = 0;
                    }
                    let v =
                        u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) & ((1 << 60) - 1);
                    pos += 8;
                    if v < P60 {
                        *x = v;
                        break;
                    }
                }
            }
        }
    }
    key
}

/// The terminal matrix owns its optional spectra. Reading slots costs
/// nothing extra. The first mutable borrow discards all spectra before
/// exposing the vector, so subsequent products use the updated rows.
pub struct TerminalKey {
    slots: Vec<Ring60>,
    prepared: crate::LazyKey<Spectra>,
}

// A direct proof uses only a prefix of the 384-column key. Populate
// spectra in 64-column blocks (1.5 MiB each) as wider openings arrive.
const BLOCK: usize = 64;

enum Spectra {
    #[cfg(not(target_family = "wasm"))]
    Short(crate::prepared::Prepared),
    Blocks(Vec<crate::LazyKey<Vec<ntt16::Spectrum>>>),
}

impl Spectra {
    fn new(slots: &[Ring60]) -> Self {
        let stride = slots.len() / PM60_RANK;
        // Reuse the native PCS implementation for standalone keys that
        // fit in one block and hence within its 96-column limit.
        #[cfg(not(target_family = "wasm"))]
        if stride <= BLOCK {
            if let Some(key) = crate::prepared::Prepared::new(slots) {
                return Self::Short(key);
            }
        }
        Self::Blocks(
            (0..stride.div_ceil(BLOCK))
                .map(|_| crate::LazyKey::new())
                .collect(),
        )
    }

    fn response(
        &self,
        slots: &[Ring60],
        stride: usize,
        z: &[Ring60],
    ) -> Option<Vec<ntt16::Spectrum>> {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Self::Short(key) => key.response(z),
            Self::Blocks(blocks) => {
                for (j, cell) in blocks[..z.len().div_ceil(BLOCK)].iter().enumerate() {
                    // Keep initialization sequential, even on a Rayon worker.
                    cell.get_or_init(|| {
                        let start = j * BLOCK;
                        let end = (start + BLOCK).min(stride);
                        let mut rows = Vec::with_capacity(PM60_RANK * (end - start));
                        for row in slots.chunks_exact(stride) {
                            rows.extend(row[start..end].iter().map(ntt16::forward));
                        }
                        rows
                    });
                }
                Some(z.iter().map(ntt16::forward).collect())
            }
        }
    }

    fn product(&self, i: usize, input: &[ntt16::Spectrum]) -> Ring60 {
        match self {
            #[cfg(not(target_family = "wasm"))]
            Self::Short(key) => key.product(i, input),
            Self::Blocks(blocks) => {
                ntt16::dot(blocks.iter().zip(input.chunks(BLOCK)).map(|(cell, z)| {
                    let rows = cell.get().unwrap();
                    let start = i * (rows.len() / PM60_RANK);
                    (&rows[start..start + z.len()], z)
                }))
            }
        }
    }
}

impl From<Vec<Ring60>> for TerminalKey {
    fn from(slots: Vec<Ring60>) -> Self {
        Self {
            prepared: crate::LazyKey::new(),
            slots,
        }
    }
}

impl core::ops::Deref for TerminalKey {
    type Target = Vec<Ring60>;
    fn deref(&self) -> &Self::Target {
        &self.slots
    }
}

impl core::ops::DerefMut for TerminalKey {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.prepared.take();
        &mut self.slots
    }
}

impl TerminalKey {
    /// Map a full witness or mask, reusing the verifier's spectra.
    pub fn map(&self, secret: &[Ring60], rank: usize) -> Option<Vec<Ring60>> {
        Matrix::from(self).map(secret, rank)
    }
}

/// Map a full witness (or the initial mask) including the identity block.
pub fn map<'a>(key: impl Into<Matrix<'a>>, secret: &[Ring60], rank: usize) -> Option<Vec<Ring60>> {
    key.into().map(secret, rank)
}

/// The constant coefficient of the negacyclic product with the adjoint
/// is the scalar dot product.
pub fn adjoint(coeff: &[u64]) -> Vec<Ring60> {
    coeff
        .chunks(PM60_D)
        .map(|a| {
            let mut r = [0; PM60_D];
            r[0] = a[0];
            for j in 1..a.len() {
                r[PM60_D - j] = sub60(0, a[j]);
            }
            transform_ring60(&mut r, false);
            r
        })
        .collect()
}

pub fn begin(p: &SpliffProof) -> Transcript {
    let mut tr = Transcript::new(&BEGIN_DOMAIN, &p.vk_digest);
    tr.absorb_bytes(b"profile", &[p.profile as u8, p.columns]);
    tr.absorb_bytes(b"statement", &p.statement_digest);
    tr.absorb_u64(p.tables.len() as u64);
    for t in &p.tables {
        tr.absorb_u64(t.table_idx as u64);
        tr.absorb_u64(t.active_rows);
        tr.absorb_u64(t.num_panels as u64);
        tr.absorb_u64(t.pack_rows as u64);
        tr.absorb_bytes(b"stage1", &t.stage1_digest);
    }
    tr.absorb_rings(b"root", &p.root_commitment);
    if p.columns == 2 || p.columns == 4 {
        tr.absorb_rings(
            b"second-root",
            p.cascade_commitments
                .get(..p.profile.rank())
                .unwrap_or_default(),
        );
    }
    tr
}

pub fn nonce(anchor: &[u8; 32], high: &[Ring60], tie: &TieRings) -> [u8; 32] {
    let mut tr = Transcript::new(&NONCE_DOMAIN, anchor);
    tr.absorb_rings(b"schnorr-high", high);
    tr.absorb_rings(b"schnorr-tie", tie);
    tr.squeeze_digest(b"challenge")
}

mod operator;
pub use operator::operator_bound;

pub fn compact_operator_bound(c: &[i8; PM60_D]) -> bool {
    operator_bound(c, 80)
}

pub fn profile_operator_bound(profile: TerminalProfile, c: &[i8; PM60_D]) -> bool {
    operator_bound(
        c,
        if profile == TerminalProfile::CompactZk {
            80
        } else {
            160
        },
    )
}

pub fn subtract_product(mut y: Ring60, c: &Ring60, t: &Ring60) -> Ring60 {
    let ct = inner60(core::slice::from_ref(t), core::slice::from_ref(c));
    for (a, b) in y.iter_mut().zip(ct) {
        *a = sub60(*a, b);
    }
    y
}

/// Borrowed terminal matrix. Passing a TerminalKey preserves its cache,
/// while callers with only slot slices can still use the same operations.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    slots: &'a [Ring60],
    prepared: Option<&'a crate::LazyKey<Spectra>>,
}

impl<'a> From<&'a crate::VerifierKey> for Matrix<'a> {
    fn from(key: &'a crate::VerifierKey) -> Self {
        (&key.terminal_key_slots).into()
    }
}

impl<'a> From<&'a TerminalKey> for Matrix<'a> {
    fn from(key: &'a TerminalKey) -> Self {
        Self {
            slots: &key.slots,
            prepared: Some(&key.prepared),
        }
    }
}

impl<'a> From<&'a [Ring60]> for Matrix<'a> {
    fn from(slots: &'a [Ring60]) -> Self {
        Self {
            slots,
            prepared: None,
        }
    }
}

impl<'a, const N: usize> From<&'a [Ring60; N]> for Matrix<'a> {
    fn from(slots: &'a [Ring60; N]) -> Self {
        slots.as_slice().into()
    }
}

impl<'a> From<&'a Vec<Ring60>> for Matrix<'a> {
    fn from(slots: &'a Vec<Ring60>) -> Self {
        slots.as_slice().into()
    }
}

impl<'a> Matrix<'a> {
    // Transform z once. The returned closure shares the transformed
    // input across all rank rows, including Rayon workers on verification.
    fn products(self, z: &'a [Ring60], rank: usize) -> Option<impl Fn(usize) -> Ring60 + 'a> {
        let stride = self.slots.len() / PM60_RANK;
        if stride == 0
            || self.slots.len() != stride * PM60_RANK
            || z.len() > stride
            || rank > PM60_RANK
        {
            return None;
        }
        let prepared = self.prepared.filter(|_| !z.is_empty()).and_then(|cell| {
            let k = cell.get_or_init(|| Spectra::new(self.slots));
            k.response(self.slots, stride, z).map(|input| (k, input))
        });
        Some(move |i| {
            if let Some((k, input)) = &prepared {
                return k.product(i, input);
            }
            inner60(&self.slots[i * stride..i * stride + z.len()], z)
        })
    }

    fn map(self, secret: &[Ring60], rank: usize) -> Option<Vec<Ring60>> {
        let (x, errors) = secret.split_at(secret.len().checked_sub(rank)?);
        let product = self.products(x, rank)?;
        Some(
            errors
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let mut y = product(i);
                    for (a, &b) in y.iter_mut().zip(e) {
                        *a = add60(*a, b);
                    }
                    y
                })
                .collect(),
        )
    }
}

/// A z1 - c T1 2^18 in coefficient order, excluding the exact tie row.
pub fn hint_base<'a>(
    key: impl Into<Matrix<'a>>,
    z: &[Ring60],
    root: &[Ring60],
    c: &Ring60,
) -> Option<Vec<Ring60>> {
    recover_rows(key.into(), z, root, c)
}

fn recover_rows(key: Matrix<'_>, z: &[Ring60], root: &[Ring60], c: &Ring60) -> Option<Vec<Ring60>> {
    let product = key.products(z, root.len())?;
    let recover = |(i, t): (usize, &Ring60)| {
        let mut v = subtract_product(product(i), c, t);
        transform_ring60(&mut v, true);
        v
    };
    // Keep short responses and single-worker pools on the serial path.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        use rayon::prelude::*;
        if z.len() >= 128 && rayon::current_num_threads() > 1 {
            return Some(
                root.par_iter()
                    .enumerate()
                    .with_min_len(3)
                    .map(recover)
                    .collect(),
            );
        }
    }
    Some(root.iter().enumerate().map(recover).collect())
}

pub fn check_constants(ties: &TieRings, rhs: Targets) -> Option<()> {
    for (tie, target) in ties.iter().zip(rhs) {
        // The inverse transform averages the constants of the eight slots.
        let sum = tie.iter().step_by(8).copied().fold(0, add60);
        if sum != mul60(8, target) {
            return None;
        }
    }
    Some(())
}

pub fn verify<'a>(
    key: impl Into<Matrix<'a>>,
    p: &SpliffProof,
    tr: Transcript,
    linear: &Rows,
    rhs: Targets,
) -> Option<()> {
    verify_direct(key.into(), p, tr, linear, rhs)
}

pub(crate) fn verify_direct(
    key: Matrix<'_>,
    p: &SpliffProof,
    tr: Transcript,
    linear: &Rows,
    rhs: Targets,
) -> Option<()> {
    check_constants(&p.linear_tie_rings, rhs)?;
    let root: Vec<_> = p.root_commitment.iter().map(expand_root).collect();
    verify_opening(key, p, tr, linear, &root, &p.linear_tie_rings)
}

/// Optional factored `A_inner * v` leaf contribution added directly to each terminal tie check
/// (`24` contiguous `inner60`s instead of `3 * 448` strided `inner60(len=12)`s — `34x` faster!).
pub(crate) struct LeafAExtra<'a> {
    pub pcs_key: &'a crate::pcs::PcsKey,
    pub adj_v: [[Ring60; crate::pcs::PCS_RANK]; spliff_core::wire::TIES],
    pub s_leaf: usize,
    pub col_rings: usize,
    pub c_hop: Option<Ring60>,
}

pub(crate) fn verify_opening<'a>(
    key: impl Into<Matrix<'a>>,
    p: &SpliffProof,
    tr: Transcript,
    linear: &Rows,
    root: &[Ring60],
    tie: &TieRings,
) -> Option<()> {
    verify_opening_extra(key, p, tr, linear, root, tie, None)
}

pub(crate) fn verify_opening_extra<'a>(
    key: impl Into<Matrix<'a>>,
    p: &SpliffProof,
    tr: Transcript,
    linear: &Rows,
    root: &[Ring60],
    tie: &TieRings,
    extra: Option<&LeafAExtra<'_>>,
) -> Option<()> {
    verify_and_summarize(key, p, tr, linear, root, tie, extra, None)
}

/// Checked response including the implicit error in the identity block.
#[derive(Default)]
pub struct OpeningSummary {
    /// Signed coefficients of the masked response followed by the
    /// reconstructed error. These are derivable from the public proof.
    pub response: Vec<i64>,
    /// Exact [A I] image, in slot order.
    pub target: Vec<Ring60>,
    pub target_digest: [u8; 32],
    pub norm_sq: u128,
    pub bound_sq: u128,
    pub max_abs: u64,
}

pub(crate) fn verify_and_summarize<'a>(
    key: impl Into<Matrix<'a>>,
    p: &SpliffProof,
    mut tr: Transcript,
    linear: &Rows,
    root: &[Ring60],
    tie: &TieRings,
    extra: Option<&LeafAExtra<'_>>,
    summary: Option<&mut OpeningSummary>,
) -> Option<()> {
    let key = key.into();
    let profile = p.profile;
    let rank = profile.rank();
    let width = linear[0].len();
    if linear.iter().any(|row| row.len() != width)
        || root.len() != rank
        || width <= profile.secret_rings()
        || width > key.slots.len() / PM60_RANK
    {
        return None;
    }
    tr.absorb_rings(b"linear", tie);
    let anchor = tr.squeeze_digest(b"terminal");
    let (lift, bytes) = unpack_lift(profile, &p.schnorr_digest, &p.rice_response)?;
    if !profile_operator_bound(profile, &lift) {
        return None;
    }
    let (hint, bytes) = split_hint(bytes, rank)?;
    let k = profile.rice(p.columns);
    let count = width * PM60_D;
    // The Rice profiles use k <= 30. Widen after computing the scale
    // to avoid lowering a variable 128-bit shift to a Wasm runtime call.
    let bound = wide_mul(
        (2 * (width + rank) * PM60_D) as u64,
        1u64.checked_shl(2 * k)?,
    );
    let (z, norm) = spliff_core::codec::rice_unpack_with_norm(bytes, count, k, 12i64 << k, bound)?;
    let v: Vec<_> = z.chunks_exact(PM60_D).map(slots60).collect();
    let c = slots60(&lift.map(i64::from));
    let mut high = recover_rows(key, &v, root, &c)?;
    let base = summary.as_ref().map(|_| high.clone());
    let norm_sq = norm + use_hint(&mut high, hint, k + 2)?;
    if norm_sq > bound {
        return None;
    }
    // Optional factored `A_inner` leaf projection: `y_k = y1_k + c_hop * y0_k` computed ONCE across all 3 ties!
    let extra_y: Option<[Ring60; crate::pcs::PCS_RANK]> = extra.map(|ex| {
        let compute_row = |k_row: usize| -> Ring60 {
            let row = &ex.pcs_key.inner[k_row * crate::pcs::PCS_BLOCK..];
            if let Some(ch) = ex.c_hop {
                let c0 = ex.col_rings.min(ex.s_leaf);
                let c1 = ex.s_leaf.saturating_sub(ex.col_rings);
                let y0 = inner60(&row[..c0], &v[..c0]);
                let y1 = if c1 > 0 {
                    inner60(&row[ex.col_rings..ex.col_rings + c1], &v[..c1])
                } else {
                    [0; PM60_D]
                };
                crate::hop::add_product(&y1, &ch, &y0)
            } else {
                inner60(&row[..ex.s_leaf], &v[..ex.s_leaf])
            }
        };
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        {
            use rayon::prelude::*;
            if rayon::current_num_threads() > 1 {
                let rows: Vec<Ring60> = (0..crate::pcs::PCS_RANK)
                    .into_par_iter()
                    .map(compute_row)
                    .collect();
                return rows.try_into().unwrap();
            }
        }
        core::array::from_fn(compute_row)
    });
    // The public projection can leave a long suffix of the mask bank
    // unused. Trim only identically zero rings, independent of the response.
    let tie = core::array::from_fn(|j| {
        let n = linear[j]
            .iter()
            .rposition(|r| *r != [0; PM60_D])
            .map_or(0, |i| i + 1);
        let mut prod = inner60(&linear[j][..n], &v[..n]);
        if let (Some(ex), Some(yk)) = (extra, &extra_y) {
            let a_part = inner60(&ex.adj_v[j], yk);
            for i in 0..PM60_D {
                prod[i] = add60(prod[i], a_part[i]);
            }
        }
        subtract_product(prod, &c, &tie[j])
    });
    if nonce(&anchor, &high, &tie) != p.schnorr_digest {
        return None;
    }
    if let (Some(out), Some(base)) = (summary, base) {
        // e = 2^drop high - (A z1 - c T). Hence [A I](z1,e) =
        // 2^drop high + c T. Hash the canonical slots in little-endian
        // order. The hint alone does not determine high.
        let mut h = blake3::Hasher::new();
        let mut max_abs = z.iter().map(|x| x.unsigned_abs()).max()?;
        let mut response = z;
        response.reserve(rank * PM60_D);
        let mut target = Vec::with_capacity(rank);
        for ((w, v), t) in high.iter().zip(base).zip(root) {
            let mut y = w.map(|x| x << (k + 2));
            for (&a, b) in y.iter().zip(v) {
                let err = spliff_core::codec::centered(sub60(a, b));
                response.push(err);
                max_abs = max_abs.max(err.unsigned_abs());
            }
            transform_ring60(&mut y, false);
            let image = crate::hop::add_product(&y, &c, t);
            target.push(image);
            let encoded = image.map(u64::to_le_bytes);
            h.update(encoded.as_flattened());
        }
        *out = OpeningSummary {
            response,
            target,
            target_digest: *h.finalize().as_bytes(),
            norm_sq,
            bound_sq: bound,
            max_abs,
        };
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn hint_rows_match_across_thread_counts() {
        let key = TerminalKey::from(expand(&[12; 32], 256));
        let z = expand(&[13; 32], 12);
        let root = expand(&[14; 32], 1);
        let [single, multi] = [1, 4].map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        });
        for cols in [127, 128, 256] {
            for rank in [22, PM60_RANK] {
                let recover = || hint_base(&key, &z[..cols], &root[..rank], &z[0]).unwrap();
                assert_eq!(single.install(recover), multi.install(recover));
            }
        }
    }

    #[test]
    fn terminal_ntt16_matrices_1000() {
        let mut rng = blake3::Hasher::new_keyed(&[16; 32]).finalize_xof();
        let mut random = |cols| {
            let mut seed = [0; 32];
            rng.fill(&mut seed);
            expand(&seed, cols)
        };
        for case in 0..1000 {
            // Two independent matrices of every width for each deployed rank.
            let rank = if case / 250 % 2 == 0 { 22 } else { PM60_RANK };
            let cols = case % 250 + 1;
            let stride = (cols + case % 3).max(BLOCK + 1);
            let mut slots = random(stride);
            let mut v = random(cols.div_ceil(PM60_RANK));
            v.resize(cols, [0; PM60_D]);
            slots[(case % rank) * stride][..3].copy_from_slice(&[0, 1, P60 - 1]);
            v[cols - 1][61..].copy_from_slice(&[P60 - 1, 1, 0]);
            let key = TerminalKey::from(slots);
            let products = Matrix::from(&key).products(&v, rank).unwrap();
            assert!(key.prepared.get().is_some());
            for (i, row) in key.chunks_exact(stride).take(rank).enumerate() {
                assert_eq!(
                    products(i),
                    inner60(&row[..cols], &v),
                    "case {case}, row {i}"
                );
            }
        }
    }

    #[test]
    fn terminal_ntt16_boundary_and_invalidation() {
        // All 128 evaluations equal P-1. The 256th product nearly fills u128.
        let minus_one = core::array::from_fn(|i| if i % 8 == 0 { P60 - 1 } else { 0 });
        let stride = ntt16::MAX_COLUMNS + 1;
        let mut key = TerminalKey::from(alloc::vec![minus_one; stride * PM60_RANK]);
        let v = alloc::vec![minus_one; stride + PM60_RANK];
        assert!(key.prepared.get().is_none());
        for n in [0, 1, 63, 64, 65, 96, 97, 255, 256, 257] {
            let secret = &v[..n + PM60_RANK];
            assert_eq!(
                key.map(secret, PM60_RANK),
                map(key.as_slice(), secret, PM60_RANK)
            );
            match key.prepared.get() {
                None => assert_eq!(n, 0),
                Some(Spectra::Blocks(blocks)) => {
                    for (i, cell) in blocks.iter().enumerate() {
                        assert_eq!(cell.get().is_some(), i * BLOCK < n);
                    }
                }
                #[cfg(not(target_family = "wasm"))]
                Some(Spectra::Short(_)) => panic!("wide key used the short layout"),
            }
        }
        let root = &v[..PM60_RANK];
        let before = hint_base(&key, &v[..256], root, &minus_one).unwrap();
        key[255][63] = P60 - 1;
        assert!(key.prepared.get().is_none());
        let after = hint_base(&key, &v[..256], root, &minus_one).unwrap();
        assert_ne!(before, after);
        assert_eq!(
            Some(after),
            hint_base(key.as_slice(), &v[..256], root, &minus_one)
        );
    }
}

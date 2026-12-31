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

/// Expand the non-identity columns in column order, stored by row.
/// Smaller widths use a prefix of each row. The error block is implicit.
pub fn expand(digest: &[u8; 32], cols: usize) -> Vec<Ring60> {
    expand_matrix(
        digest,
        b"spliff/pm60/terminal-key/v2",
        PM60_RANK,
        cols,
        &[],
        0,
    )
    .0
}

/// Resume after a previously expanded column prefix. The cursor counts all
/// XOF bytes consumed, including rejected candidates. Edited prefix slots
/// are copied verbatim and never change the suffix's position in the stream.
pub(crate) fn expand_matrix(
    digest: &[u8; 32],
    domain: &[u8],
    rank: usize,
    cols: usize,
    prefix: &[Ring60],
    mut offset: u64,
) -> (Vec<Ring60>, u64) {
    let _span = crate::profile::Span::new("expand_slots");
    let mut reader = blake3::Hasher::new_keyed(digest)
        .update(domain)
        .finalize_xof();
    reader.set_position(offset);
    let len = cols.checked_mul(rank).expect("matrix size overflow");
    let mut key = alloc::vec![[0; PM60_D]; len];
    let start = prefix.len() / rank;
    if start != 0 {
        for (row, src) in key.chunks_exact_mut(cols).zip(prefix.chunks_exact(start)) {
            row[..start].copy_from_slice(src);
        }
    }
    let mut buf = [0; 8192];
    let mut pos = buf.len();
    for c in start..cols {
        for row in 0..rank {
            let dst = &mut key[row * cols + c];
            if pos == buf.len() {
                reader.fill(&mut buf);
                pos = 0;
            }
            // A full ring almost always passes. Decode regular chunks
            // together, falling back at the original cursor on rejection.
            if let Some(bytes) = buf.get(pos..pos + 8 * PM60_D) {
                let mut rejected = false;
                for (x, &b) in dst.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    *x = u64::from_le_bytes(b) & ((1 << 60) - 1);
                    rejected |= *x >= P60;
                }
                if !rejected {
                    pos += 8 * PM60_D;
                    offset += 8 * PM60_D as u64;
                    continue;
                }
            }
            for x in dst {
                loop {
                    if pos == buf.len() {
                        reader.fill(&mut buf);
                        pos = 0;
                    }
                    let v =
                        u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) & ((1 << 60) - 1);
                    pos += 8;
                    offset += 8;
                    if v < P60 {
                        *x = v;
                        break;
                    }
                }
            }
        }
    }
    (key, offset)
}

#[test]
fn resumed_expansion_preserves_prefix_edits_and_stream_position() {
    let expand =
        |width, prefix: &[Ring60], pos| expand_matrix(&[27; 32], b"test", 3, width, prefix, pos);
    let (mut full, end) = expand(43, &[], 0);
    let (mut prefix, pos) = expand(7, &[], 0);
    prefix[7 + 2] = [42; PM60_D];
    full[43 + 2] = [42; PM60_D];
    assert_eq!(expand(43, &prefix, pos), (full, end));
}

/// The terminal matrix owns its optional spectra. Reading slots costs
/// nothing extra. The first mutable borrow discards all spectra before
/// exposing the vector, so subsequent products use the updated rows.
pub struct TerminalKey {
    slots: Vec<Ring60>,
    prepared: crate::LazyKey<Spectra>,
}

// A direct proof uses only a prefix of the expanded key. Populate
// spectra in 64-column blocks as wider openings arrive.
const BLOCK: usize = 64;

struct Spectra {
    blocks: Vec<crate::LazyKey<Vec<ntt16::Spectrum>>>,
}

impl Spectra {
    fn new(stride: usize) -> Self {
        Self {
            blocks: (0..stride.div_ceil(BLOCK))
                .map(|_| crate::LazyKey::new())
                .collect(),
        }
    }

    fn prepare(&self, slots: &[Ring60], stride: usize, cols: usize) {
        for (j, cell) in self.blocks[..cols.div_ceil(BLOCK)].iter().enumerate() {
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
    }

    fn product(&self, i: usize, input: &[ntt16::Spectrum]) -> Ring60 {
        ntt16::dot(self.blocks.iter().zip(input.chunks(BLOCK)).map(|(cell, z)| {
            let rows = cell.get().unwrap();
            let start = i * (rows.len() / PM60_RANK);
            (&rows[start..start + z.len()], z)
        }))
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
    pub(crate) fn prepare_spectra(&self, cols: usize) {
        let stride = self.slots.len() / PM60_RANK;
        self.prepared
            .get_or_init(|| Spectra::new(stride))
            .prepare(&self.slots, stride, cols);
    }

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
    coeff.chunks(PM60_D).map(adjoint_ring).collect()
}

pub(crate) fn adjoint_ring(a: &[u64]) -> Ring60 {
    let mut r = [0; PM60_D];
    r[0] = a[0];
    for j in 1..a.len() {
        r[PM60_D - j] = sub60(0, a[j]);
    }
    transform_ring60(&mut r, false);
    r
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

/// Operator bound on the lift for the three-party tag. Its parties retry
/// in public above it, and their rejection widths rely on it.
pub const CO_SPLIFF_OPERATOR: i128 = 24;

pub const CO_SPLIFF_DATA_BITS: usize = 26;
pub const CO_SPLIFF_BETA: i64 = 2 * PM60_D as i64;

/// The predicate covers every coefficient of the data rings, including padding.
pub fn co_spliff_in_box(data: &[i64]) -> bool {
    let radius = (1i64 << (CO_SPLIFF_DATA_BITS - 1)) - CO_SPLIFF_BETA;
    data.iter().all(|&v| (-radius..radius).contains(&v))
}

pub fn profile_operator_bound(profile: TerminalProfile, c: &[i8; PM60_D]) -> bool {
    operator_bound(
        c,
        match profile {
            TerminalProfile::CompactZk => 80,
            TerminalProfile::CoSpliffZk => CO_SPLIFF_OPERATOR,
            _ => 160,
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

// Native callers also use this path for witnesses and masks.
#[cfg(not(target_family = "wasm"))]
type Input = zeroize::Zeroizing<Vec<ntt16::Spectrum>>;
#[cfg(target_family = "wasm")]
type Input = Vec<ntt16::Spectrum>;

enum Products<'a> {
    Prepared(&'a Spectra, Input),
    Slots(&'a [Ring60], usize, &'a [Ring60]),
}

impl Products<'_> {
    fn row(&self, i: usize) -> Ring60 {
        match *self {
            Self::Prepared(k, ref input) => k.product(i, input),
            Self::Slots(key, stride, z) => inner60(&key[i * stride..i * stride + z.len()], z),
        }
    }
}

impl<'a> Matrix<'a> {
    // The terminal and the factored PCS leaf share one transform of z.
    fn products(self, z: &'a [Ring60], rank: usize) -> Option<Products<'a>> {
        let stride = self.slots.len() / PM60_RANK;
        if stride == 0
            || self.slots.len() != stride * PM60_RANK
            || z.len() > stride
            || rank > PM60_RANK
        {
            return None;
        }
        if let Some(cell) = self.prepared.filter(|_| !z.is_empty()) {
            let k = cell.get_or_init(|| Spectra::new(stride));
            k.prepare(self.slots, stride, z.len());
            let input: Vec<_> = z.iter().map(ntt16::forward).collect();
            Some(Products::Prepared(k, input.into()))
        } else {
            Some(Products::Slots(self.slots, stride, z))
        }
    }

    fn map(self, secret: &[Ring60], rank: usize) -> Option<Vec<Ring60>> {
        let (x, errors) = secret.split_at(secret.len().checked_sub(rank)?);
        let product = self.products(x, rank)?;
        Some(
            errors
                .iter()
                .enumerate()
                .map(|(i, e)| {
                    let mut y = product.row(i);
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
    let products = key.into().products(z, root.len())?;
    Some(recover_rows(&products, z.len(), root, c))
}

fn recover_rows(products: &Products<'_>, _width: usize, root: &[Ring60], c: &Ring60) -> Vec<Ring60> {
    let recover = |(i, t): (usize, &Ring60)| {
        let mut v = subtract_product(products.row(i), c, t);
        transform_ring60(&mut v, true);
        v
    };
    // Keep short responses and single-worker pools on the serial path.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    {
        use rayon::prelude::*;
        if _width >= 128 && rayon::current_num_threads() > 1 {
            return root
                .par_iter()
                .enumerate()
                .with_min_len(3)
                .map(recover)
                .collect();
        }
    }
    root.iter().enumerate().map(recover).collect()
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
    verify_direct(key.into(), p, tr, linear, rhs, None)
}

pub(crate) fn verify_direct<'a>(
    key: impl Into<Matrix<'a>>,
    p: &SpliffProof,
    tr: Transcript,
    linear: &Rows,
    rhs: Targets,
    summary: Option<&mut OpeningSummary>,
) -> Option<()> {
    check_constants(&p.linear_tie_rings, rhs)?;
    let root: Vec<_> = p.root_commitment.iter().map(expand_root).collect();
    verify_and_summarize(key, p, tr, linear, &root, &p.linear_tie_rings, None, summary)
}

/// Share one product of the inner matrix and the leaf across all ties.
pub(crate) struct LeafAExtra<'a> {
    pub vk: &'a crate::VerifierKey,
    pub adj_v: [[Ring60; crate::pcs::PCS_RANK]; spliff_core::wire::TIES],
    pub s_leaf: usize,
}

/// Checked response including the implicit error in the identity block.
#[derive(Default)]
pub struct OpeningSummary {
    /// Public inputs to the final nonce hash, for independent replay.
    /// Captured only after the prover-supplied digest has matched.
    #[cfg(feature = "folded-profile")]
    pub nonce_inputs: Option<([u8; 32], TieRings)>,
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
        || width <= crate::sumcheck::bank_width(profile, 0, false)
        || width > key.slots.len() / PM60_RANK
    {
        return None;
    }
    tr.absorb_rings(b"linear", tie);
    let anchor = tr.squeeze_digest(b"terminal");
    let mut timer = crate::profile::Span::new("terminal_decode");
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
    if profile == TerminalProfile::CoSpliffZk {
        let rounds = p.sumcheck_rounds.len().checked_sub(1)?;
        let bank = crate::sumcheck::bank_width(profile, rounds, false);
        let data = width.checked_sub(bank)?.checked_mul(PM60_D)?;
        if data == 0 || !co_spliff_in_box(z.get(..data)?) {
            return None;
        }
    }
    timer.next("terminal_transform");
    let v: Vec<_> = z.chunks_exact(PM60_D).map(slots60).collect();
    let c = slots60(&lift.map(i64::from));
    let products = key.products(&v, rank)?;
    timer.next("terminal_matrix");
    let mut high = recover_rows(&products, width, root, &c);
    let base = summary.as_ref().map(|_| high.clone());
    let norm_sq = norm + use_hint(&mut high, hint, k + 2)?;
    if norm_sq > bound {
        return None;
    }
    timer.next("terminal_leaf");
    // Compute the factored leaf contribution once for all three ties.
    let extra_y: Option<[Ring60; crate::pcs::PCS_RANK]> = extra.map(|ex| {
        let prepared = match &products {
            Products::Prepared(_, input) => {
                let (key, stride) = ex.vk.leaf_spectra();
                Some((key, stride, &input[..ex.s_leaf]))
            }
            Products::Slots(..) => None,
        };
        let compute_row = |k_row: usize| -> Ring60 {
            if let Some((key, stride, input)) = prepared {
                let offset = k_row * stride;
                return ntt16::dot(core::iter::once((&key[offset..offset + ex.s_leaf], input)));
            }
            let row = &ex.vk.pcs_key().inner[k_row * crate::pcs::PCS_BLOCK..];
            inner60(&row[..ex.s_leaf], &v[..ex.s_leaf])
        };
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        {
            use rayon::prelude::*;
            if rayon::current_num_threads() > 1 {
                let mut rows = [[0; PM60_D]; crate::pcs::PCS_RANK];
                rows.par_iter_mut()
                    .enumerate()
                    .for_each(|(i, row)| *row = compute_row(i));
                return rows;
            }
        }
        core::array::from_fn(compute_row)
    });
    timer.next("terminal_ties");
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
            #[cfg(feature = "folded-profile")]
            nonce_inputs: Some((anchor, tie)),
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
                    products.row(i),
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
                Some(spectra) => {
                    for (i, cell) in spectra.blocks.iter().enumerate() {
                        assert_eq!(cell.get().is_some(), i * BLOCK < n);
                    }
                }
            }
        }
        let root = &v[..PM60_RANK];
        let before = hint_base(&key, &v[..256], root, &minus_one).unwrap();
        key[255][63] = P60 - 1;
        assert!(key.prepared.get().is_none());
        key.prepare_spectra(65);
        let blocks = &key.prepared.get().unwrap().blocks;
        assert!(blocks[1].get().is_some() && blocks[2].get().is_none());
        let after = hint_base(&key, &v[..256], root, &minus_one).unwrap();
        assert_ne!(before, after);
        assert_eq!(
            Some(after),
            hint_base(key.as_slice(), &v[..256], root, &minus_one)
        );
    }
}

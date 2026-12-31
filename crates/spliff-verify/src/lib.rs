#![no_std]
//! SPLF60 v2 direct and standalone folded matrix openings. An ordinary
//! [`VerifierKey`] handles column tags 1, 3 and 5. Legacy replay openings
//! require an independent [`cascade::FoldBinding`]. These protocols are experimental.
extern crate alloc;

pub mod b4_folded;
pub mod cascade;
pub mod folded;
pub mod hiding;
pub mod hop;
pub mod links;
pub mod pcs;
#[cfg(all(feature = "std", not(target_family = "wasm")))]
mod prepared;
#[doc(hidden)]
pub mod profile;
pub mod range;
pub mod relation;
pub mod small_links;
pub mod sumcheck;
pub mod tensor_bin1;
pub mod terminal;
pub use spliff_core::TerminalProfile;

use spliff_core::{SpliffProof, SrelBundle, PM60_D, PM60_RANK};

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "std")]
type LazyKey<T> = std::sync::OnceLock<T>;
#[cfg(not(feature = "std"))]
type LazyKey<T> = core::cell::OnceCell<T>;

// Only hold the guard to look up or publish a completed public matrix
// projection. In particular, never wait on a Rayon job while holding it.
#[derive(Default)]
struct ProjectionCache<T> {
    #[cfg(feature = "std")]
    entries: std::sync::Mutex<T>,
    #[cfg(not(feature = "std"))]
    entries: core::cell::RefCell<T>,
}

impl<T> ProjectionCache<T> {
    fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        #[cfg(feature = "std")]
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(not(feature = "std"))]
        let mut guard = self.entries.borrow_mut();
        f(&mut guard)
    }
}

const fn larger(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

/// Direct opening column count expanded eagerly in `VerifierKey`: covers
/// all direct matrices up to `hop::MULTI / PM60_D` data rings plus the
/// largest direct blind bank (`CoSpliffZk` uses 138 bank rings at 16 rounds).
pub const DIRECT_TERMINAL_COLS: usize = hop::MULTI / PM60_D + 144;

/// Columns of the terminal key before its blind bank. A direct opening
/// may fill them with witness rows and link pads.
pub const TERMINAL_DATA_RINGS: usize = larger(
    larger(
        pcs::PCS_LEAF_MAX + pcs::PCS_ULO_RINGS,
        pcs::SHORT_WIDTH + pcs::PCS_ULO_RINGS,
    ),
    larger(
        hop::MULTI / PM60_D,
        pcs::layers::LEAF_WIDTH + pcs::layers::LEAF_LOW_RINGS,
    ),
);

pub struct VerifierKey {
    pub vk_digest: [u8; 32],
    pub srel: relation::RelationKey,
    pub terminal_key_slots: terminal::TerminalKey,
    wide_terminal_key: LazyKey<terminal::TerminalKey>,
    #[cfg(not(feature = "std"))]
    pcs_key_cell: LazyKey<pcs::PcsKey>,
    #[cfg(not(feature = "std"))]
    leaf_freqs: LazyKey<alloc::vec::Vec<spliff_core::field::ntt16::Spectrum>>,
    #[cfg(not(feature = "std"))]
    pub(crate) b4_coefficients: core::cell::RefCell<b4_folded::SplitKey>,
    b4_projection: ProjectionCache<Option<b4_folded::Projection>>,
    binding: Option<cascade::FoldBinding>,
}

impl VerifierKey {
    pub fn from_srel(srel: SrelBundle) -> Self {
        let vk_digest = srel.vk_digest();
        Self::from_srel_with_digest(srel, vk_digest)
    }

    /// Construct a `VerifierKey` using a pre-hashed canonical `.srel` digest (avoids linking
    /// `SrelBundle::encode` into `< 48 KiB` Wasm verifiers when decoding from canonical bytes).
    pub fn from_srel_with_digest(srel: SrelBundle, vk_digest: [u8; 32]) -> Self {
        let terminal_key_slots = terminal::expand(&vk_digest, DIRECT_TERMINAL_COLS);
        Self {
            vk_digest,
            srel: srel.into(),
            terminal_key_slots: terminal_key_slots.into(),
            wide_terminal_key: LazyKey::new(),
            #[cfg(not(feature = "std"))]
            pcs_key_cell: LazyKey::new(),
            #[cfg(not(feature = "std"))]
            leaf_freqs: LazyKey::new(),
            #[cfg(not(feature = "std"))]
            b4_coefficients: core::cell::RefCell::new(alloc::vec::Vec::new()),
            b4_projection: Default::default(),
            binding: None,
        }
    }

    /// Full-width terminal key expanded lazily for wide linked openings.
    /// Its leading `DIRECT_TERMINAL_COLS` columns match `terminal_key_slots`.
    pub fn folded_terminal_key(&self) -> &terminal::TerminalKey {
        self.wide_terminal_key.get_or_init(|| {
            terminal::expand(
                &self.vk_digest,
                TERMINAL_DATA_RINGS + terminal::BLIND - PM60_RANK,
            )
            .into()
        })
    }

    /// Return the narrow terminal key when `width` fits its column count,
    /// falling back to the lazily expanded full-width key otherwise.
    pub fn terminal_key_for_width(&self, width: usize) -> &terminal::TerminalKey {
        if width <= self.terminal_key_slots.len() / PM60_RANK {
            &self.terminal_key_slots
        } else {
            self.folded_terminal_key()
        }
    }

    /// The same public matrix on all platforms. Without std the cache
    /// belongs to this verifier, avoiding a synchronized global allocator.
    pub fn pcs_key(&self) -> &pcs::PcsKey {
        #[cfg(feature = "std")]
        return pcs::PcsKey::universal();
        #[cfg(not(feature = "std"))]
        self.pcs_key_cell
            .get_or_init(|| pcs::PcsKey::expand(&pcs::PCS_UNIVERSAL_SEED))
    }

    /// Prepare wide PCS slots and the leaf and terminal spectra for standalone receipts.
    pub fn warm_folded(&self) {
        const WIDTH: usize = pcs::layers::LEAF_WIDTH
            + pcs::layers::LEAF_LOW_RINGS
            + sumcheck::bank_width(TerminalProfile::StatisticalLhlZk, 0, false);
        const _: () = assert!(WIDTH <= TERMINAL_DATA_RINGS + terminal::BLIND - PM60_RANK);
        let _ = self.pcs_key().slots_for_width(pcs::layers::MAX_WIDTH);
        self.terminal_key_for_width(WIDTH).prepare_spectra(WIDTH);
        let _ = self.leaf_spectra();
    }

    /// Discard challenge-dependent matrix projections for a fresh-point
    /// benchmark. The std PCS key and its bounded cache are process-wide.
    #[cfg(feature = "folded-profile")]
    pub fn clear_folded_projections(&self) {
        self.pcs_key().clear_projections();
        self.b4_projection.with(|last| *last = None);
    }

    /// Attach a reference made by an independent replay of the intended
    /// inputs. In this mode only a matching folded opening is accepted.
    pub fn with_fold_binding(mut self, binding: cascade::FoldBinding) -> Self {
        self.binding = Some(binding);
        self
    }

    /// Verify with the application's required terminal profile. Prefer this
    /// entry point for protocol decisions. The profile is checked against
    /// the receipt header before parsing the body and is bound by the
    /// transcript. The relation still determines the allowed column modes.
    pub fn verify_with_profile(
        &self,
        statement: &[u8],
        proof: &[u8],
        profile: TerminalProfile,
    ) -> bool {
        if profile == TerminalProfile::CoSpliffZk {
            return self.verify_co_spliff(statement, proof);
        }
        SpliffProof::profile_from_bytes(proof) == Some(profile) && self.verify(statement, proof)
    }

    /// Verify a three-party direct receipt (profile tag 5). `verify` and
    /// the ordinary parser reject that tag, so a caller accepts such a
    /// receipt only by asking here or through `verify_with_profile`. One
    /// unlinked table, one direct column, its own byte limit.
    ///
    /// Acceptance is a statement of soundness only: the tag names the
    /// parameter set the receipt was checked against, not how its producer
    /// sampled, and the checks are upper bounds that a response leaking
    /// the witness also meets.
    pub fn verify_co_spliff(&self, statement: &[u8], bytes: &[u8]) -> bool {
        let check = || {
            let mut p = SpliffProof::from_bytes_co_spliff(bytes)?;
            if self.binding.is_some()
                || self.srel.tables.len() != 1
                || self.srel.has_uniform_columns()
                || links::required(&self.srel)
                || p.vk_digest != self.vk_digest
                || &p.statement_digest != blake3::hash(statement).as_bytes()
                || !p.cascade_commitments.is_empty()
            {
                return None;
            }
            let mut tr = terminal::begin(&p);
            let (linear, rhs) = self.linear::<false>(&mut p, statement, &mut tr)?;
            terminal::verify_direct(
                self.terminal_key_for_width(linear[0].len()),
                &p,
                tr,
                &linear,
                rhs,
                None,
            )
        };
        check().is_some()
    }

    /// Classifies the header of a current-format receipt. Direct and folded
    /// receipts (columns 1, 3 and 5) use committed masks, including links.
    /// Replay receipts expose a digest of unblinded witness images.
    ///
    /// Historical folded receipts used the same tags. Use [Self::verify_hiding]
    /// to check the transcript domain, proof and terminal profile.
    pub fn masks_transcript(&self, proof: &[u8]) -> bool {
        let tag = proof
            .strip_prefix(spliff_core::PROOF_MAGIC)
            .and_then(|body| body.get(65));
        // The header stores `columns + 1` for every non-replay format.
        matches!(tag, Some(2 | 4 | 6))
    }

    /// Accept only a valid receipt whose format masks its transcript, under
    /// the caller's terminal profile. See [Self::masks_transcript] for which
    /// formats qualify and `TERMINAL.md` for what each profile establishes.
    pub fn verify_hiding(&self, statement: &[u8], proof: &[u8], profile: TerminalProfile) -> bool {
        self.masks_transcript(proof) && self.verify_with_profile(statement, proof, profile)
    }

    /// Verify a receipt with any ordinary terminal profile. Three-party
    /// receipts require [Self::verify_co_spliff] or [Self::verify_with_profile].
    pub fn verify(&self, statement_bytes: &[u8], proof_bytes: &[u8]) -> bool {
        self.verify_and_counts(statement_bytes, proof_bytes).is_some()
    }

    /// [Self::verify], returning the active row count of every table in
    /// table order. The counts are those the proof was checked against.
    /// A statement with a `SPLIFF-APP` trailer repeats them. An opaque
    /// statement of a single unlinked table does not, so a caller that
    /// means a particular number of rows compares it with this result.
    pub fn verify_and_counts(
        &self,
        statement_bytes: &[u8],
        proof_bytes: &[u8],
    ) -> Option<alloc::vec::Vec<u64>> {
        if let Some(binding) = &self.binding {
            return self
                .verify_folded(statement_bytes, proof_bytes, binding)
                .then(|| binding.tables.iter().map(|t| t.active_rows).collect());
        }
        self.check_inner::<true, false>(statement_bytes, proof_bytes, None)
    }

    /// Single-table verification without a replay binding or link sumchecks.
    /// This specialization lets Wasm builds omit the link protocol.
    pub fn verify_single_table(&self, statement_bytes: &[u8], proof_bytes: &[u8]) -> bool {
        self.verify_single_table_rows(statement_bytes, proof_bytes).is_some()
    }

    /// [Self::verify_single_table], returning the table's active row count.
    pub fn verify_single_table_rows(
        &self,
        statement_bytes: &[u8],
        proof_bytes: &[u8],
    ) -> Option<u64> {
        if self.binding.is_some() || self.srel.tables.len() != 1 {
            return None;
        }
        self.check_inner::<false, false>(statement_bytes, proof_bytes, None)?
            .first()
            .copied()
    }

    /// Direct opening for exactly two unlinked rows. Only an
    /// extension needs the digest of the checked terminal image. A final
    /// verifier can skip deriving it without skipping any acceptance check.
    pub fn verify_pair(
        &self,
        statement: &[u8],
        bytes: &[u8],
        profile: TerminalProfile,
        summary: Option<&mut terminal::OpeningSummary>,
    ) -> bool {
        if self.binding.is_some()
            || bytes.len() >= spliff_core::wire::direct_size_limit(1)
            || SpliffProof::profile_from_bytes(bytes) != Some(profile)
        {
            return false;
        }
        self.check_inner::<false, true>(statement, bytes, summary)
            .is_some()
    }

    /// Fully verify a standalone folded receipt and expose its checked
    /// terminal opening. No summary is returned for a failed PCS, link,
    /// transcript, norm or terminal check.
    pub fn verify_folded_opening(
        &self,
        statement: &[u8],
        bytes: &[u8],
        profile: TerminalProfile,
    ) -> Option<terminal::OpeningSummary> {
        if self.binding.is_some() || SpliffProof::profile_from_bytes(bytes) != Some(profile) {
            return None;
        }
        let mut summary = terminal::OpeningSummary::default();
        self.check_inner::<true, false>(statement, bytes, Some(&mut summary))?;
        Some(summary)
    }

    fn check_inner<const WITH_LINKS: bool, const PAIR: bool>(
        &self,
        statement: &[u8],
        bytes: &[u8],
        summary: Option<&mut terminal::OpeningSummary>,
    ) -> Option<alloc::vec::Vec<u64>> {
        // Reject unsupported modes and oversized direct responses before
        // the wire parser allocates and copies the response.
        let header = bytes.strip_prefix(spliff_core::PROOF_MAGIC)?;
        let tables = usize::from(u16::from_le_bytes(header.get(66..68)?.try_into().ok()?));
        if tables != self.srel.tables.len() {
            return None;
        }
        match header[65] {
            2 if bytes.len() < spliff_core::wire::direct_size_limit(tables)
                && (PAIR || summary.is_none()) => {}
            4 | 6 if !PAIR => {}
            _ => return None,
        }
        let _decode = profile::Span::new("decode_digest");
        let mut p = SpliffProof::from_bytes(bytes)?;
        if PAIR {
            let [table] = p.tables.as_slice() else {
                return None;
            };
            if p.columns != 1
                || table.active_rows != 2
                || self.srel.tables.first()?.num_wires as usize % PM60_D != 0
            {
                return None;
            }
        }
        if p.vk_digest != self.vk_digest
            || &p.statement_digest != blake3::hash(statement).as_bytes()
        {
            return None;
        }
        drop(_decode);
        match p.columns {
            3 | 5 => folded::verify_inner::<WITH_LINKS>(self, statement, &p, summary)?,
            1 if p.cascade_commitments.is_empty() => {
                let mut tr = terminal::begin(&p);
                let (linear, rhs) = self.linear::<WITH_LINKS>(&mut p, statement, &mut tr)?;
                terminal::verify_direct(
                    self.terminal_key_for_width(linear[0].len()),
                    &p,
                    tr,
                    &linear,
                    rhs,
                    summary,
                )?;
            }
            _ => return None,
        }
        Some(p.tables.iter().map(|t| t.active_rows).collect())
    }

    fn linear<const WITH_LINKS: bool>(
        &self,
        p: &mut SpliffProof,
        statement: &[u8],
        tr: &mut spliff_core::Transcript,
    ) -> Option<(sumcheck::Rows, sumcheck::Targets)> {
        // Direct openings have no stage-one commitment or panel packing.
        if p.tables
            .iter()
            .any(|t| t.num_panels != 1 || t.pack_rows != 1 || t.stage1_digest != [0; 32])
        {
            return None;
        }
        if !links::required(&self.srel) {
            let rows = self.srel.bind(&p.tables, statement)?;
            return sumcheck::linear_rows(rows, tr, p);
        }
        if !WITH_LINKS {
            return None;
        }
        // Link equations depend on fresh transcript challenges.
        let (mut sys, layout) = relation::compile_packed(&self.srel, &p.tables, statement)?;
        small_links::verify(&mut sys, &self.srel, &layout?, tr, &mut p.sumcheck_rounds)?;
        sumcheck::linear(&sys, tr, p)
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm"))]
mod wasm;

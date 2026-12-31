//! CPU-independent stage-one interface and PM60 proving.

#[cfg(target_os = "macos")]
pub mod accelerate;
pub mod b4_folded;
pub use b4_folded::prove_b4_standalone_with_engine;
mod binary;
pub mod bridge;
pub mod cascade;
pub mod direct_bits;
pub mod folded;
pub mod links;
pub mod pcs;
mod range;
pub mod stage1;
mod sumcheck;
mod terminal;
pub use spliff_core::TerminalProfile;
use spliff_core::{B4Ring, PrivacyMode, Slot8, SrelBundle, TableSpec};
use zeroize::Zeroizing;

/// Backend-reported traffic estimates and phase timings.
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineTelemetry {
    pub device_name: &'static str,
    pub total_witness_bits: u64,
    pub estimated_dram_bytes_moved: u64,
    pub trace_ms: f64,
    pub stage1_fused_ms: f64,
    pub link_sumcheck_ms: f64,
    pub closure_pm60_ms: f64,
}

impl EngineTelemetry {
    /// Enforce the four-pass budget for reported traffic on witnesses of at least 1 MiB.
    pub fn assert_no_reread_regression(&self) {
        let min_witness_bytes = self.total_witness_bits.div_ceil(8);
        if min_witness_bytes >= (1 << 20) && self.estimated_dram_bytes_moved > 0 {
            assert!(
                self.estimated_dram_bytes_moved <= 4 * min_witness_bytes,
                "ROOFLINE VIOLATION on {}: moved {} B for {} B witness (> 4x single-pass budget!)",
                self.device_name,
                self.estimated_dram_bytes_moved,
                min_witness_bytes
            );
        }
    }
}

/// Output of a backend's fused streaming Stage-1 panel reduction for one packed table (`B_t -> 1`).
#[derive(Clone, Debug)]
pub struct FoldedTableState {
    pub table_idx: u16,
    pub active_rows: u64,
    pub pack_rows: u16,
    pub num_panels: u32,
    /// Signed integer column Z_t accumulated over all panels.
    pub folded_z: Vec<i32>,
    /// Homomorphically folded `B4` commitment `C_fold = ∑ β_b C_b mod (p1, p2)` (`B4_RANK`).
    pub folded_b4_cm: Vec<B4Ring>,
    /// Per-panel `B4` commitments `{C_b}` (tucked via 4 byte-planes into `PM60` when `num_panels > 1`).
    pub panel_commitments_digest: [u8; 32],
    /// Linear evaluation claims accumulated from `Shout` / `Twist` / `Hotwire` row-side sumchecks.
    pub link_eval_claims: Vec<(Vec<u64>, Slot8)>,
    pub telemetry: EngineTelemetry,
}

/// Optional row-major view of a hint stream. Each row encodes its key,
/// signed bytes and i32 results, low bit first. The dense table width
/// selects ordinary i24, ranked router margins or signed i28 mixtures.
/// The view must describe exactly the hints returned by `fill_batch`.
#[derive(Clone, Copy)]
pub struct DenseRows<'a> {
    pub keys: &'a [u64],
    pub x: &'a [i8],
    pub y: &'a [i32],
}

/// Stream of compact domain inputs or pre-packed bit-plane hints for one table.
pub trait TableInputStream: Send + Sync {
    /// Total logical rows `N_t` (need NOT be a power of two; `Hotwire` `prefix_closed` handles exact `T`).
    fn total_rows(&self) -> u64;
    fn dense_rows(&self) -> Option<DenseRows<'_>> {
        None
    }
    /// Row-major hints, least significant bit first, with each row padded
    /// to a whole u64. Must encode the same bits as `fill_batch`.
    fn packed_words(&self) -> Option<&[u64]> {
        None
    }
    /// Fill compact per-instance input words + hint bit-planes for `rows = start_row .. start_row + count`.
    fn fill_batch(
        &self,
        start_row: u64,
        count: usize,
        pub_words_out: &mut [u32],
        hint_bits_out: &mut [u32],
    );
}

/// Native table execution. Replay panels are reduced in place by
/// `prove_table_fused`. Shared-column openings use `trace_table` and
/// `commit_binary` and retain the matrix for the row-side sumchecks.
pub trait FusedTableEngine: Send + Sync {
    fn name(&self) -> &'static str;

    /// Margins before per-row nearest rounding (ties away from zero).
    /// Exclude the winner and enforce strict loss at every earlier index.
    fn dominance_raw(
        &self,
        _raw: &[i64],
        _shifts: &[u8],
        _winner: usize,
        _winner_q20: i32,
    ) -> Result<Vec<i64>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Contract the rows of a row-major signed matrix with the E4 challenge.
    /// The result has one extension-field element per input column.
    fn project_i16(
        &self,
        _weights: &[i16],
        _r: &[spliff_core::E4],
    ) -> Result<Vec<spliff_core::E4>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Reuse a pinned Qwen4 matrix from the forward pass. The cache key
    /// includes both dimensions. A miss falls back to authenticated pages.
    fn project_cached_i16(
        &self,
        _name: &str,
        _first: usize,
        _cols: usize,
        _r: &[spliff_core::E4],
    ) -> Result<Vec<spliff_core::E4>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Select the B4 standalone transcript for supported folded tables.
    /// Replay-only engines leave this off.
    fn accelerated_b4(&self) -> bool {
        false
    }

    /// Retain a layer through commitment, range, partial evaluation and folding.
    fn resident_digits(
        &self,
        _digits: stage1::DigitSource<'_>,
        _width: usize,
        _privacy: PrivacyMode,
    ) -> std::result::Result<Box<dyn stage1::DigitsHandle + '_>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// First level of a non-leaf hiding commitment. Each group of 64
    /// signed bytes is one ring. Zero-extend the last 2048-ring block.
    fn radix4_blocks(
        &self,
        _key: &[[u64; 128]],
        _digits: &[i8],
        _privacy: PrivacyMode,
    ) -> Result<Vec<stage1::BlockSpectrum>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Optional structural-mode range reduction. Decline only before
    /// calling bind. Return the final bound digit evaluation.
    fn radix4_tail(
        &self,
        _input: &stage1::Radix4Tail<'_>,
        _bind: &mut stage1::Radix4Bind<'_>,
    ) -> Result<spliff_core::E4, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Optional packed implementation. Each group stacks c_pack panels
    /// down each of K columns, padding individual rows to 256 bits.
    /// Return [group, column, rank, prime, frequency] or decline before use.
    fn packed_b4(
        &self,
        _layout: &stage1::FoldedLayout,
        _words: &[u64],
        _privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Optional challenge-dependent rounds for engines retaining the packed
    /// witness while the host constructs the column commitment tree.
    fn column_rounds(&self) -> Option<&dyn stage1::ColumnRounds> {
        None
    }

    /// B4 needs the stacked binary images before J. A PM60-only resident
    /// session cannot supply them, even when the two layouts have equal K.
    fn resident_b4_fold<'a>(
        &'a self,
        _s: &'a SrelBundle,
        _layout: &'a stage1::FoldedLayout,
        _streams: &[&dyn TableInputStream],
        _statement: &[u8],
        _privacy: PrivacyMode,
    ) -> Result<Box<dyn stage1::ResidentFold + 'a>, ProveError> {
        Err(ProveError::Unsupported)
    }


    /// Optional resident standalone backend. Unsupported shapes use the
    /// host implementation. Errors after accepting a proof are propagated.
    fn resident_fold<'a>(
        &'a self,
        _s: &'a SrelBundle,
        _layout: &'a stage1::FoldedLayout,
        _streams: &[&dyn TableInputStream],
        _statement: &[u8],
        _privacy: PrivacyMode,
    ) -> Result<Box<dyn stage1::ResidentFold + 'a>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Render packed rows for a shared-column opening. Engines implementing
    /// only the replay interface can decline before reading the stream.
    fn trace_table(
        &self,
        _spec: &TableSpec,
        _inputs: &dyn TableInputStream,
        _privacy: PrivacyMode,
        _sink: &mut stage1::TraceSink<'_>,
    ) -> Result<(), ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Global columns are stacked across table boundaries. Keys are indexed
    /// by the global ring, even when the engine tiles the contraction.
    fn commit_binary(
        &self,
        columns: &[Vec<u8>],
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        let (words, width) = stage1::pack_binary(columns)?;
        self.commit_binary_packed(&words, width, chunks, privacy)
    }

    /// Global binary columns, little-endian bits with only the final word
    /// padded. Engines can tile directly without expanding the full matrix.
    fn commit_binary_packed(
        &self,
        _columns: &[Vec<u64>],
        _width: usize,
        _chunks: &[spliff_core::OneHotChunkSpec],
        _privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        Err(ProveError::Unsupported)
    }

    fn prove_table_fused(
        &self,
        table_idx: u16,
        spec: &TableSpec,
        inputs: &dyn TableInputStream,
        fold_seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> FoldedTableState;
}

/// Check these standalone proofs with VerifierKey::verify. For the separate
/// public-witness format see links::prove and spliff_verify::links::verify_explicit.
/// Returns an empty vector on error. Use try_prove_relation for diagnostics.
pub fn prove_relation(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    statement_bytes: &[u8],
    table_streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Vec<u8> {
    try_prove_relation(engine, srel, statement_bytes, table_streams, privacy).unwrap_or_default()
}

use spliff_core::{SpliffProof, TableFoldSummary, PM60_D};
use spliff_verify::{relation, terminal::begin, VerifierKey};

#[derive(Debug)]
pub enum ProveError {
    Layout,
    Unsupported,
    InvalidRow,
    Bridge(bridge::BridgeError),
    Entropy,
    Sumcheck,
    Response,
    Size,
    /// Reserved for callers handling older proving routes.
    NotHiding,
}

/// One canonical standalone zero-replay `SPLF60` proving entry point for ALL workloads.
pub fn try_prove_relation(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Result<Vec<u8>, ProveError> {
    try_prove_relation_with_profile(
        engine,
        srel,
        statement,
        streams,
        privacy,
        TerminalProfile::default(),
    )
}

/// Select the PM60 opening independently of the Stage-1 backend. Produces a
/// standalone zero-replay `SPLF60` receipt verified by `vk.verify(&stmt, &proof)`,
/// in whichever format fits: direct, direct with links, or folded.
///
/// The profile selects the terminal opening and the folded root blinding
/// distribution. Both direct and folded routes mask their sumchecks.
pub fn try_prove_relation_with_profile(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    prove_routed(engine, srel, statement, streams, privacy, profile, None)
}

/// Prove a K=1024 linked opening, selecting B4 on supported engines.
/// As for ordinary folds, unsupported resident layouts use host contractions.
pub fn prove_folded_1024_with_engine(
    engine: &dyn FusedTableEngine,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let rows = streams
        .iter()
        .map(|s| usize::try_from(s.total_rows()).map_err(|_| ProveError::Layout))
        .collect::<Result<Vec<_>, _>>()?;
    let b4 = engine.accelerated_b4() && spliff_verify::b4_folded::bundle_eligible(&vk.srel, &rows);
    folded::prove_with_width(
        Some(engine),
        vk,
        statement,
        streams,
        privacy,
        profile,
        true,
        b4,
        None,
    )
}

/// Support for negative tests of the verifier. Runs the ordinary prover on
/// `proved`, the statement the streams satisfy, and binds the digest of
/// `claimed` in its place, in the transcript and in the receipt. No local
/// check is skipped. A verifier given `claimed` passes the statement-digest
/// compare and replays the same transcript, so it can reject only through
/// what it reads from the statement bytes: public ties, the trailer and
/// its row counts. With `claimed == proved` this is
/// [try_prove_relation_with_profile].
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn prove_claiming_for_tests(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    proved: &[u8],
    claimed: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let digest = *blake3::hash(claimed).as_bytes();
    prove_routed(engine, srel, proved, streams, privacy, profile, Some(digest))
}

/// Prove with transcript masking for direct, PM60 folded and B4 folded
/// receipts. Use `VerifierKey::verify_hiding` to check the receipt.
pub fn try_prove_hiding(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    try_prove_relation_with_profile(engine, srel, statement, streams, privacy, profile)
}

fn prove_routed(
    engine: &dyn FusedTableEngine,
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    profile: TerminalProfile,
    claimed: Option<[u8; 32]>,
) -> Result<Vec<u8>, ProveError> {
    if streams.len() != srel.tables.len() || streams.is_empty() || streams.len() > u16::MAX as usize
    {
        return Err(ProveError::Layout);
    }
    let vk = VerifierKey::from_srel(srel.clone());
    let statement_digest = claimed.unwrap_or_else(|| *blake3::hash(statement).as_bytes());
    let counts: Vec<usize> = streams
        .iter()
        .map(|s| usize::try_from(s.total_rows()).map_err(|_| ProveError::Layout))
        .collect::<Result<_, _>>()?;
    if counts.iter().any(|&c| c == 0) {
        return Err(ProveError::Layout);
    }
    let fold = || {
        folded::prove_with_width(
            Some(engine),
            &vk,
            statement,
            streams,
            privacy,
            profile,
            false,
            false,
            claimed,
        )
    };
    let fold_or_b4 = || {
        if claimed.is_none()
            && engine.accelerated_b4()
            && spliff_verify::b4_folded::bundle_eligible(srel, &counts)
            && (counts[0] >= 1024 || srel.has_link_protocol() || counts.len() > 1)
        {
            return prove_b4_standalone_with_engine(
                engine, &vk, statement, streams, privacy, profile,
            );
        }
        fold()
    };
    if srel.has_uniform_columns() {
        return fold_or_b4();
    }
    let limit = spliff_verify::hop::coordinate_limit(counts.len());
    let size_limit = spliff_core::wire::direct_size_limit(counts.len());
    let coords = srel
        .tables
        .iter()
        .zip(&counts)
        .try_fold(0usize, |sum, (t, &n)| {
            sum.checked_add(n.checked_mul(t.num_wires as usize)?)
        });
    if coords.is_none_or(|n| {
        n > limit
            || direct_size_upper_bound(profile, counts.len(), n.div_ceil(PM60_D), 0, 0)
                >= size_limit
    }) {
        return fold_or_b4();
    }
    let tables: Vec<TableFoldSummary> = srel
        .tables
        .iter()
        .zip(&counts)
        .enumerate()
        .map(|(i, (_, &n))| TableFoldSummary {
            table_idx: i as u16,
            active_rows: n as u64,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0u8; 32],
        })
        .collect();
    let (sys, layout) = match relation::compile_packed(srel, &tables, statement) {
        Some(compiled) => compiled,
        None => return fold_or_b4(),
    };
    let (pads, tie_rows) = match &layout {
        Some(l) => match spliff_verify::small_links::pad_count(srel, l) {
            Some(p) => (p, spliff_verify::small_links::tie_rows(srel)),
            None => return fold_or_b4(),
        },
        None => (0, 0),
    };
    let data_rings = match sys
        .coords
        .checked_add(pads.saturating_mul(spliff_verify::small_links::PAD_COORDS))
    {
        Some(total) => total.div_ceil(PM60_D),
        None => return fold_or_b4(),
    };
    let rounds = (sys.equations.len() + tie_rows + 2)
        .next_power_of_two()
        .ilog2() as usize;
    if data_rings > spliff_verify::TERMINAL_DATA_RINGS
        || direct_size_upper_bound(profile, tables.len(), data_rings, rounds, pads) >= size_limit
    {
        return fold_or_b4();
    }
    let mut x = terminal_buffer(profile, data_rings, rounds);
    for ((t, &stream), &n) in srel.tables.iter().zip(streams).zip(&counts) {
        let width = t.num_wires as usize;
        if width < 2
            || n > limit
            || x.len() + width * n > limit
            || t.num_hints as usize > limit
            || t.public_ties as usize > width - 2
        {
            return fold_or_b4();
        }
        if layout.is_none() {
            stage1::checked_rows(t, stream, n, |_, row| {
                x.extend(row.iter().copied().map(i64::from));
                Ok(())
            })?;
        }
    }
    let matrix = layout
        .as_ref()
        .map(|l| links::direct_matrix(srel, l, streams, statement, &mut x))
        .transpose()?;
    match prove_direct(&vk, statement_digest, profile, tables, sys, matrix, x) {
        Err(ProveError::Size) => fold_or_b4(),
        res => res,
    }
}

/// Trace two rows under a prepared key and open them together in one column.
pub fn try_prove_pair(
    engine: &dyn FusedTableEngine,
    vk: &VerifierKey,
    statement: &[u8],
    input: &dyn TableInputStream,
    privacy: PrivacyMode,
    profile: TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let [table] = vk.srel.tables.as_slice() else {
        return Err(ProveError::Layout);
    };
    let width = table.num_wires as usize;
    if input.total_rows() != 2 || width == 0 || width % PM60_D != 0 || !table.check_schedule() {
        return Err(ProveError::Layout);
    }
    let tables = vec![TableFoldSummary {
        table_idx: 0,
        active_rows: 2,
        num_panels: 1,
        pack_rows: 1,
        stage1_digest: [0; 32],
    }];
    let (sys, None) =
        relation::compile_packed(&vk.srel, &tables, statement).ok_or(ProveError::Layout)?
    else {
        return Err(ProveError::Unsupported);
    };
    let rounds = (sys.equations.len() + 2).next_power_of_two().ilog2() as usize;
    let mut x = terminal_buffer(profile, sys.coords.div_ceil(PM60_D), rounds);
    engine.trace_table(table, input, privacy, &mut |n, pack, words| {
        let stride = stage1::trace_stride(width, n, pack, words)?;
        if n > (sys.coords - x.len()) / width {
            return Err(ProveError::Layout);
        }
        for i in 0..n {
            let start = i / pack * stride + i % pack * (width / 32);
            for &word in &words[start..start + width / 32] {
                x.extend((0..32).map(|j| i64::from((word >> j) & 1)));
            }
        }
        Ok(())
    })?;
    prove_direct(
        vk,
        *blake3::hash(statement).as_bytes(),
        profile,
        tables,
        sys,
        None,
        x,
    )
}

// Reserve the pad, mask and error blocks before writing any witness data.
// Growing the allocation later could leave an unwiped copy behind.
fn terminal_buffer(profile: TerminalProfile, data_rings: usize, rounds: usize) -> Zeroizing<Vec<i64>> {
    let bank = spliff_verify::sumcheck::bank_width(profile, rounds, false);
    Zeroizing::new(Vec::with_capacity((data_rings + bank + profile.rank()) * PM60_D))
}

// The device-backed pair API and ordinary direct proofs commit all rows together.
fn prove_direct(
    vk: &VerifierKey,
    statement_digest: [u8; 32],
    profile: TerminalProfile,
    tables: Vec<TableFoldSummary>,
    mut sys: relation::System,
    matrix: Option<links::Matrix<'_>>,
    mut x: Zeroizing<Vec<i64>>,
) -> Result<Vec<u8>, ProveError> {
    if sys.coords != x.len() {
        return Err(ProveError::Layout);
    }
    let mut proof = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest,
        columns: 1,
        profile,
        tables,
        root_commitment: Vec::new(),
        sumcheck_rounds: Vec::new(),
        cascade_commitments: Vec::new(),
        linear_tie_rings: [[0; PM60_D]; spliff_core::wire::TIES],
        schnorr_digest: [0; 32],
        rice_response: Vec::new(),
    };
    let mut rng = entropy()?;
    // The pads of the link transcript follow the witness rows, so the
    // root binds them before the first link challenge. The link tie adds
    // its rows to the matrix after that root.
    let (pads, tie_rows) = match matrix.as_ref().map(|m| m.l) {
        Some(l) => (
            spliff_verify::small_links::pad_count(&vk.srel, l).ok_or(ProveError::Size)?,
            spliff_verify::small_links::tie_rows(&vk.srel),
        ),
        None => (0, 0),
    };
    let witness = x.len();
    links::draw_pads(&mut x, pads)?;
    // The response sampler admits a bounded norm. The pads are independent
    // of the witness, so the bank may be drawn to leave room for them.
    let reserved = x[witness..]
        .iter()
        .map(|&v| u128::from(v.unsigned_abs()).pow(2))
        .sum();
    let rounds = (sys.equations.len() + tie_rows + 2)
        .next_power_of_two()
        .ilog2() as usize;
    let term_width = x.len().div_ceil(PM60_D)
        + spliff_verify::sumcheck::bank_width(profile, rounds, false);
    let term_key = vk.terminal_key_for_width(term_width);
    let commitment = terminal::commit_reserved(
        term_key,
        &mut x,
        profile,
        rounds,
        &mut rng,
        reserved,
    )?;
    proof.root_commitment = commitment.root;
    let mut tr = begin(&proof);
    let prefix = if let Some(m) = matrix {
        links::direct(&mut sys, &m, &mut tr, &x, pads).ok_or(ProveError::Sumcheck)?
    } else {
        Vec::new()
    };
    proof.sumcheck_rounds = sumcheck::prove(&sys, tr.clone(), &x).ok_or(ProveError::Sumcheck)?;
    let (linear, rhs) =
        spliff_verify::sumcheck::linear(&sys, &mut tr, &proof).ok_or(ProveError::Sumcheck)?;
    proof.sumcheck_rounds.splice(..0, prefix);
    terminal::open(
        term_key,
        &mut proof,
        tr.clone(),
        &linear,
        rhs,
        &x,
        commitment.exact.clone(),
        rng,
    )
    .ok_or(ProveError::Response)?;
    match encode_checked(&proof) {
        Ok(bytes) => Ok(bytes),
        Err(ProveError::Size) => {
            // Retry the randomized terminal opening once before leaving the direct format.
            let retry_rng = entropy()?;
            terminal::open(
                term_key,
                &mut proof,
                tr,
                &linear,
                rhs,
                &x,
                commitment.exact,
                retry_rng,
            )
            .ok_or(ProveError::Response)?;
            encode_checked(&proof)
        }
        Err(e) => Err(e),
    }
}

/// Shape-based estimate for routing. The encoded length is checked separately.
fn direct_size_upper_bound(
    profile: TerminalProfile,
    tables: usize,
    data_rings: usize,
    rounds: usize,
    pads: usize,
) -> usize {
    let rank = profile.rank();
    let k = profile.rice(1) as usize;
    let width = data_rings + spliff_verify::sumcheck::bank_width(profile, rounds, false);
    let round_entries = rounds + 1 + pads.div_ceil(4);
    let fixed = 76
        + 48 * tables
        + 336 * rank
        + 2
        + 120 * round_entries
        + 2
        + 1440
        + 32
        + 4
        + 32
        + (8 * rank + 2);
    // Expected Rice length is ~k + 2.13 bits/coord; reserving k + 2.25 bits/coord
    // plus 256 bytes accommodates hint exceptions and >12 sigma of Rice variance.
    let rice = width * (8 * (k + 2) + 2) + 256;
    fixed + rice
}

impl From<&FoldedTableState> for TableFoldSummary {
    fn from(state: &FoldedTableState) -> Self {
        Self {
            table_idx: state.table_idx,
            active_rows: state.active_rows,
            num_panels: state.num_panels,
            pack_rows: state.pack_rows,
            stage1_digest: state.panel_commitments_digest,
        }
    }
}

fn entropy() -> Result<blake3::OutputReader, ProveError> {
    let mut seed = Zeroizing::new([0; 32]);
    getrandom::fill(&mut seed[..]).map_err(|_| ProveError::Entropy)?;
    Ok(blake3::Hasher::new_keyed(&seed).finalize_xof())
}

fn encode_checked(proof: &SpliffProof) -> Result<Vec<u8>, ProveError> {
    let bytes = proof.to_bytes();
    if bytes.len() >= spliff_core::wire::direct_size_limit(proof.tables.len()) {
        return Err(ProveError::Size);
    }
    Ok(bytes)
}

fn encode(proof: SpliffProof) -> Result<Vec<u8>, ProveError> {
    encode_checked(&proof)
}

/// Replay panels encode their table index as four little-endian bytes.
pub fn replay_seed(vk: &[u8; 32], statement_digest: &[u8; 32], table: u16) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(vk);
    h.update(statement_digest).update(&u32::from(table).to_le_bytes());
    *h.finalize().as_bytes()
}

fn fold_tables(
    engine: &dyn FusedTableEngine,
    vk: &VerifierKey,
    statement_digest: &[u8; 32],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Result<Vec<FoldedTableState>, ProveError> {
    let srel = &vk.srel;
    if streams.len() != srel.tables.len() || streams.is_empty() || streams.len() > u16::MAX as usize {
        return Err(ProveError::Layout);
    }
    let mut states = Vec::with_capacity(streams.len());
    for (idx, (t, &stream)) in srel.tables.iter().zip(streams).enumerate() {
        let width = t.num_wires as usize;
        let rows = stream.total_rows();
        let (pack, k) = spliff_core::b4::layout(width).ok_or(ProveError::Layout)?;
        if rows == 0 || rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err(ProveError::Layout);
        }
        let seed = replay_seed(&vk.vk_digest, statement_digest, idx as u16);
        let state = engine.prove_table_fused(idx as u16, t, stream, &seed, privacy);
        state.telemetry.assert_no_reread_regression();
        if state.table_idx as usize != idx
            || state.active_rows != rows
            || state.pack_rows as usize != pack
            || state.folded_z.len() != width * pack
            || !state.link_eval_claims.is_empty()
            || u64::from(state.num_panels) != rows.div_ceil((pack * k) as u64)
        {
            return Err(ProveError::Layout);
        }
        states.push(state);
    }
    Ok(states)
}

/// Compute the expected folded opening from independently sourced inputs.
/// This function repeats Stage 1. The resulting binding can be reused to
/// check fresh openings for the same execution.
pub fn replay_relation(
    engine: &dyn FusedTableEngine,
    vk: &VerifierKey,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Result<spliff_verify::cascade::FoldBinding, ProveError> {
    let states = fold_tables(
        engine,
        vk,
        blake3::hash(statement).as_bytes(),
        streams,
        privacy,
    )?;
    cascade::replay_binding(vk, statement, &states)
}

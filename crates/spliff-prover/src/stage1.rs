//! Device boundary for the shared-column protocol. A legacy replay fold
//! cannot be unpacked into the columns used by the link sumchecks.
use crate::ProveError;
use spliff_verify::links::fold::Row;
use zeroize::Zeroizing;

/// Stream checked scalar rows for direct proofs and the host link matrix.
/// Input buffers start at zero because streams may only set the live bits.
pub(crate) fn checked_rows(
    spec: &spliff_core::TableSpec,
    stream: &dyn crate::TableInputStream,
    rows: usize,
    mut emit: impl FnMut(usize, &[bool]) -> Result<(), ProveError>,
) -> Result<(), ProveError> {
    let mut evaluator = spec.row_evaluator().ok_or(ProveError::InvalidRow)?;
    let pw = spec.public_ties.div_ceil(32) as usize;
    let planes = spec.num_hints as usize;
    let bits = planes.saturating_add(spec.public_ties as usize).max(1);
    let batch = (1_048_576 / bits).clamp(32, 4096).min(rows.max(1));
    let mut words = vec![0; batch * pw];
    let mut hints = Zeroizing::new(vec![0; planes * batch.div_ceil(32)]);
    for start in (0..rows).step_by(batch) {
        let n = batch.min(rows - start);
        let pitch = n.div_ceil(32);
        let words = &mut words[..n * pw];
        let hints = &mut hints[..planes * pitch];
        if start != 0 {
            words.fill(0);
            hints.fill(0);
        }
        stream.fill_batch(start as u64, n, words, hints);
        for r in 0..n {
            let row = evaluator
                .evaluate_packed(words, hints, n, r)
                .ok_or(ProveError::InvalidRow)?;
            emit(start + r, row)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn packed_row_batches_clear_reused_words_and_tail_planes() {
    struct Stream;
    impl crate::TableInputStream for Stream {
        fn total_rows(&self) -> u64 {
            4129
        }
        fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
            let pitch = count.div_ceil(32);
            assert_eq!(hints.len(), 2 * pitch);
            if start == 0 {
                public.fill(1);
                hints.fill(u32::MAX);
            } else {
                hints[pitch + 1] |= 1;
            }
        }
    }
    let spec = spliff_core::TableSpec {
        name: "batch".into(),
        num_wires: 6,
        public_ties: 1,
        num_hints: 2,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![
            spliff_core::BitSliceOp::Hint { dst: 3, hint_idx: 0 },
            spliff_core::BitSliceOp::Hint { dst: 4, hint_idx: 1 },
        ],
    };
    let mut seen = 0;
    checked_rows(&spec, &Stream, 4129, |i, row| {
        assert_eq!(i, seen);
        let first = i < 4096;
        assert_eq!(row, &[false, true, first, first, first || i == 4128, false]);
        seen += 1;
        Ok(())
    }).unwrap();
    assert_eq!(seen, 4129);
}

/// One call per panel, in logical row order. Each column holds `pack`
/// contiguous rows, then zero padding to the next 256-bit boundary.
pub type TraceSink<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<(), ProveError> + 'a;

/// Check the padded group size and all bit offsets used to import a panel.
pub(crate) fn trace_stride(
    width: usize,
    rows: usize,
    pack: usize,
    words: &[u32],
) -> Result<usize, ProveError> {
    if rows == 0 || !(1..=64).contains(&pack) {
        return Err(ProveError::Layout);
    }
    let stride = width.checked_mul(pack).ok_or(ProveError::Layout)?.div_ceil(256) * 8;
    if rows.div_ceil(pack).checked_mul(stride) != Some(words.len())
        || words.len().checked_mul(32).is_none()
    {
        return Err(ProveError::Layout);
    }
    Ok(stride)
}

/// Read 1 to 64 bits from the layout's validated public input range.
#[inline]
pub(crate) fn statement_word(statement: &[u8], bit: usize, len: usize) -> u64 {
    let mut raw = [0; 16];
    let bytes = &statement[bit / 8..(bit + len).div_ceil(8)];
    raw[..bytes.len()].copy_from_slice(bytes);
    ((u128::from_le_bytes(raw) >> (bit % 8)) as u64) & (u64::MAX >> (64 - len))
}

/// Adapter for callers of the original one-byte-per-bit commitment API.
pub fn pack_binary(columns: &[Vec<u8>]) -> Result<(Vec<Vec<u64>>, usize), ProveError> {
    let width = columns.first().ok_or(ProveError::Layout)?.len();
    if width == 0 || columns.len() > 128 || columns.iter().any(|c| c.len() != width) {
        return Err(ProveError::Layout);
    }
    let words = columns
        .iter()
        .map(|c| {
            c.chunks(64)
                .map(|bits| {
                    bits.iter().rev().try_fold(0u64, |word, &b| match b {
                        0 | 1 => Ok(2 * word + u64::from(b)),
                        _ => Err(ProveError::InvalidRow),
                    })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((words, width))
}

/// Standalone Stage 1, including all tables and partial panels. The
/// transcript binds C before drawing J, then Y, G and any link claims
/// before drawing a single shared K by 18 challenge. No panel beta.
pub struct GlobalFold {
    /// [K, rank, prime, frequency]
    pub images: Vec<u32>,
    /// Packed symmetric G, indexed by max(i,j)*(max(i,j)+1)/2 + min(i,j).
    pub gram: Vec<u64>,
    /// Column-major Bin1 responses, BIN1_R signed integers per column.
    pub y: Vec<i32>,
    pub alpha: Vec<Row>,
    /// [sum_t ceil(rows_t/K)*width_t, 18]
    pub z: Vec<Row>,
}

pub use spliff_verify::{
    folded::{FoldedLayout, S1_BLOCK, S1_RANK},
    links::fold::Row as FoldRow,
    tensor_bin1::{TensorBin1, MAX_LOG_J, R as BIN1_R},
};

/// The host still owns the packed trace for link and sumcheck operations.
/// The device keeps its copy through both transcript barriers.
pub trait ColumnRounds {
    fn project(&self, j: &TensorBin1) -> Result<(Vec<i32>, Vec<u64>), ProveError>;
    fn fold(&self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError>;
}

/// The two externally supplied bottom levels of the PM60 witness.
#[derive(Clone, Copy)]
pub enum W0Source {
    C,
    Z,
}

/// Contractions in source ring order, excluding final block padding.
/// An empty vector leaves that source to the host.
#[derive(Default)]
pub struct W0Projection {
    pub c: Vec<spliff_core::E4>,
    pub z: Vec<spliff_core::E4>,
}

/// First-level digits retained independently of the trace session.
pub trait W0Contraction {
    fn contract(
        self: Box<Self>,
        weights: &[spliff_core::E4; 64],
    ) -> Result<W0Projection, ProveError>;
}

/// A single proof owns this session through its last tree commitment.
/// The prover controls the transcript and commits each result before
/// supplying the next challenge. Columns are shared across all tables.
pub trait ResidentFold {
    /// B4 spectra in group, column, rank, prime, frequency order.
    fn b4_images(&mut self) -> Result<Vec<u32>, ProveError> {
        Err(ProveError::Unsupported)
    }
    /// Optional integer bridge acceleration. Return the two split-key
    /// contractions in B4 frequency order, indexed by [group, tau, rank,
    /// source prime]. Each split uses both CRT primes. The host retains
    /// the inverse transforms, exact division and digit range checks.
    fn b4_contractions(
        &mut self,
        _z: &[FoldRow],
    ) -> Result<Vec<[spliff_core::B4Ring; 2]>, ProveError> {
        Err(ProveError::Unsupported)
    }
    /// Per table, canonical Ring60 images in [sub-block, rank, packed panel, column] order.
    fn images(
        &mut self,
        key: &[spliff_core::Ring60],
    ) -> Result<Vec<Vec<spliff_core::Ring60>>, ProveError>;
    /// Optional first level of the C and Z trees. The first batch supplies
    /// the complete prepared key. Subsequent batches reuse it. Inputs are
    /// whole 2048-ring blocks of signed digits, including zero padding.
    fn tree_batch(
        &mut self,
        _key: Option<&[[u64; 128]]>,
        _digits: &[[i16; 64]],
    ) -> Result<Vec<[[u64; 128]; S1_RANK]>, ProveError> {
        Err(ProveError::Unsupported)
    }
    /// Select the source of the next sequence of tree batches. A device
    /// may retain these digits until the coefficient challenges are known.
    fn retain_w0(&mut self, _source: W0Source) {}
    /// Release the trace session before any other engine operation.
    /// The caller supplies weights only after the six coefficient rounds.
    fn finish_w0<'a>(self: Box<Self>) -> Option<Box<dyn W0Contraction + 'a>>
    where
        Self: 'a,
    {
        None
    }
    /// Gather only the requested 64-wire words per row for link sumchecks.
    fn link_words(&mut self, table: usize, indices: &[u32]) -> Result<Vec<u64>, ProveError>;
    /// Column-major Y and the lower triangle of the global Gram matrix.
    fn project(&mut self, j: &TensorBin1) -> Result<(Vec<i32>, Vec<u64>), ProveError>;
    /// Per table, [live panel, wire, challenge].
    fn fold(&mut self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError>;
}

/// Twelve frequency-domain commitment products for one logical block or device stripe.
pub type BlockSpectrum = [[u64; 128]; S1_RANK];

/// Unpadded signed digits and factored weights after two radix-four rounds.
/// Each coefficient has eight consecutive digits. An absent coefficient
/// has eight zero digits. The table contains the two bound bits and shift.
pub struct Radix4Tail<'a> {
    pub digits: &'a [i8],
    pub linear: &'a spliff_verify::pcs::layers::Linear<'a>,
    pub high: &'a [spliff_core::E4],
    pub low: &'a [spliff_core::E4],
    pub tau_hi: &'a [spliff_core::E4],
    pub tau_lo: &'a [spliff_core::E4],
    pub table: [spliff_core::E4; 256],
    pub factors: [[spliff_core::E4; 3]; 6],
}

/// Send six evaluations to the host transcript. Receive the challenge
/// and the three fixed polynomial factors for the remaining rounds.
pub type Radix4Bind<'a> =
    dyn FnMut([spliff_core::E4; 6]) -> Option<[spliff_core::E4; 4]> + 'a;

/// A logical layer, including its pads. Engines can decline without
/// invoking the reader or allocating an expanded host digit array.
#[derive(Clone, Copy)]
pub struct DigitSource<'a> {
    pub rings: usize,
    pub narrow: bool,
    pub read: &'a (dyn Fn(usize) -> [i32; 64] + Sync),
}

impl DigitSource<'_> {
    pub fn coefficients(&self) -> Result<Zeroizing<Vec<[i16; 64]>>, ProveError> {
        use rayon::prelude::*;
        let mut rows = Zeroizing::new(vec![[0i16; 64]; self.rings]);
        let bias = if self.narrow { 16384 } else { 32768 };
        rows.par_iter_mut().enumerate().try_for_each(|(i, dst)| {
            let row = (self.read)(i);
            if row.iter().any(|x| !(-bias..bias).contains(x)) {
                return Err(ProveError::InvalidRow);
            }
            *dst = row.map(|v| v as i16);
            Ok(())
        })?;
        Ok(rows)
    }
}

/// Proof-local copy of one non-leaf's signed digits, in block order.
/// The handle belongs to the engine which accepted the upload, including
/// when that engine was selected through a composite. No host pointer cache.
pub trait DigitsHandle {
    /// Recover signed digits only if the device declines a later pass.
    fn download(&self, out: &mut [i8]) -> Result<(), ProveError>;
    /// One product per logical block. The row stride is key.len() / S1_RANK,
    /// which may exceed the block width passed to resident_digits.
    fn blocks(&self, key: &[[u64; 128]]) -> Result<Vec<BlockSpectrum>, ProveError>;
    fn partials(
        &self,
        weights: &[spliff_core::E4],
    ) -> Result<Vec<[spliff_core::E4; 64]>, ProveError>;
    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Result<(), ProveError>;

    /// Reserve the whole reduction before the host mutates the transcript.
    fn range(&self, weights: Radix4Weights<'_>) -> Result<Box<dyn DigitRange + '_>, ProveError>;
}

pub struct Radix4Weights<'a> {
    pub linear: &'a spliff_verify::pcs::layers::Linear<'a>,
    pub high: &'a [spliff_core::E4],
    pub low: &'a [spliff_core::E4],
    pub tau_hi: &'a [spliff_core::E4],
    pub tau_lo: &'a [spliff_core::E4],
}

pub trait DigitRange {
    /// Two 256-entry histograms in low, high order. Each entry holds
    /// the sum of linear and equality weights for one four-digit code.
    fn quads(&self) -> &[[spliff_core::E4; 2]];
    /// Consume the prepared weights once. Each bind mutates the remaining low factors.
    fn tail(
        self: Box<Self>,
        table: &[spliff_core::E4; 256],
        factors: &[[spliff_core::E4; 3]; 6],
        bind: &mut Radix4Bind<'_>,
    ) -> Result<spliff_core::E4, ProveError>;
}

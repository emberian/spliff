//! Device boundary for the shared-column protocol. A legacy replay fold
//! cannot be unpacked into the columns used by the link sumchecks.
use crate::ProveError;
use spliff_verify::links::fold::Row;

/// One call per panel, in logical row order. Each column holds `pack`
/// contiguous rows, then zero padding to the next 256-bit boundary.
pub type TraceSink<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<(), ProveError> + 'a;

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

/// Each layer holds adjacent (numerator, denominator) pairs.
/// The host owns every transcript operation and challenge.
pub trait RangeTree {
    fn layer(&mut self, depth: usize) -> Result<(), ProveError>;
    /// Weighted endpoint and leading coefficient before the prefix factor.
    /// The weight at i is low[i % low.len()] times high[i / low.len()].
    fn quadratic(
        &mut self,
        low: &[spliff_core::E4],
        high: &[spliff_core::E4],
        mix: spliff_core::E4,
        swap: bool,
    ) -> Result<[spliff_core::E4; 2], ProveError>;
    fn bind(&mut self, x: spliff_core::E4) -> Result<(), ProveError>;
    /// Finish a small layer on the host to avoid round-trip overhead.
    fn pairs(&mut self) -> Result<Vec<[[spliff_core::E4; 2]; 2]>, ProveError>;
}

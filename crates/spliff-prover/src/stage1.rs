//! Device boundary for the shared-column protocol. A legacy replay fold
//! cannot be unpacked into the columns used by the link sumchecks.
use crate::ProveError;
use spliff_verify::links::fold::Row;

/// One call per panel, in logical row order. Each column holds `pack`
/// contiguous rows, then zero padding to the next 256-bit boundary.
pub type TraceSink<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<(), ProveError> + 'a;

/// Standalone Stage 1, including all tables and partial panels. The
/// transcript binds C before drawing J, then Y, G and any link claims
/// before drawing a single shared K by 18 challenge. No panel beta.
pub struct GlobalFold {
    /// [K, rank, prime, frequency]
    pub images: Vec<u32>,
    /// Packed symmetric G, indexed by max(i,j)*(max(i,j)+1)/2 + min(i,j).
    pub gram: Vec<u32>,
    /// Column-major Bin1 responses, 256 signed integers per column.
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

/// A single standalone proof owns this session through the Alpha round.
/// The prover controls the transcript and commits each result before
/// supplying the next challenge. Columns are shared across all tables.
pub trait ResidentFold {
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
    /// Gather only the requested 64-wire words per row for link sumchecks.
    fn link_words(&mut self, table: usize, indices: &[u32]) -> Result<Vec<u64>, ProveError>;
    /// Column-major Y and the lower triangle of the global Gram matrix.
    fn project(&mut self, j: &TensorBin1) -> Result<(Vec<i32>, Vec<u32>), ProveError>;
    /// Per table, [live panel, wire, challenge].
    fn fold(&mut self, alpha: &[Row]) -> Result<Vec<Vec<Row>>, ProveError>;
}

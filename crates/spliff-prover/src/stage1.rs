//! Device boundary for the shared-column protocol. A legacy replay fold
//! cannot be unpacked into the columns used by the link sumchecks.
use crate::{
    binary::{linear_zero, transpose, virtual_bits},
    ProveError,
};
use rayon::prelude::*;
use spliff_core::{BitSliceOp, TableSpec};
use spliff_verify::links::fold::{Layout, Row};
use zeroize::Zeroizing;

/// Check a block of row-major public inputs and load their wire planes.
pub(crate) fn public_planes(
    planes: &mut [u64],
    words: &[u32],
    statement: &[u8],
    bit_offset: usize,
) -> Result<(), ProveError> {
    let ties = planes.len();
    let stride = ties.div_ceil(32);
    for (i, group) in planes.chunks_mut(64).enumerate() {
        let mut tile = [0; 64];
        let mask = u64::MAX >> (64 - group.len());
        for (r, row) in words.chunks_exact(stride).enumerate() {
            let src = &row[2 * i..];
            let bits = u64::from(src[0]) | (u64::from(src.get(1).copied().unwrap_or(0)) << 32);
            let start = bit_offset + r * ties + i * 64;
            if bits & mask != statement_word(statement, start, group.len()) {
                return Err(ProveError::InvalidRow);
            }
            tile[r] = bits;
        }
        let rows = words.len() / stride;
        if rows * group.len() < 192 {
            // A full transpose takes six stages of 32 pair exchanges.
            for (j, dst) in group.iter_mut().enumerate() {
                *dst = tile[..rows]
                    .iter()
                    .rev()
                    .fold(0, |x, &v| (x << 1) | ((v >> j) & 1));
            }
        } else {
            transpose(&mut tile);
            group.copy_from_slice(&tile[..group.len()]);
        }
    }
    Ok(())
}

/// Both host evaluation and device import check the exact planes used for
/// the commitment. Unused lanes are zero and excluded from one-hot counts.
pub(crate) fn check_planes(
    spec: &TableSpec,
    l: &Layout,
    t: usize,
    planes: &[u64],
    live: u64,
    parallel: bool,
) -> Result<(), ProveError> {
    if planes[0] != 0 || planes[1] != live {
        return Err(ProveError::InvalidRow);
    }
    for c in &l.chunks[t] {
        let base = c.base_wire as usize;
        let mut seen = 0;
        let mut dup = 0;
        for &bits in &planes[base..][..1 << c.log_width] {
            dup |= seen & bits;
            seen |= bits;
        }
        if seen != live || dup != 0 {
            return Err(ProveError::InvalidRow);
        }
    }
    for &(_, c, limit) in l.windows.iter().filter(|x| x.0 == t) {
        let base = c.base_wire as usize;
        if planes[base..][limit..1 << c.log_width]
            .iter()
            .any(|&x| x != 0)
        {
            return Err(ProveError::InvalidRow);
        }
    }
    let valid = |g: &spliff_core::srel::SparseRow| {
        if g.is_linear() {
            // On very short weighted tables a ripple carry through every
            // coefficient bit costs more than accumulating the active lanes.
            if live <= u16::MAX as u64 && g.linear_terms().is_none() {
                let mut sums = [0i128; 16];
                for (i, c) in g.coefficients() {
                    let mut mask = planes[i as usize];
                    while mask != 0 {
                        sums[mask.trailing_zeros() as usize] += i128::from(c);
                        mask &= mask - 1;
                    }
                }
                return sums.iter().all(|&x| x == 0);
            }
            linear_zero(g, planes)
        } else {
            virtual_bits(g, planes, |_| {}).is_some()
        }
    };
    // Small device batches can still contain very wide circuits.
    let ok = if parallel && spec.constraints.len() >= 4096 {
        spec.constraints.par_iter().all(valid)
    } else {
        spec.constraints.iter().all(valid)
    };
    ok.then_some(()).ok_or(ProveError::InvalidRow)
}

mod packed;
pub(crate) use packed::PackedHints;
pub use packed::{packed_hint_stride, packed_hints};

/// Validated schedule and public input range for one table.
pub(crate) struct Trace<'a> {
    pub spec: &'a TableSpec,
    pub layout: &'a Layout,
    pub table: usize,
    pub statement: &'a [u8],
    pub public: usize,
}

impl Trace<'_> {
    /// Fill whole, word-padded rows. The folded prover supplies its final
    /// storage. The explicit matrix reuses a bounded slab across panels.
    pub fn evaluate(
        &self,
        stream: &dyn crate::TableInputStream,
        first: usize,
        dst: &mut [u64],
    ) -> Result<(), ProveError> {
        let spec = self.spec;
        let nw = spec.num_wires as usize;
        let wr = nw.div_ceil(64);
        let pt = spec.public_ties as usize;
        let nh = spec.num_hints as usize;
        let pw = pt.div_ceil(32);
        let rows = dst.len() / wr;
        let batch = rows.clamp(1, 4096);
        if self.try_packed(stream, first, dst)? {
            return Ok(());
        }
        let mut words = vec![0; batch * pw];
        let mut hints = Zeroizing::new(vec![0; nh * batch.div_ceil(32)]);
        for (i, out) in dst.chunks_mut(batch * wr).enumerate() {
            let start = first + i * batch;
            let count = out.len() / wr;
            let pitch = count.div_ceil(32);
            let public = &mut words[..count * pw];
            let planes = &mut hints[..nh * pitch];
            if i != 0 {
                planes.fill(0);
                public.fill(0);
            }
            stream.fill_batch(start as u64, count, public, planes);
            out.par_chunks_mut(64 * wr).enumerate().try_for_each_init(
                || Zeroizing::new(vec![0u64; nw]),
                |wp, (b, rows)| {
                    let r0 = b * 64;
                    let len = rows.len() / wr;
                    let live_mask = u64::MAX >> (64 - len);
                    wp[1] = live_mask;
                    public_planes(
                        &mut wp[2..2 + pt],
                        &public[r0 * pw..(r0 + len) * pw],
                        self.statement,
                        self.public + (start + r0) * pt,
                    )?;
                    evaluate_u64_planes(spec, wp, &hints, pitch, r0, len, live_mask);
                    check_planes(spec, self.layout, self.table, wp, live_mask, count < 256)?;
                    for (j, src) in wp.chunks(64).enumerate() {
                        let mut tile = [0; 64];
                        tile[..src.len()].copy_from_slice(src);
                        transpose(&mut tile);
                        for (row, word) in rows.chunks_exact_mut(wr).zip(tile) {
                            row[j] = word;
                        }
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }
}

// Schedule validation guarantees every source has been written. Unused
// destinations stay zero in the worker scratch across consecutive blocks.
fn evaluate_u64_planes(
    spec: &TableSpec,
    wp: &mut [u64],
    hint_planes: &[u32],
    pitch: usize,
    r0: usize,
    len: usize,
    live_mask: u64,
) {
    // Each hint plane spans at most two words in this block.
    let w32 = r0 / 32;
    for op in &spec.forward_schedule {
        match *op {
            BitSliceOp::Hint { dst, hint_idx } => {
                let i = hint_idx as usize * pitch + w32;
                let lo = u64::from(hint_planes[i]);
                let hi = if len > 32 {
                    u64::from(hint_planes[i + 1])
                } else {
                    0
                };
                wp[dst as usize] = (lo | (hi << 32)) & live_mask;
            }
            BitSliceOp::And { dst, a, b } => {
                wp[dst as usize] = wp[a as usize] & wp[b as usize];
            }
            BitSliceOp::Xor { dst, a, b } => {
                wp[dst as usize] = wp[a as usize] ^ wp[b as usize];
            }
            BitSliceOp::Not { dst, a } => {
                wp[dst as usize] = live_mask ^ wp[a as usize];
            }
            BitSliceOp::Maj3 { dst, a, b, c } => {
                let (wa, wb, wc) = (wp[a as usize], wp[b as usize], wp[c as usize]);
                wp[dst as usize] = (wa & wb) ^ ((wa ^ wb) & wc);
            }
            BitSliceOp::PopCount { dst, ref inputs } => {
                let bits = spliff_core::srel::popcount_planes(
                    inputs,
                    0,
                    |i| wp[i as usize],
                    |a, b, c| (a ^ b ^ c, (a & b) ^ ((a ^ b) & c)),
                );
                let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                wp[dst as usize..][..n].copy_from_slice(&bits[..n]);
            }
            BitSliceOp::SkipAdd {
                dst_lo,
                dst_hi,
                inputs,
            } => {
                let [a, b, c, d, e, f, g] = inputs.map(|ix| wp[ix as usize]);
                let maj = |x: u64, y: u64, z: u64| (x & y) ^ ((x ^ y) & z);
                let x = maj(a, b, c);
                let y = maj(d, e, f);
                let z = maj(a ^ b ^ c, d ^ e ^ f, g);
                wp[dst_lo as usize] = x ^ y ^ z;
                wp[dst_hi as usize] = maj(x, y, z);
            }
        }
    }
}

/// Scalar scratch for small unlinked direct proofs.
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
    /// Reuse the C and Z stripes of this proof in their W0 positions.
    /// Only the other tree levels, low digits and fresh pads need a reader.
    fn encode<'a>(
        self: Box<Self>,
        _source: DigitSource<'_>,
        _width: usize,
        _layout: &FoldedLayout,
    ) -> Result<Box<dyn DigitsHandle + 'a>, ProveError>
    where
        Self: 'a,
    {
        Err(ProveError::Unsupported)
    }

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
    /// Return this table's complete set of images while the other
    /// tables stay resident for the common projection and fold.
    fn b4_table_images(&mut self, table: usize) -> Result<Vec<u32>, ProveError> {
        if table == 0 {
            self.b4_images()
        } else {
            Err(ProveError::Unsupported)
        }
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
    /// The same contractions for one table of a linked bundle. The
    /// accelerator returns live groups only, just like b4_table_images.
    fn b4_table_contractions(
        &mut self,
        _table: usize,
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
    /// Can this session encode B4 W0 using its retained trees?
    fn supports_b4_w0(&self) -> bool {
        false
    }

    /// Keep the Y and G planes for B4, including the fresh Gram pads.
    fn retain_b4_yg(&mut self) {}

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
pub type Radix4Bind<'a> = dyn FnMut([spliff_core::E4; 6]) -> Option<[spliff_core::E4; 4]> + 'a;

/// Materialized E4 values per active row in the coefficient rounds.
/// The eight-value schedule regenerates earlier folds from the code
/// lookup and public challenges. It never changes the transcript order.
/// Resolve this once per process so scratch sizing agrees with execution.
pub fn range_pitch(default: usize) -> usize {
    static EIGHT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let compact = EIGHT.get_or_init(|| {
        let enabled = std::env::var_os("SPLIFF_RANGE_PITCH").is_some_and(|v| v == "8");
        #[cfg(feature = "folded-profile")]
        if std::env::var_os("SPLIFF_FOLDED_ROUTES").is_some_and(|v| v == "1") {
            use std::io::Write;
            let policy = if enabled { "8" } else { "auto" };
            let _ = writeln!(std::io::stderr().lock(), "range_policy={policy}");
        }
        enabled
    });
    if *compact {
        8
    } else {
        default
    }
}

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
        let mut rows = Zeroizing::new(vec![[0; 64]; self.rings]);
        self.fill(0, &mut rows)?;
        Ok(rows)
    }

    /// Pack the remaining host segments for one upload. In particular,
    /// never visit alignment gaps or the retained C and Z input levels.
    pub fn gather(
        &self,
        ranges: &[(usize, usize)],
    ) -> Result<Zeroizing<Vec<[i16; 64]>>, ProveError> {
        let n = ranges
            .iter()
            .try_fold(0usize, |n, &(_, len)| n.checked_add(len))
            .filter(|&n| n <= self.rings)
            .ok_or(ProveError::Layout)?;
        let mut out = Zeroizing::new(vec![[0; 64]; n]);
        let mut cursor = 0;
        for &(first, len) in ranges {
            self.fill(first, &mut out[cursor..cursor + len])?;
            cursor += len;
        }
        Ok(out)
    }

    fn fill(&self, first: usize, rows: &mut [[i16; 64]]) -> Result<(), ProveError> {
        if first > self.rings || rows.len() > self.rings - first {
            return Err(ProveError::Layout);
        }
        let bias = if self.narrow { 16384 } else { 32768 };
        rows.par_iter_mut().enumerate().try_for_each(|(i, dst)| {
            *dst = crate::pcs::checked_ring((self.read)(first + i), bias)
                .ok_or(ProveError::InvalidRow)?;
            Ok(())
        })
    }

    /// Run the reader outside the engine lock and reuse one checked page.
    pub fn stripes(
        &self,
        size: usize,
        mut send: impl FnMut(usize, &[[i16; 64]]) -> Result<(), ProveError>,
    ) -> Result<(), ProveError> {
        if size == 0 {
            return Err(ProveError::Layout);
        }
        let mut page = Zeroizing::new(vec![[0; 64]; size.min(self.rings)]);
        for first in (0..self.rings).step_by(size) {
            let rows = &mut page[..size.min(self.rings - first)];
            self.fill(first, rows)?;
            send(first, rows)?;
        }
        Ok(())
    }
}

use spliff_core::E4;
use spliff_verify::links::fold::TAU;

/// Digit offsets are in logical rings, before radix-four expansion.
#[derive(Clone, Copy)]
pub struct W0Z {
    pub start: usize,
    pub panel: usize,
    pub plane: usize,
}

impl W0Z {
    pub(crate) fn table(fl: &FoldedLayout, t: usize) -> Self {
        Self {
            start: fl.w0_z_levels[0].0.offset + fl.z_segs[t].offset,
            panel: fl.w_pad_rings[t],
            plane: fl.p_pad[t] * fl.w_pad_rings[t],
        }
    }

    fn valid(self, rings: usize) -> bool {
        self.panel.is_power_of_two()
            && self.plane.is_power_of_two()
            && self.panel <= self.plane
            && self.plane <= rings.saturating_sub(self.start) / TAU
    }
}

/// The original single-table inputs are also valid one-element batches.
pub trait W0GramSpec {
    fn tables(&self, z: W0Z, panels: usize, rows: usize) -> Vec<W0GramTable<'_>>;
}

impl W0GramSpec for TableSpec {
    fn tables(&self, z: W0Z, panels: usize, rows: usize) -> Vec<W0GramTable<'_>> {
        vec![W0GramTable {
            z,
            panels,
            rows,
            spec: self,
            partial: false,
        }]
    }
}

#[derive(Clone, Copy)]
pub struct W0GramTable<'a> {
    pub z: W0Z,
    pub panels: usize,
    pub rows: usize,
    pub spec: &'a TableSpec,
    pub partial: bool,
}

impl W0GramSpec for Vec<W0GramTable<'_>> {
    fn tables(&self, _: W0Z, _: usize, _: usize) -> Vec<W0GramTable<'_>> {
        self.clone()
    }
}

pub struct W0Gram<'a> {
    pub z: W0Z,
    pub panels: usize,
    pub rows: usize,
    pub spec: &'a dyn W0GramSpec,
    pub lambda: &'a [E4; TAU],
    pub mu: &'a [E4; TAU],
    pub diag: E4,
}

/// Physical wires precede the public forms in the device scratch. For a
/// partial table the forms include every `(wire, active - wire)` pair.
/// Discard the physical scratch prefix before binding.
pub struct W0Cone {
    pub z: W0Z,
    pub panels: usize,
    pub wires: usize,
    pub rows: usize,
    pub skip: usize,
    pub forms: Vec<u32>,
}

/// Each axis has an implicit zero suffix. The reduction kernels support
/// any width, so only pad to the largest actual table on each axis.
pub struct W0Grid {
    pub tables: Vec<W0Cone>,
    pub panels: usize,
    pub rows: usize,
    pub full: usize,
    pub scratch: usize,
}

impl W0Gram<'_> {
    pub fn grid(&self, rings: usize) -> Option<W0Grid> {
        let tables = self.spec.tables(self.z, self.panels, self.rows);
        let panels = tables.iter().map(|t| t.panels).max()?;
        let rows = tables.iter().map(|t| t.rows).max()?;
        let groups = panels.checked_mul(tables.len())?;
        let full = groups.checked_mul(rows)?;
        if full > 1 << 25 {
            return None;
        }
        let tables = tables
            .into_iter()
            .map(|t| t.cone(rings))
            .collect::<Option<Vec<_>>>()?;
        let mut scratch = groups * rows.div_ceil(2);
        for table in &tables {
            if tables.len() > 1 || table.skip > 0 {
                scratch = scratch.max(table.panels * (table.rows + table.skip));
            }
        }
        Some(W0Grid {
            tables,
            panels,
            rows,
            full,
            scratch,
        })
    }
}

impl W0GramTable<'_> {
    fn cone(self, rings: usize) -> Option<W0Cone> {
        let Self {
            z,
            panels,
            rows,
            spec,
            partial,
        } = self;
        let wires = spec.num_wires as usize;
        if !z.valid(rings)
            || wires < 2
            || wires > z.panel * 64
            || !(1..=65535).contains(&panels)
            || panels > z.plane / z.panel
            || rows > (1 << 25) / panels
            || rows != spliff_verify::folded::table_v_count(spec, partial)
        {
            return None;
        }
        let mut offsets = vec![0];
        let mut terms = Vec::new();
        let mut append = |form: &mut dyn Iterator<Item = (u32, i64)>| {
            for (i, c) in form {
                if i >= spec.num_wires || i >= 1 << 28 {
                    return None;
                }
                // Each word encodes a signed power of two up to 128.
                // A general small coefficient can use several words.
                let mut n = c.unsigned_abs();
                if n > 256 {
                    return None;
                }
                while n != 0 {
                    let shift = n.ilog2().min(7);
                    terms.push((i << 4) | (shift << 1) | u32::from(c < 0));
                    n -= 1 << shift;
                }
            }
            offsets.push(u32::try_from(terms.len()).ok()?);
            Some(())
        };
        let skip = if partial { wires } else { 0 };
        if partial {
            for i in 0..spec.num_wires {
                append(&mut [(i, 1)].into_iter())?;
                append(&mut [(1, 1), (i, -1)].into_iter())?;
            }
        }
        for g in spec.constraints.iter().filter(|g| !g.is_linear()) {
            if let Some(product) = g.bilinear() {
                for mut form in product.cone_forms() {
                    append(&mut form)?;
                }
            } else {
                append(&mut g.coefficients())?;
                if let Some((a, b)) = g.mul_pair {
                    append(
                        &mut [(a, 1), (b, 1)]
                            .into_iter()
                            .chain(g.coefficients().map(|(i, c)| (i, c.saturating_mul(-2)))),
                    )?;
                }
            }
        }
        if offsets.len() != rows + skip - wires + 1 {
            return None;
        }
        offsets.extend(terms);
        Some(W0Cone {
            z,
            panels,
            wires,
            rows,
            skip,
            forms: offsets,
        })
    }
}

/// One coefficient basis shared by disjoint weighted blocks. Blocks in
/// different matrices may overlap and their linear weights must add.
pub struct W0Matrix<'a> {
    pub base: &'a [[E4; 64]],
    pub blocks: Vec<(usize, E4)>,
}

/// A tensor over the global (table, panel, wire) coordinates, or a single
/// plane with no gaps. Physical Z panels can be narrower than the J pitch.
pub trait W0Tensor {
    fn tensor(&self) -> &TensorBin1;
    fn planes(&self, z: W0Z) -> Vec<W0Z>;
}

impl W0Tensor for TensorBin1 {
    fn tensor(&self) -> &TensorBin1 {
        self
    }
    fn planes(&self, z: W0Z) -> Vec<W0Z> {
        vec![z]
    }
}

pub struct W0TableTensor<'a> {
    pub j: &'a TensorBin1,
    pub planes: &'a [W0Z],
}

impl W0Tensor for W0TableTensor<'_> {
    fn tensor(&self) -> &TensorBin1 {
        self.j
    }
    fn planes(&self, _: W0Z) -> Vec<W0Z> {
        self.planes.to_vec()
    }
}

impl core::ops::Deref for dyn W0Tensor + '_ {
    type Target = TensorBin1;
    fn deref(&self) -> &Self::Target {
        self.tensor()
    }
}

pub struct W0Linear<'a> {
    pub rings: usize,
    pub matrices: Vec<W0Matrix<'a>>,
    pub z: W0Z,
    pub j: &'a dyn W0Tensor,
    pub eta: &'a [E4; BIN1_R],
    pub beta: &'a [E4; TAU],
}

pub struct W0Plane<'a> {
    pub z: W0Z,
    pub first: usize,
    tensor: &'a TensorBin1,
    local: Option<TensorBin1>,
}

impl W0Plane<'_> {
    pub fn tensor(&self) -> &TensorBin1 {
        self.local.as_ref().unwrap_or(self.tensor)
    }
    pub fn columns(&self) -> usize {
        BIN1_R << (self.tensor().l3 - 6)
    }
}

impl W0Linear<'_> {
    /// Restrict public signs to each physical plane before uploading.
    /// Fixed table bits select a slice, missing panel and wire bits are
    /// zero. Both the contraction and its transpose use the same slice.
    pub fn projections(&self) -> Option<Vec<W0Plane<'_>>> {
        let planes = self.j.planes(self.z);
        if planes.iter().any(|z| !z.valid(self.rings)) {
            return None;
        }
        let w = planes.iter().map(|z| z.panel).max()?.ilog2() as usize + 6;
        let p = planes.iter().map(|z| z.plane / z.panel).max()?.ilog2() as usize;
        let bits = w + p + planes.len().next_power_of_two().ilog2() as usize;
        let j = self.j.tensor();
        if bits > MAX_LOG_J
            || [j.l1, j.l2, j.l3].iter().any(|&l| l > 24)
            || j.l1 + j.l2 + j.l3 != bits
            || j.s1.len() != BIN1_R << j.l1
            || j.s2.len() != BIN1_R << j.l2
            || j.b3.len() != BIN1_R << j.l3
            || j.s1
                .iter()
                .chain(&j.s2)
                .chain(&j.b3)
                .any(|&v| !(-1..=1).contains(&v))
        {
            return None;
        }
        let mut first = 0;
        let mut out = Vec::with_capacity(planes.len());
        for (t, z) in planes.into_iter().enumerate() {
            let variable = (z.panel as u64 * 64 - 1) | (((z.plane / z.panel - 1) as u64) << w);
            let fixed = (t as u64) << (w + p);
            let local = if j.l3 >= 6 && variable == (1u64 << bits) - 1 {
                None
            } else {
                Some(restrict_tensor(j, variable, fixed)?)
            };
            let plane = W0Plane {
                z,
                first,
                tensor: j,
                local,
            };
            first += plane.columns();
            if first > 1 << 18 {
                return None;
            }
            out.push(plane);
        }
        Some(out)
    }
}

fn restrict_tensor(j: &TensorBin1, variable: u64, fixed: u64) -> Option<TensorBin1> {
    // Select one Boolean slice of each factor. Enumerating the variable
    // bits from low to high preserves the physical order within a plane.
    let axis = |src: &[i8], shift: usize, bits: usize| {
        let mask = (1u64 << bits) - 1;
        let mut live = (variable >> shift) & mask;
        let len = live.count_ones() as usize;
        if len > 14 {
            return None;
        }
        let mut index = vec![((fixed >> shift) & mask) as usize];
        while live != 0 {
            let bit = live & live.wrapping_neg();
            for i in 0..index.len() {
                index.push(index[i] | bit as usize);
            }
            live ^= bit;
        }
        let mut signs = Vec::with_capacity(BIN1_R << len);
        for row in src.chunks_exact(1 << bits) {
            signs.extend(index.iter().map(|&i| row[i]));
        }
        Some((len, signs))
    };
    let (mut l1, mut s1) = axis(&j.s1, j.l2 + j.l3, j.l1)?;
    let (mut l2, mut s2) = axis(&j.s2, j.l3, j.l2)?;
    let (mut l3, mut b3) = axis(&j.b3, 0, j.l3)?;
    // The kernel binds six coefficient bits inside b3. Fuse whole
    // factors when a small tensor splits those bits across axes.
    for _ in 0..2 {
        if l3 >= 6 {
            break;
        }
        if l2 + l3 > 14 {
            return None;
        }
        let mut inner = Vec::with_capacity(BIN1_R << (l2 + l3));
        for (mid, low) in s2.chunks_exact(1 << l2).zip(b3.chunks_exact(1 << l3)) {
            for &sign in mid {
                inner.extend(low.iter().map(|&x| sign * x));
            }
        }
        b3 = inner;
        l3 += l2;
        (l2, s2) = (l1, s1);
        (l1, s1) = (0, vec![1; BIN1_R]);
    }
    (l3 >= 6).then_some(TensorBin1 {
        l1,
        l2,
        l3,
        s1,
        s2,
        b3,
    })
}

/// Host transcript callback for a quadratic round at 0 and 2.
pub type W0Bind<'a> = dyn FnMut([E4; 2]) -> Option<E4> + 'a;

/// Proof-local copy of one non-leaf's signed digits, in block order.
/// The handle belongs to the engine which accepted the upload, including
/// when that engine was selected through a composite. No host pointer cache.
pub trait DigitsHandle {
    /// Optional narrow B4 reductions. Unsupported is permitted only
    /// before the first bind, so the host can replay the entire reduction.
    fn gram(&self, _input: &W0Gram<'_>, _bind: &mut W0Bind<'_>) -> Result<[E4; 2], ProveError> {
        Err(ProveError::Unsupported)
    }

    fn linear(&self, _input: &W0Linear<'_>, _bind: &mut W0Bind<'_>) -> Result<[E4; 2], ProveError> {
        Err(ProveError::Unsupported)
    }

    fn b4_adjoint(
        &self,
        _shifted: &[[E4; 256]],
        _u: &[E4; 64],
    ) -> Result<Vec<[E4; 256]>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Commit a full-width upper tree level in signed coefficient order.
    fn upper_blocks(
        &self,
        _key: &[[u64; 128]],
        _rings: &[[i32; 64]],
    ) -> Result<Vec<BlockSpectrum>, ProveError> {
        Err(ProveError::Unsupported)
    }

    /// Recover signed digits only if the device declines a later pass.
    fn download(&self, out: &mut [i8]) -> Result<(), ProveError>;
    /// One product per logical block. The row stride is key.len() / S1_RANK,
    /// which may exceed the block width passed to resident_digits.
    fn blocks(&self, key: &[[u64; 128]]) -> Result<Vec<BlockSpectrum>, ProveError>;

    /// An optional logical-to-physical map lets identical zero blocks
    /// share a single inverse transform as well as the frequency dot.
    fn indexed_blocks(
        &self,
        key: &[[u64; 128]],
    ) -> Result<(Vec<BlockSpectrum>, Option<&[usize]>), ProveError> {
        Ok((self.blocks(key)?, None))
    }

    fn partials(
        &self,
        weights: &[spliff_core::E4],
    ) -> Result<Vec<[spliff_core::E4; 64]>, ProveError>;
    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Result<(), ProveError>;

    /// Reserve the whole reduction before the host mutates the transcript.
    fn range(&self, weights: Radix4Weights<'_>) -> Result<Box<dyn DigitRange + '_>, ProveError>;

    /// Large streamed layers can evaluate the two ring equality vectors
    /// one device shard at a time. Contiguous backends use the dense ABI.
    fn range_from_points(
        &self,
        linear: &spliff_verify::pcs::layers::Linear<'_>,
        low: &[spliff_core::E4],
        tau_lo: &[spliff_core::E4],
        tau_point: &[spliff_core::E4],
    ) -> Result<Box<dyn DigitRange + '_>, ProveError> {
        use spliff_verify::tensor_bin1::eq_e4;
        self.range(Radix4Weights {
            linear,
            high: &eq_e4(&linear.point[6..]),
            low,
            tau_hi: &eq_e4(tau_point),
            tau_lo,
        })
    }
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

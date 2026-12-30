//! Panel layout shared by CPU and accelerator backends. Logical row t lives at offset
//! (t % pack) * num_wires in column t / pack, with no gaps between rows.
use crate::b4::{Plan, P};
use spliff_core::{field::B4_RANK as R, B4Ring, BitSliceOp, PrivacyMode, TableSpec};
use spliff_prover::{EngineTelemetry, FoldedTableState, TableInputStream};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

pub const K: usize = 128;
/// Replay binds 256 signed rows as i32. Folded receipts use TensorBin1
/// and the global u64 Gram in spliff-prover.
pub const PROJECTIONS: usize = 256;
pub const MAX_WIDTH: usize = 524_288;

/// Keep W below 2 MiB even for single-row columns in large hash circuits.
pub fn panel_cols(width: usize) -> usize {
    spliff_core::b4::layout(width)
        .expect("unsupported table width")
        .1
}

struct SignedMasks {
    diff: Vec<u32>,
    bias: Vec<i32>,
}

// Keep only potentially occupied words outside wide selectors. A partial
// word keeps its dense complement. The fold reuses the compact columns.
pub(super) struct CompactProjection {
    source_stride: usize,
    words: Vec<(usize, u32)>,
    pub gather: bool,
    masks: OnceLock<(SignedMasks, Vec<u32>)>,
}

impl CompactProjection {
    fn new(live: &[bool], hot: &spliff_core::b4::OneHotPlan) -> Option<Self> {
        // Tiny selectors are cheaper as packed popcounts. Use the original
        // SIMD or Accelerate path when compaction would save little work.
        let gather = !hot.chunks.is_empty()
            && hot.chunks.iter().map(|c| c[1] as usize).sum::<usize>() >= 128 * hot.chunks.len();
        let exclude = if gather { &hot.mask[..] } else { &[] };
        let plan = Self::from_mask(live.len(), exclude, |i| live[i]);
        (plan.words.len() * 4 <= live.len() * 3).then_some(plan)
    }

    pub(super) fn from_mask(
        source_stride: usize,
        exclude: &[u32],
        live: impl Fn(usize) -> bool,
    ) -> Self {
        let gather = !exclude.is_empty();
        let words = (0..source_stride)
            .filter_map(|i| {
                let keep = if gather { !exclude[i] } else { u32::MAX };
                (keep != 0 && live(i)).then_some((i, keep))
            })
            .collect();
        Self {
            source_stride,
            words,
            gather,
            masks: OnceLock::new(),
        }
    }

    pub fn project(
        &self,
        isa: crate::Isa,
        masks: &[u32],
        w: &[u32],
        selected: &[(usize, usize)],
        packed: &mut Vec<u32>,
        y: &mut Vec<i32>,
    ) {
        let source = self.source_stride;
        let cols = w.len() / source;
        let stride = self.words.len();
        let (pos, neg) = masks.split_at(masks.len() / 2);
        let rows = pos.len() / source;
        packed.clear();
        if stride == 0 {
            y.clear();
            y.resize(cols.checked_mul(rows).expect("projection size"), 0);
        } else {
            let (signed, minus) = self.masks.get_or_init(|| {
                let mut diff = Vec::with_capacity(stride * rows);
                let mut minus = Vec::with_capacity(stride * rows);
                let mut bias = Vec::with_capacity(rows);
                for (a, b) in pos.chunks_exact(source).zip(neg.chunks_exact(source)) {
                    let mut count = 0;
                    for &(j, mask) in &self.words {
                        let d = (a[j] ^ b[j]) & mask;
                        diff.push(d);
                        minus.push(b[j]);
                        count += (d & b[j]).count_ones() as i32;
                    }
                    bias.push(count);
                }
                (SignedMasks { diff, bias }, minus)
            });
            packed.reserve(cols * stride);
            for col in w.chunks_exact(source) {
                packed.extend(self.words.iter().map(|&(j, mask)| col[j] & mask));
            }
            crate::product::signed_counts_into(
                isa,
                &signed.diff,
                minus,
                &signed.bias,
                packed,
                stride,
                y,
            );
        }
        if self.gather {
            for ((row, a), b) in y
                .chunks_exact_mut(cols)
                .zip(pos.chunks_exact(source))
                .zip(neg.chunks_exact(source))
            {
                for &(col, bit) in selected {
                    row[col] += crate::b4::sign_at(a, b, bit);
                }
            }
        }
    }

    pub fn fold(
        &self,
        isa: crate::Isa,
        packed: &[u32],
        selected: &[(usize, usize)],
        alpha: &[i8],
        partial: &mut Vec<i32>,
        z: &mut [i32],
    ) {
        z.fill(0);
        if !self.words.is_empty() {
            crate::product::fold_into(isa, packed, self.words.len(), alpha, partial);
            for (&(j, _), block) in self.words.iter().zip(partial.chunks_exact(32)) {
                z[j * 32..][..32].copy_from_slice(block);
            }
        }
        for &(col, bit) in selected {
            z[bit] += i32::from(alpha[col]);
        }
    }
}

pub struct Session<'a> {
    pub spec: &'a TableSpec,
    pub rows: u64,
    pub pack: usize,
    pub stride: usize,
    pub cone: crate::cone::Cone,
    pub hot: spliff_core::b4::OneHotPlan,
    pub vstride: usize,
    pub plan: Arc<Plan>,
    pub capacity: usize,
    #[cfg(target_os = "macos")]
    projection: OnceLock<crate::accelerate::Projection>,
    signed_j: OnceLock<SignedMasks>,
    pub j: Vec<u32>,
    pub count: usize,
    pub seed: [u8; 32],
    occupancy: Vec<u32>,
    pub(super) plane_runs: Vec<std::ops::Range<usize>>,
    pub(super) compact: Option<CompactProjection>,
    pub(super) gram_words: Vec<usize>,
    pub privacy: PrivacyMode,
    traced_rows: AtomicU64,
}

#[derive(Default)]
pub struct Panel {
    pub index: usize,
    pub start: u64,
    pub rows: usize,
    pub cols: usize,
    pub active: Vec<u32>,
    pub alpha: Vec<i8>,
    pub root: Option<[u8; 32]>,
}

#[derive(Default)]
pub struct Products {
    pub cm: Vec<B4Ring>,
    pub gram: Vec<i32>,
    pub bin1: Vec<i32>,
    pub z: Vec<i32>,
    pub trace_ms: f64,
}

// Lower and upper bounds on a wire in live rows. Padding is always zero.
// A hint can be either value, even when a particular batch is all zero.
fn possible(spec: &TableSpec) -> Vec<[bool; 2]> {
    let mut w = vec![[false; 2]; spec.num_wires as usize];
    w[1] = [true; 2];
    w[2..2 + spec.public_ties as usize].fill([false, true]);
    // A bit can change only at a multiple of its place value.
    let digit = |lo: usize, hi: usize, j: usize| {
        if lo >> j == hi >> j {
            [(lo >> j) & 1 != 0; 2]
        } else {
            [false, true]
        }
    };
    for op in &spec.forward_schedule {
        use BitSliceOp::*;
        let set = |w: &mut [[bool; 2]], dst: u32, v| {
            assert!(dst >= 2 + spec.public_ties);
            w[dst as usize] = v;
        };
        let bit = |i: u32| w[i as usize];
        let bounds = |inputs: &[u32]| {
            inputs.iter().fold((0, 0), |(lo, hi), &i| {
                let [l, h] = bit(i);
                (lo + usize::from(l), hi + usize::from(h))
            })
        };
        let (dst, v) = match *op {
            Hint { dst, hint_idx } => {
                assert!(hint_idx < spec.num_hints);
                (dst, [false, true])
            }
            Not { dst, a } => (dst, [!bit(a)[1], !bit(a)[0]]),
            And { dst, a, b } => (dst, [0, 1].map(|j| bit(a)[j] & bit(b)[j])),
            Xor { dst, a, b } => {
                let [al, ah] = bit(a);
                let [bl, bh] = bit(b);
                (
                    dst,
                    [(al & !bh) | (bl & !ah), a != b && ((ah & !bl) | (bh & !al))],
                )
            }
            Maj3 { dst, a, b, c } => (
                dst,
                [0, 1].map(|j| {
                    let [x, y, z] = [a, b, c].map(|i| bit(i)[j]);
                    (x & y) | (y & z) | (z & x)
                }),
            ),
            PopCount { dst, ref inputs } => {
                let (lo, hi) = bounds(inputs);
                for j in 0..spliff_core::srel::popcount_width(inputs.len()).unwrap() {
                    set(&mut w, dst + j as u32, digit(lo, hi, j));
                }
                continue;
            }
            SkipAdd {
                dst_lo,
                dst_hi,
                inputs,
            } => {
                assert_ne!(dst_lo, dst_hi);
                let (lo, hi) = bounds(&inputs);
                set(&mut w, dst_hi, digit(lo, hi, 2));
                (dst_lo, digit(lo, hi, 1))
            }
        };
        set(&mut w, dst, v);
    }
    w
}

// A transpose kernel takes whole 64-wire blocks. Coalesce neighbors so
// dense schedules still issue a single call per tile.
fn plane_runs(w: &[[bool; 2]]) -> Vec<std::ops::Range<usize>> {
    let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, block) in w.chunks(64).enumerate() {
        if block.iter().any(|x| x[1]) {
            let start = i * 64;
            match runs.last_mut() {
                Some(last) if last.end == start => last.end += 64,
                _ => runs.push(start..start + 64),
            }
        }
    }
    if runs.len() == 1 && runs[0].end == w.len().next_multiple_of(64) {
        runs.clear();
    }
    runs
}

// Concatenated rows can straddle a word. Include all virtual coordinates
// even when the physical prefix ends in the same word as a cone form.
fn occupied_words(w: &[[bool; 2]], width: usize, pack: usize, stride: usize) -> Vec<bool> {
    let mut live = vec![false; stride];
    for row in 0..pack {
        let start = row * width;
        for (i, x) in w.iter().enumerate() {
            live[(start + i) / 32] |= x[1];
        }
        if width > w.len() {
            live[(start + w.len()) / 32..(start + width).div_ceil(32)].fill(true);
        }
    }
    live
}

fn xof(seed: &[u8; 32], label: &[u8], idx: usize) -> blake3::OutputReader {
    let mut h = blake3::Hasher::new_keyed(seed);
    h.update(label)
        .update(&(idx as u64).to_le_bytes())
        .finalize_xof()
}

// Share the public prefix across tables and calls, but keep wide
// extensions table-local. Canonical expansion lives in spliff-core.
fn block_key() -> &'static [B4Ring] {
    static KEY: OnceLock<Vec<B4Ring>> = OnceLock::new();
    KEY.get_or_init(|| spliff_core::b4::key(256))
}

pub fn key(rings: usize) -> Vec<B4Ring> {
    assert!(rings <= MAX_WIDTH / 256);
    if rings > 256 {
        spliff_core::b4::key(rings)
    } else {
        block_key()[..rings * R].to_vec()
    }
}

/// Replay masks in positive-then-negative order, with a stride in u32 words.
pub fn replay_masks(seed: &[u8; 32], stride: usize) -> Vec<u32> {
    assert!(stride <= MAX_WIDTH / 32);
    let mut j = vec![0; 2 * PROJECTIONS * stride];
    let mut reader = xof(seed, b"spliff/bin1", 0);
    let mut buf = [0; 4096];
    for dst in j.chunks_mut(1024) {
        reader.fill(&mut buf);
        for (v, b) in dst.iter_mut().zip(buf.chunks_exact(4)) {
            *v = u32::from_le_bytes(b.try_into().unwrap());
        }
    }
    j
}

pub fn panel_beta(seed: &[u8; 32], index: usize) -> i32 {
    let mut coin = [0];
    xof(seed, b"spliff/beta", index).fill(&mut coin);
    if index == 0 || coin[0] & 1 == 0 {
        1
    } else {
        -1
    }
}

/// Expand the bound panel in byte order, rejecting 255 before centering.
pub fn sample_alpha(hash: &blake3::Hasher, out: &mut [i8]) {
    sample_alpha_xof(hash.finalize_xof(), out);
}

pub fn sample_alpha_xof(mut reader: blake3::OutputReader, out: &mut [i8]) {
    let mut dst = out.iter_mut();
    while dst.len() != 0 {
        let mut block = [0u8; 128];
        reader.fill(&mut block);
        for x in block.into_iter().filter(|&x| x != 255) {
            let Some(v) = dst.next() else { return };
            *v = x.wrapping_sub(127) as i8;
        }
    }
}

fn absorb(h: &mut blake3::Hasher, p: &Panel, cm: &[B4Ring], gram: &[i32], bin1: &[i32]) {
    encode(
        |bytes| {
            h.update(bytes);
        },
        p,
        cm,
        gram,
        bin1,
    )
}

pub(crate) fn encode(
    mut write: impl FnMut(&[u8]),
    p: &Panel,
    cm: &[B4Ring],
    gram: &[i32],
    bin1: &[i32],
) {
    assert_eq!(cm.len(), R * p.cols);
    assert_eq!(gram.len(), p.cols * p.cols);
    assert_eq!(bin1.len(), PROJECTIONS * p.cols);
    write(&(p.index as u64).to_le_bytes());
    write(&(p.rows as u64).to_le_bytes());
    macro_rules! words {
        ($values:expr) => {{
            let values = $values;
            // SAFETY: only dense u32/i32 arrays, and no native padding or
            // type reinterprets across a B4Ring struct boundary.
            #[cfg(target_endian = "little")]
            write(unsafe {
                std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
            });
            #[cfg(target_endian = "big")]
            for &v in values {
                write(&v.to_le_bytes());
            }
        }};
    }
    // Submit a full column to BLAKE3 so it can hash multiple chunks
    // together even though Rust makes no layout promise for B4Ring.
    let mut chunk = [0u32; R * 512];
    for column in cm.chunks_exact(R) {
        for (dst, c) in chunk.chunks_exact_mut(512).zip(column) {
            dst[..256].copy_from_slice(&c.p1);
            dst[256..].copy_from_slice(&c.p2);
        }
        words!(&chunk);
    }
    words!(gram);
    words!(bin1);
}

impl<'a> Session<'a> {
    pub fn new(spec: &'a TableSpec, rows: u64, seed: &[u8; 32], privacy: PrivacyMode) -> Self {
        Self::build(spec, rows, Some(seed), privacy, true)
    }

    /// Render-only sessions have no replay projection or commitment key.
    /// Global commitment tiles and post-commitment J are supplied later.
    pub fn for_trace(spec: &'a TableSpec, rows: u64, privacy: PrivacyMode) -> Self {
        Self::build(spec, rows, None, privacy, true)
    }

    // The CPU trace sink only consumes W. Device sessions can also need
    // cone descriptors and active rings when compiling their trace programs.
    pub(crate) fn for_cpu_trace(spec: &'a TableSpec, rows: u64, privacy: PrivacyMode) -> Self {
        Self::build(spec, rows, None, privacy, false)
    }

    fn build(
        spec: &'a TableSpec,
        rows: u64,
        seed: Option<&[u8; 32]>,
        privacy: PrivacyMode,
        include_cone: bool,
    ) -> Self {
        let width = spec.num_wires as usize;
        let (pack, capacity) = spliff_core::b4::layout(width).expect("unsupported table width");
        // The render-only CPU caller checks this before returning a Result.
        if include_cone {
            assert!(spec.check_schedule(), "invalid table schedule");
        }
        assert!(spec.public_ties as usize <= width - 2);
        assert!(
            seed.is_none() || rows.div_ceil(pack as u64) <= i32::MAX as u64 / 127,
            "table exceeds signed fold capacity"
        );
        let rings = (pack * width).div_ceil(256);
        let stride = rings * 8;
        let cone = if include_cone {
            crate::cone::Cone::new(spec).expect("invalid cone")
        } else {
            Default::default()
        };
        let vbits = pack.checked_mul(cone.rows.len()).expect("cone too wide");
        assert!(vbits <= i32::MAX as usize, "Gram entry exceeds i32");
        let vstride = vbits.div_ceil(32);
        let mut occupancy = Vec::new();
        let mut runs = Vec::new();
        let mut hot = spliff_core::b4::OneHotPlan::default();
        let mut compact = None;
        let mut gram_words = Vec::new();
        if privacy == PrivacyMode::ZkStructuralZeroSkip {
            let w = possible(spec);
            runs = plane_runs(&w);
            if include_cone {
                let live = occupied_words(&w, width, pack, stride);
                occupancy.extend(
                    live.chunks_exact(8)
                        .enumerate()
                        .filter_map(|(r, words)| words.contains(&true).then_some(r as u32)),
                );
                if seed.is_some() {
                    hot = spliff_core::b4::OneHotPlan::new(spec, pack);
                    compact = CompactProjection::new(&live, &hot);
                    if !runs.is_empty() && cone.rows.len() < 2 * width {
                        let virtual_live;
                        let words = if cone.rows.len() == width {
                            &live[..vstride]
                        } else {
                            virtual_live = occupied_words(&w, cone.rows.len(), pack, vstride);
                            &virtual_live[..]
                        };
                        if words.iter().filter(|&&x| x).count() * 4 <= vstride * 3 {
                            gram_words.extend(
                                words
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, &x)| x.then_some(i)),
                            );
                        }
                    }
                }
            }
        }
        let count = usize::try_from(rows.div_ceil((pack * capacity) as u64)).unwrap();
        assert!(u32::try_from(count).is_ok());
        static PLAN: OnceLock<Arc<Plan>> = OnceLock::new();
        let plan = if seed.is_none() {
            Arc::new(Plan::new(&[]))
        } else if rings <= 256 {
            PLAN.get_or_init(|| Arc::new(Plan::new(block_key())))
                .clone()
        } else {
            // Wider plans are table-local. Avoid retaining a separate public
            // key indefinitely for every possible circuit width.
            Arc::new(Plan::new(&key(rings)))
        };
        let j = seed.map_or_else(Vec::new, |seed| replay_masks(seed, stride));
        Self {
            #[cfg(target_os = "macos")]
            projection: OnceLock::new(),
            signed_j: OnceLock::new(),
            spec,
            rows,
            pack,
            stride,
            cone,
            hot,
            compact,
            gram_words,
            plane_runs: runs,
            vstride,
            plan,
            capacity,
            j,
            count,
            seed: seed.copied().unwrap_or_default(),
            occupancy,
            privacy,
            traced_rows: AtomicU64::new(0),
        }
    }

    /// Charge one logical panel write for the rows actually requested
    /// from the stream. This also catches accidental full trace replays.
    pub fn read_batch(&self, stream: &dyn TableInputStream, start: u64, n: usize) -> Vec<u32> {
        let mut data = Vec::new();
        self.read_batch_into(stream, start, n, &mut Vec::new(), &mut data);
        data
    }

    pub(crate) fn read_batch_into(
        &self,
        stream: &dyn TableInputStream,
        start: u64,
        n: usize,
        public_words: &mut Vec<u32>,
        data: &mut Vec<u32>,
    ) {
        assert!(start <= self.rows && n as u64 <= self.rows - start);
        inputs_into(self.spec, stream, start, n, public_words, data);
        self.record_batch(n);
    }

    /// Backends filling pinned input storage directly also count each row.
    pub fn record_batch(&self, n: usize) {
        self.traced_rows.fetch_add(n as u64, Ordering::Relaxed);
    }

    pub fn beta(&self, index: usize) -> i32 {
        panel_beta(&self.seed, index)
    }

    pub fn panel(&self, index: usize) -> Panel {
        let mut panel = Panel::default();
        self.prepare(index, &mut panel);
        panel
    }

    pub(crate) fn prepare(&self, index: usize, panel: &mut Panel) {
        assert!(index < self.count);
        let start = (index as u64) * (self.capacity * self.pack) as u64;
        let rows = (self.rows - start).min((self.capacity * self.pack) as u64) as usize;
        let cols = rows.div_ceil(self.pack);
        let live = (rows.min(self.pack) * self.spec.num_wires as usize).div_ceil(256);
        panel.index = index;
        panel.start = start;
        panel.rows = rows;
        panel.cols = cols;
        panel.root = None;
        panel.alpha.clear();
        panel.active.clear();
        if self.cone.rows.is_empty() {
            return;
        }
        if self.privacy == PrivacyMode::ZkConstantTime || self.occupancy.is_empty() {
            panel.active.extend(0..(self.stride / 8) as u32);
        } else {
            let end = self
                .occupancy
                .partition_point(|&ring| (ring as usize) < live);
            panel.active.extend_from_slice(&self.occupancy[..end]);
        }
    }

    /// Fiat-Shamir input is exactly this panel's canonical unpadded
    /// transcript. The digest accumulates in panel order during reduction.
    pub fn bind(&self, p: &mut Panel, cm: &[B4Ring], gram: &[i32], bin1: &[i32]) {
        let mut h = blake3::Hasher::new_keyed(&self.seed);
        absorb(&mut h, p, cm, gram, bin1);
        p.root = Some(*h.finalize().as_bytes());
        p.alpha.resize(p.cols, 0);
        sample_alpha(&h, &mut p.alpha);
    }

    #[cfg(target_os = "macos")]
    pub fn projection(&self) -> &crate::accelerate::Projection {
        // A composite feeder may be serving the only available Rayon
        // worker. Never submit nested work while holding the OnceLock.
        self.projection
            .get_or_init(|| crate::accelerate::Projection::new_serial(self.stride, &self.j))
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn prepare_projection(&self) {
        let projection = crate::accelerate::Projection::new(self.stride, &self.j);
        assert!(self.projection.set(projection).is_ok());
    }

    /// Single-popcount signed projection masks: for `D = J+ ^ J-`,
    /// `popcount((W ^ J-) & D) - popcount(J- & D)` equals
    /// `popcount(W & J+) - popcount(W & J-)`, including overlapping masks.
    pub fn signed_j(&self) -> (&[u32], &[u32], &[i32]) {
        let m = self.j.len() / (2 * self.stride);
        let neg = &self.j[m * self.stride..];
        let signed = self.signed_j.get_or_init(|| {
            let pos = &self.j[..m * self.stride];
            let mut diff = Vec::with_capacity(pos.len());
            let mut bias = Vec::with_capacity(m);
            for (p_row, n_row) in pos
                .chunks_exact(self.stride)
                .zip(neg.chunks_exact(self.stride))
            {
                let mut b = 0u32;
                for (&p, &n) in p_row.iter().zip(n_row) {
                    let d = p ^ n;
                    diff.push(d);
                    b += (d & n).count_ones();
                }
                bias.push(b as i32);
            }
            SignedMasks { diff, bias }
        });
        (&signed.diff, neg, &signed.bias)
    }
}

/// Return one u32 per 32 rows in each public/hint plane. Public inputs
/// arrive as packed little-endian words per row.
pub fn inputs(spec: &TableSpec, stream: &dyn TableInputStream, start: u64, n: usize) -> Vec<u32> {
    let mut data = Vec::new();
    inputs_into(spec, stream, start, n, &mut Vec::new(), &mut data);
    data
}

fn inputs_into(
    spec: &TableSpec,
    stream: &dyn TableInputStream,
    start: u64,
    n: usize,
    p: &mut Vec<u32>,
    data: &mut Vec<u32>,
) {
    let words = n.div_ceil(32);
    let public = spec.public_ties as usize;
    // A stream may OR live bits into either output and leave padding untouched.
    p.clear();
    let public_len = public.div_ceil(32).checked_mul(n).expect("public input size");
    p.resize(public_len, 0);
    data.clear();
    let len = public
        .checked_add(spec.num_hints as usize)
        .and_then(|planes| planes.checked_mul(words))
        .expect("input plane size");
    data.resize(len, 0);
    if n == 0 {
        return;
    }
    stream.fill_batch(start, n, p, &mut data[public * words..]);
    pack_public_planes(p, n, public, &mut data[..public * words]);
}

/// Transpose row-major public words into complete 32-row planes. The
/// caller chooses where to place the planes relative to the hints.
pub fn pack_public_planes(p: &[u32], n: usize, public: usize, dst: &mut [u32]) {
    let words = n.div_ceil(32);
    let pitch = public.div_ceil(32);
    assert_eq!(Some(p.len()), pitch.checked_mul(n));
    assert_eq!(Some(dst.len()), public.checked_mul(words));
    if public == 0 || n == 0 {
        return;
    }
    if public <= 4 || n <= 4 {
        for (block, rows) in p.chunks(32 * pitch).enumerate() {
            for (bit, plane) in dst.chunks_exact_mut(words).enumerate() {
                plane[block] = rows.chunks_exact(pitch).enumerate().fold(0, |word, (i, row)| {
                    word | ((row[bit / 32] >> (bit % 32) & 1) << i)
                });
            }
        }
        return;
    }
    for (block, rows) in p.chunks(32 * pitch).enumerate() {
        for (field, dst) in dst.chunks_mut(32 * words).enumerate() {
            let mut tile = [0; 32];
            for (x, row) in tile.iter_mut().zip(rows.chunks_exact(pitch)) {
                *x = row[field];
            }
            spliff_core::srel::transpose32(&mut tile);
            for (plane, word) in dst.chunks_exact_mut(words).zip(tile) {
                plane[block] = word;
            }
        }
    }
}

pub struct Reduction {
    state: FoldedTableState,
    digest: crate::composite::PanelChain,
    next: usize,
}

impl Reduction {
    pub fn new(s: &Session, table_idx: u16, name: &'static str) -> Self {
        let total_witness_bits = s.rows.checked_mul(s.spec.num_wires as u64).unwrap();
        let telemetry = EngineTelemetry {
            device_name: name,
            total_witness_bits,
            ..Default::default()
        };
        let state = FoldedTableState {
            table_idx,
            active_rows: s.rows,
            pack_rows: s.pack as u16,
            num_panels: s.count as u32,
            folded_z: vec![0; s.pack * s.spec.num_wires as usize],
            folded_b4_cm: vec![B4Ring::default(); R],
            panel_commitments_digest: [0; 32],
            link_eval_claims: Vec::new(),
            telemetry,
        };
        Self {
            state,
            digest: crate::composite::PanelChain::new(s.seed),
            next: 0,
        }
    }

    pub fn push(&mut self, s: &Session, p: &Panel, mut products: Products) {
        assert_eq!(products.gram.len(), p.cols * p.cols);
        assert_eq!(products.bin1.len(), PROJECTIONS * p.cols);
        if s.privacy == PrivacyMode::ZkConstantTime {
            crate::wipe(&mut products.gram);
            crate::wipe(&mut products.bin1);
        }
        self.push_bound(s, p, products.cm, products.z, products.trace_ms);
    }

    /// Reduce a bound panel whose Gram and projection were borrowed by
    /// `Session::bind` and can remain in device storage.
    pub fn push_bound(
        &mut self,
        s: &Session,
        p: &Panel,
        mut cm: Vec<B4Ring>,
        mut z: Vec<i32>,
        trace_ms: f64,
    ) {
        assert_eq!(self.next, p.index);
        assert_eq!(cm.len(), R * p.cols);
        assert_eq!(z.len(), s.stride * 32);
        self.next += 1;
        let beta = s.beta(p.index);
        assert_eq!(p.alpha.len(), p.cols);
        self.digest.push(p.root.expect("unbound panel"));
        for (a, &v) in self.state.folded_z.iter_mut().zip(&z) {
            *a = if beta < 0 { a.checked_sub(v) } else { a.checked_add(v) }
                .expect("fold too wide");
        }
        fold_images(&mut self.state.folded_b4_cm, p, &cm, beta);
        if s.privacy == PrivacyMode::ZkConstantTime {
            crate::wipe(&mut z);
            crate::wipe(&mut cm);
        }
        self.state.telemetry.trace_ms += trace_ms;
        // Charge one logical streaming read per reduced live panel.
        // On-chip reuse, public key data and reductions are outside the
        // witness traffic model. This is not a DRAM controller counter.
        self.state.telemetry.estimated_dram_bytes_moved +=
            (p.rows as u64 * s.spec.num_wires as u64).div_ceil(8);
    }
    pub(crate) fn push_single(
        &mut self,
        s: &Session,
        index: usize,
        batch: &crate::composite::Batch,
    ) {
        assert_eq!(batch.fragments.len(), 1);
        self.push_batch(s, index..index + 1, batch);
    }

    pub(crate) fn push_batch(
        &mut self,
        s: &Session,
        indices: std::ops::Range<usize>,
        batch: &crate::composite::Batch,
    ) {
        assert_eq!(indices.start, self.next);
        assert_eq!(indices.len(), batch.fragments.len());
        assert!(indices.end <= s.count);
        for &root in &batch.fragments {
            self.digest.push(root);
        }
        let height = (s.capacity * s.pack) as u64;
        let rows = s.rows.min(indices.end as u64 * height) - indices.start as u64 * height;
        self.next = indices.end;
        add_fold(
            &mut self.state.folded_z,
            &mut self.state.folded_b4_cm,
            &batch.z,
            &batch.cm,
        );
        self.state.telemetry.trace_ms += batch.trace_ms;
        self.state.telemetry.estimated_dram_bytes_moved +=
            (rows * s.spec.num_wires as u64).div_ceil(8);
    }
    pub fn finish(mut self, s: &Session, wall_ms: f64) -> FoldedTableState {
        assert_eq!(self.next, self.state.num_panels as usize);
        let traced = s.traced_rows.load(Ordering::Relaxed);
        assert_eq!(traced, s.rows, "input stream replay or missing rows");
        self.state.telemetry.estimated_dram_bytes_moved +=
            self.state.telemetry.total_witness_bits.div_ceil(8);
        self.state.panel_commitments_digest = self.digest.finish();
        self.state.telemetry.stage1_fused_ms = wall_ms;
        self.state.telemetry.assert_no_reread_regression();
        self.state
    }
}

pub(crate) fn fold_images(out: &mut [B4Ring], p: &Panel, cm: &[B4Ring], beta: i32) {
    assert!((1..=K).contains(&p.cols));
    assert_eq!(cm.len(), p.cols * R);
    assert_eq!(out.len(), R);
    assert_eq!(p.alpha.len(), p.cols);
    // Each accumulator is bounded by 128 * 127 * 2^31 plus one residue.
    // Reduce once per frequency, not once per column.
    for rank in 0..R {
        let dst = &mut out[rank];
        let mut a = dst.p1.map(i64::from);
        let mut b = dst.p2.map(i64::from);
        for (c, &alpha) in cm[rank..].iter().step_by(R).zip(&p.alpha) {
            let k = alpha as i64 * beta as i64;
            for j in 0..256 {
                a[j] += k * c.p1[j] as i64;
                b[j] += k * c.p2[j] as i64;
            }
        }
        dst.p1 = a.map(|x| x.rem_euclid(P[0] as i64) as u32);
        dst.p2 = b.map(|x| x.rem_euclid(P[1] as i64) as u32);
    }
}

pub(crate) fn add_fold(values: &mut [i32], images: &mut [B4Ring], z: &[i32], cm: &[B4Ring]) {
    assert_eq!(values.len(), z.len());
    assert_eq!(images.len(), cm.len());
    for (a, v) in values.iter_mut().zip(z) {
        *a = a.checked_add(*v).expect("fold too wide");
    }
    for (d, c) in images.iter_mut().zip(cm) {
        for (acc, values, prime) in [(&mut d.p1, &c.p1, P[0]), (&mut d.p2, &c.p2, P[1])] {
            for (a, v) in acc.iter_mut().zip(values) {
                let t = *a + v;
                *a = t.min(t.wrapping_sub(prime));
            }
        }
    }
}

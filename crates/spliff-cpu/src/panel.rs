//! Panel layout shared by CPU and Metal. Logical row t lives at offset
//! (t % pack) * num_wires in column t / pack, with no gaps between rows.
use crate::b4::{Plan, P};
use spliff_core::{field::B4_RANK as R, B4Ring, BitSliceOp, PrivacyMode, TableSpec};
use spliff_prover::{EngineTelemetry, FoldedTableState, TableInputStream};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

pub const K: usize = 128;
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
    occupancy: Vec<u64>,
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

// Only public schedule facts can eliminate an entire ring. In particular
// an all-zero hint plane remains potentially occupied.
fn possible(spec: &TableSpec) -> Vec<bool> {
    let mut w = vec![false; spec.num_wires as usize];
    w[1..2 + spec.public_ties as usize].fill(true);
    for op in &spec.forward_schedule {
        use BitSliceOp::*;
        let set = |w: &mut Vec<bool>, dst: u32, v| {
            assert!(dst >= 2);
            w[dst as usize] = v;
        };
        let bit = |i: u32| w[i as usize];
        let (dst, v) = match *op {
            Hint { dst, hint_idx } => {
                assert!(hint_idx < spec.num_hints);
                (dst, true)
            }
            Not { dst, a } => {
                let _ = bit(a);
                (dst, true)
            }
            And { dst, a, b } => (dst, bit(a) & bit(b)),
            Xor { dst, a, b } => (dst, (bit(a) | bit(b)) && a != b),
            Maj3 { dst, a, b, c } => {
                let [x, y, z] = [a, b, c].map(bit);
                (dst, (x & y) | (y & z) | (z & x))
            }
            PopCount { dst, ref inputs } => {
                let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                let possible = inputs.iter().filter(|&&i| bit(i)).count();
                for j in 0..n {
                    set(&mut w, dst + j as u32, possible >= 1 << j);
                }
                continue;
            }
            SkipAdd {
                dst_lo,
                dst_hi,
                inputs,
            } => {
                assert_ne!(dst_lo, dst_hi);
                let n = inputs.map(bit).into_iter().filter(|&x| x).count();
                set(&mut w, dst_hi, n >= 4);
                (dst_lo, n >= 2)
            }
        };
        set(&mut w, dst, v);
    }
    w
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
        Self::build(spec, rows, Some(seed), privacy)
    }

    /// Render-only sessions have no replay projection or commitment key.
    /// Global commitment tiles and post-commitment J are supplied later.
    pub fn for_trace(spec: &'a TableSpec, rows: u64, privacy: PrivacyMode) -> Self {
        Self::build(spec, rows, None, privacy)
    }

    fn build(
        spec: &'a TableSpec,
        rows: u64,
        seed: Option<&[u8; 32]>,
        privacy: PrivacyMode,
    ) -> Self {
        let width = spec.num_wires as usize;
        let (pack, capacity) = spliff_core::b4::layout(width).expect("unsupported table width");
        assert!(spec.public_ties as usize <= width - 2);
        assert!(
            seed.is_none() || rows.div_ceil(pack as u64) <= i32::MAX as u64 / 127,
            "table exceeds signed fold capacity"
        );
        let rings = (pack * width).div_ceil(256);
        let stride = rings * 8;
        let cone = crate::cone::Cone::new(spec).expect("invalid cone");
        let vstride = (pack * cone.rows.len()).div_ceil(32);
        let mut occupancy = vec![0u64; rings.div_ceil(64)];
        let w = possible(spec);
        for i in 0..pack * width {
            if w[i % width] {
                occupancy[i / 16384] |= 1 << (i / 256 % 64);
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
        let mut j = Vec::new();
        if let Some(seed) = seed {
            j.resize(2 * PROJECTIONS * stride, 0);
            let mut reader = xof(seed, b"spliff/bin1", 0);
            let mut buf = [0; 4096];
            for dst in j.chunks_mut(1024) {
                reader.fill(&mut buf);
                for (v, b) in dst.iter_mut().zip(buf.chunks_exact(4)) {
                    *v = u32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Self {
            #[cfg(target_os = "macos")]
            projection: OnceLock::new(),
            signed_j: OnceLock::new(),
            spec,
            rows,
            pack,
            stride,
            cone,
            hot: if seed.is_some() {
                spliff_core::b4::OneHotPlan::new(spec, pack)
            } else {
                Default::default()
            },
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
        let mut coin = [0];
        xof(&self.seed, b"spliff/beta", index).fill(&mut coin);
        if index == 0 || coin[0] & 1 == 0 {
            1
        } else {
            -1
        }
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
        panel.active.extend(
            (0..self.stride / 8)
                .filter(|&r| {
                    self.privacy == PrivacyMode::ZkConstantTime
                        || (r < live && self.occupancy[r / 64] >> (r % 64) & 1 != 0)
                })
                .map(|x| x as u32),
        );
    }

    /// Fiat-Shamir input is exactly this panel's canonical unpadded
    /// transcript. The digest accumulates in panel order during reduction.
    pub fn bind(&self, p: &mut Panel, cm: &[B4Ring], gram: &[i32], bin1: &[i32]) {
        let mut h = blake3::Hasher::new_keyed(&self.seed);
        absorb(&mut h, p, cm, gram, bin1);
        p.root = Some(*h.finalize().as_bytes());
        let mut reader = h.finalize_xof();
        p.alpha.clear();
        while p.alpha.len() < p.cols {
            let mut block = [0u8; 128];
            reader.fill(&mut block);
            p.alpha.extend(
                block
                    .into_iter()
                    .filter(|&x| x != 255)
                    .take(p.cols - p.alpha.len())
                    .map(|x| x.wrapping_sub(127) as i8),
            );
        }
    }

    #[cfg(target_os = "macos")]
    pub fn projection(&self) -> &crate::accelerate::Projection {
        self.projection
            .get_or_init(|| crate::accelerate::Projection::new(self.stride, &self.j))
    }

    /// Single-popcount signed projection masks: for `D = J+ ^ J-`,
    /// `popcount((W ^ J-) & D) - popcount(J- & D)` equals
    /// `popcount(W & J+) - popcount(W & J-)`, including overlapping masks.
    pub(crate) fn signed_j(&self) -> (&[u32], &[u32], &[i32]) {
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
    p.resize(public.div_ceil(32) * n, 0);
    data.clear();
    data.resize((public + spec.num_hints as usize) * words, 0);
    stream.fill_batch(start, n, p, &mut data[public * words..]);
    for row in 0..n {
        for i in 0..public {
            let bit = p[row * public.div_ceil(32) + i / 32] >> (i % 32) & 1;
            data[i * words + row / 32] |= bit << (row % 32);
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

    pub fn push(&mut self, s: &Session, p: &Panel, products: Products) {
        let Products {
            cm,
            gram,
            bin1,
            z,
            trace_ms,
        } = products;
        assert_eq!(self.next, p.index);
        assert_eq!(cm.len(), R * p.cols);
        assert_eq!(gram.len(), p.cols * p.cols);
        assert_eq!(bin1.len(), PROJECTIONS * p.cols);
        assert_eq!(z.len(), s.stride * 32);
        self.next += 1;
        let beta = s.beta(p.index);
        assert_eq!(p.alpha.len(), p.cols);
        self.digest.push(p.root.expect("unbound panel"));
        for (a, v) in self.state.folded_z.iter_mut().zip(z) {
            *a = a.checked_add(v * beta).expect("fold too wide");
        }
        fold_images(&mut self.state.folded_b4_cm, p, &cm, beta);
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
        self.digest.push(batch.fragments[0]);
        self.merge(s, index..index + 1, &batch.z, &batch.cm, batch.trace_ms);
    }

    pub(crate) fn merge(
        &mut self,
        s: &Session,
        indices: std::ops::Range<usize>,
        z: &[i32],
        cm: &[B4Ring],
        trace_ms: f64,
    ) {
        assert_eq!(indices.start, self.next);
        assert_eq!(z.len(), self.state.folded_z.len());
        assert_eq!(cm.len(), R);
        let height = (s.capacity * s.pack) as u64;
        let rows = s.rows.min(indices.end as u64 * height) - indices.start as u64 * height;
        self.next = indices.end;
        add_fold(
            &mut self.state.folded_z,
            &mut self.state.folded_b4_cm,
            z,
            cm,
        );
        self.state.telemetry.trace_ms += trace_ms;
        self.state.telemetry.estimated_dram_bytes_moved +=
            (rows * s.spec.num_wires as u64).div_ceil(8);
    }
    pub fn finish(self, s: &Session, wall_ms: f64) -> FoldedTableState {
        let digest = self.digest.finish();
        self.finish_digest(s, wall_ms, digest)
    }
    pub(crate) fn finish_digest(
        mut self,
        s: &Session,
        wall_ms: f64,
        digest: [u8; 32],
    ) -> FoldedTableState {
        assert_eq!(self.next, self.state.num_panels as usize);
        let traced = s.traced_rows.load(Ordering::Relaxed);
        self.state.telemetry.estimated_dram_bytes_moved +=
            (traced * s.spec.num_wires as u64).div_ceil(8);
        assert_eq!(traced, s.rows, "input stream replay or missing rows");
        self.state.panel_commitments_digest = digest;
        self.state.telemetry.stage1_fused_ms = wall_ms;
        self.state.telemetry.assert_no_reread_regression();
        self.state
    }
}

pub(crate) fn fold_images(out: &mut [B4Ring], p: &Panel, cm: &[B4Ring], beta: i32) {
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
                *a = if t >= prime { t - prime } else { t };
            }
        }
    }
}

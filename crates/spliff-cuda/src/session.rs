use crate::driver::{wipe_all, DevicePtr, Driver, Event, Function, Result, Retire, Stream};
use crate::plan::*;
use crate::Source;
use spliff_cpu::composite::Fragment;
const FRAGMENT_WORDS: usize = 8;
use spliff_core::{field::B4_RANK, B4Ring};

#[derive(Clone, Copy, Debug, Default)]
pub struct KernelTimes {
    pub trace_ms: f64,
    pub gram_bin1_ms: f64,
    pub b4_ms: f64,
    pub fold_ms: f64,
    pub digest_ms: f64,
    pub sumcheck_ms: f64,
    /// Packed W stores, including warp and ring padding.
    pub panel_store_bytes: u64,
    /// Eight words per active ring read by the one-pass B4 kernel.
    pub commitment_read_bytes: u64,
    /// Logical W traffic of the later fold. Cache misses are unknown.
    pub fold_read_bytes: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
}

struct Queue {
    transfer: Stream,
    host: *mut u32,
    input: DevicePtr,
    ready: Event,
    trace: [Event; 2],
    time: Vec<[Event; 5]>,
    pending: usize,
}
impl Queue {
    fn new(d: &mut Driver) -> Result<Self> {
        Ok(Self {
            transfer: d.stream()?,
            host: d.pin(INPUT_WORDS * 4)?,
            input: d.alloc(INPUT_WORDS * 4)?,
            ready: d.event()?,
            trace: [d.event()?, d.event()?],
            time: (0..64)
                .map(|_| Ok([d.event()?, d.event()?, d.event()?, d.event()?, d.event()?]))
                .collect::<Result<_>>()?,
            pending: 0,
        })
    }
    fn collect(&mut self, d: &Driver, t: &mut KernelTimes) -> Result<()> {
        if self.pending > 0 {
            d.sync(self.transfer)?;
            t.trace_ms += d.elapsed(self.trace[0], self.trace[1])?;
            for &[a, b, c, e, f] in &self.time[..self.pending] {
                t.gram_bin1_ms += d.elapsed(a, b)?;
                t.b4_ms += d.elapsed(b, c)?;
                t.digest_ms += d.elapsed(c, e)?;
                t.fold_ms += d.elapsed(e, f)?;
            }
            self.pending = 0;
        }
        Ok(())
    }
}

const TREE: usize = 65536;
const PARENT_THREADS: u32 = 128;
const SERIAL_WORDS: usize = 256 + 4 + MAX_K * (CM_WORDS + MAX_K + PROJECTIONS);
/// `Session::serialized` points this many bytes into its allocation.
const SERIAL_HEAD: u64 = 1024;

// Hold 16 columns of both prime transforms for the widest stacked key.
const STRIPE_BYTES: usize = 16 * KEY_BITS / 256 * 512 * 4;
struct Imma {
    ntt: Function,
    gemm: Function,
    bytes: DevicePtr,
}

struct Gather {
    prepare: Function,
    gather: Function,
    dense: DevicePtr,
    indices: DevicePtr,
    invalid: DevicePtr,
}

pub struct Session {
    hot: Option<Gather>,
    check_hot: bool,
    pub d: Driver,
    compute: Stream,
    queues: [Queue; 2],
    trace: Function,
    pack: Function,
    compact: Function,
    check: DevicePtr,
    bmma: Function,
    b4: Function,
    imma: Option<Imma>,
    collect: Function,
    fold_cm: Function,
    challenge: Function,
    alpha: DevicePtr,
    chunks: Function,
    invalid: DevicePtr,
    parents: Function,
    cv: DevicePtr,
    subtrees: DevicePtr,
    seed: DevicePtr,
    serialized: DevicePtr,
    fold: Function,
    key: DevicePtr,
    key_blocks: usize,
    twiddles_loaded: bool,
    table: DevicePtr,
    program: DevicePtr,
    projection: DevicePtr,
    ring: DevicePtr,
    live: DevicePtr,
    gram: DevicePtr,
    bin: DevicePtr,
    tile: DevicePtr,
    cm: DevicePtr,
    z: DevicePtr,
    #[cfg(test)]
    last_check: Vec<u32>,
    pub times: KernelTimes,
    valid: bool,
}

// Accessed exclusively under the engine mutex. CUDA driver handles may be
// used by another thread after binding the retained primary context.
unsafe impl Send for Session {}

// cuLaunchKernel copies the argument values before it returns. Each argument
// expression must be a place with exactly the device parameter's ABI width.
macro_rules! launch {
    ($s:expr, $f:ident, $($tail:tt)*) => { launch!($s, $s.$f, $($tail)*) };
    ($s:expr, @$f:ident, $($tail:tt)*) => { launch!($s, { $f }, $($tail)*) };
    ($s:expr, $f:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {{
        // Keep computed parameters alive until the driver copies them.
        unsafe {
            $s.d.launch($f, $s.compute, $grid, $threads,
                &mut [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+])
        }?
    }}
}

impl Retire for Session {
    fn wipe(&mut self, ptr: DevicePtr) -> Result<()> {
        self.d.wipe(self.compute, ptr)
    }
    fn settle(&mut self) -> Result<()> {
        self.d.sync(self.compute)
    }
    fn free(&mut self, ptr: DevicePtr) -> Result<()> {
        self.d.free(ptr)
    }
}

#[path = "range.rs"]
pub(crate) mod range;
#[path = "resident.rs"]
pub(crate) mod resident;

impl Session {
    pub fn new() -> Result<Self> {
        let mut d = Driver::new()?;
        let ctx = d.bind()?;
        let abi_sym = std::ffi::CString::new(env!("SPLIFF_PTX_ABI_SYMBOL"))
            .map_err(|_| "invalid PTX ABI symbol")?;
        d.function(&abi_sym).map_err(|_| {
            format!(
                "stale or mismatched CUDA PTX module (expected {}); rebuild PTX against current kernels",
                env!("SPLIFF_PTX_ABI_SYMBOL")
            )
        })?;
        let imma = match std::env::var("SPLIFF_CUDA_B4").as_deref() {
            Ok("imma") => Some(Imma {
                ntt: d.function(c"b4_ntt_bytes")?,
                gemm: d.function(c"b4_commit_imma")?,
                bytes: d.alloc(STRIPE_BYTES)?,
            }),
            Ok("tiled") | Err(std::env::VarError::NotPresent) => None,
            _ => return Err("expected SPLIFF_CUDA_B4=tiled or imma".into()),
        };
        let s = Self {
            hot: None,
            check_hot: false,
            compute: d.stream()?,
            queues: [Queue::new(&mut d)?, Queue::new(&mut d)?],
            trace: d.function(c"trace_bitslice_32_csa")?,
            pack: d.function(c"pack_columns")?,
            compact: d.function(c"compact_trace")?,
            check: d.alloc(200)?,
            bmma: d.function(c"bmma_gram_and_bin1")?,
            // Reject precompiled modules using a different image stride.
            b4: d.function(c"b4_commit_tiled_r6")?,
            collect: d.function(c"collect_panel")?,
            fold_cm: d.function(c"fold_commitments")?,
            challenge: d.function(c"panel_challenge")?,
            alpha: d.alloc(2 * MAX_K)?,
            chunks: d.function(c"panel_chunks")?,
            invalid: d.alloc(4)?,
            parents: d.function(c"panel_parents")?,
            cv: d.alloc(TREE * 32)?,
            subtrees: d.alloc(TREE * 32)?,
            seed: d.alloc(32)?,
            serialized: d.alloc(SERIAL_WORDS * 4)? + SERIAL_HEAD,
            fold: d.function(c"fold_int8_imma")?,
            // Reserve one extra slot past the resident prefix for out-of-prefix global tiles.
            key: d.alloc(
                (if imma.is_some() {
                    IMMA_KEY_WORDS
                } else {
                    KEY_WORDS
                }) * 4
                    * (KEY_BITS / CAP + 1),
            )?,
            imma,
            key_blocks: 0,
            twiddles_loaded: false,
            table: d.alloc(TWIDDLE_WORDS * 4)?,
            program: d.alloc(PLAN_WORDS * 4)?,
            projection: d.alloc(PROJECTIONS * 2 * MAX_WIDTH / 8)?,
            ring: d.alloc(RING_BYTES)?,
            live: d.alloc(KEY_BITS / 256 / 8)?,
            gram: d.alloc(MAX_K * (MAX_K + 1) * 4)?,
            bin: d.alloc(MAX_K * spliff_prover::stage1::BIN1_R * 8)?,
            tile: d.alloc(TREE * 32)?,
            cm: d.alloc(CM_WORDS * 4)?,
            z: d.alloc(MAX_WIDTH * 4)?,
            #[cfg(test)]
            last_check: Vec::new(),
            times: KernelTimes::default(),
            valid: true,
            d,
        };
        drop(ctx);
        Ok(s)
    }

    // A driver error can leave a DMA in flight. Once work is queued, an
    // incomplete call retires the session so pinned pages cannot be reused.
    pub fn begin(&mut self) -> Result<()> {
        if !self.valid {
            return Err("previous CUDA operation failed; reinitialize the engine".into());
        }
        self.valid = false;
        Ok(())
    }
    pub fn complete(&mut self) {
        self.valid = true;
    }
    pub fn retire_session(&mut self) {
        self.valid = false;
    }

    /// Base addresses of the session buffers a proof writes. The B4 key
    /// and its twiddles are public, survive across proofs and are not listed.
    fn scratch(&self) -> Vec<DevicePtr> {
        let mut buffers = vec![
            self.queues[0].input,
            self.queues[1].input,
            self.check,
            self.alpha,
            self.invalid,
            self.cv,
            self.subtrees,
            self.seed,
            self.serialized - SERIAL_HEAD,
            self.program,
            self.projection,
            self.ring,
            self.live,
            self.gram,
            self.bin,
            self.tile,
            self.cm,
            self.z,
        ];
        if let Some(imma) = &self.imma {
            buffers.push(imma.bytes);
        }
        if let Some(hot) = &self.hot {
            buffers.extend([hot.dense, hot.indices, hot.invalid]);
        }
        buffers
    }

    /// Zero what a proof left in the session: the device buffers of
    /// `scratch` and the pinned staging pages. Every fill is attempted and
    /// the first error is returned. The context must be bound. Buffers a
    /// proof allocated for itself are zeroed by `retire` when it frees them.
    pub fn scrub(&mut self) -> Result<()> {
        let buffers = self.scratch();
        let mut status = wipe_all(self, &buffers);
        for q in 0..self.queues.len() {
            let synced = self.d.sync(self.queues[q].transfer);
            if status.is_ok() {
                status = synced;
            }
        }
        self.d.wipe_pinned();
        status
    }

    pub fn load_key(&mut self, key: &[B4Ring], roots: [u32; 2]) -> Result<()> {
        let _ctx = self.d.bind()?;
        if key.len() != B4_RANK * 256 || self.key_blocks >= KEY_BITS / CAP {
            return Err("expected a full B4 block key".into());
        }
        let imma = self.imma.is_some();
        let key_words = if imma { IMMA_KEY_WORDS } else { KEY_WORDS };
        let h = self.queues[0].host;
        let dst = unsafe { std::slice::from_raw_parts_mut(h, key_words + TWIDDLE_WORDS) };
        pack_key(&mut dst[..key_words], key, imma);
        dst[key_words..].copy_from_slice(&twiddles(roots));
        unsafe {
            self.d.upload(
                self.compute,
                self.key + 4 * (self.key_blocks * key_words) as u64,
                h,
                key_words,
            )?;
            self.d
                .upload(self.compute, self.table, h.add(key_words), TWIDDLE_WORDS)?;
        }
        self.d.sync(self.compute)?;
        self.key_blocks += 1;
        self.twiddles_loaded = true;
        Ok(())
    }

    fn setup_copy(&self, base: DevicePtr, words: &[u32]) -> Result<()> {
        let h = self.queues[0].host;
        for (idx, chunk) in words.chunks(INPUT_WORDS).enumerate() {
            unsafe {
                h.copy_from_nonoverlapping(chunk.as_ptr(), chunk.len());
                self.d.upload(
                    self.compute,
                    base + 4 * (idx * INPUT_WORDS) as u64,
                    h,
                    chunk.len(),
                )?;
            }
            self.d.sync(self.compute)?;
        }
        Ok(())
    }

    pub fn start(&mut self, p: &Plan, j: &[u32], seed: &[u8; 32]) -> Result<()> {
        if j.len() != p.words as usize * 2 * PROJECTIONS {
            self.complete();
            return Err("wrong Bin1 shape".into());
        }
        self.times = KernelTimes::default();
        self.d.clear(self.compute, self.invalid, 4)?;
        self.check_hot = p.hot_count != 0;
        if self.check_hot {
            if self.hot.is_none() {
                self.hot = Some(Gather {
                    prepare: self.d.function(c"b4_hot_prepare")?,
                    gather: self.d.function(c"b4_hot_gather")?,
                    dense: self.d.alloc(RING_BYTES)?,
                    indices: self.d.alloc(MAX_SELECTORS * 2)?,
                    invalid: self.d.alloc(4)?,
                });
            }
            self.d
                .clear(self.compute, self.hot.as_ref().unwrap().invalid, 4)?;
        }
        self.ensure_key(p.words as usize * 32)?;
        self.initialize_panel(p, j, seed)
    }

    fn ensure_key(&mut self, bits: usize) -> Result<()> {
        let blocks = bits.div_ceil(CAP);
        if blocks > self.key_blocks {
            let key_words = if self.imma.is_some() {
                IMMA_KEY_WORDS
            } else {
                KEY_WORDS
            };
            let key = spliff_core::b4::key(blocks * 256);
            for block in key.chunks_exact(256 * B4_RANK).skip(self.key_blocks) {
                self.load_key(block, spliff_core::b4::ROOTS)?;
                self.times.upload_bytes += 4 * (key_words + TWIDDLE_WORDS) as u64;
            }
        }
        Ok(())
    }

    fn initialize_panel(&mut self, p: &Plan, j: &[u32], seed: &[u8; 32]) -> Result<()> {
        self.d.clear(self.compute, self.cm, CM_WORDS * 4)?;
        self.d.clear(self.compute, self.z, p.words as usize * 128)?;
        let h = self.queues[0].host;
        let n = p.data.len();
        if n + j.len() + 8 <= INPUT_WORDS {
            unsafe {
                h.copy_from_nonoverlapping(p.data.as_ptr(), n);
                h.add(n).copy_from_nonoverlapping(j.as_ptr(), j.len());
                h.add(n + j.len())
                    .cast::<u8>()
                    .copy_from_nonoverlapping(seed.as_ptr(), 32);
                self.d
                    .upload(self.compute, self.seed, h.add(n + j.len()), 8)?;
                self.d.upload(self.compute, self.program, h, n)?;
                self.d
                    .upload(self.compute, self.projection, h.add(n), j.len())?;
            }
        } else {
            self.setup_copy(self.program, &p.data)?;
            self.setup_copy(self.projection, j)?;
            self.setup_copy(
                self.seed,
                &std::array::from_fn::<_, 8, _>(|i| {
                    u32::from_le_bytes(seed[i * 4..i * 4 + 4].try_into().unwrap())
                }),
            )?;
        }
        self.times.upload_bytes += 4 * (n + j.len() + 8) as u64;
        self.d.sync(self.compute)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(
        &mut self,
        p: &Plan,
        source: Source<'_>,
        start: u64,
        rows: u32,
        seed: &[u8; 32],
        idx: usize,
        batch: usize,
        public_words: &mut [u32],
        trace_only: bool,
        fragment_base: Option<usize>,
    ) -> Result<()> {
        let id = (idx / p.batch) & 1;
        let q = &mut self.queues[id];
        q.collect(&self.d, &mut self.times)?;
        let stride = rows.div_ceil(32);
        let count = match source {
            Source::Table(spec, stream) => {
                let public = spec.public_ties;
                let nh = (stride * spec.num_hints) as usize;
                let count = nh + (stride * public) as usize;
                assert!(count <= INPUT_WORDS);
                let planes = unsafe { std::slice::from_raw_parts_mut(q.host, count) };
                planes.fill(0);
                let (hint, pub_words) = planes.split_at_mut(nh);
                let public_stride = public.div_ceil(32) as usize;
                let input = &mut public_words[..public_stride * rows as usize];
                input.fill(0);
                stream.fill_batch(start, rows as usize, input, hint);
                if public > 0 {
                    for (r, line) in input.chunks_exact(public_stride).enumerate() {
                        for i in 0..public as usize {
                            pub_words[i * stride as usize + r / 32] |=
                                ((line[i / 32] >> (i % 32)) & 1) << (r % 32);
                        }
                    }
                }
                count
            }
            Source::Compact(hash, data) => {
                let offset = start as usize * hash.input_words();
                let count = rows as usize * hash.input_words();
                assert!(count <= INPUT_WORDS);
                let words = &data[offset..offset + count];
                unsafe {
                    q.host.copy_from_nonoverlapping(words.as_ptr(), count);
                }
                count
            }
        };
        unsafe {
            self.d.upload(q.transfer, q.input, q.host, count)?;
        }
        self.times.upload_bytes += 4 * count as u64;
        self.d.record(q.ready, q.transfer)?;
        self.d.wait(self.compute, q.ready)?;
        let [begin, end] = q.trace;
        let input = q.input;
        // A resident trace consumes full logical panels, including the
        // zero rows at the end. Non-resident traces read only live slabs.
        let columns = if trace_only && p.pack == 1 {
            rows.next_multiple_of(p.columns)
        } else {
            rows.div_ceil(p.pack).next_multiple_of(32)
        };
        self.times.panel_store_bytes += 4 * u64::from(columns) * u64::from(p.words);
        let v = self.ring + 4 * u64::from(p.words) * u64::from(columns);
        let tiles = columns * (p.words + p.vwords) / 128;
        self.d.record(begin, self.compute)?;
        if let Source::Compact(hash, _) = source {
            let kind = hash as u32;
            launch!(
                self,
                compact,
                [columns / 32, 1, 1],
                32,
                input,
                self.ring,
                v,
                self.live,
                rows,
                p.pack,
                p.words,
                p.vwords,
                kind,
                self.check
            );
        } else {
            launch!(
                self,
                trace,
                [columns / 32, p.pack, 1],
                128,
                input,
                self.program,
                self.ring,
                v,
                self.live,
                rows,
                p.pack,
                p.wires,
                p.words,
                p.vwords,
                p.groups,
                p.pairs,
                p.pair_offset,
                stride,
                self.invalid
            );
            launch!(
                self,
                pack,
                [tiles.div_ceil(32), 1, 1],
                1024,
                self.ring,
                tiles
            );
        }
        self.d.record(end, self.compute)?;
        if trace_only {
            return self.d.sync(self.compute);
        }
        let full = (rows / (p.pack * p.columns)) as usize;
        let gram_elems = (p.columns * (p.columns + 1) / 2) as usize;
        let bin_elems = PROJECTIONS * p.columns as usize;
        let max_bmma = ((MAX_K * (MAX_K + 1)) / gram_elems)
            .min((MAX_K * spliff_prover::stage1::BIN1_R * 2) / bin_elems)
            .max(1);
        let k = p.pack * p.columns;
        let mut j = 0usize;
        while j < batch {
            let chunk = if j < full {
                (full - j).min(max_bmma)
            } else {
                1
            };
            let batched = chunk > 1;
            if batched {
                let offset0 = 4 * j as u64 * u64::from(p.columns);
                let w0 = self.ring + offset0 * u64::from(p.words);
                let v0 = v + offset0 * u64::from(p.vwords);
                let [a0, b0, _, _, _] = self.queues[id].time[j];
                let padded = p.columns;
                let projections = PROJECTIONS as u32;
                self.d.record(a0, self.compute)?;
                launch!(
                    self,
                    bmma,
                    [padded / 32, (padded + projections) / 32, chunk as u32],
                    128,
                    w0,
                    v0,
                    self.projection,
                    self.gram,
                    self.bin,
                    padded,
                    p.words,
                    p.vwords,
                    projections,
                    p.physical
                );
                self.d.record(b0, self.compute)?;
            }
            for s in 0..chunk {
                let idx_j = j + s;
                let dt = self.queues[id].time[idx_j];
                let count = (rows - idx_j as u32 * k).min(k);
                let offset = 4 * idx_j as u64 * u64::from(p.columns);
                let w = self.ring + offset * u64::from(p.words);
                let vp = v + offset * u64::from(p.vwords);
                let gram = self.gram + 4 * (s * gram_elems) as u64;
                let bin = self.bin + 4 * (s * bin_elems) as u64;
                self.panel(
                    p,
                    dt,
                    w,
                    vp,
                    gram,
                    bin,
                    !batched,
                    batched && s > 0,
                    count,
                    (idx + idx_j) as u32,
                    crate::beta(seed, idx + idx_j),
                    fragment_base.map(|base| base + idx_j),
                )?;
            }
            j += chunk;
        }
        let q = &mut self.queues[id];
        self.d.wait(q.transfer, q.time[batch - 1][4])?;
        q.pending = batch;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn panel(
        &mut self,
        p: &Plan,
        time: [Event; 5],
        w: DevicePtr,
        v: DevicePtr,
        gram: DevicePtr,
        bin: DevicePtr,
        run_bmma: bool,
        record_ab_noop: bool,
        rows: u32,
        index: u32,
        beta: i32,
        fragment_slot: Option<usize>,
    ) -> Result<()> {
        let [a, b, c, e, f] = time;
        let cols = rows.div_ceil(p.pack);
        let padded = cols.next_multiple_of(32);
        let scale = self.alpha;
        let planes = scale + u64::from(padded);
        let rings = p.words / 8;
        let projections = PROJECTIONS as u32;
        if run_bmma {
            self.d.record(a, self.compute)?;
            launch!(
                self,
                bmma,
                [padded / 32, (padded + projections) / 32, 1],
                128,
                w,
                v,
                self.projection,
                gram,
                bin,
                padded,
                p.words,
                p.vwords,
                projections,
                p.physical
            );
            self.d.record(b, self.compute)?;
        } else if record_ab_noop {
            self.d.record(a, self.compute)?;
            self.d.record(b, self.compute)?;
        }

        let active: u32 = (0..rings)
            .map(|r| (p.data[r as usize / 32] >> (r % 32)) & 1)
            .sum();
        self.times.commitment_read_bytes += 32 * u64::from(active) * u64::from(cols);
        let commitments = self.serialized + 16;
        // At small K split the rings between two blocks per column tile.
        // The second half fits the idle 2 MiB panel hash scratch buffer.
        let split = self.imma.is_none() && cols as usize * CM_WORDS <= TREE * 8 && rings > 32;
        let partial = if split { self.tile } else { 0 };
        self.commit_packed(p, w, cols, padded, commitments, partial)?;
        self.d.record(c, self.compute)?;
        let product_words = cols * (projections + cols);
        let collect_words = if split {
            cols * CM_WORDS as u32
        } else {
            product_words
        };
        launch!(
            self,
            collect,
            [collect_words.div_ceil(256), 1, 1],
            256,
            self.serialized,
            partial,
            gram,
            bin,
            cols,
            padded,
            index,
            rows,
            projections
        );
        self.merge_hot(p, commitments, cols)?;
        let payload = 4 + cols * CM_WORDS as u32 + product_words;
        let slot = fragment_slot.unwrap_or(0);
        assert!(slot < TREE);
        let dst = self.subtrees + 32 * slot as u64;
        let chain = u32::from(fragment_slot.is_none() && index != 0);
        self.bind_panel(payload, cols, padded, planes, dst, chain)?;
        self.d.record(e, self.compute)?;
        launch!(
            self,
            fold_cm,
            [(CM_WORDS as u32).div_ceil(256), 1, 1],
            256,
            commitments,
            self.cm,
            scale,
            beta,
            cols
        );
        self.times.fold_read_bytes += 4 * u64::from(padded) * u64::from(p.words);
        launch!(
            self,
            fold,
            [p.words / 8, 1, 1],
            256,
            w,
            planes,
            self.z,
            p.words,
            padded,
            beta
        );
        self.d.record(f, self.compute)?;
        Ok(())
    }

    fn commit_packed(
        &self,
        p: &Plan,
        w: DevicePtr,
        cols: u32,
        padded: u32,
        commitments: DevicePtr,
        partial: DevicePtr,
    ) -> Result<()> {
        self.commit_packed_with_key(p, w, cols, padded, commitments, partial, self.key)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_packed_with_key(
        &self,
        p: &Plan,
        w: DevicePtr,
        cols: u32,
        padded: u32,
        commitments: DevicePtr,
        partial: DevicePtr,
        key: DevicePtr,
    ) -> Result<()> {
        let rings = p.words / 8;
        let meta = self.program + u64::from(p.hot_offset) * 4;
        let dense = if p.hot_count != 0 {
            let hot = self.hot.as_ref().unwrap();
            let n = (p.words * padded).max(p.hot_count * cols);
            launch!(
                self,
                hot.prepare,
                [n.div_ceil(256), 1, 1],
                256,
                w,
                meta,
                hot.dense,
                hot.indices,
                hot.invalid,
                p.words,
                cols,
                p.hot_count
            );
            hot.dense
        } else {
            w
        };
        self.commit_dense_with_key(dense, rings, cols, commitments, partial, key)
    }

    fn commit_dense(
        &self,
        dense: DevicePtr,
        rings: u32,
        cols: u32,
        commitments: DevicePtr,
        partial: DevicePtr,
    ) -> Result<()> {
        self.commit_dense_with_key(dense, rings, cols, commitments, partial, self.key)
    }

    fn commit_dense_with_key(
        &self,
        dense: DevicePtr,
        rings: u32,
        cols: u32,
        commitments: DevicePtr,
        partial: DevicePtr,
        key: DevicePtr,
    ) -> Result<()> {
        let split = partial != 0;
        if let Some(imma) = &self.imma {
            let groups = rings.div_ceil(32);
            let stripe = (STRIPE_BYTES as u32 / (groups * 32 * 512 * 4)) & !15;
            debug_assert!(stripe >= 16);
            for first in (0..cols).step_by(stripe as usize) {
                let count = (cols - first).min(stripe);
                let width = count.next_multiple_of(16);
                let dest = commitments + u64::from(first) * CM_WORDS as u64 * 4;
                launch!(
                    self,
                    imma.ntt,
                    [width / 8, groups * 8, 2],
                    1024,
                    dense,
                    self.live,
                    self.table,
                    imma.bytes,
                    rings,
                    first,
                    cols,
                    width
                );
                launch!(
                    self,
                    imma.gemm,
                    [width / 16, 32, 2],
                    256,
                    imma.bytes,
                    key,
                    dest,
                    groups,
                    width,
                    count
                );
            }
        } else {
            launch!(
                self,
                b4,
                [cols.div_ceil(4), if split { 2 } else { 1 }, 1],
                1024,
                dense,
                self.live,
                self.table,
                key,
                commitments,
                partial,
                rings,
                cols
            );
        }
        Ok(())
    }

    fn merge_hot(&self, p: &Plan, commitments: DevicePtr, cols: u32) -> Result<()> {
        self.merge_hot_with_key(p, commitments, cols, self.key)
    }

    fn merge_hot_with_key(
        &self,
        p: &Plan,
        commitments: DevicePtr,
        cols: u32,
        key: DevicePtr,
    ) -> Result<()> {
        let meta = self.program + u64::from(p.hot_offset) * 4;
        if p.hot_count != 0 {
            let hot = self.hot.as_ref().unwrap();
            let desc = meta + u64::from(p.words) * 4;
            let tensor = u32::from(self.imma.is_some());
            launch!(
                self,
                hot.gather,
                [(CM_WORDS / 8) as u32, cols.div_ceil(32), 1],
                256,
                key,
                desc,
                hot.indices,
                commitments,
                p.hot_count,
                cols,
                tensor
            );
        }
        Ok(())
    }

    pub fn binary_tile(
        &mut self,
        tile_index: usize,
        t: &spliff_cpu::global::Tile<'_>,
    ) -> Result<Vec<u32>> {
        let cols = t.w.len() / t.stride;
        let padded = cols.next_multiple_of(32);
        let p = Plan::new(&t.spec, 1, padded, spliff_core::PrivacyMode::ZkConstantTime)?;
        let mut packed = vec![0u32; padded * t.stride];
        for (c, line) in t.w.chunks_exact(t.stride).enumerate() {
            for (i, group) in line.chunks_exact(4).enumerate() {
                let off = (c / 32) * t.stride * 32 + i * 128 + (c % 32) * 4;
                packed[off..off + 4].copy_from_slice(group);
            }
        }
        self.begin()?;
        if tile_index == 0 {
            self.times = KernelTimes::default();
        }
        let imma = self.imma.is_some();
        let key_words = if imma { IMMA_KEY_WORDS } else { KEY_WORDS };
        let tile_slot = KEY_BITS / CAP;
        let (slot, upload_key, cache_block) = if tile_index < self.key_blocks {
            (tile_index, false, false)
        } else if tile_index == self.key_blocks
            && tile_index < tile_slot
            && t.key.len() == 256 * B4_RANK
        {
            (tile_index, true, true)
        } else {
            (tile_slot, true, false)
        };
        let key_ptr = self.key + 4 * (slot * key_words) as u64;
        let need_twiddles = !self.twiddles_loaded;
        let plan_words: &[u32] = if p.hot_count != 0 {
            &p.data
        } else {
            &p.data[..64]
        };
        let total_stage = (if upload_key { key_words } else { 0 })
            + (if need_twiddles { TWIDDLE_WORDS } else { 0 })
            + plan_words.len()
            + packed.len();

        let h = self.queues[0].host;
        if total_stage <= INPUT_WORDS {
            let mut off = 0usize;
            if upload_key {
                let dst = unsafe { std::slice::from_raw_parts_mut(h.add(off), key_words) };
                pack_key(dst, t.key, imma);
                unsafe {
                    self.d.upload(self.compute, key_ptr, h.add(off), key_words)?;
                }
                self.times.upload_bytes += 4 * key_words as u64;
                off += key_words;
            }
            if need_twiddles {
                let dst = unsafe { std::slice::from_raw_parts_mut(h.add(off), TWIDDLE_WORDS) };
                dst.copy_from_slice(&twiddles(spliff_core::b4::ROOTS));
                unsafe {
                    self.d
                        .upload(self.compute, self.table, h.add(off), TWIDDLE_WORDS)?;
                }
                self.times.upload_bytes += 4 * TWIDDLE_WORDS as u64;
                off += TWIDDLE_WORDS;
            }
            unsafe {
                h.add(off)
                    .copy_from_nonoverlapping(plan_words.as_ptr(), plan_words.len());
                if p.hot_count != 0 {
                    self.d
                        .upload(self.compute, self.program, h.add(off), plan_words.len())?;
                }
                self.d.upload(self.compute, self.live, h.add(off), 64)?;
            }
            self.times.upload_bytes += 4 * plan_words.len() as u64;
            off += plan_words.len();
            unsafe {
                h.add(off)
                    .copy_from_nonoverlapping(packed.as_ptr(), packed.len());
                self.d
                    .upload(self.compute, self.ring, h.add(off), packed.len())?;
            }
            self.times.upload_bytes += 4 * packed.len() as u64;
        } else {
            if upload_key {
                let dst = unsafe { std::slice::from_raw_parts_mut(h, key_words) };
                pack_key(dst, t.key, imma);
                unsafe {
                    self.d.upload(self.compute, key_ptr, h, key_words)?;
                }
                self.times.upload_bytes += 4 * key_words as u64;
                self.d.sync(self.compute)?;
            }
            if need_twiddles {
                let dst = unsafe { std::slice::from_raw_parts_mut(h, TWIDDLE_WORDS) };
                dst.copy_from_slice(&twiddles(spliff_core::b4::ROOTS));
                unsafe {
                    self.d.upload(self.compute, self.table, h, TWIDDLE_WORDS)?;
                }
                self.times.upload_bytes += 4 * TWIDDLE_WORDS as u64;
                self.d.sync(self.compute)?;
            }
            if p.hot_count != 0 {
                self.setup_copy(self.program, plan_words)?;
            }
            self.setup_copy(self.live, &p.data[..64])?;
            self.setup_copy(self.ring, &packed)?;
            self.times.upload_bytes += 4 * (plan_words.len() + packed.len()) as u64;
        }

        self.check_hot = p.hot_count != 0;
        if self.check_hot {
            if self.hot.is_none() {
                self.hot = Some(Gather {
                    prepare: self.d.function(c"b4_hot_prepare")?,
                    gather: self.d.function(c"b4_hot_gather")?,
                    dense: self.d.alloc(RING_BYTES)?,
                    indices: self.d.alloc(MAX_SELECTORS * 2)?,
                    invalid: self.d.alloc(4)?,
                });
            }
            self.d
                .clear(self.compute, self.hot.as_ref().unwrap().invalid, 4)?;
        }
        self.commit_packed_with_key(
            &p,
            self.ring,
            cols as u32,
            padded as u32,
            self.serialized,
            0,
            key_ptr,
        )?;
        self.merge_hot_with_key(&p, self.serialized, cols as u32, key_ptr)?;

        let out_words = cols * CM_WORDS;
        assert!(out_words + 1 <= INPUT_WORDS);
        let dst_host = self.queues[1].host;
        unsafe {
            self.d
                .download(self.compute, dst_host, self.serialized, out_words)?;
            if self.check_hot {
                self.d.download(
                    self.compute,
                    dst_host.add(out_words),
                    self.hot.as_ref().unwrap().invalid,
                    1,
                )?;
            }
        }
        self.d.sync(self.compute)?;
        if cache_block {
            self.key_blocks += 1;
        }
        if need_twiddles {
            self.twiddles_loaded = true;
        }
        self.times.download_bytes += 4 * (out_words + usize::from(self.check_hot)) as u64;
        self.complete();
        if self.check_hot && unsafe { *dst_host.add(out_words) } != 0 {
            return Err("multi-hot selector".into());
        }
        Ok(unsafe { std::slice::from_raw_parts(dst_host, out_words) }.to_vec())
    }

    fn bind_panel(
        &self,
        words: u32,
        cols: u32,
        stride: u32,
        planes: DevicePtr,
        dst: DevicePtr,
        chain: u32,
    ) -> Result<()> {
        let first = 0u64;
        let n = words.div_ceil(256);
        launch!(
            self,
            chunks,
            [n.div_ceil(32), 1, 1],
            32,
            self.seed,
            self.serialized,
            self.tile,
            first,
            words
        );
        let mut src = self.tile;
        let mut n = n;
        while n > 2 {
            let next = n.div_ceil(2);
            let blocks = next.div_ceil(PARENT_THREADS);
            let target = if src == self.tile { self.cv } else { self.tile };
            launch!(
                self,
                parents,
                [blocks, 1, 1],
                PARENT_THREADS,
                self.seed,
                src,
                target,
                n,
                2u32,
                0u32
            );
            n = if blocks == 1 { 2 } else { next };
            src = target;
        }
        launch!(
            self,
            challenge,
            [1, 1, 1],
            32,
            self.seed,
            src,
            self.alpha,
            planes,
            cols,
            stride,
            dst,
            chain
        );
        Ok(())
    }

    pub fn reset_range(&mut self, p: &Plan, batch: usize) -> Result<()> {
        if batch > TREE * 8 / FRAGMENT_WORDS {
            self.d.sync(self.compute)?;
            for q in &mut self.queues {
                q.collect(&self.d, &mut self.times)?;
            }
            self.complete();
            return Err("CUDA fragment buffer exhausted".into());
        }
        self.d.clear(self.compute, self.cm, CM_WORDS * 4)?;
        self.d.clear(self.compute, self.z, p.words as usize * 128)?;
        self.d
            .clear(self.compute, self.subtrees, batch * FRAGMENT_WORDS * 4)
    }
    pub fn fragments(&mut self, n: usize) -> Result<Vec<Fragment>> {
        let data = self.read(self.subtrees, FRAGMENT_WORDS * n)?;
        Ok(data
            .chunks_exact(8)
            .map(|words| std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]))
            .collect())
    }

    pub fn packed(&mut self, p: &Plan, rows: u32) -> Result<Vec<u32>> {
        let cols = rows.div_ceil(p.pack) as usize;
        let stride = p.words as usize;
        let src = self.read(self.ring, cols.next_multiple_of(32) * stride)?;
        let mut dst = vec![0; cols * stride];
        for (c, col) in dst.chunks_exact_mut(stride).enumerate() {
            for (j, line) in col.chunks_exact_mut(4).enumerate() {
                let off = (c / 32) * stride * 32 + j * 128 + (c % 32) * 4;
                line.copy_from_slice(&src[off..off + 4]);
            }
        }
        Ok(dst)
    }
    pub fn digest(&mut self) -> Result<[u8; 32]> {
        let mut digest = [0; 32];
        for (b, w) in digest.chunks_exact_mut(4).zip(self.read(self.subtrees, 8)?) {
            b.copy_from_slice(&w.to_le_bytes());
        }
        Ok(digest)
    }

    pub fn drain(&mut self) -> Result<()> {
        self.d.sync(self.compute)?;
        for q in &mut self.queues {
            q.collect(&self.d, &mut self.times)?;
        }
        if self.read(self.invalid, 1)?[0] != 0 {
            self.complete();
            return Err("non-Boolean affine row".into());
        }
        if self.check_hot && self.read(self.hot.as_ref().unwrap().invalid, 1)?[0] != 0 {
            self.complete();
            return Err("multi-hot selector".into());
        }
        Ok(())
    }

    fn read(&mut self, ptr: DevicePtr, n: usize) -> Result<Vec<u32>> {
        assert!(n <= INPUT_WORDS);
        let h = self.queues[0].host;
        unsafe {
            self.d.download(self.compute, h, ptr, n)?;
        }
        self.d.sync(self.compute)?;
        self.times.download_bytes += 4 * n as u64;
        Ok(unsafe { std::slice::from_raw_parts(h, n) }.to_vec())
    }

    #[cfg(test)]
    pub fn capture_first_output(&mut self) -> Result<()> {
        let saved = self.times.download_bytes;
        self.last_check = self.read(self.check, 50)?;
        self.times.download_bytes = saved;
        Ok(())
    }

    #[cfg(test)]
    pub fn first_output(&mut self, n: usize) -> Result<Vec<u32>> {
        assert!(n <= 50);
        if self.last_check.len() < n {
            return Err("compact check output not captured".into());
        }
        Ok(self.last_check[..n].to_vec())
    }
    pub fn commitments(&mut self) -> Result<Vec<B4Ring>> {
        let words = self.read(self.cm, CM_WORDS)?;
        Ok(words
            .chunks_exact(512)
            .map(|w| B4Ring {
                p1: w[..256].try_into().unwrap(),
                p2: w[256..].try_into().unwrap(),
            })
            .collect())
    }
    pub fn folded(&mut self, p: &Plan) -> Result<Vec<i32>> {
        Ok(self
            .read(self.z, (p.pack * p.wires) as usize)?
            .into_iter()
            .map(|x| x as i32)
            .collect())
    }
}

fn pack_key(dst: &mut [u32], key: &[B4Ring], imma: bool) {
    if imma || key.len() < 256 * B4_RANK {
        dst.fill(0);
    }
    for (i, r) in key.iter().enumerate() {
        for (prime, a) in [&r.p1, &r.p2].into_iter().enumerate() {
            if imma {
                // One uint4 for each four-ring group and rank (padded to 8 for m16n8k32).
                let ring = i / B4_RANK;
                let rank = i % B4_RANK;
                for (slot, &value) in a.iter().enumerate() {
                    let off = (((prime * 256 + slot) * 64 + ring / 4) * 8 + rank) * 4;
                    for (j, b) in value.to_le_bytes().into_iter().enumerate() {
                        let limb = &mut dst[off + j];
                        if ring % 4 == 0 {
                            *limb = 0;
                        }
                        *limb |= u32::from(b) << (8 * (ring % 4));
                    }
                }
                continue;
            }
            // Consecutive groups of four rings. Each rank loads one
            // uint4 per slot, reused across the four columns.
            let ring = i / B4_RANK;
            let rank = i % B4_RANK;
            let base = (ring / 4) * 4 * CM_WORDS + rank * 2048 + prime * 1024 + ring % 4;
            for slot in 0..256usize {
                let logical = ((slot >> 5) & 3)
                    + (slot & 128)
                    + 4 * ((slot as u8).reverse_bits() as usize >> 3);
                dst[base + 4 * slot] = a[logical];
            }
        }
    }
}

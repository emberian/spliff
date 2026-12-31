use crate::driver::{
    free_all, retire, wipe_all, Cleanup, DevicePtr, Driver, Event, Function, Result, Stream,
};
use crate::plan::*;
use crate::Source;
use spliff_cpu::composite::Batch;
const FRAGMENT_WORDS: usize = 8;
use spliff_core::{field::B4_RANK, B4Ring};

#[derive(Clone, Copy, Debug, Default)]
pub struct KernelTimes {
    pub trace_ms: f64,
    pub gram_bin1_ms: f64,
    pub b4_ms: f64,
    pub fold_ms: f64,
    pub digest_ms: f64,
    /// Packed W stores, including warp and ring padding.
    pub panel_store_bytes: u64,
    /// Logical B4 input, eight words per active ring and live column.
    pub commitment_read_bytes: u64,
    /// Logical W traffic of the later fold. Cache misses are unknown.
    pub fold_read_bytes: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
    /// Explicit host waits, excluding engine initialization and cleanup.
    pub stream_syncs: u64,
    pub event_syncs: u64,
}

struct Queue {
    transfer: Stream,
    host: *mut u32,
    input: DevicePtr,
    ready: Event,
    trace: [Event; 2],
    time: Vec<[Event; 5]>,
    // Some(0) is a trace without replay panels.
    pending: Option<usize>,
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
            pending: None,
        })
    }
    fn reclaim(&mut self, d: &Driver, t: &mut KernelTimes) -> Result<()> {
        if let Some(n) = self.pending {
            // Wait only through this queue's last consumer, leaving
            // the other queue and later Gram computations in flight.
            t.event_syncs += 1;
            d.sync_event(if n == 0 { self.trace[1] } else { self.time[n - 1][4] })?;
        }
        self.collect(d, t)
    }
    fn collect(&mut self, d: &Driver, t: &mut KernelTimes) -> Result<()> {
        if let Some(n) = self.pending.take() {
            t.trace_ms += d.elapsed(self.trace[0], self.trace[1])?;
            for &[a, b, c, e, f] in &self.time[..n] {
                t.gram_bin1_ms += d.elapsed(a, b)?;
                t.b4_ms += d.elapsed(b, c)?;
                t.digest_ms += d.elapsed(c, e)?;
                t.fold_ms += d.elapsed(e, f)?;
            }
        }
        Ok(())
    }
}

const TREE: usize = 65536;
const PARENT_THREADS: u32 = 128;
const SERIAL_WORDS: usize = 4 + MAX_K * (CM_WORDS + MAX_K + PROJECTIONS);

// Hold 16 columns of both prime transforms for the widest stacked key.
const STRIPE_BYTES: usize = 16 * KEY_BITS / 256 * 512 * 4;
const PROJECTION_BYTES: usize = PROJECTIONS * 2 * MAX_WIDTH / 8;
const _: () = assert!(PROJECTION_BYTES >= RING_BYTES);
const _: () = assert!(IMMA_KEY_WORDS + TWIDDLE_WORDS <= INPUT_WORDS);
const _: () = assert!(KEY_WORDS + TWIDDLE_WORDS <= INPUT_WORDS);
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
}

pub struct Session {
    hot: Option<Gather>,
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
    profile: Option<profile::Profile>,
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

#[path = "profile.rs"]
mod profile;

#[path = "resident.rs"]
pub(crate) mod resident;

#[cfg(feature = "spliff-apps")]
#[path = "moe.rs"]
pub(crate) mod moe;

#[path = "qwen4.rs"]
pub(crate) mod qwen4;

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
            serialized: d.alloc(SERIAL_WORDS * 4)?,
            fold: d.function(c"fold_int8_popc")?,
            // Reserve one extra slot past the resident prefix for out-of-prefix global tiles.
            key: d.alloc(
                (if imma.is_some() {
                    IMMA_KEY_WORDS
                } else {
                    KEY_WORDS
                }) * 4
                    * (KEY_BITS / KEY_TILE_BITS + 1),
            )?,
            imma,
            key_blocks: 0,
            table: d.alloc(TWIDDLE_WORDS * 4)?,
            program: d.alloc(PLAN_WORDS * 4)?,
            projection: d.alloc(PROJECTION_BYTES)?,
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
            profile: std::env::var_os("SPLIFF_CUDA_TIMINGS").map(|_| profile::Profile::default()),
            valid: true,
            d,
        };
        drop(ctx);
        Ok(s)
    }

    // A structural call cannot cancel an earlier failed cleanup.
    pub fn touch(&mut self, privacy: spliff_core::PrivacyMode) {
        self.d.needs_scrub |= privacy == spliff_core::PrivacyMode::ZkConstantTime;
    }

    // A driver error can leave a DMA in flight. Once work is queued, an
    // incomplete call retires the session so pinned pages cannot be reused.
    pub fn begin(&mut self) -> Result<()> {
        if !self.valid {
            return Err("previous CUDA operation failed; reinitialize the engine".into());
        }
        self.valid = false;
        self.d.idle = false;
        Ok(())
    }
    pub fn complete(&mut self) {
        self.valid = true;
        self.d.idle = true;
    }
    pub fn retire_session(&mut self) {
        self.valid = false;
        self.d.idle = false;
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
            self.serialized,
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
            buffers.extend([hot.dense, hot.indices]);
        }
        buffers
    }

    /// For constant-time jobs, clear the device buffers of
    /// `scratch` and the pinned staging pages. Every fill is attempted and
    /// the first error is returned. The context must be bound. Buffers a
    /// proof allocated for itself are zeroed by `retire` when it frees them.
    pub fn scrub(&mut self) -> Result<()> {
        if !self.d.needs_scrub {
            return Ok(());
        }
        // An enqueue can fail between the upload and the compute stream's
        // wait on ready. Drain both writers before clearing their inputs.
        let mut status = Ok(());
        for q in &self.queues {
            let synced = self.d.sync(q.transfer);
            if status.is_ok() {
                status = synced;
            }
        }
        let buffers = self.scratch();
        let status = status.and(wipe_all(&mut Cleanup(&mut self.d, self.compute), &buffers));
        // A failed wait can leave DMA using a page. On error confirm all
        // streams are idle or defer the host wipe to driver teardown.
        if status.is_ok() || self.d.drain().is_ok() {
            self.d.wipe_pinned();
        }
        if status.is_err() {
            self.retire_session();
        } else if self.valid {
            // All proof-local frees precede this wipe. On failure leave the
            // flag set so Driver::drop also retries any retained allocation.
            self.d.needs_scrub = false;
        }
        status
    }

    fn retire_buffers(&mut self, buffers: &[DevicePtr]) -> Result<()> {
        if buffers.is_empty() {
            return Ok(());
        }
        let status = if self.d.needs_scrub {
            retire(&mut Cleanup(&mut self.d, self.compute), buffers)
        } else {
            // The last readback normally settled all writers. A failed
            // enqueue can still own a buffer, so drain on that path only.
            if !self.valid {
                self.d.drain()?;
            }
            free_all(&mut Cleanup(&mut self.d, self.compute), buffers)
        };
        if status.is_err() {
            self.retire_session();
        }
        status
    }

    pub fn load_key(&mut self, key: &[B4Ring]) -> Result<()> {
        let _ctx = self.d.bind()?;
        if key.len() != B4_RANK * 256 || self.key_blocks >= KEY_BITS / KEY_TILE_BITS {
            return Err("expected a full B4 block key".into());
        }
        let imma = self.imma.is_some();
        let key_words = if imma { IMMA_KEY_WORDS } else { KEY_WORDS };
        let h = self.queues[0].host;
        let dst = unsafe { std::slice::from_raw_parts_mut(h, key_words) };
        pack_key(dst, key, imma);
        unsafe {
            self.d.upload(
                self.compute,
                self.key + 4 * (self.key_blocks * key_words) as u64,
                h,
                key_words,
            )?;
            if self.key_blocks == 0 {
                let table = twiddles(spliff_core::b4::ROOTS);
                let src = h.add(key_words);
                src.copy_from_nonoverlapping(table.as_ptr(), TWIDDLE_WORDS);
                self.d.upload(self.compute, self.table, src, TWIDDLE_WORDS)?;
            }
        }
        self.times.stream_syncs += 1;
        self.d.sync(self.compute)?;
        self.key_blocks += 1;
        Ok(())
    }

    fn setup_copy(&mut self, base: DevicePtr, words: &[u32]) -> Result<()> {
        self.stage_copy(base, words)?;
        self.times.stream_syncs += 1;
        self.d.sync(self.compute)
    }

    // The next operation on this page must be a compute-stream readback
    // or a wait. Reclaim the previous table's input before writing it.
    fn stage_copy(&mut self, base: DevicePtr, words: &[u32]) -> Result<()> {
        self.stage_parts(base, [words])
    }

    fn stage_parts<'a>(
        &mut self,
        base: DevicePtr,
        parts: impl IntoIterator<Item = &'a [u32]>,
    ) -> Result<()> {
        self.stage_pages(base, parts, None)
    }

    // At the beginning of a pass both pinned pages are available. Fill
    // one while the preceding page is in flight. Always finish on page
    // zero so a subsequent sign or digit upload can use page one.
    fn stage_bulk(&mut self, base: DevicePtr, parts: &[&[u32]]) -> Result<()> {
        let words = parts.iter().map(|part| part.len()).sum::<usize>();
        let pages = words.div_ceil(INPUT_WORDS);
        self.stage_pages(base, parts.iter().copied(), (pages > 1).then_some(pages))
    }

    fn stage_pages<'a>(
        &mut self,
        mut base: DevicePtr,
        parts: impl IntoIterator<Item = &'a [u32]>,
        pages: Option<usize>,
    ) -> Result<()> {
        self.queues[0].reclaim(&self.d, &mut self.times)?;
        if pages.is_some() {
            self.queues[1].reclaim(&self.d, &mut self.times)?;
        }
        let mut page = (pages.unwrap_or(1) - 1) % 2;
        let mut used = 0;
        let mut pending = false;
        for mut src in parts {
            while !src.is_empty() {
                let h = self.queues[page].host;
                let n = src.len().min(INPUT_WORDS - used);
                // SAFETY: the previous transfer, if pending, owns the
                // other page. Every reuse is preceded by a stream wait.
                unsafe { h.add(used).copy_from_nonoverlapping(src.as_ptr(), n) };
                used += n;
                src = &src[n..];
                if used == INPUT_WORDS {
                    if pending {
                        self.times.stream_syncs += 1;
                        self.d.sync(self.compute)?;
                    }
                    unsafe { self.d.upload(self.compute, base, h, used)? };
                    if pages.is_some() {
                        page ^= 1;
                        pending = true;
                    } else {
                        self.times.stream_syncs += 1;
                        self.d.sync(self.compute)?;
                    }
                    base += 4 * used as u64;
                    used = 0;
                }
            }
        }
        if used != 0 {
            if pending {
                self.times.stream_syncs += 1;
                self.d.sync(self.compute)?;
            }
            debug_assert_eq!(page, 0);
            unsafe {
                self.d
                    .upload(self.compute, base, self.queues[0].host, used)?
            };
        }
        Ok(())
    }

    fn as_words(words: &[u64]) -> &[u32] {
        // SAFETY: the driver requires a little-endian host. u64 has
        // sufficient alignment for u32 and contains no padding.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 2) }
    }

    fn stage_u64s<const N: usize>(&mut self, base: DevicePtr, parts: [&[u64]; N]) -> Result<()> {
        let raw = parts.map(Self::as_words);
        self.stage_parts(base, raw)?;
        self.times.upload_bytes += parts.iter().map(|s| 8 * s.len() as u64).sum::<u64>();
        Ok(())
    }

    // Use the other pinned page so a twiddle or key upload can still
    // be in flight. Both pages are reusable after the next readback.
    fn stage_digits(&mut self, base: DevicePtr, digits: &[i16]) -> Result<()> {
        if !digits.len().is_multiple_of(2) {
            return Err("unpaired CUDA digits".into());
        }
        // SAFETY: i16 has no padding. The upload copies the native bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(digits.as_ptr().cast::<i8>(), std::mem::size_of_val(digits))
        };
        self.stage_bytes(base, bytes)
    }

    // The upper tree already has contiguous planes. Convert directly
    // into the idle pinned page while the key is uploaded on page zero.
    fn stage_upper(&mut self, base: DevicePtr, values: &[i32]) -> Result<()> {
        if !values.len().is_multiple_of(2) || values.len() > 2 * INPUT_WORDS {
            return Err("invalid upper tree stripe".into());
        }
        self.queues[1].reclaim(&self.d, &mut self.times)?;
        let h = self.queues[1].host;
        // SAFETY: this exclusive page holds INPUT_WORDS u32s, and the
        // caller completes the compute-stream readback before reusing it.
        let dst = unsafe { std::slice::from_raw_parts_mut(h.cast::<i16>(), values.len()) };
        let mut bits = 0;
        for (out, &v) in dst.iter_mut().zip(values) {
            bits |= v.wrapping_add(32768);
            *out = v as i16;
        }
        if bits as u32 >= 65536 {
            return Err("invalid upper tree digit".into());
        }
        unsafe { self.d.upload(self.compute, base, h, values.len() / 2)? };
        self.times.upload_bytes += 2 * values.len() as u64;
        Ok(())
    }

    fn stage_bytes(&mut self, base: DevicePtr, digits: &[i8]) -> Result<()> {
        self.stage_signed::<false>(base, digits)
    }

    // Pack eight signed radix-four digits into the two table indices
    // consumed by the range kernel, directly on the pinned page.
    fn stage_radix4(&mut self, base: DevicePtr, digits: &[i8]) -> Result<()> {
        self.stage_signed::<true>(base, digits)
    }

    fn stage_signed<const PACK: bool>(&mut self, base: DevicePtr, digits: &[i8]) -> Result<()> {
        let per_word = if PACK { 16 } else { 4 };
        if !digits.len().is_multiple_of(per_word) {
            return Err("incomplete CUDA upload word".into());
        }
        self.queues[1].reclaim(&self.d, &mut self.times)?;
        let h = self.queues[1].host;
        for (i, chunk) in digits.chunks(per_word * INPUT_WORDS).enumerate() {
            if i != 0 {
                self.times.stream_syncs += 1;
                self.d.sync(self.compute)?;
            }
            let words = chunk.len() / per_word;
            // SAFETY: the reclaimed page has INPUT_WORDS aligned words.
            // Each chunk fills an integral number of words before DMA.
            if PACK {
                let dst = unsafe { std::slice::from_raw_parts_mut(h.cast::<u16>(), words * 2) };
                for (out, d) in dst.iter_mut().zip(chunk.as_chunks::<8>().0) {
                    // Bias by two modulo four in each byte, then compact
                    // pairs, groups of four and finally all eight codes.
                    let x = u64::from_le_bytes(d.map(|v| v as u8));
                    let x = (x ^ 0x0202_0202_0202_0202) & 0x0303_0303_0303_0303;
                    let x = (x | (x >> 6)) & 0x000f_000f_000f_000f;
                    let x = (x | (x >> 12)) & 0x0000_00ff_0000_00ff;
                    *out = (x | (x >> 24)) as u16;
                }
            } else {
                unsafe {
                    h.cast::<i8>()
                        .copy_from_nonoverlapping(chunk.as_ptr(), chunk.len())
                };
            }
            unsafe {
                self.d
                    .upload(self.compute, base + 4 * (i * INPUT_WORDS) as u64, h, words)?
            };
            self.times.upload_bytes += (4 * words) as u64;
        }
        Ok(())
    }

    pub fn start_trace(&mut self, p: &Plan) -> Result<()> {
        self.times = KernelTimes::default();
        self.setup_copy(self.program, &p.data)?;
        self.times.upload_bytes = 4 * p.data.len() as u64;
        Ok(())
    }

    pub fn start(&mut self, p: &Plan, j: &[u32], seed: &[u8; 32]) -> Result<()> {
        if j.len() != p.words as usize * 2 * PROJECTIONS {
            self.complete();
            return Err("wrong Bin1 shape".into());
        }
        self.times = KernelTimes::default();
        self.d.clear(self.compute, self.invalid, 4)?;
        self.prepare_hot(p)?;
        self.ensure_key(p.words as usize * 32)?;
        self.initialize_panel(p, j, seed)
    }

    fn prepare_hot(&mut self, p: &Plan) -> Result<()> {
        if p.hot_count != 0 && self.hot.is_none() {
            self.hot = Some(Gather {
                prepare: self.d.function(c"b4_hot_prepare")?,
                gather: self.d.function(c"b4_hot_gather")?,
                dense: self.d.alloc(RING_BYTES)?,
                indices: self.d.alloc(MAX_SELECTORS * 2)?,
            });
        }
        Ok(())
    }

    fn ensure_key(&mut self, bits: usize) -> Result<()> {
        let blocks = bits.div_ceil(KEY_TILE_BITS);
        if blocks > self.key_blocks {
            let key_words = if self.imma.is_some() {
                IMMA_KEY_WORDS
            } else {
                KEY_WORDS
            };
            for block in spliff_core::b4::key_tiles(blocks * 256, 256).skip(self.key_blocks) {
                self.load_key(&block)?;
                self.times.upload_bytes += 4 * key_words as u64;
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
            self.stage_copy(
                self.seed,
                &std::array::from_fn::<_, 8, _>(|i| {
                    u32::from_le_bytes(seed[i * 4..i * 4 + 4].try_into().unwrap())
                }),
            )?;
        }
        self.times.upload_bytes += 4 * (n + j.len() + 8) as u64;
        self.times.stream_syncs += 1;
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
        fragment_base: Option<usize>,
    ) -> Result<()> {
        let id = (idx / p.batch) & 1;
        let q = &mut self.queues[id];
        q.reclaim(&self.d, &mut self.times)?;
        let stride = rows.div_ceil(32);
        let mut packed_stride = 0;
        let count = match source {
            Source::Table(spec, stream) if stream.packed_words().is_some() => {
                let data = stream.packed_words().ok_or("missing packed rows")?;
                let pitch = resident::dense::packed_stride(spec)
                    .filter(|_| p.compiled.is_none())
                    .ok_or("packed rows require a contiguous hint schedule")?;
                if usize::try_from(stream.total_rows()).ok().and_then(|n| n.checked_mul(pitch)) != Some(data.len()) {
                    return Err("invalid packed row storage".into());
                }
                let off = start as usize * pitch;
                let n = rows as usize * pitch;
                if n > INPUT_WORDS / 2 {
                    return Err("packed rows exceed staging page".into());
                }
                // SAFETY: the source has n complete rows and reclaim has
                // settled all previous readers of this pinned page.
                let words = Self::as_words(&data[off..off+n]);
                unsafe { q.host.copy_from_nonoverlapping(words.as_ptr(), words.len()) };
                packed_stride = (pitch * 2) as u32;
                words.len()
            }
            Source::Table(spec, stream) => {
                let public = spec.public_ties;
                let nh = (stride * spec.num_hints) as usize;
                let count = nh + (stride * public) as usize;
                assert!(count <= INPUT_WORDS);
                let planes = unsafe { std::slice::from_raw_parts_mut(q.host, count) };
                let (hint, pub_words) = planes.split_at_mut(nh);
                hint.fill(0);
                let public_stride = public.div_ceil(32) as usize;
                let input = &mut public_words[..public_stride * rows as usize];
                input.fill(0);
                stream.fill_batch(start, rows as usize, input, hint);
                spliff_cpu::panel::pack_public_planes(
                    input,
                    rows as usize,
                    public as usize,
                    pub_words,
                );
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
        if count != 0 {
            if let Some(timer) = self.profile.as_mut().filter(|_| p.work == Work::Resident) {
                timer.start(&mut self.d, q.transfer, "trace_upload")?;
            }
            unsafe {
                self.d.upload(q.transfer, q.input, q.host, count)?;
            }
            if let Some(timer) = self.profile.as_ref().filter(|_| p.work == Work::Resident) {
                timer.end(&self.d, q.transfer)?;
            }
        }
        self.times.upload_bytes += 4 * count as u64;
        self.d.record(q.ready, q.transfer)?;
        self.d.wait(self.compute, q.ready)?;
        let [begin, end] = q.trace;
        let input = q.input;
        // A resident trace consumes full logical panels, including the
        // zero rows at the end. Non-resident traces read only live slabs.
        let columns = if p.work == Work::Resident {
            rows.next_multiple_of(p.columns)
        } else {
            rows.div_ceil(p.pack).next_multiple_of(32)
        };
        self.times.panel_store_bytes += 4 * u64::from(columns) * u64::from(p.words);
        let v = self.ring + 4 * u64::from(p.words) * u64::from(columns);
        let tiles = columns * (p.words + p.vwords) / 128;
        if p.work == Work::Resident {
            self.start_interval("trace_pack")?;
        }
        self.d.record(begin, self.compute)?;
        if let Source::Compact(hash, _) = source {
            let kind = hash as u32;
            let check = if cfg!(test) && idx == 0 { self.check } else { 0 };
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
                check
            );
        } else if let Some(schedule) = p.compiled {
            match schedule {
                Schedule::KeccakRound | Schedule::Hash(crate::CompactHash::Keccak) => {
                    let kernel = self.d.function(c"srel_keccak")?;
                    let linked = u32::from(schedule == Schedule::KeccakRound);
                    let descriptors =
                        self.program + 4 * (p.data.len() as u64 - 3 * u64::from(p.checks));
                    launch!(self,@kernel,[columns/32,1,1],320,input,self.ring,v,rows,stride,
                        p.words,p.vwords,linked,self.invalid,descriptors,p.checks);
                    launch!(
                        self,
                        pack,
                        [tiles.div_ceil(32), 1, 1],
                        1024,
                        self.ring,
                        tiles,
                        0u64,
                        p.words
                    );
                }
                Schedule::Hash(hash) => {
                    let kernel = self.d.function(c"srel_words")?;
                    let kind = hash as u32;
                    launch!(self,@kernel,[columns/32,1,1],32,input,self.ring,v,rows,stride,
                        p.words,p.vwords,kind,self.invalid);
                }
            }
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
                self.invalid,
                self.program + 4 * (p.data.len() as u64 - 3 * u64::from(p.checks)),
                p.checks,
                packed_stride
            );
            // The projection buffer is idle during a host trace and can
            // hold the entire arena in the sink's column-major layout.
            let linear = if p.work == Work::Trace {
                self.projection
            } else {
                0
            };
            launch!(
                self,
                pack,
                [tiles.div_ceil(32), 1, 1],
                1024,
                self.ring,
                tiles,
                linear,
                p.words
            );
        }
        self.d.record(end, self.compute)?;
        if p.work == Work::Resident {
            self.end_interval()?;
        }
        if !matches!(p.work, Work::Replay(_)) {
            self.queues[id].pending = Some(0);
            return Ok(());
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
        self.queues[id].pending = Some(batch);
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

        self.times.commitment_read_bytes += 32 * u64::from(p.active_rings) * u64::from(cols);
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
            beta,
            u32::from(p.work.sparse())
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
            let n = (p.words * padded).max((p.hot_count + 31 * p.hot_wide) * cols);
            launch!(
                self,
                hot.prepare,
                [n.div_ceil(256), 1, 1],
                256,
                w,
                meta,
                hot.dense,
                hot.indices,
                p.words,
                cols,
                p.hot_count,
                p.hot_wide
            );
            hot.dense
        } else {
            w
        };
        self.commit_dense_with_key(dense, rings, cols, commitments, partial, key, p.work.sparse())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_dense_with_key(
        &self,
        dense: DevicePtr,
        rings: u32,
        cols: u32,
        commitments: DevicePtr,
        partial: DevicePtr,
        key: DevicePtr,
        sparse: bool,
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
                cols,
                u32::from(sparse)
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
        privacy: spliff_core::PrivacyMode,
    ) -> Result<Vec<u32>> {
        let cols = t.w.len() / t.stride;
        let padded = cols.next_multiple_of(32);
        // global::commit_packed checks whole selectors before splitting
        // them into tiles, including columns that may be entirely padding.
        let p = Plan::build(&t.spec, 1, padded, Work::Binary(privacy))?;
        self.begin()?;
        if tile_index == 0 {
            self.times = KernelTimes::default();
        }
        let imma = self.imma.is_some();
        let key_words = if imma { IMMA_KEY_WORDS } else { KEY_WORDS };
        let tile_slot = KEY_BITS / KEY_TILE_BITS;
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
        // Global tiles contain at most 128 columns of 65536 bits. Even
        // with a fresh key and one descriptor per bit they fit one queue.
        let key_len = if upload_key { key_words } else { 0 };
        let packed_len = padded * t.stride;
        let total = key_len + p.data.len() + packed_len;
        if total > INPUT_WORDS || packed_len > RING_BYTES / 4 {
            self.complete();
            return Err("oversized CUDA binary tile".into());
        }
        self.prepare_hot(&p)?;
        let h = self.queues[0].host;
        // SAFETY: the three staging regions are disjoint, bounded above
        // and left untouched until the result download has synchronized.
        unsafe {
            if upload_key {
                pack_key(std::slice::from_raw_parts_mut(h, key_len), t.key, imma);
                self.d.upload(self.compute, key_ptr, h, key_len)?;
            }
            let plan = h.add(key_len);
            plan.copy_from_nonoverlapping(p.data.as_ptr(), p.data.len());
            if p.hot_count != 0 {
                self.d.upload(self.compute, self.program, plan, p.data.len())?;
            }
            self.d.upload(self.compute, self.live, plan, 64)?;
            let packed = std::slice::from_raw_parts_mut(plan.add(p.data.len()), packed_len);
            for (slab, src) in packed.chunks_exact_mut(32 * t.stride)
                .zip(t.w.chunks(32 * t.stride))
            {
                let live = src.len() / t.stride;
                for (i, tile) in slab.chunks_exact_mut(128).enumerate() {
                    for (dst, line) in tile.chunks_exact_mut(4).zip(src.chunks_exact(t.stride)) {
                        dst.copy_from_slice(&line[4 * i..4 * i + 4]);
                    }
                    tile[live * 4..].fill(0);
                }
            }
            self.d.upload(self.compute, self.ring, packed.as_ptr(), packed_len)?;
        }
        let program_len = if p.hot_count != 0 { p.data.len() } else { 0 };
        self.times.upload_bytes += 4 * (key_len + program_len + 64 + packed_len) as u64;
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

        let images = self.read(self.serialized, cols * CM_WORDS)?.to_vec();
        if cache_block {
            self.key_blocks += 1;
        }
        self.complete();
        Ok(images)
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
        let src = self.hash_children(self.serialized, words)?;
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

    fn hash_children(&self, input: DevicePtr, words: u32) -> Result<DevicePtr> {
        assert!(words > 256 && words as usize <= TREE * 256);
        let n = words.div_ceil(256);
        launch!(
            self,
            chunks,
            [n.div_ceil(32), 1, 1],
            32,
            self.seed,
            input,
            self.tile,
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
                n
            );
            n = if blocks == 1 { 2 } else { next };
            src = target;
        }
        Ok(src)
    }

    pub fn reset_range(&mut self, p: &Plan, batch: usize) -> Result<()> {
        if batch > TREE * 8 / FRAGMENT_WORDS {
            self.times.stream_syncs += 1;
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

    pub fn packed(&mut self, p: &Plan, rows: u32) -> Result<&[u32]> {
        let cols = rows.div_ceil(p.pack) as usize;
        self.read(self.projection, cols * p.words as usize)
    }
    pub fn finish_panels(&mut self, p: &Plan, n: usize, trace_start: f64) -> Result<Batch> {
        let [invalid, z, cm, digests] = self.read_many([
            (self.invalid, 1),
            (self.z, (p.pack * p.wires) as usize),
            (self.cm, CM_WORDS),
            (self.subtrees, FRAGMENT_WORDS * n),
        ])?;
        if invalid[0] != 0 {
            self.complete();
            return Err("invalid affine row or selector".into());
        }
        Ok(Batch {
            z: z.iter().map(|&x| x as i32).collect(),
            cm: cm
                .chunks_exact(512)
                .map(|w| B4Ring {
                    p1: w[..256].try_into().unwrap(),
                    p2: w[256..].try_into().unwrap(),
                })
                .collect(),
            fragments: digests
                .chunks_exact(FRAGMENT_WORDS)
                .map(|words| std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]))
                .collect(),
            trace_ms: self.times.trace_ms - trace_start,
        })
    }

    fn read(&mut self, ptr: DevicePtr, n: usize) -> Result<&[u32]> {
        Ok(self.read_many([(ptr, n)])?[0])
    }

    /// Queue disjoint slices of one pinned page and wait once. Every input
    /// transfer precedes its compute-stream wait, hence also these downloads.
    fn read_many<const N: usize>(&mut self, spans: [(DevicePtr, usize); N]) -> Result<[&[u32]; N]> {
        if spans.iter().fold(0usize, |s, &(_, n)| s.saturating_add(n)) > INPUT_WORDS {
            return Err("CUDA readback exceeds pinned staging capacity".into());
        }
        let h = self.queues[0].host;
        let mut offset = 0;
        for (ptr, n) in spans {
            if n != 0 {
                unsafe { self.d.download(self.compute, h.add(offset), ptr, n)? };
                offset += n;
            }
        }
        self.times.stream_syncs += 1;
        self.d.sync(self.compute)?;
        for q in &mut self.queues {
            q.collect(&self.d, &mut self.times)?;
        }
        self.collect_intervals()?;
        self.times.download_bytes += 4 * offset as u64;
        // SAFETY: the stream initialized this prefix. The exclusive session
        // borrow prevents any subsequent DMA until the slices expire.
        let mut data = unsafe { std::slice::from_raw_parts(h, offset) };
        Ok(spans.map(|(_, n)| {
            let (part, rest) = data.split_at(n);
            data = rest;
            part
        }))
    }

    #[cfg(test)]
    pub fn capture_first_output(&mut self) -> Result<()> {
        let saved = self.times.download_bytes;
        self.last_check = self.read(self.check, 50)?.to_vec();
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

//! GPU execution of the integer MoE block. Only public routes and compact
//! proof products cross the host boundary during a rollout. The checks
//! below exercise the dense relation locally and do not seal a receipt.
use super::*;
use crate::{CudaAmpereEngine, DenseDeviceRows};
use spliff_apps::co_inference::dense::{Buckets, Panels, EXPERTS, HIDDEN, INTER, TOP};
use spliff_apps::co_inference::qwen4::{self, ExpertTrace, LayerTrace, Token};
use spliff_core::{SrelBundle, Transcript};
use spliff_prover::stage1::FoldedLayout;
use spliff_verify::links::fold::{alpha, TAU};
use std::{io::Read, time::Instant};

const ROUTER: usize = HIDDEN * EXPERTS;
const BANK: usize = 3 * INTER * HIDDEN;
const WEIGHTS: usize = ROUTER + (EXPERTS + 1) * BANK;
const MAX_T: usize = 4096;
const MAX_N: usize = MAX_T * (TOP + 1);
const NX: usize = HIDDEN + INTER;
const NY: usize = HIDDEN + 2 * INTER;

#[derive(Default, Debug)]
pub struct MoeTimings {
    pub forward_ms: f64,
    pub stage_ms: f64,
    pub pack_ms: f64,
    pub b4_ms: f64,
    pub gram_bin1_ms: f64,
    pub fold_ms: f64,
    pub rw_ms: f64,
    pub collapse_ms: f64,
    pub check_ms: f64,
    pub upload: u64,
    pub download: u64,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Forward,
    Full,
    Reduced,
    Parity,
}

#[derive(Clone, Copy, PartialEq)]
enum Projection {
    Router,
    Expert,
    SharedDown,
}

struct Table {
    bundle: SrelBundle,
    layout: FoldedLayout,
    plans: Vec<Plan>,
}
impl Table {
    fn new(n: usize, nx: usize, ny: usize, ranked: bool) -> Result<Self> {
        let x = vec![0; nx];
        let y = vec![0; ny];
        let spec = if ranked {
            Panels::ranked(&[0x0706050403020100], &x, &y)
        } else {
            Panels::new(&[0], &x, &y)
        }
        .map_err(|e| e.to_string())?
        .spec();
        let bundle = SrelBundle {
            name: spec.name.clone(),
            tables: vec![spec],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        };
        let (l, s) = spliff_verify::b4_folded::layout(&bundle, n, &[]).ok_or("B4 layout")?;
        let layout = FoldedLayout::for_schedule(&bundle, &l, Some(&s)).ok_or("resident layout")?;
        let plans = resident::resident_plans(&bundle, &layout, &[n as u64], &[], true)
            .map_err(|e| format!("dense plan: {e:?}"))?;
        Ok(Self {
            bundle,
            layout,
            plans,
        })
    }
}

/// Owns an isolated CUDA session and a read-only, authenticated weight
/// bank. The driver frees all allocations on teardown, including on error.
pub struct IntegerMoe {
    engine: CudaAmpereEngine,
    bank: DevicePtr,
    inputs: [DevicePtr; 2],
    router: DenseDeviceRows,
    grouped: DenseDeviceRows,
    mixed: DevicePtr,
    tasks: DevicePtr,
    order: DevicePtr,
    offsets: DevicePtr,
    r: DevicePtr,
    v: DevicePtr,
    masks: DevicePtr,
    partial: DevicePtr,
    marks: [Event; 3],
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

impl IntegerMoe {
    pub fn load(mut source: impl Read) -> Result<Self> {
        let engine = CudaAmpereEngine::try_new()?;
        let mut s = engine.session.lock().map_err(|_| "CUDA session poisoned")?;
        let _ctx = s.d.bind()?;
        let bank = s.d.alloc(40 * WEIGHTS)?;
        let mut bytes = vec![0u8; WEIGHTS];
        for layer in 0..40 {
            source.read_exact(&mut bytes).map_err(|e| e.to_string())?;
            let keys = &qwen4::model_key()[8 + layer * 258 * 32..][..258 * 32];
            let matches = |w: &[u8], key: &[u8]| {
                blake3::derive_key("spliff/qwen4/integer-matrix/v1", w) == key
            };
            let valid = std::thread::scope(|scope| {
                let jobs: Vec<_> = bytes[ROUTER..]
                    .chunks(33 * BANK)
                    .zip(keys[32..].chunks(33 * 32))
                    .map(|(ws, ks)| {
                        scope.spawn(move || {
                            ws.chunks_exact(BANK)
                                .zip(ks.chunks_exact(32))
                                .all(|(w, k)| matches(w, k))
                        })
                    })
                    .collect();
                matches(&bytes[..ROUTER], &keys[..32])
                    && jobs.into_iter().all(|j| j.join().unwrap_or(false))
            });
            if !valid {
                return Err(format!("wrong integer weights in layer {layer}"));
            }
            // SAFETY: signed and unsigned bytes have the same representation.
            let raw = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), WEIGHTS) };
            s.stage_bytes(bank + (layer * WEIGHTS) as u64, raw)?;
            s.d.sync(s.compute)?;
        }
        if source.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("trailing weights".into());
        }
        let mut alloc = |n| s.d.alloc(n);
        let inputs = [alloc(MAX_T * HIDDEN)?, alloc(MAX_T * HIDDEN)?];
        let router = DenseDeviceRows {
            keys: alloc(MAX_T * 8)?,
            x: inputs[0],
            y: alloc(MAX_T * EXPERTS * 4)?,
        };
        let grouped = DenseDeviceRows {
            keys: alloc(MAX_N * 8)?,
            x: alloc(MAX_N * NX)?,
            y: alloc(MAX_N * NY * 4)?,
        };
        let mixed = alloc(MAX_T * HIDDEN * 4)?;
        let tasks = alloc((MAX_N / 32 + EXPERTS + 1) * 8)?;
        let order = alloc(MAX_N * 4)?;
        let offsets = alloc((EXPERTS + 2) * 4)?;
        let r = alloc(NY * 32)?;
        let v = alloc((EXPERTS + 1) * NX * 32)?;
        let masks = alloc((MAX_N + MAX_T) * TAU * 2)?;
        let partial = alloc((EXPERTS + MAX_T.div_ceil(256)) * TAU * 4 * ((NX + NY) / 32) * 8)?;
        let marks = [s.d.event()?, s.d.event()?, s.d.event()?];
        drop(s);
        Ok(Self {
            engine,
            bank,
            inputs,
            router,
            grouped,
            mixed,
            tasks,
            order,
            offsets,
            r,
            v,
            masks,
            partial,
            marks,
        })
    }

    fn forward(
        &self,
        t: usize,
        w: DevicePtr,
        router: DenseDeviceRows,
        next: DevicePtr,
        mode: Mode,
    ) -> Result<()> {
        let mut guard = self
            .engine
            .session
            .lock()
            .map_err(|_| "CUDA session poisoned")?;
        let s = &mut *guard;
        let _ctx = s.d.bind()?;
        s.begin()?;
        let gemm = s.d.function(c"moe_int8")?;
        let gather = s.d.function(c"moe_inputs")?;
        let gate = s.d.function(c"moe_gate")?;
        let mix = s.d.function(c"moe_mix")?;
        let mut jobs = Vec::new();
        for i in (0..t).step_by(32) {
            jobs.extend([i as u32, (i + 32).min(t) as u32]);
        }
        s.stage_copy(self.tasks, &jobs)?;
        launch!(s,@gemm,[2,t.div_ceil(32) as u32,1],128,router.x,w,router.y,self.tasks,0u64,2048u32,2048u32,256u32,0u32);
        let scores = s.read(router.y, t * EXPERTS)?;
        // SAFETY: same layout and the download has completed.
        let scores =
            unsafe { std::slice::from_raw_parts(scores.as_ptr().cast::<i32>(), scores.len()) };
        let b = Buckets::route(scores).map_err(|e| e.to_string())?;
        let winners: Vec<_> = b
            .winners()
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect();
        let keys: Vec<_> = b.calls().iter().map(|c| c.key()).collect();
        let reduced = mode == Mode::Reduced;
        let mut offsets = vec![0u32];
        jobs.clear();
        for e in 0..=EXPERTS {
            let range = b.range(e);
            offsets.push(range.end as u32);
            for i in range.clone().step_by(32) {
                jobs.extend([i as u32, (i + 32).min(range.end) as u32]);
            }
        }
        let group = self.grouped;
        s.stage_u64s(router.keys, [&winners])?;
        s.d.sync(s.compute)?;
        s.stage_u64s(group.keys, [&keys])?;
        s.d.sync(s.compute)?;
        if !reduced {
            let mut order = vec![0u32; keys.len()];
            for (i, c) in b.calls().iter().enumerate() {
                order[c.token as usize * 9 + c.rank as usize] = i as u32;
            }
            s.setup_copy(self.order, &order)?;
        }
        s.setup_copy(self.offsets, &offsets)?;
        s.stage_copy(self.tasks, &jobs)?;
        let n = keys.len() as u32;
        let tiles = (jobs.len() / 2) as u32;
        let ww = w + ROUTER as u64;
        launch!(s,@gather,[n,1,1],128,router.x,group.keys,group.x);
        let stride = if reduced { 1024u32 } else { 3072 };
        launch!(s,@gemm,[8,tiles,1],128,group.x,ww,group.y,self.tasks,group.keys,2048u32,2560u32,stride,BANK as u32);
        launch!(s,@gate,[n,1,1],512,group.x,group.y,stride);
        let (dst, ys, src, order) = if reduced {
            s.d.clear(s.compute, self.mixed, t * HIDDEN * 4)?;
            (self.mixed, 0u32, self.mixed, 0u64)
        } else {
            (group.y + 4096, 3072, group.y, self.order)
        };
        launch!(s,@gemm,[16,tiles,1],128,group.x+2048,ww+2097152,dst,self.tasks,group.keys,512u32,2560u32,ys,BANK as u32);
        let reference = if mode == Mode::Parity { self.mixed } else { 0 };
        launch!(s,@mix,[t as u32,8,1],256,src,order,next,reference);
        s.d.sync(s.compute)?;
        s.complete();
        Ok(())
    }

    fn check(
        &self,
        rows: DenseDeviceRows,
        w: DevicePtr,
        n: usize,
        projection: Projection,
        tr: &mut Transcript,
        times: &mut MoeTimings,
    ) -> Result<()> {
        let expert = projection != Projection::Router;
        let reduced = projection == Projection::SharedDown;
        let (stride, outputs, ne) = if expert {
            (NX, NY, 257u32)
        } else {
            (HIDDEN, EXPERTS, 1)
        };
        // Shared R occupies the last 2048 entries. Keep all three
        // draws (Stage 1, gate/up and token) separate.
        let r: Vec<_> = (0..outputs).map(|_| tr.draw_e4(b"dense/R").0).collect();
        let mut a = alpha(tr, n);
        let (nx, ny) = if reduced {
            tr.absorb_bytes(b"dense/beta", b"token/v1");
            a.extend(alpha(tr, n / (TOP + 1)));
            (HIDDEN, 2 * INTER)
        } else {
            (stride, outputs)
        };
        let mut guard = self
            .engine
            .session
            .lock()
            .map_err(|_| "CUDA session poisoned")?;
        let s = &mut *guard;
        let _ctx = s.d.bind()?;
        s.begin()?;
        let rw = s.d.function(c"moe_rw")?;
        let contract = s.d.function(c"moe_contract")?;
        let check = s.d.function(c"moe_check")?;
        s.d.clear(s.compute, s.invalid, 4)?;
        let offsets = if expert {
            self.offsets
        } else {
            s.setup_copy(s.ring, &[0, n as u32])?;
            s.ring
        };
        s.stage_u64s(self.r, [r.as_flattened()])?;
        s.stage_digits(self.masks, a.as_flattened())?;
        let [start, mid, end] = self.marks;
        s.d.record(start, s.compute)?;
        if expert {
            launch!(s,@rw,[16,ne,1],128,w,self.r,self.v,2048u32,1024u32,BANK as u32,2560u32);
            launch!(s,@rw,[4,ne,1],128,w+2097152,self.r+32768,self.v+65536,512u32,2048u32,BANK as u32,2560u32);
        } else {
            launch!(s,@rw,[16,1,1],128,w,self.r,self.v,2048u32,256u32,0u32,2048u32);
        }
        s.d.record(mid, s.compute)?;
        let width = (nx + ny) as u32;
        let tokens = if expert { n / (TOP + 1) } else { n } as u32;
        let strips = tokens.div_ceil(256);
        let last = ne - 1;
        let lanes = TAU as u32 * 4;
        let last_ptr = self.partial + u64::from(last * lanes * (width / 32)) * 8;
        launch!(s,@contract,[width/128,last+strips,3],128,rows.x,rows.y,self.masks,self.v,self.r,offsets,self.partial,nx as u32,ny as u32,stride as u32,last);
        if last > 0 {
            launch!(s,@check,[last*lanes,1,1],32,self.partial,s.invalid,width/32);
        }
        launch!(s,@check,[lanes,1,1],32,last_ptr,s.invalid,strips*(width/32));
        if reduced {
            let down = s.d.function(c"moe_shared_down")?;
            let parts = (last + strips) * 16 + strips * 64;
            let beta = self.masks + (n * TAU * 2) as u64;
            launch!(s,@down,[16,last+2*strips,3],128,rows.x,rows.keys,self.mixed,beta,self.v,self.r,offsets,self.partial,tokens,parts);
            launch!(s,@check,[TAU as u32*4,1,1],32,self.partial,s.invalid,parts);
        }
        s.d.record(end, s.compute)?;
        let flag = s.read(s.invalid, 1)?[0];
        s.complete();
        if flag != 0 {
            return Err(format!("two-sided contraction failed for {nx} x {ny}"));
        }
        times.rw_ms += s.d.elapsed(start, mid)?;
        times.collapse_ms += s.d.elapsed(mid, end)?;
        Ok(())
    }

    fn stage(
        &self,
        table: &Table,
        rows: DenseDeviceRows,
        tr: &mut Transcript,
        times: &mut MoeTimings,
    ) -> Result<()> {
        // SAFETY: forward synchronized the producer. The isolated session
        // owns these arrays and the rollout holds exclusive access.
        unsafe {
            self.engine
                .check_device_table(&table.bundle, &table.layout, rows, &table.plans, tr)?;
        }
        let stat = self.engine.last_times();
        times.pack_ms += stat.trace_ms;
        times.b4_ms += stat.b4_ms;
        times.gram_bin1_ms += stat.gram_bin1_ms;
        times.fold_ms += stat.fold_ms;
        times.upload += stat.upload_bytes;
        times.download += stat.download_bytes;
        Ok(())
    }

    /// A batch of independent integer block inputs. Between blocks the
    /// mixed output is rescaled by 256 and saturated to a signed byte.
    pub fn rollout(&mut self, input: &[i8], check: bool) -> Result<MoeTimings> {
        self.with_workspace(|| self.run(input, if check { Mode::Full } else { Mode::Forward }))
    }

    /// Stage 1 and local signed projections on the reduced three-table layout.
    pub fn rollout_y_elim(&mut self, input: &[i8]) -> Result<MoeTimings> {
        self.with_workspace(|| self.run(input, Mode::Reduced))
    }

    /// Compare every mixture before saturation and every next input against
    /// the ordinary down epilogue, outside timed trials.
    pub fn check_y_elim_parity(&mut self, input: &[i8]) -> Result<()> {
        self.with_workspace(|| self.run(input, Mode::Parity).map(|_| ()))
    }

    fn boundary(&self, t: usize, next: DevicePtr) -> Result<Vec<u32>> {
        let mut s = self
            .engine
            .session
            .lock()
            .map_err(|_| "CUDA session poisoned")?;
        let _ctx = s.d.bind()?;
        s.begin()?;
        let mut words = Vec::with_capacity(t * HIDDEN * 5 / 4);
        for (ptr, n) in [(self.mixed, t * HIDDEN), (next, t * HIDDEN / 4)] {
            for i in (0..n).step_by(INPUT_WORDS) {
                words.extend_from_slice(s.read(ptr + (4 * i) as u64, (n - i).min(INPUT_WORDS))?);
            }
        }
        s.complete();
        Ok(words)
    }

    // The private session never escapes this model. Keep the scratch
    // pages across layers, then wipe once, also on early error returns.
    fn with_workspace<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut cleanup = Workspace(Some(self));
        let result = f();
        cleanup.finish()?;
        result
    }

    fn run(&self, input: &[i8], mode: Mode) -> Result<MoeTimings> {
        if input.is_empty() || input.len() > MAX_T * HIDDEN || !input.len().is_multiple_of(HIDDEN) {
            return Err("invalid rollout input".into());
        }
        let t = input.len() / HIDDEN;
        let reduced = mode == Mode::Reduced;
        let tables = if matches!(mode, Mode::Full | Mode::Reduced) {
            let rt = Table::new(t, HIDDEN, EXPERTS, reduced)?;
            let et = Table::new(9 * t, NX, if reduced { 2 * INTER } else { NY }, false)?;
            let mt = reduced
                .then(|| Table::new(t, 0, HIDDEN, false))
                .transpose()?;
            Some((rt, et, mt))
        } else {
            None
        };
        let mut times = MoeTimings::default();
        let mut tr = Transcript::new(
            &blake3::derive_key("spliff/qwen4/dense/measurement/v1", qwen4::model_key()),
            &[0; 32],
        );
        tr.absorb_u64(t as u64);
        if reduced {
            tr.absorb_bytes(b"dense/layout", b"ranked+shared-down/i28/v1");
        }
        {
            let mut s = self
                .engine
                .session
                .lock()
                .map_err(|_| "CUDA session poisoned")?;
            let _ctx = s.d.bind()?;
            s.stage_bytes(self.inputs[0], input)?;
            s.d.sync(s.compute)?;
        }
        for layer in 0..40 {
            let w = self.bank + (layer * WEIGHTS) as u64;
            let router = DenseDeviceRows {
                x: self.inputs[layer % 2],
                ..self.router
            };
            let start = Instant::now();
            let next = self.inputs[1 - layer % 2];
            self.forward(t, w, router, next, mode)?;
            if mode == Mode::Parity {
                let reference = self.boundary(t, next)?;
                self.forward(t, w, router, next, Mode::Reduced)?;
                if reference != self.boundary(t, next)? {
                    return Err(format!("mixture or next input mismatch at layer {layer}"));
                }
            }
            times.forward_ms += ms(start);
            if let Some((rt, et, mt)) = &tables {
                tr.absorb_u64(layer as u64);
                let start = Instant::now();
                self.stage(rt, router, &mut tr, &mut times)?;
                self.stage(et, self.grouped, &mut tr, &mut times)?;
                if let Some(table) = mt {
                    let mixed = DenseDeviceRows {
                        y: self.mixed,
                        ..router
                    };
                    self.stage(table, mixed, &mut tr, &mut times)?;
                }
                times.stage_ms += ms(start);
                let start = Instant::now();
                self.check(router, w, t, Projection::Router, &mut tr, &mut times)?;
                self.check(
                    self.grouped,
                    w + ROUTER as u64,
                    9 * t,
                    if reduced {
                        Projection::SharedDown
                    } else {
                        Projection::Expert
                    },
                    &mut tr,
                    &mut times,
                )?;
                times.check_ms += ms(start);
            }
        }
        times.digest = tr.squeeze_digest(b"dense/root");
        Ok(times)
    }
}

impl IntegerMoe {
    /// Materialize actual GPU results for the linked, masked opening.
    /// The proof relation has auxiliary gate and ranking wires beyond
    /// the two fast, unlinked dense tables. Never reuse their local roots.
    pub fn capture(&mut self, input: &[i8], tokens: &[Token]) -> Result<qwen4::Session> {
        self.with_workspace(|| self.capture_inner(input, tokens))
    }

    fn capture_inner(&self, input: &[i8], tokens: &[Token]) -> Result<qwen4::Session> {
        let t = tokens.len();
        if !(1..=MAX_T).contains(&t) || input.len() != t * HIDDEN {
            return Err("incorrect Qwen capture shape".into());
        }
        let mut by_token: Vec<Vec<LayerTrace>> = (0..t).map(|_| Vec::with_capacity(40)).collect();
        {
            let mut s = self
                .engine
                .session
                .lock()
                .map_err(|_| "CUDA session poisoned")?;
            let _ctx = s.d.bind()?;
            s.stage_bytes(self.inputs[0], input)?;
            s.d.sync(s.compute)?;
        }
        for layer in 0..40 {
            let router = DenseDeviceRows {
                x: self.inputs[layer % 2],
                ..self.router
            };
            self.forward(
                t,
                self.bank + (layer * WEIGHTS) as u64,
                router,
                self.inputs[1 - layer % 2],
                Mode::Forward,
            )?;
            let mut s = self
                .engine
                .session
                .lock()
                .map_err(|_| "CUDA session poisoned")?;
            let _ctx = s.d.bind()?;
            s.begin()?;
            let read_bytes = |s: &mut Session, ptr: DevicePtr, n: usize| -> Result<Vec<i8>> {
                let mut bytes = Vec::with_capacity(n);
                for i in (0..n).step_by(4 * INPUT_WORDS) {
                    let words = s.read(ptr + i as u64, (n - i).min(4 * INPUT_WORDS) / 4)?;
                    // SAFETY: initialized little-endian words, no padding.
                    bytes.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(words.as_ptr().cast::<i8>(), 4 * words.len())
                    });
                }
                Ok(bytes)
            };
            let x = read_bytes(&mut s, router.x, t * HIDDEN)?;
            let inputs = read_bytes(&mut s, self.grouped.x, t * 9 * NX)?;
            let scores: Vec<_> = s
                .read(router.y, t * EXPERTS)?
                .iter()
                .map(|&v| v as i32)
                .collect();
            let order = s.read(self.order, t * 9)?.to_vec();
            let routes = Buckets::route(&scores).map_err(|e| e.to_string())?;
            let mut y = Vec::with_capacity(t * 9 * NY);
            for i in (0..t * 9 * NY).step_by(INPUT_WORDS) {
                y.extend(
                    s.read(
                        self.grouped.y + (4 * i) as u64,
                        (t * 9 * NY - i).min(INPUT_WORDS),
                    )?
                    .iter()
                    .map(|&v| v as i32),
                );
            }
            s.complete();
            for (i, trace) in by_token.iter_mut().enumerate() {
                let input = x[i * HIDDEN..][..HIDDEN].to_vec();
                let mut output = vec![0; HIDDEN];
                let mut experts = Vec::with_capacity(9);
                for rank in 0..9 {
                    let pos = order[i * 9 + rank] as usize;
                    let call = routes.calls().get(pos).ok_or("invalid GPU route")?;
                    if call.token as usize != i
                        || call.rank as usize != rank
                        || input != inputs[pos * NX..][..HIDDEN]
                    {
                        return Err("GPU routing mismatch".into());
                    }
                    let row = &y[pos * NY..][..NY];
                    let down = row[2 * INTER..].to_vec();
                    for (a, d) in output.iter_mut().zip(&down) {
                        *a += if rank == 8 { 4 * d } else { *d };
                    }
                    experts.push(ExpertTrace {
                        gate: row[..INTER].to_vec(),
                        up: row[INTER..2 * INTER].to_vec(),
                        hidden: inputs[pos * NX + HIDDEN..][..INTER].to_vec(),
                        down,
                    });
                }
                trace.push(LayerTrace {
                    input,
                    scores: scores[i * EXPERTS..][..EXPERTS].to_vec(),
                    winners: routes.winners()[i],
                    experts,
                    output,
                });
            }
        }
        let mut session = qwen4::Session::default();
        for (layers, &token) in by_token.into_iter().zip(tokens) {
            for (l, trace) in layers.into_iter().enumerate() {
                session.push_layer(l, trace).map_err(|e| e.to_string())?;
            }
            session.commit(token).map_err(|e| e.to_string())?;
        }
        Ok(session)
    }
}

struct Workspace<'a>(Option<&'a IntegerMoe>);

impl Workspace<'_> {
    fn finish(&mut self) -> Result<()> {
        let Some(m) = self.0.take() else {
            return Ok(());
        };
        let mut s = m.engine.session.lock().unwrap_or_else(|e| e.into_inner());
        let _ctx = s.d.bind()?;
        s.touch(spliff_core::PrivacyMode::ZkConstantTime);
        // Leave only the public, immutable weight bank resident.
        let buffers = [
            m.inputs[0],
            m.inputs[1],
            m.router.keys,
            m.router.y,
            m.grouped.keys,
            m.grouped.x,
            m.grouped.y,
            m.mixed,
            m.tasks,
            m.order,
            m.offsets,
            m.r,
            m.v,
            m.masks,
            m.partial,
        ];
        let stream = s.compute;
        let status = wipe_all(&mut Cleanup(&mut s.d, stream), &buffers);
        if status.is_err() {
            s.retire_session();
        }
        status.and(s.scrub())
    }
}

impl Drop for Workspace<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            eprintln!("CUDA MoE cleanup failed: {e}");
        }
    }
}

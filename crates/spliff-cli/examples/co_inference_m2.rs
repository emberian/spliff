//! Full-dimensional kernel benchmark with generated or pinned GGUF weights.
//! This measures the work before a private opening. It never labels a
//! local consistency check or a replay binding as a standalone receipt.
#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This benchmark requires macOS with Metal 4 and Accelerate");
}

#[cfg(target_os = "macos")]
fn main() -> spliff_apps::Result<()> {
    bench::run()
}

#[cfg(target_os = "macos")]
mod bench {
    use rayon::prelude::*;
    use spliff_apps::{
        co_inference::{dense::*, qwen4},
        unsloth_gguf::IntegerBank,
        Result,
    };
    use spliff_core::{PrivacyMode, SrelBundle, Transcript, E4};
    use spliff_cpu::{
        composite::CompositeEngine,
        freivalds::{input_major, WeightFold},
    };
    use spliff_metal::MetalAmxEngine;
    use spliff_prover::{stage1::FoldedLayout, FusedTableEngine, TableInputStream};
    use spliff_verify::{
        links::fold::{alpha, TAU},
        tensor_bin1::{eq_e4, TensorBin1},
    };
    use std::{
        fs::File,
        io::{Read, Seek, Write},
        sync::{
            atomic::{AtomicU64, Ordering},
            Mutex,
        },
        time::{Duration, Instant},
    };

    const T: usize = 4096;
    const A: usize = 2 * INTER;
    const IN: usize = HIDDEN + INTER;
    const OUT: usize = A + HIDDEN;
    const W: usize = HIDDEN * A;
    const D: usize = INTER * HIDDEN;
    const N: usize = T * (TOP + 1);
    const WEIGHTS: usize = HIDDEN * EXPERTS + (EXPERTS + 1) * (W + D);

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            a: f32,
            x: *const f32,
            ldx: i32,
            w: *const f32,
            ldw: i32,
            b: f32,
            y: *mut f32,
            ldy: i32,
        );
    }

    // Forward fixture only. Every partial sum has magnitude < 2^23, so
    // SGEMM with FP32 accumulators gives exact integer outputs here.
    fn multiply(x: &[i8], w: &[i8], k: usize, n: usize) -> Vec<i32> {
        let m = x.len() / k;
        assert!(k <= HIDDEN && m <= T && n <= HIDDEN && x.len() == m * k && w.len() == k * n);
        if m == 0 {
            return vec![];
        }
        let floats = |a: &[i8]| a.iter().map(|&v| f32::from(v)).collect::<Vec<_>>();
        let (x, w) = (floats(x), floats(w));
        let mut y = vec![0f32; m * n];
        // SAFETY: non-transposed row-major contiguous buffers of the exact
        // dimensions above, valid for this synchronous BLAS call.
        unsafe {
            cblas_sgemm(
                101,
                111,
                111,
                m as i32,
                n as i32,
                k as i32,
                1.,
                x.as_ptr(),
                k as i32,
                w.as_ptr(),
                n as i32,
                0.,
                y.as_mut_ptr(),
                n as i32,
            )
        };
        y.into_iter().map(|v| v as i32).collect()
    }

    fn random(len: usize, seed: u64, int4: bool) -> Vec<i8> {
        let mut v = vec![0i8; len];
        v.par_chunks_mut(65536).enumerate().for_each(|(i, chunk)| {
            let mut s = (seed << 32 | i as u64).wrapping_add(1);
            for bytes in chunk.chunks_exact_mut(8) {
                s = s.wrapping_add(0x9e3779b97f4a7c15);
                let mut z = (s ^ (s >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                let b = (z ^ (z >> 31)).to_le_bytes();
                // Center the INT4 fixture. A uniform two's-complement
                // nibble has mean -0.5 and quickly saturates the residual.
                bytes.copy_from_slice(&b.map(|v| {
                    if int4 {
                        (v & 7) as i8 * if v & 8 == 0 { 1 } else { -1 }
                    } else {
                        v as i8
                    }
                }));
            }
        });
        v
    }

    struct Timed<'a>(&'a Panels<'a>, AtomicU64);
    impl TableInputStream for Timed<'_> {
        fn total_rows(&self) -> u64 {
            self.0.total_rows()
        }
        fn dense_rows(&self) -> Option<spliff_prover::DenseRows<'_>> {
            self.0.dense_rows()
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            let t = Instant::now();
            self.0.fill_batch(start, n, p, h);
            self.1
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    fn challenge(tr: &mut Transcript, n: usize) -> Vec<E4> {
        let r: Vec<_> = (0..n.next_power_of_two().ilog2())
            .map(|_| tr.draw_e4(b"dense/r"))
            .collect();
        let mut eq = eq_e4(&r);
        eq.truncate(n);
        eq
    }

    fn ms(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1e3
    }

    // Exercise the actual 18-way resident fold when a single device owns
    // the whole table. Hotwire is checked separately by Buckets::links.
    // The resident B4 schedule currently takes one unlinked table.
    fn resident_table(
        engine: &CompositeEngine,
        stream: &Timed<'_>,
        tr: &mut Transcript,
    ) -> Result<usize> {
        let spec = stream.0.spec();
        let width = spec.num_wires as usize;
        let table = SrelBundle {
            name: spec.name.clone(),
            tables: vec![spec],
            hotwire: None,
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let n = stream.total_rows() as usize;
        let (l, shape) =
            spliff_verify::b4_folded::layout(&table, n, &[]).ok_or("resident shape")?;
        let fl = FoldedLayout::for_schedule(&table, &l, Some(&shape)).ok_or("resident layout")?;
        let err = |e| format!("resident Stage 1: {e:?}");
        let mut state = engine
            .resident_b4_fold(&table, &fl, &[stream], &[], PrivacyMode::ZkConstantTime)
            .map_err(err)?;
        let images = state.b4_images().map_err(err)?;
        let mut h = blake3::Hasher::new();
        // Explicit little-endian encoding for comparisons across runs.
        let mut scratch = [0u8; 4096];
        for chunk in images.chunks(1024) {
            for (v, dst) in chunk.iter().zip(scratch.chunks_exact_mut(4)) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            h.update(&scratch[..chunk.len() * 4]);
        }
        tr.absorb_bytes(b"dense/b4", h.finalize().as_bytes());
        let j = TensorBin1::new(tr, fl.log_j).ok_or("projection dimensions")?;
        let (projected, gram) = state.project(&j).map_err(err)?;
        let mut h = blake3::Hasher::new();
        for x in projected {
            h.update(&x.to_le_bytes());
        }
        for x in &gram {
            h.update(&x.to_le_bytes());
        }
        tr.absorb_bytes(b"dense/products", h.finalize().as_bytes());
        let a = alpha(tr, fl.k);
        let z = state.fold(&a).map_err(err)?;
        // No padding rows or virtual multiplication gates in these two
        // tables. Check ||W alpha||^2 = alpha^T Gram alpha for every lane.
        assert_eq!(n, fl.p_cnt[0] * fl.k);
        assert_eq!(z[0].len(), width * fl.p_cnt[0]);
        let squared = z[0]
            .par_chunks(16384)
            .map(|rows| {
                let mut sums = [0i64; TAU];
                for row in rows {
                    for (s, &v) in sums.iter_mut().zip(row) {
                        *s += i64::from(v).pow(2);
                    }
                }
                sums
            })
            .reduce(|| [0; TAU], |x, y| std::array::from_fn(|i| x[i] + y[i]));
        let ok = (0..TAU).into_par_iter().all(|lane| {
            let mut total = 0i64;
            for (i, row) in a.iter().enumerate() {
                let base = i * (i + 1) / 2;
                let lower: i64 = a[..i]
                    .iter()
                    .zip(&gram[base..])
                    .map(|(v, &g)| i64::from(v[lane]) * g as i64)
                    .sum();
                let x = i64::from(row[lane]);
                total += x * (2 * lower + x * gram[base + i] as i64);
            }
            total == squared[lane]
        });
        if !ok {
            return Err("resident Gram mismatch".into());
        }
        Ok(fl.p_cnt[0])
    }

    fn matrices(l: usize, bank: Option<&IntegerBank>) -> Result<Vec<i8>> {
        let count = WEIGHTS;
        let Some(bank) = bank else {
            return Ok(random(count, l as u64 + 1, true));
        };
        let mut model = vec![0; count];
        let (router, rest) = model.split_at_mut(HIDDEN * EXPERTS);
        let (up, down) = rest.split_at_mut((EXPERTS + 1) * W);
        input_major(bank.router(l)?, HIDDEN, router);
        up.par_chunks_exact_mut(W)
            .zip(down.par_chunks_exact_mut(D))
            .enumerate()
            .try_for_each(|(expert, (u, d))| -> Result<()> {
                let coeff = bank.expert(l, expert)?;
                let (gu, dw) = coeff.split_at(W);
                input_major(gu, HIDDEN, u);
                input_major(dw, INTER, d);
                Ok(())
            })?;
        Ok(model)
    }

    // The cache is private to this invocation. Stream in input-major order
    // so the VM can reclaim clean pages under pressure. At most the layer
    // being checked and one forward layer have live anonymous weights.
    fn cache(bank: &IntegerBank, layers: usize) -> Result<File> {
        let path = std::env::temp_dir().join(format!("dense-{}.bin", std::process::id()));
        let mut f = File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        for l in 0..layers {
            let w = matrices(l, Some(bank))?;
            // SAFETY: i8 and u8 have identical layout and valid bit patterns.
            f.write_all(unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), w.len()) })?;
        }
        f.sync_all()?;
        Ok(f)
    }

    struct Layer {
        l: usize,
        input: Vec<i8>,
        model: Vec<i8>,
        buckets: Buckets,
        scores: Vec<i32>,
        winners: Vec<u64>,
        keys: Vec<u64>,
        x: Vec<i8>,
        y: Vec<i32>,
        sum: Vec<i32>,
        weights_ms: f64,
        route_ms: f64,
        forward_ms: f64,
        reduced: bool,
    }

    fn forward(
        l: usize,
        input: Vec<i8>,
        bank: Option<&IntegerBank>,
        cache: Option<&mut File>,
        reduced: bool,
    ) -> Result<(Layer, Vec<i8>)> {
        let begin = Instant::now();
        let model = if let Some(f) = cache {
            let mut w = vec![0i8; WEIGHTS];
            // SAFETY: a unique mutable slice of bytes, every bit pattern valid.
            f.read_exact(unsafe {
                std::slice::from_raw_parts_mut(w.as_mut_ptr().cast(), WEIGHTS)
            })?;
            w
        } else {
            matrices(l, bank)?
        };
        let (router, rest) = model.split_at(HIDDEN * EXPERTS);
        let (up, down) = rest.split_at((EXPERTS + 1) * W);
        let scores = multiply(&input, router, HIDDEN, EXPERTS);
        let weights_ms = ms(begin);
        let start = Instant::now();
        let buckets = Buckets::route(&scores)?;
        let winners: Vec<_> = buckets
            .winners()
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect();
        let keys: Vec<_> = buckets.calls().iter().map(|c| c.key()).collect();
        assert_eq!(keys.len(), N);
        let route_ms = ms(start);
        let start = Instant::now();
        let mut x = vec![0; N * IN];
        let ny = if reduced { A } else { OUT };
        let mut y = vec![0; N * ny];
        let sum: Vec<_> = (0..T).map(|_| Mutex::new([0i32; HIDDEN])).collect();
        // Give each task precisely K_e output rows. There is no rounding
        // between experts, even when their boundaries cross a panel.
        let mut xs = x.as_mut_slice();
        let mut ys = y.as_mut_slice();
        let mut jobs = Vec::new();
        for e in 0..=EXPERTS {
            let range = buckets.range(e);
            let (a, tail) = xs.split_at_mut(range.len() * IN);
            xs = tail;
            let (b, tail) = ys.split_at_mut(range.len() * ny);
            ys = tail;
            if !range.is_empty() {
                jobs.push((e, range, a, b));
            }
        }
        jobs.into_par_iter().for_each(|(e, range, x, y)| {
            let mut src = Vec::with_capacity(range.len() * HIDDEN);
            for c in &buckets.calls()[range.clone()] {
                src.extend_from_slice(&input[c.token as usize * HIDDEN..][..HIDDEN]);
            }
            let gu = multiply(&src, &up[e * W..][..W], HIDDEN, A);
            let mut z = Vec::with_capacity(gu.len() / 2);
            for row in gu.chunks_exact(A) {
                z.extend((0..INTER).map(|j| {
                    if bank.is_some() {
                        return ((i64::from(row[j].max(0)) * i64::from(row[INTER + j])) >> 16)
                            as i8;
                    }
                    let a = (row[j] >> 8).clamp(0, 127);
                    let b = (row[INTER + j] >> 8).clamp(-128, 127);
                    ((a * b) >> 6).clamp(-128, 127) as i8
                }));
            }
            let out = multiply(&z, &down[e * D..][..D], INTER, HIDDEN);
            for (i, (a, b)) in x
                .chunks_exact_mut(IN)
                .zip(y.chunks_exact_mut(ny))
                .enumerate()
            {
                a[..HIDDEN].copy_from_slice(&src[i * HIDDEN..][..HIDDEN]);
                a[HIDDEN..].copy_from_slice(&z[i * INTER..][..INTER]);
                b[..A].copy_from_slice(&gu[i * A..][..A]);
                let row = &out[i * HIDDEN..][..HIDDEN];
                if !reduced {
                    b[A..].copy_from_slice(row);
                }
                let t = buckets.calls()[range.start + i].token as usize;
                let weight = if (bank.is_some() || reduced) && e == SHARED {
                    4
                } else {
                    1
                };
                let mut dst = sum[t].lock().unwrap();
                for (s, &v) in dst.iter_mut().zip(row) {
                    *s += weight * v;
                }
            }
        });
        let sum = sum
            .into_iter()
            .map(|s| s.into_inner().unwrap())
            .collect::<Vec<_>>()
            .into_flattened();
        let next = input
            .iter()
            .zip(&sum)
            .map(|(&v, &s)| (i32::from(v) + s / 512).clamp(-128, 127) as i8)
            .collect();
        let forward_ms = ms(start);
        Ok((
            Layer {
                l,
                input,
                model,
                buckets,
                scores,
                winners,
                keys,
                x,
                y,
                sum,
                weights_ms,
                route_ms,
                forward_ms,
                reduced,
            },
            next,
        ))
    }

    struct Bound {
        layer: Layer,
        tr: Transcript,
        cpu: usize,
        metal: usize,
        prepare_ms: f64,
        pack_ms: f64,
        stage_ms: f64,
    }

    fn stage(
        layer: Layer,
        engine: &CompositeEngine,
        direct: Option<&MetalAmxEngine>,
        resident: bool,
    ) -> Result<Bound> {
        let start = Instant::now();
        let Layer {
            l,
            input,
            buckets,
            scores,
            winners,
            keys,
            x,
            y,
            sum,
            reduced,
            ..
        } = &layer;
        let (l, reduced) = (*l, *reduced);
        let routes = if reduced {
            Panels::ranked(winners, input, scores)?
        } else {
            Panels::new(winners, input, scores)?
        };
        let calls = Panels::new(keys, x, y)?;
        let mixed = reduced
            .then(|| Panels::new(winners, &[], sum))
            .transpose()?;
        let streams: Vec<_> = [&routes, &calls]
            .into_iter()
            .chain(mixed.as_ref())
            .collect();
        let bundle = SrelBundle {
            name: "co-inference/dense/v1".into(),
            tables: streams.iter().map(|p| p.spec()).collect(),
            hotwire: Some(buckets.links(&routes, &calls)?),
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let mut tr = Transcript::new(
            &blake3::derive_key(
                "spliff/co-inference/dense-benchmark/v1",
                &(l as u64).to_le_bytes(),
            ),
            &bundle.vk_digest(),
        );
        let prepare_ms = ms(start);
        let start = Instant::now();
        let mut pack_ms = 0.;
        let (mut cpu, mut metal) = (0, 0);
        for (i, stream) in streams.into_iter().enumerate() {
            let timed = Timed(stream, AtomicU64::new(0));
            if resident {
                metal += resident_table(engine, &timed, &mut tr)?;
                pack_ms += timed.1.load(Ordering::Relaxed) as f64 / 1e6;
                continue;
            }
            let seed = tr.squeeze_digest(b"dense/table");
            let table = &bundle.tables[i];
            let state = if let Some(gpu) = direct {
                // With no CPU panel workers the native queue can overlap
                // ordered image reduction with its next submission.
                let state =
                    gpu.prove_table_fused(i as u16, table, &timed, &seed, PrivacyMode::default());
                metal += state.num_panels as usize;
                state
            } else {
                let state = engine.try_prove_table(
                    i as u16,
                    table,
                    &timed,
                    &seed,
                    PrivacyMode::default(),
                )?;
                for stat in engine.last_stats() {
                    if stat.device.contains("metal") {
                        metal += stat.panels;
                    } else {
                        cpu += stat.panels;
                    }
                }
                state
            };
            pack_ms += timed.1.load(Ordering::Relaxed) as f64 / 1e6;
            assert_eq!(state.active_rows, stream.total_rows());
            tr.absorb_bytes(b"dense/panels", &state.panel_commitments_digest);
        }
        let stage_ms = ms(start);
        Ok(Bound {
            layer,
            tr,
            cpu,
            metal,
            prepare_ms,
            pack_ms,
            stage_ms,
        })
    }

    fn check(bound: Bound, receipt: &mut [Vec<qwen4::LayerTrace>]) -> Result<()> {
        let Bound {
            layer,
            mut tr,
            cpu,
            metal,
            prepare_ms,
            pack_ms,
            stage_ms,
        } = bound;
        let Layer {
            l,
            input,
            model,
            buckets,
            scores,
            winners,
            keys,
            x,
            y,
            sum,
            weights_ms,
            route_ms,
            forward_ms,
            reduced,
        } = layer;
        let begin = Instant::now();
        let (router, rest) = model.split_at(HIDDEN * EXPERTS);
        let (up, down) = rest.split_at((EXPERTS + 1) * W);
        let start = Instant::now();
        let routes = Panels::new(&winners, &input, &scores)?;
        let calls = Panels::new(&keys, &x, &y)?;
        let mixed = reduced
            .then(|| Panels::new(&winners, &[], &sum))
            .transpose()?;
        let digest = tr.squeeze_digest(b"dense/root");
        let router_r = challenge(&mut tr, EXPERTS);
        let expert_r = if reduced {
            (0..OUT).map(|_| tr.draw_e4(b"dense/R")).collect()
        } else {
            challenge(&mut tr, OUT)
        };
        let router_v = WeightFold::new(&router_r).apply(router);
        let a = WeightFold::new(&expert_r[..A]).apply(up);
        let b = WeightFold::new(&expert_r[A..]).apply(down);
        let v_ms = ms(start);
        let start = Instant::now();
        if !routes.check_bucket(0..T, &alpha(&mut tr, T), &router_v, &router_r) {
            return Err("router fold mismatch".into());
        }
        let masks = alpha(&mut tr, N);
        let valid = (0..=EXPERTS).into_par_iter().all(|e| {
            let range = buckets.range(e);
            if range.is_empty() {
                return true;
            }
            if reduced {
                return calls.check_bucket(
                    range.clone(),
                    &masks[range],
                    &a[e * HIDDEN..][..HIDDEN],
                    &expert_r[..A],
                );
            }
            let v = [&a[e * HIDDEN..][..HIDDEN], &b[e * INTER..][..INTER]].concat();
            calls.check_bucket(range.clone(), &masks[range], &v, &expert_r)
        });
        if !valid {
            return Err("expert fold mismatch".into());
        }
        if let Some(mixed) = mixed {
            tr.absorb_bytes(b"dense/beta", b"token/v1");
            if !buckets.check_mixture(&calls, &mixed, &alpha(&mut tr, T), &b, &expert_r[A..]) {
                return Err("shared down mixture mismatch".into());
            }
        }
        let check_ms = ms(start);
        if !receipt.is_empty() {
            let mut ids = vec![[usize::MAX; TOP + 1]; receipt.len()];
            for (i, call) in buckets.calls().iter().enumerate() {
                if let Some(rows) = ids.get_mut(call.token as usize) {
                    rows[call.rank as usize] = i;
                }
            }
            for (t, layers) in receipt.iter_mut().enumerate() {
                let experts = ids[t]
                    .iter()
                    .map(|&i| {
                        let out = &y[i * OUT..][..OUT];
                        qwen4::ExpertTrace {
                            gate: out[..INTER].to_vec(),
                            up: out[INTER..A].to_vec(),
                            hidden: x[i * IN + HIDDEN..][..INTER].to_vec(),
                            down: out[A..].to_vec(),
                        }
                    })
                    .collect();
                layers.push(qwen4::LayerTrace {
                    input: input[t * HIDDEN..][..HIDDEN].to_vec(),
                    scores: scores[t * EXPERTS..][..EXPERTS].to_vec(),
                    winners: buckets.winners()[t],
                    experts,
                    output: sum[t * HIDDEN..][..HIDDEN].to_vec(),
                });
            }
        }
        let counts: Vec<_> = (0..EXPERTS).map(|e| buckets.range(e).len()).collect();
        let min = counts.iter().min().unwrap();
        let max = counts.iter().max().unwrap();
        let total_ms = weights_ms + route_ms + forward_ms + prepare_ms + stage_ms + ms(begin);
        println!("{l},{min},{max},{cpu},{metal},{weights_ms:.3},{forward_ms:.3},{route_ms:.3},{prepare_ms:.3},{pack_ms:.3},{stage_ms:.3},{v_ms:.3},{check_ms:.3},{total_ms:.3},{}",blake3::Hash::from(digest));
        Ok(())
    }

    // Replay the original, ordered reduction of materialized down rows
    // once outside the clock. Include the pre-saturation integers so
    // clipping cannot hide a disagreement.
    fn parity(
        bank: &IntegerBank,
        file: &mut File,
        layers: usize,
        mut input: Vec<i8>,
    ) -> Result<()> {
        file.rewind()?;
        for l in 0..layers {
            let (layer, next) = forward(l, input, Some(bank), Some(file), false)?;
            let mut reference = vec![0i32; T * HIDDEN];
            for (c, row) in layer.buckets.calls().iter().zip(layer.y.chunks_exact(OUT)) {
                let dst = &mut reference[c.token as usize * HIDDEN..][..HIDDEN];
                for (s, &y) in dst.iter_mut().zip(&row[A..]) {
                    *s += if c.rank as usize == TOP { 4 * y } else { y };
                }
            }
            if reference != layer.sum {
                return Err(format!("mixed output mismatch at layer {l}").into());
            }
            input = next;
        }
        eprintln!("All {layers} mixtures match the ordered full-width reduction");
        Ok(())
    }

    pub fn run() -> Result<()> {
        let mut args = std::env::args().skip(1);
        let layers = args.next().map_or(Ok(40), |s| s.parse::<usize>())?;
        let cpu = args.next().map_or(Ok(12), |s| s.parse::<usize>())?;
        let mode = args.next().unwrap_or_else(|| "panels".into());
        let resident = matches!(mode.as_str(), "resident" | "y-elim-resident");
        let reduced = matches!(mode.as_str(), "y-elim" | "y-elim-resident");
        let directory = args.next();
        let seal_tokens = args.next().map_or(Ok(0), |s| s.parse::<usize>())?;
        if !(1..=40).contains(&layers)
            || cpu > 12
            || seal_tokens > T
            || (seal_tokens > 0 && layers != 40)
            || args.next().is_some()
            || (resident && cpu != 0)
            || (reduced && seal_tokens != 0)
            || (!resident && !reduced && mode != "panels")
        {
            return Err("expected [1..40 layers] [0..12 CPU workers] [panels|resident|y-elim|y-elim-resident] [GGUF_DIRECTORY [receipt prefix 0..4096]]. Resident mode requires 0 CPU panel workers. Receipts require the full layout and all 40 layers.".into());
        }
        if let Err(reason) = qwen4::check_receipt_layout(T) {
            eprintln!("standalone_tokens={T} preflight={reason}");
        }
        if seal_tokens > 0 {
            qwen4::check_receipt_layout(seal_tokens)?;
            if directory.is_none() {
                return Err("standalone receipt requires the pinned GGUF directory".into());
            }
        }
        let bank = directory
            .map(|p| IntegerBank::open(std::path::Path::new(&p)))
            .transpose()?;
        let mut prefix = vec![Vec::with_capacity(layers); seal_tokens];
        let mut engine = CompositeEngine::new(cpu);
        let gpu = MetalAmxEngine::try_new()?;
        let direct = if reduced && !resident && cpu == 0 {
            Some(gpu)
        } else {
            engine.add(gpu, Duration::from_millis(2));
            None
        };
        let x = random(T * HIDDEN, 0, false);
        let source = if bank.is_some() {
            "Pinned UD-Q4_K_M integer weights"
        } else {
            "Generated INT4"
        };
        eprintln!("{source}, T={T}, layers={layers}, Rayon={}, CPU workers={cpu}, Metal 4, {mode}. CSV measures Stage-1 and local folds only. Separate receipt prefix={seal_tokens}.",rayon::current_num_threads());
        let clock = if reduced { "work_ms" } else { "wall_ms" };
        println!("layer,min_k,max_k,cpu_panels,metal_panels,weights_router_ms,forward_ms,route_ms,prepare_ms,pack_worker_ms,stage_incl_pack_ms,rw_ms,collapse_ms,{clock},stage_digest");
        if reduced {
            let setup = Instant::now();
            let mut file = bank.as_ref().map(|b| cache(b, layers)).transpose()?;
            eprintln!("cache_setup_ms={:.3}", ms(setup));
            if let (Some(bank), Some(file)) = (&bank, &mut file) {
                parity(bank, file, layers, x.clone())?;
            }
            // Isolate lengthy BLAS jobs from the parallel commitment
            // preparation for the preceding layer.
            let forward_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(rayon::current_num_threads().min(6))
                .build()?;
            let trials = std::env::var("SPLIFF_M2_TRIALS").map_or(Ok(1), |s| s.parse::<usize>())?;
            if trials == 0 {
                return Err("expected a positive trial count".into());
            }
            for trial in 0..trials {
                if let Some(f) = file.as_mut() {
                    f.rewind()?;
                }
                let begin = Instant::now();
                // Each layer owns its transcript. While Metal binds layer L,
                // check L-1 and release its weights before computing L+1.
                // There are never more than two live layers.
                std::thread::scope(|scope| -> Result<()> {
                    let mut input = x.clone();
                    let mut pending: Option<std::thread::ScopedJoinHandle<'_, Result<Bound>>> =
                        None;
                    let queue = &engine;
                    let gpu = direct.as_ref();
                    for l in 0..layers {
                        let (layer, next) = forward_pool
                            .install(|| forward(l, input, bank.as_ref(), file.as_mut(), true))?;
                        input = next;
                        let previous = pending
                            .take()
                            .map(|h| h.join().map_err(|_| "Metal worker panicked"))
                            .transpose()?;
                        pending = Some(scope.spawn(move || stage(layer, queue, gpu, resident)));
                        if let Some(result) = previous {
                            check(result?, &mut [])?;
                        }
                    }
                    let last = pending
                        .ok_or("missing layer")?
                        .join()
                        .map_err(|_| "Metal worker panicked")??;
                    check(last, &mut [])?;
                    let output = input;
                    let elapsed = ms(begin);
                    // SAFETY: i8 and u8 have the same layout and alignment.
                    let bytes =
                        unsafe { std::slice::from_raw_parts(output.as_ptr().cast(), output.len()) };
                    eprintln!(
                        "trial={trial} wall_ms={elapsed:.3} output={}",
                        blake3::hash(bytes)
                    );
                    Ok(())
                })?;
            }
        } else {
            let begin = Instant::now();
            let mut input = x;
            for l in 0..layers {
                let (layer, next) = forward(l, input, bank.as_ref(), None, false)?;
                check(stage(layer, &engine, None, resident)?, &mut prefix)?;
                input = next;
            }
            eprintln!("wall_ms={:.3}", ms(begin));
        }
        if seal_tokens > 0 {
            let bank = bank.as_ref().ok_or("missing integer bank")?;
            let profile = spliff_core::TerminalProfile::CompactZk;
            let mut session = qwen4::Session::default();
            let start = Instant::now();
            for (t, layers) in prefix.into_iter().enumerate() {
                for (l, trace) in layers.into_iter().enumerate() {
                    session.push_layer(l, trace)?;
                }
                session.commit(qwen4::Token {
                    sequence: 0,
                    position: t as u64,
                    id: t as u32,
                })?;
            }
            let push = ms(start);
            let start = Instant::now();
            let receipt = session.seal_with_engine(bank, profile, Some(&engine))?;
            let seal = ms(start);
            drop(session);
            let proof = &receipt.receipt_bytes;
            let start = Instant::now();
            let accepted = qwen4::verify(bank, &receipt.statement, proof, profile);
            let verify = ms(start);
            let header = spliff_verify::VerifierKey::from_srel(SrelBundle {
                name: "header".into(),
                tables: vec![],
                hotwire: None,
                shout_roms: vec![],
                twist_memories: vec![],
            });
            let masked = header.masks_transcript(proof);
            if !accepted || !masked {
                return Err("invalid Qwen receipt".into());
            }
            eprintln!("standalone_tokens={seal_tokens} push_ms={push:.3} seal_incl_self_verify_ms={seal:.3} verify_ms={verify:.3} accepted={accepted} masks_transcript={masked} proof_bytes={} public_bytes={}",proof.len(),receipt.statement.len());
        }
        Ok(())
    }
}

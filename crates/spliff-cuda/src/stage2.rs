//! Structural B4 sumchecks on the proof-local radix-four allocation.
//! No host transcript is advanced until all scratch has been reserved.
use super::*;

const PAIR: usize = 2 * BYTES;

// Rows in separate groups never pair until their low axes are exhausted.
// Alternate buffers so even the last odd row can be read without a race.
fn rounds(
    gpu: &mut Session,
    mut buffers: [DevicePtr; 2],
    groups: usize,
    mut width: usize,
    bind: &mut W0Bind<'_>,
) -> Result<[DevicePtr; 2]> {
    let grid = gpu.d.function(c"w0_grid")?;
    let reduce = gpu.d.function(c"range_reduce")?;
    let fold = gpu.d.function(c"w0_bind")?;
    gpu.start_interval("w0_rounds")?;
    while width > 1 {
        let n = (groups * width.div_ceil(2)) as u32;
        let blocks = n.div_ceil(128).min(4096);
        launch!(gpu,@grid,[blocks,1,1],128,buffers[0],width as u32,n,gpu.tile);
        launch!(gpu,@reduce,[1,2,1],128,gpu.tile,blocks,gpu.ring);
        gpu.end_interval()?;
        let words = gpu.read(gpu.ring, 16)?;
        let x = bind([element(words), element(&words[8..])]).ok_or("W0 sumcheck rejected")?;
        gpu.start_interval("w0_rounds")?;
        launch!(gpu,@fold,[n.div_ceil(128),1,1],128,buffers[0],width as u32,n,x,buffers[1]);
        width = width.div_ceil(2);
        buffers.swap(0, 1);
    }
    gpu.end_interval()?;
    Ok(buffers)
}

fn finish(gpu: &mut Session, ptr: DevicePtr) -> Result<[E4; 2]> {
    let words = gpu.read(ptr, 16)?;
    let out = [element(words), element(&words[8..])];
    gpu.complete();
    Ok(out)
}

fn z_address(d: &Digits<'_>, z: W0Z, rings: usize) -> Proof<DevicePtr> {
    if !d.narrow
        || rings > d.rings / 8
        || z.start > rings
        || !z.panel.is_power_of_two()
        || !z.plane.is_power_of_two()
        || z.panel > z.plane
        || z.plane > (rings - z.start) / TAU
    {
        return Err(ProveError::Unsupported);
    }
    Ok(d.storage.ptr + (512 * z.start) as u64)
}

// Compile the public forms once per table. Wider coefficients and
// partial panels stay on the host. No witness-dependent dispatch.
fn cone(input: &W0Gram<'_>) -> Option<Vec<u32>> {
    let wires = input.spec.num_wires;
    let mut offsets = vec![0];
    let mut terms = Vec::new();
    let mut append = |form: &mut dyn Iterator<Item = (u32, i64)>| {
        for (i, c) in form {
            if c == 0 {
                continue;
            }
            let magnitude = c.unsigned_abs();
            if i >= wires || i >= 1 << 28 || !magnitude.is_power_of_two() || magnitude > 128 {
                return None;
            }
            terms.push((i << 4) | (magnitude.ilog2() << 1) | u32::from(c < 0));
        }
        offsets.push(u32::try_from(terms.len()).ok()?);
        Some(())
    };
    for g in input.spec.constraints.iter().filter(|g| !g.is_linear()) {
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
    if offsets.len() != input.rows - wires as usize + 1 {
        return None;
    }
    offsets.extend(terms);
    Some(offsets)
}

pub(super) fn gram(d: &Digits<'_>, input: &W0Gram<'_>, bind: &mut W0Bind<'_>) -> Proof<[E4; 2]> {
    let z = z_address(d, input.z, d.rings / 8)?;
    let wires = input.spec.num_wires as usize;
    if wires < 2
        || wires > input.z.panel * 64
        || input.rows < wires
        || !(1..=64).contains(&input.panels)
        || input.panels > input.z.plane / input.z.panel
        || input.rows > (1 << 25) / input.panels
    {
        return Err(ProveError::Unsupported);
    }
    let forms = cone(input).ok_or(ProveError::Unsupported)?;
    let bytes = input.panels * input.rows * PAIR;
    let half = input.panels * input.rows.div_ceil(2) * PAIR;
    let params = 2 * TAU * BYTES + forms.len() * 4;
    let scratch = Allocation::new(d.storage.engine, bytes + half + params)?;
    let rows = scratch.ptr;
    let temp = rows + bytes as u64;
    let weights = temp + half as u64;
    let offsets = weights + (2 * TAU * BYTES) as u64;
    scratch.phase("gram", |gpu| {
        let physical = gpu.d.function(c"gram_wires")?;
        let virtuals = gpu.d.function(c"gram_forms")?;
        gpu.begin()?;
        gpu.stage_parts(
            weights,
            [
                Session::as_words(limbs(input.lambda)),
                Session::as_words(limbs(input.mu)),
                forms.as_slice(),
            ],
        )?;
        gpu.times.upload_bytes += params as u64;
        let panels = input.panels as u32;
        let n = input.rows as u32;
        let w = wires as u32;
        gpu.start_interval("gram_rows")?;
        launch!(gpu,@physical,[w.div_ceil(128),panels,1],128,z,(input.z.panel*64) as u32,
            (input.z.plane*64) as u32,w,n,weights,input.diag,rows);
        if n > w {
            launch!(gpu,@virtuals,[(n-w).div_ceil(128),panels,1],128,rows,w,n,offsets,input.diag);
        }
        gpu.end_interval()?;
        let pair = rounds(gpu, [rows, temp], input.panels, input.rows, bind)?;
        let pair = rounds(gpu, pair, 1, input.panels, bind)?;
        finish(gpu, pair[0])
    })
}

pub(super) fn adjoint(
    d: &Digits<'_>,
    shifted: &[[E4; 256]],
    u: &[E4; 64],
) -> Proof<Vec<[E4; 256]>> {
    let n = shifted.len();
    if !d.narrow || !(1..=4096).contains(&n) {
        return Err(ProveError::Unsupported);
    }
    let bytes = std::mem::size_of_val(shifted);
    let scratch = Allocation::new(d.storage.engine, 2 * bytes + 64 * BYTES)?;
    let weights = scratch.ptr + bytes as u64;
    let dst = weights + (64 * BYTES) as u64;
    scratch.phase("adjoint", |gpu| {
        let kernel = gpu.d.function(c"b4_adjoint")?;
        gpu.begin()?;
        gpu.stage_u64s(scratch.ptr, [limbs(shifted.as_flattened()), limbs(u)])?;
        gpu.start_interval("b4_adjoint")?;
        launch!(gpu,@kernel,[n as u32,1,1],256,scratch.ptr,weights,dst);
        gpu.end_interval()?;
        let mut out = Vec::with_capacity(n);
        for i in (0..n).step_by(1024) {
            let count = (n - i).min(1024);
            let words = gpu.read(dst + (i * 256 * BYTES) as u64, count * 256 * 8)?;
            out.extend(
                words
                    .chunks_exact(256 * 8)
                    .map(|r| std::array::from_fn(|k| element(&r[k * 8..]))),
            );
        }
        gpu.complete();
        Ok(out)
    })
}

#[repr(C)]
struct Projection {
    s1: DevicePtr,
    s2: DevicePtr,
    b3: DevicePtr,
    eta: DevicePtr,
    beta: DevicePtr,
    n1: u32,
    n2: u32,
    n3: u32,
    reserved: u32,
}

struct Matrix {
    base: usize,
    batch: u32,
    first: usize,
    cols: u32,
    block: usize,
    count: u32,
}

pub(super) fn linear(
    d: &Digits<'_>,
    input: &W0Linear<'_>,
    bind: &mut W0Bind<'_>,
) -> Proof<[E4; 2]> {
    let z = z_address(d, input.z, input.rings)?;
    let plane = input.z.plane;
    let j = input.j;
    if j.l3 < 6
        || [j.l1, j.l2, j.l3].iter().any(|&l| l > 24)
        || j.l1 + j.l2 + j.l3 != plane.ilog2() as usize + 6
        || j.s1.len() != BIN1_R << j.l1
        || j.s2.len() != BIN1_R << j.l2
        || j.b3.len() != BIN1_R << j.l3
    {
        return Err(ProveError::Unsupported);
    }
    let mut blocks = Vec::new();
    let mut matrices = Vec::new();
    let mut bases = Vec::new();
    let mut columns = 0;
    let mut distinct = 0;
    for m in &input.matrices {
        let cols = m.base.len();
        if cols == 0 || cols > input.rings {
            return Err(ProveError::Unsupported);
        }
        // Split long dots on the grid's second axis. Every batch has the
        // same left basis after binding, so scatter needs just its first copy.
        // Check for disjoint destinations within each scatter launch.
        let batch = (cols / 2).clamp(16, 1024);
        for chunk in m.blocks.chunks(32768) {
            let size = cols * chunk.len().div_ceil(batch);
            if columns + size > 1 << 18
                || blocks.len() + chunk.len() > 1 << 21
                || cols * chunk.len() > input.rings
            {
                return Err(ProveError::Unsupported);
            }
            matrices.push(Matrix {
                base: distinct,
                batch: batch as u32,
                first: columns,
                cols: cols as u32,
                block: blocks.len(),
                count: chunk.len() as u32,
            });
            bases.push(Session::as_words(limbs(m.base.as_flattened())));
            distinct += cols;
            columns += size;
            let mut end = 0;
            for &(i, w) in chunk {
                if i < end || i > input.rings - cols {
                    return Err(ProveError::Unsupported);
                }
                end = i + cols;
                blocks.push([i as u64, w.0[0], w.0[1], w.0[2], w.0[3]]);
            }
        }
    }
    let count = columns + (BIN1_R << (j.l3 - 6));
    if count > (1 << 18) {
        return Err(ProveError::Unsupported);
    }
    let basis_bytes = distinct * 64 * BYTES;
    let block_bytes = blocks.len() * 40;
    let signs = j.s1.len() + j.s2.len() + j.b3.len();
    let params = basis_bytes + block_bytes + (BIN1_R + TAU) * BYTES + signs;
    // After six folds all the left terms are in buffer A. Buffer B
    // then holds the ring pairs. Recycle A for the first ring bind.
    let a_bytes = PAIR * (count * 64).max(input.rings.div_ceil(2));
    let b_bytes = PAIR * (count * 32).max(input.rings).max(plane * 32);
    let scratch = Allocation::new(d.storage.engine, a_bytes + b_bytes + params)?;
    let a = scratch.ptr;
    let b = a + a_bytes as u64;
    let data = b + b_bytes as u64;
    let weights = data + basis_bytes as u64;
    let eta = weights + block_bytes as u64;
    let beta = eta + (BIN1_R * BYTES) as u64;
    let s1 = beta + (TAU * BYTES) as u64;
    let s2 = s1 + j.s1.len() as u64;
    let b3 = s2 + j.s2.len() as u64;
    let projection = Projection {
        s1,
        s2,
        b3,
        eta,
        beta,
        n1: 1 << j.l1,
        n2: 1 << j.l2,
        n3: 1 << j.l3,
        reserved: 0,
    };
    let mut signs_host = Vec::with_capacity(signs);
    signs_host.extend_from_slice(&j.s1);
    signs_host.extend_from_slice(&j.s2);
    signs_host.extend_from_slice(&j.b3);
    bases.extend([
        Session::as_words(blocks.as_flattened()),
        Session::as_words(limbs(input.eta)),
        Session::as_words(limbs(input.beta)),
    ]);
    scratch.phase("linear", |gpu| {
        let matrix = gpu.d.function(c"w0_matrix")?;
        let scatter = gpu.d.function(c"w0_scatter")?;
        let z_dot = gpu.d.function(c"w0_z")?;
        let projection_terms = gpu.d.function(c"w0_projection")?;
        let complete = gpu.d.function(c"w0_complete")?;
        let contract = gpu.d.function(c"w0_contract")?;
        gpu.begin()?;
        gpu.stage_bulk(data,&bases)?;
        gpu.times.upload_bytes += (params-signs) as u64;
        gpu.stage_bytes(s1,&signs_host)?;
        gpu.start_interval("weighted_matrix")?;
        for m in &matrices {
            launch!(gpu,@matrix,[(m.cols*64).div_ceil(128),m.count.div_ceil(m.batch),1],128,d.storage.ptr,
                data+(m.base*64*BYTES) as u64,m.cols,weights+(m.block*40) as u64,m.count,m.batch,
                a+(m.first*64*PAIR) as u64);
        }
        gpu.end_interval()?;
        gpu.start_interval("projection")?;
        launch!(gpu,@z_dot,[(plane as u32*64).div_ceil(128),1,1],128,z,plane as u32*64,beta,b);
        launch!(gpu,@projection_terms,[((count-columns)*64/128) as u32,1,1],128,
            projection,b,a+(columns*64*PAIR) as u64);
        gpu.end_interval()?;
        let mut point = Vec::with_capacity(6);
        rounds(gpu,[a,b],count,64,&mut |message| {
            let x = bind(message)?;
            point.push(x);
            Some(x)
        })?;
        let eq = spliff_verify::tensor_bin1::eq_e4(&point);
        gpu.stage_u64s(gpu.program,[limbs(&eq)])?;
        let n = input.rings as u32;
        gpu.start_interval("ring_weights")?;
        launch!(gpu,@contract,[n.div_ceil(4),1,1],128,d.storage.ptr,n,gpu.program,b);
        for m in &matrices {
            launch!(gpu,@scatter,[(m.cols*m.count).div_ceil(128),1,1],128,b,
                a+(m.first*PAIR) as u64,m.cols,weights+(m.block*40) as u64,m.count);
        }
        launch!(gpu,@complete,[(plane as u32).div_ceil(4),1,1],128,projection,
            a+(columns*PAIR) as u64,b+(input.z.start*PAIR) as u64,plane as u32);
        gpu.end_interval()?;
        let pair = rounds(gpu,[b,a],1,input.rings,bind)?;
        finish(gpu,pair[0])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::{field::signed60, srel::SparseRow, Transcript};
    use spliff_prover::{
        stage1::{DigitSource, W0Matrix},
        FusedTableEngine,
    };

    // Use a dense polynomial as the oracle, including explicit padding.
    // A different round order changes messages even if the claim agrees.
    fn check(mut pairs: Vec<[E4; 2]>, run: impl FnOnce(&mut W0Bind<'_>) -> Proof<[E4; 2]>) {
        let mut tr = Transcript::cascade();
        pairs.resize(pairs.len().next_power_of_two(), [E4::ZERO; 2]);
        let result = run(&mut |actual| {
            assert!(pairs.len() >= 2);
            let grid = [0, 2].map(|t| {
                pairs.chunks_exact(2).fold(E4::ZERO, |sum, p| {
                    let [a, b] = [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).scale(t)));
                    sum.add(a.mul(b))
                })
            });
            assert_eq!(actual, grid);
            let x = tr.draw_e4(b"test");
            pairs = pairs
                .chunks_exact(2)
                .map(|p| [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).mul(x))))
                .collect();
            Some(x)
        })
        .unwrap();
        assert_eq!(pairs, [result]);
    }

    #[cfg(feature = "spliff-apps")]
    #[test]
    #[ignore = "requires CUDA and compiled PTX"]
    fn retained_w0_matches_checked_upload() {
        use spliff_apps::hashes::{batch, Hash};
        use spliff_verify::{
            b4_folded,
            pcs::layers::{Layer, Shape},
        };
        let engine = CudaAmpereEngine::try_new().unwrap();
        let w = batch(Hash::Sha256, 1024, false).unwrap();
        let (l, b4) = b4_folded::layout(&w.srel, 1024, &w.statement).unwrap();
        let fl = FoldedLayout::for_schedule(&w.srel, &l, Some(&b4)).unwrap();
        let shape = Shape::new(fl.w0_total, true).unwrap();
        let width = Layer::new(shape).unwrap().r_blk;
        let c = fl.w0_c_levels[0].0.offset;
        let z = fl.w0_z_levels[0].0.offset;
        let yg = fl.w0_ygz_levels[0].0.offset;
        let row = |i: usize| std::array::from_fn(|k| ((i * 37 + k * 79) % 32768) as i32 - 16384);
        let read = |i: usize| {
            let live = fl
                .w0_c_levels
                .iter()
                .chain(&fl.w0_ygz_levels)
                .chain(&fl.w0_z_levels)
                .any(|(seg, n, _, _)| i.wrapping_sub(seg.offset) < *n)
                || [fl.w0_c_ulo, fl.w0_ygz_ulo, fl.w0_z_ulo]
                    .iter()
                    .any(|s| i.wrapping_sub(s.offset) < s.len)
                || i >= fl.w0_total;
            if live {
                row(i)
            } else {
                [0; 64]
            }
        };
        let source = DigitSource {
            rings: shape.size / 8,
            narrow: true,
            read: &read,
        };
        let inputs = source
            .gather(&[(c, fl.c_total), (z, fl.z_total), (yg, fl.ygz_total)])
            .unwrap();
        let memory = Allocation::new(&engine, inputs.len() * 128).unwrap();
        let upload = |values: &[i16]| {
            memory
                .phase("test", |gpu| {
                    gpu.begin()?;
                    gpu.stage_digits(memory.ptr, values)?;
                    gpu.d.sync(gpu.compute)?;
                    gpu.complete();
                    Ok(())
                })
                .unwrap()
        };
        upload(inputs.as_flattened());
        let check = |i: usize| {
            assert!(i.wrapping_sub(c) >= fl.c_total && i.wrapping_sub(z) >= fl.z_total);
            assert!(i.wrapping_sub(yg) >= fl.ygz_total);
            read(i)
        };
        let from_cache = || {
            cached(
                &engine,
                DigitSource {
                    read: &check,
                    ..source
                },
                width,
                &fl,
                memory.ptr,
                memory.ptr + (fl.c_total * 128) as u64,
                Some(memory.ptr + ((fl.c_total + fl.z_total) * 128) as u64),
            )
        };
        let reference = engine
            .resident_digits(source, width, PrivacyMode::ZkStructuralZeroSkip)
            .unwrap();
        let mut expected = vec![0; shape.size * 64];
        reference.download(&mut expected).unwrap();
        let mut actual = vec![0; expected.len()];
        from_cache().unwrap().download(&mut actual).unwrap();
        assert!(actual == expected);
        upload(&[16384, 0]);
        assert!(matches!(from_cache(), Err(ProveError::InvalidRow)));
    }

    #[test]
    #[ignore = "requires CUDA and compiled PTX"]
    fn resident_rounds_match_dense() {
        let engine = CudaAmpereEngine::try_new().unwrap();
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        let rings = 79;
        let read = |i: usize| {
            std::array::from_fn(|k| match k {
                0 => -16384,
                1 => 16383,
                2 => 0,
                _ => ((i * 1391 + k * 1237) % 32768) as i32 - 16384,
            })
        };
        let d = engine
            .resident_digits(
                DigitSource {
                    rings,
                    narrow: true,
                    read: &read,
                },
                2048,
                mode,
            )
            .unwrap();
        let z = W0Z {
            start: 3,
            panel: 1,
            plane: 4,
        };
        let spec = spliff_core::TableSpec {
            name: "test".into(),
            num_wires: 4,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![],
            forward_schedule: vec![],
            constraints: vec![
                SparseRow::affine_bit(vec![(1, 1), (3, -8)]),
                SparseRow::product(vec![(0, 1)], 1, 2),
            ],
        };
        let mut tr = Transcript::cascade();
        let mut f = || tr.draw_e4(b"test");
        let lambda = std::array::from_fn(|_| f());
        let mu = std::array::from_fn(|_| f());
        let diag = f();
        let gram = W0Gram {
            z,
            panels: 3,
            rows: 7,
            spec: &spec,
            lambda: &lambda,
            mu: &mu,
            diag,
        };
        let mut pairs = Vec::new();
        for p in 0..3 {
            for v in 0..7 {
                let mut pair = [E4::ZERO, E4::ZERO.sub(diag)];
                for j in 0..TAU {
                    let r = read(z.start + j * z.plane + p);
                    let x = match v {
                        4 => r[1] - 8 * r[3],
                        5 => r[0],
                        6 => r[1] + r[2] - 2 * r[0],
                        _ => r[v],
                    };
                    for (y, w) in pair.iter_mut().zip([lambda[j], mu[j]]) {
                        *y = y.add(w.scale(signed60(x as i128)));
                    }
                }
                pairs.push(pair);
            }
            pairs.push([E4::ZERO; 2]);
        }
        check(pairs, |bind| d.gram(&gram, bind));

        let signs = |n| (0..n).map(|i| ((i * 37 + i / 3) % 3) as i8 - 1).collect();
        let j = TensorBin1 {
            l1: 1,
            l2: 1,
            l3: 6,
            s1: signs(2 * BIN1_R),
            s2: signs(2 * BIN1_R),
            b3: signs(64 * BIN1_R),
        };
        let eta = std::array::from_fn(|_| f());
        let base = std::array::from_fn::<_, 3, _>(|_| std::array::from_fn(|_| f()));
        let matrices = vec![
            W0Matrix {
                base: &base,
                blocks: vec![(0, f()), (5, f()), (76, f())],
            },
            W0Matrix {
                base: &base[..1],
                blocks: (5..40).map(|i| (i, f())).collect(),
            },
        ];
        let input = W0Linear {
            rings,
            matrices,
            z,
            j: &j,
            eta: &eta,
            beta: &lambda,
        };
        let mut pairs = vec![[E4::ZERO; 2]; rings * 64];
        for (i, pair) in pairs.iter_mut().enumerate() {
            pair[1] = E4::from_scalar(signed60(read(i / 64)[i % 64] as i128));
        }
        for m in &input.matrices {
            for &(i, w) in &m.blocks {
                for (p, &b) in pairs[i * 64..].iter_mut().zip(m.base.as_flattened()) {
                    p[0] = p[0].add(b.mul(w));
                }
            }
        }
        for r in 0..4 {
            for c in 0..64 {
                let mut sum = E4::ZERO;
                for (k, e) in eta.iter().enumerate() {
                    let sign = j.s1[2 * k + r / 2] * j.s2[2 * k + r % 2] * j.b3[64 * k + c];
                    sum = sum.add(e.scale(signed60(sign as i128)));
                }
                for (t, &w) in lambda.iter().enumerate() {
                    let p = &mut pairs[(z.start + 4 * t + r) * 64 + c];
                    p[0] = p[0].add(sum.mul(w));
                }
            }
        }
        check(pairs, |bind| d.linear(&input, bind));
        let v = std::array::from_fn(|_| f());
        let out = d.b4_adjoint(&[v], &base[0]).unwrap();
        for i in 0..256 {
            let mut sum = E4::ZERO;
            for k in 0..64 {
                let s = (i + k) / 64;
                let term = v[(s % 4) * 64 + k].mul(base[0][(i + k) % 64]);
                sum = if s == 4 { sum.sub(term) } else { sum.add(term) };
            }
            assert_eq!(out[0][i], sum);
        }
    }
}

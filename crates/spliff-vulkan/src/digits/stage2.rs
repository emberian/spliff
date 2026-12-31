//! Quadratic sumchecks over the narrow B4 encoding. All scratch is
//! reserved before the first transcript callback. Pair offsets count
//! [E4; 2] rows, while transfer ranges are in u32 words.
use super::*;
use crate::device::Gpu;
use spliff_prover::{
    stage1::{W0Bind, W0Gram, W0Linear, BIN1_R},
    ProveError::Sumcheck,
};
use spliff_verify::links::fold::TAU;

const _: () = assert!(TAU == 18 && BIN1_R == 768);
const PAIR: usize = 16;
const OUT: u32 = 98304 * 8; // radix4.glsl
const PARAMS: u32 = 100000 * 8;

// Bind a single shard directly whenever possible. A matrix can straddle
// arbitrary shard boundaries. In that case compact just the needed interval
// into signed shorts on the device, so every term still sees a flat input.
fn input_buffer<'a>(
    gpu: &Lease<'a>,
    d: &Digits<'a>,
    first: usize,
    count: usize,
) -> Proof<(u32, Option<Storage<'a>>)> {
    let index = first / d.capacity;
    let offset = first % d.capacity;
    if offset + count <= d.capacity {
        gpu.bind_digits(Some(&d.shards[index].bytes));
        return Ok(((offset * 64) as u32, None));
    }
    let packed = gpu.alloc(count * 32).map_err(|_| Unsupported)?;
    // One immutable descriptor set per source lets us unpack every
    // shard in a single submission without changing pending bindings.
    let last = (first + count - 1) / d.capacity;
    let sets = gpu
        .shard_sets(
            d.shards[index..=last]
                .iter()
                .map(|s| (&packed, Some(&s.bytes))),
        )
        .map_err(|_| Unsupported)?
        .ok_or(Layout)?;
    gpu.begin(0..0, 0..0).map_err(failure)?;
    gpu.stamp(1);
    let mut done = 0;
    for i in index..=last {
        let start = (first + done) % d.capacity;
        let n = (count - done).min(d.capacity - start);
        sets.bind(gpu, i - index);
        let words = n as u32 * 32;
        gpu.dispatch(
            device::W0_UNPACK,
            &[start as u32 * 32, words, done as u32 * 32],
            words.div_ceil(128).min(65535),
            1,
        );
        done += n;
    }
    gpu.finish(0..0).map_err(failure)?;
    gpu.bind_digits(Some(&packed));
    Ok((0, Some(packed)))
}

// Enter and leave with an open command buffer. Submit each bind with
// the next grid, so a transcript challenge costs exactly one readback.
fn rounds(
    gpu: &mut Gpu,
    mut buffers: [u32; 2],
    groups: u32,
    mut width: u32,
    bind: &mut W0Bind<'_>,
) -> Proof<[u32; 2]> {
    while width > 1 {
        let count = groups * width.div_ceil(2);
        let grid = count.div_ceil(128).min(4096);
        let params = [width, buffers[0], count, buffers[1]];
        gpu.barrier();
        gpu.dispatch(device::W0_GRID, &params, grid, 1);
        gpu.barrier();
        gpu.dispatch(device::RADIX_GRID, &[0, 0, grid], 1, 2);
        gpu.finish(OUT..OUT + 16).map_err(failure)?;
        let raw = gpu.read(OUT..OUT + 16);
        let x = bind([radix4::read(raw), radix4::read(&raw[8..])]).ok_or(Sumcheck)?;
        let end = gpu.upload_e4(4 * 8, &[x]);
        gpu.begin(4 * 8..end, 0..0).map_err(failure)?;
        gpu.stamp(1);
        gpu.dispatch(device::W0_BIND, &params, count.div_ceil(128).min(65535), 1);
        buffers.swap(0, 1);
        width = width.div_ceil(2);
    }
    Ok(buffers)
}

fn finish(gpu: &mut Gpu, rows: &Storage<'_>, offset: u32) -> Proof<[E4; 2]> {
    let start = offset * PAIR as u32;
    gpu.load(rows, start..start + 16, 0);
    gpu.finish(0..16).map_err(failure)?;
    let raw = gpu.read(0..16);
    Ok([radix4::read(raw), radix4::read(&raw[8..])])
}

// Copy a completed panel through the device arena. The W0 row allocation
// stays bound throughout, including for tables spanning multiple shards.
fn pack(gpu: &Gpu, rows: &Storage<'_>, src: Option<usize>, dst: usize, count: usize) {
    let n = count * PAIR;
    for i in (0..n).step_by(ARENA_WORDS as usize) {
        let len = (n - i).min(ARENA_WORDS as usize) as u32;
        if let Some(start) = src {
            let first = (start * PAIR + i) as u32;
            gpu.load(rows, first..first + len, 0);
        } else {
            gpu.barrier();
            gpu.clear(0..len);
        }
        gpu.store(rows, (dst * PAIR + i) as u32, 0..len);
    }
}

pub(super) fn gram(d: &Digits<'_>, input: &W0Gram<'_>, bind: &mut W0Bind<'_>) -> Proof<[E4; 2]> {
    if !d.narrow {
        return Err(Unsupported);
    }
    let grid = input.grid(d.live.len()).ok_or(Unsupported)?;
    let tables = grid.tables.len();
    let direct = tables == 1 && grid.tables[0].skip == 0;
    let mut gpu = Lease::new(&d.engine.gpu, MODE).map_err(failure)?;
    let rows = gpu
        .alloc((grid.full + grid.scratch) * PAIR)
        .map_err(|_| Unsupported)?;
    for (t, table) in grid.tables.iter().enumerate() {
        if (2 * TAU + 1) * 8 + table.forms.len() > ARENA_WORDS as usize {
            return Err(Unsupported);
        }
        let z = table.z;
        let (start, packed) = input_buffer(&gpu, d, z.start, TAU * z.plane)?;
        gpu.bind_aux(Some(&rows));
        let mu = gpu.upload_e4(0, input.lambda);
        let diag = gpu.upload_e4(mu, input.mu);
        let offset = gpu.upload_e4(diag, &[input.diag]);
        gpu.upload(offset, &table.forms);
        gpu.begin(0..offset + table.forms.len() as u32, 0..0)
            .map_err(failure)?;
        gpu.stamp(1);
        let panels = table.panels as u32;
        let n = (table.rows + table.skip) as u32;
        let w = table.wires as u32;
        let params = |pass| {
            [
                start,
                z.panel as u32 * 64,
                z.plane as u32 * 64,
                w,
                n,
                offset,
                packed.is_some() as u32,
                pass,
            ]
        };
        gpu.dispatch(
            device::W0_GRAM,
            &params(0),
            w.div_ceil(128).min(65535),
            panels,
        );
        if n > w {
            gpu.barrier();
            gpu.dispatch(
                device::W0_GRAM,
                &params(1),
                (n - w).div_ceil(128).min(65535),
                panels,
            );
        }
        if !direct {
            let start = grid.scratch + t * grid.panels * grid.rows;
            for p in 0..table.panels {
                let dst = start + p * grid.rows;
                pack(
                    &gpu,
                    &rows,
                    Some(p * n as usize + table.skip),
                    dst,
                    table.rows,
                );
                pack(&gpu, &rows, None, dst + table.rows, grid.rows - table.rows);
            }
            pack(
                &gpu,
                &rows,
                None,
                start + table.panels * grid.rows,
                (grid.panels - table.panels) * grid.rows,
            );
        }
        gpu.finish(0..0).map_err(failure)?;
    }
    gpu.begin(0..0, 0..0).map_err(failure)?;
    gpu.stamp(1);
    let pair = if direct {
        [0, grid.full as u32]
    } else {
        [grid.scratch as u32, 0]
    };
    let pair = rounds(
        &mut gpu,
        pair,
        (tables * grid.panels) as u32,
        grid.rows as u32,
        bind,
    )?;
    let pair = rounds(&mut gpu, pair, tables as u32, grid.panels as u32, bind)?;
    let pair = rounds(&mut gpu, pair, 1, tables as u32, bind)?;
    #[cfg(test)]
    if tables > 1 {
        linked::ACCEPTED.set([true, linked::ACCEPTED.get()[1]]);
    }
    finish(&mut gpu, &rows, pair[0])
}

pub(super) fn adjoint(
    d: &Digits<'_>,
    shifted: &[[E4; 256]],
    u: &[E4; 64],
) -> Proof<Vec<[E4; 256]>> {
    if !d.narrow || !(1..=4096).contains(&shifted.len()) {
        return Err(Unsupported);
    }
    let mut gpu = Lease::new(&d.engine.gpu, MODE).map_err(failure)?;
    let start = gpu.upload_e4(0, u);
    let dst = gpu.upload_e4(start, shifted.as_flattened());
    let range = dst..dst + (dst - start);
    gpu.begin(0..dst, 0..0).map_err(failure)?;
    gpu.stamp(1);
    gpu.dispatch(device::B4_ADJOINT, &[dst / 8], 2 * shifted.len() as u32, 1);
    gpu.finish(range.clone()).map_err(failure)?;
    Ok(gpu
        .read(range)
        .chunks_exact(256 * 8)
        .map(|v| std::array::from_fn(|i| radix4::read(&v[i * 8..])))
        .collect())
}

// The basis may be larger than the arena. Pack consecutive slices
// into one transfer per page and keep them above both pair buffers.
fn upload_bases(gpu: &Gpu, rows: &Storage<'_>, mut dst: u32, input: &W0Linear<'_>) -> Proof<()> {
    let mut used = 0;
    let send = |dst, n| -> Proof<()> {
        gpu.begin(0..n, 0..0).map_err(failure)?;
        gpu.stamp(1);
        gpu.store(rows, dst, 0..n);
        gpu.finish(0..0).map_err(failure)?;
        Ok(())
    };
    for m in &input.matrices {
        if m.blocks.is_empty() {
            continue;
        }
        let mut values = m.base.as_flattened();
        while !values.is_empty() {
            let n = values.len().min(((ARENA_WORDS - used) / 8) as usize);
            used = gpu.upload_e4(used, &values[..n]);
            values = &values[n..];
            if used == ARENA_WORDS {
                send(dst, used)?;
                dst += used;
                used = 0;
            }
        }
    }
    if used > 0 {
        send(dst, used)?;
    }
    Ok(())
}

struct Matrix {
    base: u32,
    first: u32,
    cols: u32,
    block: u32,
    count: u32,
    batch: u32,
}

fn dispatch_2d(gpu: &Gpu, kernel: usize, params: &[u32], groups: u32) {
    let y = groups.div_ceil(65535);
    gpu.dispatch(kernel, params, groups.div_ceil(y), y);
}

pub(super) fn linear(
    d: &Digits<'_>,
    input: &W0Linear<'_>,
    bind: &mut W0Bind<'_>,
) -> Proof<[E4; 2]> {
    let n = input.rings;
    if !d.narrow || n > d.live.len() {
        return Err(Unsupported);
    }
    let planes = input.projections().ok_or(Unsupported)?;
    let mut matrices = Vec::new();
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    let mut columns = 0;
    let mut distinct = 0;
    for m in &input.matrices {
        let cols = m.base.len();
        if cols == 0 || cols > n {
            return Err(Unsupported);
        }
        if m.blocks.is_empty() {
            continue;
        }
        // Split long dots across workgroups. Every batch has the same
        // left basis after six binds. Scatter uses just its first copy.
        let batch = (cols / 2).clamp(16, 1024);
        for chunk in m.blocks.chunks(32768) {
            let size = cols * chunk.len().div_ceil(batch);
            if columns + size > 1 << 18
                || indices.len() + chunk.len() > 1 << 21
                || cols * chunk.len() > n
            {
                return Err(Unsupported);
            }
            matrices.push(Matrix {
                base: distinct as u32 * 64,
                first: columns as u32,
                cols: cols as u32,
                block: indices.len() as u32,
                count: chunk.len() as u32,
                batch: batch as u32,
            });
            columns += size;
            let mut end = 0;
            for &(start, weight) in chunk {
                if start < end || start > n - cols {
                    return Err(Unsupported);
                }
                end = start + cols;
                indices.push(start as u32);
                weights.push(weight);
            }
        }
        distinct += cols;
    }
    let count = columns + planes.iter().map(|p| p.columns()).sum::<usize>();
    let max_plane = planes.iter().map(|p| p.z.plane).max().ok_or(Unsupported)?;
    let signs = planes
        .iter()
        .map(|plane| {
            let j = plane.tensor();
            (j.s1.len() + j.s2.len() + j.b3.len()) / 4
        })
        .sum::<usize>();
    let params = PARAMS as usize + (BIN1_R + TAU) * 8 + signs + 9 * indices.len();
    if count > 1 << 18 || params > ARENA_WORDS as usize {
        return Err(Unsupported);
    }

    // A holds the coefficient terms, B the contracted Z values. After
    // six binds the terms are back in A and B can hold the ring pairs.
    let a_len = (count * 64).max(n.div_ceil(2));
    let b_len = (count * 32).max(n).max(max_plane * 32);
    let basis = (a_len + b_len) * PAIR;
    let mut gpu = Lease::new(&d.engine.gpu, MODE).map_err(failure)?;
    let rows = gpu
        .alloc(basis + distinct * 64 * 8)
        .map_err(|_| Unsupported)?;
    let (_, packed) = input_buffer(&gpu, d, 0, n)?;
    let shorts = packed.is_some() as u32;
    gpu.bind_aux(Some(&rows));
    upload_bases(&gpu, &rows, basis as u32, input)?;

    let beta = gpu.upload_e4(PARAMS, input.eta);
    let mut signs = gpu.upload_e4(beta, input.beta);
    let mut projections = Vec::with_capacity(planes.len());
    let b = a_len as u32;
    for plane in &planes {
        let j = plane.tensor();
        let s1 = signs;
        let s2 = s1 + j.s1.len() as u32 / 4;
        let b3 = s2 + j.s2.len() as u32 / 4;
        gpu.upload_bytes(s1, &j.s1);
        gpu.upload_bytes(s2, &j.s2);
        gpu.upload_bytes(b3, &j.b3);
        signs = b3 + j.b3.len() as u32 / 4;
        projections.push([
            1 << j.l1,
            1 << j.l2,
            1 << j.l3,
            s1,
            s2,
            b3,
            PARAMS / 8,
            beta / 8,
            (columns + plane.first) as u32,
            b,
            plane.z.plane as u32,
            plane.z.start as u32,
            0,
        ]);
    }
    let weight = signs;
    let index = gpu.upload_e4(weight, &weights);
    gpu.upload(index, &indices);
    gpu.begin(PARAMS..params as u32, 0..0).map_err(failure)?;
    gpu.stamp(1);
    let matrix = |m: &Matrix, pass| {
        [
            m.cols,
            m.count,
            m.batch,
            basis as u32 / 8 + m.base,
            m.first,
            index + m.block,
            weight / 8 + m.block,
            shorts,
            b,
            pass,
        ]
    };
    for m in &matrices {
        gpu.dispatch(
            device::W0_MATRIX,
            &matrix(m, 0),
            m.cols.div_ceil(2).min(65535),
            m.count.div_ceil(m.batch),
        );
    }
    for (plane, params) in planes.iter().zip(&projections) {
        let z = plane.z;
        gpu.barrier();
        gpu.dispatch(
            device::W0_Z,
            &[
                (z.start * 64) as u32,
                (z.plane * 64) as u32,
                beta / 8,
                2 * b,
                shorts,
            ],
            (z.plane as u32).div_ceil(2).min(65535),
            1,
        );
        gpu.barrier();
        dispatch_2d(
            &gpu,
            device::W0_PROJECTION,
            params,
            plane.columns() as u32 / 2,
        );
    }

    let mut point = Vec::with_capacity(6);
    rounds(&mut gpu, [0, b], count as u32, 64, &mut |message| {
        let x = bind(message)?;
        point.push(x);
        Some(x)
    })?;
    // The sixth bind still references the challenge staging slot at a[4].
    let eq = spliff_verify::tensor_bin1::eq_e4(&point);
    let end = gpu.upload_e4(64 * 8, &eq);
    gpu.copy_upload(64 * 8..end);
    gpu.barrier();
    dispatch_2d(
        &gpu,
        device::W0_CONTRACT,
        &[n as u32, b, shorts],
        (n as u32).div_ceil(4),
    );
    for m in &matrices {
        gpu.barrier();
        gpu.dispatch(
            device::W0_MATRIX,
            &matrix(m, 1),
            (m.cols * m.count).div_ceil(128).min(65535),
            1,
        );
    }
    for (plane, mut params) in planes.iter().zip(projections) {
        gpu.barrier();
        params[12] = 1;
        dispatch_2d(
            &gpu,
            device::W0_PROJECTION,
            &params,
            (plane.z.plane as u32).div_ceil(4),
        );
    }
    let pair = rounds(&mut gpu, [b, 0], 1, n as u32, bind)?;
    #[cfg(test)]
    if planes.len() > 1 {
        linked::ACCEPTED.set([linked::ACCEPTED.get()[0], true]);
    }
    finish(&mut gpu, &rows, pair[0])
}

#[cfg(test)]
mod linked {
    use super::*;
    use spliff_core::{
        field::signed60,
        srel::{HotwireLinkSpec, Port, SparseRow, WireLink},
        BitSliceOp, PrivacyMode, SrelBundle, TableSpec, TerminalProfile, Transcript,
    };
    use spliff_prover::{
        stage1::{DigitSource, TensorBin1, W0GramTable, W0Matrix, W0TableTensor, W0Z},
        FusedTableEngine, TableInputStream,
    };
    use spliff_verify::{links::fold::visit_v, VerifierKey};

    thread_local! {
        pub(super) static ACCEPTED: std::cell::Cell<[bool; 2]> = const { std::cell::Cell::new([false; 2]) };
    }

    // Evaluate each degree-two message literally, including padded slots.
    fn check(mut pairs: Vec<[E4; 2]>, run: impl FnOnce(&mut W0Bind<'_>) -> Proof<[E4; 2]>) {
        let mut tr = Transcript::cascade();
        pairs.resize(pairs.len().next_power_of_two(), [E4::ZERO; 2]);
        let endpoints = run(&mut |actual| {
            let at =
                |p: &[[E4; 2]], x: E4| [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).mul(x)));
            let expected = [E4::ZERO, E4::from_scalar(2)].map(|x| {
                pairs.chunks_exact(2).fold(E4::ZERO, |acc, p| {
                    let [a, b] = at(p, x);
                    acc.add(a.mul(b))
                })
            });
            assert_eq!(actual, expected, "{} dense entries", pairs.len());
            let x = tr.draw_e4(b"bind");
            pairs = pairs.chunks_exact(2).map(|p| at(p, x)).collect();
            Some(x)
        })
        .unwrap();
        assert_eq!(pairs, [endpoints]);
    }

    fn bundle() -> SrelBundle {
        let tables = [5, 65].map(|num_wires| TableSpec {
            name: format!("linked_{num_wires}"),
            num_wires,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![],
            forward_schedule: (2..num_wires)
                .map(|dst| BitSliceOp::Not { dst, a: 0 })
                .collect(),
            constraints: vec![
                SparseRow::affine_bit(vec![(1, 1), (3, 3), (4, -3)]),
                SparseRow::product(vec![(4, 1)], 2, 3),
            ],
        });
        SrelBundle {
            name: "linked".into(),
            tables: tables.into(),
            hotwire: Some(HotwireLinkSpec {
                regions: vec![],
                bindings: vec![WireLink::Copy(Port(0, 16, 2), Port(1, 31, 2), 1)],
                virtual_reads: vec![],
            }),
            shout_roms: vec![],
            twist_memories: vec![],
        }
    }

    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn linked_b4_rounds_and_receipt() {
        let engine = crate::VulkanRdnaEngine::try_new().unwrap();
        let s = bundle();
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        let rings = 127;
        let read =
            |i: usize| std::array::from_fn(|k| ((i * 1117 + k * 1777) % 32768) as i32 - 16384);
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
        // Opposite physical order, different pitches and a ragged panel axis.
        let planes = [
            W0Z {
                start: 49,
                panel: 1,
                plane: 4,
            },
            W0Z {
                start: 3,
                panel: 2,
                plane: 2,
            },
        ];
        let tables: Vec<_> = s
            .tables
            .iter()
            .enumerate()
            .map(|(t, spec)| W0GramTable {
                z: planes[t],
                panels: [3, 1][t],
                rows: spliff_verify::folded::table_v_count(spec, t == 0),
                spec,
                partial: t == 0,
            })
            .collect();
        let mut tr = Transcript::cascade();
        let mut f = || tr.draw_e4(b"w");
        let lambda = std::array::from_fn(|_| f());
        let mu = std::array::from_fn(|_| f());
        let diag = f();
        let gram = W0Gram {
            z: planes[0],
            panels: 3,
            rows: tables[0].rows,
            spec: &tables,
            lambda: &lambda,
            mu: &mu,
            diag,
        };
        let stride = tables
            .iter()
            .map(|t| t.rows)
            .max()
            .unwrap()
            .next_power_of_two();
        let mut pairs = vec![[E4::ZERO; 2]; 8 * stride];
        for (t, table) in tables.iter().enumerate() {
            let z = table.z;
            for p in 0..table.panels {
                let start = (t * 4 + p) * stride;
                let panel = &mut pairs[start..start + table.rows];
                panel.fill([E4::ZERO, E4::ZERO.sub(diag)]);
                for j in 0..TAU {
                    let mut dst = panel.iter_mut();
                    visit_v(
                        table.spec,
                        table.partial,
                        |i| i64::from(read(z.start + j * z.plane + p * z.panel + i / 64)[i % 64]),
                        |x| {
                            for (v, w) in dst.next().unwrap().iter_mut().zip([lambda[j], mu[j]]) {
                                *v = v.add(w.scale(signed60(x as i128)));
                            }
                        },
                    )
                    .unwrap();
                    assert!(dst.next().is_none());
                }
            }
        }
        check(pairs, |bind| d.gram(&gram, bind));
        let mut invalid = tables.clone();
        invalid[1].z.start = rings;
        assert!(matches!(
            d.gram(
                &W0Gram {
                    spec: &invalid,
                    ..gram
                },
                &mut |_| panic!("bound invalid table")
            ),
            Err(spliff_prover::ProveError::Unsupported)
        ));
        let eta = std::array::from_fn(|_| f());
        let base = [std::array::from_fn(|_| f())];
        for (l1, l2, l3) in [(2, 2, 6), (3, 3, 4), (1, 2, 7)] {
            let signs = |l: usize| {
                (0..(768 << l))
                    .map(|i| ((i * 13 + i / 7) % 3) as i8 - 1)
                    .collect()
            };
            let j = TensorBin1 {
                l1,
                l2,
                l3,
                s1: signs(l1),
                s2: signs(l2),
                b3: signs(l3),
            };
            let tensor = W0TableTensor {
                j: &j,
                planes: &planes,
            };
            let blocks = vec![(0, f()), (3, f()), (50, f()), (126, f())];
            let mut pairs = vec![[E4::ZERO; 2]; rings * 64];
            for (i, row) in pairs.chunks_exact_mut(64).enumerate() {
                for (p, x) in row.iter_mut().zip(read(i)) {
                    p[1] = E4::from_scalar(signed60(x as i128));
                }
            }
            for &(i, w) in &blocks {
                for (p, b) in pairs[64 * i..].iter_mut().zip(base[0]) {
                    p[0] = w.mul(b);
                }
            }
            for (t, z) in planes.iter().enumerate() {
                for r in 0..z.plane {
                    for c in 0..64 {
                        let x = (t * 4 + r / z.panel) * 128 + r % z.panel * 64 + c;
                        let mut sum = E4::ZERO;
                        for (k, e) in eta.iter().enumerate() {
                            let sign = j.s1[(k << l1) + (x >> (l2 + l3))]
                                * j.s2[(k << l2) + (x >> l3) % (1 << l2)]
                                * j.b3[(k << l3) + x % (1 << l3)];
                            sum = sum.add(e.scale(signed60(sign as i128)));
                        }
                        for (a, &weight) in lambda.iter().enumerate() {
                            let pair = &mut pairs[(z.start + a * z.plane + r) * 64 + c];
                            pair[0] = pair[0].add(weight.mul(sum));
                        }
                    }
                }
            }
            let input = W0Linear {
                rings,
                matrices: vec![W0Matrix {
                    base: &base,
                    blocks,
                }],
                z: planes[0],
                j: &tensor,
                eta: &eta,
                beta: &lambda,
            };
            check(pairs, |bind| d.linear(&input, bind));
        }
        drop(d);
        struct Rows(u64);
        impl TableInputStream for Rows {
            fn total_rows(&self) -> u64 {
                self.0
            }
            fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {}
        }
        let mut stmt = b"SPLIFF-APP\x01".to_vec();
        stmt.extend((s.name.len() as u32).to_le_bytes());
        stmt.extend(s.name.as_bytes());
        for n in [0u64, 17, 32] {
            stmt.extend(n.to_le_bytes());
        }
        let vk = VerifierKey::from_srel(s);
        let profile = TerminalProfile::CompactZk;
        ACCEPTED.set([false; 2]);
        let mut receipt = spliff_prover::prove_b4_standalone_with_engine(
            &engine,
            &vk,
            &stmt,
            &[&Rows(17), &Rows(32)],
            mode,
            profile,
        )
        .unwrap();
        assert_eq!(ACCEPTED.get(), [true; 2], "linked proof took the host path");
        assert!(vk.verify_hiding(&stmt, &receipt, profile));
        let mid = receipt.len() / 2;
        receipt[mid] ^= 1;
        assert!(!vk.verify_hiding(&stmt, &receipt, profile));
    }
}

//! Quadratic B4 reductions. The host owns the transcript. All allocations
//! and shape checks precede the first message of either sumcheck.
use super::*;
use crate::standalone::FOLD_TAU as TAU;

const PAIR: usize = 16; // u32 words per [E4; 2]
const GROUPS: usize = 8192;

struct Round {
    shape: Buffer,
    count: usize,
    groups: usize,
}

struct Rounds {
    steps: Vec<Round>,
    tile: Buffer,
    grid: Buffer,
    challenge: Buffer,
}

impl Rounds {
    // Each (groups, width) binds all the low bits of width independently
    // within each group. Only then can the next axis combine the groups.
    fn new(job: &Job<'_>, axes: &[(usize, usize)]) -> Proof<Self> {
        let mut steps = Vec::new();
        let mut max_groups = 0;
        for &(n, mut width) in axes {
            while width > 1 {
                let count = n * width.div_ceil(2);
                let groups = count.div_ceil(32).min(GROUPS);
                max_groups = max_groups.max(groups);
                steps.push(Round {
                    shape: job.upload(&[groups as u32, width as u32, count as u32]),
                    count,
                    groups,
                });
                width = width.div_ceil(2);
            }
        }
        Ok(Self {
            steps,
            tile: job
                .try_buffer(max_groups * PAIR)
                .ok_or(ProveError::Unsupported)?,
            grid: job.buffer(PAIR),
            challenge: job.buffer(8),
        })
    }

    // Submit the preceding bind and the next grid together. Alternating
    // buffers avoid racing an odd-width read with an earlier group's write.
    fn run<'a>(
        &mut self,
        job: &Job<'_>,
        mut rows: [&'a Buffer; 2],
        bind: &mut W0Bind<'_>,
    ) -> Proof<&'a Buffer> {
        let mut ms = 0.;
        for i in 0..=self.steps.len() {
            let pool = Pool::new();
            let mut cmd = job.commands(&pool);
            // SAFETY: the caller reserves full and ceil-half rows. Each
            // step writes one pair per thread and two sums per SIMD group.
            unsafe {
                if i > 0 {
                    let step = &self.steps[i - 1];
                    cmd.dispatch(
                        Kernel::w0_bind,
                        &[rows[0], &step.shape, &self.challenge, rows[1]],
                        [step.count.div_ceil(128), 1, 1],
                    );
                    rows.swap(0, 1);
                }
                if let Some(step) = self.steps.get(i) {
                    cmd.dispatch(
                        Kernel::w0_grid,
                        &[rows[0], &step.shape, &self.tile],
                        [step.groups, 1, 1],
                    );
                    // The first word of W0Round is the partial sum count.
                    cmd.dispatch(
                        Kernel::range_reduce,
                        &[&self.tile, &self.grid, &step.shape],
                        [1, 2, 1],
                    );
                }
            }
            ms += cmd.commit().wait();
            if i < self.steps.len() {
                // SAFETY: the two grid entries have finished writing.
                let msg = unsafe { fields(&self.grid, 2) }.try_into().unwrap();
                let x = bind(msg).ok_or(ProveError::Sumcheck)?;
                self.challenge.write(words(&[x]));
            }
        }
        if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
            eprintln!("metal w0_rounds rounds={} gpu_ms={ms:.3}", self.steps.len());
        }
        Ok(rows[0])
    }
}

pub(super) fn gram(d: &Digits<'_>, input: &W0Gram<'_>, bind: &mut W0Bind<'_>) -> Proof<[E4; 2]> {
    if !d.job.skip_zeros || !d.narrow {
        return Err(ProveError::Unsupported);
    }
    let grid = input.grid(d.live.len()).ok_or(ProveError::Unsupported)?;
    let job = &d.job;
    let pool = Pool::new();
    let mut weights = job.buffer((2 * TAU + 1) * 8);
    weights.write(words(input.lambda));
    weights.write_at(TAU * 8, words(input.mu));
    weights.write_at(2 * TAU * 8, words(&[input.diag]));
    let mut a = job
        .try_buffer(grid.full * PAIR)
        .ok_or(ProveError::Unsupported)?;
    let b = job
        .try_buffer(grid.scratch * PAIR)
        .ok_or(ProveError::Unsupported)?;
    let tables = grid.tables.len();
    let mut rounds = Rounds::new(
        job,
        &[
            (tables * grid.panels, grid.rows),
            (tables, grid.panels),
            (1, tables),
        ],
    )?;
    for (t, table) in grid.tables.iter().enumerate() {
        let z = table.z;
        let wires = table.wires;
        let rows = table.rows + table.skip;
        let direct = tables == 1 && table.skip == 0;
        // SAFETY: the public forms live through the last command.
        let offsets = unsafe { job.input(&table.forms) }.ok_or(ProveError::Unsupported)?;
        let shape =
            job.upload(&[z.start * 64, z.panel * 64, z.plane * 64, wires, rows].map(|v| v as u32));
        let mut cmd = job.commands(&pool);
        // SAFETY: grid checks the TAU planes, form indices and both scratch bounds.
        unsafe {
            let dst = if direct { &a } else { &b };
            cmd.dispatch(
                Kernel::gram_wires,
                &[&d.codes, &shape, &weights, dst],
                [wires.div_ceil(128), table.panels, 1],
            );
            if wires < rows {
                cmd.dispatch(
                    Kernel::gram_forms,
                    &[&offsets, &shape, &weights, dst],
                    [(rows - wires).div_ceil(128), table.panels, 1],
                );
            }
        }
        cmd.commit().wait();
        if !direct {
            // Pack the completed shared buffers without decoding any digits.
            let start = t * grid.panels * grid.rows * PAIR;
            for p in 0..table.panels {
                let dst = start + p * grid.rows * PAIR;
                // SAFETY: both dispatches completed, including the final form.
                let src =
                    unsafe { b.read_range((p * rows + table.skip) * PAIR, table.rows * PAIR) };
                a.write_at(dst, src);
                a.cleared_range(dst + src.len(), (grid.rows - table.rows) * PAIR);
            }
            a.cleared_range(
                start + table.panels * grid.rows * PAIR,
                (grid.panels - table.panels) * grid.rows * PAIR,
            );
        }
    }
    let result = rounds.run(job, [&a, &b], bind)?;
    #[cfg(test)]
    if tables > 1 {
        linked::ACCEPTED.set([true, linked::ACCEPTED.get()[1]]);
    }
    // SAFETY: the final bind has completed.
    Ok(unsafe { fields(result, 2) }.try_into().unwrap())
}

pub(super) fn adjoint(
    d: &Digits<'_>,
    shifted: &[[E4; 256]],
    u: &[E4; 64],
) -> Proof<Vec<[E4; 256]>> {
    let n = shifted.len();
    if !d.job.skip_zeros || !d.narrow || !(1..=4096).contains(&n) {
        return Err(ProveError::Unsupported);
    }
    let job = &d.job;
    let _pool = Pool::new();
    let weights = job.upload(words(u));
    let mut out = vec![[E4::ZERO; 256]; n];
    // SAFETY: the input and output contain n complete 256-element rows.
    // All read-only views and the output mapping remain live through wait.
    unsafe {
        let src = job.input(shifted).ok_or(ProveError::Unsupported)?;
        output(job, &mut out, n, "b4_adjoint", |dst, pool| {
            let mut cmd = job.commands(pool);
            cmd.dispatch(Kernel::b4_adjoint, &[&src, &weights, dst], [2 * n, 1, 1]);
            Ok(cmd.commit().wait())
        })?;
    }
    Ok(out)
}

struct Matrix {
    shape: Buffer,
    basis: Buffer,
    blocks: Buffer,
    cols: usize,
    count: usize,
    batches: usize,
}

pub(super) fn linear(
    d: &Digits<'_>,
    input: &W0Linear<'_>,
    bind: &mut W0Bind<'_>,
) -> Proof<[E4; 2]> {
    let rings = input.rings;
    if !d.job.skip_zeros || !d.narrow || rings > d.live.len() {
        return Err(ProveError::Unsupported);
    }
    let planes = input.projections().ok_or(ProveError::Unsupported)?;
    let job = &d.job;
    let pool = Pool::new();
    let alloc = |n| job.try_buffer(n).ok_or(ProveError::Unsupported);
    let mut matrices = Vec::new();
    let mut columns = 0;
    let mut blocks = 0;
    for m in &input.matrices {
        let cols = m.base.len();
        if cols == 0 || cols > rings {
            return Err(ProveError::Unsupported);
        }
        // Split long dots into independent coefficient groups. All batches
        // bind the same left basis, so scatter only needs its first copy.
        let batch = (cols / 2).clamp(16, 1024);
        for chunk in m.blocks.chunks(32768) {
            let count = chunk.len();
            let batches = count.div_ceil(batch);
            if columns + cols * batches > 1 << 18
                || blocks + count > 1 << 21
                || cols * count > rings
            {
                return Err(ProveError::Unsupported);
            }
            // One scatter per chunk, ordered across overlapping matrices.
            // W0Block is five consecutive u64s, without Rust's E4 alignment.
            let mut weights = alloc(count * 10)?;
            let mut end = 0;
            for (dst, &(first, w)) in weights.cleared(count * 10).chunks_exact_mut(10).zip(chunk) {
                if first < end || first > rings - cols {
                    return Err(ProveError::Unsupported);
                }
                end = first + cols;
                dst[0] = first as u32;
                dst[2..].copy_from_slice(words(&[w]));
            }
            // SAFETY: m.base belongs to the caller throughout both phases.
            let basis = unsafe { job.input(m.base) }.ok_or(ProveError::Unsupported)?;
            matrices.push(Matrix {
                shape: job.upload(&[columns, cols, count, batch].map(|x| x as u32)),
                basis,
                blocks: weights,
                cols,
                count,
                batches,
            });
            columns += cols * batches;
            blocks += count;
        }
    }
    let mut projections = Vec::with_capacity(planes.len());
    let mut count = columns;
    let mut max_plane = 0;
    for plane in &planes {
        let z = plane.z;
        let j = plane.tensor();
        let tensor = plane.columns();
        if count + tensor > 1 << 18 {
            return Err(ProveError::Unsupported);
        }
        let shape = job.upload(&[
            z.start as u32,
            z.plane as u32,
            count as u32,
            1 << j.l1,
            1 << j.l2,
            1 << j.l3,
        ]);
        // SAFETY: planes owns all restricted signs until both phases finish.
        let (s1, s2, b3) = unsafe {
            (
                job.input(&j.s1).ok_or(ProveError::Unsupported)?,
                job.input(&j.s2).ok_or(ProveError::Unsupported)?,
                job.input(&j.b3).ok_or(ProveError::Unsupported)?,
            )
        };
        projections.push((shape, s1, s2, b3, z.plane, tensor));
        count += tensor;
        max_plane = max_plane.max(z.plane);
    }
    let eta = job.upload(words(input.eta));
    let beta = job.upload(words(input.beta));
    let mut eq = alloc(64 * 8)?;
    // B holds the contracted Z plane, then the first coefficient bind.
    // Six binds return all left factors to A. Reuse B for ring pairs.
    let a = alloc(PAIR * (count * 64).max(rings.div_ceil(2)))?;
    let b = alloc(PAIR * (count * 32).max(rings).max(max_plane * 32))?;
    let mut coeff = Rounds::new(job, &[(count, 64)])?;
    let mut outer = Rounds::new(job, &[(1, rings)])?;
    let mut cmd = job.commands(&pool);
    // SAFETY: each matrix writes a distinct run of batches. The tensor
    // uses exactly n1*n2*n3 = 64*plane entries of scratch in B.
    unsafe {
        for m in &matrices {
            cmd.dispatch(
                Kernel::w0_matrix,
                &[&d.codes, &m.basis, &m.blocks, &m.shape, &a],
                [(64 * m.cols).div_ceil(128), m.batches, 1],
            );
        }
        for (shape, s1, s2, b3, plane, tensor) in &projections {
            cmd.dispatch(
                Kernel::w0_z,
                &[&d.codes, shape, &beta, &b],
                [plane.div_ceil(2), 1, 1],
            );
            cmd.dispatch(
                Kernel::w0_projection,
                &[shape, s1, s2, b3, &eta, &b, &a],
                [tensor / 2, 1, 1],
            );
        }
    }
    cmd.commit().wait();
    let mut point = Vec::with_capacity(6);
    let terms = coeff.run(job, [&a, &b], &mut |msg| {
        let x = bind(msg)?;
        point.push(x);
        Some(x)
    })?;
    eq.write(words(&spliff_verify::tensor_bin1::eq_e4(&point)));
    let mut cmd = job.commands(&pool);
    // SAFETY: every ring is initialized before scatter. Within one
    // dispatch each destination is unique. Each Z plane is checked by projections().
    unsafe {
        cmd.dispatch(Kernel::w0_contract, &[&d.codes, &eq, &b], [rings, 1, 1]);
        for m in &matrices {
            cmd.dispatch(
                Kernel::w0_scatter,
                &[&b, terms, &m.blocks, &m.shape],
                [(m.cols * m.count).div_ceil(128), 1, 1],
            );
        }
        for (shape, s1, s2, _, plane, _) in &projections {
            cmd.dispatch(
                Kernel::w0_complete,
                &[shape, s1, s2, &beta, terms, &b],
                [*plane, 1, 1],
            );
        }
    }
    cmd.commit().wait();
    let result = outer.run(job, [&b, &a], bind)?;
    #[cfg(test)]
    if planes.len() > 1 {
        linked::ACCEPTED.set([linked::ACCEPTED.get()[0], true]);
    }
    // SAFETY: the last bind wrote one pair and finished before returning.
    Ok(unsafe { fields(result, 2) }.try_into().unwrap())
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
    fn linked_b4_rounds_and_receipt() {
        let engine = crate::MetalAmxEngine::try_new().unwrap();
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
        let mut stmt = Vec::new();
        crate::standalone::bind_public_rows(&mut stmt, &s, &[17, 32]);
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

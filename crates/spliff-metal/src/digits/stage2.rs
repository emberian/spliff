//! Quadratic B4 reductions. The host owns the transcript. All allocations
//! and shape checks precede the first message of either sumcheck.
use super::*;
use crate::standalone::FOLD_TAU as TAU;
use spliff_prover::stage1::{TensorBin1, BIN1_R, W0Z};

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

fn check_z(d: &Digits<'_>, z: W0Z, rings: usize) -> Proof<()> {
    if !d.job.skip_zeros
        || !d.narrow
        || rings > d.live.len()
        || z.start > rings
        || !z.panel.is_power_of_two()
        || !z.plane.is_power_of_two()
        || z.panel > z.plane
        || z.plane > (rings - z.start) / TAU
    {
        return Err(ProveError::Unsupported);
    }
    Ok(())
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
    let z = input.z;
    check_z(d, z, d.live.len())?;
    let wires = input.spec.num_wires as usize;
    let (panels, rows) = (input.panels, input.rows);
    if wires < 2
        || wires > z.panel * 64
        || rows < wires
        || panels == 0
        || panels > z.plane / z.panel
        || rows > (1 << 25) / panels
    {
        return Err(ProveError::Unsupported);
    }
    let job = &d.job;
    let forms = cone(input).ok_or(ProveError::Unsupported)?;
    let pool = Pool::new();
    // SAFETY: the read-only form data remains live until the command completes.
    let offsets = unsafe { job.input(&forms) }.ok_or(ProveError::Unsupported)?;
    let shape =
        job.upload(&[z.start * 64, z.panel * 64, z.plane * 64, wires, rows].map(|v| v as u32));
    let mut weights = job.buffer((2 * TAU + 1) * 8);
    weights.write(words(input.lambda));
    weights.write_at(TAU * 8, words(input.mu));
    weights.write_at(2 * TAU * 8, words(&[input.diag]));
    let a = job
        .try_buffer(panels * rows * PAIR)
        .ok_or(ProveError::Unsupported)?;
    let b = job
        .try_buffer(panels * rows.div_ceil(2) * PAIR)
        .ok_or(ProveError::Unsupported)?;
    let mut rounds = Rounds::new(job, &[(panels, rows), (1, panels)])?;
    let mut cmd = job.commands(&pool);
    // SAFETY: the Z plane bounds cover all TAU columns. Each virtual
    // row reads physical wires only, after the wire dispatch finishes.
    unsafe {
        cmd.dispatch(
            Kernel::gram_wires,
            &[&d.codes, &shape, &weights, &a],
            [wires.div_ceil(128), panels, 1],
        );
        if wires < rows {
            cmd.dispatch(
                Kernel::gram_forms,
                &[&offsets, &shape, &weights, &a],
                [(rows - wires).div_ceil(128), panels, 1],
            );
        }
    }
    cmd.commit().wait();
    let result = rounds.run(job, [&a, &b], bind)?;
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

// The low six bits must fit wholly inside the innermost tensor factor.
// Small tables can have a shorter last axis. Fuse adjacent public signs
// in that case, preserving their original low-bit-first order.
fn projection(j: &TensorBin1, plane: usize) -> Proof<Option<TensorBin1>> {
    if [j.l1, j.l2, j.l3].iter().any(|&l| l > 24)
        || j.l1 + j.l2 + j.l3 != plane.ilog2() as usize + 6
        || j.s1.len() != BIN1_R << j.l1
        || j.s2.len() != BIN1_R << j.l2
        || j.b3.len() != BIN1_R << j.l3
        || j.s1
            .iter()
            .chain(&j.s2)
            .chain(&j.b3)
            .any(|&v| !(-1..=1).contains(&v))
    {
        return Err(ProveError::Unsupported);
    }
    if j.l3 >= 6 {
        return Ok(None);
    }
    let fuse_all = j.l2 + j.l3 < 6;
    let l1 = if fuse_all { 0 } else { j.l1 };
    let l3 = j.l1 + j.l2 + j.l3 - l1;
    if l3 > 14 {
        return Err(ProveError::Unsupported);
    }
    let mut b3 = Vec::with_capacity(BIN1_R << l3);
    for k in 0..BIN1_R {
        for i in 0..1 << l3 {
            let a = if fuse_all {
                j.s1[(k << j.l1) + (i >> (j.l2 + j.l3))]
            } else {
                1
            };
            let b = j.s2[(k << j.l2) + (i >> j.l3) % (1 << j.l2)];
            b3.push(a * b * j.b3[(k << j.l3) + i % (1 << j.l3)]);
        }
    }
    Ok(Some(TensorBin1 {
        l1,
        l2: 0,
        l3,
        s1: if fuse_all {
            vec![1; BIN1_R]
        } else {
            j.s1.clone()
        },
        s2: vec![1; BIN1_R],
        b3,
    }))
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
    let (z, rings) = (input.z, input.rings);
    check_z(d, z, rings)?;
    let fused = projection(input.j, z.plane)?;
    let j = fused.as_ref().unwrap_or(input.j);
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
    let tensor = BIN1_R << (j.l3 - 6);
    let count = columns + tensor;
    if count > 1 << 18 {
        return Err(ProveError::Unsupported);
    }
    let shape = job.upload(&[
        z.start as u32,
        z.plane as u32,
        columns as u32,
        1 << j.l1,
        1 << j.l2,
        1 << j.l3,
    ]);
    // SAFETY: the sign vectors and weights remain immutable until both
    // commands and their autorelease pool are released.
    let (s1, s2, b3, eta) = unsafe {
        (
            job.input(&j.s1).ok_or(ProveError::Unsupported)?,
            job.input(&j.s2).ok_or(ProveError::Unsupported)?,
            job.input(&j.b3).ok_or(ProveError::Unsupported)?,
            job.input(input.eta).ok_or(ProveError::Unsupported)?,
        )
    };
    let beta = job.upload(words(input.beta));
    let mut eq = alloc(64 * 8)?;
    // B holds the contracted Z plane, then the first coefficient bind.
    // Six binds return all left factors to A. Reuse B for ring pairs.
    let a = alloc(PAIR * (count * 64).max(rings.div_ceil(2)))?;
    let b = alloc(PAIR * (count * 32).max(rings).max(z.plane * 32))?;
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
        cmd.dispatch(
            Kernel::w0_z,
            &[&d.codes, &shape, &beta, &b],
            [z.plane.div_ceil(2), 1, 1],
        );
        cmd.dispatch(
            Kernel::w0_projection,
            &[&shape, &s1, &s2, &b3, &eta, &b, &a],
            [tensor / 2, 1, 1],
        );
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
    // dispatch each destination is unique. Z is bounded by check_z.
    unsafe {
        cmd.dispatch(Kernel::w0_contract, &[&d.codes, &eq, &b], [rings, 1, 1]);
        for m in &matrices {
            cmd.dispatch(
                Kernel::w0_scatter,
                &[&b, terms, &m.blocks, &m.shape],
                [(m.cols * m.count).div_ceil(128), 1, 1],
            );
        }
        cmd.dispatch(
            Kernel::w0_complete,
            &[&shape, &s1, &s2, &beta, terms, &b],
            [z.plane, 1, 1],
        );
    }
    cmd.commit().wait();
    let result = outer.run(job, [&b, &a], bind)?;
    // SAFETY: the last bind wrote one pair and finished before returning.
    Ok(unsafe { fields(result, 2) }.try_into().unwrap())
}

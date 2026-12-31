//! Quadratic sumchecks over the narrow B4 encoding. All scratch is
//! reserved before the first transcript callback. Pair offsets count
//! [E4; 2] rows, while transfer ranges are in u32 words.
use super::*;
use crate::device::Gpu;
use spliff_prover::{
    stage1::{W0Bind, W0Gram, W0Linear, BIN1_R, W0Z},
    ProveError::Sumcheck,
};
use spliff_verify::links::fold::TAU;

const _: () = assert!(TAU == 18 && BIN1_R == 768);
const PAIR: usize = 16;
const OUT: u32 = 98304 * 8; // radix4.glsl
const PARAMS: u32 = 100000 * 8;

fn check_z(d: &Digits<'_>, z: W0Z, rings: usize) -> Proof<()> {
    if !d.narrow
        || rings > d.live.len()
        || z.start > rings
        || !z.panel.is_power_of_two()
        || !z.plane.is_power_of_two()
        || z.panel > z.plane
        || z.plane > (rings - z.start) / TAU
    {
        return Err(Unsupported);
    }
    Ok(())
}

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
    if wires < 2
        || wires > z.panel * 64
        || input.rows < wires
        || !(1..=64).contains(&input.panels)
        || input.panels > z.plane / z.panel
        || input.rows > (1 << 25) / input.panels
    {
        return Err(Unsupported);
    }
    let forms = cone(input).ok_or(Unsupported)?;
    let form_start = (2 * TAU + 1) * 8;
    if form_start + forms.len() > ARENA_WORDS as usize {
        return Err(Unsupported);
    }
    let full = input.panels * input.rows;
    let half = input.panels * input.rows.div_ceil(2);
    let mut gpu = Lease::new(&d.engine.gpu, MODE).map_err(failure)?;
    let rows = gpu.alloc((full + half) * PAIR).map_err(|_| Unsupported)?;
    let (start, packed) = input_buffer(&gpu, d, z.start, TAU * z.plane)?;
    gpu.bind_aux(Some(&rows));
    let mu = gpu.upload_e4(0, input.lambda);
    let diag = gpu.upload_e4(mu, input.mu);
    let offset = gpu.upload_e4(diag, &[input.diag]);
    gpu.upload(offset, &forms);
    gpu.begin(0..offset + forms.len() as u32, 0..0)
        .map_err(failure)?;
    gpu.stamp(1);
    let panels = input.panels as u32;
    let n = input.rows as u32;
    let w = wires as u32;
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
    let pair = rounds(&mut gpu, [0, full as u32], panels, n, bind)?;
    let pair = rounds(&mut gpu, pair, 1, panels, bind)?;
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
    let z = input.z;
    let n = input.rings;
    check_z(d, z, n)?;
    let j = input.j;
    if j.l3 < 6
        || [j.l1, j.l2, j.l3].iter().any(|&l| l > 24)
        || j.l1 + j.l2 + j.l3 != z.plane.ilog2() as usize + 6
        || j.s1.len() != BIN1_R << j.l1
        || j.s2.len() != BIN1_R << j.l2
        || j.b3.len() != BIN1_R << j.l3
    {
        return Err(Unsupported);
    }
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
    let count = columns + (BIN1_R << (j.l3 - 6));
    let signs = (j.s1.len() + j.s2.len() + j.b3.len()) / 4;
    let params = PARAMS as usize + (BIN1_R + TAU) * 8 + signs + 9 * indices.len();
    if count > 1 << 18 || params > ARENA_WORDS as usize {
        return Err(Unsupported);
    }

    // A holds the coefficient terms, B the contracted Z values. After
    // six binds the terms are back in A and B can hold the ring pairs.
    let a_len = (count * 64).max(n.div_ceil(2));
    let b_len = (count * 32).max(n).max(z.plane * 32);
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
    let s1 = gpu.upload_e4(beta, input.beta);
    let s2 = s1 + j.s1.len() as u32 / 4;
    let b3 = s2 + j.s2.len() as u32 / 4;
    gpu.upload_bytes(s1, &j.s1);
    gpu.upload_bytes(s2, &j.s2);
    gpu.upload_bytes(b3, &j.b3);
    let weight = b3 + j.b3.len() as u32 / 4;
    let index = gpu.upload_e4(weight, &weights);
    gpu.upload(index, &indices);
    gpu.begin(PARAMS..params as u32, 0..0).map_err(failure)?;
    gpu.stamp(1);
    let b = a_len as u32;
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
    let plane = z.plane as u32;
    let start = z.start as u32;
    gpu.dispatch(
        device::W0_Z,
        &[start * 64, plane * 64, beta / 8, 2 * b, shorts],
        plane.div_ceil(2).min(65535),
        1,
    );
    gpu.barrier();
    let projection = |pass| {
        [
            1 << j.l1,
            1 << j.l2,
            1 << j.l3,
            s1,
            s2,
            b3,
            PARAMS / 8,
            beta / 8,
            columns as u32,
            b,
            plane,
            start,
            pass,
        ]
    };
    dispatch_2d(
        &gpu,
        device::W0_PROJECTION,
        &projection(0),
        (count - columns) as u32 / 2,
    );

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
    gpu.barrier();
    dispatch_2d(
        &gpu,
        device::W0_PROJECTION,
        &projection(1),
        plane.div_ceil(4),
    );
    let pair = rounds(&mut gpu, [b, 0], 1, n as u32, bind)?;
    finish(&mut gpu, &rows, pair[0])
}

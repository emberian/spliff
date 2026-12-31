use super::{
    blocks::{Activation, Block, BlockShape, Fields},
    catalog::Catalog,
    *,
};
use crate::Row;
use rayon::prelude::*;
use std::{io::Read, sync::Arc};

pub(super) struct Capture<'a> {
    pub root: &'a Path,
    pub pos: usize,
    pub layer: usize,
}

pub(super) use crate::zkml_and_contracts::Decision as Route;

pub(super) fn tokens(root: &Path) -> Result<Vec<u32>> {
    let mut data = Vec::with_capacity(513);
    File::open(root.join("trace/0-tokens"))?
        .take(513)
        .read_to_end(&mut data)?;
    if data.is_empty() || data.len() > 512 || data.len() % 4 != 0 {
        return Err("invalid token list".into());
    }
    let ids: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    if ids.iter().any(|&x| x >= 248320) {
        return Err("token outside vocabulary".into());
    }
    Ok(ids)
}

impl Capture<'_> {
    fn file(&self, name: &str, n: usize) -> Result<Vec<u8>> {
        let path = self
            .root
            .join(format!("trace/{}-{name}-{}", self.pos, self.layer));
        let mut data = Vec::with_capacity(n + 1);
        File::open(path)?
            .take(n as u64 + 1)
            .read_to_end(&mut data)?;
        if data.len() != n {
            return Err(format!("bad {name} length").into());
        }
        Ok(data)
    }

    fn floats(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let data = self.file(name, 4 * n)?;
        let a: Vec<_> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        if a.iter().any(|x| !x.is_finite()) {
            return Err(format!("nonfinite {name}").into());
        }
        Ok(a)
    }

    pub fn route(&self) -> Result<Route> {
        let raw = self.file("ffn_moe_topk", 4 * ACTIVE)?;
        let mut ids = [0; ACTIVE];
        for (dst, &word) in ids.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = u8::try_from(u32::from_le_bytes(word))?;
        }
        Route::parse(&self.file("ffn_moe_probs", 4 * EXPERTS)?, &ids)
    }

    pub fn inputs(&self) -> Result<Inputs> {
        let parse = |raw: &[u8], shared| -> Result<Arc<[Activation]>> {
            Ok(raw
                .chunks_exact(if shared { 34 } else { 292 })
                .map(|b| Activation::parse(b, shared))
                .collect::<Result<Vec<_>>>()?
                .into())
        };
        let mut down = self
            .file("downk", 584 * ACTIVE)?
            .chunks_exact(584)
            .map(|raw| parse(raw, false))
            .collect::<Result<Vec<_>>>()?;
        down.push(parse(&self.file("down8", 34 * 16)?, true)?);
        Ok(Inputs {
            routed: parse(&self.file("xk", 292 * 8)?, false)?,
            shared: parse(&self.file("x8", 34 * 64)?, true)?,
            down,
        })
    }
}

pub(super) struct Inputs {
    routed: Arc<[Activation]>,
    shared: Arc<[Activation]>,
    down: Vec<Arc<[Activation]>>,
}

impl Inputs {
    pub fn get(&self, slot: usize, down: bool) -> &Arc<[Activation]> {
        if down {
            &self.down[slot]
        } else if slot == ACTIVE {
            &self.shared
        } else {
            &self.routed
        }
    }
}

pub(super) struct Matrix {
    pub raw: Vec<u8>,
    pub x: Arc<[Activation]>,
    pub source: usize,
    pub inputs: usize,
}

/// Pack eight small unsigned values in one write. GGML group boundaries
/// are multiples of eight even for the 5- and 6-bit fields.
#[inline]
fn pack<const B: usize>(r: &mut Row, src: &[u8]) {
    for chunk in src.as_chunks::<8>().0 {
        let mut word = 0;
        for (i, &x) in chunk.iter().enumerate() {
            word |= u64::from(x) << (B * i);
        }
        r.put(word, B * 8);
    }
}

/// Emit four full-width products per write. The accumulator uses the same
/// decoded integers as the hints but stays signed throughout.
#[inline]
fn products<const B: usize>(r: &mut Row, qs: &[u8], xs: &[i8], offset: i32) -> i32 {
    let mut sum = 0;
    for (q, x) in qs.as_chunks::<4>().0.iter().zip(xs.as_chunks::<4>().0) {
        let mut word = 0;
        for i in 0..4 {
            let p = u64::from(q[i]) * u64::from(x[i] as u8 ^ 128);
            word |= p << (i * (B + 8));
            sum += (i32::from(q[i]) - offset) * i32::from(x[i]);
        }
        r.put(word, (B + 8) * 4);
    }
    sum
}

#[inline]
fn encode<const B: usize>(
    kind: Kind,
    matrix: &Matrix,
    index: usize,
    coeff: &mut [u64],
    outputs: &mut [u8],
    data: &mut [u64],
) -> usize {
    let (n, size) = kind.layout();
    let shape = BlockShape::for_kind(kind);
    let parts = matrix.inputs / n;
    let part = index % parts;
    let channels = 1024 / n;
    let first = index / parts * channels;
    let mut fields = Row {
        data: coeff,
        pos: 0,
    };
    // Whole-word sections allow independent, forward-only writers.
    let prefix = n / 8 + fields.data.len();
    let aux = prefix + 1024 * (B + 8) / 64;
    let (main, extra) = data.split_at_mut(aux.min(data.len()));
    let mut hints = Row {
        data: extra,
        pos: 0,
    };
    let mut mul = Row { data: main, pos: 0 };
    let activation = matrix.x.get(part);
    if let Some(a) = activation {
        for &bytes in a.x().as_chunks::<8>().0 {
            mul.put(u64::from_le_bytes(bytes.map(|v| v as u8 ^ 128)), 64);
        }
        mul.pos = prefix * 64;
        if shape.has_min() {
            for sum in a.sums {
                hints.put((sum + 4096) as u64, 13);
            }
        }
    }
    let len = n / shape.groups.max(1);
    for j in 0..channels {
        let at = ((first + j) * parts + part) * size;
        let block = Fields::decode(kind, &matrix.raw[at..at + size]);
        pack::<B>(&mut fields, &block.q[..n]);
        if shape.scale_bits == 8 {
            pack::<8>(&mut fields, &block.scales);
        } else if shape.groups > 0 {
            pack::<6>(&mut fields, &block.scales[..8]);
        }
        if shape.has_min() {
            pack::<6>(&mut fields, &block.min);
        }
        let Some(a) = activation else { continue };
        let mut acc = 0;
        let mut min = 0;
        for g in 0..shape.groups.max(1) {
            let range = g * len..(g + 1) * len;
            let dot = products::<B>(
                &mut mul,
                &block.q[range.clone()],
                &a.x()[range],
                shape.q_offset,
            );
            if shape.groups == 0 {
                acc = dot;
                break;
            }
            let s = i32::from(block.scales[g]);
            let u = dot + shape.center;
            hints.put(u as u64, shape.u_bits);
            hints.put((s * u) as u64, shape.scale_bits + shape.u_bits);
            acc += (s - shape.scale_offset) * dot;
            if shape.has_min() {
                let m = i32::from(block.min[g]);
                hints.put((m * (a.sums[g] + 4096)) as u64, 19);
                min += m * a.sums[g];
            }
        }
        let start = j * if shape.has_min() { 8 } else { 4 };
        outputs[start..start + 4].copy_from_slice(&acc.to_le_bytes());
        if shape.has_min() {
            outputs[start + 4..start + 8].copy_from_slice(&min.to_le_bytes());
        }
    }
    assert_eq!(fields.pos, fields.data.len() * 64);
    if activation.is_some() {
        assert_eq!(mul.pos, aux * 64);
        mul.data[n / 8..prefix].copy_from_slice(fields.data);
        return mul.pos + hints.pos;
    }
    0
}

/// Convert 32 rows at a time, including an incomplete final tile. A pair of
/// tiles forms the low and high lanes consumed by Planes::copy_groups.
fn transpose_tile(rows: &[u64], words: usize, planes: &mut [u64], shift: usize) {
    for (i, dst) in planes.chunks_mut(64).enumerate() {
        let mut lo = [0; 32];
        let mut hi = [0; 32];
        for (lane, row) in rows.chunks_exact(words).enumerate() {
            lo[lane] = row[i] as u32;
            hi[lane] = (row[i] >> 32) as u32;
        }
        for (out, bits) in dst.chunks_mut(32).zip([&mut lo, &mut hi]) {
            spliff_core::srel::transpose32(bits);
            for (plane, &mask) in out.iter_mut().zip(bits.iter()) {
                *plane |= u64::from(mask) << shift;
            }
        }
    }
}

pub(super) fn project(
    kind: Kind,
    matrices: &[Matrix],
    spec: &spliff_core::TableSpec,
    rows: usize,
    bits: u8,
    live: bool,
) -> (Vec<u8>, zeroize::Zeroizing<Vec<u64>>, Vec<Vec<i64>>) {
    let (n, size) = kind.layout();
    let shape = BlockShape::for_kind(kind);
    let coeff_bits = (1024 / n) * shape.coeff_bits(n);
    assert_eq!(coeff_bits % 64, 0);
    let cols = coeff_bits / 64;
    let width = spec.num_hints as usize;
    let words = width.div_ceil(64);
    let bytes = spec.public_ties as usize / 8;
    let per_matrix = rows / matrices.len();
    // All three projection shapes contain the same number of weights.
    assert!(matrices
        .iter()
        .all(|m| m.raw.len() == size * (1024 / n) * per_matrix));
    let mut coeff = vec![0; rows * cols];
    let mut values = vec![0; if live { rows * bytes } else { 0 }];
    let mut planes =
        zeroize::Zeroizing::new(vec![0; if live { rows.div_ceil(64) * width } else { 0 }]);
    let emit = |i: usize, fields: &mut [u64], out: &mut [u8], hints: &mut [u64]| {
        let m = &matrices[i / per_matrix];
        let j = i % per_matrix;
        match kind {
            Kind::Q4 => encode::<4>(kind, m, j, fields, out, hints),
            Kind::Q5 => encode::<5>(kind, m, j, fields, out, hints),
            Kind::Q6 => encode::<6>(kind, m, j, fields, out, hints),
            Kind::Iq4Xs => encode::<8>(Kind::Iq4Xs, m, j, fields, out, hints),
            Kind::Q8 => encode::<8>(Kind::Q8, m, j, fields, out, hints),
            _ => unreachable!(),
        }
    };
    if live {
        coeff
            .par_chunks_mut(64 * cols)
            .zip_eq(values.par_chunks_mut(64 * bytes))
            .zip_eq(planes.par_chunks_exact_mut(width))
            .enumerate()
            .for_each(|(group, ((fields, out), dst))| {
                // IQ4_XS is widest at 28,288 hint bits plus the address.
                const MAX_WORDS: usize = (28_288usize + 2 * 15).div_ceil(64);
                let mut tile = [0u64; 32 * MAX_WORDS];
                for (half, field) in fields.chunks_mut(32 * cols).enumerate() {
                    let count = field.len() / cols;
                    let batch = &mut tile[..count * words];
                    if half != 0 {
                        batch.fill(0);
                    }
                    for (lane, (f, h)) in field
                        .chunks_exact_mut(cols)
                        .zip(batch.chunks_exact_mut(words))
                        .enumerate()
                    {
                        let j = half * 32 + lane;
                        let i = group * 64 + j;
                        let pos = emit(i, f, &mut out[j * bytes..][..bytes], h);
                        let mut r = Row { data: h, pos };
                        r.pointer(i as u64, bits);
                        assert_eq!(r.pos, width);
                    }
                    transpose_tile(batch, words, dst, half * 32);
                }
            });
    } else {
        coeff
            .par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(i, f)| {
                emit(i, f, &mut [], &mut []);
            });
    }
    // Read adjacent words together when converting rows to Shout columns.
    let mut value_cols = vec![vec![0i64; 1 << bits]; 2 * cols];
    value_cols
        .par_chunks_mut(16)
        .enumerate()
        .for_each(|(j, group)| {
            for (i, row) in coeff.chunks_exact(cols).enumerate() {
                for (pair, &word) in group.chunks_exact_mut(2).zip(&row[8 * j..]) {
                    pair[0][i] = i64::from(word as u32);
                    pair[1][i] = (word >> 32) as i64;
                }
            }
        });
    (values, planes, value_cols)
}

fn difference(a: f32, b: f32) -> Result<f32> {
    let e = (a - b).abs();
    if !e.is_finite() || e > 0.0001 * (1. + b.abs()) {
        return Err(format!("projection mismatch: {a} vs {b}").into());
    }
    Ok(e)
}

// Audit the x86 ggml activation conversion separately from the integers.
// Q8_K uses the first signed absolute maximum, Q8_0 stores its positive
// scale rounded to FP16. The bytes use the unrounded reciprocal in both.
fn check_activation(blocks: &[Activation], input: &[f32], shared: bool) -> Result<()> {
    let n = if shared { 32 } else { 256 };
    if input.len() != blocks.len() * n {
        return Err("activation length".into());
    }
    for (block, values) in blocks.iter().zip(input.chunks_exact(n)) {
        let peak = values
            .iter()
            .copied()
            .fold(0f32, |v, x| if x.abs() > v.abs() { x } else { v });
        let inv = if peak == 0. {
            0.
        } else if shared {
            127. / peak.abs()
        } else {
            -127. / peak
        };
        let scale = if peak == 0. {
            0.
        } else if shared {
            let d = peak.abs() / 127.;
            let step = 2f32.powi((i32::try_from(d.to_bits() >> 23).expect("float exponent") - 127 - 10).max(-24));
            (d / step).round_ties_even() * step
        } else {
            1. / inv
        };
        if !inv.is_finite()
            || scale != block.d
            || block
                .x()
                .iter()
                .zip(values)
                .any(|(&q, &x)| q != (x * inv).round_ties_even() as i8)
        {
            return Err("activation bytes differ from ggml conversion".into());
        }
    }
    Ok(())
}

// The router and the scalar shared gate are plain F32 matrices in this
// file. Check those logits, the softmax and renormalization in the audit.
fn check_router(
    c: &Capture<'_>,
    model: &Model,
    r: &Route,
    weights: &[f32],
    x: &Inputs,
) -> Result<f32> {
    let input = c.floats("ffn_input", 2048)?;
    check_activation(&x.routed, &input, false)?;
    check_activation(&x.shared, &input, true)?;
    let logits = c.floats("ffn_moe_logits", EXPERTS)?;
    let gate = c.floats("shared_expert_gate", 1)?;
    for (tensor, expected) in [
        ("ffn_gate_inp", logits.as_slice()),
        ("ffn_gate_inp_shexp", gate.as_slice()),
    ] {
        let name = format!("blk.{}.{tensor}.weight", c.layer);
        let t = model.tensors.get(&name).ok_or("missing gate")?;
        if t.shard != 0 || t.kind != Kind::F32 || t.bytes != expected.len() * 8192 {
            return Err("unexpected router shape".into());
        }
        let mut f = File::open(&model.paths[0])?;
        f.seek(SeekFrom::Start(t.offset))?;
        let mut raw = vec![0; t.bytes];
        f.read_exact(&mut raw)?;
        for (row, &target) in raw.chunks_exact(8192).zip(expected) {
            let y: f64 = row
                .as_chunks::<4>()
                .0
                .iter()
                .zip(&input)
                .map(|(&a, &x)| f64::from(f32::from_le_bytes(a)) * f64::from(x))
                .sum();
            difference(y as f32, target)?;
        }
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits.iter().map(|l| (l - max).exp()).sum();
    for (logit, p) in logits.iter().zip(r.scores) {
        difference((logit - max).exp() / z, f32::from_bits(p))?;
    }
    let selected = r.ids.map(|i| f32::from_bits(r.scores[usize::from(i)]));
    let total = selected.iter().sum::<f32>();
    for (p, &weight) in selected.iter().zip(weights) {
        difference(p / total, weight)?;
    }
    Ok(gate[0])
}

fn check(c: &Capture<'_>, model: &Model, catalog: &Catalog) -> Result<f32> {
    let r = c.route()?;
    let mut err = 0f32;
    let mut combined = vec![0f32; 2048];
    let weights = c.floats("ffn_moe_weights_norm", 8)?;
    let inputs = c.inputs()?;
    let gate = check_router(c, model, &r, &weights, &inputs)?;
    let routed = [
        c.floats("ffn_moe_gate", 512 * ACTIVE)?,
        c.floats("ffn_moe_up", 512 * ACTIVE)?,
        c.floats("ffn_moe_down", 2048 * ACTIVE)?,
    ];
    let shared_values = [
        c.floats("ffn_gate", 512)?,
        c.floats("ffn_up", 512)?,
        c.floats("ffn_shexp", 2048)?,
    ];
    let sw = c.floats("ffn_moe_swiglu", 512 * ACTIVE)?;
    let shared_sw = c.floats("ffn_swiglu", 512)?;
    for slot in 0..=ACTIVE {
        let shared = slot == ACTIVE;
        let id = if shared { SHARED } else { r.ids[slot] as usize };
        let mut values: [&[f32]; 3] = [&[]; 3];
        for proj in 0..3 {
            let (kind, raw) = catalog.read(model, c.layer, id, proj)?;
            let x = inputs.get(slot, proj == 2);
            let width = x.len() * kind.layout().1;
            let n = if proj == 2 { 2048 } else { 512 };
            let name = PROJECTIONS[proj];
            let expected = if shared {
                &shared_values[proj]
            } else {
                &routed[proj]
            };
            let first = if shared { 0 } else { slot * n };
            if raw.len() != width * n {
                return Err("activation width".into());
            }
            for (i, row) in raw.chunks_exact(width).enumerate() {
                let y: f32 = row
                    .chunks_exact(kind.layout().1)
                    .zip(x.iter())
                    .map(|(b, a)| Block::decode(kind, b).scaled(a))
                    .sum();
                err = err.max(
                    difference(y, expected[first + i])
                        .map_err(|e| format!("{} {id} {name}[{i}]: {e}", c.layer))?,
                );
            }
            values[proj] = &expected[first..first + n];
        }
        let (sw, weight) = if shared {
            (shared_sw.as_slice(), 1. / (1. + (-gate).exp()))
        } else {
            (&sw[slot * 512..][..512], weights[slot])
        };
        check_activation(inputs.get(slot, true), sw, shared)?;
        for ((&g, &u), &s) in values[0].iter().zip(values[1]).zip(sw) {
            difference(g / (1. + (-g).exp()) * u, s)?;
        }
        for (a, &v) in combined.iter_mut().zip(values[2]) {
            *a += weight * v;
        }
    }
    for (a, b) in combined.into_iter().zip(c.floats("ffn_out", 2048)?) {
        difference(a, b)?;
    }
    Ok(err)
}

/// Compare all active dot products with the independent ggml capture.
/// This floating-point audit is deliberately outside the integer claim.
pub fn audit(root: &Path) -> Result<()> {
    let m = Model::open(root)?;
    let k = Catalog::load(root)?;
    let ids = tokens(root)?;
    let n = ids.len() * LAYERS;
    let errors = (0..n)
        .into_par_iter()
        .map(|i| {
            check(
                &Capture {
                    root,
                    pos: i / LAYERS,
                    layer: i % LAYERS,
                },
                &m,
                &k,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    println!(
        "tokens {ids:?}, {n} routes, {} projections, max absolute projection error {:.9}",
        n * 27,
        errors.into_iter().fold(0f32, f32::max)
    );
    Ok(())
}

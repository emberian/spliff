use super::{
    blocks::{Activation, Block},
    catalog::Catalog,
    *,
};
use rayon::prelude::*;
use std::io::Read;

pub(super) struct Capture<'a> {
    pub root: &'a Path,
    pub pos: usize,
    pub layer: usize,
}

#[derive(Clone)]
pub(super) struct Route {
    pub ids: [u8; ACTIVE],
    pub scores: [u32; EXPERTS],
}

pub(super) fn tokens(root: &Path) -> Result<Vec<u32>> {
    let data = fs::read(root.join("trace/0-tokens"))?;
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
        let mut data = vec![];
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
        let p = self.floats("ffn_moe_probs", EXPERTS)?;
        if p.iter().any(|&x| x.to_bits() > 1f32.to_bits()) {
            return Err("router probability range".into());
        }
        let mut ids: [u8; EXPERTS] = std::array::from_fn(|i| i as u8);
        ids.sort_by_key(|&i| std::cmp::Reverse(p[i as usize].to_bits()));
        let ids: [u8; 8] = ids[..8].try_into()?;
        if self.file("ffn_moe_topk", 32)? != ids.map(|i| u32::from(i).to_le_bytes()).as_flattened()
        {
            return Err("incorrect top eight".into());
        }
        Ok(Route {
            ids,
            scores: std::array::from_fn(|i| p[i].to_bits()),
        })
    }

    pub fn inputs(&self, slot: usize, down: bool) -> Result<Vec<Activation>> {
        let shared = slot == ACTIVE;
        let (name, len, part) = match (shared, down) {
            (false, false) => ("xk", 292 * 8, 292),
            (true, false) => ("x8", 34 * 64, 34),
            (false, true) => ("downk", 292 * 2 * 8, 292),
            (true, true) => ("down8", 34 * 16, 34),
        };
        let data = self.file(name, len)?;
        let bytes = if down && !shared {
            &data[slot * 584..][..584]
        } else {
            &data
        };
        bytes
            .chunks_exact(part)
            .map(|b| Activation::parse(b, shared))
            .collect()
    }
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
            let step = 2f32.powi(((d.to_bits() >> 23) as i32 - 127 - 10).max(-24));
            (d / step).round_ties_even() * step
        } else {
            1. / inv
        };
        if scale != block.d
            || block
                .x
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
fn check_router(c: &Capture<'_>, model: &Model, r: &Route, weights: &[f32]) -> Result<()> {
    let input = c.floats("ffn_input", 2048)?;
    check_activation(&c.inputs(0, false)?, &input, false)?;
    check_activation(&c.inputs(ACTIVE, false)?, &input, true)?;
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
    Ok(())
}

fn check(c: &Capture<'_>, model: &Model, catalog: &Catalog) -> Result<f32> {
    let r = c.route()?;
    let mut err = 0f32;
    let mut combined = vec![0f32; 2048];
    let weights = c.floats("ffn_moe_weights_norm", 8)?;
    check_router(c, model, &r, &weights)?;
    for slot in 0..=ACTIVE {
        let shared = slot == ACTIVE;
        let id = if shared { SHARED } else { r.ids[slot] as usize };
        let mut values = vec![];
        for proj in 0..3 {
            let (kind, raw) = catalog.read(model, c.layer, id, proj)?;
            let x = c.inputs(slot, proj == 2)?;
            let width = x.len() * kind.layout().1;
            let n = if proj == 2 { 2048 } else { 512 };
            let name = match (shared, proj) {
                (true, 2) => "ffn_shexp".to_owned(),
                (true, _) => format!("ffn_{}", PROJECTIONS[proj]),
                _ => format!("ffn_moe_{}", PROJECTIONS[proj]),
            };
            let expected = c.floats(&name, if shared { n } else { n * ACTIVE })?;
            let first = if shared { 0 } else { slot * n };
            if raw.len() != width * n {
                return Err("activation width".into());
            }
            for (i, row) in raw.chunks_exact(width).enumerate() {
                let y: f32 = row
                    .chunks_exact(kind.layout().1)
                    .zip(&x)
                    .map(|(b, a)| Block::decode(kind, b).scaled(a))
                    .sum();
                err = err.max(
                    difference(y, expected[first + i])
                        .map_err(|e| format!("{} {id} {name}[{i}]: {e}", c.layer))?,
                );
            }
            values.push(expected[first..first + n].to_vec());
        }
        let (sw, weight) = if shared {
            let g = c.floats("shared_expert_gate", 1)?[0];
            (c.floats("ffn_swiglu", 512)?, 1. / (1. + (-g).exp()))
        } else {
            let sw = c.floats("ffn_moe_swiglu", 512 * ACTIVE)?;
            (sw[slot * 512..][..512].to_vec(), weights[slot])
        };
        check_activation(&c.inputs(slot, true)?, &sw, shared)?;
        for ((&g, &u), s) in values[0].iter().zip(&values[1]).zip(sw) {
            difference(g / (1. + (-g).exp()) * u, s)?;
        }
        for (a, &v) in combined.iter_mut().zip(&values[2]) {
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

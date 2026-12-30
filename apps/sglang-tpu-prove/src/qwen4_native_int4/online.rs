//! Selected-tensor authentication, integer Freivalds and private execution.
//! Neither scope treats a legacy model image as a native setup key.
use crate::{
    descriptor::{self, Projection, TracePlan},
    hash,
    integer::{cutoff, greedy, lookup, rms},
    model::*,
    request,
    setup::unpack,
    Digest, Result,
};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    fs::{self, File},
    os::unix::fs::FileExt,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

struct Source<'a> {
    catalog: &'a Catalog,
    root: &'a Path,
    offsets: HashMap<String, (usize, u64, usize)>,
    blob: Option<File>,
    checkpoint: Option<crate::checkpoint::Checkpoint>,
    read: AtomicU64,
}
impl<'a> Source<'a> {
    fn new(catalog: &'a Catalog, root: &'a Path) -> Result<Self> {
        let mut offsets = HashMap::new();
        let mut offset = 0;
        for (j, p) in catalog.scope.parts().into_iter().enumerate() {
            let size = p.bytes / experts(&p);
            offsets.insert(p.name, (j, offset, size));
            offset += p.bytes as u64;
        }
        let blob = if root.is_file() {
            let f = File::open(root)?;
            if f.metadata()?.len() != offset {
                return Err("model stream length".into());
            }
            Some(f)
        } else {
            None
        };
        let checkpoint = crate::checkpoint::Checkpoint::detect(root, catalog.scope)?;
        Ok(Self {
            catalog,
            root,
            offsets,
            blob,
            checkpoint,
            read: AtomicU64::new(0),
        })
    }
    fn get(&self, name: &str, e: usize) -> Result<Vec<u8>> {
        let &(j, offset, size) = self.offsets.get(name).ok_or("tensor name")?;
        let records = &self.catalog.records[j];
        let expected = records.get(e).ok_or("expert ID")?[0];
        let mut buf = vec![0; size];
        let local = (e * size) as u64;
        if let Some(f) = &self.blob {
            f.read_exact_at(&mut buf, offset + local)?
        } else if self.catalog.scope == Scope::Layer31
            && name.starts_with("rows")
            && !self.root.join(name).exists()
        {
            buf = crate::setup::gather_rows(self.root, name)?;
        } else {
            let f = File::open(self.root.join(name))?;
            if f.metadata()?.len() != (size * records.len()) as u64 {
                return Err("changed tensor length".into());
            }
            f.read_exact_at(&mut buf, local)?;
        }
        if *blake3::hash(&buf).as_bytes() != expected {
            return Err(format!("changed tensor {name}, expert {e}").into());
        }
        self.read.fetch_add(size as u64, Ordering::Relaxed);
        Ok(buf)
    }
    fn matrix(&self, name: &str, e: usize) -> Result<(Vec<i8>, Vec<f32>)> {
        let expert = name.contains(".mlp.experts.");
        let key = if expert {
            name.to_string()
        } else {
            format!("{name}.weight")
        };
        let sk = format!("{key}.scale");
        let (data, scale) = if let Some(raw) = &self.checkpoint {
            let (j, _, size) = self.offsets[&key];
            let mut scales = Vec::new();
            let data = raw.read_rows(&key, e * size, size, &mut scales)?;
            if self.catalog.records[j][e][0] != *blake3::hash(&data).as_bytes()
                || self.catalog.records[self.offsets[&sk].0][e][0]
                    != *blake3::hash(&scales).as_bytes()
            {
                return Err("requantized tensor disagrees with setup".into());
            }
            self.read
                .fetch_add((size + scales.len()) as u64, Ordering::Relaxed);
            (data, scales)
        } else {
            (self.get(&key, e)?, self.get(&sk, e)?)
        };
        let w = unpack(&data, if expert { 4 } else { 8 });
        let scale = floats(&scale)?;
        Ok((w, scale))
    }
}
fn floats(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err("unaligned floats".into());
    }
    let v: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite trace".into());
    }
    Ok(v)
}
fn dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}
fn mm(w: &[i8], width: usize, x: &[i8]) -> Vec<i32> {
    x.chunks_exact(width)
        .flat_map(|q| w.chunks_exact(width).map(move |row| dot(row, q)))
        .collect()
}
fn ints(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// 18 independent signed-byte rows after the trace has been fixed.
// Accumulate in slabs so the vocabulary contraction is exact in i32.
fn freivalds(
    seed: &Digest,
    name: &str,
    e: usize,
    w: &[i8],
    width: usize,
    x: &[i8],
    y: &[i32],
) -> Result<()> {
    if width == 0
        || width > 8192
        || w.is_empty()
        || !w.len().is_multiple_of(width)
        || x.is_empty()
        || !x.len().is_multiple_of(width)
    {
        return Err("matrix width".into());
    }
    let rows = w.len() / width;
    if rows > 248320 || y.len() != rows * (x.len() / width) {
        return Err("matrix rows".into());
    }
    let mut h = blake3::Hasher::new_keyed(seed);
    h.update(name.as_bytes()).update(&[e as u8]);
    let mut random = vec![0; 18 * rows];
    h.finalize_xof().fill(&mut random);
    let mut rw = vec![0i64; width];
    let mut tmp = vec![0i32; width];
    for r in random.chunks_exact(rows) {
        rw.fill(0);
        for (ws, rs) in w.chunks(width * 32768).zip(r.chunks(32768)) {
            tmp.fill(0);
            for (row, &v) in ws.chunks_exact(width).zip(rs) {
                let a = i32::from(v as i8);
                for (c, &b) in tmp.iter_mut().zip(row) {
                    *c += a * i32::from(b)
                }
            }
            for (s, &v) in rw.iter_mut().zip(&tmp) {
                *s += i64::from(v)
            }
        }
        for (q, out) in x.chunks_exact(width).zip(y.chunks_exact(rows)) {
            let lhs = r
                .iter()
                .zip(out)
                .map(|(&v, &a)| i64::from(v as i8) * i64::from(a))
                .sum::<i64>();
            let rhs = rw
                .iter()
                .zip(q)
                .map(|(&a, &b)| a * i64::from(b))
                .sum::<i64>();
            if lhs != rhs {
                return Err(format!("Freivalds mismatch in {name}, expert {e}").into());
            }
        }
    }
    Ok(())
}

pub struct Witness {
    pub schedule: Vec<u8>,
    pub bytes: Vec<u8>,
    pub weight_bytes: u64,
    pub matrices: usize,
}
fn selected(ids: &[u8]) -> Vec<(usize, Vec<usize>)> {
    let mut lists = vec![vec![]; 256];
    for (i, &e) in ids.iter().enumerate() {
        lists[e as usize].push(i)
    }
    lists
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

// A measured operator slice. Inputs are the 64 checkpoint embedding rows,
// not the output streams of layer 30. Do not infer a full-model schedule.
fn slice(src: &Source, req: &[u8], root: &Digest) -> Result<Witness> {
    let input = unpack(&src.get("rows", 0)?, 8);
    let scales = floats(&src.get("rows.scale", 0)?)?;
    let (gate, gw) = src.matrix("layers.31.mlp.gate", 0)?;
    let products = mm(&gate, 2048, &input);
    let mut bytes = ints(&products);
    let seed = hash("slice gate", &[root, req, &bytes]);
    freivalds(&seed, "gate", 0, &gate, 2048, &input, &products)?;
    bytes.extend(input.iter().map(|&b| b as u8));
    let mut schedule = Vec::new();
    for (i, y) in products.chunks_exact(256).enumerate() {
        let scores: Vec<_> = y
            .iter()
            .zip(&gw)
            .map(|(&a, &b)| a as f32 * b * scales[i])
            .collect();
        let mut order: Vec<u8> = (0..=255).collect();
        order.sort_by(|&a, &b| {
            scores[b as usize]
                .partial_cmp(&scores[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        bytes.extend(cutoff(&scores, &order[..8])?);
        schedule.extend(&order[..8]);
    }
    let jobs = selected(&schedule);
    let rows: Vec<_> = jobs
        .par_iter()
        .map(|(e, idx)| -> Result<_> {
            let q: Vec<_> = idx
                .iter()
                .flat_map(|i| {
                    let a = (i / 8) * 2048;
                    &input[a..a + 2048]
                })
                .copied()
                .collect();
            let gu = "layers.31.mlp.experts.gate_up_proj";
            let down = "layers.31.mlp.experts.down_proj";
            let (w, s) = src.matrix(gu, *e)?;
            let y = mm(&w, 2048, &q);
            let mut raw = ints(&y);
            let seed = hash("slice gate up", &[root, req, &raw]);
            freivalds(&seed, gu, *e, &w, 2048, &q, &y)?;
            let mut hidden = Vec::with_capacity(idx.len() * 512);
            for (t, vals) in y.chunks_exact(1024).enumerate() {
                let scale = scales[idx[t] / 8];
                let quant = |j: usize| {
                    (16. * vals[j] as f32 * s[j] * scale)
                        .round()
                        .clamp(-128., 127.) as i8
                };
                let z: Vec<_> = (0..512)
                    .map(|j| {
                        let a = lookup(quant(j), true);
                        ((a * i32::from(quant(j + 512)) + 8) >> 4).clamp(-128, 127) as i8
                    })
                    .collect();
                hidden.extend(rms(&z)?);
            }
            let (w, _) = src.matrix(down, *e)?;
            let y = mm(&w, 512, &hidden);
            raw.extend(hidden.iter().map(|&b| b as u8));
            raw.extend(ints(&y));
            let seed = hash("slice down", &[root, req, &raw]);
            freivalds(&seed, down, *e, &w, 512, &hidden, &y)?;
            Ok(raw)
        })
        .collect::<Result<_>>()?;
    for row in rows {
        bytes.extend(row)
    }
    Ok(Witness {
        schedule,
        bytes,
        weight_bytes: src.read.load(Ordering::Relaxed),
        matrices: 1 + jobs.len() * 2,
    })
}

fn field(raw: &[u8], at: u64, len: usize) -> &[u8] {
    &raw[at as usize..at as usize + len]
}
fn copies(plan: &TracePlan, raw: &[u8]) -> Result<()> {
    let mut pos = 0;
    for layer in 0..40 {
        let edge = |from: usize, to: usize| -> Result<()> {
            let p = &plan.projections[from];
            let q = &plan.projections[to];
            let ranks = if q.experts == 1 { 1 } else { 8 };
            let width = p.width as usize;
            if p.width != q.width
                || field(raw, p.input_scales, 256) != field(raw, q.input_scales, 256)
            {
                return Err("inconsistent input scales".into());
            }
            for t in 0..64 {
                let src = field(raw, p.inputs + (t * width) as u64, width);
                for r in 0..ranks {
                    if src != field(raw, q.inputs + ((t * ranks + r) * width) as u64, width) {
                        return Err("projection input fan-out".into());
                    }
                }
            }
            Ok(())
        };
        if layer == 1 {
            edge(pos, pos + 1)?;
            pos += 2
        }
        for (a, b) in [
            (0, 2),
            (3, 4),
            (3, 5),
            (3, 6),
            (8, 10),
            (11, 12),
            (11, 14),
            (11, 15),
            (11, 17),
        ] {
            edge(pos + a, pos + b)?
        }
        pos += 18;
    }
    Ok(())
}
fn projection(
    src: &Source,
    raw: &[u8],
    seed: &Digest,
    p: &Projection,
    e: usize,
    idx: &[usize],
    scores: u64,
) -> Result<()> {
    let (w, s) = src.matrix(&p.name, e)?;
    let width = p.width as usize;
    let rows = p.rows as usize;
    let mut x = Vec::with_capacity(idx.len() * width);
    let mut y = Vec::with_capacity(idx.len() * rows);
    for &i in idx {
        x.extend(
            field(raw, p.inputs + (i * width) as u64, width)
                .iter()
                .map(|&z| z.wrapping_sub(128) as i8),
        );
        y.extend(
            field(raw, p.products + (4 * i * rows) as u64, 4 * rows)
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap())),
        );
    }
    let n = if p.name.ends_with("experts.down_proj") {
        512
    } else {
        64
    };
    let xs = floats(field(raw, p.input_scales, 4 * n))?;
    if xs.iter().any(|&v| v <= 0.) {
        return Err("nonpositive projection scale".into());
    }
    if p.name == "lm_head" {
        for (i, &scale) in xs.iter().enumerate().take(63).skip(47) {
            let values = field(raw, scores + ((i - 47) * rows * 4) as u64, rows * 4);
            for (j, b) in values.chunks_exact(4).enumerate() {
                let expected = (y[i * rows + j] as f32 * s[j]) * scale;
                if b != expected.to_le_bytes() {
                    return Err("lm_head dequantization".into());
                }
            }
        }
    }
    freivalds(seed, &p.name, e, &w, width, &x, &y)
}
fn full(src: &Source, req: &[u8], root: &Digest, trace: &Path) -> Result<Witness> {
    let ids = request(req)?;
    let plan = descriptor::geometry(&descriptor::layout()).trace;
    use std::io::Read;
    let mut file: Box<dyn Read> = if trace == Path::new("-") {
        Box::new(std::io::stdin().lock())
    } else {
        let f = File::open(trace)?;
        if f.metadata()?.len() != plan.bytes {
            return Err("wrong Q4ROWS01 length".into());
        }
        Box::new(f)
    };
    let mut raw = vec![0; plan.bytes as usize];
    file.read_exact(&mut raw)?;
    if file.read(&mut [0])? != 0 {
        return Err("trailing Q4ROWS01 bytes".into());
    }
    for (at, header) in &plan.headers {
        if field(&raw, *at, header.len()) != header {
            return Err("trace header mismatch".into());
        }
    }
    copies(&plan, &raw)?;
    let mut schedule = vec![];
    let mut masks = vec![];
    for router in &plan.routers {
        let scores = floats(field(&raw, router.probabilities, 64 * 256 * 4))?;
        let ranks = field(&raw, router.ranks, 512);
        for (s, r) in scores.chunks_exact(256).zip(ranks.chunks_exact(8)) {
            if s.iter().any(|&v| !(0.0..=1.0).contains(&v))
                || (s.iter().map(|&x| x as f64).sum::<f64>() - 1.).abs() > 0.0001
            {
                return Err("router probabilities".into());
            }
            masks.extend(cutoff(s, r)?);
        }
        schedule.extend(ranks);
    }
    for (i, &id) in ids[48..].iter().enumerate() {
        greedy(
            &floats(field(
                &raw,
                plan.scores + (i * 248320 * 4) as u64,
                248320 * 4,
            ))?,
            id as usize,
        )?;
    }
    for &at in &plan.streams {
        floats(field(&raw, at, 64 * 8192 * 4))?;
    }
    let seed = hash("Freivalds", &[root, req, &raw]);
    let mut jobs = vec![];
    for p in &plan.projections {
        if p.experts == 1 {
            jobs.push((p, 0, (0..64).collect::<Vec<_>>()));
            continue;
        }
        let l = p.name.split('.').nth(1).unwrap().parse::<usize>()?;
        for (e, idx) in selected(&schedule[l * 512..l * 512 + 512]) {
            jobs.push((p, e, idx))
        }
    }
    jobs.par_iter()
        .try_for_each(|(p, e, i)| projection(src, &raw, &seed, p, *e, i, plan.scores))?;
    raw.extend(masks);
    Ok(Witness {
        schedule,
        bytes: raw,
        weight_bytes: src.read.load(Ordering::Relaxed),
        matrices: jobs.len(),
    })
}
pub fn run(
    index: &Catalog,
    model: &Model,
    path: &Path,
    req: &[u8],
    trace: Option<&Path>,
) -> Result<Witness> {
    request(req)?;
    if index.scope == Scope::Layer31 && req != crate::setup::PACKET {
        return Err("layer31 embedding rows require the pinned packet".into());
    }
    if index.model().root != model.root {
        return Err("index disagrees with verification key".into());
    }
    let src = Source::new(index, path)?;
    match (index.scope, trace) {
        (Scope::Layer31, None) => slice(&src, req, &model.root),
        (Scope::Full, Some(file)) => full(&src, req, &model.root, file),
        _ => Err("full scope requires projections, layer31 takes no trace".into()),
    }
}
pub fn load(path: &Path) -> Result<(Catalog, Model)> {
    let catalog = Catalog::parse(&fs::read(path.join("index"))?)?;
    let model = Model::parse(&fs::read(path.join("model"))?)?;
    Ok((catalog, model))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn negative_projection_and_mutations() {
        let w = [-8, 0, 7, -1, 2, -5];
        let q = [4, -2, 5, 127, -128, -99];
        let mut y = mm(&w, 3, &q);
        let check = |v: &[i32]| freivalds(&[23; 32], "a", 255, &w, 3, &q, v);
        check(&y).unwrap();
        y[3] += 1;
        assert!(check(&y).is_err());
        assert!(check(&y[..2]).is_err());
        assert_eq!(
            selected(&[1, 2, 1, 255]),
            vec![(1, vec![0, 2]), (2, vec![1]), (255, vec![3])]
        );
    }
}

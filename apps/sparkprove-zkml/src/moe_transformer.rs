//! Public layout and exact integer inference. The verifier visits the same
//! shapes and indices without constructing a single model tensor.
use crate::{
    kernels::{gemm, gemm_into},
    positive_cone::*,
};
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layers: usize,
    pub d: usize,
    pub heads: usize,
    pub groups: usize,
    pub experts: usize,
    pub k: usize,
    pub vocab: usize,
}
impl Shape {
    pub const SMALL: Self = Self {
        layers: 2,
        d: 16,
        heads: 2,
        groups: 1,
        experts: 4,
        k: 2,
        vocab: 32,
    };
    pub const MATCH: Self = Self {
        layers: 8,
        d: 512,
        heads: 4,
        groups: 2,
        experts: 4,
        k: 1,
        vocab: 512,
    };
    pub fn scaling() -> [Self; 3] {
        [4, 8, 16].map(|experts| Self {
            experts,
            ..Self::MATCH
        })
    }
    /// Dimensions the wire widths of the public graph cover: a 22-bit product
    /// accumulator holds `8 * 128 * 2d` only up to `d = 512`.
    pub fn valid(self) -> bool {
        (1..=64).contains(&self.layers)
            && self.d.is_power_of_two()
            && (16..=512).contains(&self.d)
            && self.heads >= 1
            && self.d.is_multiple_of(self.heads)
            && self.groups >= 1
            && self.heads.is_multiple_of(self.groups)
            && (1..=1024).contains(&self.experts)
            && (1..=self.experts).contains(&self.k)
            && (2..=1 << 20).contains(&self.vocab)
    }
    /// `small`, `matched`, or `layers,d,heads,groups,experts,k,vocab`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "small" => return Some(Self::SMALL),
            "matched" => return Some(Self::MATCH),
            _ => {}
        }
        let v: Vec<usize> = s
            .split(',')
            .map(|a| a.parse().ok())
            .collect::<Option<_>>()?;
        let &[layers, d, heads, groups, experts, k, vocab] = v.as_slice() else {
            return None;
        };
        let sh = Self {
            layers,
            d,
            heads,
            groups,
            experts,
            k,
            vocab,
        };
        sh.valid().then_some(sh)
    }
    /// The shape a model file declares, when it is a valid one with this build's tables.
    pub fn from_header(s: &[u8]) -> Option<Self> {
        let words = s.get(8..36)?;
        let v: Vec<usize> = words
            .chunks_exact(4)
            .map(|a| u32::from_le_bytes(a.try_into().unwrap()) as usize)
            .collect();
        let sh = Self {
            layers: v[0],
            d: v[1],
            heads: v[2],
            groups: v[3],
            experts: v[4],
            k: v[5],
            vocab: v[6],
        };
        (sh.valid() && s.starts_with(&sh.bytes())).then_some(sh)
    }
    pub fn bytes(self) -> Vec<u8> {
        let mut v = b"SPINT4-3".to_vec();
        for a in [
            self.layers,
            self.d,
            self.heads,
            self.groups,
            self.experts,
            self.k,
            self.vocab,
        ] {
            v.extend((a as u32).to_le_bytes());
        }
        let mut h = blake3::Hasher::new();
        for a in EXP_TABLE.into_iter().chain(SILU_TABLE) {
            h.update(&a.to_le_bytes());
        }
        v.extend(h.finalize().as_bytes());
        v
    }
}
pub struct Matrix {
    pub rows: usize,
    pub width: usize,
    pub start: usize,
    pub w: Vec<i8>,
    pub fp: Vec<f32>,
}
pub struct Model {
    pub sh: Shape,
    pub mats: Vec<Matrix>,
    pub h: usize,
    pub k: usize,
}
impl Model {
    pub fn new(sh: Shape, seed: Option<[u8; 32]>) -> Self {
        let d = sh.d;
        let kv = d / sh.heads * sh.groups;
        let mut mats = vec![];
        let mut length = 0;
        let k = d;
        let mut random = seed.map(|s| blake3::Hasher::new_keyed(&s).finalize_xof());
        let mut add = |rows: usize, width: usize| {
            let start = length;
            length += rows.div_ceil(k) * 4 * width;
            let mut w = vec![];
            if let Some(r) = &mut random {
                let mut v = vec![0; rows * width];
                r.fill(&mut v);
                w = v
                    .into_iter()
                    .map(|x| {
                        if x & 15 == 0 && x >= 16 {
                            0
                        } else {
                            (x & 15) as i8 - 8
                        }
                    })
                    .collect();
            }
            let fp = w.iter().map(|&x| x as f32).collect();
            mats.push(Matrix {
                rows,
                width,
                start,
                w,
                fp,
            });
        };
        add(sh.vocab, d);
        for l in 0..sh.layers {
            for out in [d, kv, kv, d] {
                add(out, d);
            }
            let moe = l % 2 == 1;
            if moe {
                add(sh.experts, d);
            }
            let f = if moe { d } else { 2 * d };
            for _ in 0..if moe { 1 + sh.experts } else { 1 } {
                add(f, d);
                add(f, d);
                add(d, f);
            }
        }
        add(sh.vocab, d);
        Self {
            sh,
            mats,
            h: length.next_power_of_two().max(4096),
            k,
        }
    }
    pub fn row(&self, m: &Matrix, o: usize) -> usize {
        (o % self.k) * self.h + m.start + o / self.k * m.width * 4
    }
    pub fn weights(&self) -> Vec<Vec<i64>> {
        let mut cols = vec![vec![0; self.h]; self.k];
        for m in &self.mats {
            for (o, row) in m.w.chunks(m.width).enumerate() {
                let a = self.row(m, o);
                for (j, &x) in row.iter().enumerate() {
                    for b in 0..4 {
                        cols[o % self.k][a % self.h + b * m.width + j] = ((x >> b) & 1) as i64;
                    }
                }
            }
        }
        cols
    }
}
type Routes = Vec<Selection>;
struct Pass<'a> {
    model: &'a Model,
    cone: Cone,
    idx: usize,
    kv: Vec<(Vec<Wire>, Vec<Wire>)>,
    silu: [i32; 256],
    exp: [i32; 256],
}
impl Pass<'_> {
    // For routed matrix banks the public graph contains all possible experts.
    // The product uses x_e = s_e*x. Only the selected sub-batches execute.
    fn mat(&mut self, x: &[Wire], ids: Vec<usize>, route: Option<(&[Routes], usize)>) -> Vec<Wire> {
        let m = &self.model.mats[ids[0]];
        if let Some((routes, slot)) = route {
            let selection = &routes[0][slot];
            if !selection.col.is_empty() {
                return self.factored_mat(x, &ids, selection);
            }
        }
        let n = x.len() / m.width;
        let c = &mut self.cone;
        let mut a = vec![0; m.rows * n];
        let mut inputs = vec![];
        for (e, &id) in ids.iter().enumerate() {
            let w = &self.model.mats[id];
            if c.mode != Mode::Verify && route.is_none() {
                let data: Vec<_> = x.iter().map(|v| v.x as i8).collect();
                gemm_into(&w.w, &w.fp, &data, m.width, &mut a);
            } else if c.mode != Mode::Verify {
                let mut toks = Vec::new();
                let mut data = Vec::new();
                for (t, row) in x.chunks_exact(m.width).enumerate() {
                    if route.is_none_or(|(r, j)| r[t][j].id == e) {
                        toks.push(t);
                        data.extend(row.iter().map(|a| a.x as i8));
                    }
                }
                let y = gemm(&w.w, &w.fp, &data, m.width);
                for (row, t) in y.chunks_exact(m.rows).zip(toks) {
                    a[t * m.rows..(t + 1) * m.rows].copy_from_slice(row);
                }
            }
            if let Some((r, j)) = route {
                if c.active() {
                    let mut col = if c.record() {
                        Vec::with_capacity(x.len())
                    } else {
                        Vec::new()
                    };
                    let app_routed = !cfg!(feature = "external_routed");
                    if c.record() && app_routed {
                        c.begin_routed(r[0][j].row[e], m.width);
                    }
                    for (i, &u) in x.iter().enumerate() {
                        let b = r[i / m.width][j].row[e];
                        let v = c.int(u.x * b.x, 8);
                        if c.record() {
                            c.prod(b, u, 1);
                            c.equation(&[(v, -1)], 0);
                            col.push(v);
                        }
                    }
                    if c.record() {
                        if app_routed {
                            for w in &col {
                                c.cells[w.i as usize].bias = 0;
                            }
                            c.bits = c.bits.next_multiple_of(256);
                        }
                        inputs.push(col);
                    }
                }
            } else if c.record() {
                inputs.push(x.to_vec());
            }
        }
        let out: Vec<_> = a.into_iter().map(|v| c.int(v, 22)).collect();
        if c.record() {
            c.gemms.push(Gemm {
                matrices: ids,
                inputs,
                outputs: out.clone(),
            });
        }
        out
    }
    // The template has a single token. Gate its input once per row,
    // project all columns of the selected row, and gate the outputs by
    // column. Each GEMM still uses its original public matrix indices.
    fn factored_mat(&mut self, x: &[Wire], ids: &[usize], sel: &Selection) -> Vec<Wire> {
        let c = &mut self.cone;
        let m = &self.model.mats[ids[0]];
        assert_eq!(x.len(), m.width);
        let rows: Vec<Vec<Wire>> = sel
            .row
            .iter()
            .map(|&b| {
                x.iter()
                    .map(|&u| {
                        let v = c.int(b.x * u.x, 8);
                        c.prod(b, u, 1);
                        c.equation(&[(v, -1)], 0);
                        v
                    })
                    .collect()
            })
            .collect();
        let data: Vec<_> = x.iter().map(|u| u.x as i8).collect();
        let mut columns = Vec::with_capacity(BANK_COLS);
        for j in 0..BANK_COLS {
            let matrices: Vec<_> = ids[j..].iter().step_by(BANK_COLS).copied().collect();
            let mut values = vec![0; m.rows];
            if c.mode != Mode::Verify {
                if let Some(&id) = matrices.get(sel.id / BANK_COLS) {
                    let w = &self.model.mats[id];
                    gemm_into(&w.w, &w.fp, &data, m.width, &mut values);
                }
            }
            let outputs: Vec<_> = values.into_iter().map(|v| c.int(v, 22)).collect();
            if c.record() {
                c.gemms.push(Gemm {
                    inputs: rows[..matrices.len()].to_vec(),
                    matrices,
                    outputs: outputs.clone(),
                });
            }
            columns.push(outputs);
        }
        (0..m.rows)
            .map(|i| {
                let result = c.int(columns[sel.id % BANK_COLS][i].x, 22);
                for (&b, col) in sel.col.iter().zip(&columns) {
                    c.prod(b, col[i], 1);
                }
                c.equation(&[(result, -1)], 0);
                result
            })
            .collect()
    }

    fn proj(&mut self, x: &[Wire]) -> Vec<Wire> {
        let m = self.idx;
        self.idx += 1;
        let y = self.mat(x, vec![m], None);
        let shift = if self.model.sh.d >= 256 { 7 } else { 5 };
        y.into_iter().map(|v| self.cone.rq(v, shift)).collect()
    }
    fn ffn(&mut self, x: &[Wire], bank: usize, route: Option<(&[Routes], usize)>) -> Vec<Wire> {
        let count = if route.is_some() {
            self.model.sh.experts
        } else {
            1
        };
        let ids = |a| (0..count).map(|j| bank + 3 * j + a).collect::<Vec<_>>();
        let shift = if self.model.sh.d >= 256 { 7 } else { 5 };
        let g = self.mat(x, ids(0), route);
        let u = self.mat(x, ids(1), route);
        let c = &mut self.cone;
        let p: Vec<_> = g
            .into_iter()
            .zip(u)
            .map(|(g, u)| {
                let g = c.rq(g, shift);
                let u = c.rq(u, shift);
                let act = c.lut(g, true, &self.silu);
                let z = c.int(act.x * u.x, 16);
                c.prod(act, u, 1);
                c.equation(&[(z, -1)], 0);
                c.rq(z, 4)
            })
            .collect();
        let z = self.mat(&p, ids(2), route);
        z.into_iter().map(|u| self.cone.rq(u, shift)).collect()
    }
    fn attention(&mut self, l: usize, x: &[Wire]) -> Vec<Wire> {
        let sh = self.model.sh;
        let d = sh.d;
        let dh = d / sh.heads;
        let kv = dh * sh.groups;
        let q = self.proj(x);
        let key = self.proj(x);
        let value = self.proj(x);
        let (ks, vs) = &mut self.kv[l];
        let before = ks.len() / kv;
        ks.extend(key);
        vs.extend(value);
        let mut ctx = Vec::with_capacity(q.len());
        let c = &mut self.cone;
        for (t, row) in q.chunks_exact(d).enumerate() {
            for (h, head) in row.chunks_exact(dh).enumerate() {
                let g = h * sh.groups / sh.heads;
                let at = |j: usize| j * kv + g * dh;

                let len = if c.active() {
                    c.tokens.len()
                } else {
                    before + t + 1
                };
                let mut scores = Vec::with_capacity(len);
                let native = !c.active();
                let read = |cache: &[Wire], j: usize, a: usize| {
                    if native {
                        return cache[at(j) + a];
                    }
                    let u = cache[at(0) + a];
                    Wire {
                        i: tagged(u.i, j),
                        x: cache.get(at(j) + a).map_or(0, |x| x.x),
                    }
                };
                let mut score_rows = vec![];
                for j in 0..len {
                    if c.record() {
                        score_rows.push(c.gates.len());
                    }
                    let mut s = 0;
                    for (a, &u) in head.iter().enumerate() {
                        let v = read(ks, j, a);
                        s += u.x * v.x;
                        c.prod(u, v, 1);
                    }
                    let z = c.int(s, 24);
                    c.equation(&[(z, -1)], 0);
                    scores.push(c.rq(z, 8));
                }
                if c.record() {
                    c.attention.push(Attention {
                        scores: true,
                        width: dh,
                        gates: score_rows,
                    });
                }
                let p = c.softmax(&scores, &self.exp);
                let mut value_rows = vec![];
                for a in 0..dh {
                    if c.record() {
                        value_rows.push(c.gates.len());
                    }
                    let mut s = 0;
                    for (j, &b) in p.iter().enumerate() {
                        let v = read(vs, j, a);
                        s += b.x * v.x;
                        c.prod(b, v, 1);
                    }
                    let y = c.int(s, 17);
                    c.equation(&[(y, -1)], 0);
                    ctx.push(c.rq(y, 7));
                }
                if c.record() {
                    c.attention.push(Attention {
                        scores: false,
                        width: len,
                        gates: value_rows,
                    });
                }
            }
        }
        self.proj(&ctx)
    }
    fn chunk(&mut self, tokens: &[usize], claimed: Option<usize>) -> usize {
        let sh = self.model.sh;
        let d = sh.d;
        let mut x = Vec::with_capacity(d * tokens.len());
        self.idx = 1;
        for &tok in tokens {
            for j in 0..d {
                let w = self.model.mats[0].w.get(tok * d + j).copied().unwrap_or(0);
                x.push(self.cone.int(w as i32, 8));
            }
        }
        for l in 0..sh.layers {
            let a: Vec<_> = x.chunks_exact(d).flat_map(|s| self.cone.norm(s)).collect();
            let att = self.attention(l, &a);
            for (v, y) in x.iter_mut().zip(att) {
                *v = self.cone.add(*v, y);
            }
            let a: Vec<_> = x.chunks_exact(d).flat_map(|s| self.cone.norm(s)).collect();
            let moe = l % 2 == 1;
            let mut selections = vec![];
            if moe {
                let s = self.mat(&a, vec![self.idx], None);
                self.idx += 1;
                for logits in s.chunks_exact(sh.experts) {
                    selections.push(self.cone.top(logits, sh.k));
                }
            }
            let shared = self.ffn(&a, self.idx, None);
            self.idx += 3;
            for (v, y) in x.iter_mut().zip(shared) {
                *v = self.cone.add(*v, y);
            }
            if moe {
                for j in 0..sh.k {
                    let y = self.ffn(&a, self.idx, Some((&selections, j)));
                    for (v, z) in x.iter_mut().zip(y) {
                        *v = self.cone.add(*v, z);
                    }
                }
                self.idx += 3 * sh.experts;
            }
        }
        let last = self.cone.norm(&x[x.len() - d..]);
        assert_eq!(self.idx + 1, self.model.mats.len());
        let logits = self.mat(&last, vec![self.idx], None);
        self.cone.winner(&logits, claimed, 22)
    }
}
pub fn run(
    model: &Model,
    prompt: &[usize],
    steps: usize,
    mode: Mode,
    public: Option<&[usize]>,
) -> (Vec<usize>, Cone) {
    let mut p = Pass {
        model,
        cone: Cone::new(mode),
        kv: vec![(vec![], vec![]); model.sh.layers],
        idx: 0,
        silu: SILU_TABLE,
        exp: EXP_TABLE,
    };
    if mode != Mode::Native {
        let n = prompt.len() + steps - 1;
        p.cone.tokens = prompt.to_vec();
        p.cone.tokens.resize(n, 0);
        if mode == Mode::Verify {
            let o = public.unwrap();
            p.cone.tokens[prompt.len()..].copy_from_slice(&o[..steps - 1]);
            // Compile a public template with a dummy position, without replay.
            p.chunk(&[0], None);
            p.cone.answers = o.to_vec();
        } else {
            for t in 0..n {
                p.cone.time = t;
                let token = p.cone.tokens[t];
                let next = p.chunk(&[token], None);
                assert_eq!(p.cone.values.len(), (t + 1) * p.cone.cells.len());
                if t + 1 >= prompt.len() {
                    p.cone.answers.push(next);
                    if t + 1 < n {
                        p.cone.tokens[t + 1] = next;
                    }
                }
                // Keep only the values for subsequent tokens. The first
                // pass owns the public template and the cache wire indices.
                if t == 0 {
                    p.cone.values.reserve_exact((n - 1) * p.cone.cells.len());
                }
                p.cone.mode = Mode::Values;
            }
            p.cone.mode = Mode::Prove;
        }
        p.cone.layout_products();
        return (p.cone.answers.clone(), p.cone);
    }
    let mut out = vec![];
    for i in 0..steps {
        let t = if i == 0 { prompt } else { &out[i - 1..] };
        let next = p.chunk(t, public.map(|v| v[i]));
        out.push(next);
    }
    (out, p.cone)
}
#[test]
fn native_agrees() {
    for sh in [Shape::SMALL, Shape::MATCH] {
        let m = Model::new(sh, Some([42; 32]));
        let p: Vec<_> = (0..if sh.d == 512 { 61 } else { 3 })
            .map(|i| i % sh.vocab)
            .collect();
        let (o, c) = run(&m, &p, 4, Mode::Prove, None);
        eprintln!(
            "h {} model {} bits {} cells {} gates {} products {} luts {} out {:?}",
            m.h,
            m.h * m.k,
            c.bits,
            c.cells.len(),
            c.gates.len(),
            c.products.len(),
            c.lookups.len(),
            o
        );
        assert_eq!(o, run(&m, &p, 4, Mode::Native, None).0);
        for t in 0..c.tokens.len() {
            let local = |i: u32| c.values[t * c.cells.len() + (i & INDEX) as usize] as i64;
            let mut a = 0;
            let mut b = 0;
            for (i, g) in c.gates.iter().enumerate() {
                let mut sum = g.constant as i64;
                for &(w, s) in &c.linear[a..g.linear as usize] {
                    if (w >> 24) as usize <= t + 1 {
                        sum += s as i64 * local(w);
                    }
                }
                for &(w, v, s) in &c.products[b..g.products as usize] {
                    let j = (v >> 24) as usize;
                    if j <= t + 1 {
                        let y = if j == 0 {
                            local(v)
                        } else {
                            c.values[(j - 1) * c.cells.len() + (v & INDEX) as usize] as i64
                        };
                        sum += s as i64 * local(w) * y;
                    }
                }
                assert_eq!(sum, 0, "gate {i} token {t}");
                a = g.linear as usize;
                b = g.products as usize;
            }
        }
    }
}

#[test]
fn verification_template_uses_no_private_tensors() {
    let model = Model::new(Shape::MATCH, None);
    assert!(model.mats.iter().all(|m| m.w.is_empty() && m.fp.is_empty()));
    let prompt = vec![17; 61];
    let outputs = [2, 3, 4, 5];
    let (_, c) = run(&model, &prompt, 4, Mode::Verify, Some(&outputs));
    assert!(c.values.is_empty());
    assert_eq!(c.tokens.len(), 64);
    assert_eq!(&c.tokens[61..], &outputs[..3]);
    assert_eq!(c.answers, outputs);
    assert!(!c.gates.is_empty() && !c.lookups.is_empty() && !c.gemms.is_empty());
}

#[test]
fn attention_products_have_disjoint_aligned_rows() {
    for (shape, len) in [(Shape::SMALL, 1), (Shape::SMALL, 5), (Shape::MATCH, 64)] {
        let model = Model::new(shape, None);
        let (_, c) = run(&model, &vec![0; len], 1, Mode::Verify, Some(&[0]));
        let mut occupied = vec![false; c.product_slots];
        let mut start = 0;
        for (g, &slot) in c.gates.iter().zip(&c.slot) {
            let stop = g.products as usize;
            for (j, &(_, v, _)) in c.products[start..stop].iter().enumerate() {
                assert!(!std::mem::replace(&mut occupied[slot + j], true));
                assert_eq!(v >> 24 != 0, slot < c.attention_slots);
            }
            start = stop;
        }
        for group in &c.attention {
            let width = group.width;
            let first = c.gates[group.gates[0]].products as usize - width;
            for (i, &gate) in group.gates.iter().enumerate() {
                assert_eq!(c.slot[gate] % width.next_power_of_two(), 0);
                let stop = c.gates[gate].products as usize;
                let row = &c.products[stop - width..stop];
                for (j, &(x, y, k)) in row.iter().enumerate() {
                    assert_eq!(x, c.products[first + j].0);
                    assert_eq!(k, 1);
                    assert_eq!(y >> 24, 1 + if group.scores { i } else { j } as u32);
                    let source = if group.scores {
                        c.products[first + j].1
                    } else {
                        row[0].1
                    };
                    assert_eq!(y & INDEX, source & INDEX);
                }
            }
        }
    }
}

#[test]
fn factored_routing_roundtrip() {
    use crate::{
        protocol::{prove, request, verify, Offline},
        transcript::ProverOptions,
    };
    // Include a partial last row, with no corresponding padded matrices.
    let sh = Shape {
        experts: 67,
        k: 8,
        ..Shape::SMALL
    };
    let model = Model::new(sh, Some([79; 32]));
    let prompt = [1, 4, 2];
    let off = Offline::new(&model, false);
    let (out, proof) = prove(&model, &off, &prompt, 2, ProverOptions::default()).unwrap();
    assert_eq!(out, run(&model, &prompt, 2, Mode::Native, None).0);
    verify(&off.bytes(&model), &request(&prompt, &out), proof).unwrap();
}

//! The verifier uses the transpose of exactly the two multilinear forms
//! produced by the prover. The model column for row o holds that row's
//! bitplanes across matrices. R acts on the columns, so opening a coordinate
//! of R*C is opening the same linear combination of their preimages.
use crate::{
    field::*, moe_transformer::*, outer::*, positive_cone::*, sumcheck::Pair, transcript::*,
};

#[cfg(any(test, target_arch = "wasm32"))]
#[path = "wasm/circuit.rs"]
pub mod circuit;

pub struct Eq {
    lo: Vec<F>,
    hi: Vec<F>,
    shift: usize,
}
impl Eq {
    pub fn new(r: &[F]) -> Self {
        let shift = r.len() / 2;
        Self {
            lo: eq(&r[..shift]),
            hi: eq(&r[shift..]),
            shift,
        }
    }
    pub fn at(&self, i: usize) -> F {
        self.lo[i % self.lo.len()] * self.hi[i >> self.shift]
    }
}
use crate::{
    contract::{Packed, Term},
    sumcheck as sc,
};
use rayon::prelude::*;
fn lut_start(c: &Cone) -> usize {
    c.product_slots.next_multiple_of(16)
}
fn gemm_len(c: &Cone, m: &Model) -> usize {
    c.gemms
        .iter()
        .map(|g| g.matrices.len() * m.mats[g.matrices[0]].width)
        .sum::<usize>()
        .next_multiple_of(16.max(m.sh.d / m.sh.heads).max(c.lanes()) * c.lanes())
}
pub fn count(c: &Cone, m: &Model) -> usize {
    gemm_len(c, m) + (lut_start(c) + 16 * c.lookups.len()) * c.lanes()
}
pub struct Coeff {
    token: Vec<F>,
    embed: Vec<F>,
    rho: Vec<Vec<F>>,
    gate: Vec<F>,
    lut: Vec<F>,
    winner: Vec<F>,
}
impl Coeff {
    pub fn draw(c: &Cone, m: &Model, seed: [u8; 32]) -> Self {
        let mut r = Coins::new(&seed);
        let rho = c
            .gemms
            .par_iter()
            .enumerate()
            .map(|(i, g)| {
                let mut r =
                    Coins::new(blake3::keyed_hash(&seed, &(i as u64).to_le_bytes()).as_bytes());
                let mut v = vec![ZERO; m.mats[g.matrices[0]].rows];
                #[cfg(target_arch = "wasm32")]
                crate::simd::freivalds(&mut r, &mut v);
                #[cfg(not(target_arch = "wasm32"))]
                for _ in 0..18 {
                    let a = r.f();
                    // Every signed byte is a sum of two nibble multiples.
                    let lo = std::array::from_fn::<_, 16, _>(|i| a.times(i as i64));
                    let hi =
                        std::array::from_fn::<_, 16, _>(|i| a.times((i as u8 * 16) as i8 as i64));
                    for chunk in v.chunks_mut(8) {
                        for (x, b) in chunk.iter_mut().zip(r.word().to_le_bytes()) {
                            *x += lo[usize::from(b & 15)] + hi[usize::from(b >> 4)];
                        }
                    }
                }
                v
            })
            .collect();
        let mut draw = |n: usize| {
            let salt: [u8; 32] = std::array::from_fn(|_| r.word() as u8);
            let mut out = vec![ZERO; n];
            out.par_chunks_mut(4096).enumerate().for_each(|(i, chunk)| {
                let key = blake3::keyed_hash(&salt, &(i as u64).to_le_bytes());
                #[cfg(target_arch = "wasm32")]
                crate::xof::fill(key.as_bytes(), chunk);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let mut r = Coins::new(key.as_bytes());
                    for x in chunk {
                        *x = r.f();
                    }
                }
            });
            out
        };
        let mut token = draw(c.tokens.len());
        token.resize(c.lanes(), ZERO);
        Self {
            token,
            rho,
            embed: draw(m.sh.d),
            gate: draw(c.gates.len()),
            lut: draw(c.lookups.len()),
            winner: draw((m.sh.vocab - 1) * c.answers.len()),
        }
    }
}
// Coefficients of a gate and a token are drawn separately after binding
// the trace. Product slots run token-fast, including zero padded lanes.
fn products(c: &Cone, m: &Model, a: &Coeff, sparse: bool) -> Products {
    let d = c.lanes();
    let n = c.tokens.len();
    let rows: Vec<_> = c.values.chunks_exact(c.cells.len()).collect();
    let mut mats = vec![[ZERO; 2]; gemm_len(c, m)];
    let mut terms = vec![[0i32; 2]; count(c, m) - mats.len()];
    let mut jobs = vec![];
    let mut left = mats.as_mut_slice();
    for (g, rho) in c.gemms.iter().zip(&a.rho) {
        for (&id, x) in g.matrices.iter().zip(&g.inputs) {
            let mat = &m.mats[id];
            let (dest, rest) = left.split_at_mut(mat.width);
            left = rest;
            jobs.push((dest, mat, rho, x, g.matrices.len() > 1));
        }
    }
    jobs.into_par_iter()
        .for_each(|(dest, mat, rho, x, routed)| {
            for (row, &w) in mat.w.chunks_exact(mat.width).zip(rho) {
                let lut: [F; 16] = std::array::from_fn(|i| w.times(i as i64 - 8));
                for (p, &v) in dest.iter_mut().zip(row) {
                    p[0] += lut[(v + 8) as usize];
                }
            }
            // Routed inputs are contiguous signed cells. Skip a full zero
            // token vector before field arithmetic. The weight endpoint
            // above is still required even for an unused expert.
            if sparse && routed {
                let start = x[0].i as usize;
                debug_assert!(x.iter().enumerate().all(|(i, u)| u.i as usize == start + i));
                for (row, &w) in rows.iter().zip(&a.token) {
                    let values = &row[start..start + x.len()];
                    if values.iter().all(|&v| v == 0) {
                        continue;
                    }
                    for (p, &v) in dest.iter_mut().zip(values) {
                        p[1] += w.times(v.into());
                    }
                }
                return;
            }
            for (row, &w) in rows.iter().zip(&a.token) {
                for (p, u) in dest.iter_mut().zip(x) {
                    let v = i64::from(row[u.i as usize]);
                    if sparse {
                        if v != 0 {
                            p[1] += w.times(v);
                        }
                    } else {
                        p[1] += w.scale(signed(v));
                    }
                }
            }
        });
    let (gates, luts) = terms.split_at_mut(lut_start(c) * d);
    let mut weights = vec![ZERO; lut_start(c)];
    let mut order = vec![None; lut_start(c)];
    let mut start = 0;
    for ((g, &v), &at) in c.gates.iter().zip(&a.gate).zip(&c.slot) {
        let stop = g.products as usize;
        for (index, product) in c.products[start..stop].iter().enumerate() {
            weights[at + index] = v;
            order[at + index] = Some(product);
        }
        start = stop;
    }
    gates
        .par_chunks_exact_mut(d)
        .zip(&order)
        .with_min_len(1024)
        .for_each(|(dst, &product)| {
            let Some(&(i, j, k)) = product else { return };
            let source = (j >> 24) as usize;
            let idx = (j & INDEX) as usize;
            let y = if source != 0 {
                rows[source - 1][idx]
            } else {
                0
            };
            for t in 0..n {
                let x = rows[t][i as usize];
                let y = if source == 0 {
                    rows[t][idx]
                } else if t >= source - 1 {
                    y
                } else {
                    0
                };
                dst[t] = [x.checked_mul(k).unwrap(), y];
            }
        });
    let tabs = [EXP_TABLE, SILU_TABLE];
    luts.par_chunks_exact_mut(16 * d)
        .zip(&c.lookups)
        .for_each(|(dst, l)| {
            for (i, col) in dst.chunks_mut(d).enumerate() {
                let tab = &tabs[l.silu as usize][16 * i..][..16];
                for (t, row) in rows.iter().enumerate() {
                    let y: i32 = tab
                        .iter()
                        .zip(&row[l.col as usize..])
                        .map(|(x, y)| x * y)
                        .sum();
                    col[t] = [row[l.row as usize + i], y];
                }
            }
        });

    for &w in &a.lut {
        weights.extend([w; 16]);
    }
    assert_eq!(weights.len() * d, terms.len());
    Products {
        mats,
        terms,
        weight: weights,
        gram: vec![],
        lanes: d,
    }
}

// Four token slots are contracted before allocating the Metal table.
// GEMM projections and Gram pairs are already field elements. All other
// right operands are i32 and the left side is gate * token * i32.
const PACK: usize = 4;
struct Products {
    mats: Vec<Pair>,
    terms: Vec<[i32; 2]>,
    weight: Vec<F>,
    gram: Vec<Pair>,
    lanes: usize,
}
fn dense_cross(p: &[Pair]) -> [F; PACK * PACK] {
    p.par_chunks(8192)
        .map(|chunk| {
            let mut g = [ZERO; PACK * PACK];
            for row in chunk.chunks(PACK) {
                for (i, x) in row.iter().enumerate() {
                    for (j, y) in row.iter().enumerate() {
                        g[i * PACK + j] += x[0] * y[1];
                    }
                }
            }
            g
        })
        .reduce(
            || [ZERO; PACK * PACK],
            |a, b| std::array::from_fn(|i| a[i] + b[i]),
        )
}
impl Products {
    fn cross(&self, token: &[F], sparse: bool) -> Vec<F> {
        let d = self.lanes;
        // Accumulate 512 gate coefficients before reducing. x and y are
        // bounded by the circuit (at most 22 and 31 magnitude bits), so
        // 61 + 22 + 31 + 9 < 127. Negative operands use signed i128.
        let packed = self
            .terms
            .par_chunks(512 * d)
            .zip(self.weight.par_chunks(512))
            .map(|(block, w)| {
                let mut tmp = vec![[0i128; 3]; d * PACK];
                for (group, w) in block.chunks_exact(d).zip(w) {
                    for (xy, dst) in group
                        .chunks_exact(PACK)
                        .zip(tmp.chunks_exact_mut(PACK * PACK))
                    {
                        for (x, row) in xy.iter().zip(dst.chunks_exact_mut(PACK)) {
                            let a = i64::from(x[0]);
                            if sparse && a == 0 {
                                continue;
                            }
                            for (y, v) in xy.iter().zip(row) {
                                let b = i128::from(a * i64::from(y[1]));
                                for (dst, coefficient) in v.iter_mut().zip(w.0) {
                                    *dst += b * i128::from(coefficient);
                                }
                            }
                        }
                    }
                }
                let mut part = [ZERO; PACK * PACK];
                for (i, v) in tmp.into_iter().enumerate() {
                    part[i % (PACK * PACK)] +=
                        F(v.map(|x| signed((x % i128::from(P)) as i64))) * token[i / PACK];
                }
                part
            })
            .reduce(
                || [ZERO; PACK * PACK],
                |a, b| std::array::from_fn(|i| a[i] + b[i]),
            );
        let m = dense_cross(&self.mats);
        let g = dense_cross(&self.gram);
        (0..PACK * PACK).map(|i| m[i] + packed[i] + g[i]).collect()
    }
    fn interpolate(self, token: &[F], r: &[F], sparse: bool) -> crate::metal::Table {
        let d = self.lanes;
        let mut table = crate::metal::Table::new(
            (self.mats.len() + self.terms.len() + self.gram.len()).div_ceil(PACK),
        );
        let (front, rest) = table.data().split_at_mut(self.mats.len() / PACK);
        let (middle, tail) = rest.split_at_mut(self.terms.len() / PACK);
        let dense = |src: &[Pair], dst: &mut [Pair]| {
            dst.par_iter_mut()
                .zip(src.par_chunks(PACK))
                .with_min_len(2048)
                .for_each(|(p, row)| {
                    for (q, &x) in row.iter().zip(r) {
                        p[0] += q[0] * x;
                        p[1] += q[1] * x;
                    }
                });
        };
        dense(&self.mats, front);
        dense(&self.gram, tail);
        let low: Vec<_> = token
            .iter()
            .enumerate()
            .map(|(i, &v)| v * r[i % PACK])
            .collect();
        middle
            .par_chunks_exact_mut(d / PACK)
            .zip(self.terms.par_chunks_exact(d))
            .zip(&self.weight)
            .with_min_len(256)
            .for_each(|((out, terms), &w)| {
                for (i, (v, t)) in out.iter_mut().zip(terms.chunks_exact(PACK)).enumerate() {
                    if sparse && t.iter().all(|&q| q == [0, 0]) {
                        continue;
                    }
                    for j in 0..PACK {
                        let [x, y] = t[j].map(i64::from);
                        if sparse {
                            v[0] += low[i * PACK + j].times(x);
                            v[1] += r[j].times(y);
                        } else {
                            v[0] += low[i * PACK + j].scale(signed(x));
                            v[1] += r[j].scale(signed(y));
                        }
                    }
                    v[0] = v[0] * w;
                }
            });
        table
    }
}
pub fn quadratic(
    tr: &mut Tape,
    c: &mut Cone,
    m: &Model,
    a: &Coeff,
    n: usize,
    bits: &[u32],
    ga: &[F],
    gb: &[F],
    mask: &[Pair],
    delta: F,
    u: F,
    v: F,
) -> Check<(F, sc::End)> {
    if !tr.is_proving() {
        let claim = tr.send(ZERO)?;
        return Ok((claim, sc::read(tr, claim, n)?));
    }
    let sparse = !tr.options.constant_time_zk;
    let mut p = products(c, m, a, sparse);
    drop(std::mem::take(&mut c.values));
    tr.profile("products");
    let height = n - count(c, m) - 2;
    p.gram.resize(height + 2, [ZERO; 2]);
    assert!(height.is_multiple_of(32));
    p.gram[..height]
        .par_chunks_exact_mut(32)
        .enumerate()
        .with_min_len(128)
        .for_each(|(i, rows)| {
            for j in 0..64 {
                let mut word = bits[j * (height / 32) + i];
                if sparse {
                    while word != 0 {
                        let row = &mut rows[word.trailing_zeros() as usize];
                        row[0] += ga[j];
                        row[1] += gb[j];
                        word &= word - 1;
                    }
                } else {
                    for (l, row) in rows.iter_mut().enumerate() {
                        row[0] += ga[j].bit(word, l);
                        row[1] += gb[j].bit(word, l);
                    }
                }
            }
        });
    p.gram[height] = [u, ZERO];
    p.gram[height + 1] = [ZERO, v];
    let g = p.cross(&a.token, sparse);
    let sum = (0..PACK).fold(delta.scale(1 << log(n)), |s, i| s + g[i * PACK + i]);
    let claim = tr.send(sum)?;
    let mut rounds = sc::Rounds::new(tr, claim, n, mask, delta);
    let r = rounds.prefix(g, PACK)?;
    let table = p.interpolate(&a.token, &r, sparse);
    let end = rounds.finish(n.div_ceil(PACK), Some(table))?;
    Ok((claim, end))
}

pub struct Adjoint<'a> {
    pub r: &'a [F],
    pub a: F,
    pub b: F,
    pub linear: F,
    pub f: &'a mut Form,
    pub packed: Option<&'a mut Packed>,
}
fn spike(s: &mut Adjoint, c: &Cone, base: usize, spans: &[F], i: usize, t: usize, x: F) {
    let cell = c.cells[i];
    let j = base + cell.start as usize;
    s.f.v += x.times(cell.bias as i64);
    if let Some(p) = s.f.point.as_mut() {
        let sp = if spans.is_empty() {
            p.span(j, cell.bits as usize)
        } else {
            spans[i]
        };
        p.total += x * p.low[t] * sp;
    } else {
        let mut v = x;
        let dst = &mut s.packed.as_mut().unwrap().spikes;
        for k in j..j + cell.bits as usize {
            dst.push((k * c.lanes() + t, v));
            v += v;
        }
    }
}
fn weight_spike(s: &mut Adjoint, i: usize, x: F) {
    if let Some(p) = s.f.point.as_mut() {
        p.total += x * p.at(i);
    } else {
        s.packed.as_mut().unwrap().spikes.push((i, x));
    }
}
// Contract repeated gates at the public opening point. Each worker reads
// only the public wiring, challenges and bit-span evaluations. The three
// factors correspond to linear, left-product and right-product terms.
fn public_gates(
    c: &Cone,
    a: &Coeff,
    s: &mut Adjoint,
    spans: &[F],
    offset: usize,
    lo: &[F],
    suffix: &[F],
    #[cfg(not(target_arch = "wasm32"))] high: &Eq,
    #[cfg(test)] model: &Model,
) {
    let p = s.f.point.as_mut().unwrap();
    let n = c.tokens.len();
    let mut causal = vec![ZERO; n + 1];
    for t in (0..n).rev() {
        causal[t] = causal[t + 1] + a.token[t] * p.low[t];
    }
    let token = a.token.iter().copied().fold(ZERO, |a, b| a + b);
    let mixed: Vec<_> = (0..n).map(|i| lo[i] * a.token[i]).collect();
    let left = s.a * sc::dot(&p.low[..n], &mixed);
    let left_bias = s.a * mixed.iter().copied().fold(ZERO, |a, b| a + b);
    let right = s.b * sc::dot(&p.low[..n], &lo[..n]);
    let right_bias = s.b * suffix[0];
    let linear = s.linear;
    let linear_span = linear * causal[0];
    let linear_bias = linear * token;
    let kv: Vec<_> = (0..n)
        .map(|i| (s.b * suffix[i] * p.low[i], s.b * suffix[i]))
        .collect();
    // The low coordinate runs over features for scores and over source
    // tokens for context. In both cases every row has the same left
    // vector. Only the right endpoint carries the causal suffix.
    let point = &s.r[log(c.lanes())..];
    for scores in [true, false] {
        let mut groups = c.attention.iter().filter(|g| g.scores == scores).peekable();
        let Some(first) = groups.peek() else { continue };
        let width = first.width;
        let cut = log(width);
        let inner = eq(&point[..cut]);
        let outer = Eq::new(&point[cut..]);
        let mut context = [ZERO; 2];
        if !scores {
            for (&e, &(v, b)) in inner.iter().zip(&kv) {
                context[0] += e * v;
                context[1] += e * b;
            }
        }
        for head in groups {
            let start = |i: usize| c.gates[i].products as usize - width;
            let row = &c.products[start(head.gates[0])..][..width];
            let mut lhs = [ZERO; 2];
            let mut rhs = [ZERO; 2];
            for (&(x, y, _), &e) in row.iter().zip(&inner) {
                lhs[0] += e * spans[x as usize];
                lhs[1] += e.times(c.cells[x as usize].bias.into());
                if scores {
                    let j = (y & INDEX) as usize;
                    rhs[0] += e * spans[j];
                    rhs[1] += e.times(c.cells[j].bias.into());
                }
            }
            let mut factor = ZERO;
            let mut source = [ZERO; 2];
            for (j, &i) in head.gates.iter().enumerate() {
                let e = outer.at((offset + c.slot[i]) >> cut);
                factor += e * a.gate[i];
                if scores {
                    source[0] += e * kv[j].0;
                    source[1] += e * kv[j].1;
                } else {
                    let y = (c.products[start(i)].1 & INDEX) as usize;
                    rhs[0] += e * spans[y];
                    rhs[1] += e.times(c.cells[y].bias.into());
                }
            }
            if !scores {
                source = context;
            }
            p.total += left * factor * lhs[0] + source[0] * rhs[0];
            s.f.v += left_bias * factor * lhs[1] + source[1] * rhs[1];
        }
    }
    // Accumulate a product row before applying its gate coefficient.
    // The right endpoint depends only on the KV source, so the token
    // contraction for that endpoint can move outside the product loop.
    #[cfg(target_arch = "wasm32")]
    let total = {
        let (lin, lhs, rhs, tagged) = c.plan.evaluate(c, &a.gate, spans, point, &causal);
        [
            linear_span * lin[0] + linear * tagged + left * lhs[0] + right * rhs[0],
            linear_bias * lin[1] + left_bias * lhs[1] + right_bias * rhs[1],
        ]
    };
    #[cfg(not(target_arch = "wasm32"))]
    let total = c
        .gates
        .par_chunks(4096)
        .enumerate()
        .map(|(chunk, gates)| {
            let mut rhs = [ZERO; 2];
            let mut lhs = [ZERO; 2];
            let mut lin = [ZERO; 2];
            let mut causal_sum = ZERO;
            let start = chunk * 4096;
            let (mut l, mut q) = if start == 0 {
                (0, 0)
            } else {
                let prev = &c.gates[start - 1];
                (prev.linear as usize, prev.products as usize)
            };
            for (i, ((g, &w), &slot)) in gates
                .iter()
                .zip(&a.gate[start..])
                .zip(&c.slot[start..])
                .enumerate()
            {
                if g.kind != GateKind::Ordinary {
                    // Saturation pairs and lookup triples may straddle a
                    // chunk. Only the first gate consumes their weights.
                    if g.kind == GateKind::Round {
                        let j = start + i;
                        let x = c.linear[l].0 as usize;
                        let z = c.linear[l + 1].0 as usize;
                        let scale = i64::from(g.constant) * 2;
                        let &[y, upper, lower, rem] = spans[z..z + 4].first_chunk::<4>().unwrap();
                        // Reuse the two weighted slacks in both the
                        // linear terms (-127 and +128) and the products.
                        let wa = a.gate[j + 1] * upper;
                        let wb = a.gate[j + 2] * lower;
                        let ea = high.at(offset + c.slot[j + 1]);
                        let eb = high.at(offset + c.slot[j + 2]);
                        let delta = spans[x] - rem - (y + upper - lower).times(scale);
                        lin[0] += w * delta + (wb - wa).scale(128) + wa;
                        let bias = i64::from(c.cells[x].bias) - 128 * scale - i64::from(g.constant);
                        lin[1] += w.times(bias);
                        lhs[0] += ea * wa + eb * wb;
                        rhs[0] += (ea + eb) * y;
                        rhs[1] += (ea + eb).scale(128);
                    }
                    l = g.linear as usize;
                    q = g.products as usize;
                    continue;
                }
                let mut bias = -i64::from(g.constant);
                let mut sum = ZERO;
                for &(u, k) in &c.linear[l..g.linear as usize] {
                    let j = (u & INDEX) as usize;
                    if u >> 24 == 0 {
                        sum += spans[j].times(k.into());
                        bias += i64::from(c.cells[j].bias) * i64::from(k);
                    } else {
                        debug_assert_eq!(c.cells[j].bias, 0);
                        causal_sum +=
                            (w * causal[(u >> 24) as usize - 1] * spans[j]).times(k.into());
                    }
                }
                l = g.linear as usize;
                lin[0] += w * sum;
                lin[1] += w.times(bias);
                if q == g.products as usize || slot < c.attention_slots {
                    q = g.products as usize;
                    continue;
                }
                let mut row = [ZERO; 2];
                for index in q..g.products as usize {
                    let (u, v, k) = c.products[index];
                    let x = u as usize;
                    let y = (v & INDEX) as usize;
                    let e = high.at(offset + slot + index - q);
                    row[0] += e.times(k.into()) * spans[x];
                    row[1] += e.times(i64::from(c.cells[x].bias) * i64::from(k));
                    debug_assert_eq!(v >> 24, 0);
                    rhs[0] += e * spans[y];
                    rhs[1] += e.times(c.cells[y].bias.into());
                }
                q = g.products as usize;
                lhs[0] += w * row[0];
                lhs[1] += w * row[1];
            }
            let sum = linear_span * lin[0] + linear * causal_sum + left * lhs[0] + right * rhs[0];
            let bias = linear_bias * lin[1] + left_bias * lhs[1] + right_bias * rhs[1];
            [sum, bias]
        })
        .reduce(|| [ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
    #[cfg(test)]
    {
        // Check the Wasm schedule against the original sparse equations,
        // including the fallback for a pair spanning two tiles.
        let plan = circuit::Plan::compile(c, model);
        let values = plan.spans(p, c.cells.len());
        assert_eq!(values, spans);
        let (lin, lhs, rhs, tagged) = plan.evaluate(c, &a.gate, &values, point, &causal);
        assert_eq!(
            total,
            [
                linear_span * lin[0] + linear * tagged + left * lhs[0] + right * rhs[0],
                linear_bias * lin[1] + left_bias * lhs[1] + right_bias * rhs[1],
            ]
        );
    }
    p.total += total[0];
    s.f.v += total[1];
}

pub fn adjoint(c: &Cone, m: &Model, a: Coeff, mut s: Adjoint) {
    let d = c.lanes();
    let n = c.tokens.len();
    let base = m.k * m.h / d;
    let lo = eq(&s.r[..log(d)]);
    let high = Eq::new(&s.r[log(d)..]);
    let all = Eq::new(s.r);
    // The verifier needs only an inner product. Evaluate bit spans once
    // and bypass the three dense per-cell gradient arrays entirely.
    let verifying = s.f.point.is_some();
    #[cfg(target_arch = "wasm32")]
    let spans = c.plan.spans(s.f.point.as_ref().unwrap(), c.cells.len());
    #[cfg(not(target_arch = "wasm32"))]
    let spans: Vec<F> = if let Some(p) = s.f.point.as_ref() {
        let mut out = vec![ZERO; c.cells.len()];
        out.par_chunks_mut(4096)
            .enumerate()
            .for_each(|(block, dst)| {
                let start = block * 4096;
                let mut i = start;
                let mut lookup = c.lookups.partition_point(|l| l.col as usize + 16 <= start);
                // Selector and routed ranges are contracted separately.
                // Both lists follow cell allocation order.
                let mut bank = c
                    .routed_banks
                    .partition_point(|b| b.first + b.width <= start);
                while i < start + dst.len() {
                    let selectors = c
                        .lookups
                        .get(lookup)
                        .map_or(c.cells.len(), |l| l.row as usize);
                    let routed = c.routed_banks.get(bank);
                    let stop = selectors.min(routed.map_or(c.cells.len(), |b| b.first));
                    let end = stop.min(start + dst.len());
                    while i < end {
                        let cell = c.cells[i];
                        dst[i - start] = p.span(base + cell.start as usize, cell.bits as usize);
                        i += 1;
                    }
                    if stop == selectors {
                        i = stop + 32;
                        lookup += 1;
                    } else {
                        i = stop + routed.unwrap().width;
                        bank += 1;
                    }
                }
            });
        out
    } else {
        vec![]
    };
    #[cfg(target_arch = "wasm32")]
    crate::profile("spans");
    if let Some(p) = s.f.point.as_mut() {
        if !c.routed_banks.is_empty() {
            let ed = log(d);
            let byte: Vec<_> = eq(&p.r[..8])
                .chunks_exact(8)
                .map(|bits| bits.iter().rev().fold(ZERO, |acc, &v| acc + acc + v))
                .collect();
            let routed = sc::dot(&a.token, &eq(&p.r[8..8 + ed]));
            let ordinary = sc::dot(&a.token, &p.low).scale(128);
            let high_r = Eq::new(&p.r[8 + ed..]);
            let prod = Eq::new(&s.r[5..]);
            let byte_dot = sc::dot(&byte, &eq(&s.r[..5]));
            let mut gpos = 0;
            let offsets: Vec<_> = c
                .gemms
                .iter()
                .map(|g| {
                    let st = gpos;
                    gpos += g.matrices.len() * m.mats[g.matrices[0]].width;
                    st
                })
                .collect();
            p.total += c
                .routed_banks
                .par_iter()
                .map(|col| {
                    let at =
                        offsets[col.gemm] + col.first - c.gemms[col.gemm].inputs[0][0].i as usize;
                    let mut sum = ZERO;
                    let mut val = ZERO;
                    for j in (0..col.width).step_by(32) {
                        let block = if (at + j) % 32 == 0 && j + 32 <= col.width {
                            // A full feature block shares the high product
                            // coordinates. Its low equality weights sum to one.
                            let gates = &a.gate[col.gate + j..][..32];
                            let x = s.b * prod.at((at + j) / 32);
                            sum += x - s.linear * gates.iter().copied().fold(ZERO, |v, w| v + w);
                            x * byte_dot - s.linear * sc::dot(&byte, gates)
                        } else {
                            let mut v = ZERO;
                            for (k, &w) in byte.iter().take((col.width - j).min(32)).enumerate() {
                                let q =
                                    s.b * all.at(at + j + k) - s.linear * a.gate[col.gate + j + k];
                                sum += q;
                                v += q * w;
                            }
                            v
                        };
                        val += block * high_r.at((base + col.start) / 256 + j / 32);
                    }
                    val * routed - sum * spans[col.selector] * ordinary
                })
                .reduce(|| ZERO, |x, y| x + y);
        }
    }
    let mut grad = if verifying {
        vec![]
    } else {
        vec![[ZERO; 3]; c.cells.len()]
    };
    let mut value = ZERO;
    let mut bias = ZERO;
    let mut add_linear = |i: usize, x: F| {
        if verifying {
            value += x * spans[i];
            bias += x.times(c.cells[i].bias.into());
        } else {
            grad[i][0] += x;
        }
    };
    let mut weight = if s.packed.is_some() {
        vec![ZERO; base]
    } else {
        vec![]
    };
    for (j, &w) in a.embed.iter().enumerate() {
        let v = s.linear * w;
        add_linear(j, v);
        if !verifying {
            for (t, &tok) in c.tokens.iter().enumerate() {
                let i = m.row(&m.mats[0], tok) + j;
                let x = -v * a.token[t];
                for (b, k) in [1, 2, 4, -8].into_iter().enumerate() {
                    weight_spike(&mut s, i + b * m.sh.d, x.times(k));
                }
            }
        }
    }
    // Token IDs select columns within a vocabulary block. The same
    // embedding row weights apply to every token in that block.
    if let Some(p) = s.f.point.as_mut() {
        let mut by_block = vec![ZERO; m.sh.vocab.div_ceil(m.k)];
        for (&tok, &factor) in c.tokens.iter().zip(&a.token) {
            by_block[tok / m.k] += factor * p.cols[tok % m.k];
        }
        for (block, x) in by_block.into_iter().enumerate() {
            if x == ZERO {
                continue;
            }
            let start = m.row(&m.mats[0], block * m.k);
            let mut row = ZERO;
            for (b, k) in [1, 2, 4, -8].into_iter().enumerate() {
                let offset = start + b * m.sh.d;
                row += p.row_dot(offset, &a.embed).times(k);
            }
            p.total -= s.linear * x * row;
        }
    }
    let mut pos = 0;
    if verifying {
        // All model rows and product ranges are aligned to one
        // model-width chunk. Its inner coordinates are shared across
        // matrices, output blocks, experts and INT4 planes.
        let width = m.sh.d;
        let cut = log(width);
        let p = s.f.point.as_ref().unwrap();
        let inner = eq(&s.r[..cut]);
        let cross = s.a * sc::dot(&inner, &eq(&p.r[..cut]));
        let products = Eq::new(&s.r[cut..]);
        let weights = eq(&p.r[cut..log(m.h)]);
        let mut jobs = Vec::new();
        let mut routed_total = ZERO;
        for (g, rho) in c.gemms.iter().zip(&a.rho) {
            for (u, &r) in g.outputs.iter().zip(rho) {
                add_linear(u.i as usize, -(s.linear * r));
            }
            let rows: Vec<_> = rho
                .chunks(m.k)
                .map(|rr| cross * sc::dot(rr, &p.cols[..rr.len()]))
                .collect();
            let routed = !c.routed_banks.is_empty() && g.matrices.len() > 1;
            for (&id, x) in g.matrices.iter().zip(&g.inputs) {
                let mat = &m.mats[id];
                debug_assert_eq!((pos | mat.start | mat.width) % width, 0);
                let stride = mat.width / width;
                for (j, inputs) in x.chunks_exact(width).enumerate() {
                    let factor = products.at(pos / width + j);
                    let mut out = ZERO;
                    for (block, &a) in rows.iter().enumerate() {
                        let at = mat.start / width + 4 * block * stride + j;
                        let planes = weights[at]
                            + weights[at + stride].scale(2)
                            + weights[at + 2 * stride].scale(4)
                            - weights[at + 3 * stride].scale(8);
                        out += a * planes;
                    }
                    if routed {
                        // Its input endpoint was handled with the selector bias above.
                        routed_total += factor * out;
                    } else {
                        jobs.push((inputs, factor, out));
                    }
                }
                pos += mat.width;
            }
        }
        let sb = s.b;
        let [gemm_ptot, gemm_val, gemm_bias] = jobs
            .into_par_iter()
            .map(|(inputs, factor, out)| {
                let mut val = ZERO;
                let mut bias = ZERO;
                for (u, &v) in inputs.iter().zip(&inner) {
                    let idx = u.i as usize;
                    val += v * spans[idx];
                    bias += v.times(c.cells[idx].bias.into());
                }
                let x = sb * factor;
                [factor * out, x * val, x * bias]
            })
            .reduce(|| [ZERO; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        s.f.point.as_mut().unwrap().total += gemm_ptot + routed_total;
        value += gemm_val;
        bias += gemm_bias;
    } else {
        for (g, rho) in c.gemms.iter().zip(&a.rho) {
            for (u, &r) in g.outputs.iter().zip(rho) {
                add_linear(u.i as usize, -(s.linear * r));
            }
            for (&id, x) in g.matrices.iter().zip(&g.inputs) {
                let mat = &m.mats[id];
                let e: Vec<_> = (0..mat.width).map(|j| all.at(pos + j)).collect();
                for (o, &v) in rho.iter().enumerate() {
                    let start = m.row(mat, o);
                    let v = s.a * v;
                    for (b, k) in [1, 2, 4, -8].into_iter().enumerate() {
                        let i = start + b * mat.width;
                        if mat.width.is_multiple_of(d)
                            && pos.is_multiple_of(d)
                            && i.is_multiple_of(d)
                        {
                            for j in 0..mat.width / d {
                                weight[i / d + j] += v.times(k) * high.at(pos / d + j);
                            }
                        } else {
                            for (j, &x) in e.iter().enumerate() {
                                weight_spike(&mut s, i + j, v.times(k) * x);
                            }
                        }
                    }
                }
                for (u, &v) in x.iter().zip(&e) {
                    add_linear(u.i as usize, s.b * v);
                }
                pos += mat.width;
            }
        }
    }
    if let Some(p) = s.packed.as_mut() {
        p.terms.push(Term {
            start: 0,
            hi: weight,
            lo: lo.clone(),
        });
    }
    pos = gemm_len(c, m) / d;
    let mut suffix = lo.clone();
    for i in (0..n).rev() {
        suffix[i] = lo[i] + if i + 1 < n { suffix[i + 1] } else { ZERO };
    }
    if let Some(p) = s.f.point.as_mut() {
        p.total += value * sc::dot(&p.low, &a.token);
        s.f.v += bias * a.token.iter().copied().fold(ZERO, |s, x| s + x);
        #[cfg(target_arch = "wasm32")]
        crate::profile("gemm");
        public_gates(
            c,
            &a,
            &mut s,
            &spans,
            pos,
            &lo,
            &suffix,
            #[cfg(not(target_arch = "wasm32"))]
            &high,
            #[cfg(test)]
            m,
        );
        #[cfg(target_arch = "wasm32")]
        crate::profile("gates");
        pos += c.product_slots;
    } else {
        // A fixed KV coordinate is used by all later queries. Contract
        // those suffixes once, then accumulate per KV cell and source token.
        let mut prior = vec![0u32; c.cells.len()];
        let mut keys = vec![];
        let mut coeff = vec![];
        let mut l = 0;
        let mut q = 0;
        let sum_token = a.token.iter().copied().fold(ZERO, |a, b| a + b);
        for ((g, &w), &slot) in c.gates.iter().zip(&a.gate).zip(&c.slot) {
            let v = s.linear * w;
            for &(i, k) in &c.linear[l..g.linear as usize] {
                let z = v.times(k as i64);
                if i >> 24 == 0 {
                    grad[i as usize][0] += z;
                } else {
                    let first = (i >> 24) as usize - 1;
                    let cell = c.cells[(i & INDEX) as usize];
                    debug_assert_eq!(cell.bias, 0);
                    for t in first..n {
                        spike(
                            &mut s,
                            c,
                            base,
                            &spans,
                            (i & INDEX) as usize,
                            t,
                            z * a.token[t],
                        );
                    }
                }
            }
            s.f.v -= (v * sum_token).times(g.constant as i64);
            for (index, &(i, j, k)) in c.products[q..g.products as usize].iter().enumerate() {
                let e = high.at(pos + slot + index);
                grad[i as usize][1] += (e * s.a * w).times(k as i64);
                if j >> 24 == 0 {
                    grad[j as usize][2] += e * s.b;
                } else {
                    let t = (j >> 24) as usize - 1;
                    let cell = (j & INDEX) as usize;
                    if prior[cell] == 0 {
                        keys.push(cell);
                        prior[cell] = keys.len() as u32;
                        coeff.resize(keys.len() * n, ZERO);
                    }
                    coeff[(prior[cell] as usize - 1) * n + t] += e;
                }
            }
            l = g.linear as usize;
            q = g.products as usize;
        }
        pos += c.product_slots;
        for (i, v) in keys.into_iter().zip(coeff.chunks_exact(n)) {
            for (t, &e) in v.iter().enumerate() {
                let x = s.b * e * suffix[t];
                spike(&mut s, c, base, &spans, i, t, x);
            }
        }
    }
    let tabs = [EXP_TABLE, SILU_TABLE];
    pos = pos.next_multiple_of(16);
    let row = eq(&s.r[log(d)..log(d) + 4]);
    let outer = Eq::new(&s.r[log(d) + 4..]);
    let cols = tabs.map(|tab| {
        std::array::from_fn::<_, 16, _>(|j| {
            (0..16).fold(ZERO, |v, i| v + row[i].times(tab[16 * i + j] as i64))
        })
    });
    if let Some(p) = s.f.point.as_mut() {
        let left = s.a * (0..n).fold(ZERO, |v, i| v + p.low[i] * lo[i] * a.token[i]);
        let right = s.b * sc::dot(&p.low[..n], &lo[..n]);
        let linear = s.linear * sc::dot(&p.low, &a.token);
        let bias = s.linear * a.token.iter().copied().fold(ZERO, |s, x| s + x);
        // A length-16 selector straddles at most two aligned groups.
        // Tabulate both parts for every possible displacement once.
        let cut = log(d);
        let inside = eq(&p.r[cut..cut + 4]);
        let outside = Eq::new(&p.r[cut + 4..]);
        let windows = |weights: &[F]| {
            std::array::from_fn::<_, 16, _>(|start| {
                let (a, b) = weights.split_at(16 - start);
                [sc::dot(a, &inside[start..]), sc::dot(b, &inside[..start])]
            })
        };
        let ones = windows(&[ONE; 16]);
        let index = windows(&std::array::from_fn::<_, 16, _>(|i| F::base(i as u64)));
        let rows = windows(&row);
        let columns = cols.map(|v| windows(&v));
        // In a 512-bit window all 32 selector bits have a common
        // high multiplier. Reuse the six inner products across layers.
        const W: usize = 512;
        let cut_hi = cut + log(W);
        let low_blocks = eq(&p.r[cut + 4..cut_hi]);
        let high_blocks = Eq::new(&p.r[cut_hi..]);
        let cache: Vec<_> = (0..=W - 32)
            .map(|i| {
                let project = |t: &[[F; 2]; 16], k: usize| {
                    let block = i / 16 + k;
                    let [a, b] = t[i % 16];
                    a * low_blocks[block] + b * low_blocks.get(block + 1).copied().unwrap_or(ZERO)
                };
                [
                    project(&ones, 0),
                    project(&ones, 1),
                    project(&index, 0).scale(16) + project(&index, 1),
                    left * project(&rows, 0),
                    right * project(&columns[0], 1),
                    right * project(&columns[1], 1),
                ]
            })
            .collect();
        let sums = c
            .lookups
            .par_iter()
            .zip(&a.lut)
            .enumerate()
            .with_min_len(128)
            .map(|(j, (l, &w))| {
                let start = base + c.cells[l.row as usize].start as usize;
                let out = l.out as usize;
                let input = l.input as usize;
                let g = &a.gate[l.gate..][..3];
                let (factor, [a, b, i, x, y]) = if let Some(t) = cache.get(start % W) {
                    (
                        high_blocks.at(start / W),
                        [t[0], t[1], t[2], t[3], t[4 + l.silu as usize]],
                    )
                } else {
                    let shift = start % 16;
                    let block = start / 16;
                    let h = [
                        outside.at(block),
                        outside.at(block + 1),
                        if shift == 0 {
                            ZERO
                        } else {
                            outside.at(block + 2)
                        },
                    ];
                    let project =
                        |t: &[[F; 2]; 16], i: usize| t[shift][0] * h[i] + t[shift][1] * h[i + 1];
                    (
                        ONE,
                        [
                            project(&ones, 0),
                            project(&ones, 1),
                            project(&index, 0).scale(16) + project(&index, 1),
                            left * project(&rows, 0),
                            right * project(&columns[l.silu as usize], 1),
                        ],
                    )
                };
                let selectors = g[0] * a + g[1] * b + g[2] * i;
                let v = factor * (outer.at(pos / 16 + j) * (w * x + y) + linear * selectors)
                    - linear * (g[2] * spans[input] + w * spans[out]);
                let target = g[0] + g[1] + g[2].times(128 - i64::from(c.cells[input].bias))
                    - w.times(c.cells[out].bias.into());
                [v, target]
            })
            .reduce(|| [ZERO; 2], |x, y| [x[0] + y[0], x[1] + y[1]]);
        p.total += sums[0];
        s.f.v += bias * sums[1];
        pos += c.lookups.len() * 16;
    } else {
        for (l, &w) in c.lookups.iter().zip(&a.lut) {
            grad[l.out as usize][0] -= w * s.linear;
            let t = outer.at(pos / 16);
            let left = w * t * s.a;
            let right = t * s.b;
            for i in 0..16 {
                grad[l.row as usize + i][1] += left * row[i];
                grad[l.col as usize + i][2] += right * cols[l.silu as usize][i];
            }
            pos += 16;
        }
    }
    assert_eq!(pos * d, count(c, m));
    let logits = &c.gemms.last().unwrap().outputs;
    for (z, &winner) in c.answers.iter().enumerate() {
        let t = n - c.answers.len() + z;
        for (j, u) in logits.iter().enumerate() {
            if j == winner {
                continue;
            }
            let slot = j - usize::from(j > winner);
            let x = s.linear * a.winner[z * (m.sh.vocab - 1) + slot];
            spike(&mut s, c, base, &spans, logits[winner].i as usize, t, x);
            spike(&mut s, c, base, &spans, u.i as usize, t, -x);
            spike(&mut s, c, base, &spans, c.slack + slot, t, -x);
            if j < winner {
                s.f.v += x;
            }
        }
    }
    if verifying {
        return;
    }
    if !c.routed_banks.is_empty() {
        let mut blocks = Vec::new();
        for col in &c.routed_banks {
            let mut sum = ZERO;
            for (j, chunk) in grad[col.first..][..col.width].chunks_mut(32).enumerate() {
                let mut coeff = [ZERO; 32];
                for (dst, x) in coeff.iter_mut().zip(chunk) {
                    assert_eq!([x[1], x[2]], [ZERO; 2]);
                    *dst = std::mem::replace(&mut x[0], ZERO);
                    sum += *dst;
                }
                blocks.push((base + col.start + j * 256, coeff));
            }
            grad[col.selector][0] -= sum.scale(128);
        }
        s.packed.as_mut().unwrap().routed_proj = crate::contract::RoutedProjection {
            blocks,
            token: a.token.clone(),
        };
    }
    let mut live = lo;
    live[n..].fill(ZERO);
    let mixed = (0..d).map(|i| live[i] * a.token[i]).collect();
    let basis = [a.token, mixed, live];
    let mut bias = [ZERO; 3];
    for (cell, g) in c.cells.iter().zip(&grad) {
        if cell.bias != 0 {
            for j in 0..3 {
                bias[j] += g[j].times(cell.bias as i64);
            }
        }
    }
    for j in 0..3 {
        s.f.v += bias[j] * basis[j].iter().copied().fold(ZERO, |x, y| x + y);
    }
    for (j, lo) in basis.into_iter().enumerate() {
        let mut hi = Vec::with_capacity(c.bits);
        for (cell, g) in c.cells.iter().zip(&grad) {
            hi.resize(cell.start as usize, ZERO);
            let mut x = g[j];
            for _ in 0..cell.bits {
                hi.push(x);
                x += x;
            }
        }
        s.packed.as_mut().unwrap().terms.push(Term {
            start: base,
            hi,
            lo,
        });
    }
}

#[test]
fn rounding_groups_match_individual_equations() {
    for (sh, n) in [(Shape::SMALL, 5), (Shape::MATCH, 64)] {
        let m = Model::new(sh, None);
        let (_, mut c) = run(&m, &vec![0; n], 1, Mode::Verify, Some(&[0]));
        let size = (m.k + (c.bits * c.lanes()).div_ceil(m.h)).next_multiple_of(64) * m.h;
        let mut rng = Coins::new(&[27; 32]);
        let r: Vec<_> = (0..log(count(&c, &m) + size / 64 + 2))
            .map(|_| rng.f())
            .collect();
        let [a, b, linear] = std::array::from_fn(|_| rng.f());
        let evaluate = |c: &Cone| {
            let tr = Tape::new(Some(vec![0; 4096]), &[], &[]);
            let mut f = Form::empty(0);
            f.point = Some(crate::contract::Point::read(&tr, size, m.h, c.lanes()).unwrap());
            adjoint(
                c,
                &m,
                Coeff::draw(c, &m, [53; 32]),
                Adjoint {
                    r: &r,
                    a,
                    b,
                    linear,
                    f: &mut f,
                    packed: None,
                },
            );
            (f.v, f.point.unwrap().total)
        };
        let grouped = evaluate(&c);
        for j in 0..c.gates.len() {
            if c.gates[j].kind == GateKind::Round {
                for g in &mut c.gates[j..j + 3] {
                    g.kind = GateKind::Ordinary;
                }
            }
        }
        assert_eq!(grouped, evaluate(&c));
    }
}

//! Private replay of the three matrix sumchecks described in adjoint.rs.
//! The table has 13 input bits, 8 expert bits and 10 group bits. Retain
//! only actual matrix widths until the input coordinates have collapsed.
//! Neither transcript nor unmasked scalar evaluations leave this process.
use super::{trace_parts, validate};
use crate::{
    descriptor::{header, Projection},
    field::{eq, log, signed, F, P, ZERO},
    metal::Table,
    millis,
    outer::{encode_f, encode_mask, Root},
    sumcheck::{self as sc, End, Pair, Rounds},
    transcript::{Coins, Tape},
    Result,
};
use qwen4_wasm_verify::{parse_request, prepare_verifier};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

const WIDTH: usize = 8192;
const EXPERTS: usize = 256;
const ITEMS: usize = 512;

fn finish(v: [i128; 3]) -> F {
    F(v.map(|x| signed((x % i128::from(P)) as i64)))
}

// Accumulation fits i128 even for the 248,320-row INT32 output projection.
#[inline(always)]
fn add(dst: &mut [i128; 3], x: F, y: i64) {
    for (v, z) in dst.iter_mut().zip(x.0) {
        *v += i128::from(z) * i128::from(y);
    }
}

fn project_weights(bytes: &[u8], width: usize, packed: bool, rows: &[F]) -> Vec<F> {
    let mut sums = vec![[0i128; 3]; width];
    let stride = if packed { width / 2 } else { width };
    for (row, &a) in bytes.chunks_exact(stride).zip(rows) {
        if packed {
            for (dst, &b) in sums.chunks_exact_mut(2).zip(row) {
                add(&mut dst[0], a, i64::from((b << 4) as i8 >> 4));
                add(&mut dst[1], a, i64::from(b as i8 >> 4));
            }
        } else {
            for (dst, &b) in sums.iter_mut().zip(row) {
                add(dst, a, i64::from(b as i8));
            }
        }
    }
    sums.into_iter().map(finish).collect()
}

fn read(src: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; len];
    src.seek(SeekFrom::Start(offset))?;
    src.read_exact(&mut data)?;
    Ok(data)
}

struct Inputs {
    q: Vec<u8>,
    ids: Vec<u8>,
    width: usize,
    routed: bool,
}

impl Inputs {
    fn load(src: &mut File, m: &Projection, ranks: Option<u64>) -> Result<Self> {
        let width = m.width as usize;
        let ids = match ranks {
            Some(offset) => read(src, offset, ITEMS)?,
            None => vec![0; 64],
        };
        let q = read(src, m.inputs, ids.len() * width)?;
        Ok(Self {
            q,
            ids,
            width,
            routed: ranks.is_some(),
        })
    }

    fn projected_input(&self, expert: usize, token: &[F], group: F) -> Vec<F> {
        let mut sums = vec![[0i128; 3]; self.width];
        for (i, row) in self.q.chunks_exact(self.width).enumerate() {
            if usize::from(self.ids[i]) == expert {
                for (dst, &b) in sums.iter_mut().zip(row) {
                    add(dst, token[i], i64::from(b) - 128);
                }
            }
        }
        sums.into_iter().map(|x| group * finish(x)).collect()
    }

    fn projected_rows(&self, input: &[F]) -> Vec<F> {
        self.q
            .par_chunks_exact(self.width)
            .map(|row| {
                let mut v = [0; 3];
                for (&b, &x) in row.iter().zip(input) {
                    add(&mut v, x, i64::from(b) - 128);
                }
                finish(v)
            })
            .collect()
    }
}

fn project_output(bytes: &[u8], rows: usize, output: &[F], token: &[F]) -> F {
    bytes
        .par_chunks_exact(rows * 4)
        .enumerate()
        .map(|(i, row)| {
            let mut v = [0; 3];
            for (b, &a) in row.chunks_exact(4).zip(output) {
                add(
                    &mut v,
                    a,
                    i64::from(i32::from_le_bytes(b.try_into().unwrap())),
                );
            }
            token[i] * finish(v)
        })
        .reduce(|| ZERO, |a, b| a + b)
}

pub(super) struct Masks {
    guards: Pair,
    pub(super) rounds: Vec<Pair>,
}

impl Masks {
    pub(super) fn new(n: usize, rng: &mut Coins, data: &mut Vec<i64>) -> Self {
        let guards = [rng.f(), rng.f()];
        let rounds = sc::rand_mask(rng, log(n));
        for x in guards {
            encode_f(data, x);
        }
        encode_mask(data, &rounds);
        Self { guards, rounds }
    }

    pub(super) fn guard(&self) -> Vec<Pair> {
        vec![[self.guards[0], ZERO], [ZERO, self.guards[1]]]
    }

    pub(super) fn check(&self, end: &End) -> Result<()> {
        let mask = end
            .r
            .iter()
            .zip(&self.rounds)
            .fold(ZERO, |v, (&x, m)| v + sc::dot(&sc::basis(x), m));
        if end.value != mask + end.last[0] * end.last[1] {
            return Err("matrix product sumcheck mismatch".into());
        }
        Ok(())
    }
}

// The implicit tail of each row is zero. It still contributes a (1-r)
// factor for every remaining input coordinate, including the guard row.
fn sparse_sumcheck(
    tr: &mut Tape,
    claim: F,
    mut rows: Vec<(usize, Vec<Pair>)>,
    width: usize,
    count: usize,
    masks: &Masks,
) -> Result<End> {
    let mut rounds = Rounds::new(tr, claim, width * count, &masks.rounds, ZERO);
    for j in 0..log(width) {
        let g = rows
            .par_iter()
            .map(|(_, row)| {
                let mut m = [ZERO; 4];
                for pair in row.chunks(2) {
                    let [a, b] = pair[0];
                    let [c, d] = pair.get(1).copied().unwrap_or_default();
                    m[0] += a * b;
                    m[1] += a * d;
                    m[2] += c * b;
                    m[3] += c * d;
                }
                m
            })
            .reduce(|| [ZERO; 4], |a, b| std::array::from_fn(|k| a[k] + b[k]));
        let e = rounds.prefix(g.to_vec(), 2)?;
        let r = e[1 << j..].iter().fold(ZERO, |s, &x| s + x);
        rows.par_iter_mut().for_each(|(_, row)| {
            for k in 0..row.len().div_ceil(2) {
                let [a, b] = row[2 * k];
                let [c, d] = row.get(2 * k + 1).copied().unwrap_or_default();
                row[k] = [a.lerp(c, r), b.lerp(d, r)];
            }
            row.truncate(row.len().div_ceil(2));
        });
    }
    let mut table = Table::new(count);
    let dst = table.data();
    dst.fill([ZERO; 2]);
    for (i, row) in rows {
        assert_eq!(row.len(), 1);
        dst[i] = row[0];
    }
    let end = rounds.finish(count, Some(table))?;
    masks.check(&end)?;
    Ok(end)
}

pub fn audit(src: &Path, key: &Path, trace: &Path, request: &Path) -> Result<()> {
    let start = Instant::now();
    let parts = validate(src)?;
    let public = fs::read(key.join("qwen4_35b.model"))?;
    if !public.starts_with(&header(&parts)) {
        return Err("weight header".into());
    }
    let g = prepare_verifier(&public).ok_or("invalid model")?.geometry;
    let (_, prefix) = trace_parts(trace)?;
    let mut root = fs::read(trace.join("key/trace.root"))?;
    if root.len() != prefix.len() + 7 * 256 * 8 || !root.starts_with(&prefix) {
        return Err("trace root".into());
    }
    let q = fs::read(request)?;
    let ids = parse_request(&q).ok_or("request")?;
    super::choices::check_trace(trace, &g.trace, &ids)?;
    crate::qwen4_full::replay::scores(src, trace, &g.trace)?;
    let mut tr = Tape::new(None, &public, &q);
    tr.seed("qwen4/text/private product reductions/v3");
    tr.raw(&mut root)?;
    let groups = g.trace.projections.len();
    let first_count = (groups + 1) * EXPERTS;
    let mut secret = Coins::secret();
    let mut data = vec![];
    let first = Masks::new(first_count * WIDTH, &mut secret, &mut data);
    let second = Masks::new((groups + 1) * ITEMS, &mut secret, &mut data);
    let third = Masks::new((groups + 1) * ITEMS, &mut secret, &mut data);
    let mask_len = data.len();
    Root::send(
        &mut tr,
        "qwen4/text/private product masks/v3",
        data.len(),
        data,
    )?;
    let mut rng = tr.coins("projections");
    let mut draw = |n| (0..n).map(|_| rng.f()).collect::<Vec<_>>();
    let output = draw(18);
    let item = draw(9);
    let mix = eq(&draw(10));
    let mut f = File::open(trace.join("projections"))?;
    let mut claim = ZERO;
    let mut rows = Vec::with_capacity(g.matrices as usize + 1);
    let mut inputs = Vec::with_capacity(groups);
    let mut routed = 0;
    for (i, m) in g.trace.projections.iter().enumerate() {
        let (width, height, experts) = (m.width as usize, m.rows as usize, m.experts as usize);
        let packed = experts > 1;
        let ranks = if packed {
            let pos = g.trace.routers[routed / 2].ranks;
            routed += 1;
            Some(pos)
        } else {
            None
        };
        let input = Inputs::load(&mut f, m, ranks)?;
        let tokens = eq(&item[..log(input.ids.len())]);
        let o = eq(&output[..log(height)]);
        let name = if packed {
            m.name.clone()
        } else {
            format!("{}.weight", m.name)
        };
        let matrix = fs::read(src.join(&name))?;
        let stride = height * width / if packed { 2 } else { 1 };
        if matrix.len() != stride * experts {
            return Err("matrix size".into());
        }
        let y = read(&mut f, m.products, 4 * height * input.ids.len())?;
        claim += mix[i] * project_output(&y, height, &o, &tokens);
        let mut block = matrix
            .par_chunks_exact(stride)
            .enumerate()
            .map(|(e, w)| {
                let a = project_weights(w, width, packed, &o);
                let b = input.projected_input(e, &tokens, mix[i]);
                let row = a
                    .into_iter()
                    .zip(b)
                    .map(|(x, y)| [x, y])
                    .collect::<Vec<_>>();
                (i * EXPERTS + e, row)
            })
            .collect::<Vec<_>>();
        rows.append(&mut block);
        inputs.push(input);
    }
    if rows.len() != g.matrices as usize || routed != 80 {
        return Err("product layout".into());
    }
    let projection_ms = millis(start);
    rows.push((groups * EXPERTS, first.guard()));
    let claim = tr.send(claim)?;
    let end = sparse_sumcheck(&mut tr, claim, rows, WIDTH, first_count, &first)?;
    let left = tr.send(end.last[0])?;
    let right = tr.send(end.last[1])?;
    let (wi, ex, gr) = (eq(&end.r[..13]), eq(&end.r[13..21]), eq(&end.r[21..]));
    let guard = wi[1] * ex[0] * gr[groups] * first.guards[1];
    let mut routed_claim = right - guard;
    let dense = eq(&item[..6]);
    let tokens = eq(&item);
    let mut selected = Vec::with_capacity(routed + 1);
    for (i, input) in inputs.iter().enumerate() {
        let x = input.projected_rows(&wi);
        if input.routed {
            let row = x
                .into_iter()
                .enumerate()
                .map(|(j, a)| {
                    let e = usize::from(input.ids[j]);
                    [gr[i] * mix[i] * tokens[j] * ex[e], a]
                })
                .collect();
            selected.push((i, row));
        } else {
            routed_claim -= gr[i] * mix[i] * ex[0] * sc::dot(&dense, &x);
        }
    }
    selected.push((groups, second.guard()));
    let routed_claim = tr.send(routed_claim)?;
    let end2 = sparse_sumcheck(&mut tr, routed_claim, selected, ITEMS, groups + 1, &second)?;
    for x in end2.last {
        tr.send(x)?;
    }
    // Split the projected selector into its row and column factors.
    // check_trace already matched both indicators to each recorded ID.
    let rt = eq(&end2.r[..9]);
    let rg = eq(&end2.r[9..]);
    let col = eq(&end.r[13..17]);
    let row = eq(&end.r[17..21]);
    let claim = end2.last[0] - rg[groups] * rt[0] * second.guards[0];
    let mut factors = Vec::with_capacity(routed + 1);
    for (i, input) in inputs.iter().enumerate().filter(|(_, m)| m.routed) {
        let a = gr[i] * mix[i] * rg[i];
        let entries = input
            .ids
            .iter()
            .enumerate()
            .map(|(j, &id)| {
                let e = usize::from(id);
                [a * tokens[j] * rt[j] * row[e / 16], col[e % 16]]
            })
            .collect();
        factors.push((i, entries));
    }
    factors.push((groups, third.guard()));
    let claim = tr.send(claim)?;
    let end3 = sparse_sumcheck(&mut tr, claim, factors, ITEMS, groups + 1, &third)?;
    for x in end3.last {
        tr.send(x)?;
    }
    // Re-read the public-coin reductions without the private tables.
    let mut check = Tape::new(Some(tr.bytes), &public, &q);
    check.seed("qwen4/text/private product reductions/v3");
    check.raw(&mut root)?;
    Root::send(
        &mut check,
        "qwen4/text/private product masks/v3",
        mask_len,
        vec![],
    )?;
    check.coins("projections");
    let y = check.send(ZERO)?;
    let a = sc::read(&mut check, y, first_count * WIDTH)?;
    if a.value != end.value
        || a.r != end.r
        || check.send(ZERO)? != left
        || check.send(ZERO)? != right
    {
        return Err("projection transcript".into());
    }
    let y = check.send(ZERO)?;
    let b = sc::read(&mut check, y, (groups + 1) * ITEMS)?;
    if b.value != end2.value
        || b.r != end2.r
        || check.send(ZERO)? != end2.last[0]
        || check.send(ZERO)? != end2.last[1]
    {
        return Err("selection transcript".into());
    }
    let y = check.send(ZERO)?;
    let c = sc::read(&mut check, y, (groups + 1) * ITEMS)?;
    if c.value != end3.value
        || c.r != end3.r
        || check.send(ZERO)? != end3.last[0]
        || check.send(ZERO)? != end3.last[1]
    {
        return Err("rank factor transcript".into());
    }
    if check.offset() != check.bytes.len() {
        return Err("projection trailing bytes".into());
    }
    println!("{{\"matrices\":{},\"projection_rounds\":{},\"selection_rounds\":{},\"factor_rounds\":{},\"projection_ms\":{projection_ms:.3},\"ms\":{:.3},\"endpoints_checked\":true,\"opened\":false}}",g.matrices,end.r.len(),end2.r.len(),end3.r.len(),millis(start));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::ONE;
    #[test]
    fn sparse_product_transcript_matches_dense() -> Result<()> {
        let mut rng = Coins::new(&[87; 32]);
        let (width, count) = (32, 13);
        let masks = Masks::new(width * count, &mut rng, &mut vec![]);
        let mut dense = Table::new(width * count);
        dense.data().fill([ZERO; 2]);
        let mut rows = vec![];
        let mut claim = ZERO;
        for (i, n) in [(0, 4), (2, 32), (6, 8), (11, 1)] {
            let row: Vec<_> = (0..n).map(|_| [rng.f(), rng.f()]).collect();
            for &[x, y] in &row {
                claim += x * y;
            }
            dense.data()[i * width..i * width + n].copy_from_slice(&row);
            rows.push((i, row));
        }
        let mut a = Tape::new(None, b"test", b"x");
        let mut b = Tape::new(None, b"test", b"x");
        let got = sparse_sumcheck(&mut a, claim, rows, width, count, &masks)?;
        let want = Rounds::new(&mut b, claim, width * count, &masks.rounds, ZERO)
            .finish(count * width, Some(dense))?;
        assert_eq!(got.last, want.last);
        assert_eq!(a.bytes, b.bytes);
        Ok(())
    }
    #[test]
    fn signed_projection_and_offset_input() {
        let w = [0x78, 0xf1, 0x0e, 0x34];
        let a = project_weights(&w, 4, true, &[ONE, ONE.scale(2)]);
        assert_eq!(a, [-12, 7, 9, 5].map(|x| ONE.times(x)));
        let inputs = Inputs {
            q: vec![0, 255, 128, 130],
            ids: vec![0, 1],
            width: 2,
            routed: true,
        };
        assert_eq!(
            inputs.projected_input(0, &[ONE, ONE], ONE),
            [-128, 127].map(|x| ONE.times(x))
        );
    }
}

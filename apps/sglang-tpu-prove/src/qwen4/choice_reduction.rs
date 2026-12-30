//! Private sumcheck replay for the public choice template. Inputs are the
//! committed files. Keep masks, openings and transcript bytes private.
use super::{choices::check_trace, products::Masks, trace_parts};
use crate::{
    descriptor::{GREEDY_BYTES, ROUTER_BYTES},
    field::{eq, F, ONE, P, ZERO},
    metal::Table,
    millis,
    outer::Root,
    q4_choice_template::{template, GATE_BITS, PRODUCT_BITS, VOCAB},
    sumcheck::{self as sc, Pair, Rounds},
    transcript::{Coins, Tape},
    Result,
};
use qwen4_wasm_verify::{parse_request, prepare_verifier};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

const ROWS: usize = 40 * 64;
const STRIDE: usize = 1 << PRODUCT_BITS;
const SCORES: usize = 1 << 18;

fn point(rng: &mut Coins, n: usize) -> Vec<F> {
    eq(&(0..n).map(|_| rng.f()).collect::<Vec<_>>())
}

fn router_table(data: &[u8], row: &[F], gate: &[F]) -> (Table, F) {
    let c = template();
    let mut table = Table::new(ROWS * STRIDE);
    let mut claim = ZERO;
    let mut values = vec![0i64; c.cells.len()];
    let dst = table.data();
    dst.fill([ZERO; 2]);
    assert_eq!(c.bits, ROUTER_BYTES as usize * 8);
    assert!(c.products.len() + 2 <= STRIDE);
    for (t, buf) in data.chunks_exact(ROUTER_BYTES as usize).enumerate() {
        for (v, cell) in values.iter_mut().zip(&c.cells) {
            let mut value = 0;
            for j in 0..cell.bits {
                let i = (cell.start + j) as usize;
                value |= i64::from(buf[i / 8] >> (i % 8) & 1) << j;
            }
            *v = value;
        }
        let mut start = 0;
        let mut linear = 0;
        for (g, &w) in c.gates.iter().zip(gate) {
            let weight = w * row[t];
            let mut sum = i64::from(g.constant);
            for &(x, k) in &c.linear[linear..g.linear as usize] {
                sum += values[x as usize] * i64::from(k);
            }
            claim -= weight.times(sum);
            linear = g.linear as usize;
            while start < g.products as usize {
                let (x, y, k) = c.products[start];
                dst[t * STRIDE + start] = [
                    weight.times(values[x as usize] * i64::from(k)),
                    ONE.times(values[y as usize]),
                ];
                start += 1;
            }
        }
    }
    (table, claim)
}

// With canonical raw score (s,m), its key is 2^31 - s + m - 2sm.
// Weight each competitor by its ID and the public winner by minus
// their sum. The constant cancels and only the sm terms need sumcheck.
fn greedy_row(
    buf: &[u8],
    raw: &[u8],
    winner: usize,
    score: &[F],
    token: F,
    dst: &mut [Pair],
) -> Result<F> {
    let n = raw.len() / 4;
    let mass = score[..n].iter().copied().fold(ZERO, |a, b| a + b);
    let mut linear = ZERO;
    for (i, b) in raw.chunks_exact(4).enumerate() {
        let word = u32::from_le_bytes(b.try_into().unwrap());
        if !f32::from_bits(word).is_finite() || word == (1 << 31) {
            return Err("noncanonical score".into());
        }
        let s = i64::from(word >> 31);
        let mag = i64::from(word & 0x7fff_ffff);
        let mut a = score[i];
        if i == winner {
            a -= mass;
        } else {
            let j = i - usize::from(i > winner);
            let slack = u32::from_le_bytes(buf[4 * j..4 * j + 4].try_into().unwrap());
            linear += a.times(i64::from(slack) + i64::from(i < winner));
        }
        linear += a.times(mag - s);
        dst[i] = [(token * a).times(s), ONE.times(mag)];
    }
    Ok((token * linear).scale(P.div_ceil(2)))
}

fn prove(tr: &mut Tape, mut table: Table, claim: F, masks: &Masks) -> Result<sc::End> {
    let n = table.data().len();
    table.data()[n - 2..].copy_from_slice(&masks.guard());
    let y = tr.send(claim)?;
    let end = Rounds::new(tr, y, n, &masks.rounds, ZERO).finish(n, Some(table))?;
    masks.check(&end)?;
    for a in end.last {
        tr.send(a)?;
    }
    Ok(end)
}

pub fn audit(model: &Path, trace: &Path, request: &Path) -> Result<()> {
    let start = Instant::now();
    let model = fs::read(model)?;
    let g = prepare_verifier(&model)
        .filter(|x| x.shared)
        .ok_or("invalid public model")?
        .geometry;
    let q = fs::read(request)?;
    let ids = parse_request(&q).ok_or("invalid request")?;
    let (_, prefix) = trace_parts(trace)?;
    let mut root = fs::read(trace.join("key/trace.root"))?;
    if root.len() != prefix.len() + 7 * 256 * 8 || !root.starts_with(&prefix) {
        return Err("trace root".into());
    }
    check_trace(trace, &g.trace, &ids)?;
    let mut tr = Tape::new(None, &model, &q);
    let domain = "qwen4/text/private choice reductions/v3";
    let label = "qwen4/text/private choice masks/v3";
    tr.seed(domain);
    tr.raw(&mut root)?;
    let mut secret = Coins::secret();
    let mut data = vec![];
    let first = Masks::new(ROWS * STRIDE, &mut secret, &mut data);
    let second = Masks::new(16 * SCORES, &mut secret, &mut data);
    let len = data.len();
    Root::send(&mut tr, label, len, data)?;
    let mut rng = tr.coins("choice rows");
    let (row, gate) = (point(&mut rng, 12), point(&mut rng, GATE_BITS));
    let (token, score) = (point(&mut rng, 4), point(&mut rng, 18));
    let data = fs::read(trace.join("choices"))?;
    let (router, greedy) = data.split_at(ROWS * ROUTER_BYTES as usize);
    let (table, claim) = router_table(router, &row, &gate);
    let a = prove(&mut tr, table, claim, &first)?;
    let mut src = File::open(trace.join("projections"))?;
    src.seek(SeekFrom::Start(g.trace.scores))?;
    let mut raw = vec![0; 4 * VOCAB];
    let mut table = Table::new(16 * SCORES);
    let mut claim = ZERO;
    let dst = table.data();
    dst.fill([ZERO; 2]);
    for (i, buf) in greedy.chunks_exact(GREEDY_BYTES as usize).enumerate() {
        src.read_exact(&mut raw)?;
        claim += greedy_row(
            buf,
            &raw,
            ids[48 + i] as usize,
            &score,
            token[i],
            &mut dst[i * SCORES..(i + 1) * SCORES],
        )?;
    }
    let b = prove(&mut tr, table, claim, &second)?;
    let mut check = Tape::new(Some(tr.bytes), &model, &q);
    check.seed(domain);
    check.raw(&mut root)?;
    Root::send(&mut check, label, len, vec![])?;
    check.coins("choice rows");
    for (n, end) in [(ROWS * STRIDE, &a), (16 * SCORES, &b)] {
        let y = check.send(ZERO)?;
        let got = sc::read(&mut check, y, n)?;
        if got.r != end.r
            || got.value != end.value
            || check.send(ZERO)? != end.last[0]
            || check.send(ZERO)? != end.last[1]
        {
            return Err("choice transcript".into());
        }
    }
    if check.offset() != check.bytes.len() {
        return Err("trailing choice transcript".into());
    }
    println!("{{\"router_rows\":{ROWS},\"router_rounds\":{},\"greedy_rows\":16,\"score_rounds\":{},\"ms\":{:.3},\"endpoints_checked\":true,\"opened\":false}}",a.r.len(),b.r.len(),millis(start));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn score_sign_endpoint_and_ties() -> Result<()> {
        let scores = [-32f32, 1., 1., -1., 0.];
        let order = scores.map(|v| {
            if v < 0. {
                !v.to_bits()
            } else {
                v.to_bits() ^ (1 << 31)
            }
        });
        let raw = scores.map(f32::to_le_bytes).concat();
        let mut rng = Coins::new(&[23; 32]);
        let weights = point(&mut rng, 3);
        let winner = 1;
        assert!(crate::q4_choice_template::greedy(&order, 2).is_err());
        let margins = crate::q4_choice_template::greedy(&order, winner)?;
        let mut buf = margins
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let mut dst = [[ZERO; 2]; 5];
        let token = rng.f();
        for ok in [true, false] {
            let r = greedy_row(&buf, &raw, winner, &weights, token, &mut dst)?;
            assert_eq!(r == dst.iter().fold(ZERO, |a, &[s, m]| a + s * m), ok);
            buf[8] ^= 1;
        }
        Ok(())
    }
}

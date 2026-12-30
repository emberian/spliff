//! A private, streaming check of the evaluation part of the block fold.
//! Each endpoint factors over block b, ring j and coefficient t. Commit
//! V[b,t] = sum_j middle[j] * bit[b,j,t] before drawing any ring challenge.
//! On replay check both the scalar endpoint and sum_b gamma[b] * V[b]
//! against the one folded data block. Neither relation is a public opening.
use crate::{
    descriptor::{Part, BLOCK_BITS, BLOCK_BYTES},
    field::{eq, F, ONE, ZERO},
    ntt::{hide, Challenge, Image, BLIND, D},
    outer::encode_f,
    qwen4::{blocks::OrderedRoot, scan},
    sumcheck::{dot, Pair},
    transcript::Tape,
    Result,
};
use rayon::prelude::*;
use std::path::Path;

const LABEL: &str = "qwen4/text/bitness evaluation pairs/v1";
const DIGITS: usize = 2 * 12 * D;
const _: () = assert!(BLOCK_BITS == D * D && D == 256);

struct Axes {
    low: [Vec<F>; 2],
    middle: [Vec<F>; 2],
    high: Vec<Pair>,
    top: Vec<Pair>,
}

fn factors(s: &[F], r: &[F]) -> [Vec<F>; 2] {
    let y = eq(r);
    let x = eq(s).into_iter().zip(&y).map(|(a, &b)| a * b).collect();
    [x, y]
}

fn high(s: &[F], r: &[F]) -> Vec<Pair> {
    let [x, y] = factors(s, r);
    x.into_iter().zip(y).map(|(a, b)| [a, b]).collect()
}

impl Axes {
    fn new(s: &[F], r: &[F]) -> Self {
        assert!(s.len() == r.len() && (16..=38).contains(&r.len()));
        let mid = 16 + (s.len() - 16) / 2;
        Self {
            low: factors(&s[..8], &r[..8]),
            middle: factors(&s[8..16], &r[8..16]),
            high: high(&s[16..mid], &r[16..mid]),
            top: high(&s[mid..], &r[mid..]),
        }
    }

    fn endpoints(&self, block: usize, v: &[F]) -> Pair {
        let a = self.high[block % self.high.len()];
        let b = self.top[block / self.high.len()];
        [
            a[0] * b[0] * dot(&self.low[0], &v[..D]),
            a[1] * b[1] * (dot(&self.low[1], &v[D..]) - ONE),
        ]
    }

    fn batch(&self, root: &mut OrderedRoot, packed: &[u8]) -> Result<Vec<F>> {
        if packed.is_empty() || !packed.len().is_multiple_of(BLOCK_BYTES) {
            return Err("partial evaluation block".into());
        }
        let n = packed.len() / BLOCK_BYTES;
        let mut values = vec![ZERO; n * 2 * D];
        values
            .par_chunks_exact_mut(2 * D)
            .zip(packed.par_chunks_exact(BLOCK_BYTES))
            .for_each(|(v, bytes)| {
                for (j, ring) in bytes.chunks_exact(D / 8).enumerate() {
                    let a = self.middle[0][j];
                    let b = self.middle[1][j];
                    for (k, word) in ring.chunks_exact(8).enumerate() {
                        let mut w = u64::from_le_bytes(word.try_into().unwrap());
                        while w != 0 {
                            let t = k * 64 + w.trailing_zeros() as usize;
                            v[t] += a;
                            v[D + t] += b;
                            w &= w - 1;
                        }
                    }
                }
            });
        let mut digits = Vec::with_capacity(n * DIGITS);
        for &v in &values {
            encode_f(&mut digits, v);
        }
        root.push(&digits)?;
        Ok(values)
    }
}

pub struct Evaluations {
    axes: Axes,
    image: Image,
    blind: Vec<i64>,
    replay: OrderedRoot,
    remaining: Pair,
    folded: Vec<F>,
    next: usize,
}

impl Evaluations {
    pub fn commit(
        tr: &mut Tape,
        streams: &[(&Path, &[Part])],
        column_bytes: usize,
        s: &[F],
        r: &[F],
        target: Pair,
    ) -> Result<Self> {
        let axes = Axes::new(s, r);
        let blocks: usize = streams
            .iter()
            .map(|(_, parts)| {
                parts
                    .iter()
                    .map(|p| p.bytes)
                    .sum::<usize>()
                    .next_multiple_of(column_bytes)
                    / BLOCK_BYTES
            })
            .sum();
        let new_root = || OrderedRoot::with_len(LABEL, blocks * DIGITS + BLIND);
        let mut root = new_root();
        let mut remaining = target;
        let mut next = 0;
        for &(src, parts) in streams {
            scan(src, parts, column_bytes, 1, |packed| {
                let values = axes.batch(&mut root, packed)?;
                for v in values.chunks_exact(2 * D) {
                    let pair = axes.endpoints(next, v);
                    remaining[0] -= pair[0];
                    remaining[1] -= pair[1];
                    next += 1;
                }
                Ok(())
            })?;
        }
        if remaining != [ZERO; 2] || next != blocks {
            return Err("block evaluations disagree with bitness endpoints".into());
        }
        let mut blind = vec![];
        hide(&mut blind);
        root.push(&blind)?;
        let image = root.finish()?;
        let mut bytes = image
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect::<Vec<_>>();
        tr.raw(&mut bytes)?;
        Ok(Self {
            axes,
            image,
            blind,
            replay: new_root(),
            remaining: target,
            folded: vec![ZERO; 2 * D],
            next: 0,
        })
    }

    pub fn batch(&mut self, packed: &[u8], coins: &[Challenge]) -> Result<()> {
        if packed.len() != coins.len() * BLOCK_BYTES {
            return Err("evaluation challenge count".into());
        }
        let values = self.axes.batch(&mut self.replay, packed)?;
        let (sum, folded) = values
            .par_chunks_exact(2 * D)
            .zip(coins)
            .enumerate()
            .fold(
                || ([ZERO; 2], vec![ZERO; 2 * D]),
                |(mut sum, mut folded), (i, (v, coin))| {
                    let pair = self.axes.endpoints(self.next + i, v);
                    sum[0] += pair[0];
                    sum[1] += pair[1];
                    for (dst, row) in folded.chunks_exact_mut(D).zip(v.chunks_exact(D)) {
                        for (x, y) in dst.iter_mut().zip(coin.apply_f(row, false)) {
                            *x += y;
                        }
                    }
                    (sum, folded)
                },
            )
            .reduce(
                || ([ZERO; 2], vec![ZERO; 2 * D]),
                |(a, mut x), (b, y)| {
                    for (u, v) in x.iter_mut().zip(y) {
                        *u += v;
                    }
                    ([a[0] + b[0], a[1] + b[1]], x)
                },
            );
        for (x, y) in self.folded.iter_mut().zip(folded) {
            *x += y;
        }
        self.remaining[0] -= sum[0];
        self.remaining[1] -= sum[1];
        self.next += coins.len();
        Ok(())
    }

    pub fn finish(mut self, data: &[i64]) -> Result<()> {
        self.replay.push(&self.blind)?;
        if self.replay.finish()? != self.image || self.remaining != [ZERO; 2] {
            return Err("evaluation commitment replay".into());
        }
        if data.len() != BLOCK_BITS {
            return Err("folded evaluation length".into());
        }
        for (v, middle) in self.folded.chunks_exact(D).zip(self.axes.middle) {
            for (t, &want) in v.iter().enumerate() {
                let got = middle
                    .iter()
                    .zip(data.chunks_exact(D))
                    .fold(ZERO, |sum, (&w, ring)| sum + w.times(ring[t]));
                if got != want {
                    return Err("folded ring evaluation".into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ntt::{fold, RootKey},
        transcript::Coins,
    };
    use std::fs;

    #[test]
    fn streamed_pair_matches_dense_root_and_fold() -> Result<()> {
        let path = std::env::temp_dir().join(format!("q4-evals-{}", std::process::id()));
        fs::create_dir(&path)?;
        let mut rng = Coins::new(&[49; 32]);
        let mut bytes: Vec<u8> = (0..(2 * BLOCK_BYTES + 133))
            .map(|_| rng.word() as u8)
            .collect();
        let a = [Part {
            name: "weights".into(),
            bytes: BLOCK_BYTES + 3,
        }];
        let b = [Part {
            name: "online".into(),
            bytes: bytes.len() - a[0].bytes,
        }];
        fs::write(path.join("weights"), &bytes[..a[0].bytes])?;
        fs::write(path.join("online"), &bytes[a[0].bytes..])?;
        let online = bytes.split_off(a[0].bytes);
        bytes.resize(2 * BLOCK_BYTES, 0);
        bytes.extend(online);
        bytes.resize(4 * BLOCK_BYTES, 0);
        let streams = [
            (path.as_path(), a.as_slice()),
            (path.as_path(), b.as_slice()),
        ];
        let s: Vec<_> = (0..19).map(|_| rng.f()).collect();
        let r: Vec<_> = (0..19).map(|_| rng.f()).collect();
        let cols: Vec<Vec<i64>> = bytes
            .chunks_exact(BLOCK_BYTES)
            .map(|buf| {
                buf.iter()
                    .flat_map(|b| (0..8).map(move |j| i64::from((b >> j) & 1)))
                    .collect()
            })
            .collect();
        let (x, y) = (eq(&s), eq(&r));
        let mut target = [ZERO; 2];
        for (i, &v) in cols.iter().flatten().enumerate() {
            target[0] += (x[i] * y[i]).times(v);
            target[1] += y[i].times(v - 1);
        }
        let run = |target: Pair| {
            let mut tr = Tape::new(None, b"model", b"request");
            let e = Evaluations::commit(&mut tr, &streams, BLOCK_BYTES, &s, &r, target)?;
            let coins = Challenge::batch(&mut tr.coins("fold"), 4);
            Ok::<_, Box<dyn std::error::Error>>((e, coins))
        };
        assert!(run([target[0] + ONE, target[1]]).is_err());
        assert!(run([target[0], target[1] + ONE]).is_err());
        let (mut e, coins) = run(target)?;
        let a = eq(&s[8..16]);
        let b = eq(&r[8..16]);
        let mut digits = Vec::new();
        for col in &cols {
            for weighted in [true, false] {
                for t in 0..D {
                    let mut sum = ZERO;
                    for j in 0..D {
                        if col[j * D + t] == 1 {
                            sum += if weighted { a[j] * b[j] } else { b[j] };
                        }
                    }
                    encode_f(&mut digits, sum);
                }
            }
        }
        digits.extend_from_slice(&e.blind);
        assert_eq!(
            RootKey::new(LABEL, digits.len()).commit(&digits, false),
            e.image
        );
        let cut = 3 * BLOCK_BYTES;
        e.batch(&bytes[..cut], &coins[..3])?;
        e.batch(&bytes[cut..], &coins[3..])?;
        e.finish(&fold(&cols, &coins, false))?;
        let (mut e, coins) = run(target)?;
        e.batch(&bytes, &coins)?;
        let mut z = fold(&cols, &coins, false);
        z[BLOCK_BITS - 1] += 1;
        assert!(e.finish(&z).is_err());
        let (mut e, coins) = run(target)?;
        bytes[cut - 1] ^= 1;
        e.batch(&bytes, &coins)?;
        assert!(e.finish(&fold(&cols, &coins, false)).is_err());
        fs::remove_dir_all(path)?;
        Ok(())
    }
}

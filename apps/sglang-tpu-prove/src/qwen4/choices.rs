//! Positive-cone constraints for private routing and greedy scores. The
//! inputs are order keys derived from observed finite FP32 values. Tying
//! these inputs to the preceding operators remains a separate obligation.
use crate::{
    positive_cone::{Cone, Mode, Wire},
    Result,
};
use std::io::{BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const VOCAB: usize = 248_320;
const EXPERTS: usize = 256;
const K: usize = 8;

// Canonicalize both signed zeros. Flip the sign bit for positive numbers,
// complement the entire encoding for negatives, then compare unsigned.
fn order(x: f32) -> Result<u32> {
    if !x.is_finite() {
        return Err("nonfinite choice score".into());
    }
    Ok(if x < 0.0 {
        !x.to_bits()
    } else if x == 0.0 {
        1 << 31
    } else {
        x.to_bits() ^ (1 << 31)
    })
}

// The low limb also holds an expert ID tie breaker for the router.
// Each individual wire fits in an i32, including the low 24 bits.
#[derive(Clone, Copy)]
struct Value<const LOW: u8> {
    hi: Wire,
    lo: Wire,
}

impl<const LOW: u8> Value<LOW> {
    fn alloc(c: &mut Cone, n: u64) -> Self {
        Self {
            hi: c.alloc((n >> LOW) as i32, 16, 0),
            lo: c.alloc((n % (1 << LOW)) as i32, LOW, 0),
        }
    }

    fn value(self) -> u64 {
        ((self.hi.x as u64) << LOW) + self.lo.x as u64
    }

    fn term(self, c: &mut Cone, sign: i32) {
        c.lin(self.hi, sign * (1 << LOW));
        c.lin(self.lo, sign);
    }

    fn gated(self, c: &mut Cone, b: Wire, sign: i32) {
        c.prod(b, self.hi, sign * (1 << LOW));
        c.prod(b, self.lo, sign);
    }

    fn compare(self, c: &mut Cone, rhs: Self, strict: bool) {
        let margin = self.value().saturating_sub(rhs.value() + u64::from(strict));
        let slack = Self::alloc(c, margin);
        self.term(c, 1);
        rhs.term(c, -1);
        slack.term(c, -1);
        c.end(-i32::from(strict));
    }
}

fn greedy(scores: &[u32], winner: usize) -> Result<Cone> {
    if winner >= scores.len() {
        return Err("winner out of range".into());
    }
    let mut c = Cone::new(Mode::Prove);
    let best = Value::<16>::alloc(&mut c, scores[winner].into());
    for (i, &key) in scores.iter().enumerate() {
        if i != winner {
            let other = Value::<16>::alloc(&mut c, key.into());
            best.compare(&mut c, other, i < winner);
        }
    }
    Ok(c)
}

fn router(scores: &[u32], ids: &[usize; K]) -> Result<Cone> {
    if scores.len() != EXPERTS || ids.iter().any(|&i| i >= EXPERTS) {
        return Err("router geometry".into());
    }
    let mut c = Cone::new(Mode::Prove);
    let mut keys = Vec::with_capacity(EXPERTS);
    for (i, &score) in scores.iter().enumerate() {
        // Stable descending order prefers the lower expert ID.
        let key = (u64::from(score) << 8) + (255 - i) as u64;
        let x = Value::<24>::alloc(&mut c, key);
        let low = c.alloc((score & 65535) as i32, 16, 0);
        c.equation(&[(x.lo, 1), (low, -256)], i as i32 - 255);
        keys.push(x);
    }
    let mut ranks = Vec::with_capacity(K);
    let mut selected = Vec::with_capacity(K);
    for &id in ids {
        let rank: Vec<_> = (0..EXPERTS)
            .map(|i| c.alloc(i32::from(i == id), 1, 0))
            .collect();
        for &b in &rank {
            c.lin(b, 1);
        }
        c.end(-1);
        let value = Value::<24>::alloc(&mut c, keys[id].value());
        for (&key, &b) in keys.iter().zip(&rank) {
            key.gated(&mut c, b, 1);
        }
        value.term(&mut c, -1);
        c.end(0);
        selected.push(value);
        ranks.push(rank);
    }
    for pair in selected.windows(2) {
        pair[0].compare(&mut c, pair[1], true);
    }
    let cut = selected[K - 1];
    for (i, &key) in keys.iter().enumerate() {
        let hit = ids.contains(&i);
        let b = c.alloc(i32::from(hit), 1, 0);
        for rank in &ranks {
            c.lin(rank[i], 1);
        }
        c.lin(b, -1);
        c.end(0);
        // (1 - b) * (cut - key - 1) = nonnegative slack.
        let slack = Value::<24>::alloc(
            &mut c,
            if hit {
                0
            } else {
                cut.value().saturating_sub(key.value() + 1)
            },
        );
        cut.term(&mut c, 1);
        key.term(&mut c, -1);
        cut.gated(&mut c, b, -1);
        key.gated(&mut c, b, 1);
        c.lin(b, 1);
        slack.term(&mut c, -1);
        c.end(-1);
    }
    Ok(c)
}

// Evaluate the actual equations locally. This does not construct a transcript.
fn check(c: &Cone) -> Result<()> {
    let read = |i: u32| i64::from(c.values[i as usize]);
    let (mut linear, mut products) = (0, 0);
    for (cell, &x) in c.cells.iter().zip(&c.values) {
        if !(0..1i64 << cell.bits).contains(&(i64::from(x) + i64::from(cell.bias))) {
            return Err("choice range".into());
        }
    }
    for gate in &c.gates {
        let mut total = i64::from(gate.constant);
        for &(i, a) in &c.linear[linear..gate.linear as usize] {
            total += read(i) * i64::from(a);
        }
        for &(i, j, a) in &c.products[products..gate.products as usize] {
            total += read(i) * read(j) * i64::from(a);
        }
        if total != 0 {
            return Err("choice constraint failed".into());
        }
        linear = gate.linear as usize;
        products = gate.products as usize;
    }
    Ok(())
}

fn read_scores(src: &mut impl Read, n: usize) -> Result<Vec<u32>> {
    let mut raw = vec![0; 4 * n];
    src.read_exact(&mut raw)?;
    raw.chunks_exact(4)
        .map(|w| order(f32::from_le_bytes(w.try_into().unwrap())))
        .collect()
}

fn pack(c: &Cone, dst: &mut impl Write) -> Result<()> {
    let mut word = 0u64;
    let mut used = 0;
    for (cell, &value) in c.cells.iter().zip(&c.values) {
        word |= ((i64::from(value) + i64::from(cell.bias)) as u64) << used;
        used += cell.bits;
        while used >= 8 {
            dst.write_all(&[word as u8])?;
            word >>= 8;
            used -= 8;
        }
    }
    if used != 0 {
        dst.write_all(&[word as u8])?;
    }
    Ok(())
}

pub fn audit(mut src: impl Read, path: Option<&Path>) -> Result<()> {
    let mut output = path
        .map(|p| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(p)
        })
        .transpose()?
        .map(BufWriter::new);
    let mut header = [0; 8];
    src.read_exact(&mut header)?;
    if &header != b"Q4CHOICE" {
        return Err("choice input format".into());
    }
    let mut bits = 0;
    let mut equations = 0;
    let mut inspect = |c: Cone| {
        bits += c.bits;
        equations += c.gates.len();
        check(&c)?;
        if let Some(dst) = output.as_mut() {
            pack(&c, dst)?;
        }
        Ok::<_, Box<dyn std::error::Error>>(())
    };
    for _ in 0..40 * 64 {
        let scores = read_scores(&mut src, EXPERTS)?;
        let mut ids = [0; K];
        src.read_exact(&mut ids)?;
        inspect(router(&scores, &ids.map(usize::from))?)?;
    }
    for _ in 0..16 {
        let scores = read_scores(&mut src, VOCAB)?;
        let mut id = [0; 4];
        src.read_exact(&mut id)?;
        inspect(greedy(&scores, u32::from_le_bytes(id) as usize)?)?;
    }
    if src.read(&mut [0])? != 0 {
        return Err("trailing choice bytes".into());
    }
    if let Some(mut dst) = output {
        dst.flush()?;
    }
    println!("{{\"router_rows\":2560,\"greedy_rows\":16,\"vocab\":{VOCAB},\"equations\":{equations},\"witness_bits\":{bits}}}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_order_and_greedy_ties() {
        let scores =
            [-f32::MAX, -1.0, -0.0, 0.0, f32::MIN_POSITIVE, f32::MAX].map(|v| order(v).unwrap());
        assert!(scores.windows(2).all(|a| a[0] <= a[1]));
        assert_eq!(scores[2], scores[3]);
        assert!(order(f32::NAN).is_err() && order(f32::INFINITY).is_err());
        check(&greedy(&scores[..4], 2).unwrap()).unwrap();
        assert!(check(&greedy(&scores[..4], 3).unwrap()).is_err());
        assert!(check(&greedy(&scores, 0).unwrap()).is_err());
        assert!(greedy(&scores, 6).is_err());
    }

    #[test]
    fn packed_witness_matches_every_cell() {
        let scores = [0; EXPERTS];
        for c in [
            router(&scores, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap(),
            greedy(&[u32::MAX, 0, 0x8070_3020], 0).unwrap(),
        ] {
            check(&c).unwrap();
            let mut buf = Vec::new();
            pack(&c, &mut buf).unwrap();
            assert_eq!(buf.len(), c.bits.div_ceil(8));
            for (cell, value) in c.cells.iter().zip(&c.values) {
                for j in 0..cell.bits {
                    let b = (cell.start + j) as usize;
                    assert_eq!(
                        (buf[b / 8] >> (b % 8)) & 1,
                        ((value + cell.bias) >> j) as u8 & 1
                    );
                }
            }
        }
    }

    #[test]
    fn top_eight_and_rank_order() {
        let mut scores = [0; EXPERTS];
        scores[255] = u32::MAX;
        let ids = [255, 0, 1, 2, 3, 4, 5, 6];
        let mut c = router(&scores, &ids).unwrap();
        check(&c).unwrap();
        *c.values.last_mut().unwrap() ^= 1;
        assert!(check(&c).is_err());
        for bad in [
            [255, 1, 0, 2, 3, 4, 5, 6],
            [255, 0, 1, 2, 3, 4, 5, 5],
            [255, 0, 1, 2, 3, 4, 5, 7],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ] {
            assert!(check(&router(&scores, &bad).unwrap()).is_err());
        }
    }
}

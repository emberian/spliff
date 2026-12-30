//! Choice equations in packed cell order. Router scores and selected IDs
//! affect the private assignments only. The greedy winner is public.
use crate::{
    positive_cone::{Cone, Mode, Wire},
    transcript::Check,
};

pub const VOCAB: usize = 248_320;
pub const EXPERTS: usize = 256;
pub const K: usize = 8;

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

pub fn greedy(scores: &[u32], winner: usize) -> Check<Cone> {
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

pub fn router(scores: &[u32], ids: &[usize; K]) -> Check<Cone> {
    router_circuit(scores, ids, Mode::Prove)
}

pub fn template() -> Cone {
    router_circuit(&[0; EXPERTS], &[0; K], Mode::Verify).unwrap()
}

fn router_circuit(scores: &[u32], ids: &[usize; K], mode: Mode) -> Check<Cone> {
    if scores.len() != EXPERTS || ids.iter().any(|&i| i >= EXPERTS) {
        return Err("router geometry".into());
    }
    let mut c = Cone::new(mode);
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

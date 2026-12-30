//! The ordered router uses the same cutoff as the set-only fixture.
//! Bind the eight selected keys to the mask without a dense selector
//! matrix. Greedy winners are public and only their margins are stored.
use crate::{
    positive_cone::{Cone, Mode, Wire},
    transcript::Check,
};

pub const VOCAB: usize = 248_320;
pub const EXPERTS: usize = 256;
pub const K: usize = 8;
pub const SIDE: usize = 16;
pub const PRODUCT_BITS: usize = 10;
pub const GATE_BITS: usize = 9;

const RADIX: i32 = 1 << 20;

// Two 20-bit limbs allow multiplication by a moment coefficient <= 256
// in a single signed i32 gate coefficient.
#[derive(Clone, Copy)]
struct Key(Wire, Wire);

impl Key {
    fn alloc(c: &mut Cone, n: i64) -> Self {
        Self(
            c.alloc((n >> 20) as i32, 20, 0),
            c.alloc((n & 0xfffff) as i32, 20, 0),
        )
    }
    fn value(self) -> i64 {
        i64::from(self.0.x) * i64::from(RADIX) + i64::from(self.1.x)
    }
    fn linear(self, c: &mut Cone, a: i32) {
        c.lin(self.0, a * RADIX);
        c.lin(self.1, a);
    }
    fn product(self, c: &mut Cone, b: Wire, a: i32) {
        c.prod(b, self.0, a * RADIX);
        c.prod(b, self.1, a);
    }
}

pub fn greedy(scores: &[u32], winner: usize) -> Check<Vec<u32>> {
    let best = *scores.get(winner).ok_or("winner out of range")?;
    scores
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != winner)
        .map(|(i, &x)| {
            best.checked_sub(x)
                .and_then(|d| d.checked_sub(u32::from(i < winner)))
                .ok_or("greedy comparison")
        })
        .collect()
}

pub fn router(scores: &[u32], ids: &[usize; K]) -> Check<Cone> {
    router_circuit(scores, ids, Mode::Prove)
}

pub fn template() -> Cone {
    router_circuit(&[0; EXPERTS], &[0; K], Mode::Verify).unwrap()
}

// Representatives of id^1 through id^8 modulo 257. Constrain the
// remainder to [0,256] so each integer representative is unique.
fn powers(c: &mut Cone, id: Wire) -> [Wire; K] {
    let mut p = [id; K];
    for j in 1..K {
        let v = p[j - 1].x * id.x;
        let q = c.alloc(v / 257, 8, 0);
        p[j] = c.alloc(v % 257, 9, 0);
        let rest = c.alloc(256 - p[j].x, 9, 0);
        c.prod(p[j - 1], id, 1);
        c.equation(&[(q, -257), (p[j], -1)], 0);
        c.equation(&[(rest, 1), (p[j], 1)], -256);
    }
    p
}

fn router_circuit(scores: &[u32], ids: &[usize; K], mode: Mode) -> Check<Cone> {
    if scores.len() != EXPERTS || ids.iter().any(|&i| i >= EXPERTS) {
        return Err("router geometry");
    }
    let mut c = Cone::new(mode);
    // Keep all the 16-by-16 factors contiguous for the projection transpose.
    let mut factors = Vec::with_capacity(K * SIDE * 2);
    for &id in ids {
        for v in [id / SIDE, id % SIDE] {
            for j in 0..SIDE {
                let b = c.alloc(i32::from(j == v), 1, 0);
                factors.push(b);
                c.lin(b, 1);
            }
            c.end(-1);
        }
    }
    let rank_ids = ids.map(|i| c.alloc(i as i32, 8, 0));
    for (rank, &id) in factors.chunks_exact(2 * SIDE).zip(&rank_ids) {
        for (j, &factor) in rank.iter().enumerate() {
            let a = if j < SIDE { j * SIDE } else { j - SIDE };
            c.lin(factor, a as i32);
        }
        c.equation(&[(id, -1)], 0);
    }
    // The low eight bits of each key are 255-i. Store only the
    // probability itself for each expert, split into 20 and 12 bits.
    let scores: Vec<_> = scores
        .iter()
        .map(|&x| {
            (
                c.alloc((x >> 12) as i32, 20, 0),
                c.alloc((x & 4095) as i32, 12, 0),
            )
        })
        .collect();
    let key = |i: usize| {
        (i64::from(scores[i].0.x) << 20) + (i64::from(scores[i].1.x) << 8) + 255 - i as i64
    };
    let selected = ids.map(|i| Key::alloc(&mut c, key(i)));
    for pair in selected.windows(2) {
        let gap = Key::alloc(&mut c, (pair[0].value() - pair[1].value() - 1).max(0));
        pair[0].linear(&mut c, 1);
        pair[1].linear(&mut c, -1);
        gap.linear(&mut c, -1);
        c.end(-1);
    }
    let cut = selected[K - 1];
    let mask: Vec<_> = (0..EXPERTS)
        .map(|i| c.alloc(i32::from(ids.contains(&i)), 1, 0))
        .collect();
    for &b in &mask {
        c.lin(b, 1);
    }
    c.end(-(K as i32));
    let mut margins = Vec::with_capacity(EXPERTS);
    for (i, &b) in mask.iter().enumerate() {
        let d = key(i) - cut.value();
        let m = Key::alloc(&mut c, if d >= 0 { d } else { -1 - d });
        // key - cut = b * (2m + 1) - m - 1.
        m.product(&mut c, b, 2);
        m.linear(&mut c, -1);
        cut.linear(&mut c, 1);
        c.equation(
            &[(b, 1), (scores[i].0, -RADIX), (scores[i].1, -256)],
            i as i32 - 256,
        );
        margins.push(m);
    }

    // Newton's identities modulo 257 determine the multiset of eight
    // IDs from their first eight power sums. For those distinct IDs the
    // degree 0..7 Vandermonde determinant is nonzero modulo 257, hence
    // also nonzero over the rationals. All sums below fit in 59 bits,
    // so the circuit enforces integer equalities. In the value moments
    // use m + key - cut + 1, zero off the mask and 2*(key-cut)+1 on it.
    let rank_powers = rank_ids.map(|id| powers(&mut c, id));
    let mut coeff = [1i32; EXPERTS];
    for j in 0..K {
        let mut constant = 0;
        for (i, &a) in coeff.iter().enumerate() {
            margins[i].linear(&mut c, a);
            c.lin(scores[i].0, a * RADIX);
            c.lin(scores[i].1, a * 256);
            cut.linear(&mut c, -a);
            constant += a * (256 - i as i32);
        }
        for (&value, p) in selected.iter().zip(&rank_powers) {
            if j == 0 {
                value.linear(&mut c, -2);
                cut.linear(&mut c, 2);
                constant -= 1;
            } else {
                value.product(&mut c, p[j - 1], -2);
                cut.product(&mut c, p[j - 1], 2);
                c.lin(p[j - 1], -1);
            }
        }
        c.end(constant);
        for (i, a) in coeff.iter_mut().enumerate() {
            *a = *a * i as i32 % 257;
            c.lin(mask[i], *a);
        }
        for p in &rank_powers {
            c.lin(p[j], -1);
        }
        c.end(0);
    }
    Ok(c)
}

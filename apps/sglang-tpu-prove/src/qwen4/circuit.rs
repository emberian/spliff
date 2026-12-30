//! Reduced two-channel integer circuit. The first layer uses a scalar
//! delta update with beta=1/2. The second averages the causal prefix.
//! All matrix products, division remainders, selections and margins are
//! constrained. Only embedding indices and winners vary across requests.
use crate::{
    descriptor::{BLOCK_BITS, SMALL_EXPERTS as E, SMALL_K as K, SMALL_VOCAB as V},
    positive_cone::{Cone, Mode, Wire},
    transcript::Check,
};

type Row = [Wire; 2];

// A layer contributes nine aligned rows per token. The matrix and
// projection endpoints repeat across positions even though their gate
// weights, recurrent inputs and the public winner may differ.
pub const TILE: usize = 16;
pub struct RightRows {
    pub rows: Vec<[u32; TILE]>,
    pub indices: Vec<usize>,
}
impl RightRows {
    fn compile(c: &Cone) -> Self {
        let mut index = std::collections::BTreeMap::new();
        let mut rows = vec![];
        assert_eq!(c.products.len() % TILE, 0);
        let indices = c
            .products
            .chunks_exact(TILE)
            .map(|chunk| {
                let row = std::array::from_fn(|j| chunk[j].1);
                *index.entry(row).or_insert_with(|| {
                    rows.push(row);
                    rows.len() - 1
                })
            })
            .collect();
        Self { rows, indices }
    }
}

pub struct Circuit {
    pub right: RightRows,
    pub cone: Cone,
    embeddings: [Row; V],
    inputs: Vec<usize>,
    winners: Vec<(usize, usize, [Wire; V])>,
}

fn dot(c: &mut Cone, a: Row, b: Row) -> Wire {
    let x = c.int(a[0].x * b[0].x + a[1].x * b[1].x, 17);
    for j in 0..2 {
        c.prod(a[j], b[j], 1);
    }
    c.equation(&[(x, -1)], 0);
    x
}

fn route(c: &mut Cone, scores: &[Wire; E]) -> [Wire; E] {
    let (_, mask) = c.top_mask(scores, K, 17);
    mask.try_into().unwrap()
}

impl Circuit {
    pub fn build(ids: &[u32; 64], weights: Option<&[u8]>) -> Check<Self> {
        if ids.iter().any(|&id| id as usize >= V) {
            return Err("fixture token range");
        }
        let proving = weights.is_some();
        let mut c = Cone::new(if proving { Mode::Prove } else { Mode::Verify });
        // The model stores raw little-endian two's complement nibbles and
        // bytes. Split off the sign before allocating signed circuit cells.
        let mut parts = vec![];
        for part in crate::descriptor::small_layout() {
            let n = if part.name.ends_with("down_proj") {
                4
            } else {
                8
            };
            let mut raw = vec![];
            for _ in 0..part.bytes * 8 / n {
                let x = weights.map_or(0, |w| (w[c.bits / 8] >> (c.bits % 8)) as i32);
                let sign = 1 << (n - 1);
                let lo = c.alloc(x & (sign - 1), (n - 1) as u8, 0);
                let hi = c.alloc(i32::from(x & sign != 0), 1, 0);
                raw.push((lo, hi, n));
            }
            parts.push(raw);
        }
        c.bits = BLOCK_BITS;
        let mut matrices = vec![];
        for part in parts {
            let mut rows = vec![];
            for row in part.chunks_exact(2) {
                let pair: Row = std::array::from_fn(|j| {
                    let (lo, hi, n) = row[j];
                    let scale = 1 << (n - 1);
                    let out = c.int(lo.x - scale * hi.x, n as u8);
                    c.equation(&[(lo, 1), (hi, -scale), (out, -1)], 0);
                    out
                });
                rows.push(pair);
            }
            matrices.push(rows);
        }
        let embeddings: [Row; V] = matrices[0].as_slice().try_into().unwrap();
        let mut inputs = vec![];
        let mut states: Vec<Row> = ids
            .iter()
            .map(|&id| {
                std::array::from_fn(|j| {
                    let x = embeddings[id as usize][j];
                    let z = c.int(x.x, 8);
                    inputs.push(c.linear.len());
                    c.equation(&[(x, 1), (z, -1)], 0);
                    z
                })
            })
            .collect();
        let zero = c.int(0, 8);
        c.equation(&[(zero, 1)], 0);
        for layer in 0..2 {
            let mut prev = [zero; 2];
            let mut sum = [zero; 2];
            for (t, state) in states.iter_mut().enumerate() {
                let x: Row = std::array::from_fn(|j| {
                    let (numerator, divisor) = if layer == 0 {
                        (prev[j].x + state[j].x, 2)
                    } else {
                        let total = c.int(sum[j].x + state[j].x, 15);
                        c.equation(&[(sum[j], 1), (state[j], 1), (total, -1)], 0);
                        sum[j] = total;
                        (total.x, t as i32 + 1)
                    };
                    let q = c.int(numerator.div_euclid(divisor), 8);
                    let r = c.alloc(
                        numerator.rem_euclid(divisor),
                        if layer == 0 { 1 } else { 6 },
                        0,
                    );
                    if layer != 0 {
                        let slack = c.alloc(divisor - 1 - r.x, 6, 0);
                        c.equation(&[(r, 1), (slack, 1)], 1 - divisor);
                    }
                    if layer == 0 {
                        c.lin(prev[j], 1);
                        c.lin(state[j], 1);
                    } else {
                        c.lin(sum[j], 1);
                    }
                    c.equation(&[(q, -divisor), (r, -1)], 0);
                    q
                });
                prev = x;
                let scores = std::array::from_fn(|i| dot(&mut c, x, matrices[1 + 2 * layer][i]));
                let selected = route(&mut c, &scores);
                let inputs: [Row; E] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let u = c.int(selected[i].x * x[j].x, 8);
                        c.prod(selected[i], x[j], 1);
                        c.equation(&[(u, -1)], 0);
                        u
                    })
                });
                *state = std::array::from_fn(|j| {
                    let mut total = 128 * x[j].x;
                    for (i, row) in inputs.iter().enumerate() {
                        for (&v, &w) in row.iter().zip(&matrices[2 + 2 * layer][2 * i + j]) {
                            c.prod(v, w, 1);
                            total += v.x * w.x;
                        }
                    }
                    // The unsigned remainder fixes floor division for both signs.
                    let value = c.int(total >> 8, 8);
                    let rem = c.alloc(total & 255, 8, 0);
                    c.equation(&[(x[j], 128), (value, -256), (rem, -1)], 0);
                    value
                });
            }
        }
        let mut winners = vec![];
        for t in 47..63 {
            let scores: [Wire; V] = std::array::from_fn(|i| dot(&mut c, states[t], matrices[5][i]));
            let winner = ids[t + 1] as usize;
            if proving && (0..V).max_by_key(|&j| (scores[j].x, -(j as i32))) != Some(winner) {
                return Err("wrong greedy output");
            }
            winners.push((c.linear.len(), c.gates.len(), scores));
            c.winner(&scores, Some(winner), 17);
        }
        Ok(Self {
            right: RightRows::compile(&c),
            cone: c,
            embeddings,
            inputs,
            winners,
        })
    }

    pub fn bind(&mut self, ids: &[u32; 64]) -> Check<()> {
        if ids.iter().any(|&id| id as usize >= V) {
            return Err("fixture token range");
        }
        for (i, &at) in self.inputs.iter().enumerate() {
            self.cone.linear[at].0 = self.embeddings[ids[i / 2] as usize][i % 2].i;
        }
        for (&winner, &(linear, gate, scores)) in ids[48..].iter().zip(&self.winners) {
            let w = winner as usize;
            for slot in 0..V - 1 {
                let other = slot + usize::from(slot >= w);
                self.cone.linear[linear + 3 * slot].0 = scores[w].i;
                self.cone.linear[linear + 3 * slot + 1].0 = scores[other].i;
                self.cone.gates[gate + slot].constant = -i32::from(other < w);
            }
        }
        Ok(())
    }
}

#[test]
fn rebinding_moves_both_logits_and_preserves_slack_slots() {
    let mut c = Circuit::build(&[0; 64], None).unwrap();
    for start in [1, 15, 0] {
        let ids = std::array::from_fn(|j| ((start + j) % V) as u32);
        c.bind(&ids).unwrap();
        let direct = Circuit::build(&ids, None).unwrap();
        assert_eq!(c.cone.linear, direct.cone.linear);
        assert!(c.right.rows.len() * 2 < c.right.indices.len());
        for (src, &i) in direct
            .cone
            .products
            .chunks_exact(TILE)
            .zip(&c.right.indices)
        {
            assert_eq!(c.right.rows[i], std::array::from_fn(|j| src[j].1));
        }
        for (a, b) in c.cone.gates.iter().zip(direct.cone.gates) {
            assert_eq!(a.constant, b.constant);
        }
    }
    assert_eq!(
        (c.cone.gates.len(), c.cone.products.len(), c.cone.bits),
        (9969, 18944, 201592)
    );
}

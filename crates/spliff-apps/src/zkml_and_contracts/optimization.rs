//! Integer primal and dual certificates on the 64-order book and the
//! 16-node, 32-arc network of apps/certified-optimization. The instance
//! and fills are public. Slacks, potentials and carry bits are private.
use super::*;
use contracts::public_table;

fn endpoints(e: usize) -> (usize, usize) {
    match e {
        0 | 1 => (0, 15),
        2..=16 => (e - 2, e - 1),
        17..=29 => (e - 17, e - 14),
        30 => (7, 3),
        _ => (12, 6),
    }
}

struct Instance {
    cap: [i32; 64],
    cost: [i32; 64],
    fill: [i32; 64],
    pi: [i32; 16],
    target: i32,
}

impl Instance {
    fn solve(index: usize, flow: bool) -> Result<Self> {
        let mut seed = if flow { 0x522000000u64 } else { 0x411000000u64 } + index as u64;
        let mut draw = |n: u32| {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = seed;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            (((x ^ (x >> 31)) >> 32) as u32 % n) as i32
        };
        let mut s = Self {
            cap: [0; 64],
            cost: [0; 64],
            fill: [0; 64],
            pi: [0; 16],
            target: 0,
        };
        if flow {
            for e in 0..32 {
                s.cap[e] = draw(65536);
                s.cost[e] = draw(16000);
            }
            s.cap[0] = 2 + draw(65534);
            s.cap[1] = 65535;
            s.cost[0] = 5000 + draw(60535);
            s.cost[1] = s.cost[0] + 1;
            s.cap[2] %= 16001;
            s.cap[17] %= 16001;
            s.target = s.cap[0] + 32001;
            s.route()?;
        } else {
            loop {
                for i in 0..64 {
                    s.cost[i] = draw(65536);
                    s.cap[i] = draw(65536);
                }
                s.cap[31] = 0;
                s.cap[63] = 0;
                s.fill.fill(0);
                let mut buy = std::array::from_fn::<_, 32, _>(|i| i);
                let mut sell = std::array::from_fn::<_, 32, _>(|i| i + 32);
                buy.sort_by_key(|&i| -s.cost[i]);
                sell.sort_by_key(|&i| s.cost[i]);
                let (mut a, mut b) = (0, 0);
                while a < 32 && b < 32 {
                    let (x, y) = (buy[a], sell[b]);
                    if s.cost[x] < s.cost[y] {
                        break;
                    }
                    let q = (s.cap[x] - s.fill[x]).min(s.cap[y] - s.fill[y]);
                    s.fill[x] += q;
                    s.fill[y] += q;
                    a += usize::from(s.fill[x] == s.cap[x]);
                    b += usize::from(s.fill[y] == s.cap[y]);
                }
                s.target = (0..64)
                    .filter(|&i| {
                        if i < 32 {
                            s.fill[i] < s.cap[i]
                        } else {
                            s.fill[i] > 0
                        }
                    })
                    .map(|i| s.cost[i])
                    .max()
                    .unwrap_or(0);
                if let Some(i) = (0..64).find(|&i| {
                    s.fill[i] >= 2 && s.fill[i] < s.cap[i] && (1..65535).contains(&s.target)
                }) {
                    let j = if i < 32 { 31 } else { 63 };
                    s.cap[j] = 2 + draw(65534);
                    s.cost[j] = s.target + if i < 32 { -1 } else { 1 };
                    break;
                }
            }
        }
        Ok(s)
    }
    // Successive shortest augmenting paths with reduced costs.
    fn route(&mut self) -> Result<()> {
        let mut remaining = self.target;
        while remaining > 0 {
            let mut d = [i32::MAX; 16];
            d[0] = 0;
            let mut seen = [false; 16];
            let mut pred = [(0, 0, 0); 16];
            loop {
                let u = (0..16)
                    .filter(|&i| !seen[i])
                    .min_by_key(|&i| d[i])
                    .ok_or("infeasible flow")?;
                if d[u] == i32::MAX {
                    return Err("unreachable flow sink".into());
                }
                if u == 15 {
                    break;
                }
                seen[u] = true;
                for e in 0..32 {
                    let (x, y) = endpoints(e);
                    for (a, b, sign, residual) in [
                        (x, y, 1, self.cap[e] - self.fill[e]),
                        (y, x, -1, self.fill[e]),
                    ] {
                        if a != u || residual == 0 {
                            continue;
                        }
                        let dist = d[u] + sign * self.cost[e] + self.pi[u] - self.pi[b];
                        if dist < d[b] {
                            d[b] = dist;
                            pred[b] = (u, e, sign);
                        }
                    }
                }
            }
            for i in 0..16 {
                self.pi[i] += d[i].min(d[15]);
            }
            let mut amount = remaining;
            let mut v = 15;
            while v != 0 {
                let (u, e, sign) = pred[v];
                amount = amount.min(if sign == 1 {
                    self.cap[e] - self.fill[e]
                } else {
                    self.fill[e]
                });
                v = u;
            }
            v = 15;
            while v != 0 {
                let (u, e, sign) = pred[v];
                self.fill[e] += sign * amount;
                v = u;
            }
            remaining -= amount;
        }
        Ok(())
    }
}

// A linear equation on words. Carries are signed bytes, sufficient even
// for the 64-way balance. The final digit has no outgoing carry.
type Word = (u32, u32, i32);
fn equation(t: &mut TableSpec, words: &[Word]) {
    let bytes = words
        .iter()
        .map(|&(_, size, _)| size)
        .max()
        .unwrap()
        .div_ceil(8);
    let carry = t.num_wires;
    for i in 0..8 * (bytes - 1) {
        t.forward_schedule.push(BitSliceOp::Hint {
            dst: carry + i,
            hint_idx: t.num_hints + i,
        });
    }
    t.num_hints += 8 * (bytes - 1);
    t.num_wires += 8 * (bytes - 1);
    for i in 0..bytes {
        let mut terms = vec![];
        for &(base, width, sign) in words {
            for j in 0..8.min(width.saturating_sub(8 * i)) {
                weighted(&mut terms, base + i * 8 + j, sign << j);
            }
        }
        for j in 0..8 {
            let k = if j == 7 { -128 } else { 1 << j };
            if i != 0 {
                weighted(&mut terms, carry + (i - 1) * 8 + j, k);
            }
            if i + 1 < bytes {
                weighted(&mut terms, carry + i * 8 + j, -256 * k);
            }
        }
        linear(t, terms);
    }
}

fn schema(flow: bool) -> (TableSpec, Vec<Vec<Word>>) {
    let count = if flow { 32 } else { 64 };
    let public = 48 * count + if flow { 32 } else { 16 };
    let mut t = public_table(
        if flow {
            "min_cost_flow"
        } else {
            "clearing_auction"
        },
        public,
        if flow { 16 * 20 } else { 0 } + count * 60,
    );
    let first = 2 + public;
    let target = (2 + 48 * count, if flow { 32 } else { 16 }, 1);
    let mut balances = vec![vec![]; if flow { 16 } else { 1 }];
    if flow {
        balances[0].push(target);
        balances[15].push((target.0, 32, -1));
    }
    let mut equations = vec![];
    for e in 0..count {
        let cap = 2 + 48 * e;
        let cost = cap + 16;
        let x = cap + 32;
        let slack = first + if flow { 16 * 20 } else { 0 } + 60 * e;
        let plus = slack + 16;
        let minus = plus + 21;
        let positive = minus + 21;
        let negative = positive + 1;
        equations.push(vec![(x, 16, 1), (slack, 16, 1), (cap, 16, -1)]);
        let mut price = vec![(plus, 21, -1), (minus, 21, 1)];
        if flow {
            let (a, b) = endpoints(e as usize);
            price.extend([
                (cost, 16, -1),
                (first + a as u32 * 20, 20, -1),
                (first + b as u32 * 20, 20, 1),
            ]);
            balances[a].push((x, 16, -1));
            balances[b].push((x, 16, 1));
        } else {
            let side = if e < 32 { 1 } else { -1 };
            price.extend([(cost, 16, side), (target.0, 16, -side)]);
            balances[0].push((x, 16, side));
        }
        equations.push(price);
        // Positive benefit forces saturation, negative forces zero.
        t.constraints
            .push(SparseRow::product(vec![], positive, negative));
        for (mag, flag, zero) in [(plus, positive, slack), (minus, negative, x)] {
            for j in 0..21 {
                t.constraints
                    .push(SparseRow::product(vec![(mag + j, 1)], flag, mag + j));
            }
            for j in 0..16 {
                t.constraints
                    .push(SparseRow::product(vec![], flag, zero + j));
            }
        }
    }
    equations.extend(balances);
    for eq in &equations {
        equation(&mut t, eq);
    }
    (t, equations)
}
pub(super) fn batch(w: &mut Witness, n: usize, flow: bool) -> Result<()> {
    let (spec, eqs) = schema(flow);
    use rayon::prelude::*;
    let count = if flow { 32 } else { 64 };
    let stride = 6 * count + 4;
    let width = spec.num_hints as usize;
    let words = width.div_ceil(64);
    let mut public = vec![0u8; n * stride];
    let mut rows = Zeroizing::new(vec![0u64; n * words]);
    let fill = |values: &mut Vec<i32>,
                (i, (public, data)): (usize, (&mut [u8], &mut [u64]))|
     -> Result<()> {
        let s = Instance::solve(i, flow)?;
        for e in 0..count {
            for (j, v) in [s.cap[e], s.cost[e], s.fill[e]].into_iter().enumerate() {
                let pos = 6 * e + 2 * j;
                public[pos..pos + 2].copy_from_slice(&u16::try_from(v)?.to_le_bytes());
                values[2 + 48 * e + 16 * j] = v;
            }
        }
        let target = if flow {
            u32::try_from(s.target)?
        } else {
            u32::from(u16::try_from(s.target)?)
        };
        public[6 * count..].copy_from_slice(&target.to_le_bytes());
        values[2 + 48 * count] = s.target;
        let mut hints = Row { data, pos: 0 };
        let mut base = spec.public_ties as usize + 2;
        if flow {
            for p in s.pi {
                values[base] = p;
                base += 20;
                hints.put(p as u64, 20);
            }
        }
        for e in 0..count {
            let d = if flow {
                let (a, b) = endpoints(e);
                s.pi[b] - s.pi[a] - s.cost[e]
            } else if e < 32 {
                s.cost[e] - s.target
            } else {
                s.target - s.cost[e]
            };
            for (v, bits) in [
                (s.cap[e] - s.fill[e], 16),
                (d.max(0), 21),
                ((-d).max(0), 21),
                (i32::from(d > 0), 1),
                (i32::from(d < 0), 1),
            ] {
                values[base] = v;
                base += bits;
                hints.put(v as u64, bits);
            }
        }
        for eq in &eqs {
            let mut c = 0;
            let bytes = eq
                .iter()
                .map(|&(_, width, _)| width)
                .max()
                .unwrap()
                .div_ceil(8);
            for j in 0..bytes {
                for &(wire, _, sign) in eq {
                    c += sign * ((values[wire as usize] >> (8 * j)) & 255);
                }
                if c % 256 != 0 {
                    return Err("invalid primal or dual certificate".into());
                }
                c /= 256;
                if j + 1 < bytes {
                    hints.put(u64::from(i8::try_from(c)? as u8), 8);
                }
            }
            if c != 0 {
                return Err("unbalanced certificate".into());
            }
        }
        assert_eq!(hints.pos, width);
        Ok(())
    };
    // All base words referenced by the equations are overwritten on every row.
    public
        .par_chunks_exact_mut(stride)
        .zip_eq(rows.par_chunks_exact_mut(words))
        .enumerate()
        .with_min_len(16)
        .try_for_each_init(|| vec![0; spec.num_wires as usize], fill)?;
    w.output_table(spec, n, Some(public), 1, move |i, r| {
        r.data.copy_from_slice(&rows[i * words..][..words]);
        r.pos = width;
    });
    Ok(())
}

//! Integer primal and dual certificates on the 64-order book and the
//! 16-node, 32-arc network of apps/certified-optimization. The instance
//! and fills are public. Slacks, potentials and reduced costs are private.
use super::*;
use contracts::public_table;
use rayon::prelude::*;
use spliff_core::srel::WireLink;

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

// D = low - negative * 2^bits. Prices differ by at most 65535 in the
// auction. The flow also subtracts a cost from two 20-bit potentials.
fn schema(flow: bool, table: u16, links: &mut Vec<WireLink>) -> TableSpec {
    let count = if flow { 32 } else { 64 };
    let bits = if flow { 21 } else { 16 };
    let potentials = if flow { 16 * 20 } else { 0 };
    let public = 48 * count + if flow { 32 } else { 16 };
    let mut t = public_table(
        if flow {
            "min_cost_flow"
        } else {
            "clearing_auction"
        },
        public,
        potentials + count * (16 + bits + 3),
    );
    let first = 2 + public;
    let target = 2 + 48 * count;
    let mut balances: Vec<_> = (0..if flow { 16 } else { 1 })
        .map(|_| Port::default())
        .collect();
    if flow {
        balances[0].word(target, 32, 1);
        balances[15].word(target, 32, -1);
    }

    // All complementary products use the same zero output. The matrix
    // pins every bit independently of the schedule (their sum is zero).
    let zero = t.num_wires;
    t.num_wires += bits + 1;
    for dst in zero..t.num_wires {
        t.forward_schedule.push(BitSliceOp::Xor { dst, a: 0, b: 0 });
    }
    let end = t.num_wires;
    linear(&mut t, (zero..end).map(|i| (i, 1)));
    for e in 0..count {
        let cap = 2 + 48 * e;
        let cost = cap + 16;
        let x = cap + 32;
        let slack = first + potentials + e * (16 + bits + 3);
        let low = slack + 16;
        let negative = low + bits;
        let positive = negative + 1;
        let neutral = negative + 2;
        let mut capacity = Port::default();
        capacity.word(x, 16, 1);
        capacity.word(slack, 16, 1);
        capacity.word(cap, 16, -1);
        capacity.check(&mut t);

        let mut price = Port::default();
        price.word(low, bits, -1);
        price.add(negative, 1 << bits);
        if flow {
            let (a, b) = endpoints(e as usize);
            price.word(cost, 16, -1);
            price.word(first + a as u32 * 20, 20, -1);
            price.word(first + b as u32 * 20, 20, 1);
            balances[a].word(x, 16, -1);
            balances[b].word(x, 16, 1);
        } else {
            let side = if e < 32 { 1 } else { -1 };
            price.word(cost, 16, side);
            price.word(target, 16, -side);
            balances[0].word(x, 16, side);
        }
        price.check(&mut t);

        // D < 0 forces x=0. D > 0 excludes neutral and forces x=cap.
        // D = 0 admits every feasible fill, including both endpoints.
        linear(
            &mut t,
            [(negative, 1), (positive, 1), (neutral, 1), (1, -1)],
        );
        for (flag, word, width) in [
            (negative, x, 16),
            (positive, slack, 16),
            (neutral, low, bits),
        ] {
            links.push(WireLink::Product {
                table,
                a: flag,
                a_bits: 1,
                b: word,
                b_bits: width as u8,
                out: zero,
            });
        }
    }
    for balance in balances {
        balance.check(&mut t);
    }
    t
}

pub(super) fn batch(w: &mut Witness, n: usize, flow: bool) -> Result<()> {
    let table = u16::try_from(w.srel.tables.len())?;
    let hw = w.srel.hotwire.get_or_insert_with(|| HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    });
    let spec = schema(flow, table, &mut hw.bindings);
    let count = if flow { 32 } else { 64 };
    let bits = if flow { 21 } else { 16 };
    let stride = 6 * count + 4;
    let width = spec.num_hints as usize;
    let words = width.div_ceil(64);
    let mut public = vec![0u8; n * stride];
    let mut rows = Zeroizing::new(vec![0u64; n * words]);
    public
        .par_chunks_exact_mut(stride)
        .zip_eq(rows.par_chunks_exact_mut(words))
        .enumerate()
        .with_min_len(16)
        .try_for_each(|(i, (public, data))| -> Result<()> {
            let s = Instance::solve(i, flow)?;
            let mut hints = Row { data, pos: 0 };
            if flow {
                for p in s.pi {
                    if !(0..1 << 20).contains(&p) {
                        return Err("potential exceeds 20 bits".into());
                    }
                    hints.put(p as u64, 20);
                }
            }
            for e in 0..count {
                for (j, v) in [s.cap[e], s.cost[e], s.fill[e]].into_iter().enumerate() {
                    let pos = 6 * e + 2 * j;
                    public[pos..pos + 2].copy_from_slice(&u16::try_from(v)?.to_le_bytes());
                }
                let d = if flow {
                    let (a, b) = endpoints(e);
                    s.pi[b] - s.pi[a] - s.cost[e]
                } else if e < 32 {
                    s.cost[e] - s.target
                } else {
                    s.target - s.cost[e]
                };
                let slack = u16::try_from(s.cap[e] - s.fill[e])?;
                if (d > 0 && slack != 0) || (d < 0 && s.fill[e] != 0) {
                    return Err("invalid complementary slackness".into());
                }
                hints.put(slack.into(), 16);
                hints.put(d as u64 & ((1 << bits) - 1), bits);
                hints.put(
                    if d < 0 {
                        1
                    } else if d > 0 {
                        2
                    } else {
                        4
                    },
                    3,
                );
            }
            let target = if flow {
                u32::try_from(s.target)?
            } else {
                u16::try_from(s.target)?.into()
            };
            public[6 * count..].copy_from_slice(&target.to_le_bytes());
            assert_eq!(hints.pos, width);
            Ok(())
        })?;
    w.prepacked_table(spec, n, public, rows);
    Ok(())
}

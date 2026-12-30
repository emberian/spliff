//! The wiring of a token template is public. Compile it once, keeping
//! transcript variables as indices into the current packet's arrays.
use super::Eq;
use crate::{contract::Point, field::*, moe_transformer::Model, positive_cone::*};

#[cfg(target_arch = "wasm32")]
use crate::simd::dot2;
#[cfg(not(target_arch = "wasm32"))]
fn dot2(x: F, y: F, z: F, t: F) -> F {
    x * y + z * t
}

const TILE: usize = 256;

struct Span {
    cell: u32,
    window: u32,
}
struct Column {
    index: usize,
    end: usize,
}

struct Linear {
    end: u32,
    gate: u32,
    bias: i64,
}
struct Round {
    gate: u32,
    input: u32,
    output: u32,
    shift: u32,
    slot: u32,
}
struct Product {
    gate: u32,
    slot: u32,
    x: u32,
    y: u32,
    scale: i32,
}
#[derive(Default)]
struct Tile {
    rounds: Vec<Round>,
    products: Vec<Product>,
}

#[derive(Default)]
pub struct Plan {
    windows: Vec<(usize, usize)>,
    spans: Vec<Span>,
    columns: Vec<Column>,
    crossing: Vec<(usize, usize, usize)>,
    linear: Vec<Linear>,
    terms: Vec<(u32, i32)>,
    tiles: Vec<Tile>,
    first: usize,
}

impl Plan {
    pub fn compile(c: &Cone, m: &Model) -> Self {
        let mut plan = Self::default();
        let width = m.h / c.lanes();
        let mut windows = vec![u32::MAX; width * 32];
        let mut omit = vec![false; c.cells.len()];
        for l in &c.lookups {
            omit[l.row as usize..l.row as usize + 32].fill(true);
        }
        for b in &c.routed_banks {
            omit[b.first..b.first + b.width].fill(true);
        }
        for (i, cell) in c.cells.iter().enumerate() {
            if omit[i] {
                continue;
            }
            let start = cell.start as usize;
            let bits = cell.bits as usize;
            let row = start % width;
            if row + bits > width {
                plan.crossing.push((i, m.k * width + start, bits));
                continue;
            }
            let index = m.k + start / width;
            if plan.columns.last().is_none_or(|col| col.index != index) {
                plan.columns.push(Column { index, end: 0 });
            }
            let window = &mut windows[row * 32 + bits];
            if *window == u32::MAX {
                *window = plan.windows.len() as u32;
                plan.windows.push((row, bits));
            }
            plan.spans.push(Span {
                cell: i as u32,
                window: *window,
            });
            plan.columns.last_mut().unwrap().end = plan.spans.len();
        }

        // Product positions are consecutive after the attention rows.
        // Factor the equality polynomial into a 256-entry low table
        // and one high multiplier per tile, shared by both endpoints.
        let offset = super::gemm_len(c, m) / c.lanes();
        plan.first = (offset + c.attention_slots) / TILE;
        plan.tiles.resize_with(
            (offset + c.product_slots).div_ceil(TILE) - plan.first,
            Tile::default,
        );
        let mut l = 0;
        let mut q = 0;
        for (i, g) in c.gates.iter().enumerate() {
            let linear = &c.linear[l..g.linear as usize];
            let products = &c.products[q..g.products as usize];
            l = g.linear as usize;
            q = g.products as usize;
            let gate = i as u32;
            match g.kind {
                GateKind::Grouped => continue,
                GateKind::Round => {
                    let pos = offset + c.slot[i + 1];
                    assert_eq!(offset + c.slot[i + 2], pos + 1);
                    let input = linear[0].0;
                    let shift = g.constant.trailing_zeros() + 1;
                    plan.tiles[pos / TILE - plan.first].rounds.push(Round {
                        gate,
                        input,
                        output: linear[1].0,
                        shift,
                        slot: (pos % TILE) as u32,
                    });
                }
                GateKind::Ordinary => {
                    let mut bias = -i64::from(g.constant);
                    let start = plan.terms.len();
                    for &(id, scale) in linear {
                        let cell = (id & INDEX) as usize;
                        if !omit[cell] {
                            plan.terms.push((id, scale));
                        }
                        bias += i64::from(scale) * i64::from(c.cells[cell].bias);
                    }
                    if bias != 0 || plan.terms.len() != start {
                        plan.linear.push(Linear {
                            gate,
                            bias,
                            end: plan.terms.len() as u32,
                        });
                    }
                    if c.slot[i] >= c.attention_slots {
                        for (j, &(x, y, scale)) in products.iter().enumerate() {
                            let pos = offset + c.slot[i] + j;
                            plan.tiles[pos / TILE - plan.first].products.push(Product {
                                gate,
                                slot: (pos % TILE) as u32,
                                x,
                                y,
                                scale,
                            });
                        }
                    }
                }
            }
        }
        plan
    }

    pub fn spans(&self, p: &Point, cells: usize) -> Vec<F> {
        let windows: Vec<_> = self
            .windows
            .iter()
            .map(|&(row, bits)| p.window(row, bits))
            .collect();
        let mut out = vec![ZERO; cells];
        let mut start = 0;
        for col in &self.columns {
            let x = p.cols[col.index];
            for sp in &self.spans[start..col.end] {
                out[sp.cell as usize] = x * windows[sp.window as usize];
            }
            start = col.end;
        }
        for &(i, start, bits) in &self.crossing {
            out[i] = p.span(start, bits);
        }
        out
    }

    pub fn evaluate(
        &self,
        c: &Cone,
        gates: &[F],
        spans: &[F],
        point: &[F],
        causal: &[F],
    ) -> ([F; 2], [F; 2], [F; 2], F) {
        let mut lin = [ZERO; 2];
        let mut lhs = [ZERO; 2];
        let mut rhs = [ZERO; 2];
        let mut tagged = ZERO;
        let mut start = 0;
        for row in &self.linear {
            let w = gates[row.gate as usize];
            let mut v = ZERO;
            for &(i, k) in &self.terms[start..row.end as usize] {
                let x = spans[(i & INDEX) as usize];
                if i >> 24 != 0 {
                    tagged += w * causal[(i >> 24) as usize - 1] * x.times(k.into());
                } else {
                    v += x.times(k.into());
                }
            }
            start = row.end as usize;
            lin[0] += w * v;
            lin[1] += w.times(row.bias);
        }
        let cut = log(TILE).min(point.len());
        let low = eq(&point[..cut]);
        let high = Eq::new(&point[cut..]);
        let mut upper = ZERO;
        let mut lower = ZERO;
        let mut y_bias = ZERO;
        for (j, tile) in self.tiles.iter().enumerate() {
            let h = high.at(self.first + j);
            let mut l = [ZERO; 2];
            let mut r = [ZERO; 2];
            let mut endpoints = ZERO;
            for op in &tile.rounds {
                let i = op.gate as usize;
                let k = op.slot as usize;
                let x = op.input as usize;
                let y = op.output as usize;
                let [v, a, b, rem] = *spans[y..].first_chunk::<4>().unwrap();
                let wa = gates[i + 1] * a;
                let wb = gates[i + 2] * b;
                upper += wa;
                lower += wb;
                let delta = spans[x] - rem - shift(v + a - b, op.shift);
                lin[0] += gates[i] * delta;
                let bias = i64::from(c.cells[x].bias) - (257i64 << (op.shift - 1));
                lin[1] += gates[i].times(bias);
                let e = low[k];
                if k + 1 < TILE {
                    let f = low[k + 1];
                    l[0] += dot2(e, wa, f, wb);
                    r[0] += (e + f) * v;
                    endpoints += e + f;
                } else {
                    let f = high.at(self.first + j + 1) * low[0];
                    l[0] += e * wa;
                    lhs[0] += f * wb;
                    r[0] += e * v;
                    rhs[0] += f * v;
                    endpoints += e;
                    y_bias += f;
                }
            }
            for op in &tile.products {
                let x = op.x as usize;
                let y = op.y as usize;
                let e = low[op.slot as usize];
                let a = (gates[op.gate as usize] * e).times(op.scale.into());
                l[0] += a * spans[x];
                l[1] += a.times(c.cells[x].bias.into());
                r[0] += e * spans[y];
                r[1] += e.times(c.cells[y].bias.into());
            }
            y_bias += h * endpoints;
            for k in 0..2 {
                lhs[k] += h * l[k];
                rhs[k] += h * r[k];
            }
        }
        lin[0] += shift(lower - upper, 7) + upper;
        rhs[1] += shift(y_bias, 7);
        (lin, lhs, rhs, tagged)
    }
}

#[inline(always)]
fn shift(v: F, bits: u32) -> F {
    F(v.0.map(|x| red(((x << bits) & ((1 << 61) - 1)) + (x >> (61 - bits)) * 49663)))
}

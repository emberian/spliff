//! All consumers of the same quantized row must use the same bytes and the
//! same FP32 scale. The fan-out to gate/up broadcasts across the eight ranks.
//! These are linear equations directly on existing Q4ROWS01 bits.
use crate::{
    descriptor::{Geometry, Projection, TracePlan, COLUMN_BYTES},
    field::{eq, F, ONE, ZERO},
    q4_adjoint::at,
};

pub struct Copy<'a> {
    pub source: &'a Projection,
    pub target: &'a Projection,
    pub ranks: usize,
}

// Use the execution order in TracePlan. No private routing IDs are needed.
pub fn copies<'a>(plan: &'a TracePlan) -> Vec<Copy<'a>> {
    let mut out = Vec::with_capacity(361);
    let mut group = |p: &'a [Projection], from: usize, to: &[usize]| {
        let source = &p[from];
        assert_eq!(source.experts, 1);
        for &j in to {
            let target = &p[j];
            assert_eq!(source.width, target.width);
            let ranks = match target.experts {
                1 => 1,
                256 if target.name.ends_with(".experts.gate_up_proj") => 8,
                _ => unreachable!("unexpected broadcast"),
            };
            out.push(Copy {
                source,
                target,
                ranks,
            });
        }
    };
    let mut tail = plan.projections.as_slice();
    for layer in 0..40 {
        if layer == 1 {
            group(tail, 0, &[1]); // PLE key and value
            tail = &tail[2..];
        }
        let (p, next) = tail.split_at(18);
        // Attn mix down, mix up, inject. Four attention inputs, output.
        // MLP mix down, mix up, inject. Router, gate/up, down, shared
        // gate, shared up, shared down, shared expert gate.
        assert!(p[0]
            .name
            .ends_with("attn_hyper_connection.input_mix_weight_down"));
        assert!(p[2].name.ends_with(".block_inject_weight"));
        assert!(p[10].name.ends_with(".block_inject_weight"));
        assert!(p[11].name.ends_with(".mlp.gate"));
        assert!(p[17].name.ends_with(".shared_expert_gate"));
        group(p, 0, &[2]);
        group(p, 3, &[4, 5, 6]);
        group(p, 8, &[10]);
        group(p, 11, &[12, 14, 15, 17]);
        tail = next;
    }
    assert_eq!(tail.len(), 3);
    out
}

pub struct Point {
    pub edge: [F; 9],
    pub token: [F; 6],
    pub rank: [F; 3],
    pub feature: [F; 13],
    pub scale: F,
}

// Contract a contiguous byte span against a Kronecker product. Adding
// the public byte offset needs a single carry bit. Precompute the two by
// two transfer matrices for six offset bits at a time. Reuse each table
// across all layers, independent of the byte alignment of the record.
struct Span<'a> {
    tail: &'a [F],
    tables: Vec<Vec<[[F; 2]; 2]>>,
}

impl<'a> Span<'a> {
    fn new(p: &'a [F], axes: &[&[F]], scale: bool) -> Self {
        let bytes = [[ONE, ONE.scale(256)], [ONE, ONE.scale(65536)]];
        let coords = bytes
            .into_iter()
            .take(if scale { 2 } else { 0 })
            .chain(axes.iter().flat_map(|a| a.iter().map(|&x| [ONE - x, x])));
        let mut tables = Vec::new();
        let mut tail = p;
        for (i, [a, b]) in coords.enumerate() {
            if i % 6 == 0 {
                tables.push(vec![[[ONE, ZERO], [ZERO, ONE]]]);
            }
            let (&v, next) = tail.split_first().unwrap();
            tail = next;
            let u = ONE - v;
            let (x, y, z) = (a * u + b * v, a * v, b * u);
            let table = tables.last_mut().unwrap();
            let n = table.len();
            for j in 0..n {
                let old = table[j];
                table.push(old.map(|[l, h]| [l * y, l * z + h * x]));
                table[j] = old.map(|[l, h]| [l * x + h * y, h * z]);
            }
        }
        Self { tail, tables }
    }

    fn at(&self, mut byte: u64) -> F {
        let mut v = [ONE, ZERO];
        for table in &self.tables {
            let [[a, b], [c, d]] = table[byte as usize & (table.len() - 1)];
            byte >>= table.len().ilog2();
            v = [v[0] * a + v[1] * c, v[0] * b + v[1] * d];
        }
        v[0] * at(self.tail, byte) + v[1] * at(self.tail, byte + 1)
    }
}

impl Point {
    // Sum eq(edge)*eq(token)*(sum eq(rank)*eq(feature)*(target-source)
    // + scale*(target_scale-source_scale)). A shared byte bias cancels.
    // Axes absent from a record sum to one, including all broadcast sources.
    pub fn contract(&self, g: &Geometry, p: &[F; 38]) -> F {
        let base = g.weight_columns() * COLUMN_BYTES;
        let byte = eq(&p[..3])
            .iter()
            .enumerate()
            .fold(ZERO, |a, (i, &x)| a + x.scale(1 << i));
        let dense = Span::new(&p[3..], &[&self.feature[..11], &self.token], false);
        let mix = Span::new(&p[3..], &[&self.feature, &self.token], false);
        let routed = Span::new(
            &p[3..],
            &[&self.feature[..11], &self.rank, &self.token],
            false,
        );
        let scales = Span::new(&p[3..], &[&self.token], true);
        let row = |m: &Projection| {
            let data = match (m.width, m.experts) {
                (2048, 1) => &dense,
                (8192, 1) => &mix,
                (2048, 256) => &routed,
                _ => unreachable!(),
            };
            data.at(base + m.inputs) + self.scale * scales.at(base + m.input_scales)
        };
        let mut out = ZERO;
        let mut last = None;
        let mut source = ZERO;
        for (edge, w) in copies(&g.trace).iter().zip(eq(&self.edge)) {
            if last != Some(edge.source.inputs) {
                source = row(edge.source);
                last = Some(edge.source.inputs);
            }
            out += w * (row(edge.target) - source);
        }
        out * byte
    }
}

// Cross-platform test vector. This is not an inference acceptance API.
pub fn component(g: &Geometry, request: &[u8]) -> [u8; 32] {
    use crate::transcript::Coins;
    let mut coins = Coins::new(&blake3::derive_key(
        "qwen4/text/input and score wiring component/v2",
        request,
    ));
    let point = Point {
        edge: std::array::from_fn(|_| coins.f()),
        token: std::array::from_fn(|_| coins.f()),
        rank: std::array::from_fn(|_| coins.f()),
        feature: std::array::from_fn(|_| coins.f()),
        scale: coins.f(),
    };
    let p = std::array::from_fn(|_| coins.f());
    let value = point.contract(g, &p);
    let score = super::score_adjoint::Point::sample(&mut coins).contract(
        g,
        &p,
        &std::array::from_fn(|_| coins.f()),
    );
    let mut hash = blake3::Hasher::new();
    for word in [value, score.trace, score.auxiliary, score.constant] {
        for limb in word.0 {
            hash.update(&limb.to_le_bytes());
        }
    }
    *hash.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        descriptor::{geometry, layout},
        field::ONE,
        q4_adjoint::at,
        transcript::Coins,
    };

    #[test]
    fn offset_tables_match_unfactored_bits() {
        use crate::q4_adjoint::span;
        let mut rng = Coins::new(&[15; 32]);
        let p: [F; 38] = std::array::from_fn(|_| rng.f());
        let x: [F; 13] = std::array::from_fn(|_| rng.f());
        let y: [F; 6] = std::array::from_fn(|_| rng.f());
        let low = span(&p[..3], 0, 8, false, &[]);
        for (scale, axes) in [(true, vec![&y[..]]), (false, vec![&x[..], &y[..]])] {
            let table = Span::new(&p[3..], &axes, scale);
            for byte in [0, 1, 3, 63, 4095, 1 << 34, 29_973_123_017, 30_000_000_003] {
                let expected = span(&p, 8 * byte, if scale { 32 } else { 8 }, false, &axes);
                assert_eq!(low * table.at(byte), expected);
            }
        }
    }

    #[test]
    fn full_offsets_and_rank_broadcast() {
        let g = geometry(&layout());
        let edges = copies(&g.trace);
        assert_eq!(edges.len(), 361);
        let n: usize = edges
            .iter()
            .map(|e| 64 * e.ranks * e.target.width as usize)
            .sum();
        assert_eq!(n, 115_474_432);
        let mut r = Coins::new(&[81; 32]);
        let point = Point {
            edge: std::array::from_fn(|_| r.f()),
            token: std::array::from_fn(|_| r.f()),
            rank: std::array::from_fn(|_| r.f()),
            feature: std::array::from_fn(|_| r.f()),
            scale: r.f(),
        };
        let coeff = |offset: u64, bit: u64| {
            let addr = 8 * (g.weight_columns() * COLUMN_BYTES + offset) + bit;
            point.contract(
                &g,
                &std::array::from_fn(|i| if addr >> i & 1 == 1 { ONE } else { ZERO }),
            )
        };
        let mut shared = ZERO;
        for (i, e) in edges.iter().enumerate().rev().take(4) {
            let w = at(&point.edge, i as u64) * at(&point.token, 63);
            let x = w * at(&point.feature[..11], 2047);
            shared -= x;
            if e.ranks == 8 {
                assert_eq!(
                    coeff(e.target.inputs + 512 * 2048 - 1, 7),
                    (x * at(&point.rank, 7)).scale(128)
                );
            }
            assert_eq!(
                coeff(e.target.input_scales + 63 * 4, 31),
                (point.scale * w).scale(1 << 31)
            );
        }
        assert_eq!(
            coeff(edges.last().unwrap().source.inputs + 64 * 2048 - 1, 0),
            shared
        );
        assert_eq!(coeff(edges[0].target.products, 0), ZERO);
    }
}

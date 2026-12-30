//! Specialize fixed links to a *public* routing schedule. Reconstruct from
//! the pinned catalog, public expert slices, token IDs and claimed ranks.
//! The verifier constructor never opens a trace or runs an expert.
use super::{
    blocks::{Activation, Block},
    catalog::Catalog,
    trace::{self, Capture, Route},
    *,
};
use crate::{pointer, public_table, Row};
use spliff_core::{
    srel::{
        Port as P, SparseRow,
        WireLink::{self, Copy, Pin, Product},
    },
    HotwireLinkSpec, TableSpec,
};
use spliff_verify::VerifierKey;

#[derive(Clone, Copy, Debug)]
pub enum Scope {
    /// All decisions of the multi-token capture, in position-major order.
    Routers,
    /// All 27 active projections of one position and layer.
    Layer { position: usize, layer: usize },
}

impl Scope {
    fn positions(self, n: usize) -> Result<Vec<(usize, usize)>> {
        if !(1..=128).contains(&n) {
            return Err("invalid request length".into());
        }
        Ok(match self {
            Self::Routers => (0..n)
                .flat_map(|p| (0..LAYERS).map(move |l| (p, l)))
                .collect(),
            Self::Layer { position, layer } if position < n && layer < LAYERS => {
                vec![(position, layer)]
            }
            _ => return Err("invalid position or layer".into()),
        })
    }
}

pub fn witness(root: &Path, scope: Scope) -> Result<Witness> {
    let tokens = trace::tokens(root)?;
    let routes = scope
        .positions(tokens.len())?
        .into_iter()
        .map(|(pos, layer)| Capture { root, pos, layer }.route())
        .collect::<Result<Vec<_>>>()?;
    build(root, scope, &tokens, &routes, true)
}

/// No trace, model execution or statement supplied by the prover is needed
/// for key generation. Callers must check that the requested schedule is
/// used, and supply the intended public endpoints to VerifierKey::verify.
pub fn verifier(root: &Path, scope: Scope, tokens: &[u32], ids: &[[u8; 8]]) -> Result<VerifierKey> {
    let routes: Vec<_> = ids
        .iter()
        .map(|&ids| Route {
            ids,
            scores: [0; EXPERTS],
        })
        .collect();
    Ok(VerifierKey::from_srel(
        build(root, scope, tokens, &routes, false)?.srel,
    ))
}

fn pin(links: &mut Vec<WireLink>, p: P, bytes: &[u8]) {
    for (j, s) in bytes.chunks(8).enumerate() {
        let mut word = [0; 8];
        word[..s.len()].copy_from_slice(s);
        links.push(Pin(
            P(p.0, p.1, p.2 + 64 * j as u32),
            (s.len() * 8) as u8,
            u64::from_le_bytes(word),
        ));
    }
}

fn build(
    root: &Path,
    scope: Scope,
    tokens: &[u32],
    routes: &[Route],
    live: bool,
) -> Result<Witness> {
    let key = Catalog::load(root)?;
    let positions = scope.positions(tokens.len())?;
    if tokens.iter().any(|&x| x >= 248320) || routes.len() != positions.len() {
        return Err("request or route count".into());
    }
    let request: Vec<_> = tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut w = Witness::new("unsloth/ud-q4km/v1", &request);
    let mut links = vec![];
    let mut headers = vec![];
    for (i, (&(p, l), route)) in positions.iter().zip(routes).enumerate() {
        let mut ids = route.ids;
        ids.sort_unstable();
        if ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("duplicate expert".into());
        }
        let mut header = Vec::new();
        for x in [tokens[p], p as u32, l as u32, tokens.len() as u32] {
            header.extend(x.to_le_bytes());
        }
        header.extend(route.ids);
        header.extend(blake3::hash(&request).as_bytes());
        for id in route.ids.map(usize::from).into_iter().chain([SHARED]) {
            header.extend(key.leaf(l, id));
        }
        pin(&mut links, P(0, i as u32, 2), &header);
        headers.extend(header);
    }
    let width = (8 * headers.len() / routes.len()) as u32;
    let bits = routes.len().next_power_of_two().ilog2().max(1) as u8;
    let mut spec = public_table(
        "ud_request_and_selected_catalog",
        width,
        2 * u32::from(bits),
    );
    let ptr = pointer(&mut spec, 2 + width, bits);
    w.output_table(spec, routes.len(), Some(headers), 1, move |i, r| {
        r.pointer(i as u64, bits)
    });
    router(&mut w, routes, &mut links);
    if let Scope::Layer { position, layer } = scope {
        let model = Model::open(root)?;
        let c = Capture {
            root,
            pos: position,
            layer,
        };
        let mut by_kind: BTreeMap<Kind, Vec<Matrix>> = BTreeMap::new();
        for slot in 0..=ACTIVE {
            let id = if slot == ACTIVE {
                SHARED
            } else {
                usize::from(routes[0].ids[slot])
            };
            for proj in 0..3 {
                let (kind, raw) = key.read(&model, layer, id, proj)?;
                let x = if live {
                    c.inputs(slot, proj == 2)?
                } else {
                    vec![]
                };
                let source = if proj == 2 { slot + 1 } else { 0 };
                by_kind.entry(kind).or_default().push(Matrix {
                    raw,
                    x,
                    source,
                    inputs: if proj == 2 { 512 } else { 2048 },
                });
            }
        }
        for (kind, matrices) in by_kind {
            projections(&mut w, &mut links, kind, matrices, live);
        }
    }
    let mut hw = HotwireLinkSpec {
        regions: vec![(0, ptr, vec![], vec![])],
        bindings: links,
        virtual_reads: vec![],
    };
    hw.coalesce_bindings();
    w.srel.hotwire = Some(hw);
    Ok(w)
}

// V8 ports. Every variable coefficient is a signed power of two. Constants
// are emitted in base two. Even the sum of absolute values is below 2^43.
#[derive(Default)]
struct Equation(Vec<(u32, i8, u8)>);
impl Equation {
    fn word(&mut self, first: u32, bits: u32, sign: i8, shift: u8) {
        assert!(bits + u32::from(shift) <= SparseRow::MAX_SHIFT + 1);
        for b in 0..bits {
            self.0.push((first + b, sign, shift + b as u8));
        }
    }
    fn constant(&mut self, v: i64) {
        let mut m = v.unsigned_abs();
        while m != 0 {
            let k = m.trailing_zeros();
            assert!(k <= SparseRow::MAX_SHIFT);
            self.0.push((1, v.signum() as i8, k as u8));
            m &= m - 1;
        }
    }
    fn signed_output(&mut self, wire: u32) {
        self.word(wire, 31, -1, 0);
        self.word(wire + 31, 1, 1, 31);
    }
    fn check(self, t: &mut TableSpec) {
        t.constraints.push(SparseRow::weighted(self.0));
    }
}

fn router(w: &mut Witness, routes: &[Route], links: &mut Vec<WireLink>) {
    // Public scores, stable index suffixes and strictness. Fixed copies
    // connect every comparator to the original 256 public score words.
    const N: usize = EXPERTS + ACTIVE - 1;
    let mut spec = public_table("ud_stable_top8_256", 96, 30 + 30 + 38);
    for (x, slack) in [(2, 98), (34, 128)] {
        let mut range = Equation::default();
        range.word(x, 32, 1, 0);
        range.word(slack, 30, 1, 0);
        range.constant(-i64::from(1f32.to_bits()));
        range.check(&mut spec);
    }
    let mut gap = Equation::default();
    gap.word(2, 30, 1, 8);
    gap.word(66, 8, 1, 0);
    gap.word(34, 30, -1, 8);
    gap.word(74, 8, -1, 0);
    gap.word(82, 1, -1, 0);
    gap.word(158, 38, -1, 0);
    gap.check(&mut spec);
    let mut public = Vec::new();
    let mut hints = Vec::new();
    for (n, r) in routes.iter().enumerate() {
        let pivot = r.ids[7];
        let source = |id: u8| {
            P(
                1,
                (n * N + usize::from(id)) as u32,
                if r.ids.contains(&id) { 2 } else { 34 },
            )
        };
        for i in 0..N {
            let (a, b, strict) = if i >= 256 {
                (r.ids[i - 256], r.ids[i - 255], true)
            } else if r.ids.contains(&(i as u8)) {
                (i as u8, pivot, false)
            } else {
                (pivot, i as u8, true)
            };
            let row = (n * N + i) as u32;
            let suffix = [!a, !b, strict as u8, 0];
            pin(links, P(1, row, 66), &suffix);
            for (id, wire) in [(a, 2), (b, 34)] {
                let dst = P(1, row, wire);
                if source(id) != dst {
                    links.push(Copy(source(id), dst, 32));
                }
                public.extend(r.scores[id as usize].to_le_bytes());
            }
            public.extend(suffix);
            let key = |i: u8| (u64::from(r.scores[i as usize]) << 8) + u64::from(!i);
            let margin = key(a).saturating_sub(key(b) + u64::from(strict));
            hints.push((
                1f32.to_bits() - r.scores[a as usize],
                1f32.to_bits() - r.scores[b as usize],
                margin,
            ));
        }
    }
    w.output_table(spec, hints.len(), Some(public), 1, move |i, r| {
        let (a, b, m) = hints[i];
        r.put(a.into(), 30);
        r.put(b.into(), 30);
        r.put(m, 38);
    });
}

struct Matrix {
    raw: Vec<u8>,
    x: Vec<Activation>,
    source: usize,
    inputs: usize,
}

// A row shares one activation block among 1024 weights. Grouping output
// channels cuts the fan-out without combining super-block accumulators.
fn projections(
    w: &mut Witness,
    links: &mut Vec<WireLink>,
    kind: Kind,
    matrices: Vec<Matrix>,
    live: bool,
) {
    let table = w.srel.tables.len() as u16;
    let (n, size) = kind.layout();
    let group = 1024 / n;
    let (bits, bias): (usize, i32) = match kind {
        Kind::Q4 => (10, 0),
        Kind::Q5 => (11, 0),
        Kind::Q6 => (14, 4096),
        Kind::Iq4Xs => (13, 4096),
        Kind::Q8 => (8, 128),
        _ => unreachable!(),
    };
    let has_min = matches!(kind, Kind::Q4 | Kind::Q5);
    let x_bits = 8 * n + 32;
    let outputs = if has_min { 64 } else { 32 };
    let public = x_bits + group * outputs;
    let coeff = n * bits + if has_min { 64 } else { 0 };
    let stride = coeff + n * (bits + 8) + if has_min { 8 * (13 + 19) } else { 0 };
    let width = stride * group;
    let mut spec = public_table(
        &format!("ud_{kind:?}_integer_blocks"),
        public as u32,
        width as u32,
    );
    let port = |j: usize| 2 + (public + j * stride) as u32;
    for j in 0..group {
        let start = port(j);
        let mut sum = Equation::default();
        // A = w + bias and B = x + 128 are unsigned. The Product
        // links enforce full-width multiplication without carry bits.
        for i in 0..n {
            let a = start + (i * bits) as u32;
            let b = 2 + 8 * i as u32;
            let out = start + (coeff + i * (bits + 8)) as u32;
            links.push(Product {
                table,
                a,
                b,
                out,
                a_bits: bits as u8,
                b_bits: 8,
            });
            sum.word(out, (bits + 8) as u32, 1, 0);
            sum.word(a, bits as u32, -1, 7);
            if bias != 0 {
                sum.word(b, 8, -1, bias.trailing_zeros() as u8);
            }
        }
        sum.constant(128 * i64::from(bias) * n as i64);
        let endpoint = 2 + (x_bits + j * outputs) as u32;
        sum.signed_output(endpoint);
        sum.check(&mut spec);
        if has_min {
            let mut min = Equation::default();
            for k in 0..8 {
                let a = start + (n * bits + 8 * k) as u32;
                let b = start + (coeff + n * (bits + 8) + 32 * k) as u32;
                let mut subtotal = Equation::default();
                for i in 0..32 {
                    subtotal.word(2 + 8 * (k * 32 + i) as u32, 8, 1, 0);
                }
                subtotal.word(b, 13, -1, 0);
                subtotal.check(&mut spec);
                links.push(Product {
                    table,
                    a,
                    b,
                    out: b + 13,
                    a_bits: 6,
                    b_bits: 13,
                });
                min.word(b + 13, 19, 1, 0);
                min.word(a, 6, -1, 12);
            }
            min.signed_output(endpoint + 32);
            min.check(&mut spec);
        }
    }
    let rows = matrices
        .iter()
        .map(|m| m.raw.len() / size / group)
        .sum::<usize>();
    let mut values = Vec::with_capacity(rows * public / 8);
    let mut data = Vec::with_capacity(if live { rows * width / 64 } else { 0 });
    let mut broadcast = BTreeMap::new();
    let mut row = 0;
    for matrix in matrices {
        let parts = matrix.inputs / n;
        let outputs = matrix.raw.len() / size / parts;
        assert_eq!(outputs % group, 0);
        for first in (0..outputs).step_by(group) {
            for part in 0..parts {
                let src = *broadcast.entry((matrix.source, part)).or_insert(row);
                if row != src {
                    links.push(Copy(P(table, src, 2), P(table, row, 2), x_bits as u16));
                }
                let x = matrix.x.get(part);
                if let Some(a) = x {
                    values.extend(a.x.iter().map(|&x| x as u8 ^ 128));
                    values.extend(a.d.to_le_bytes());
                }
                for j in 0..group {
                    let at = ((first + j) * parts + part) * size;
                    let block = Block::decode(kind, &matrix.raw[at..at + size]);
                    let mut words = [0u64; 160];
                    let mut encoded = Row {
                        data: &mut words,
                        pos: 0,
                    };
                    for &v in &block.w[..n] {
                        encoded.put((i32::from(v) + bias) as u64, bits);
                    }
                    if has_min {
                        encoded.bytes(&block.min);
                    }
                    debug_assert_eq!(encoded.pos, coeff);
                    for (k, &value) in encoded.data[..coeff / 64].iter().enumerate() {
                        links.push(Pin(P(table, row, port(j) + 64 * k as u32), 64, value));
                    }
                    if let Some(a) = x {
                        let [acc, min] = block.dot(a);
                        values.extend(acc.to_le_bytes());
                        if has_min {
                            values.extend(min.to_le_bytes());
                        }
                        for (&v, &b) in block.w.iter().zip(&a.x) {
                            encoded.put(
                                ((i32::from(v) + bias) * (i32::from(b) + 128)) as u64,
                                bits + 8,
                            );
                        }
                        if has_min {
                            for (&m, chunk) in block.min.iter().zip(a.x.chunks_exact(32)) {
                                let s =
                                    chunk.iter().map(|&v| u64::from(v as u8 ^ 128)).sum::<u64>();
                                encoded.put(s, 13);
                                encoded.put(s * u64::from(m), 19);
                            }
                        }
                        debug_assert_eq!(encoded.pos, stride);
                        data.extend_from_slice(&encoded.data[..stride / 64]);
                    }
                }
                row += 1;
            }
        }
    }
    assert_eq!(row as usize, rows);
    if !live {
        // Key generation consumes just the spec and fixed links.
        w.srel.tables.push(spec);
        return;
    }
    w.output_table(spec, rows, Some(values), 1, move |i, r| {
        let start = i * width / 64;
        r.data.copy_from_slice(&data[start..start + width / 64]);
        r.pos = width;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(row: &[bool], start: u32, len: u8) -> u64 {
        (0..len)
            .map(|i| u64::from(row[start as usize + i as usize]) << i)
            .sum()
    }

    #[test]
    fn signed_coefficients_at_max_shift() {
        let mut eq = Equation::default();
        eq.word(2, 5, -1, 41);
        eq.constant((1 << 45) + (1 << 41));
        eq.constant(-(1 << 44));
        let row = SparseRow::weighted(eq.0);
        assert_eq!(
            row.coefficients().collect::<Vec<_>>(),
            vec![
                (2, -(1i64 << 41)),
                (3, -(1 << 42)),
                (4, -(1 << 43)),
                (5, -(1 << 44)),
                (6, -(1 << 45)),
                (1, 1 << 41),
                (1, 1 << 45),
                (1, -(1 << 44)),
            ]
        );
    }

    #[test]
    fn exact_products_pins_and_signed_endpoints() {
        for kind in [Kind::Q4, Kind::Q5, Kind::Q6, Kind::Iq4Xs, Kind::Q8] {
            let (n, bytes) = kind.layout();
            let raw = (0..1024 / n * bytes)
                .map(|i| (i * 67 + 141) as u8)
                .collect();
            let a = Activation {
                x: (0..n).map(|i| (i * 127 + 128) as i8).collect(),
                d: 1.,
            };
            let m = Matrix {
                raw,
                x: vec![a],
                source: 0,
                inputs: n,
            };
            let mut w = Witness::new("integer", &[]);
            let mut links = Vec::new();
            projections(&mut w, &mut links, kind, vec![m], true);
            let row = crate::tests::check_row(&w, 0, 0);
            for link in links {
                match link {
                    Pin(P(0, 0, i), n, v) => assert_eq!(word(&row, i, n), v),
                    Product {
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                        ..
                    } => assert_eq!(
                        word(&row, a, a_bits) * word(&row, b, b_bits),
                        word(&row, out, a_bits + b_bits)
                    ),
                    _ => panic!("unexpected link"),
                }
            }
            let t = &w.srel.tables[0];
            let (public, hints) = row[2..].split_at(t.public_ties as usize);
            for off in if matches!(kind, Kind::Q4 | Kind::Q5) {
                0..2
            } else {
                0..1
            } {
                let mut wrong = public.to_vec();
                wrong[n * 8 + 32 + 32 * off] ^= true;
                assert!(t.checked_row(&wrong, hints).is_none());
            }
        }
    }

    #[test]
    fn tied_scores_choose_lowest_ids() {
        let mut w = Witness::new("router", &[]);
        router(
            &mut w,
            &[Route {
                ids: [0, 1, 2, 3, 4, 5, 6, 7],
                scores: [0; 256],
            }],
            &mut vec![],
        );
        let t = &w.srel.tables[0];
        for i in 0..263 {
            let row = crate::tests::check_row(&w, 0, i);
            if i == 8 {
                let mut public = row[2..98].to_vec();
                public[32] = true; // candidate 8 beats pivot 7
                assert!(t.checked_row(&public, &row[98..]).is_none());
            }
        }
    }
}

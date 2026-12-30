//! Specialize fixed links to a *public* routing schedule.
//! `verifier()` reads the pinned catalog (`ud-q4km.pub`) and, for
//! `Scope::Layer`, opens the two immutable GGUF shards under `root/UD-Q4_K_M/`
//! to authenticate and pin the 27 active weight slices; it never opens a
//! trace capture or runs model inference.
use super::{
    blocks::{Activation, Block},
    catalog::Catalog,
    trace::{self, Capture, Route},
    *,
};
use crate::{pointer, public_table, Row};
use rayon::prelude::*;
use spliff_core::{
    srel::{
        Port as P, SparseRow,
        WireLink::{self, Copy, CopyStride, Pin, PinStride, Product},
    },
    HotwireLinkSpec, TableSpec,
};
use spliff_verify::VerifierKey;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub enum Scope {
    /// All decisions of the multi-token capture, in position-major order.
    Routers,
    /// All 27 active projections of one position and layer.
    Layer { position: usize, layer: usize },
}

impl Scope {
    /// Number of public schedule rows for this token count.
    pub fn schedule_len(self, n: usize) -> Result<usize> {
        if !(1..=128).contains(&n) {
            return Err("invalid request length".into());
        }
        match self {
            Self::Routers => Ok(n * LAYERS),
            Self::Layer { position, layer } if position < n && layer < LAYERS => Ok(1),
            _ => Err("invalid position or layer".into()),
        }
    }

    fn positions(self, n: usize) -> Result<Vec<(usize, usize)>> {
        self.schedule_len(n)?;
        Ok(match self {
            Self::Routers => (0..n)
                .flat_map(|p| (0..LAYERS).map(move |l| (p, l)))
                .collect(),
            Self::Layer { position, layer } => vec![(position, layer)],
        })
    }
}

pub fn witness(root: &Path, scope: Scope) -> Result<Witness> {
    let tokens = trace::tokens(root)?;
    let routes = scope
        .positions(tokens.len())?
        .into_par_iter()
        .map(|(pos, layer)| Capture { root, pos, layer }.route())
        .collect::<Result<Vec<_>>>()?;
    build(root, scope, &tokens, &routes, true)
}

/// Reconstruct the verification key from public inputs without opening any
/// trace capture or running model inference.
///
/// - `Scope::Routers` reads only `root/ud-q4km.pub` (checked against the pinned
///   catalog digest) and builds the router relation from `tokens` and `ids`.
/// - `Scope::Layer` also opens the immutable GGUF shards under `root/UD-Q4_K_M/`,
///   verifying each of the 27 active expert and shared slices against the pinned
///   catalog before pinning their factored integer weight fields into the key.
///
/// Callers must check that the requested schedule is used and supply the
/// intended public endpoints to `VerifierKey::verify`.
pub fn verifier(root: &Path, scope: Scope, tokens: &[u32], ids: &[[u8; 8]]) -> Result<VerifierKey> {
    if ids.len() != scope.schedule_len(tokens.len())? {
        return Err("route count".into());
    }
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

fn pin_bits(links: &mut [WireLink], p: P, words: &[u64], bits: usize) {
    debug_assert_eq!(links.len(), bits.div_ceil(64));
    for (k, (link, &value)) in links.iter_mut().zip(words).enumerate() {
        let len = (bits - 64 * k).min(64);
        *link = Pin(P(p.0, p.1, p.2 + 64 * k as u32), len as u8, value);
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
    let request_hash = blake3::hash(&request);
    let mut w = Witness::new("unsloth/ud-q4km/v2", &request);
    let mut links = vec![];
    let mut headers = Vec::with_capacity(344 * routes.len());
    let multi = routes.len() >= 2;
    for (i, (&(p, l), route)) in positions.iter().zip(routes).enumerate() {
        let mut ids = route.ids;
        ids.sort_unstable();
        if ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("duplicate expert".into());
        }
        let start = headers.len();
        for x in [tokens[p], p as u32, l as u32, tokens.len() as u32] {
            headers.extend(x.to_le_bytes());
        }
        headers.extend(route.ids);
        headers.extend(request_hash.as_bytes());
        for id in route.ids.map(usize::from).into_iter().chain([SHARED]) {
            headers.extend(key.leaf(l, id));
        }
        let header = &headers[start..];
        if multi {
            pin(&mut links, P(0, i as u32, 2), &header[..12]);
            pin(&mut links, P(0, i as u32, 2 + 16 * 8), &header[16..24]);
            pin(&mut links, P(0, i as u32, 2 + 56 * 8), &header[56..]);
        } else {
            pin(&mut links, P(0, i as u32, 2), header);
        }
    }
    if multi {
        let count = routes.len() as u16;
        links.push(PinStride(
            P(0, 0, 2 + 12 * 8),
            32,
            tokens.len() as u64,
            count,
            1,
        ));
        for (k, chunk) in request_hash.as_bytes().chunks_exact(8).enumerate() {
            links.push(PinStride(
                P(0, 0, 2 + (24 + 8 * k) as u32 * 8),
                64,
                u64::from_le_bytes(chunk.try_into().unwrap()),
                count,
                1,
            ));
        }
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
    router(&mut w, routes, &mut links, live);
    if let Scope::Layer { position, layer } = scope {
        let model = Model::open(root)?;
        let c = Capture {
            root,
            pos: position,
            layer,
        };
        let activations = live.then(|| c.inputs()).transpose()?;
        let mut by_kind: BTreeMap<Kind, Vec<Matrix>> = BTreeMap::new();
        for slot in 0..=ACTIVE {
            let id = if slot == ACTIVE {
                SHARED
            } else {
                usize::from(routes[0].ids[slot])
            };
            for proj in 0..3 {
                let (kind, raw) = key.read(&model, layer, id, proj)?;
                let inputs = if proj == 2 { 512 } else { 2048 };
                let x = if let Some(activations) = &activations {
                    let blocks = activations.get(slot, proj == 2);
                    if blocks.len() != inputs / kind.layout().0 {
                        return Err("activation block count disagrees with weight kind".into());
                    }
                    Arc::clone(blocks)
                } else {
                    Arc::default()
                };
                let source = if proj == 2 { slot + 1 } else { 0 };
                by_kind.entry(kind).or_default().push(Matrix {
                    raw,
                    x,
                    source,
                    inputs,
                });
            }
        }
        let mut by_width: BTreeMap<usize, Vec<&Matrix>> = BTreeMap::new();
        for (&kind, mats) in &by_kind {
            by_width
                .entry(kind.layout().0)
                .or_default()
                .extend(mats.iter());
        }
        let act_tables: BTreeMap<usize, ActivationIndex> = by_width
            .into_iter()
            .map(|(n, mats)| (n, activation_table(&mut w, n, &mats, live)))
            .collect();
        for (kind, matrices) in by_kind {
            let act = &act_tables[&kind.layout().0];
            projections(&mut w, &mut links, kind, matrices, act, live);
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

fn router(w: &mut Witness, routes: &[Route], links: &mut Vec<WireLink>, live: bool) {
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
    let rows = if live { routes.len() * N } else { 0 };
    let mut public = Vec::with_capacity(12 * rows);
    let mut hints = Vec::with_capacity(rows);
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
                if live {
                    public.extend(r.scores[id as usize].to_le_bytes());
                }
            }
            if !live {
                continue;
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
    if !live {
        w.srel.tables.push(spec);
        return;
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
    x: Arc<[Activation]>,
    source: usize,
    inputs: usize,
}

struct ActivationIndex {
    table: u16,
    rows: BTreeMap<(usize, usize), u32>,
}

/// Emit one deduplicated public table for all unique `(source, part)` activation
/// blocks of width `n` (256 for K-quants, 32 for Q8_0). Projection rows receive
/// only the `8*n` activation bytes via `Copy` / `CopyStride`, avoiding repeating
/// the activation block in the public statement across every channel group.
fn activation_table(
    w: &mut Witness,
    n: usize,
    matrices: &[&Matrix],
    live: bool,
) -> ActivationIndex {
    let table = w.srel.tables.len() as u16;
    let x_bits = (8 * n + 32) as u32;
    let mut spec = public_table(&format!("ud_q8_{n}_activations"), x_bits, 0);
    spec.constraints.push(SparseRow::linear(vec![(0, 1)]));
    let mut rows = BTreeMap::new();
    let mut values = Vec::new();
    let mut next_row = 0u32;
    for m in matrices {
        let parts = m.inputs / n;
        for part in 0..parts {
            if let std::collections::btree_map::Entry::Vacant(e) = rows.entry((m.source, part)) {
                e.insert(next_row);
                next_row += 1;
                if let Some(a) = m.x.get(part) {
                    values.extend(a.x.iter().map(|&x| x as u8 ^ 128));
                    values.extend(a.d.to_le_bytes());
                }
            }
        }
    }
    if !live {
        w.srel.tables.push(spec);
    } else {
        w.output_table(spec, next_row as usize, Some(values), 1, |_, _| {});
    }
    ActivationIndex { table, rows }
}

#[derive(Clone, Copy)]
struct BlockShape {
    q_bits: usize,
    groups: usize,
    sub_len: usize,
    scale_bits: usize,
    scale_bias: u8,
    q_bias: u8,
    u_bits: usize,
    r_bits: usize,
    w_sum_bits: usize,
    w_sum_bias: i32,
    has_min: bool,
}

impl BlockShape {
    fn for_kind(kind: Kind) -> Self {
        match kind {
            Kind::Q4 => Self {
                q_bits: 4,
                groups: 8,
                sub_len: 32,
                scale_bits: 6,
                scale_bias: 0,
                q_bias: 0,
                u_bits: 17,
                r_bits: 0,
                w_sum_bits: 18,
                w_sum_bias: 0,
                has_min: true,
            },
            Kind::Q5 => Self {
                q_bits: 5,
                groups: 8,
                sub_len: 32,
                scale_bits: 6,
                scale_bias: 0,
                q_bias: 0,
                u_bits: 18,
                r_bits: 0,
                w_sum_bits: 19,
                w_sum_bias: 0,
                has_min: true,
            },
            Kind::Q6 => Self {
                q_bits: 6,
                groups: 16,
                sub_len: 16,
                scale_bits: 8,
                scale_bias: 7,
                q_bias: 5,
                u_bits: 18,
                r_bits: 12,
                w_sum_bits: 22,
                w_sum_bias: 1 << 20,
                has_min: false,
            },
            Kind::Iq4Xs => Self {
                q_bits: 8,
                groups: 8,
                sub_len: 32,
                scale_bits: 6,
                scale_bias: 5,
                q_bias: 7,
                u_bits: 21,
                r_bits: 13,
                w_sum_bits: 21,
                w_sum_bias: 1 << 20,
                has_min: false,
            },
            Kind::Q8 => Self {
                q_bits: 8,
                groups: 0,
                sub_len: 0,
                scale_bits: 0,
                scale_bias: 0,
                q_bias: 7,
                u_bits: 0,
                r_bits: 0,
                w_sum_bits: 0,
                w_sum_bias: 0,
                has_min: false,
            },
            _ => unreachable!(),
        }
    }

    fn coeff_bits(self, n: usize) -> usize {
        n * self.q_bits
            + self.groups * self.scale_bits
            + if self.has_min { 8 * 6 } else { 0 }
            + self.w_sum_bits
    }

    fn group_aux_bits(self) -> usize {
        if self.groups == 0 {
            0
        } else {
            self.u_bits
                + (self.scale_bits + self.u_bits)
                + if self.r_bits > 0 {
                    self.r_bits + (self.scale_bits + self.r_bits)
                } else {
                    0
                }
        }
    }

    fn aux_bits(self, n: usize) -> usize {
        n * (self.q_bits + 8)
            + self.groups * self.group_aux_bits()
            + if self.has_min { 8 * (13 + 19) } else { 0 }
    }
}

// A row shares one activation block among 1024 weights. Grouping output
// channels cuts the fan-out without combining super-block accumulators.
// For K-quants and IQ4_XS, group scales are factored out of the per-weight
// pins into per-group products, cutting pinned weight bits and hint wires.
fn projections(
    w: &mut Witness,
    links: &mut Vec<WireLink>,
    kind: Kind,
    matrices: Vec<Matrix>,
    act: &ActivationIndex,
    live: bool,
) {
    let table = w.srel.tables.len() as u16;
    let (n, size) = kind.layout();
    let group = 1024 / n;
    let shape = BlockShape::for_kind(kind);
    let outputs = if shape.has_min { 64 } else { 32 };
    let public = group * outputs;
    let coeff = shape.coeff_bits(n);
    let aux = shape.aux_bits(n);
    let x_hint_bits = 8 * n;
    let total_coeff = group * coeff;
    let width = x_hint_bits + total_coeff + group * aux;
    let mut spec = public_table(
        &format!("ud_{kind:?}_integer_blocks"),
        public as u32,
        width as u32,
    );
    let x_base = 2 + public as u32;
    let coeff_base = x_base + x_hint_bits as u32;
    let aux_base = coeff_base + total_coeff as u32;
    let g_stride = shape.group_aux_bits() as u32;
    for j in 0..group {
        let c_start = coeff_base + (j * coeff) as u32;
        let s_start = c_start + (n * shape.q_bits) as u32;
        let m_start = s_start + (shape.groups * shape.scale_bits) as u32;
        let w_start = m_start + if shape.has_min { 48 } else { 0 };
        let a_start = aux_base + (j * aux) as u32;
        let g_start = a_start + (n * (shape.q_bits + 8)) as u32;
        let min_aux_start = g_start + shape.groups as u32 * g_stride;
        let endpoint = 2 + (j * outputs) as u32;
        for i in 0..n {
            let a = c_start + (i * shape.q_bits) as u32;
            let b = x_base + 8 * i as u32;
            let out = a_start + (i * (shape.q_bits + 8)) as u32;
            links.push(Product {
                table,
                a,
                b,
                out,
                a_bits: shape.q_bits as u8,
                b_bits: 8,
            });
        }
        let mut sum = Equation::default();
        if shape.groups == 0 {
            for i in 0..n {
                let a = c_start + (i * shape.q_bits) as u32;
                let b = x_base + 8 * i as u32;
                let out = a_start + (i * (shape.q_bits + 8)) as u32;
                sum.word(out, (shape.q_bits + 8) as u32, 1, 0);
                sum.word(a, shape.q_bits as u32, -1, 7);
                sum.word(b, 8, -1, shape.q_bias);
            }
            sum.constant(128 * (1i64 << shape.q_bias) * n as i64);
        } else {
            for g in 0..shape.groups {
                let s_wire = s_start + (g * shape.scale_bits) as u32;
                let u_wire = g_start + g as u32 * g_stride;
                let t_wire = u_wire + shape.u_bits as u32;
                let mut u_eq = Equation::default();
                for i in 0..shape.sub_len {
                    let idx = g * shape.sub_len + i;
                    let p_wire = a_start + (idx * (shape.q_bits + 8)) as u32;
                    u_eq.word(p_wire, (shape.q_bits + 8) as u32, 1, 0);
                }
                u_eq.word(u_wire, shape.u_bits as u32, -1, 0);
                u_eq.check(&mut spec);
                links.push(Product {
                    table,
                    a: s_wire,
                    b: u_wire,
                    out: t_wire,
                    a_bits: shape.scale_bits as u8,
                    b_bits: shape.u_bits as u8,
                });
                sum.word(t_wire, (shape.scale_bits + shape.u_bits) as u32, 1, 0);
                if shape.scale_bias != 0 {
                    sum.word(u_wire, shape.u_bits as u32, -1, shape.scale_bias);
                }
                if shape.r_bits > 0 {
                    let r_wire = t_wire + (shape.scale_bits + shape.u_bits) as u32;
                    let mr_wire = r_wire + shape.r_bits as u32;
                    let mut r_eq = Equation::default();
                    for i in 0..shape.sub_len {
                        let idx = g * shape.sub_len + i;
                        r_eq.word(x_base + 8 * idx as u32, 8, 1, 0);
                    }
                    r_eq.word(r_wire, shape.r_bits as u32, -1, 0);
                    r_eq.check(&mut spec);
                    links.push(Product {
                        table,
                        a: s_wire,
                        b: r_wire,
                        out: mr_wire,
                        a_bits: shape.scale_bits as u8,
                        b_bits: shape.r_bits as u8,
                    });
                    sum.word(
                        mr_wire,
                        (shape.scale_bits + shape.r_bits) as u32,
                        -1,
                        shape.q_bias,
                    );
                    sum.word(
                        r_wire,
                        shape.r_bits as u32,
                        1,
                        shape.scale_bias + shape.q_bias,
                    );
                }
            }
            sum.word(w_start, shape.w_sum_bits as u32, -1, 7);
            if shape.w_sum_bias != 0 {
                sum.constant(128 * i64::from(shape.w_sum_bias));
            }
        }
        sum.signed_output(endpoint);
        sum.check(&mut spec);
        if shape.has_min {
            let mut min_eq = Equation::default();
            for k in 0..8 {
                let a = m_start + 6 * k as u32;
                let b = min_aux_start + 32 * k as u32;
                let mut subtotal = Equation::default();
                for i in 0..32 {
                    subtotal.word(x_base + 8 * (k * 32 + i) as u32, 8, 1, 0);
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
                min_eq.word(b + 13, 19, 1, 0);
                min_eq.word(a, 6, -1, 12);
            }
            min_eq.signed_output(endpoint + 32);
            min_eq.check(&mut spec);
        }
    }
    let rows = matrices
        .iter()
        .map(|m| m.raw.len() / size / group)
        .sum::<usize>();
    let row_words = width.div_ceil(64);
    let mut values = vec![0; if live { rows * public / 8 } else { 0 }];
    let mut data = vec![0; if live { rows * row_words } else { 0 }];
    let mut row = 0u32;
    links.reserve(rows * total_coeff.div_ceil(64) + matrices.len() * 128);
    for matrix in matrices {
        let parts = matrix.inputs / n;
        let ch_outputs = matrix.raw.len() / size / parts;
        assert_eq!(ch_outputs % group, 0);
        let groups = ch_outputs / group;
        let base_row = row;
        for part in 0..parts {
            let act_row = act.rows[&(matrix.source, part)];
            let first_row = base_row + part as u32;
            links.push(Copy(
                P(act.table, act_row, 2),
                P(table, first_row, x_base),
                x_hint_bits as u16,
            ));
            if groups >= 3 {
                let total = groups - 1;
                let mut done = 0usize;
                while done < total {
                    let remain = total - done;
                    let count = if remain > usize::from(u16::MAX) {
                        1 << 15
                    } else {
                        remain
                    };
                    let src_r = first_row + (done * parts) as u32;
                    let dst_r = src_r + parts as u32;
                    if count == 1 {
                        links.push(Copy(
                            P(table, src_r, x_base),
                            P(table, dst_r, x_base),
                            x_hint_bits as u16,
                        ));
                    } else {
                        links.push(CopyStride(
                            P(table, src_r, x_base),
                            P(table, dst_r, x_base),
                            x_hint_bits as u16,
                            count as u16,
                            parts as u32,
                            parts as u32,
                        ));
                    }
                    done += count;
                }
            } else if groups == 2 {
                links.push(Copy(
                    P(table, first_row, x_base),
                    P(table, first_row + parts as u32, x_base),
                    x_hint_bits as u16,
                ));
            }
        }
        // Each task owns one consecutive row of pins and, for a live trace,
        // its matching output and hint slices. Keep channel-major row order.
        let count = groups * parts;
        let pin_count = total_coeff.div_ceil(64);
        let first_pin = links.len();
        links.resize(first_pin + count * pin_count, Pin(P(table, 0, 0), 1, 0));
        let pins = links[first_pin..].par_chunks_exact_mut(pin_count);
        let encode = |blocks: &mut Vec<Block>,
                      idx: usize,
                      pins: &mut [WireLink],
                      out: &mut [u8],
                      hints: &mut [u64]| {
            let first = idx / parts * group;
            let part = idx % parts;
            blocks.clear();
            for j in 0..group {
                let at = ((first + j) * parts + part) * size;
                blocks.push(Block::decode(kind, &matrix.raw[at..at + size]));
            }
            let mut coeff_words = [0u64; 140];
            debug_assert!(total_coeff.div_ceil(64) <= coeff_words.len());
            let mut coeff_row = Row {
                data: &mut coeff_words,
                pos: 0,
            };
            for block in blocks.iter() {
                for &q in &block.q[..n] {
                    coeff_row.put(u64::from(q), shape.q_bits);
                }
                for &sc in &block.scales[..shape.groups] {
                    coeff_row.put(u64::from(sc), shape.scale_bits);
                }
                if shape.has_min {
                    for &m in &block.min {
                        coeff_row.put(u64::from(m), 6);
                    }
                }
                if shape.w_sum_bits > 0 {
                    let w_sum: i32 = block.w[..n].iter().map(|&v| i32::from(v)).sum();
                    coeff_row.put((w_sum + shape.w_sum_bias) as u64, shape.w_sum_bits);
                }
            }
            debug_assert_eq!(coeff_row.pos, total_coeff);
            pin_bits(
                pins,
                P(table, base_row + idx as u32, coeff_base),
                &coeff_words,
                total_coeff,
            );
            if let Some(a) = matrix.x.get(part) {
                for (block, out) in blocks.iter().zip(out.chunks_exact_mut(outputs / 8)) {
                    let [acc, min] = block.dot(a);
                    out[..4].copy_from_slice(&acc.to_le_bytes());
                    if shape.has_min {
                        out[4..].copy_from_slice(&min.to_le_bytes());
                    }
                }
                let mut r = Row { data: hints, pos: 0 };
                for &bytes in a.x.as_chunks::<8>().0 {
                    r.put(u64::from_le_bytes(bytes.map(|v| v as u8 ^ 128)), 64);
                }
                let start = x_hint_bits / 64;
                r.data[start..start + pin_count].copy_from_slice(&coeff_words[..pin_count]);
                r.pos += total_coeff;
                for block in blocks.iter() {
                    for (&q, &bx) in block.q[..n].iter().zip(&a.x) {
                        r.put(u64::from(q) * u64::from(bx as u8 ^ 128), shape.q_bits + 8);
                    }
                    for g in 0..shape.groups {
                        let sc = u64::from(block.scales[g]);
                        let lo = g * shape.sub_len;
                        let hi = lo + shape.sub_len;
                        let u: u64 = block.q[lo..hi]
                            .iter()
                            .zip(&a.x[lo..hi])
                            .map(|(&q, &bx)| u64::from(q) * u64::from(bx as u8 ^ 128))
                            .sum();
                        r.put(u, shape.u_bits);
                        r.put(sc * u, shape.scale_bits + shape.u_bits);
                        if shape.r_bits > 0 {
                            let rb: u64 = a.x[lo..hi]
                                .iter()
                                .map(|&bx| u64::from(bx as u8 ^ 128))
                                .sum();
                            r.put(rb, shape.r_bits);
                            r.put(sc * rb, shape.scale_bits + shape.r_bits);
                        }
                    }
                    if shape.has_min {
                        for (&m, chunk) in block.min.iter().zip(a.x.chunks_exact(32)) {
                            let s: u64 = chunk.iter().map(|&v| u64::from(v as u8 ^ 128)).sum();
                            r.put(s, 13);
                            r.put(s * u64::from(m), 19);
                        }
                    }
                }
                debug_assert_eq!(r.pos, width);
            }
        };
        let scratch = || Vec::with_capacity(group);
        if live {
            let start = row as usize;
            let end = start + count;
            let outputs = &mut values[start * (public / 8)..end * (public / 8)];
            let hints = &mut data[start * row_words..end * row_words];
            pins.zip_eq(outputs.par_chunks_exact_mut(public / 8))
                .zip_eq(hints.par_chunks_exact_mut(row_words))
                .enumerate()
                .for_each_init(scratch, |blocks, (i, ((pins, out), hints))| {
                    encode(blocks, i, pins, out, hints)
                });
        } else {
            pins.enumerate().for_each_init(scratch, |blocks, (i, pins)| {
                encode(blocks, i, pins, &mut [], &mut [])
            });
        }
        row += count as u32;
    }
    assert_eq!(row as usize, rows);
    if !live {
        // Key generation consumes just the spec and fixed links.
        w.srel.tables.push(spec);
        return;
    }
    w.output_table(spec, rows, Some(values), 1, move |i, r| {
        let start = i * row_words;
        r.data.copy_from_slice(&data[start..start + row_words]);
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
        for (kind, expected_pins) in [
            (Kind::Q4, 72usize),
            (Kind::Q5, 88),
            (Kind::Q6, 106),
            (Kind::Iq4Xs, 133),
            (Kind::Q8, 128),
        ] {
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
                x: Arc::from([a]),
                source: 0,
                inputs: n,
            };
            let mut w = Witness::new("integer", &[]);
            let mut links = Vec::new();
            let act = activation_table(&mut w, n, &[&m], true);
            projections(&mut w, &mut links, kind, vec![m], &act, true);
            let act_row = crate::tests::check_row(&w, 0, 0);
            let row = crate::tests::check_row(&w, 1, 0);
            let mut pin_count = 0usize;
            for link in links {
                match link {
                    Pin(P(1, 0, i), len, v) => {
                        assert_eq!(word(&row, i, len), v);
                        pin_count += 1;
                    }
                    Copy(P(0, 0, src), P(1, 0, dst), len) => {
                        assert_eq!(
                            &act_row[src as usize..src as usize + len as usize],
                            &row[dst as usize..dst as usize + len as usize]
                        );
                    }
                    Product {
                        table: 1,
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                    } => assert_eq!(
                        word(&row, a, a_bits) * word(&row, b, b_bits),
                        word(&row, out, a_bits + b_bits)
                    ),
                    other => panic!("unexpected link {other:?}"),
                }
            }
            assert_eq!(pin_count, expected_pins);
            let t = &w.srel.tables[1];
            let (public, hints) = row[2..].split_at(t.public_ties as usize);
            for off in if matches!(kind, Kind::Q4 | Kind::Q5) {
                0..2
            } else {
                0..1
            } {
                let mut wrong = public.to_vec();
                wrong[32 * off] ^= true;
                assert!(t.checked_row(&wrong, hints).is_none());
            }
        }
    }

    #[test]
    fn deduplicated_activations_and_strided_broadcast() {
        let kind = Kind::Iq4Xs;
        let (n, bytes) = kind.layout();
        let parts = 2usize;
        let ch_outputs = 16usize; // 4 groups -> exercises CopyStride chain
        let make_matrices = |live: bool| {
            let mut mats = Vec::new();
            for (idx, source) in [0usize, 0, 1].into_iter().enumerate() {
                let raw = (0..ch_outputs * parts * bytes)
                    .map(|i| ((i * 53 + idx * 17 + 9) & 255) as u8)
                    .collect();
                let x = if live {
                    (0..parts)
                        .map(|p| Activation {
                            x: (0..n)
                                .map(|i| ((i * 31 + source * 19 + p * 7) & 255) as i8)
                                .collect(),
                            d: 0.25 * (source + p + 1) as f32,
                        })
                        .collect()
                } else {
                    vec![]
                };
                mats.push(Matrix {
                    raw,
                    x: x.into(),
                    source,
                    inputs: parts * n,
                });
            }
            mats
        };
        let build_case = |live: bool| {
            let mats = make_matrices(live);
            let mut w = Witness::new("dedup-test", &[]);
            let mut links = Vec::new();
            let refs: Vec<&Matrix> = mats.iter().collect();
            let act = activation_table(&mut w, n, &refs, live);
            projections(&mut w, &mut links, kind, mats, &act, live);
            let mut hw = HotwireLinkSpec {
                regions: vec![],
                bindings: links,
                virtual_reads: vec![],
            };
            hw.coalesce_bindings();
            w.srel.hotwire = Some(hw);
            w
        };
        let live_w = build_case(true);
        let key_w = build_case(false);
        assert_eq!(live_w.srel.encode(), key_w.srel.encode());
        // 2 distinct sources * 2 parts = 4 activation rows (4 * 260 B = 1,040 B)
        // + 3 matrices * 4 groups * 2 parts = 24 projection rows (24 * 16 B = 384 B)
        // instead of 24 * 276 B = 6,624 B.
        assert_eq!(live_w.public_bits / 8, 4 * 260 + 24 * 16);
        let act_rows: Vec<_> = (0..4).map(|r| crate::tests::check_row(&live_w, 0, r)).collect();
        let proj_rows: Vec<_> = (0..24)
            .map(|r| crate::tests::check_row(&live_w, 1, r))
            .collect();
        let hw = live_w.srel.hotwire.as_ref().unwrap();
        let mut stride_copies = 0usize;
        for &link in &hw.bindings {
            if matches!(link, CopyStride(..)) {
                stride_copies += 1;
            }
            for rep in 0..link.repetitions() {
                match link.instance(rep).unwrap() {
                    Copy(P(t0, r0, w0), P(t1, r1, w1), len) => {
                        assert_eq!(t1, 1);
                        let a = if t0 == 0 {
                            &act_rows[r0 as usize]
                        } else {
                            &proj_rows[r0 as usize]
                        };
                        let b = &proj_rows[r1 as usize];
                        assert_eq!(
                            &a[w0 as usize..w0 as usize + len as usize],
                            &b[w1 as usize..w1 as usize + len as usize]
                        );
                    }
                    Pin(P(1, r, w0), len, v) => {
                        assert_eq!(word(&proj_rows[r as usize], w0, len), v);
                    }
                    Product {
                        table: 1,
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                    } => {
                        for r in &proj_rows {
                            assert_eq!(
                                word(r, a, a_bits) * word(r, b, b_bits),
                                word(r, out, a_bits + b_bits)
                            );
                        }
                    }
                    other => panic!("unexpected link {other:?}"),
                }
            }
        }
        assert_eq!(stride_copies, 6);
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
            true,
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

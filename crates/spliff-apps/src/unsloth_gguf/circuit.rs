//! Specialize fixed links to a *public* routing schedule.
//! `verifier()` reads the pinned catalog (`ud-q4km.pub`) and, for
//! `Scope::Layer`, opens the two immutable GGUF shards under `root/UD-Q4_K_M/`
//! to authenticate the 27 active weight slices. The key stores their integer
//! fields in Shout ROMs with a fixed address for every projection row.
use super::{
    blocks::BlockShape,
    catalog::Catalog,
    trace::{self, Capture, Matrix, Route},
    *,
};
use crate::{pointer, public_table, Packed, Row};
use rayon::prelude::*;
use spliff_core::{
    srel::{
        Port as P, SparseRow,
        WireLink::{self, Copy, Pin, PinStride, Product},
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

const HEADER_BYTES: usize = 16 + ACTIVE + 32 + (ACTIVE + 1) * 32;

pub fn witness(root: &Path, scope: Scope) -> Result<Witness> {
    let tokens = trace::tokens(root)?;
    let routes = scope
        .positions(tokens.len())?
        .into_par_iter()
        .map(|(pos, layer)| Capture { root, pos, layer }.route())
        .collect::<Result<Vec<_>>>()?;
    let ids: Vec<_> = routes.iter().map(|r| r.ids).collect();
    build(root, scope, &tokens, &ids, Some(&routes), None)
}

/// Reconstruct the verification key from public inputs without opening any
/// trace capture or running model inference.
///
/// - `Scope::Routers` reads only `root/ud-q4km.pub` (checked against the pinned
///   catalog digest) and builds the router relation from `tokens` and `ids`.
/// - `Scope::Layer` also opens the immutable GGUF shards under `root/UD-Q4_K_M/`,
///   verifying each of the 27 active expert and shared slices against the pinned
///   catalog before building the coefficient ROMs in the key.
///
/// Callers must check that the requested schedule is used and supply the
/// intended public endpoints to `VerifierKey::verify`.
pub fn verifier(root: &Path, scope: Scope, tokens: &[u32], ids: &[[u8; 8]]) -> Result<VerifierKey> {
    Ok(VerifierKey::from_srel(
        build(root, scope, tokens, ids, None, None)?.srel,
    ))
}

/// Derive the key for the claimed expert IDs. Check every schedule header
/// and the exact application trailer against the requested scope and tokens.
/// Scores, activations and products remain claimed endpoints. Call
/// `VerifierKey::verify` on this same statement to verify the proof.
pub fn verifier_for_statement(
    root: &Path,
    scope: Scope,
    tokens: &[u32],
    statement: &[u8],
) -> Result<VerifierKey> {
    let count = scope.schedule_len(tokens.len())?;
    let headers = statement
        .get(..HEADER_BYTES * count)
        .ok_or("missing public schedule")?;
    let ids: Vec<[u8; ACTIVE]> = headers
        .chunks_exact(HEADER_BYTES)
        .map(|row| row[16..16 + ACTIVE].try_into().unwrap())
        .collect();
    Ok(VerifierKey::from_srel(
        build(root, scope, tokens, &ids, None, Some(statement))?.srel,
    ))
}

// Key construction records the public prefix length and keeps only the
// trailer in memory. No placeholder streams or score arrays are needed.
fn key_table(w: &mut Witness, spec: TableSpec, rows: usize) {
    w.public_bits += rows * spec.public_ties as usize;
    w.statement.extend_from_slice(&(rows as u64).to_le_bytes());
    w.srel.tables.push(spec);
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
    routes: &[[u8; ACTIVE]],
    capture: Option<&[Route]>,
    statement: Option<&[u8]>,
) -> Result<Witness> {
    let live = capture.is_some();
    let positions = scope.positions(tokens.len())?;
    if tokens.iter().any(|&x| x >= 248320) || routes.len() != positions.len() {
        return Err("request or route count".into());
    }
    let key = Catalog::load(root)?;
    let request: Vec<_> = tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
    let request_hash = blake3::hash(&request);
    let mut w = Witness::new("unsloth/ud-q4km/v2", &request);
    let mut links = vec![];
    let mut headers = Vec::with_capacity(HEADER_BYTES * routes.len());
    let multi = routes.len() >= 2;
    for (i, (&(p, l), route)) in positions.iter().zip(routes).enumerate() {
        let mut ids = *route;
        ids.sort_unstable();
        if ids.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("duplicate expert".into());
        }
        let start = headers.len();
        for x in [tokens[p], p as u32, l as u32, tokens.len() as u32] {
            headers.extend(x.to_le_bytes());
        }
        headers.extend(route);
        headers.extend(request_hash.as_bytes());
        for id in route.map(usize::from).into_iter().chain([SHARED]) {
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
    if statement.is_some_and(|s| !s.starts_with(&headers)) {
        return Err("incorrect public schedule".into());
    }
    let width = (8 * HEADER_BYTES) as u32;
    let bits = routes.len().next_power_of_two().ilog2().max(1) as u8;
    let mut spec = public_table(
        "ud_request_and_selected_catalog",
        width,
        2 * u32::from(bits),
    );
    let ptr = pointer(&mut spec, 2 + width, bits);
    if live {
        let stream = Packed::new(routes.len(), &spec, move |out| {
            out.pointer(bits, |i| i as u64)
        });
        w.with_outputs(spec, stream, Some(headers), 1);
    } else {
        key_table(&mut w, spec, routes.len());
    }
    router(&mut w, routes, &mut links, capture);
    if let Scope::Layer { position, layer } = scope {
        let model = Model::open(root)?;
        let c = Capture {
            root,
            pos: position,
            layer,
        };
        let activations = live.then(|| c.inputs()).transpose()?;
        let mut by_kind: BTreeMap<Kind, Vec<Matrix>> = BTreeMap::new();
        // Each read owns a file handle. Collect in slot/projection order
        // before grouping by kind so the verification key stays deterministic.
        let matrices = (0..(ACTIVE + 1) * 3)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let (slot, proj) = (i / 3, i % 3);
                let id = routes[0].get(slot).copied().map_or(SHARED, usize::from);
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
                Ok((
                    kind,
                    Matrix {
                        raw,
                        x,
                        source,
                        inputs,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for (kind, matrix) in matrices {
            by_kind.entry(kind).or_default().push(matrix);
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
    if statement.is_some_and(|s| s.get(w.public_bits.div_ceil(8)..) != Some(&w.statement)) {
        return Err("unexpected GGUF statement length or metadata".into());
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

fn router(
    w: &mut Witness,
    routes: &[[u8; ACTIVE]],
    links: &mut Vec<WireLink>,
    capture: Option<&[Route]>,
) {
    // Public scores, stable index suffixes and strictness. Fixed copies
    // connect every comparator to the original 256 public score words.
    const N: usize = EXPERTS + ACTIVE - 1;
    // A nonnegative gap between the full keys implies score_b <= score_a
    // because the suffix difference is at most 255. One range check bounds both.
    let mut spec = public_table("ud_stable_top8_256", 96, 30 + 38);
    let mut range = Equation::default();
    range.word(2, 32, 1, 0);
    range.word(98, 30, 1, 0);
    range.constant(-i64::from(1f32.to_bits()));
    range.check(&mut spec);
    let mut gap = Equation::default();
    gap.word(2, 32, 1, 8);
    gap.word(66, 8, 1, 0);
    gap.word(34, 32, -1, 8);
    gap.word(74, 8, -1, 0);
    gap.word(82, 1, -1, 0);
    gap.word(128, 38, -1, 0);
    gap.check(&mut spec);
    let rows = capture.map_or(0, |r| r.len() * N);
    links.reserve(routes.len() * (2 * N + ACTIVE - 1));
    let mut public = Vec::with_capacity(12 * rows);
    let mut hints = Vec::with_capacity(rows);
    for (n, ids) in routes.iter().enumerate() {
        let pivot = ids[ACTIVE - 1];
        let mut selected = [false; EXPERTS];
        for &id in ids {
            selected[id as usize] = true;
        }
        let source = |id: u8| {
            P(
                1,
                (n * N + usize::from(id)) as u32,
                if selected[id as usize] { 2 } else { 34 },
            )
        };
        for i in 0..N {
            let (a, b, strict) = if i >= EXPERTS {
                (ids[i - EXPERTS], ids[i - EXPERTS + 1], true)
            } else if selected[i] {
                (i as u8, pivot, false)
            } else {
                (pivot, i as u8, true)
            };
            let row = (n * N + i) as u32;
            let suffix = [!a, !b, strict as u8, 0];
            pin(links, P(1, row, 66), &suffix);
            for (id, wire) in [(a, 2), (b, 34)] {
                let dst = P(1, row, wire);
                let src = source(id);
                if src != dst {
                    links.push(Copy(src, dst, 32));
                }
            }
            let Some(r) = capture.map(|rows| &rows[n]) else {
                continue;
            };
            public.extend(r.scores[a as usize].to_le_bytes());
            public.extend(r.scores[b as usize].to_le_bytes());
            public.extend(suffix);
            let key = |i: u8| (u64::from(r.scores[i as usize]) << 8) + u64::from(!i);
            let margin = key(a).saturating_sub(key(b) + u64::from(strict));
            hints.push((1f32.to_bits() - r.scores[a as usize], margin));
        }
    }
    if capture.is_none() {
        key_table(w, spec, routes.len() * N);
        return;
    }
    let stream = Packed::new(rows, &spec, move |out| {
        out.split(
            30,
            |dst| dst.bits(30, |i| hints[i].0.into()),
            |dst| dst.bits(38, |i| hints[i].1),
        )
    });
    w.with_outputs(spec, stream, Some(public), 1);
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
                    values.extend(a.x().iter().map(|&x| x as u8 ^ 128));
                    values.extend(a.d.to_le_bytes());
                }
            }
        }
    }
    if !live {
        key_table(w, spec, next_row as usize);
    } else {
        let stream = Packed::new(next_row as usize, &spec, |_| {});
        w.with_outputs(spec, stream, Some(values), 1);
    }
    ActivationIndex { table, rows }
}

fn product(
    links: &mut Vec<WireLink>,
    table: u16,
    a: u32,
    a_bits: usize,
    b: u32,
    b_bits: usize,
    out: u32,
) {
    links.push(Product {
        table,
        a,
        b,
        out,
        a_bits: a_bits as u8,
        b_bits: b_bits as u8,
    });
}

/// Pin the radix-four row address. Low digits repeat with a fixed stride,
/// high digits stay constant over each run. No padded ROM entry is reachable.
fn pin_address(links: &mut Vec<WireLink>, table: u16, start: u32, rows: usize, bits: u8) {
    let low = (bits / 2).next_multiple_of(2);
    let step = 1usize << low;
    let mut digit = |row: usize, offset, value, width, count: usize, stride: usize| {
        let mut words = [0];
        Row {
            data: &mut words,
            pos: 0,
        }
        .pointer(value, width);
        let p = P(table, row as u32, start + offset);
        if count == 1 {
            links.push(Pin(p, 2 * width, words[0]));
        } else {
            links.push(PinStride(
                p,
                2 * width,
                words[0],
                count.try_into().unwrap(),
                stride as u32,
            ));
        }
    };
    for i in 0..step.min(rows) {
        digit(i, 0, i as u64, low, (rows - i).div_ceil(step), step);
    }
    for i in (0..rows).step_by(step) {
        digit(
            i,
            2 * u32::from(low),
            (i / step) as u64,
            bits - low,
            step.min(rows - i),
            1,
        );
    }
}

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
    let channels = 1024 / n;
    let rows = matrices
        .iter()
        .map(|m| m.raw.len() / size / channels)
        .sum::<usize>();
    let shape = BlockShape::for_kind(kind);
    let outputs = if shape.has_min() { 64 } else { 32 };
    let public = channels * outputs;
    let coeff = shape.coeff_bits(n);
    let total_coeff = channels * coeff;
    let q_bits = shape.q_bits;
    let product_bits = q_bits + 8;
    let sub_len = n / shape.groups.max(1);
    let x_base = 2 + public as u32;
    let coeff_base = x_base + (8 * n) as u32;
    let products = coeff_base + total_coeff as u32;
    let sums = products + (1024 * product_bits) as u32;
    let subtotals = sums + if shape.has_min() { 8 * 13 } else { 0 };
    let address = subtotals + (channels * shape.groups * shape.group_bits()) as u32;
    // Shout requires at least two address chunks. Split at an even bit
    // boundary so the repeated low digits are whole one-hot chunks.
    let bits = (rows.next_power_of_two().ilog2() as u8).max(4);
    let width = address - x_base + 2 * u32::from(bits);
    let mut spec = public_table(&format!("ud_{kind:?}_integer_blocks"), public as u32, width);

    if shape.has_min() {
        for g in 0..8 {
            let mut sum = Equation::default();
            for i in 0..32 {
                sum.word(x_base + 8 * (32 * g + i), 8, 1, 0);
            }
            sum.word(sums + 13 * g, 13, -1, 0);
            sum.check(&mut spec);
        }
    }
    for j in 0..channels {
        let q_base = coeff_base + (j * coeff) as u32;
        let scales = q_base + (n * q_bits) as u32;
        let mins = scales + (shape.groups * shape.scale_bits) as u32;
        let endpoint = 2 + (j * outputs) as u32;
        let mut acc = Equation::default();
        let mut min = Equation::default();
        for g in 0..shape.groups.max(1) {
            let mut dot = Equation::default();
            for i in g * sub_len..(g + 1) * sub_len {
                let q = q_base + (i * q_bits) as u32;
                let x = x_base + (8 * i) as u32;
                let p = products + ((j * n + i) * product_bits) as u32;
                // A reversed pair would also commit both outer cross terms.
                // Scalar products keep exactly q_bits + 8 wires per weight.
                product(links, table, q, q_bits, x, 8, p);
                dot.word(p, product_bits as u32, 1, 0);
                dot.word(q, q_bits as u32, -1, 7);
                if shape.q_offset != 0 {
                    dot.word(x, 8, -1, shape.q_offset.trailing_zeros() as u8);
                }
            }
            dot.constant(
                i64::from(shape.center)
                    + 128 * i64::from(shape.q_offset) * i64::try_from(sub_len).expect("GGUF group size"),
            );
            if shape.groups == 0 {
                acc = dot;
                break;
            }
            let s = scales + (g * shape.scale_bits) as u32;
            let u = subtotals + ((j * shape.groups + g) * shape.group_bits()) as u32;
            let p = u + shape.u_bits as u32;
            let len = shape.u_bits + shape.scale_bits;
            dot.word(u, shape.u_bits as u32, -1, 0);
            dot.check(&mut spec);
            product(links, table, s, shape.scale_bits, u, shape.u_bits, p);
            // (s-S)(U-C) = sU - Cs - SU + SC.
            acc.word(p, len as u32, 1, 0);
            acc.word(
                s,
                shape.scale_bits as u32,
                -1,
                shape.center.trailing_zeros() as u8,
            );
            if shape.scale_offset != 0 {
                acc.word(
                    u,
                    shape.u_bits as u32,
                    -1,
                    shape.scale_offset.trailing_zeros() as u8,
                );
            }
            if shape.has_min() {
                let m = mins + (6 * g) as u32;
                let out = p + len as u32;
                product(links, table, m, 6, sums + (13 * g) as u32, 13, out);
                min.word(out, 19, 1, 0);
                min.word(m, 6, -1, 12);
            }
        }
        acc.constant(i64::from(shape.scale_offset * shape.center) * shape.groups as i64);
        acc.signed_output(endpoint);
        acc.check(&mut spec);
        if shape.has_min() {
            min.signed_output(endpoint + 32);
            min.check(&mut spec);
        }
    }

    let mut row = 0;
    for m in &matrices {
        let parts = m.inputs / n;
        let groups = m.raw.len() / (size * parts * channels);
        assert_eq!(m.raw.len(), groups * size * parts * channels);
        for part in 0..parts {
            let src = P(act.table, act.rows[&(m.source, part)], 2);
            let first = P(table, (row + part) as u32, x_base);
            let next = P(table, first.1 + parts as u32, x_base);
            links.push(Copy(src, first, (8 * n) as u16));
            crate::copy_rows(links, first, next, (8 * n) as u16, groups - 1, parts as u32);
        }
        row += groups * parts;
    }
    assert_eq!(row, rows);

    let chunks = pointer(&mut spec, address, bits);
    pin_address(links, table, address, rows, bits);
    let rom = w.srel.shout_roms.len() as u16;
    let cols = total_coeff / 32;
    assert_eq!(cols * 32, total_coeff);
    for col in 0..cols {
        links.push(WireLink::Rom(
            rom,
            col as u16,
            coeff_base + 32 * col as u32,
            32,
        ));
    }
    let (values, planes, value_cols) = trace::project(kind, &matrices, &spec, rows, bits, live);
    w.srel.shout_roms.push(spliff_core::ShoutRomSpec {
        name: format!("ud_{kind:?}_weights"),
        log_entries: bits,
        value_cols,
        reader_table: table,
        addr_chunks: chunks,
        virtual_out_id: rom,
    });
    if live {
        let stream = Packed::new(rows, &spec, move |out| {
            out.copy_groups(width as usize, &planes)
        });
        w.with_outputs(spec, stream, Some(values), 1);
    } else {
        key_table(w, spec, rows);
    }
}

#[cfg(test)]
mod tests {
    use super::super::blocks::{Activation, Block};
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

    fn matches_link(row: &[bool], link: WireLink, rom: &spliff_core::ShoutRomSpec) -> bool {
        match link {
            Product {
                table: 1,
                a,
                b,
                out,
                a_bits,
                b_bits,
            } => word(row, a, a_bits) * word(row, b, b_bits) == word(row, out, a_bits + b_bits),
            WireLink::Rom(0, col, start, len) => {
                let mut address = 0;
                let mut shift = 0;
                for chunk in &rom.addr_chunks {
                    let mask = word(row, chunk.base_wire, 1 << chunk.log_width);
                    if !mask.is_power_of_two() {
                        return false;
                    }
                    address |= (mask.trailing_zeros() as usize) << shift;
                    shift += chunk.log_width;
                }
                word(row, start, len) == rom.value_cols[col as usize][address] as u64
            }
            Pin(P(1, _, start), len, v) => word(row, start, len) == v,
            other => panic!("unexpected link {other:?}"),
        }
    }

    #[test]
    fn exact_products_pins_and_signed_endpoints() {
        for (kind, expected_products) in [
            (Kind::Q4, 1088),
            (Kind::Q5, 1088),
            (Kind::Q6, 1088),
            (Kind::Iq4Xs, 1056),
            (Kind::Q8, 1024),
        ] {
            let (n, bytes) = kind.layout();
            let channels = 1024 / n;
            let rows = if kind == Kind::Q4 { 2 } else { 67 };
            let mut raw: Vec<_> = (0..rows * channels * bytes)
                .map(|i| (i * 67 + i / 127 + 141) as u8)
                .collect();
            raw[..bytes].fill(if matches!(kind, Kind::Q4 | Kind::Q5) {
                255
            } else {
                0
            });
            if kind == Kind::Q6 {
                raw[192..208].fill(128);
            }
            let x: Arc<[Activation]> = (0..rows)
                .map(|r| {
                    Activation::new(n, 1., |i| match r {
                        0 => -128,
                        1 => 127,
                        _ => (i * 127 + 37 * r) as i8,
                    })
                })
                .collect::<Vec<_>>()
                .into();
            let build_case = |live| {
                let m = Matrix {
                    raw: raw.clone(),
                    x: if live { x.clone() } else { Arc::default() },
                    source: 0,
                    inputs: n * rows,
                };
                let mut w = Witness::new("integer", &[]);
                let mut links = Vec::new();
                let act = activation_table(&mut w, n, &[&m], live);
                projections(&mut w, &mut links, kind, vec![m], &act, live);
                let mut hw = HotwireLinkSpec {
                    regions: vec![],
                    bindings: links,
                    virtual_reads: vec![],
                };
                hw.coalesce_bindings();
                w.srel.hotwire = Some(hw);
                w
            };
            let w = build_case(true);
            let key = build_case(false);
            assert_eq!(w.srel, key.srel);
            assert_eq!(key.statement, w.statement[w.public_bits / 8..]);
            let t = &w.srel.tables[1];
            let rom = &w.srel.shout_roms[0];
            let links = &w.srel.hotwire.as_ref().unwrap().bindings;
            assert!(t
                .constraints
                .iter()
                .all(|c| c.is_linear() && c.folded_headroom_ok(1024)));
            assert_eq!(
                links.iter().filter(|l| matches!(l, Product { .. })).count(),
                expected_products
            );
            assert!(spliff_verify::links::fold::Layout::new(
                &w.srel,
                vec![rows, rows],
                &w.statement
            )
            .is_some());
            let count = rows - 1;
            let pitch = count.div_ceil(32);
            let mut planes = vec![!0; pitch * t.num_hints as usize];
            let public_words = t.public_ties as usize / 32;
            let mut outputs = vec![!0; count * public_words];
            w.streams[1].fill_batch(1, count, &mut outputs, &mut planes);
            let tail = u32::MAX >> ((32 - count % 32) % 32);
            assert!(planes
                .chunks_exact(pitch)
                .all(|p| p[pitch - 1] & !tail == 0));
            for r in [0, 1, 31, 32, 63, 64, 66].into_iter().filter(|&r| r < rows) {
                let row = crate::tests::check_row(&w, 1, r as u64);
                let (public, hints) = row[2..].split_at(t.public_ties as usize);
                if r > 0 {
                    for (i, &bit) in hints.iter().enumerate() {
                        let mask = planes[i * pitch + (r - 1) / 32];
                        assert_eq!(mask >> ((r - 1) % 32) & 1, u32::from(bit));
                    }
                }
                for j in 0..channels {
                    let at = (j * rows + r) * bytes;
                    let expected = Block::decode(kind, &raw[at..at + bytes]).dot(&x[r]);
                    let len = public_words / channels;
                    for (k, &v) in expected[..len].iter().enumerate() {
                        let i = j * len + k;
                        assert_eq!(word(&row, (2 + i * 32) as u32, 32), v as u32 as u64);
                        if r > 0 {
                            assert_eq!(outputs[(r - 1) * public_words + i], v as u32);
                        }
                    }
                }
                let mut bound = 0;
                for &link in links {
                    for k in 0..link.repetitions() {
                        let instance = link.instance(k).unwrap();
                        match instance {
                            Copy(P(0, src, a), P(1, dst, b), len) if dst == r as u32 => {
                                let act = crate::tests::check_row(&w, 0, src.into());
                                assert_eq!(
                                    &act[a as usize..][..len as usize],
                                    &row[b as usize..][..len as usize]
                                );
                            }
                            Copy(..) => {}
                            Pin(P(1, dst, _), _, _) if dst != r as u32 => {}
                            _ => {
                                assert!(matches_link(&row, instance, rom));
                                if let Pin(P(1, _, wire), len, _) = instance {
                                    bound += len;
                                    let mut wrong = row.clone();
                                    wrong[wire as usize] ^= true;
                                    assert!(!matches_link(&wrong, instance, rom));
                                }
                            }
                        }
                    }
                }
                assert_eq!(bound, 2 * rom.log_entries);
                if r == 0 {
                    for i in 0..public_words / channels {
                        let mut wrong = public.to_vec();
                        wrong[32 * i] ^= true;
                        assert!(t.checked_row(&wrong, hints).is_none());
                    }
                    let mut wrong = row.clone();
                    for &link in links {
                        let wire = match link {
                            WireLink::Rom(_, _, w, _) => w,
                            Product { out, .. } => out,
                            _ => continue,
                        };
                        wrong[wire as usize] ^= true;
                        assert!(!matches_link(&wrong, link, rom));
                        wrong[wire as usize] ^= true;
                    }
                }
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
                        .map(|p| {
                            Activation::new(n, 0.25 * (source + p + 1) as f32, |i| {
                                (i * 31 + source * 19 + p * 7) as i8
                            })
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
        let act_rows: Vec<_> = (0..4)
            .map(|r| crate::tests::check_row(&live_w, 0, r))
            .collect();
        let proj_rows: Vec<_> = (0..24)
            .map(|r| crate::tests::check_row(&live_w, 1, r))
            .collect();
        let hw = live_w.srel.hotwire.as_ref().unwrap();
        let mut stride_copies = 0usize;
        for &link in &hw.bindings {
            if matches!(link, WireLink::CopyStride(..)) {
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
                    link @ (Product { .. } | WireLink::Rom(..)) => {
                        for r in &proj_rows {
                            assert!(matches_link(r, link, &live_w.srel.shout_roms[0]));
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
        let ids = [0, 1, 2, 3, 4, 5, 6, 7];
        let capture = [Route {
            ids,
            scores: [0; EXPERTS],
        }];
        let mut live_links = vec![];
        router(&mut w, &[ids], &mut live_links, Some(&capture));
        let mut key = Witness::new("router", &[]);
        let mut key_links = vec![];
        router(&mut key, &[ids], &mut key_links, None);
        assert_eq!(key_links, live_links);
        assert_eq!(key.srel, w.srel);
        assert_eq!(key.public_bits, w.public_bits);
        assert_eq!(key.statement, w.statement[w.public_bits / 8..]);
        let t = &w.srel.tables[0];
        for i in 0..263 {
            let row = crate::tests::check_row(&w, 0, i);
            if i == 8 {
                let mut public = row[2..98].to_vec();
                for bit in [32, 62, 63] {
                    public[bit] = true;
                    assert!(t.checked_row(&public, &row[98..]).is_none());
                    public[bit] = false;
                }
            }
        }
    }
}

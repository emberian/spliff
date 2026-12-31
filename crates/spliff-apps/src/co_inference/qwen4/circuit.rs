use super::*;
use crate::{Inputs, Row};
use spliff_core::{
    srel::{Port, SparseRow, WireLink},
    BitSliceOp, HotwireLinkSpec, SrelBundle, TableSpec,
};
use spliff_verify::VerifierKey;

pub(super) const SCORE: u32 = X + 8 * HIDDEN as u32;
const MARGIN: u32 = SCORE + 24 * EXPERTS as u32;
const STRICT: u32 = MARGIN + 25 * (EXPERTS - 1) as u32;
const ROUTER_END: u32 = STRICT + (EXPERTS - 1) as u32;
pub(super) const Y: u32 = SCORE + 8 * INTER as u32;
const AUX: u32 = Y + 24 * OUTPUTS as u32;
const AUX_BITS: u32 = 1 + 24 + 48;
const EXPERT_END: u32 = AUX + AUX_BITS * INTER as u32;

pub(super) fn wide_panels(tokens: usize) -> bool {
    tokens >= 1024usize.div_ceil(LAYERS * CALLS)
}

/// Check whether the two physical tables alone fit the projected opening.
/// This is a lower bound. The full layout also needs link and projection pads.
/// In particular, do this before allocating a per-token binding list.
pub fn check_receipt_layout(tokens: usize) -> Result<()> {
    use spliff_prover::stage1::FoldedLayout;
    use spliff_verify::links::fold::Layout;

    let rows = tokens.checked_mul(LAYERS).ok_or("Qwen row overflow")?;
    let calls = rows.checked_mul(CALLS).ok_or("Qwen call overflow")?;
    let physical = SrelBundle {
        name: "qwen4/physical".into(),
        tables: vec![
            table("qwen4/router", ROUTER_END),
            table("qwen4/grouped", EXPERT_END),
        ],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let mut stmt = crate::Witness::new("qwen4/physical", &[]).statement;
    stmt.extend_from_slice(&(rows as u64).to_le_bytes());
    stmt.extend_from_slice(&(calls as u64).to_le_bytes());
    let mut layout = Layout::for_folded(&physical, vec![rows, calls], &stmt, false)
        .ok_or("invalid Qwen row counts")?;
    // This lower bound has no links yet. Account for the same panel
    // width that the projected protocol selects on the linked bundle.
    if wide_panels(tokens) {
        layout.k = 1024;
    }
    FoldedLayout::for_schedule(&physical, &layout, None)
        .filter(|fl| fl.terminal_rings() != 0)
        .ok_or("Qwen tables exceed the folded receipt layout")?;
    Ok(())
}

#[test]
fn receipt_geometry() {
    assert!(check_receipt_layout(1).is_ok());
    assert!(check_receipt_layout(64).is_ok());
    for n in [256, 1024] {
        assert!(check_receipt_layout(n).is_err());
    }
    assert_eq!(
        check_receipt_layout(4096).unwrap_err().to_string(),
        "Qwen tables exceed the folded receipt layout"
    );
}

fn table(name: &str, end: u32) -> TableSpec {
    TableSpec {
        name: name.into(),
        num_wires: end,
        public_ties: 0,
        num_hints: end - HEADER,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: (HEADER..end)
            .map(|dst| BitSliceOp::Hint {
                dst,
                hint_idx: dst - HEADER,
            })
            .collect(),
    }
}

// Public permutation, winners first and remaining IDs in increasing order.
// The matrix opening uses this same permutation of R, including all losers.
pub(super) fn order(ids: &[u8; TOP]) -> [usize; EXPERTS] {
    let mut rest = (0..EXPERTS).filter(|&j| !ids.contains(&(j as u8)));
    std::array::from_fn(|i| {
        ids.get(i)
            .map_or_else(|| rest.next().unwrap(), |&x| x as usize)
    })
}
fn ahead(j: usize) -> usize {
    (j - 1).min(TOP - 1)
}

pub(super) fn router() -> TableSpec {
    let mut spec = table("qwen4/router", ROUTER_END);
    for j in 1..EXPERTS {
        let mut terms = vec![(STRICT + j as u32 - 1, -1, 0)];
        for (i, k) in [(ahead(j), 1), (j, -1)] {
            terms.extend((0..24).map(|b| {
                (
                    SCORE + 24 * i as u32 + b,
                    if b == 23 { -k } else { k },
                    b as u8,
                )
            }));
        }
        terms.extend((0..25).map(|b| (MARGIN + 25 * (j as u32 - 1) + b, -1, b as u8)));
        spec.constraints.push(SparseRow::weighted(terms));
    }
    spec
}

fn experts(links: &mut Vec<WireLink>) -> TableSpec {
    let mut spec = table("qwen4/grouped", EXPERT_END);
    for j in 0..INTER as u32 {
        let gate = Y + 24 * j;
        let up = gate + 24 * INTER as u32;
        let sign = AUX + AUX_BITS * j;
        let relu = sign + 1;
        let product = relu + 24;
        spec.constraints
            .push(SparseRow::linear(vec![(sign, 1), (gate + 23, 1), (1, -1)]));
        links.push(WireLink::Product {
            table: 1,
            a: sign,
            b: gate,
            out: relu,
            a_bits: 1,
            b_bits: 23,
        });
        links.push(WireLink::Product {
            table: 1,
            a: relu,
            b: up,
            out: product,
            a_bits: 24,
            b_bits: 24,
        });
        spec.constraints
            .push(SparseRow::weighted((0..8).flat_map(|b| {
                [
                    (SCORE + 8 * j + b, 1, b as u8),
                    (product + 16 + b, -1, b as u8),
                ]
            })));
    }
    spec
}

pub(super) fn router_row(row: &mut Row<'_>, trace: &LayerTrace) {
    row.bytes(&trace.winners);
    for &x in &trace.input {
        row.put(x as u8 as u64, 8);
    }
    let ids = order(&trace.winners);
    let scores = ids.map(|e| trace.scores[e]);
    for s in scores {
        row.put(s as u64 & 0xffffff, 24);
    }
    for j in 1..EXPERTS {
        let i = ahead(j);
        let d = scores[i] - scores[j] - i32::from(ids[j] < ids[i]);
        row.put(d as u64 & 0x1ffffff, 25);
    }
    for j in 1..EXPERTS {
        row.put(u64::from(ids[j] < ids[ahead(j)]), 1);
    }
}

fn expert_row(row: &mut Row<'_>, trace: &LayerTrace, call: Call) {
    let e = &trace.experts[call.rank as usize];
    row.put(call.key(), 64);
    for &x in trace.input.iter().chain(&e.hidden) {
        row.put(x as u8 as u64, 8);
    }
    for &s in e.gate.iter().chain(&e.up).chain(&e.down) {
        row.put(s as u64 & 0xffffff, 24);
    }
    for (&g, &u) in e.gate.iter().zip(&e.up) {
        let positive = g.max(0) as u64;
        row.put(u64::from(g >= 0), 1);
        row.put(positive, 24);
        row.put(positive * (u as u64 & 0xffffff), 48);
    }
}

impl Plan {
    pub(super) fn key(&self) -> VerifierKey {
        let n = self.tokens.len();
        let mut bindings = vec![];
        for (l, bucket) in self.buckets.iter().enumerate() {
            let start = l * n;
            bucket.bind(&mut bindings, start as u32, (start * CALLS) as u32);
            for (t, winners) in bucket.winners().iter().enumerate() {
                let row = (start + t) as u32;
                let ids = order(winners);
                for j in (1..EXPERTS).step_by(64) {
                    let bits = (EXPERTS - j).min(64);
                    let word = (j..j + bits)
                        .fold(0, |v, k| v | u64::from(ids[k] < ids[ahead(k)]) << (k - j));
                    bindings.push(WireLink::Pin(
                        Port(0, row, STRICT + j as u32 - 1),
                        bits as u8,
                        word,
                    ));
                }
                let b = &self.blocks[t * LAYERS + l];
                for (i, x) in b.input.as_chunks::<8>().0.iter().enumerate() {
                    bindings.push(WireLink::Pin(
                        Port(0, row, X + 64 * i as u32),
                        64,
                        u64::from_le_bytes(x.map(|v| v as u8)),
                    ));
                }
            }
        }
        VerifierKey::from_srel(SrelBundle {
            name: format!(
                "spliff/qwen4/blocks/v1/{}",
                blake3::Hash::from(model_digest())
            ),
            tables: vec![router(), experts(&mut bindings)],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: Some(HotwireLinkSpec {
                bindings,
                regions: vec![],
                virtual_reads: vec![],
            }),
        })
    }

    pub(super) fn prove(
        &self,
        vk: &VerifierKey,
        ports: &projection::Ports<'_>,
        session: &Session,
        stmt: &[u8],
        profile: TerminalProfile,
        engine: Option<&dyn spliff_prover::FusedTableEngine>,
    ) -> Result<Vec<u8>> {
        let n = self.tokens.len();
        let router = Inputs {
            rows: LAYERS * n,
            width: (ROUTER_END - HEADER) as usize,
            write: |i: usize, row: &mut Row<'_>| {
                router_row(row, &session.layers[(i % n) * LAYERS + i / n])
            },
        };
        let grouped = Inputs {
            rows: LAYERS * n * CALLS,
            width: (EXPERT_END - HEADER) as usize,
            write: |i: usize, row: &mut Row<'_>| {
                let l = i / (n * CALLS);
                let call = self.buckets[l].calls()[i % (n * CALLS)];
                expert_row(row, &session.layers[call.token as usize * LAYERS + l], call);
            },
        };
        let router = packed::Packed(router);
        let grouped = packed::Packed(grouped);
        spliff_prover::folded::prove_projected_with_engine(
            engine,
            vk,
            stmt,
            &[&router, &grouped],
            profile,
            ports,
        )
        .map_err(|e| format!("Qwen folded proof: {e:?}").into())
    }
}

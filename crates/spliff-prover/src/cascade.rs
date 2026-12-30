//! Split folds for tables larger than a direct opening. The final
//! unmasked image must be computed independently. The path hashes in a
//! receipt do not authenticate the input columns by themselves.
use crate::{
    bridge::{Bridge, PlaneFold},
    terminal, FoldedTableState, ProveError,
};
use rayon::prelude::*;
use zeroize::Zeroizing;
use spliff_core::{b4, field::*, SpliffProof, TableFoldSummary};
use spliff_verify::{
    cascade::{FoldBinding, COORDS, LEAF},
    terminal::begin,
    VerifierKey,
};

fn split(x: &mut Vec<i64>, values: impl Iterator<Item = i32>) {
    for v in values {
        // A fixed signed top digit and three unsigned low digits give an
        // injective encoding, also for i32::MIN.
        let [a, b, c, d] = v.to_le_bytes();
        x.extend([i64::from(a), i64::from(b), i64::from(c), i64::from(d as i8)]);
    }
}

fn column_image(key: &[Ring60], x: &[i64]) -> Vec<Ring60> {
    let stride = key.len() / PM60_RANK;
    let data = Zeroizing::new(x.chunks_exact(PM60_D).map(slots60).collect::<Vec<_>>());
    key.chunks_exact(stride)
        .map(|row| inner60(&row[..LEAF], &data))
        .collect()
}

fn hop(key: &[Ring60], prefix: &mut blake3::Hasher, path: &mut Ring60, x: &[i64]) -> Vec<i64> {
    let cols = x.len() / COORDS;
    prefix.update(&(cols as u64).to_le_bytes());
    // Ordered digests of the full PM60 column images before the draw.
    // Replay recomputes the images, so only their transcript roots travel.
    let images: Vec<_> = x
        .par_chunks_exact(COORDS)
        .map(|src| {
            let t = column_image(key, src);
            let mut tr = spliff_core::Transcript::cascade();
            tr.absorb_rings(b"split-column", &t);
            tr.squeeze_digest(b"image")
        })
        .collect();
    for digest in images {
        prefix.update(&digest);
    }
    let digest = prefix.finalize();
    for (out, v) in path[..].iter_mut().zip(digest.as_bytes().chunks_exact(4)) {
        *out = u64::from(u32::from_le_bytes(v.try_into().unwrap()));
    }
    let mut draws = prefix.finalize_xof();
    prefix.update(digest.as_bytes());
    // One ring fold keeps the leaf inside the terminal width budget.
    let mut out = vec![0; COORDS];
    let mut scratch = Zeroizing::new(vec![0; COORDS]);
    for src in x.chunks_exact(COORDS) {
        let mut seed = [0; 32];
        draws.fill(&mut seed);
        let unit = spliff_core::Transcript::draw_quinary_unit(&seed);
        terminal::shift(&mut scratch, src, &unit);
        for (d, v) in out.iter_mut().zip(scratch.iter()) {
            *d += v;
        }
    }
    out
}

// Only homogeneous linear equations commute with the backend contraction.
// The folded constant-one wire holds the sum of live column weights.
fn linear_rows(t: &spliff_core::TableSpec, st: &FoldedTableState) -> Option<()> {
    let w = t.num_wires as usize;
    for (lane, z) in st.folded_z.chunks_exact(w).enumerate() {
        if z[0] != 0 || (lane as u64 >= st.active_rows && z.iter().any(|&v| v != 0)) {
            return None;
        }
        for chunk in &t.onehot_chunks {
            let base = chunk.base_wire as usize;
            let end = base.checked_add(1usize.checked_shl(chunk.log_width.into())?)?;
            let total = z
                .get(base..end)?
                .iter()
                .copied()
                .map(i64::from)
                .sum::<i64>();
            if total != i64::from(z[1]) {
                return None;
            }
        }
        for gate in t.constraints.iter().filter(|g| g.is_linear()) {
            let mut lhs = 0i128;
            for (index, k) in gate.coefficients() {
                lhs += i128::from(*z.get(index as usize)?) * i128::from(k);
            }
            if lhs != 0 {
                return None;
            }
        }
    }
    Some(())
}

fn contract(
    vk: &VerifierKey,
    statement: &[u8],
    states: &[FoldedTableState],
) -> Result<(FoldBinding, Zeroizing<Vec<i64>>), ProveError> {
    if states.len() != vk.srel.tables.len() || states.is_empty() || states.len() > u16::MAX as usize
    {
        return Err(ProveError::Layout);
    }
    let statement_digest = *blake3::hash(statement).as_bytes();
    let mut prefix = blake3::Hasher::new_keyed(&vk.vk_digest);
    prefix
        .update(b"spliff/pm60/split/v2")
        .update(&statement_digest)
        .update(&(states.len() as u64).to_le_bytes());
    let mut tables = Vec::new();
    let mut x = Zeroizing::new(Vec::new());
    for (i, (t, st)) in vk.srel.tables.iter().zip(states).enumerate() {
        let w = t.num_wires as usize;
        let (pack, k) = b4::layout(w).ok_or(ProveError::Layout)?;
        if w < 2
            || st.table_idx as usize != i
            || st.active_rows == 0
            || st.pack_rows as usize != pack
            || st.num_panels as u64 != st.active_rows.div_ceil((pack * k) as u64)
            || st.folded_z.len() != w * pack
            || !st.link_eval_claims.is_empty()
        {
            return Err(ProveError::Layout);
        }
        linear_rows(t, st).ok_or(ProveError::InvalidRow)?;
        prefix
            .update(&st.active_rows.to_le_bytes())
            .update(&st.panel_commitments_digest);
        tables.push(TableFoldSummary::from(st));
    }
    let rings = states
        .iter()
        .map(|st| st.folded_z.len().div_ceil(256))
        .max()
        .unwrap_or(0);
    let b4_key = b4::BlockKey::new(rings);
    if states.iter().all(|st| st.folded_z.len() <= 65536) {
        // Replay binds every byte plane. The opening covers their signed sum.
        let folded = PlaneFold::checked(&b4_key, prefix.finalize().as_bytes(), states)
            .map_err(ProveError::Bridge)?;
        prefix.update(b"shared-b4").update(&folded.digest);
        x.extend(folded.z.into_iter().map(i64::from));
        split(&mut x, folded.bridge.quotient.into_iter());
        split(&mut x, folded.bridge.image.into_iter().map(|c| c as i32));
    } else {
        // The generic backend permits widths up to 524288. Do not apply
        // the 65536-coordinate integer bound to these descriptors.
        prefix.update(b"wide-b4");
        for st in states {
            let bridge = Bridge::checked_split(&b4_key, st).map_err(ProveError::Bridge)?;
            split(&mut x, st.folded_z.iter().copied());
            split(&mut x, bridge.quotient.into_iter());
            split(&mut x, bridge.image.into_iter().map(|c| c as i32));
        }
    }
    let padded = x.len().next_multiple_of(COORDS);
    x.resize(padded, 0);
    let mut path = [0; PM60_D];
    if x.len() > COORDS {
        x = Zeroizing::new(hop(&vk.terminal_key_slots, &mut prefix, &mut path, &x));
    }
    let image = column_image(&vk.terminal_key_slots, &x);
    Ok((
        FoldBinding {
            vk_digest: vk.vk_digest,
            statement_digest,
            tables,
            path,
            image,
        },
        x,
    ))
}

/// Use states from a separate trusted execution. This is a reference
/// for the contracted column, not a verification of the row semantics.
pub fn replay_binding(
    vk: &VerifierKey,
    statement: &[u8],
    states: &[FoldedTableState],
) -> Result<FoldBinding, ProveError> {
    contract(vk, statement, states).map(|(binding, _)| binding)
}

pub fn prove_folded(
    vk: &VerifierKey,
    statement: &[u8],
    states: &[FoldedTableState],
) -> Result<Vec<u8>, ProveError> {
    prove_folded_with_profile(
        vk,
        statement,
        states,
        spliff_core::TerminalProfile::default(),
    )
}

pub fn prove_folded_with_profile(
    vk: &VerifierKey,
    statement: &[u8],
    states: &[FoldedTableState],
    profile: spliff_core::TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let (binding, mut x) = contract(vk, statement, states)?;
    let mut rng = crate::entropy()?;
    let key = &vk.terminal_key_slots;
    let commitment = terminal::commit(key, &mut x, profile, 0, &mut rng)?;
    let mut p = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest: binding.statement_digest,
        columns: 0,
        profile,
        tables: binding.tables.clone(),
        root_commitment: commitment.root,
        sumcheck_rounds: Vec::new(),
        cascade_commitments: vec![binding.path],
        linear_tie_rings: [[0; PM60_D]; spliff_core::wire::TIES],
        schnorr_digest: [0; 32],
        rice_response: Vec::new(),
    };
    let mut tr = begin(&p);
    let (linear, rhs) = binding.linear(key, &mut tr, &p).ok_or(ProveError::Layout)?;
    terminal::open(key, &mut p, tr, &linear, rhs, &x, commitment.exact, rng)
        .ok_or(ProveError::Response)?;
    crate::encode(p)
}

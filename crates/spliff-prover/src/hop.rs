//! Commit both columns before the matrix challenges. Blinding is
//! independent per column and folded with the same ring challenge.
use crate::{sumcheck, terminal, ProveError};
use spliff_core::{field::*, SpliffProof};
use spliff_verify::{hop, relation::System, terminal::begin};

/// Prove two ring-aligned rows under a prepared key, one per commitment.
/// Unlike automatic size-based routing, this always uses the two-column
/// transcript. The chosen device supplies the actual assignment. As on the
/// direct path, prove_masked checks every equation before proving.
pub fn try_prove_pair(
    engine: &dyn crate::FusedTableEngine,
    vk: &spliff_verify::VerifierKey,
    statement: &[u8],
    input: &dyn crate::TableInputStream,
    privacy: spliff_core::PrivacyMode,
    profile: spliff_core::TerminalProfile,
) -> Result<Vec<u8>, ProveError> {
    let [table] = vk.srel.tables.as_slice() else {
        return Err(ProveError::Layout);
    };
    let width = table.num_wires as usize;
    if input.total_rows() != 2 || width % PM60_D != 0 || !table.check_schedule() {
        return Err(ProveError::Layout);
    }
    let tables = vec![spliff_core::TableFoldSummary {
        table_idx: 0,
        active_rows: 2,
        num_panels: 1,
        pack_rows: 1,
        stage1_digest: [0; 32],
    }];
    let (sys, None) = spliff_verify::relation::compile_packed(&vk.srel, &tables, statement)
        .ok_or(ProveError::Layout)?
    else {
        return Err(ProveError::Unsupported);
    };
    let mut x = Vec::with_capacity(sys.coords);
    engine.trace_table(table, input, privacy, &mut |n, pack, words| {
        if n == 0 || n > (sys.coords - x.len()) / width || !(1..=64).contains(&pack) {
            return Err(ProveError::Layout);
        }
        let stride = (pack * width).div_ceil(256) * 8;
        if words.len() != n.div_ceil(pack) * stride {
            return Err(ProveError::Layout);
        }
        for i in 0..n {
            let start = i / pack * stride + i % pack * (width / 32);
            for &word in &words[start..start + width / 32] {
                x.extend((0..32).map(|j| i64::from((word >> j) & 1)));
            }
        }
        Ok(())
    })?;
    if x.len() != sys.coords {
        return Err(ProveError::Layout);
    }
    let p = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest: *blake3::hash(statement).as_bytes(),
        continuation: None,
        columns: 2,
        profile,
        tables,
        root_commitment: Vec::new(),
        sumcheck_rounds: Vec::new(),
        cascade_commitments: Vec::new(),
        linear_tie_rings: [[0; PM60_D]; spliff_core::wire::TIES],
        schnorr_digest: [0; 32],
        rice_response: Vec::new(),
    };
    prove(&vk.terminal_key_slots, &sys, p, x)
}

/// Prover routing thresholds within the direct matrix limits.
pub(super) fn use_two_columns(coords: usize, tables: usize) -> bool {
    const SINGLE_TABLE: usize = 5_888;
    const MULTI_TABLE: usize = 13_056;
    let max = if tables == 1 {
        SINGLE_TABLE
    } else {
        MULTI_TABLE
    };
    coords > spliff_verify::relation::MAX_DATA && coords <= max
}

pub fn prove(
    key: &spliff_verify::terminal::TerminalKey,
    sys: &System,
    mut p: SpliffProof,
    mut x: Vec<i64>,
) -> Result<Vec<u8>, ProveError> {
    let mut rng = crate::entropy()?;
    let rounds = (sys.equations.len() + 2).next_power_of_two().ilog2() as usize;
    let width = x.len().div_ceil(2 * PM60_D);
    x.resize(2 * width * PM60_D, 0);
    let mut y = x.split_off(width * PM60_D);
    let first = terminal::commit_column(false, key, &mut x, p.profile, rounds, &mut rng)
        .ok_or(ProveError::Response)?;
    let second = terminal::commit_column(true, key, &mut y, p.profile, rounds, &mut rng)
        .ok_or(ProveError::Response)?;
    p.root_commitment = first.root;
    p.cascade_commitments = second.root;
    let mut tr = begin(&p);
    let raw = [&x[..width * PM60_D], &y[..width * PM60_D]].concat();
    let start = width * PM60_D + 2 * spliff_verify::sumcheck::PAD_START;
    let bank = spliff_verify::sumcheck::bank_width(p.profile, rounds, true);
    let end = (width + bank) * PM60_D;
    let pads = [&x[start..end], &y[start..end]].concat();
    p.sumcheck_rounds =
        sumcheck::prove_masked(sys, tr.clone(), &raw, &pads).ok_or(ProveError::Sumcheck)?;
    let (row, rhs) =
        spliff_verify::sumcheck::linear(sys, &mut tr, &p).ok_or(ProveError::Sumcheck)?;
    let width = width + bank;

    let slots = |a: &[i64]| {
        a[..end]
            .chunks_exact(PM60_D)
            .map(slots60)
            .collect::<Vec<_>>()
    };
    let (a, b) = (slots(&x), slots(&y));
    let (a, b) = (a.as_slice(), b.as_slice());
    for (tie, r) in p.linear_tie_rings.iter_mut().zip(&row) {
        let (l0, l1) = r.split_at(width);
        let d0 = inner60(l0, a);
        let d1 = inner60(l1, b);
        *tie = core::array::from_fn(|i| add60(d0[i], d1[i]));
        p.cascade_commitments
            .extend([inner60(l1, a), inner60(l0, b)]);
    }
    let f = hop::fold(&p, &mut tr, row, rhs).ok_or(ProveError::Sumcheck)?;
    let mut folded = vec![0; x.len()];
    terminal::shift(&mut folded, &y, &f.challenge);
    for (v, a) in folded.iter_mut().zip(x) {
        *v += a;
    }
    let z = slots(&folded);
    if f.linear
        .iter()
        .zip(&f.tie)
        .any(|(l, t)| inner60(l, &z) != *t)
    {
        return Err(ProveError::Sumcheck);
    }
    // Fold the exact images with the same coin as the two rounded roots.
    let c = slots60(&f.challenge.map(i64::from));
    let exact = first
        .exact
        .iter()
        .zip(&second.exact)
        .map(|(a, b)| hop::add_product(a, &c, b))
        .collect();
    terminal::respond(
        key, &mut p, tr, &f.linear, &f.root, exact, &f.tie, &folded, rng,
    )
    .ok_or(ProveError::Response)?;
    crate::encode(p)
}

// Force a small two-column opening so the direct receipt limit doesn't
// route the statistical profiles to a different proof format. In a unit
// build respond() also compares the folded exact image to the full map.
#[test]
fn statistical_two_column_opening() {
    use spliff_core::{SrelBundle, TableFoldSummary, TableSpec, TerminalProfile::*};
    use spliff_verify::{relation::compile_mode, VerifierKey};

    let table = TableSpec {
        name: "public".into(),
        num_wires: 3,
        public_ties: 1,
        num_hints: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![],
    };
    let vk = VerifierKey::from_srel(SrelBundle {
        name: "two banks".into(),
        tables: vec![table; 2],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    });
    let statement = [0x59u8, 0x8c, 0x7b, 0xc0, 0x18, 0xa3, 0x65, 0xe1];
    let tables: Vec<_> = (0..2)
        .map(|table_idx| TableFoldSummary {
            table_idx,
            active_rows: 32,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        })
        .collect();
    let sys = compile_mode(&vk.srel, &tables, &statement, true).unwrap();
    let x: Vec<_> = statement
        .into_iter()
        .flat_map(|bits| (0..8).flat_map(move |j| [0, 1, i64::from((bits >> j) & 1)]))
        .collect();
    for profile in [StatisticalLhlZk, StatisticalLhlZk72] {
        let p = SpliffProof {
            vk_digest: vk.vk_digest,
            statement_digest: *blake3::hash(&statement).as_bytes(),
            continuation: None,
            columns: 2,
            profile,
            tables: tables.clone(),
            root_commitment: vec![],
            sumcheck_rounds: vec![],
            cascade_commitments: vec![],
            linear_tie_rings: [[0; PM60_D]; spliff_core::wire::TIES],
            schnorr_digest: [0; 32],
            rice_response: vec![],
        };
        let bytes = prove(&vk.terminal_key_slots, &sys, p, x.clone()).unwrap();
        assert!(vk.verify_with_profile(&statement, &bytes, profile));
    }
}

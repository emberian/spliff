//! Public fixtures for lean/FoldedReceiptAudit.lean. All inputs are synthetic.
//! Emit only after checking the full receipt with the production verifier.
#[path = "../../spliff-verify/tests/support/linked_receipt.rs"]
mod linked_receipt;

use spliff_core::{
    codec, transcript::BEGIN_DOMAIN, PrivacyMode, SpliffProof, SrelBundle, TerminalProfile,
    Transcript,
};
use spliff_prover::{folded as prove, prove_b4_standalone_with_engine, TableInputStream};
use spliff_verify::{
    b4_folded,
    folded::{folded_domain, FoldedLayout},
    links::{fold, protocol},
    pcs::{layers::Shape, E4Cursor, PCS_RANK},
    VerifierKey,
};
use std::{fs, path::Path};

struct Zeros(u64);

impl TableInputStream for Zeros {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, _: u64, _: usize, public: &mut [u32], hints: &mut [u32]) {
        public.fill(0);
        assert!(hints.is_empty());
    }
}

fn export(
    dir: &Path,
    s: &SrelBundle,
    stmt: &[u8],
    streams: &[&dyn TableInputStream],
    columns: u8,
    wide: bool,
) {
    let profile = TerminalProfile::ZeroAbortZk;
    let vk = VerifierKey::from_srel(s.clone());
    let proof = match (columns, wide) {
        (5, false) => prove_b4_standalone_with_engine(
            &spliff_cpu::CpuEngine::new(),
            &vk,
            stmt,
            streams,
            PrivacyMode::default(),
            profile,
        ),
        (3, false) => prove::prove_folded_standalone(&vk, stmt, streams, profile),
        (3, true) => prove::prove_folded_1024(&vk, stmt, streams, profile),
        _ => unreachable!(),
    }
    .unwrap();
    let verified = vk.verify_folded_opening(stmt, &proof, profile).unwrap();
    let p = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(p.columns, columns);
    let rows = p.tables.iter().map(|t| t.active_rows as usize).collect();
    let (layout, shapes, domain) = if columns == 5 {
        let (l, shapes) = b4_folded::bundle_layout(s, rows, stmt, wide).unwrap();
        (l, Some(shapes), b4_folded::DOMAIN)
    } else {
        (
            fold::Layout::for_folded(s, rows, stmt, wide).unwrap(),
            None,
            folded_domain(wide),
        )
    };
    let fl = FoldedLayout::with_shapes(s, &layout, shapes.as_deref(), 0).unwrap();
    let roots = &p.cascade_commitments;
    let w0 = Shape::new(fl.w0_total, true).unwrap().roots();

    let mut tr = Transcript::new(&BEGIN_DOMAIN, &p.vk_digest);
    tr.absorb_bytes(domain, &[profile as u8, columns]);
    tr.absorb_bytes(b"statement", &p.statement_digest);
    tr.absorb_u64(p.tables.len() as u64);
    for t in &p.tables {
        tr.absorb_u64(t.table_idx as u64);
        tr.absorb_u64(t.active_rows);
    }
    tr.absorb_rings(b"folded/u-c", &roots[..PCS_RANK]);
    let stage = tr.squeeze_digest(b"folded/stage1");
    assert!(p.tables.iter().all(|t| t.stage1_digest == stage));
    let mut packet = stage.to_vec();
    packet.extend(tr.squeeze_digest(b"tensor-bin1/v3"));
    if fl.non_linear {
        let mut cursor = E4Cursor::new(&p.sumcheck_rounds);
        let mut session = protocol::Session::verify(&mut cursor);
        protocol::projected_links(s, &layout, &mut tr, &mut session, None).unwrap();
    }
    tr.absorb_rings(b"folded/u-ygz", &roots[PCS_RANK..2 * PCS_RANK]);
    packet.extend(tr.clone().squeeze_digest(b"shared-alpha"));
    packet.extend(
        fold::alpha(&mut tr, fl.k)
            .as_flattened()
            .iter()
            .map(|&x| x as u8),
    );
    let mut at = 2 * PCS_RANK;
    if columns == 5 {
        tr.absorb_rings(b"folded/u-z", &roots[at..at + PCS_RANK]);
        at += PCS_RANK;
    }
    tr.absorb_rings(b"folded/u-0", &roots[at..at + w0]);
    for (tag, n) in [
        (b"folded/gram-lam".as_slice(), fold::TAU),
        (b"folded/gram-mu", fold::TAU),
        (b"folded/gram-diag", 1),
    ] {
        for _ in 0..n {
            packet.extend(tr.draw_e4(tag).0.into_iter().flat_map(u64::to_le_bytes));
        }
    }
    let (lift, rest) = codec::unpack_lift(profile, &p.schnorr_digest, &p.rice_response).unwrap();
    let (hint, _) = codec::split_hint(rest, profile.rank()).unwrap();
    let width = verified.response.len() / 64 - profile.rank();
    let mut decoded = Vec::<u8>::new();
    for words in [
        &p.root_commitment[..],
        &p.cascade_commitments,
        &p.linear_tie_rings,
    ] {
        decoded.extend(words.as_flattened().iter().flat_map(|x| x.to_le_bytes()));
    }
    for (a, b) in &p.sumcheck_rounds {
        decoded.extend(a.0.into_iter().chain(b.0).flat_map(u64::to_le_bytes));
    }
    decoded.extend(lift.map(|x| x as u8));
    decoded.extend(hint);
    decoded.extend(
        verified.response[..width * 64]
            .iter()
            .flat_map(|x| x.to_le_bytes()),
    );
    fs::create_dir_all(dir).unwrap();
    let write = |name: &str, b: &[u8]| fs::write(dir.join(name), b).unwrap();
    write("receipt", &proof);
    write("relation", &s.encode());
    write("statement", stmt);
    write(
        "plan",
        &[fl.k as u64, w0 as u64, width as u64]
            .map(u64::to_le_bytes)
            .as_flattened(),
    );
    write("prefix", &packet);
    write("decoded", &decoded);
    // The Lean checker takes the public terminal matrix in row order.
    // Omit unused columns since the verifier can cache a wider matrix.
    let key = vk.terminal_key_for_width(width);
    let stride = key.len() / spliff_core::PM60_RANK;
    let words = key
        .chunks_exact(stride)
        .take(profile.rank())
        .flat_map(|row| row[..width].as_flattened())
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    write("key", &words);
    let (anchor, tie) = verified.nonce_inputs.unwrap();
    write("anchor", &anchor);
    write(
        "tie",
        &tie.as_flattened()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    write("norm", &verified.norm_sq.to_le_bytes());
    println!(
        "{} mode={columns} k={} W0={} width={width} proof={}",
        dir.display(),
        fl.k,
        fl.w0_total,
        proof.len()
    );
}

// PrivateFixture.lean uses two product gates with a single cross-table copy.
// The public output alternates by row. A zero output admits either (0,1)
// or (1,0), and the last row ties the first factor across the two tables.
struct Products {
    secret: bool,
    bad_product: bool,
    bad_copy: bool,
}

impl Products {
    fn factors(&self, row: u64) -> [bool; 2] {
        if row % 2 == 1 || (self.bad_product && row == 0) {
            [true, true]
        } else {
            let x = self.secret ^ (self.bad_copy && row == 128);
            [x, !x]
        }
    }
}

impl TableInputStream for Products {
    fn total_rows(&self) -> u64 {
        129
    }

    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        let pitch = count.div_ceil(32);
        hints.fill(0);
        for (i, y) in public.iter_mut().enumerate().take(count) {
            let row = start + i as u64;
            *y = (row % 2) as u32;
            for (j, bit) in self.factors(row).into_iter().enumerate() {
                hints[j * pitch + i / 32] |= u32::from(bit) << (i % 32);
            }
        }
    }
}

fn private_fixtures(dir: &Path) {
    use spliff_core::{
        srel::{HotwireLinkSpec, Port, SparseRow, WireLink},
        BitSliceOp, TableSpec,
    };
    let s = SrelBundle {
        name: "linked-private-products".into(),
        tables: ["left", "right"]
            .map(|name| TableSpec {
                name: name.into(),
                num_wires: 5,
                public_ties: 1,
                num_hints: 2,
                onehot_chunks: vec![],
                constraints: vec![SparseRow::product(vec![(2, 1)], 3, 4)],
                forward_schedule: vec![
                    BitSliceOp::Hint {
                        dst: 3,
                        hint_idx: 0,
                    },
                    BitSliceOp::Hint {
                        dst: 4,
                        hint_idx: 1,
                    },
                ],
            })
            .into(),
        hotwire: Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: vec![WireLink::Copy(Port(0, 128, 3), Port(1, 128, 3), 1)],
        }),
        shout_roms: vec![],
        twist_memories: vec![],
    };
    let mut stmt = vec![0u8; 33];
    for i in 0..258 {
        stmt[i / 8] |= (((i % 129) % 2) as u8) << (i % 8);
    }
    stmt.extend_from_slice(b"SPLIFF-APP\x01");
    stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    stmt.extend_from_slice(s.name.as_bytes());
    for n in [0u64, 129, 129] {
        stmt.extend_from_slice(&n.to_le_bytes());
    }
    let vk = VerifierKey::from_srel(s.clone());
    let profile = TerminalProfile::ZeroAbortZk;
    let a = Products {
        secret: false,
        bad_product: false,
        bad_copy: false,
    };
    let b = Products { secret: true, ..a };
    assert_ne!(a.factors(128), b.factors(128));
    for (name, input) in [("private0", &a), ("private1", &b)] {
        export(&dir.join(name), &s, &stmt, &[input, input], 3, false);
    }
    for changed in [
        Products {
            bad_copy: true,
            ..a
        },
        Products {
            bad_product: true,
            ..a
        },
    ] {
        // Both controls have the same public bits and row counts. Exactly
        // one predicate fails. A layout or resource error is not a pass.
        let rows_hold = (0..129).all(|r| {
            let [x, y] = changed.factors(r);
            (x && y) == (r % 2 == 1)
        });
        assert_eq!(rows_hold, !changed.bad_product);
        assert_eq!(
            a.factors(128)[0] == changed.factors(128)[0],
            !changed.bad_copy
        );
        match prove::prove_folded_standalone(&vk, &stmt, &[&a, &changed], profile) {
            Ok(proof) => assert!(!vk.verify_hiding(&stmt, &proof, profile)),
            Err(spliff_prover::ProveError::InvalidRow | spliff_prover::ProveError::Sumcheck) => {}
            Err(e) => panic!("unexpected error on invalid witness: {e:?}"),
        }
    }
    println!("Private fixture: invalid product and inconsistent private copy rejected");
}

fn main() {
    let arg = std::env::args_os().nth(1).expect("output directory");
    let dir = Path::new(&arg);
    private_fixtures(dir);
    for (job, count, mode) in [("simon128", 128, 3), ("sha256", 1024, 5)] {
        let w = spliff_apps::hashes::batch(
            spliff_apps::hashes::Hash::parse(job).unwrap(),
            count,
            false,
        )
        .unwrap();
        export(
            &dir.join(job),
            &w.srel,
            &w.statement,
            &w.streams(),
            mode,
            false,
        );
    }
    let (bundle, stmt) = linked_receipt::fixture();
    export(
        &dir.join("linked"),
        &bundle,
        &stmt,
        &[&Zeros(2049), &Zeros(1025)],
        3,
        true,
    );
}

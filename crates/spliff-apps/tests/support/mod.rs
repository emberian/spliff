//! Receipts that reach the verifier's relation check with a false claim.
//! Unit tests use this file as `crate::reprove`, integration tests as
//! `mod support`.
//!
//! The honest prover refuses a witness whose public wires differ from the
//! statement, or whose rows break the matrix, before any receipt exists.
//! Flipping a statement byte after proving is rejected by the
//! statement-digest compare, which holds for a relation with no public
//! ties at all. The receipts made here pass both digest compares and carry
//! the transcript the verifier replays. They are honest proofs of a
//! neighbouring claim, presented as proofs of the claim under test:
//!
//! * [claim] proves one statement and binds the digest of another. The
//!   verifier can then reject only through what it reads from the statement
//!   bytes: the public ties (`relation::compile_inner` and
//!   `RelationKey::bind` for direct receipts, `folded::linear_port_table`
//!   for folded ones) and the trailer (`relation::check_app_statement`).
//!
//! A proof made under one relation says nothing under another, even for a
//! witness that satisfies both: the verifier's sumcheck is over its own
//! batched forms. So a broken matrix row or link cannot be brought before
//! `VerifierKey::verify` this way. For linear rows, [linear_port_holds]
//! evaluates the verifier's own batched equation on explicit rows instead.
#![allow(dead_code)]

use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_prover::TableInputStream;
use spliff_verify::VerifierKey;

/// Dense public bits at the head of a statement: every row of every table.
pub fn public_bits(srel: &SrelBundle, streams: &[&dyn TableInputStream]) -> usize {
    assert_eq!(srel.tables.len(), streams.len());
    srel.tables
        .iter()
        .zip(streams)
        .try_fold(0usize, |total, (t, s)| {
            let rows = usize::try_from(s.total_rows()).ok()?;
            total.checked_add(rows.checked_mul(t.public_ties as usize)?)
        })
        .expect("public bit count overflow")
}

fn digests_agree(vk: &VerifierKey, statement: &[u8], proof: &[u8]) {
    let parsed = SpliffProof::from_bytes(proof).expect("receipt encoding");
    assert!(parsed.vk_digest == vk.vk_digest, "key digest in the receipt");
    assert!(
        &parsed.statement_digest == blake3::hash(statement).as_bytes(),
        "statement digest in the receipt"
    );
}

/// Prove `proved`, which the streams satisfy, with the ordinary prover and
/// present the receipt as a proof of `claimed`. Returns the verifier's
/// answer for `claimed`. Panics if the prover refuses, or if the receipt
/// would be stopped by a digest compare.
pub fn claim(
    srel: &SrelBundle,
    proved: &[u8],
    claimed: &[u8],
    streams: &[&dyn TableInputStream],
) -> bool {
    let proof = spliff_prover::prove_claiming_for_tests(
        &spliff_cpu::CpuEngine::new(),
        srel,
        proved,
        claimed,
        streams,
        PrivacyMode::ZkConstantTime,
        TerminalProfile::default(),
    )
    .unwrap_or_else(|e| panic!("the prover refused the proved statement: {e:?}"));
    let vk = VerifierKey::from_srel(SrelBundle::decode(&srel.encode()).expect("relation encoding"));
    digests_agree(&vk, claimed, &proof);
    vk.verify(claimed, &proof)
}

// The opaque application payload of a `SPLIFF-APP` trailer, if not empty.
fn payload(srel: &SrelBundle, statement: &[u8], public_bits: usize) -> Option<usize> {
    let start = public_bits.div_ceil(8) + b"SPLIFF-APP\x01".len() + 4 + srel.name.len();
    let len = u64::from_le_bytes(statement.get(start..start + 8)?.try_into().ok()?);
    (len != 0).then_some(start + 8)
}

/// The witness holds the proved value on every public wire. The claim
/// differs from the proved statement in one public bit, so the public tie
/// of that wire is the only equation whose right-hand side differs between
/// prover and verifier. Two controls separate that from the relabelling
/// itself: the same entry point with the claim equal to the proved
/// statement must verify, and so must a claim that differs only in the
/// trailer payload, which no equation reads.
pub fn assert_public_ties_bind(
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    bits: &[usize],
) {
    let n = public_bits(srel, streams);
    assert!(
        claim(srel, statement, statement, streams),
        "control: the claim equals the proved statement"
    );
    if let Some(byte) = payload(srel, statement, n) {
        let mut claimed = statement.to_vec();
        claimed[byte] ^= 1;
        assert!(
            claim(srel, statement, &claimed, streams),
            "control: no equation reads the trailer payload"
        );
    }
    for &bit in bits {
        assert!(bit < n, "bit {bit} is outside the {n} public row bits");
        let mut claimed = statement.to_vec();
        claimed[bit / 8] ^= 1 << (bit % 8);
        assert!(
            !claim(srel, statement, &claimed, streams),
            "the verifier accepted a claim whose public bit {bit} differs from the witness"
        );
    }
}

/// The first rows of a stream, as a stream of their own.
pub struct Prefix<'a>(pub &'a dyn TableInputStream, pub u64);

impl TableInputStream for Prefix<'_> {
    fn total_rows(&self) -> u64 {
        self.1
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.1 && n as u64 <= self.1 - start);
        self.0.fill_batch(start, n, public, hints);
    }
}

/// The statement of the first `keep[t]` rows of each table: their public
/// bits, then the trailer with those counts.
pub fn prefix_statement(
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    keep: &[u64],
) -> Vec<u8> {
    let full = public_bits(srel, streams);
    assert_eq!(keep.len(), streams.len());
    let mut out = Vec::new();
    let mut written = 0usize;
    let mut offset = 0;
    for ((t, s), &k) in srel.tables.iter().zip(streams).zip(keep) {
        let width = t.public_ties as usize;
        assert!(k >= 1 && k <= s.total_rows());
        let len = width * k as usize;
        if (offset | written | len) % 8 == 0 {
            out.extend_from_slice(&statement[offset / 8..(offset + len) / 8]);
        } else {
            out.resize((written + len).div_ceil(8), 0);
            for j in 0..len {
                let bit = statement[(offset + j) / 8] >> ((offset + j) % 8) & 1;
                out[(written + j) / 8] |= bit << ((written + j) % 8);
            }
        }
        written += len;
        offset += width * s.total_rows() as usize;
    }
    let trailer = &statement[full.div_ceil(8)..];
    out.extend_from_slice(&trailer[..trailer.len() - 8 * keep.len()]);
    for k in keep {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out
}

/// A receipt for the first `keep[t]` rows, presented under the statement of
/// all rows. The witness satisfies every row it has, the public bits of
/// those rows agree with the claim, and the row counts inside the receipt
/// are the true short ones. What must reject is the trailer check,
/// `relation::check_app_statement`: after the public bits of the rows the
/// receipt declares, the claim does not continue with a trailer of those
/// counts. Control: the same receipt path verifies under the short
/// statement.
pub fn assert_dropped_rows_rejected(
    srel: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    keep: &[u64],
) {
    let short = prefix_statement(srel, statement, streams, keep);
    let prefixes: Vec<_> = streams.iter().zip(keep).map(|(&s, &k)| Prefix(s, k)).collect();
    let prefixes: Vec<&dyn TableInputStream> = prefixes.iter().map(|p| p as _).collect();
    assert!(
        claim(srel, &short, &short, &prefixes),
        "control: the kept rows prove their own statement"
    );
    assert!(
        !claim(srel, &short, statement, &prefixes),
        "the verifier accepted {keep:?} rows under the statement of all rows"
    );
}

/// The verifier's linear equation of table `t`, evaluated on explicit rows.
///
/// `spliff_verify::folded::linear_port_table` builds, from the key and the
/// statement, the wire weights and the right-hand side that the folded
/// verifier puts into its linear sumcheck: the two constant wires, the
/// public ties, the one-hot sums and every linear or weighted row of the
/// table, batched by powers of one challenge. This returns whether that
/// equation holds for `rows` (all rows of the table, at most one panel)
/// under challenges drawn from a transcript. No prover takes part, so a
/// row that the honest prover would refuse can be put to the verifier's
/// equation directly. Product rows and links are not part of it.
pub fn linear_port_holds(
    srel: &SrelBundle,
    statement: &[u8],
    counts: &[usize],
    t: usize,
    rows: &[Vec<bool>],
) -> bool {
    use spliff_core::{field::signed60, Transcript, E4};
    use spliff_verify::links::fold::{Layout, TAU};
    let l = Layout::for_folded(srel, counts.to_vec(), statement, false).expect("layout");
    assert!(rows.len() == counts[t] && rows.len() <= l.k, "one panel of table {t}");
    let mut tr = Transcript::new(&spliff_core::transcript::BEGIN_DOMAIN, &srel.vk_digest());
    let alpha: Vec<[i16; TAU]> = (0..l.k)
        .map(|_| std::array::from_fn(|_| (tr.draw_e4(b"test/alpha").0[0] % 255) as i16 - 127))
        .collect();
    let beta: [E4; TAU] = std::array::from_fn(|_| tr.draw_e4(b"test/beta"));
    let gamma = tr.draw_e4(b"test/gamma");
    let offset = srel.tables[..t]
        .iter()
        .zip(counts)
        .map(|(spec, &n)| spec.public_ties as usize * n)
        .sum();
    let (weights, rhs) = spliff_verify::folded::linear_port_table(
        &srel.tables[t],
        &l,
        t,
        offset,
        statement,
        &alpha,
        &[],
        gamma,
        &beta,
    );
    // Row a enters the fold with the mixed coefficient sum_j alpha[a][j] beta[j].
    let mut lhs = E4::ZERO;
    for (row, coefficients) in rows.iter().zip(&alpha) {
        let mut mix = E4::ZERO;
        for (&c, b) in coefficients.iter().zip(&beta) {
            mix = mix.add(b.scale(signed60(i128::from(c))));
        }
        let mut dot = E4::ZERO;
        for (&bit, &weight) in row.iter().zip(&weights) {
            if bit {
                dot = dot.add(weight);
            }
        }
        lhs = lhs.add(mix.mul(dot));
    }
    lhs == rhs
}

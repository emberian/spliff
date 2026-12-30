//! Local REP3 benchmark and standard receipt export.
use super::*;
use spliff_apps::co_spliff::{
    prove_rep3, prove_rep3_gram_fold, share_hints, share_matrix, trace_rep3, Traffic,
};
use spliff_core::{SrelBundle, TableSpec};
use spliff_prover::{stage1::TraceSink, FoldedTableState, ProveError, TableInputStream};
use spliff_verify::links::fold::TAU;

const CASES: [&str; 7] = [
    "spl",
    "shielded",
    "simon128",
    "gram128",
    "gram1024",
    "blake3",
    "sha256",
];
/// Three-party direct receipts carry terminal profile tag 5.
const DIRECT: &str = "direct_v2_tag5";
const HEADER: &str = concat!(
    "case,scope,n,k,tau,trials,wall_ms,owner_fanout_bytes,setup_rounds,setup_bytes_per_party,",
    "gate_rounds,gate_bytes_per_party,bit2a_rounds,bit2a_bytes_per_party,row_rounds,proof_or_fold_rounds,",
    "online_rounds,online_bytes_per_party,online_wan_bytes_per_party,total_party_rounds,total_wan_bytes_per_party,",
    "receipt_bytes,verify_1core_us,model_online_50ms,model_all_50ms,model_with_rows_50ms,model_log2_nk_50ms"
);

#[derive(Default)]
struct Files {
    out: Option<PathBuf>,
    srel: Option<PathBuf>,
    statement: Option<PathBuf>,
}

struct Sample {
    scope: &'static str,
    n: usize,
    k: usize,
    rows: usize,
    traffic: Traffic,
    elapsed: Duration,
    proof: Vec<u8>,
}

fn run_gram(k: usize) -> Result<Sample> {
    let n = 256;
    let mut bits = vec![0; n * k];
    blake3::Hasher::new_derive_key("spliff/rep3/fixture/v1")
        .finalize_xof()
        .fill(&mut bits);
    for b in &mut bits {
        *b &= 1;
    }
    let input = share_matrix(&bits)?;
    let start = Instant::now();
    let mut fold = prove_rep3_gram_fold(n, k, input)?;
    std::hint::black_box(&fold.shares);
    let elapsed = start.elapsed();
    fold.shares.zeroize();
    fold.nonces.zeroize();
    let gram = Zeroizing::new(fold.gram_shares);
    // The fold opens nothing about the Gram matrix. Outside timing this
    // harness adds the three private shares, which no party does, and
    // checks every entry against independent binary popcounts.
    let packed: Vec<[u64; 4]> = bits
        .chunks_exact(n)
        .map(|col| {
            std::array::from_fn(|j| {
                col[j * 64..(j + 1) * 64]
                    .iter()
                    .fold(0u64, |a, &b| (a << 1) | u64::from(b))
            })
        })
        .collect();
    if gram.iter().any(|g| g.len() != k * (k + 1) / 2) {
        return Err("invalid Gram triangle length".into());
    }
    let [g0, g1, g2] = &*gram;
    let mut g = g0
        .iter()
        .zip(g1)
        .zip(g2)
        .map(|((a, b), c)| a.wrapping_add(*b).wrapping_add(*c));
    for (i, a) in packed.iter().enumerate() {
        for b in &packed[i..] {
            let dot: u32 = a.iter().zip(b).map(|(x, y)| (x & y).count_ones()).sum();
            if g.next() != Some(dot) {
                return Err("Gram mismatch".into());
            }
        }
    }
    Ok(Sample {
        scope: "gram_only",
        n,
        k,
        rows: 0,
        traffic: fold.traffic,
        elapsed,
        proof: vec![],
    })
}

// The simulation combines one component from each party in the owner's
// process. The folded prover receives the reconstructed, checked row.
struct OwnerTrace(Zeroizing<Vec<u32>>);

impl FusedTableEngine for OwnerTrace {
    fn name(&self) -> &'static str {
        "rep3-owner"
    }
    fn trace_table(
        &self,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: PrivacyMode,
        sink: &mut TraceSink<'_>,
    ) -> std::result::Result<(), ProveError> {
        sink(1, 1, &self.0)
    }
    fn prove_table_fused(
        &self,
        _: u16,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: &[u8; 32],
        _: PrivacyMode,
    ) -> FoldedTableState {
        unreachable!("standalone PCS does not request replay panels")
    }
}

fn run_relation(w: &Witness, vk: Option<&VerifierKey>, privacy: PrivacyMode) -> Result<Sample> {
    let hints = share_hints(w)?;
    let start = Instant::now();
    if let Some(vk) = vk {
        let t = &w.srel.tables[0];
        let n = t.num_wires as usize;
        if n > spliff_verify::hop::SINGLE {
            let streams = w.streams();
            if streams[0].total_rows() != 1 {
                return Err("owner finalization expects a single trace row".into());
            }
            let (shares, mut traffic) = trace_rep3(t, &w.statement, hints)?;
            let shares = Zeroizing::new(shares);
            let mut packed = Zeroizing::new(vec![0u32; n.div_ceil(256) * 8]);
            traffic.proof.rounds = 1;
            traffic.proof.bytes_per_party = n.div_ceil(8);
            for [component, _] in shares.iter() {
                if component.len() != n.div_ceil(8) {
                    return Err("invalid returned REP3 share length".into());
                }
                let (words, tail) = component.as_chunks::<4>();
                for (dst, &bytes) in packed.iter_mut().zip(words) {
                    *dst ^= u32::from_le_bytes(bytes);
                }
                for (i, &byte) in tail.iter().enumerate() {
                    packed[words.len()] ^= u32::from(byte) << (8 * i);
                }
            }
            drop(shares);
            let row = Zeroizing::new(
                (0..n)
                    .map(|i| packed[i / 32] >> (i % 32) & 1 != 0)
                    .collect::<Vec<_>>(),
            );
            let ties = t.public_ties as usize;
            if !t.check_assignment(&row)
                || ties > n.saturating_sub(2)
                || w.statement.len() < ties.div_ceil(8)
                || (0..ties).any(|i| row[i + 2] != (w.statement[i / 8] >> (i % 8) & 1 != 0))
            {
                return Err("invalid returned REP3 trace".into());
            }
            drop(row);
            let proof = spliff_prover::folded::prove_folded_standalone_with_engine(
                Some(&OwnerTrace(packed)),
                vk,
                &w.statement,
                &streams,
                privacy,
                TerminalProfile::StatisticalLhlZk72,
            )
            .map_err(|e| format!("owner PCS proof failed ({e:?})"))?;
            return Ok(Sample {
                scope: "rep3_trace_owner_pcs",
                n,
                k: 1,
                rows: 0,
                traffic,
                elapsed: start.elapsed(),
                proof,
            });
        }
        let result = prove_rep3(vk, &w.statement, hints)?;
        let elapsed = start.elapsed();
        Ok(Sample {
            scope: DIRECT,
            n: 1 << result.row_rounds,
            k: 1,
            rows: result.row_rounds,
            traffic: result.traffic,
            elapsed,
            proof: result.proof,
        })
    } else {
        let t = &w.srel.tables[0];
        let (mut trace, traffic) = trace_rep3(t, &w.statement, hints)?;
        std::hint::black_box(&trace);
        let elapsed = start.elapsed();
        trace.zeroize();
        Ok(Sample {
            scope: "trace_only",
            n: t.num_wires as usize,
            k: 1,
            rows: 0,
            traffic,
            elapsed,
            proof: vec![],
        })
    }
}

fn measure(name: &str, csv: bool, files: Files, privacy: PrivacyMode) -> Result<()> {
    let witness = match name {
        "spl" => Some(zkml_and_contracts::contract("spl", 1)?),
        "shielded" => Some(zkml_and_contracts::contract("shielded-transfer", 1)?),
        "simon128" => Some(spliff_apps::co_spliff::simon128()?),
        "blake3" | "sha256" => Some(hashes::batch(hashes::Hash::parse(name)?, 1, false)?),
        "gram128" | "gram1024" => None,
        _ => return Err(HELP.into()),
    };
    let vk = witness
        .as_ref()
        .filter(|_| matches!(name, "spl" | "shielded" | "simon128"))
        .map(|w| VerifierKey::from_srel(w.srel.clone()));
    let mut outputs = Outputs::open(files.srel, files.statement, files.out)?;
    let sample = || match &witness {
        Some(w) => run_relation(w, vk.as_ref(), privacy),
        None => run_gram(if name == "gram128" { 128 } else { 1024 }),
    };
    let trials = if csv { 5 } else { 1 };
    if csv {
        sample()?;
    }
    let mut runs = (0..trials).map(|_| sample()).collect::<Result<Vec<_>>>()?;
    runs.sort_unstable_by_key(|s| s.elapsed);
    let s = runs.swap_remove(trials / 2);
    let mut verify_us = String::new();
    let mut proof_bytes = String::new();
    if let (Some(w), Some(_)) = (&witness, vk) {
        let encoded = w.srel.encode();
        let key = VerifierKey::from_srel_with_digest(
            SrelBundle::decode(&encoded).ok_or("relation decode")?,
            blake3::hash(&encoded).into(),
        );
        // The owner's folded receipt is a single-prover receipt. A
        // three-party direct receipt has its own tag and entry point.
        let profile = if s.scope == DIRECT {
            TerminalProfile::CoSpliffZk
        } else {
            TerminalProfile::StatisticalLhlZk72
        };
        let verify = |statement: &[u8]| key.verify_hiding(statement, &s.proof, profile);
        if !verify(&w.statement) || verify(w.statement.get(1..).unwrap_or(&[0]))
            || runs.iter().any(|r| !key.verify_hiding(&w.statement, &r.proof, profile))
        {
            return Err("independent verifier mismatch".into());
        }
        let mut samples = [Duration::ZERO; 21];
        for value in &mut samples {
            let start = Instant::now();
            if !verify(&w.statement) {
                return Err("invalid receipt".into());
            }
            *value = start.elapsed();
        }
        samples.sort_unstable();
        verify_us = format!("{:.3}", samples[10].as_secs_f64() * 1e6);
        proof_bytes = s.proof.len().to_string();
        outputs.prepare(&w.statement, || Ok(encoded))?;
        outputs.publish(&s.proof)?;
    }
    let t = s.traffic;
    let on = t.online();
    let total = t.total();
    let ms = s.elapsed.as_secs_f64() * 1e3;
    let model = |rounds: usize| format!("{:.3}", ms + 50.0 * rounds as f64);
    if csv {
        let (folded, baseline) = match s.scope {
            "gram_only" => (
                model(on.rounds + s.n.ilog2() as usize),
                model((s.n * s.k).ilog2() as usize),
            ),
            DIRECT => (
                model(on.rounds),
                model(on.rounds - s.rows + (s.n * s.k).ilog2() as usize),
            ),
            _ => (String::new(), String::new()),
        };
        let tau = if s.k > 1 {
            TAU.to_string()
        } else {
            String::new()
        };
        println!("{name},{},{},{},{tau},{trials},{ms:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{proof_bytes},{verify_us},{},{},{folded},{baseline}",
            s.scope,s.n,s.k,t.owner_bytes,t.setup.rounds,t.setup.bytes_per_party,t.gates.rounds,t.gates.bytes_per_party,
            t.conversion.rounds,t.conversion.bytes_per_party,s.rows,t.proof.rounds,on.rounds,on.bytes_per_party,
            on.wan_bytes_per_party(),total.rounds,total.wan_bytes_per_party(),model(on.rounds),model(total.rounds+1));
    } else {
        println!("{name} · {} · {ms:.3} ms for three local parties", s.scope);
        println!(
            "  Input owner {} bytes · setup {} rounds, {} bytes per party",
            t.owner_bytes, t.setup.rounds, t.setup.bytes_per_party
        );
        println!("  Online {} rounds · {} bytes per party ({} with two-peer fanout) · {} ms at 50 ms/round",
            on.rounds,on.bytes_per_party,on.wan_bytes_per_party(),model(on.rounds));
        if s.k > 1 {
            println!(
                "  Hidden Gram: folded identity checked on shares at N={} · {} → {TAU} columns · 0 bytes for local folding",
                s.n, s.k
            );
        } else if s.scope == "rep3_trace_owner_pcs" {
            println!("  Owner-generated PCS receipt · stat-lhl-72 · transcript=masked · {proof_bytes} bytes · warm verify {verify_us} µs");
        } else if !s.proof.is_empty() {
            println!("  {} row rounds · co-spliff (tag 5) · transcript=masked · {proof_bytes} bytes · warm verify {verify_us} µs ✓", s.rows);
        }
    }
    Ok(())
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let case = args.next().ok_or(HELP)?;
    let mut files = Files::default();
    let mut csv = false;
    let mut privacy = PrivacyMode::default();
    let mut seen = std::collections::HashSet::new();
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("repeated option {flag}").into());
        }
        let mut path = || option_value(&mut args, &flag).map(PathBuf::from);
        match flag.as_str() {
            "--csv" => csv = true,
            "--privacy" if matches!(case.as_str(), "all" | "shielded" | "simon128") => {
                privacy = parse_privacy(&option_value(&mut args, &flag)?)?;
            }
            "--out" | "--statement" | "--srel"
                if !matches!(case.as_str(), "spl" | "shielded" | "simon128") =>
            {
                return Err("receipt export requires spl, shielded or simon128".into())
            }
            "--out" => files.out = Some(path()?),
            "--srel" => files.srel = Some(path()?),
            "--statement" => files.statement = Some(path()?),
            _ => return Err(format!("unexpected cospliff option {flag}").into()),
        }
    }
    eprintln!("Experimental REP3 simulation in one process · synthetic inputs only · one passive corruption assumed");
    if csv {
        println!("{HEADER}");
    }
    if case == "all" {
        for name in CASES {
            measure(name, csv, Files::default(), privacy)?;
        }
        Ok(())
    } else {
        measure(&case, csv, files, privacy)
    }
}

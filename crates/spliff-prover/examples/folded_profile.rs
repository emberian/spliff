//! Run one fresh proving job, or verify an existing fixture in a separate process.
//! Use --release --features folded-profile and SPLIFF_FOLDED_TIMINGS=1.
//! Set RAYON_NUM_THREADS for proving. Use one for the verify command.
use spliff_apps::{hashes, pq_sigs, rv64im, Result};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_prover::{folded, prove_b4_standalone_with_engine};
use spliff_verify::{b4_folded, folded::FoldedLayout, links::fold::Layout, profile, VerifierKey};
use std::{env, fs, path::Path, time::Instant};

fn times() -> String {
    profile::take()
        .into_iter()
        .map(|(name, t)| format!(" {name}={:.3}", t.as_secs_f64() * 1e3))
        .collect()
}

fn verify(dir: &Path) -> Result<()> {
    assert_eq!(rayon::current_num_threads(), 1);
    let mut proof = fs::read(dir.join("proof.bin"))?;
    let stmt = fs::read(dir.join("statement.bin"))?;
    let vk = VerifierKey::from_srel(
        SrelBundle::decode(&fs::read(dir.join("relation.srel"))?).ok_or("srel")?,
    );
    let tag = SpliffProof::profile_from_bytes(&proof).ok_or("profile")?;
    let mut samples = Vec::new();
    for i in 0..11 {
        let start = Instant::now();
        assert!(vk.verify_hiding(&stmt, &proof, tag));
        let elapsed = start.elapsed();
        let stages = times();
        if i == 0 {
            println!("cold_ms={:.3}", elapsed.as_secs_f64() * 1e3);
        } else if i >= 2 {
            samples.push((elapsed, stages));
        }
    }
    samples.sort_by_key(|s| s.0);
    let (median, stages) = &samples[samples.len() / 2];
    println!("verify_ms={:.3}{stages}", median.as_secs_f64() * 1e3);
    for i in 0..3 {
        let j = (proof.len() - 1) * i / 2;
        proof[j] ^= 1;
        assert!(!vk.verify_hiding(&stmt, &proof, tag));
        proof[j] ^= 1;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if let [op, dir] = args.as_slice() {
        if op == "verify" {
            return verify(Path::new(dir));
        }
    }
    let [job, count, mode, tag, dir] = args.as_slice() else {
        return Err("usage: folded_profile (sha256|keccak|rv64im|ml-dsa-44) COUNT (pm60|b4|wide) (1|2|3|layout) DIR | verify DIR".into());
    };
    let n = count.parse()?;
    let w = match job.as_str() {
        "rv64im" => rv64im::execute("sha256", n)?,
        "ml-dsa-44" => pq_sigs::batch(job, None, Some(n))?,
        _ => hashes::batch(hashes::Hash::parse(job)?, n, false)?,
    };
    let streams = w.streams();
    let rows = streams.iter().map(|s| s.total_rows() as usize).collect();
    println!(
        "job={job} count={n} mode={mode} profile={tag} threads={} tables={} wires={} stmt_bytes={}",
        rayon::current_num_threads(),
        streams.len(),
        w.srel.tables[0].num_wires,
        w.statement.len()
    );
    let (layout, b4) = match mode.as_str() {
        "b4" => {
            let (l, b) =
                b4_folded::layout(&w.srel, n, &w.statement).ok_or("ineligible B4 layout")?;
            (l, Some(b))
        }
        "pm60" | "wide" => (
            Layout::for_folded(&w.srel, rows, &w.statement, mode == "wide")
                .ok_or("ineligible PM60 layout")?,
            None,
        ),
        _ => return Err("mode".into()),
    };
    let fl = FoldedLayout::for_schedule(&w.srel, &layout, b4.as_ref()).ok_or("folded layout")?;
    println!(
        "k={} c={} yg={} z={} w0={} link_pads={} leaf={}",
        fl.k,
        fl.c_total,
        fl.ygz_total,
        fl.z_total,
        fl.w0_total,
        fl.link_pads,
        fl.terminal_rings()
    );
    if tag == "layout" {
        return Ok(());
    }
    let profile = TerminalProfile::from_tag(tag.parse()?).ok_or("profile")?;
    let bytes = w.srel.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).ok_or("srel")?);
    let engine = spliff_cpu::CpuEngine::new();
    let start = Instant::now();
    let proof = match mode.as_str() {
        "b4" => prove_b4_standalone_with_engine(
            &engine,
            &vk,
            &w.statement,
            &streams,
            PrivacyMode::default(),
            profile,
        ),
        "wide" => folded::prove_folded_1024(&vk, &w.statement, &streams, profile),
        _ => folded::prove_folded_standalone(&vk, &w.statement, &streams, profile),
    }
    .map_err(|e| format!("prove {e:?}"))?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let peak = fs::read_to_string("/proc/self/status").ok().and_then(|s| {
        s.lines()
            .find(|s| s.starts_with("VmHWM:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
    });
    println!(
        "prove_ms={ms:.3} bytes={} rss_kib={}{}",
        proof.len(),
        peak.unwrap_or_default(),
        times()
    );
    let p = SpliffProof::from_bytes(&proof).ok_or("proof")?;
    assert_eq!(p.columns, if mode == "b4" { 5 } else { 3 });
    assert_eq!(p.profile, profile);
    assert!(!p.needs_replay());
    fs::create_dir_all(dir)?;
    let dir = Path::new(dir);
    fs::write(dir.join("relation.srel"), bytes)?;
    fs::write(dir.join("statement.bin"), w.statement)?;
    fs::write(dir.join("proof.bin"), proof)?;
    Ok(())
}

//! Time one standalone proof per process, or verify a serialized fixture on one core.
use spliff_apps::hashes::{batch, Hash};
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle, TerminalProfile};
use spliff_cpu::CpuEngine;
use spliff_prover::folded::prove_folded_standalone_with_engine;
use spliff_verify::VerifierKey;
use std::{fs, path::Path, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(
        (args.first().map(String::as_str), args.len()),
        (Some("verify"), 2) | (Some("auto" | "pm60" | "b4"), 4)
    ) {
        eprintln!("Usage: b4_standalone verify DIR | b4_standalone (auto|pm60|b4) DIR HASH ROWS");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    if args[0] == "verify" {
        assert_eq!(rayon::current_num_threads(), 1);
        let read = |f| fs::read(dir.join(f)).unwrap();
        let mut proof = read("proof.bin");
        let stmt = read("statement.bin");
        let vk = VerifierKey::from_srel(SrelBundle::decode(&read("relation.srel")).unwrap());
        assert!(vk.verify(&stmt, &proof));
        for i in 0..25 {
            let at = (proof.len() - 1) * i / 24;
            proof[at] ^= 1 << (i % 8);
            assert!(!vk.verify(&stmt, &proof));
            proof[at] ^= 1 << (i % 8);
        }
        let mut changed = stmt.clone();
        if let Some(first) = changed.first_mut() {
            *first ^= 1;
        } else {
            changed.push(1);
        }
        assert!(!vk.verify(&changed, &proof));
        let mut times = [0.; 9];
        for t in &mut times {
            let start = Instant::now();
            assert!(vk.verify(&stmt, &proof));
            *t = start.elapsed().as_secs_f64() * 1000.;
        }
        times.sort_by(f64::total_cmp);
        println!("{},native,{:.3},25,1", dir.display(), times[4]);
        return;
    }
    let w = batch(
        Hash::parse(&args[2]).unwrap(),
        args[3].parse().unwrap(),
        false,
    )
    .unwrap();
    let engine = CpuEngine::new();
    let bytes = w.srel.encode();
    let vk = VerifierKey::from_srel(SrelBundle::decode(&bytes).unwrap());
    let streams = w.streams();
    let privacy = PrivacyMode::default();
    let profile = TerminalProfile::ZeroAbortZk;
    let start = Instant::now();
    let proof = match args[0].as_str() {
        "auto" => spliff_prover::try_prove_relation_with_profile(
            &engine,
            &w.srel,
            &w.statement,
            &streams,
            privacy,
            profile,
        ),
        "b4" => spliff_prover::prove_b4_standalone_with_engine(
            &engine,
            &vk,
            &w.statement,
            &streams,
            privacy,
            profile,
        ),
        "pm60" => prove_folded_standalone_with_engine(
            Some(&engine),
            &vk,
            &w.statement,
            &streams,
            privacy,
            profile,
        ),
        _ => unreachable!(),
    }
    .unwrap();
    let ms = start.elapsed().as_secs_f64() * 1000.;
    let peak_mib = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmHWM:"))?
                .split_whitespace()
                .nth(1)?
                .parse::<f64>()
                .ok()
        })
        .map_or(f64::NAN, |kib| kib / 1024.);
    let receipt = SpliffProof::from_bytes(&proof).unwrap();
    assert!(!receipt.needs_replay());
    assert!(vk.verify(&w.statement, &proof));
    println!(
        "{},{},{},{},{ms:.3},{:.3},{}",
        args[2],
        args[3],
        args[0],
        receipt.columns,
        peak_mib,
        proof.len()
    );
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("relation.srel"), bytes).unwrap();
    fs::write(dir.join("statement.bin"), w.statement).unwrap();
    fs::write(dir.join("proof.bin"), proof).unwrap();
}

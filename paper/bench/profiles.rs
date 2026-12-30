//! Resident-input verification of an SPL transfer row under each PM60 profile.
use spliff_core::PrivacyMode;
use spliff_prover::{try_prove_relation_with_profile, TerminalProfile::*};
use spliff_verify::VerifierKey;
use std::{env, fs, path::PathBuf, time::Instant};

fn main() {
    let dir = PathBuf::from(env::args_os().nth(1).unwrap());
    let privacy = match env::args().nth(2).as_deref() {
        None | Some("structural") => PrivacyMode::default(),
        Some("constant-time") => PrivacyMode::ZkConstantTime,
        _ => panic!("expected structural or constant-time"),
    };
    let w = spliff_apps::contract("spl", 1).unwrap();
    let key = VerifierKey::from_srel(w.srel.clone());
    let engine = spliff_cpu::CpuEngine::new();
    fs::write(dir.join("relation.srel"), w.srel.encode()).unwrap();
    fs::write(dir.join("statement.bin"), &w.statement).unwrap();
    println!("profile,bytes,native_ms,native_p95_ms");
    for profile in [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72] {
        let proof = try_prove_relation_with_profile(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            privacy,
            profile,
        )
        .unwrap();
        fs::write(dir.join(format!("{profile:?}.bin")), &proof).unwrap();
        assert!(key.verify_hiding(&w.statement, &proof, profile));
        let verify = || assert!(key.verify(&w.statement, &proof));
        for _ in 0..20 {
            verify()
        }
        let mut ms: Vec<_> = (0..200)
            .map(|_| {
                let start = Instant::now();
                verify();
                start.elapsed().as_secs_f64() * 1000.
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        println!(
            "{profile:?},{},{:.6},{:.6}",
            proof.len(),
            (ms[99] + ms[100]) / 2.,
            ms[189]
        );
    }
}

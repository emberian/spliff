//! Generate once and verify identical serialized SPL transfer fixtures on each CPU.
use spliff_core::{PrivacyMode, SpliffProof, SrelBundle};
use spliff_prover::{try_prove_relation_with_profile, TerminalProfile::*};
use spliff_verify::VerifierKey;
use std::{env, fs, path::PathBuf, time::Instant};

fn main() {
    assert_eq!(env::var("RAYON_NUM_THREADS").unwrap(), "1");
    let dir = PathBuf::from(env::args_os().nth(1).unwrap());
    let privacy = match env::args().nth(2).as_deref() {
        None | Some("structural") => PrivacyMode::default(),
        Some("constant-time") => PrivacyMode::ZkConstantTime,
        _ => panic!("expected structural or constant-time"),
    };
    let profiles = [CompactZk, ZeroAbortZk, StatisticalLhlZk, StatisticalLhlZk72];
    if env::args().nth(3).as_deref() != Some("reuse") {
        let w = spliff_apps::contract("spl", 1).unwrap();
        let engine = spliff_cpu::CpuEngine::new();
        fs::write(dir.join("relation.srel"), w.srel.encode()).unwrap();
        fs::write(dir.join("statement.bin"), &w.statement).unwrap();
        for profile in profiles {
            let proof = try_prove_relation_with_profile(
                &engine,
                &w.srel,
                &w.statement,
                &w.streams(),
                privacy,
                profile,
            )
            .unwrap();
            fs::write(dir.join(format!("{profile:?}.bin")), proof).unwrap();
        }
    }
    let key = VerifierKey::from_srel(
        SrelBundle::decode(&fs::read(dir.join("relation.srel")).unwrap()).unwrap(),
    );
    let mut stmt = fs::read(dir.join("statement.bin")).unwrap();
    println!("profile,bytes,native_ms,native_p95_ms,tag,rank,secret_rings,rice,columns,native_rejected,native_cv_pct");
    for profile in profiles {
        let mut proof = fs::read(dir.join(format!("{profile:?}.bin"))).unwrap();
        let parsed = SpliffProof::from_bytes(&proof).unwrap();
        assert_eq!(
            (parsed.profile, parsed.columns, parsed.tables.len()),
            (profile, 1, 1)
        );
        assert!(key.verify_hiding(&stmt, &proof, profile));
        for i in 0..25 {
            let offset = (proof.len() - 1) * i / 24;
            proof[offset] ^= 1 << (i % 8);
            assert!(!key.verify(&stmt, &proof));
            proof[offset] ^= 1 << (i % 8);
        }
        stmt[0] ^= 1;
        assert!(!key.verify(&stmt, &proof));
        stmt[0] ^= 1;
        let verify = || assert!(key.verify(&stmt, &proof));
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
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        let cv = (ms.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 199.).sqrt() / mean;
        println!(
            "{profile:?},{},{:.6},{:.6},{},{},{},{},{},25,{:.4}",
            proof.len(),
            (ms[99] + ms[100]) / 2.,
            ms[189],
            profile as u8,
            profile.rank(),
            profile.secret_rings(),
            profile.rice(parsed.columns),
            parsed.columns,
            cv * 100.
        );
    }
}

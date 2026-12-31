//! Generate public inputs to the independent Lean direct-opening checker.
use spliff_core::{PrivacyMode, SpliffProof, TerminalProfile};
use spliff_verify::{relation, sumcheck, terminal, VerifierKey};
use std::{fs, path::PathBuf};

fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("fixture directory"));
    let w = spliff_apps::contract("spl", 1).unwrap();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let engine = spliff_cpu::CpuEngine::new();
    for tag in 1..=4 {
        let profile = TerminalProfile::from_tag(tag).unwrap();
        let bytes = spliff_prover::try_prove_relation_with_profile(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            profile,
        )
        .unwrap();
        let p = SpliffProof::from_bytes(&bytes).unwrap();
        assert_eq!((p.profile, p.columns), (profile, 1));
        assert!(vk.verify_hiding(&w.statement, &bytes, profile));
        let system = relation::compile(&w.srel, &p.tables, &w.statement).unwrap();
        let (linear, rhs) = sumcheck::linear(&system, &mut terminal::begin(&p), &p).unwrap();
        let key = terminal::expand(&vk.vk_digest, linear[0].len());
        let write =
            |name: &str, data: &[u8]| fs::write(dir.join(format!("{tag}-{name}")), data).unwrap();
        write("receipt", &bytes);
        let words = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        write("key", &words(key.as_flattened()));
        write("rhs", &words(&rhs));
        for (j, row) in linear.iter().enumerate() {
            write(&format!("row{j}"), &words(row.as_flattened()));
        }
        for i in 0..25 {
            let mut changed = bytes.clone();
            changed[(bytes.len() - 1) * i / 24] ^= 1 << (i % 8);
            assert!(!vk.verify(&w.statement, &changed));
            write(&format!("flip{i}"), &changed);
        }
    }
}

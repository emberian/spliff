//! Standalone verifier driver. Accepts only serialized public fixtures.
use spliff_core::{SpliffProof, SrelBundle};
use spliff_verify::VerifierKey;
use std::{fs, path::Path, time::Instant};

fn main() {
    assert_eq!(std::env::var("RAYON_NUM_THREADS").unwrap(), "1");
    for arg in std::env::args().skip(1) {
        let dir = Path::new(&arg);
        let name = dir.file_name().unwrap().to_str().unwrap();
        let read = |f| fs::read(dir.join(f)).unwrap();
        let mut proof = read("proof.bin");
        let mut stmt = read("statement.bin");
        let srel = SrelBundle::decode(&read("relation.srel")).unwrap();
        let vk = VerifierKey::from_srel(srel);
        let parsed = SpliffProof::from_bytes(&proof).unwrap();
        assert!(!parsed.needs_replay());
        assert!(vk.verify_hiding(&stmt, &proof, parsed.profile));
        for i in 0..25 {
            let at = (proof.len() - 1) * i / 24;
            proof[at] ^= 1 << (i % 8);
            assert!(!vk.verify(&stmt, &proof));
            proof[at] ^= 1 << (i % 8);
        }
        stmt[0] ^= 1;
        assert!(!vk.verify(&stmt, &proof));
        stmt[0] ^= 1;
        for _ in 0..20 {
            assert!(vk.verify(&stmt, &proof));
        }
        let mut ns = [0u64; 200];
        for n in &mut ns {
            let start = Instant::now();
            let ok = vk.verify(&stmt, &proof);
            *n = start.elapsed().as_nanos() as u64;
            assert!(ok);
        }
        ns.sort_unstable();
        println!(
            "{name},{:?},{},{},{},{:.4},{:.3},20,200,25,0",
            parsed.profile,
            parsed.tables.len(),
            parsed.columns,
            proof.len(),
            (ns[99] + ns[100]) as f64 / 2000.,
            ns[189] as f64 / 1000.
        );
    }
}

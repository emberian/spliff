//! Generate the single-table BLAKE3 benchmark inputs with the shared CPU prover.
use spliff_apps::{hashes, Result};
use spliff_core::TerminalProfile;
use spliff_prover::try_prove_relation;
use spliff_verify::VerifierKey;
use std::{fs::File, io::Write, path::PathBuf};

fn main() -> Result<()> {
    let (args, privacy) = spliff_ffi::benchmark_args(std::env::args_os().skip(1))?;
    let [dir] = args.as_slice() else {
        return Err("expected OUTPUT_DIRECTORY [--privacy MODE]".into());
    };
    let dir = PathBuf::from(dir);
    let w = hashes::batch(hashes::Hash::Blake3, 16384, false)?;
    let proof = try_prove_relation(
        &spliff_cpu::CpuEngine::new(),
        &w.srel,
        &w.statement,
        &w.streams(),
        privacy,
    )
    .map_err(|e| format!("fixture proving failed: {e:?}"))?;
    let encoded = w.srel.encode();
    let vk = VerifierKey::from_srel_with_digest(w.srel, blake3::hash(&encoded).into());
    if !vk.verify_hiding(&w.statement, &proof, TerminalProfile::default()) {
        return Err("fixture receipt rejected".into());
    }
    File::create_new(dir.join("relation.srel"))?.write_all(&encoded)?;
    File::create_new(dir.join("statement.bin"))?.write_all(&w.statement)?;
    File::create_new(dir.join("proof.bin"))?.write_all(&proof)?;
    Ok(())
}

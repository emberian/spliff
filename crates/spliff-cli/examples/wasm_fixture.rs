//! Generate the single-table BLAKE3 benchmark inputs with the shared CPU prover.
use spliff_apps::{hashes, Result};
use spliff_core::PrivacyMode;
use spliff_prover::prove_relation;
use std::{fs::File, io::Write, path::PathBuf};

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected output directory")?,
    );
    let w = hashes::batch(hashes::Hash::Blake3, 16384, false)?;
    let proof = prove_relation(
        &spliff_cpu::CpuEngine::new(),
        &w.srel,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkConstantTime,
    );
    File::create_new(dir.join("relation.srel"))?.write_all(&w.srel.encode())?;
    File::create_new(dir.join("statement.bin"))?.write_all(&w.statement)?;
    File::create_new(dir.join("proof.bin"))?.write_all(&proof)?;
    Ok(())
}

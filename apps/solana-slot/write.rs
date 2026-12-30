//! Bind the complete public prefix before the private column commitments.
use crate::{execution::Stats, wire};
use std::{fs, path::Path};

pub fn prefix(sigs: u64, current: &[u8], successor: &[u8], stats: &Stats) -> Vec<u8> {
    let mut body = wire::MAGIC.to_vec();
    body.extend_from_slice(current);
    body.extend_from_slice(successor);
    body.extend(sigs.to_le_bytes());
    body.extend_from_slice(&stats.pre_lattice);
    body.extend_from_slice(&stats.post_lattice);
    body
}

pub fn files(dir: &Path, slot: u64, header: &[u8], mut body: Vec<u8>, proof: &[u8]) -> usize {
    assert_eq!(header.len(), wire::HEADER);
    assert!(body.starts_with(wire::MAGIC), "ledger prefix version");
    body.extend_from_slice(proof);
    assert!(wire::valid_size(proof, body.len()));
    fs::create_dir_all(dir).expect("create output directory");
    fs::write(dir.join(format!("{slot}.header")), header).expect("write header");
    fs::write(dir.join(format!("{slot}.spliff")), &body).expect("write ledger proof");
    body.len()
}

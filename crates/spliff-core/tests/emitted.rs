//! Exercise the actual checked-in artifacts, including any new bundles.
use spliff_core::SrelBundle;
use std::{fs, path::Path};

#[test]
fn every_emitted_bundle_is_canonical() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../srel");
    let mut paths = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "srel"))
        .collect::<Vec<_>>();
    paths.sort();
    for name in [
        "sha256",
        "blake3",
        "keccak",
        "simon128",
        "rv64im",
        "osaka_evm",
    ] {
        assert!(
            paths.contains(&dir.join(format!("{name}.srel"))),
            "missing {name}"
        );
    }
    for path in paths {
        let bytes = fs::read(&path).unwrap();
        let bundle = SrelBundle::decode(&bytes).unwrap_or_else(|| panic!("invalid {path:?}"));
        assert!(bundle.encode() == bytes, "noncanonical {path:?}");
        let digest = blake3::hash(&bytes);
        assert_eq!(&bundle.vk_digest(), digest.as_bytes());
        let wires: u64 = bundle.tables.iter().map(|t| u64::from(t.num_wires)).sum();
        println!(
            "{} {} tables {} wires {}",
            bundle.name,
            bundle.tables.len(),
            wires,
            digest
        );
        for table in &bundle.tables {
            let w = table.num_wires;
            assert!((2..=524288).contains(&w) && table.public_ties <= w - 2);
            assert!(table
                .constraints
                .iter()
                .all(|r| r.coefficients().all(|(i, _)| i < w)
                    && r.mul_pair.is_none_or(|(a, b)| a < w && b < w)));
        }
        if bundle.name == "osaka_evm" {
            assert_eq!(bundle.tables.len(), 19);
            assert_eq!(bundle.shout_roms.len(), 1);
            let lut = &bundle.shout_roms[0];
            assert_eq!(lut.name, "opcode_lut");
            assert_eq!(lut.value_cols.len(), 10);
            assert!(lut.value_cols.iter().all(|c| c.len() == 256));
            for t in &bundle.tables {
                assert_eq!(
                    t.public_ties,
                    match t.name.as_str() {
                        "block_anchor" => 768,
                        "opcode_lut" => 50,
                        _ => 0,
                    }
                );
                assert!(!t.constraints.is_empty());
                assert!(
                    t.check_forward_satisfies_matrix(
                        &vec![false; t.public_ties as usize],
                        &vec![false; t.num_hints as usize]
                    ),
                    "inactive {}",
                    t.name
                );
            }
        }
    }
}

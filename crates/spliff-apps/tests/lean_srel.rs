//! Check the v0.3 stream layout against the Lean-emitted bundles.
use spliff_apps::hashes::{batch, compression_batch, Hash};
use std::{fs, path::Path};

#[test]
fn weighted_hashes_match_lean() {
    for hash in [Hash::Sha256, Hash::Blake3] {
        let bytes = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../srel")
                .join(format!("{}.srel", hash.name())),
        )
        .unwrap();
        // Lean emits the compression table with a free chaining value.
        let w = compression_batch(hash, 33, false).unwrap();
        let encoded = w.srel.encode();
        assert!(
            encoded == bytes,
            "{hash:?} differs at byte {:?}, lengths {} and {}",
            encoded.iter().zip(&bytes).position(|(a, b)| a != b),
            encoded.len(),
            bytes.len()
        );
        // The default batch is that table followed by the eight rows that
        // pin the chaining value. Wires, schedule and inputs are unchanged.
        let pinned = batch(hash, 33, false).unwrap();
        let (emitted, pin) = (&w.srel.tables[0], &pinned.srel.tables[0]);
        assert!(pin.forward_schedule == emitted.forward_schedule);
        assert_eq!(pin.num_wires, emitted.num_wires);
        assert!(pin.constraints[..emitted.constraints.len()] == emitted.constraints[..]);
        assert_eq!(pin.constraints.len(), emitted.constraints.len() + 8);
        assert_eq!(pinned.statement, w.statement);
        // Straddle a plane boundary, including a partially occupied final word.
        let t = &w.srel.tables[0];
        let mut public = vec![0; 8 * 33];
        let mut planes = vec![0; 2 * t.num_hints as usize];
        w.streams()[0].fill_batch(0, 33, &mut public, &mut planes);
        for lane in [0, 31, 32] {
            let output: Vec<bool> = (0..256)
                .map(|j| (public[lane * 8 + j / 32] >> (j % 32)) & 1 != 0)
                .collect();
            let hints: Vec<bool> = planes
                .chunks_exact(2)
                .map(|p| (p[lane / 32] >> (lane % 32)) & 1 != 0)
                .collect();
            assert!(
                t.check_forward_satisfies_matrix(&output, &hints),
                "{hash:?} lane {lane}"
            );
        }
    }
}

#[test]
fn simon128_matches_lean() {
    let w = batch(Hash::Simon128, 33, false).unwrap();
    let bytes = include_bytes!("../../../srel/simon128.srel");
    assert_eq!(w.srel.tables[0].num_wires, 8_835);
    assert!(w.srel.encode() == bytes);
}

#[test]
fn rv64im_retirements_match_lean() {
    let w = spliff_apps::rv64im::execute("sha256", 7000).unwrap();
    let bytes = include_bytes!("../../../srel/rv64im.srel");
    let encoded = w.srel.encode();
    assert!(
        encoded == bytes,
        "RV layout differs at byte {:?}",
        encoded.iter().zip(bytes).position(|(x, y)| x != y)
    );
    let (id, cycles, start, end) = &w.srel.hotwire.as_ref().unwrap().regions[0];
    let t = &w.srel.tables[*id as usize];
    let stream = w.streams()[*id as usize];
    assert_eq!(stream.total_rows(), 182);
    let mut retired = 0;
    let mut previous = Vec::with_capacity(end.len());
    let mut planes = vec![0; t.num_hints as usize];
    let mut hints = vec![false; planes.len()];
    for i in 0..stream.total_rows() {
        stream.fill_batch(i, 1, &mut [], &mut planes);
        for (hint, &plane) in hints.iter_mut().zip(&planes) {
            *hint = plane != 0;
        }
        let row = t.checked_row(&[], &hints).unwrap();
        let mut cycle = 0;
        for chunk in cycles.iter().rev() {
            let base = chunk.base_wire as usize;
            let digit = row[base..base + (1 << chunk.log_width)]
                .iter()
                .position(|&x| x)
                .unwrap();
            cycle = (cycle << chunk.log_width) | digit as u64;
        }
        assert_eq!(cycle, i);
        let read = |base: usize, n: usize| {
            row[base..base + n]
                .iter()
                .rev()
                .fold(0u64, |v, b| v * 2 + u64::from(*b))
        };
        assert_eq!(read(18, 8), i);
        assert_eq!(read(26, 13), retired);
        retired += 1 + read(48, 9);
        if i > 0 {
            assert!(start
                .iter()
                .map(|&j| row[j as usize])
                .eq(previous.iter().copied()));
        }
        previous.clear();
        previous.extend(end.iter().map(|&j| row[j as usize]));
    }
    assert_eq!(retired, 7000);
}

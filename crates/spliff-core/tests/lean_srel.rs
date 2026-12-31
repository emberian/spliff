//! Cross-language fixtures emitted by lean/Spliff/Srel.lean.
use spliff_core::{SrelBundle, SREL_MAGIC};
use std::{fs, path::Path};

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

fn bits(bytes: &[u8]) -> Vec<bool> {
    bytes
        .iter()
        .flat_map(|x| (0..8).map(move |j| x >> j & 1 != 0))
        .collect()
}

fn words32(xs: &[u32]) -> Vec<bool> {
    bits(&xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

fn words64(xs: &[u64]) -> Vec<bool> {
    bits(&xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}

fn check(name: &str, hints: &[bool], mut public: Vec<bool>) -> SrelBundle {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../srel")
        .join(format!("{name}.srel"));
    let raw = fs::read(path).unwrap();
    assert!(raw.starts_with(SREL_MAGIC));
    let s = SrelBundle::decode(&raw).expect("invalid Lean SREL");
    assert_eq!(s.name, name);
    assert_eq!(s.tables.len(), 1);
    assert!(s.shout_roms.is_empty() && s.twist_memories.is_empty());
    assert_eq!(s.hotwire.is_some(), name == "keccak");
    assert!(s.encode() == raw, "canonical encoding changed for {name}");
    assert_eq!(SrelBundle::decode(&raw[..raw.len() - 1]), None);
    let t = &s.tables[0];
    assert!((2..=65536).contains(&t.num_wires));
    if let Some((width, sums)) = match name {
        "sha256" => Some((20465, 182)),
        "blake3" => Some((15962, 224)),
        _ => None,
    } {
        assert_eq!(t.num_wires, width);
        assert_eq!(
            t.constraints
                .iter()
                .filter(|r| r.coefficients().any(|(_, k)| k.unsigned_abs() >= (1 << 32)))
                .count(),
            sums
        );
        let mut row = t.checked_row(&public, hints).unwrap();
        let affine = t.constraints.iter().find(|r| r.is_affine_bit()).unwrap();
        let carry = affine.coefficients().find(|(_, k)| *k == -2).unwrap().0;
        let overflow = t
            .constraints
            .iter()
            .flat_map(|r| r.coefficients())
            .find(|(_, k)| *k == -(1 << 32))
            .unwrap()
            .0;
        for i in [carry, overflow] {
            row[i as usize] ^= true;
            assert!(!t.check_assignment(&row), "unbound {name} wire {i}");
            row[i as usize] ^= true;
        }
    }
    assert_eq!(t.num_hints as usize, hints.len());
    assert_eq!(t.public_ties as usize, public.len());
    assert!(!t.constraints.is_empty());
    assert!(t.check_forward_satisfies_matrix(&public, hints), "{name}");
    public[0] ^= true;
    assert!(
        !t.check_forward_satisfies_matrix(&public, hints),
        "unbound output in {name}"
    );
    s
}

#[test]
fn lean_bundles_roundtrip_and_enforce_known_answers() {
    let mut sha = IV.to_vec();
    sha.resize(24, 0);
    sha[8] = 0x61626380;
    sha[23] = 24;
    check(
        "sha256",
        &words32(&sha),
        words32(&[
            0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
            0xf20015ad,
        ]),
    );
    let block: Vec<u8> = (0..64).collect();
    let mut blake = words32(&IV);
    blake.extend(bits(&block));
    check("blake3", &blake, bits(blake3::hash(&block).as_bytes()));
    check(
        "simon128",
        &words64(&[0x6373656420737265, 0x6c6c657661727420]),
        words64(&[0x49681b1e1e54fe3f, 0x65aa832af84e0bbc]),
    );

    // A zero input to round 0 gives lane 0 = 1. Before round 23
    // the public result is zero and the private state continues.
    let mut hints = vec![false; 1634];
    for i in [1600, 1624, 1628, 1632] {
        hints[i] = true;
    }
    let public = vec![false; 1600];
    let s = check("keccak", &hints, public.clone());
    let t = &s.tables[0];
    let links = s.hotwire.unwrap();
    assert_eq!(links.regions.len(), 1);
    let (index, chunks, start, end) = &links.regions[0];
    assert_eq!(*index, 0);
    assert_eq!(*chunks, t.onehot_chunks);
    assert_eq!((start.len(), end.len()), (1605, 1605));
    let mut row = t.checked_row(&public, &hints).unwrap();
    assert!(row[end[0] as usize]);
    row[end[0] as usize] = false;
    assert!(!t.check_assignment(&row));
    // Still one-hot, but the pointer now disagrees with the round selector.
    hints[1624] = false;
    hints[1625] = true;
    assert!(!t.check_forward_satisfies_matrix(&public, &hints));
}

#[test]
fn rv64im_program_memory_and_retirement_clock() {
    let raw = include_bytes!("../../../srel/rv64im.srel");
    let bundle = SrelBundle::decode(raw).unwrap();
    assert_eq!(bundle.name, "rv64im/sha256");
    let names: Vec<_> = bundle.tables.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["retire", "ram", "alu_step", "alu_sparse", "exit"]);
    assert_eq!(bundle.tables.last().unwrap().public_ties, 328 * 8);
    assert!(bundle
        .tables
        .iter()
        .all(|t| t.check_schedule() && !t.constraints.is_empty()));
    let hw = bundle.hotwire.as_ref().unwrap();
    assert_eq!(hw.regions.len(), 1);
    let (id, cycles, pc, next) = &hw.regions[0];
    assert_eq!(*id, 0);
    assert_eq!(cycles.iter().map(|c| c.log_width).sum::<u8>(), 8);
    assert_eq!(pc.len(), next.len());
    use spliff_core::srel::WireLink;
    assert_eq!(
        bundle
            .twist_memories
            .iter()
            .map(|m| m.name.as_str())
            .collect::<Vec<_>>(),
        ["block_step", "retirement_index", "ram", "ram_hi"]
    );
    for (j, mem) in bundle.twist_memories.iter().enumerate() {
        if j == 0 {
            assert_eq!(mem.delta_wires, [(1, 1)]);
        } else if j == 1 {
            assert_eq!(mem.delta_wires[0], (1, 1));
            assert_eq!(mem.delta_wires.len(), 10);
            for i in 0..9 {
                assert_eq!(mem.delta_wires[1 + i], (48 + i as u32, 1i64 << i));
            }
        } else {
            assert_eq!(mem.addr_chunks.len(), 19);
            assert!(mem.addr_chunks.iter().all(|c| c.log_width == 1));
            assert_eq!(mem.delta_wires.len(), 64);
            assert_eq!(mem.delta_wires[63].1, -(1i64 << 31));
        }
        assert!(hw
            .bindings
            .iter()
            .any(|e| matches!(*e,WireLink::Memory(i,_,_) if i as usize==j)));
    }
    let [rom] = &bundle.shout_roms[..] else {
        panic!("expected one indexed image port")
    };
    assert_eq!(rom.name, "image_rodata_0");
    assert_eq!((rom.reader_table, rom.log_entries), (2, 6));
    assert_eq!(rom.value_cols[0].len(), 64);
    assert_eq!(rom.value_cols[0][0], 0x428a2f98);
    assert_eq!(rom.value_cols[0][63], 0xc67178f2);
    assert!(hw
        .bindings
        .iter()
        .any(|e| matches!(*e, WireLink::Rom(0, 0, _, 32))));
    assert_eq!(bundle.tables[0].num_hints, 64);
    // The last visit starts at retirement 6986 and contains 14 slots.
    use spliff_core::srel::Port;
    assert!(hw
        .bindings
        .contains(&WireLink::Pin(Port(0, 181, 26), 13, 6986)));
    assert!(hw
        .bindings
        .contains(&WireLink::Pin(Port(0, 181, 39), 18, 119 + (13 << 9))));
    println!("RV64IM verification key {}", blake3::hash(raw));
    for t in &bundle.tables[..2] {
        let mut hints = vec![false; t.num_hints as usize];
        for c in &t.onehot_chunks {
            hints[(c.base_wire - 2) as usize] = true;
        }
        assert!(t.check_forward_satisfies_matrix(&[], &hints));
        hints[(t.onehot_chunks[0].base_wire - 2) as usize] = false;
        assert!(!t.check_forward_satisfies_matrix(&[], &hints));
    }
}

use spliff_core::{
    srel::{HotwireLinkSpec, Port, WireLink},
    SrelBundle, TableSpec,
};

pub fn fixture() -> (SrelBundle, Vec<u8>) {
    let tables = [("packed", 8193), ("blocked", 32769)].map(|(name, num_wires)| TableSpec {
        name: name.into(),
        num_wires,
        public_ties: num_wires - 2,
        num_hints: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![],
    });
    let s = SrelBundle {
        name: "two-key-geometries".into(),
        tables: tables.into(),
        hotwire: Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: vec![WireLink::Copy(Port(0, 2048, 2), Port(1, 1024, 2), 1)],
        }),
        shout_roms: vec![],
        twist_memories: vec![],
    };
    let mut stmt = vec![0u8; 6_296_192];
    stmt.extend_from_slice(b"SPLIFF-APP\x01");
    stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    stmt.extend_from_slice(s.name.as_bytes());
    for n in [0u64, 2049, 1025] {
        stmt.extend_from_slice(&n.to_le_bytes());
    }
    (s, stmt)
}

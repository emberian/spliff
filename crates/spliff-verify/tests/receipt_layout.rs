//! Exercise the exact SREL and geometry of Spliff.WholeSystemSecurity.ReceiptLayout.
//! The Lean normal form is checked by ReceiptLayout.generated and outer_geometry.
use spliff_core::{
    srel::{HotwireLinkSpec, Port, WireLink},
    SrelBundle, TableSpec,
};
use spliff_verify::{
    folded::FoldedLayout,
    links::fold::{Layout, TAU},
    pcs::layers::{Layer, Shape},
};

#[test]
fn wide_linked_layout_matches_receipt_layout() {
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
    assert_eq!(SrelBundle::decode(&s.encode()).as_ref(), Some(&s));
    let mut stmt = vec![0u8; 6_296_192];
    stmt.extend_from_slice(b"SPLIFF-APP\x01");
    stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    stmt.extend_from_slice(s.name.as_bytes());
    for n in [0u64, 2049, 1025] {
        stmt.extend_from_slice(&n.to_le_bytes());
    }
    let l = Layout::for_folded(&s, vec![2049, 1025], &stmt, true).unwrap();
    let fl = FoldedLayout::with_shapes(&s, &l, None, 0).unwrap();
    assert_eq!((fl.k, fl.log_j, fl.z_digits, TAU), (1024, 19, 2, 18));
    assert_eq!(fl.p_cnt, [3, 2]);
    assert_eq!(fl.p_pad, [4, 2]);
    assert_eq!(fl.w_rings, [129, 513]);
    assert_eq!(fl.w_pad_rings, [256, 1024]);
    assert_eq!(fl.sb_cnt, [1, 2]);
    assert_eq!(fl.c_pack, [2, 1]);
    assert_eq!(fl.v_cnt, [16386, 65538]);
    assert_eq!(
        (fl.c_segs[0].offset, fl.c_segs[1].offset, fl.link_base),
        (262144, 0, 360448)
    );
    assert_eq!(
        (
            fl.y_seg.offset,
            fl.g_seg.offset,
            fl.mask_seg.offset,
            fl.g_stride_rings
        ),
        (65536, 0, 98304, 16384)
    );
    assert_eq!(
        (fl.z_segs[0].offset, fl.z_segs[1].offset, fl.z_total),
        (131072, 0, 167936)
    );
    let levels: Vec<_> = fl
        .w0_c_levels
        .iter()
        .chain(&fl.w0_ygz_levels)
        .chain(&fl.w0_z_levels)
        .map(|(seg, n, _, _)| (seg.offset, *n))
        .collect();
    assert_eq!(
        levels,
        [
            (0, 360712),
            (901120, 12288),
            (916480, 819),
            (786432, 98316),
            (913408, 3072),
            (917504, 435),
            (524288, 167936)
        ]
    );
    assert_eq!(
        (
            fl.w0_c_ulo.offset,
            fl.w0_ygz_ulo.offset,
            fl.w0_z_ulo.len,
            fl.w0_total
        ),
        (917952, 917984, 0, 918008)
    );
    let first = Layer::new(Shape::new(fl.w0_total, true).unwrap()).unwrap();
    assert_eq!((first.r_blk, first.m), (8192, 897));
    // These are the copied input bits in the tensor and statement respectively.
    assert_eq!((fl.j_base(0, 2) + 2, fl.j_base(1, 1) + 2), (131074, 327682));
    assert_eq!(
        (
            (fl.n[0] - 1) * s.tables[0].public_ties as usize,
            fl.n[0] * s.tables[0].public_ties as usize
                + (fl.n[1] - 1) * s.tables[1].public_ties as usize
        ),
        (16775168, 50336767)
    );
    stmt.pop();
    assert!(Layout::for_folded(&s, vec![2049, 1025], &stmt, true).is_none());
}

//! Resident packed hints wider than the replay arena. Keep one extra
//! panel in the proof allocation, reusing it for each upload and BMMA.
use super::*;
use spliff_core::TableSpec;

pub(super) fn needed(wires: u32, k: usize) -> bool {
    wires as usize > MAX_WIDTH || u64::from(wires.div_ceil(256)) * 32 * k as u64 > RING_BYTES as u64
}

pub(super) fn plan(spec: &TableSpec, k: usize) -> Proof<Plan> {
    // Only linear constraints leave V empty. Nonlinear WireLinks are
    // checked by the link protocol against the gathered physical words.
    if dense::packed_stride(spec).is_none()
        || spec
            .constraints
            .iter()
            .any(|c| c.mul_pair.is_some() || c.bilinear().is_some() || c.is_affine_bit())
    {
        return Err(ProveError::Unsupported);
    }
    let rings = spec.num_wires.div_ceil(256);
    Ok(Plan {
        compiled: None,
        work: Work::Resident,
        active_rings: rings,
        checks: 0,
        physical: 1,
        hot_offset: 0,
        hot_count: 0,
        hot_wide: 0,
        data: Vec::new(),
        groups: 0,
        pair_offset: 0,
        pairs: 0,
        vwords: 0,
        words: rings * 8,
        wires: spec.num_wires,
        pack: 1,
        columns: k as u32,
        batch: 1,
    })
}

pub(super) fn trace(
    s: &mut Session,
    plan: &Plan,
    rows: &[u64],
    n: usize,
    buffer: DevicePtr,
) -> Result<()> {
    let wires = plan.wires;
    let pitch = (wires as usize - 2).div_ceil(64);
    let k = plan.columns as usize;
    let wr = (wires as usize).div_ceil(64);
    let np = n.div_ceil(k);
    if rows.len() != n * pitch || plan.data.len() != plan.checks as usize * 3 {
        return Err("invalid wide hint rows".into());
    }
    let scratch = buffer + (np * k * wr * 8) as u64;
    let unpack = s.d.function(c"wide_unpack")?;
    let selectors = s.d.function(c"wide_selectors")?;
    let convert = s.d.function(c"splf_rows")?;
    let gram = s.d.function(c"splf_gram_u64")?;
    s.setup_copy(s.program, &plan.data)?;
    let per_panel = (k * wr) as u32;
    for (p, panel) in rows.chunks(k * pitch).enumerate() {
        let live = (panel.len() / pitch) as u32;
        let dst = buffer + (p * k * wr * 8) as u64;
        s.stage_u64s(dst, [panel])?;
        s.start_interval("trace_pack")?;
        let words = plan.words * plan.columns;
        launch!(s,@unpack,[words.div_ceil(256),1,1],256,dst,scratch,live,wires,plan.words);
        launch!(s,@convert,[per_panel.div_ceil(256),1,1],256,scratch,dst,plan.words,wr as u32,per_panel);
        if plan.checks != 0 {
            let entries = live * plan.checks;
            launch!(s,@selectors,[entries.div_ceil(256),1,1],256,
                dst,s.program,s.invalid,wr as u32,plan.checks,entries);
        }
        s.end_interval()?;
        s.start_interval("splf_gram_u64")?;
        launch!(s,@gram,[plan.columns/32,plan.columns/32,1],128,
            scratch,scratch,s.gram,plan.columns,plan.words,0u32,wires,u32::from(n%k!=0));
        s.end_interval()?;
        s.times.panel_store_bytes += 4 * u64::from(words);
        s.d.sync(s.compute)?;
        s.times.stream_syncs += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::{
        srel::{Port, WireLink},
        BitSliceOp, HotwireLinkSpec, OneHotChunkSpec,
    };
    use spliff_prover::FusedTableEngine;
    use spliff_verify::links::fold::Layout;

    struct Packed(Vec<u64>);
    impl TableInputStream for Packed {
        fn total_rows(&self) -> u64 {
            1024
        }
        fn packed_words(&self) -> Option<&[u64]> {
            Some(&self.0)
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
            panic!("host expansion")
        }
    }

    #[test]
    #[ignore = "requires an Ampere or newer GPU"]
    fn wide_hint_stripes() {
        let gpu = CudaAmpereEngine::try_new().unwrap();
        // Include both previously oversized decoder panels (16 and 64 tokens).
        for width in [422_400usize, 1_000_003, 2_785_856] {
            let hints = width - 2;
            let pitch = hints.div_ceil(64);
            let mut rows = Packed(vec![0; 1024 * pitch]);
            for r in rows.0.chunks_exact_mut(pitch) {
                // Selector covers wires 63..127, crossing a machine word.
                r[0] = 1 << 62;
                r[(hints - 1) / 64] |= u64::MAX << ((hints - 1) % 64);
            }
            let spec = TableSpec {
                name: "wide packed hints".into(),
                num_wires: width as u32,
                num_hints: hints as u32,
                public_ties: 0,
                onehot_chunks: vec![OneHotChunkSpec {
                    base_wire: 63,
                    log_width: 6,
                }],
                constraints: vec![],
                forward_schedule: (0..hints as u32)
                    .map(|hint_idx| BitSliceOp::Hint {
                        dst: hint_idx + 2,
                        hint_idx,
                    })
                    .collect(),
            };
            let bundle = SrelBundle {
                name: "wide".into(),
                tables: vec![spec],
                shout_roms: vec![],
                twist_memories: vec![],
                hotwire: Some(HotwireLinkSpec {
                    regions: vec![],
                    virtual_reads: vec![],
                    bindings: vec![
                        WireLink::Pin(Port(0, 0, 64), 1, 1),
                        WireLink::Pin(Port(0, 1023, 64), 1, 1),
                    ],
                }),
            };
            let statement = crate::tests::app_statement(&bundle.name, Vec::new(), &[1024]);
            let l = Layout::for_folded(&bundle, vec![1024], &statement, true).unwrap();
            let fl = FoldedLayout::for_schedule(&bundle, &l, None).unwrap();
            let mut state = gpu
                .resident_fold(
                    &bundle,
                    &fl,
                    &[&rows],
                    &statement,
                    PrivacyMode::ZkStructuralZeroSkip,
                )
                .unwrap();
            let last = (width - 1) / 64;
            let words = state.link_words(0, &[0, 1, last as u32]).unwrap();
            assert!(words
                .chunks_exact(3)
                .all(|p| p == [2, 1, 1 << ((width - 1) % 64)]));
            let z = state.fold(&vec![[1; TAU]; 1024]).unwrap();
            assert_eq!(z[0].len(), width);
            for (j, row) in z[0].iter().enumerate() {
                let expected = if j == 1 || j == 64 || j == width - 1 {
                    1024
                } else {
                    0
                };
                assert_eq!(*row, [expected; TAU], "wire {j}");
            }
            drop(state);
            rows.0[0] |= 1 << 61;
            assert!(gpu
                .resident_fold(
                    &bundle,
                    &fl,
                    &[&rows],
                    &statement,
                    PrivacyMode::ZkStructuralZeroSkip
                )
                .is_err());
        }
    }
}

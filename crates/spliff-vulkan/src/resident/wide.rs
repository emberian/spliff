//! A PM60 identity-hint table needs the packed rows themselves, not
//! additional gate planes. Stream row batches into their final positions
//! and contract the physical Gram in stripes of the resident trace.
use super::{device, failure, Gpu, Proof, Table, ARENA_WORDS};
use spliff_core::{OneHotChunkSpec, TableSpec};
use spliff_prover::{stage1::packed_hints, ProveError::*, TableInputStream};

pub(super) fn hints<'a>(
    spec: &TableSpec,
    stream: &'a dyn TableInputStream,
    n: usize,
) -> Option<&'a [u64]> {
    // One invocation per 32-bit word. Other cone coordinates still
    // need the scheduled writer, even for an all-hint input.
    if spec.num_wires.div_ceil(256) * 8 > 65535 * 128
        || spec
            .constraints
            .iter()
            .any(|g| g.mul_pair.is_some() || g.bilinear().is_some() || g.is_affine_bit())
    {
        return None;
    }
    packed_hints(spec, stream, n)
}

pub(super) fn trace(
    gpu: &mut Gpu,
    table: &Table,
    k: usize,
    n: usize,
    words: &[u64],
    chunks: &[OneHotChunkSpec],
) -> Proof<()> {
    if chunks.len() >= (ARENA_WORDS / 2) as usize {
        return Err(Unsupported);
    }
    let mut checks = Vec::with_capacity(chunks.len() * 2);
    for c in chunks {
        let len = 1u32.checked_shl(c.log_width.into()).ok_or(Layout)?;
        if len > table.width || c.base_wire > table.width - len {
            return Err(Layout);
        }
        checks.extend([c.base_wire, len]);
    }
    let invalid = checks.len() as u32;
    let pitch = (table.width as usize - 2).div_ceil(64);
    // At most 64 MiB per staging upload. A row never crosses uploads.
    let batch = (8 << 20) / pitch;
    let cols = k as u32;
    for (p, panel) in words.chunks(k * pitch).enumerate() {
        let live = panel.len() / pitch;
        let dst = table.offset + p as u32 * cols * table.pitch;
        for first in (0..k).step_by(batch) {
            let rows = batch.min(k - first);
            let at = first.min(live) * pitch;
            let end = (first + rows).min(live) * pitch;
            let uploaded = gpu.upload_u64(&panel[at..end]);
            gpu.begin(0..uploaded, 0..0).map_err(failure)?;
            gpu.stamp(1);
            let mut args = [0; 19];
            args[0] = 7;
            args[1] = table.width;
            args[4] = live.saturating_sub(first).min(rows) as u32;
            args[9] = dst + first as u32 * table.pitch;
            args[14] = 2 * pitch as u32;
            gpu.dispatch(
                device::TRACE_BITSLICE,
                &args,
                table.pitch.div_ceil(128),
                rows as u32,
            );
            gpu.finish(0..0).map_err(failure)?;
        }
        gpu.upload(0, &checks);
        gpu.begin(0..invalid, invalid..invalid + 1).map_err(failure)?;
        gpu.stamp(1);
        // Reuse the selector validator on complete logical rows, so
        // one-hot chunks may span any number of words or Gram stripes.
        let limit = 65535 * 128 / cols;
        for base in (0..chunks.len() as u32).step_by(limit as usize) {
            let count = limit.min(chunks.len() as u32 - base);
            let mut args = [0; 19];
            args[..5].copy_from_slice(&[8, table.width, cols, 1, live as u32]);
            args[9] = dst;
            args[13] = table.width;
            args[15..18].copy_from_slice(&[invalid, 2 * base, count]);
            gpu.dispatch(device::TRACE_BITSLICE, &args, (cols * count).div_ceil(128), 1);
        }
        // Read W in place and accumulate one triangular u64 per pair.
        // For partial tables every panel also contributes live - W.
        const STRIPE: u32 = 4096;
        for first in (0..table.width.div_ceil(32)).step_by(STRIPE as usize) {
            let width = (table.width - first * 32).min(STRIPE * 32);
            let mut args = [0; 15];
            args[0] = live as u32;
            args[1] = dst + first;
            args[6] = cols;
            args[8] = table.pitch;
            args[9] = width.div_ceil(32);
            args[10] = if n % k == 0 { 0 } else { width };
            args[14] = 2;
            gpu.dispatch(device::GRAM_BIN1, &args, cols / 16, cols / 16);
            gpu.barrier();
        }
        gpu.finish(invalid..invalid + 1).map_err(failure)?;
        if gpu.read(invalid..invalid + 1)[0] != 0 {
            return Err(InvalidRow);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanRdnaEngine;
    use spliff_core::{
        srel::{Port, WireLink},
        BitSliceOp, HotwireLinkSpec, PrivacyMode, SrelBundle, Transcript,
    };
    use spliff_prover::{
        stage1::{FoldedLayout, TensorBin1, BIN1_R},
        FusedTableEngine,
    };
    use spliff_verify::links::fold::Layout as FoldLayout;

    struct Packed {
        n: usize,
        words: Vec<u64>,
    }

    impl TableInputStream for Packed {
        fn total_rows(&self) -> u64 {
            self.n as u64
        }
        fn packed_words(&self) -> Option<&[u64]> {
            Some(&self.words)
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
            panic!("packed hints must not expand on the host");
        }
    }

    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn wide_packed_projection_and_fold() {
        let gpu = VulkanRdnaEngine::try_new().unwrap();
        // The first case adds complements on both panels and needs a
        // carry word. The second exceeds both projection and fold arenas.
        for (width, n) in [(8193usize, 1057usize), (1_714_224, 1024)] {
            let hints = width - 2;
            let pitch = hints.div_ceil(64);
            let mut rows = Packed {
                n,
                words: vec![0; n * pitch],
            };
            for (r, row) in rows.words.chunks_exact_mut(pitch).enumerate() {
                let bit = 62 + r % 3;
                row[bit / 64] = 1 << (bit % 64);
                // Dirty high padding must never reach a packed column.
                row[pitch - 1] |= u64::MAX << ((hints - 1) % 64);
            }
            let s = SrelBundle {
                name: "wide".into(),
                tables: vec![TableSpec {
                    name: "hints".into(),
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
                }],
                shout_roms: vec![],
                twist_memories: vec![],
                hotwire: Some(HotwireLinkSpec {
                    regions: vec![],
                    virtual_reads: vec![],
                    bindings: vec![WireLink::Pin(Port(0, 0, 64), 1, 1)],
                }),
            };
            let mut statement = b"SPLIFF-APP\x01".to_vec();
            statement.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
            statement.extend_from_slice(s.name.as_bytes());
            statement.extend_from_slice(&0u64.to_le_bytes());
            statement.extend_from_slice(&(n as u64).to_le_bytes());
            let l = FoldLayout::for_folded(&s, vec![n], &statement, true).unwrap();
            let fl = FoldedLayout::for_schedule(&s, &l, None).unwrap();
            let mut state = gpu
                .resident_fold(&s, &fl, &[&rows], &statement, PrivacyMode::default())
                .unwrap();
            let last = width - 1;
            let gathered = state.link_words(0, &[0, 1, (last / 64) as u32]).unwrap();
            for (i, got) in gathered.chunks_exact(3).enumerate() {
                let expected = if i < n {
                    [2u64, 1 << (i % 3), 1 << (last % 64)]
                } else {
                    [0; 3]
                };
                assert_eq!(got, expected);
            }
            let mut tr = Transcript::new(&[23; 32], &[42; 32]);
            let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
            let (y, g) = state.project(&j).unwrap();
            let k = fl.k;
            for col in 0..k {
                for other in 0..=col {
                    let common = 2 + usize::from(col % 3 == other % 3);
                    let per_panel = if n % k == 0 { common } else { width - 6 + 2 * common };
                    let panels = (n - col).div_ceil(k);
                    assert_eq!(g[col * (col + 1) / 2 + other], (panels * per_panel) as u64);
                }
                for r in 0..BIN1_R {
                    let mut sum = 0;
                    for row in (col..n).step_by(k) {
                        for bit in [1, 64 + row % 3, last] {
                            let i = fl.j_base(0, row / k) as usize + bit;
                            let a = (r << j.l1) + (i >> (j.l2 + j.l3));
                            let b = (r << j.l2) + ((i >> j.l3) & ((1 << j.l2) - 1));
                            let c = (r << j.l3) + (i & ((1 << j.l3) - 1));
                            sum += i32::from(j.s1[a] * j.s2[b] * j.b3[c]);
                        }
                    }
                    assert_eq!(y[col * BIN1_R + r], sum);
                }
            }
            let z = state.fold(&vec![[1; 18]; k]).unwrap();
            for (panel, values) in z[0].chunks_exact(width).enumerate() {
                let live = k.min(n - panel * k);
                let mut counts = [0i16; 3];
                for i in 0..live {
                    counts[(panel * k + i) % 3] += 1;
                }
                for (bit, v) in values.iter().enumerate() {
                    let expected = match bit {
                        1 => live as i16,
                        64..=66 => counts[bit - 64],
                        _ if bit == last => live as i16,
                        _ => 0,
                    };
                    assert_eq!(*v, [expected; 18]);
                }
            }
            drop(state);
            rows.words[0] |= 1 << 61;
            assert!(matches!(
                gpu.resident_fold(&s, &fl, &[&rows], &statement, PrivacyMode::default()),
                Err(InvalidRow)
            ));
        }
    }
}

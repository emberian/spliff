//! Direct PM60 trace for a checked identity hint schedule with no virtual
//! cone rows. W is shared across the Gram, projections, links and folds.
use super::*;

/// The caller validates the schedule and exact hint count and checks the
/// selectors on the retained rows, including the implicit link selectors.
pub(super) fn trace(
    d: &Job<'_>,
    rows: &[u64],
    width: usize,
    n: usize,
    k: usize,
) -> Proof<(Buffer, Output<u64>)> {
    let wr = width.div_ceil(64);
    let pitch = (width - 2).div_ceil(64);
    let cols = n.next_multiple_of(k);
    // All Metal offsets are u32. The fold emits nine short2s per wire.
    let words = cols.checked_mul(2 * wr).ok_or(ProveError::Unsupported)?;
    if words > u32::MAX as usize || width * (cols / k) > u32::MAX as usize / (FOLD_TAU / 2) {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let w = d.try_buffer(words).ok_or(ProveError::Unsupported)?;
    let pack = |src: &Buffer, first: usize, count: usize| {
        let padded = if first + count == n {
            cols - first
        } else {
            count
        };
        let dims = d.upload(&[
            wr as u32,
            pitch as u32,
            width as u32,
            count as u32,
            first as u32,
        ]);
        let pool = Pool::new();
        let mut cmd = d.commands(&pool);
        // SAFETY: each live row has pitch u64s and writes wr u64s, with
        // zeros through the final padded column. The input is read only.
        unsafe {
            cmd.dispatch(
                Kernel::packed_hint_rows,
                &[&dims, src, &w],
                [wr.div_ceil(128), padded, 1],
            );
        }
        cmd.commit().wait();
    };
    // SAFETY: the aligned borrow ends synchronously inside pack. An
    // unaligned stream uses at most one input stripe at a time.
    if let Some(src) = unsafe { d.shared(rows.as_ptr().cast_mut().cast(), rows.len() * 2) } {
        pack(&src, 0, n);
    } else {
        let stripe = ((8 << 20) / (8 * pitch)).max(1);
        for (j, batch) in rows.chunks(stripe * pitch).enumerate() {
            // SAFETY: u64 has no padding and the command reads the copy.
            let src = unsafe { d.copy_input(batch) }.ok_or(ProveError::Unsupported)?;
            pack(&src, j * stripe, batch.len() / pitch);
        }
    }
    let shape = d.upload(&[k as u32, n as u32, width as u32, (2 * wr) as u32]);
    // SAFETY: each SIMD group owns one tile of the triangular output.
    // The common coordinate bound of trace() keeps each count in u32.
    let gram = unsafe {
        output(d, k * (k + 1) / 2, "packed_gram", |out, pool| {
            let mut cmd = d.commands(pool);
            cmd.dispatch(
                Kernel::packed_hint_gram,
                &[&shape, &w, out],
                [k.div_ceil(4), k.div_ceil(4), 1],
            );
            cmd.commit().wait()
        })
    };
    Ok((w, gram))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalAmxEngine;
    use spliff_core::{
        srel::{Port, WireLink},
        BitSliceOp, HotwireLinkSpec, OneHotChunkSpec, PrivacyMode, TableSpec, Transcript,
    };
    use spliff_prover::FusedTableEngine;
    use spliff_verify::links::fold::Layout;

    struct Packed {
        rows: Vec<u64>,
        n: usize,
    }
    impl TableInputStream for Packed {
        fn total_rows(&self) -> u64 {
            self.n as u64
        }
        fn packed_words(&self) -> Option<&[u64]> {
            Some(&self.rows)
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
            panic!("expanded the packed witness")
        }
    }

    #[test]
    fn packed_pm60_gram_matches_independent_cone() {
        let engine = MetalAmxEngine::try_new().unwrap();
        let d = engine.device.job(PrivacyMode::ZkConstantTime);
        for (width, n, k) in [
            (3usize, 1usize, 1usize),
            (63, 3, 2),
            (64, 16, 8),
            (65, 17, 8),
            (66, 13, 8),
            (131, 26, 8),
        ] {
            let pitch = (width - 2).div_ceil(64);
            // Keep junk in the padding, with a non-page-aligned source.
            let mut src: Vec<_> = (0..=n * pitch)
                .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
                .collect();
            src[0] = u64::MAX;
            let src = &src[1..];
            let (w, g) = trace(&d, src, width, n, k).unwrap();
            // SAFETY: the packing and Gram commands are complete.
            let dst = unsafe { w.read(w.len()) };
            let bit = |row: usize, wire: usize| -> u32 {
                match wire {
                    _ if row >= n || wire >= width => 0,
                    0 => 0,
                    1 => 1,
                    i => ((src[row * pitch + (i - 2) / 64] >> ((i - 2) % 64)) & 1) as u32,
                }
            };
            let stride = width.div_ceil(64) * 2;
            for (r, row) in dst.chunks_exact(stride).enumerate() {
                for i in 0..stride * 32 {
                    assert_eq!((row[i / 32] >> (i % 32)) & 1, bit(r, i));
                }
            }
            for b in 0..k {
                for a in 0..=b {
                    let mut expected = 0u64;
                    for first in (0..n).step_by(k) {
                        for i in 0..width {
                            let x = bit(first + a, i);
                            let y = bit(first + b, i);
                            expected += u64::from(x * y);
                            if n % k != 0 {
                                expected +=
                                    u64::from((bit(first + a, 1) - x) * (bit(first + b, 1) - y));
                            }
                        }
                    }
                    assert_eq!(
                        g.data[b * (b + 1) / 2 + a],
                        expected,
                        "width={width} a={a} b={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_pm60_wide_rows_and_selectors() {
        let engine = MetalAmxEngine::try_new().unwrap();
        // Cross the ordinary panel width and exercise an actual decoder
        // width. The smaller row count keeps the latter a short test.
        for (width, n) in [(524_289usize, 1024usize), (1_714_224, 19)] {
            let hints = width - 2;
            let pitch = hints.div_ceil(64);
            let mut packed = Packed {
                rows: vec![0; n * pitch],
                n,
            };
            for row in packed.rows.chunks_exact_mut(pitch) {
                row[0] = 1 << 62;
                row[pitch - 1] |= u64::MAX << ((hints - 1) % 64);
            }
            let table = TableSpec {
                name: "wide".into(),
                num_wires: width as u32,
                public_ties: 0,
                num_hints: hints as u32,
                onehot_chunks: vec![OneHotChunkSpec {
                    base_wire: 63,
                    log_width: 6,
                }],
                constraints: vec![],
                forward_schedule: (0..hints as u32)
                    .map(|hint_idx| BitSliceOp::Hint {
                        dst: 2 + hint_idx,
                        hint_idx,
                    })
                    .collect(),
            };
            let mut s = SrelBundle {
                name: "packed".into(),
                tables: vec![table],
                shout_roms: vec![],
                twist_memories: vec![],
                hotwire: Some(HotwireLinkSpec {
                    regions: vec![],
                    virtual_reads: vec![],
                    bindings: vec![WireLink::Pin(Port(0, 0, 64), 1, 1)],
                }),
            };
            let mut stmt = vec![];
            bind_public_rows(&mut stmt, &s, &[n]);
            let layout = Layout::for_folded(&s, vec![n], &stmt, n == 1024).unwrap();
            let fl = FoldedLayout::for_schedule(&s, &layout, None).unwrap();
            let mode = PrivacyMode::ZkStructuralZeroSkip;
            let mut state = engine
                .resident_fold(&s, &fl, &[&packed], &stmt, mode)
                .unwrap();
            let last = (width - 1) / 64;
            let words = state.link_words(0, &[0, 1, last as u32]).unwrap();
            for (i, row) in words.chunks_exact(3).enumerate() {
                assert_eq!(
                    row,
                    if i < n {
                        [2, 1, 1 << ((width - 1) % 64)]
                    } else {
                        [0; 3]
                    }
                );
            }
            let j = TensorBin1::new(&mut Transcript::new(&[3; 32], &[4; 32]), fl.log_j).unwrap();
            let (y, g) = state.project(&j).unwrap();
            for b in 0..fl.k {
                let want = if b >= n {
                    0
                } else if n % fl.k != 0 {
                    width as u64
                } else {
                    3
                };
                assert!(g[b * (b + 1) / 2..(b + 1) * (b + 2) / 2]
                    .iter()
                    .all(|&v| v == want));
            }
            for (r, &v) in y[..BIN1_R].iter().enumerate() {
                let entry = |i: usize| {
                    let x = (r << fl.log_j) + i;
                    i32::from(
                        j.s1[x >> (j.l2 + j.l3)]
                            * j.s2[(r << j.l2) + (x >> j.l3) % (1 << j.l2)]
                            * j.b3[(r << j.l3) + x % (1 << j.l3)],
                    )
                };
                assert_eq!(v, entry(1) + entry(64) + entry(width - 1));
            }
            let z = state.fold(&vec![[1; FOLD_TAU]; fl.k]).unwrap();
            assert_eq!(z[0].len(), width);
            for (wire, row) in z[0].iter().enumerate() {
                let value = if wire == 1 || wire == 64 || wire == width - 1 {
                    n as i16
                } else {
                    0
                };
                assert_eq!(*row, [value; FOLD_TAU]);
            }
            drop(state);
            packed.rows[0] |= 1 << 61;
            assert!(matches!(
                engine.resident_fold(&s, &fl, &[&packed], &stmt, mode),
                Err(ProveError::InvalidRow)
            ));
            packed.rows[0] ^= 1 << 61;
            s.tables[0].forward_schedule.swap(0, 1);
            assert!(matches!(
                engine.resident_fold(&s, &fl, &[&packed], &stmt, mode),
                Err(ProveError::Unsupported)
            ));
        }
    }
}

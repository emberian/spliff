//! Fast path for a contiguous hint table. The checked schedule determines
//! eligibility. Names never authorize skipping gates or public inputs.
use super::*;
use spliff_core::{BitSliceOp, TableSpec};
use spliff_prover::DenseRows;

pub(crate) fn packed_stride(spec: &TableSpec) -> Option<usize> {
    (spec.public_ties == 0
        && spec.num_hints != 0
        && spec.num_hints.checked_add(2) == Some(spec.num_wires)
        && spec.forward_schedule.len() == spec.num_hints as usize
        && spec.forward_schedule.iter().enumerate().all(|(i, op)| {
            matches!(*op, BitSliceOp::Hint { dst, hint_idx } if hint_idx == i as u32 && dst == 2 + hint_idx)
        }))
    .then_some(spec.num_hints.div_ceil(64) as usize)
}

/// Device addresses for row-major u64 keys, signed bytes and i32 results.
/// The dimensions and result encoding follow the checked table shape.
#[derive(Clone, Copy)]
pub struct DenseDeviceRows {
    pub keys: u64,
    pub x: u64,
    pub y: u64,
}

#[derive(Clone, Copy)]
enum Data<'a> {
    Host(DenseRows<'a>),
    Device(DenseDeviceRows),
}

#[derive(Clone, Copy)]
pub(super) struct Batch<'a> {
    data: Data<'a>,
    nx: usize,
    ny: usize,
}

pub(super) fn shape(t: &TableSpec) -> Option<(usize, usize)> {
    let dims = match t.num_wires {
        22784 => (2048, 256),
        23296 => (2048, 256), // ranked, two anchors + 255 margins
        45312 => (2560, 1024),
        57600 => (0, 2048),
        94464 => (2560, 3072),
        _ => return None,
    };
    (t.public_ties == 0
        && t.num_hints == t.num_wires - 192
        && t.constraints.is_empty()
        && t.onehot_chunks.is_empty()
        && t.forward_schedule.len() == t.num_hints as usize
        && t.forward_schedule.iter().enumerate().all(|(i, op)| {
            matches!(*op, BitSliceOp::Hint { dst, hint_idx } if hint_idx == i as u32 && dst == 192 + hint_idx)
        }))
        .then_some(dims)
}

impl<'a> Batch<'a> {
    pub(super) fn host(spec: &TableSpec, n: usize, r: DenseRows<'a>) -> Option<Self> {
        let (nx, ny) = shape(spec)?;
        (r.keys.len() == n && r.x.len() == n.checked_mul(nx)? && r.y.len() == n.checked_mul(ny)?)
            .then_some(Self {
                data: Data::Host(r),
                nx,
                ny,
            })
    }

    pub(super) fn batch(self, plan: &Plan) -> usize {
        match self.data {
            Data::Device(_) => plan.batch,
            Data::Host(_) => plan
                .batch
                .min(INPUT_WORDS / ((2 + self.nx / 4 + self.ny) * plan.columns as usize)),
        }
    }

    pub(super) fn enqueue(
        self,
        gpu: &mut Session,
        plan: &Plan,
        start: usize,
        n: usize,
        count: usize,
    ) -> Result<()> {
        let k = plan.columns as usize;
        let id = (start / (k * self.batch(plan))) & 1;
        let q = &mut gpu.queues[id];
        q.reclaim(&gpu.d, &mut gpu.times)?;
        let ptr = match self.data {
            Data::Device(d) => DenseDeviceRows {
                keys: d.keys + (start * 8) as u64,
                x: d.x + (start * self.nx) as u64,
                y: d.y + (start * self.ny * 4) as u64,
            },
            Data::Host(r) => {
                // Align the byte and result arrays even on an odd tail.
                let xoff = 2 * n.next_multiple_of(2);
                let yoff = xoff + n * self.nx / 4;
                let words = yoff + n * self.ny;
                assert!(words <= INPUT_WORDS);
                let end = start + n;
                // SAFETY: shape and the live range bound each slice. Reclaim
                // settled the previous consumer of this queue's pinned page.
                unsafe {
                    q.host
                        .cast::<u64>()
                        .copy_from_nonoverlapping(r.keys[start..end].as_ptr(), n);
                    if n % 2 != 0 {
                        q.host.add(2 * n).write_bytes(0, 2);
                    }
                    q.host.add(xoff).cast::<i8>().copy_from_nonoverlapping(
                        r.x[start * self.nx..end * self.nx].as_ptr(),
                        n * self.nx,
                    );
                    q.host.add(yoff).cast::<i32>().copy_from_nonoverlapping(
                        r.y[start * self.ny..end * self.ny].as_ptr(),
                        n * self.ny,
                    );
                    gpu.d.upload(q.transfer, q.input, q.host, words)?;
                }
                gpu.times.upload_bytes += (4 * words) as u64;
                gpu.d.record(q.ready, q.transfer)?;
                gpu.d.wait(gpu.compute, q.ready)?;
                DenseDeviceRows {
                    keys: q.input,
                    x: q.input + (4 * xoff) as u64,
                    y: q.input + (4 * yoff) as u64,
                }
            }
        };
        let [begin, end] = q.trace;
        let kernel = gpu.d.function(c"dense_columns")?;
        let ranked = plan.words == 23296 / 32;
        let yg = if ranked {
            0
        } else if self.nx == 0 {
            self.ny / 8
        } else {
            self.ny / 4
        };
        let groups = (yg + self.nx / 16 + 1) as u32;
        let columns = (count * k) as u32;
        gpu.d.record(begin, gpu.compute)?;
        launch!(gpu,@kernel,[groups.div_ceil(8),columns/32,1],256,
            ptr.keys,ptr.x,ptr.y,gpu.ring,gpu.invalid,n as u32,
            (self.nx/4) as u32,yg as u32,plan.words);
        if ranked {
            let margins = gpu.d.function(c"dense_margins")?;
            launch!(gpu,@margins,[columns,1,1],256,ptr.keys,ptr.y,gpu.ring,gpu.invalid,n as u32,plan.words);
        }
        gpu.d.record(end, gpu.compute)?;
        gpu.queues[id].pending = Some(0);
        gpu.times.panel_store_bytes += 4 * u64::from(columns) * u64::from(plan.words);
        Ok(())
    }
}

impl CudaAmpereEngine {
    /// Trace a dense table directly from GPU memory. The returned resident
    /// state owns the packed rows and exposes the normal B4, Y, G and Z API.
    ///
    /// # Safety
    /// All three addresses must denote initialized, 16-byte aligned device
    /// buffers in device zero's primary context, with lengths n, n*inputs
    /// and n*outputs in elements. Synchronize the producer before calling.
    /// Keep the inputs alive and immutable until this returns. On a driver
    /// failure synchronize the context before reusing the buffers.
    pub unsafe fn dense_b4_fold<'a>(
        &'a self,
        tables: &'a SrelBundle,
        fl: &'a FoldedLayout,
        ptr: DenseDeviceRows,
        privacy: PrivacyMode,
    ) -> Proof<Box<dyn ResidentFold + 'a>> {
        let plans = resident_plans(
            tables,
            fl,
            &fl.n.iter().map(|&n| n as u64).collect::<Vec<_>>(),
            &[],
            true,
        )?;
        Ok(unsafe { self.device_state(tables, fl, ptr, privacy, &plans)? })
    }

    unsafe fn device_state<'a>(
        &'a self,
        tables: &'a SrelBundle,
        fl: &'a FoldedLayout,
        ptr: DenseDeviceRows,
        privacy: PrivacyMode,
        plans: &[Plan],
    ) -> Proof<Box<State<'a>>> {
        let (nx, ny) = shape(&tables.tables[0]).ok_or(ProveError::Unsupported)?;
        if plans[0].checks != 0
            || [ptr.keys, ptr.x, ptr.y]
                .iter()
                .any(|&p| p == 0 || p % 16 != 0)
        {
            return Err(ProveError::Layout);
        }
        let batch = Batch {
            data: Data::Device(ptr),
            nx,
            ny,
        };
        trace_inputs(
            self,
            tables,
            fl,
            &[Input::Dense(batch)],
            &[],
            privacy,
            plans,
        )
    }
}

impl Session {
    pub(super) fn chain_local(&self, ptr: DevicePtr, words: u32, chain: bool) -> Result<()> {
        let children = self.hash_children(ptr, words)?;
        let kernel = self.d.function(c"dense_root")?;
        launch!(self,@kernel,[1,1,1],1,children,self.subtrees,u32::from(chain));
        Ok(())
    }

    pub(super) fn read_local(&mut self, dst: &mut [u8; 32]) -> Result<()> {
        for (chunk, word) in dst.chunks_exact_mut(4).zip(self.read(self.subtrees, 8)?) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}

#[cfg(feature = "spliff-apps")]
impl CudaAmpereEngine {
    /// Local Stage 1 only. The buffer requirements match dense_b4_fold.
    pub(crate) unsafe fn check_device_table(
        &self,
        tables: &SrelBundle,
        fl: &FoldedLayout,
        ptr: DenseDeviceRows,
        plans: &[Plan],
        tr: &mut spliff_core::Transcript,
    ) -> Result<()> {
        let privacy = PrivacyMode::ZkConstantTime;
        let mut state = unsafe { self.device_state(tables, fl, ptr, privacy, plans) }
            .map_err(|e| format!("dense device trace: {e:?}"))?;
        let mut digest = [0; 32];
        let src = state.buffers[0];
        stack(&mut state.gpu, fl, src, privacy, Some(&mut digest), 0)?;
        tr.absorb_bytes(b"dense/B4", &digest);
        let j = TensorBin1::new(tr, fl.log_j).ok_or("dense projection dimensions")?;
        state.yg(&j, Some(&mut digest))?;
        tr.absorb_bytes(b"dense/YG", &digest);
        state.z(&spliff_verify::links::fold::alpha(tr, fl.k), true)?;
        // IntegerMoe owns the isolated session until the complete rollout
        // is wiped. The proof-local W allocation is still retired here.
        state.rollout_owns_scratch = true;
        Ok(())
    }
}

#[cfg(all(test, feature = "spliff-apps"))]
mod tests {
    use super::*;
    use spliff_apps::co_inference::dense::Panels;
    use spliff_core::Transcript;
    use spliff_prover::FusedTableEngine;
    use spliff_verify::links::fold::alpha;

    struct Planes<'a>(&'a Panels<'a>);
    impl TableInputStream for Planes<'_> {
        fn total_rows(&self) -> u64 {
            self.0.total_rows()
        }
        fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
            self.0.fill_batch(start, n, public, hints);
        }
    }

    #[test]
    fn dense_plan() {
        for (nx, ny, n) in [
            (2048, 256, 4096),
            (2560, 3072, 36864),
            (2560, 1024, 36864),
            (0, 2048, 4096),
        ] {
            let panel = Panels::new(&[1], &vec![0; nx], &vec![0; ny])
                .unwrap()
                .spec();
            let mut tables = SrelBundle {
                name: panel.name.clone(),
                tables: vec![panel],
                hotwire: None,
                shout_roms: vec![],
                twist_memories: vec![],
            };
            assert_eq!(shape(&tables.tables[0]), Some((nx, ny)));
            let (l, s) = spliff_verify::b4_folded::layout(&tables, n, &[]).unwrap();
            let fl = FoldedLayout::for_schedule(&tables, &l, Some(&s)).unwrap();
            assert_eq!((fl.k, fl.p_cnt[0]), (1024, n / 1024));
            let plans = resident_plans(&tables, &fl, &[n as u64], &[], true).unwrap();
            assert!(plans[0].batch >= 2);
            tables.tables[0].forward_schedule.swap(0, 1);
            assert_eq!(shape(&tables.tables[0]), None);
        }
    }

    #[test]
    #[ignore = "requires an Ampere or newer GPU"]
    fn dense_columns_match_planes() {
        let engine = CudaAmpereEngine::try_new().unwrap();
        for (nx, ny, n) in [
            (2048, 256, 65),
            (2560, 3072, 2049),
            (2560, 1024, 2049),
            (0, 2048, 129),
            (2048, 256, 131),
        ] {
            let mut keys: Vec<_> = (0..n)
                .map(|i| (i as u64).wrapping_mul(0xfedcba9876543211))
                .collect();
            let x: Vec<_> = (0..n * nx).map(|i| (i * 33 + i / nx) as i8).collect();
            let y: Vec<_> = (0..n * ny)
                .map(|i| {
                    if nx == 0 {
                        [-(1 << 27), (1 << 27) - 1, -1, 0, 1][i % 5]
                    } else {
                        [-8388608, 8388607, -1, 0, 1, 0x1368ac, -3187][i % 7]
                    }
                })
                .collect();
            let rows = if n == 131 {
                let b = spliff_apps::co_inference::dense::Buckets::route(&y).unwrap();
                keys = b
                    .winners()
                    .iter()
                    .copied()
                    .map(u64::from_le_bytes)
                    .collect();
                Panels::ranked(&keys, &x, &y).unwrap()
            } else {
                Panels::new(&keys, &x, &y).unwrap()
            };
            let s = SrelBundle {
                name: "test".into(),
                tables: vec![rows.spec()],
                hotwire: None,
                shout_roms: vec![],
                twist_memories: vec![],
            };
            let (l, shape) = spliff_verify::b4_folded::layout(&s, n, &[]).unwrap();
            let fl = FoldedLayout::for_schedule(&s, &l, Some(&shape)).unwrap();
            let mut tr = Transcript::new(&[8; 32], &[9; 32]);
            let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
            let a = alpha(&mut tr, fl.k);
            let trace = |input: &dyn TableInputStream, mode| {
                let mut state = engine
                    .resident_b4_fold(&s, &fl, &[input], &[], mode)
                    .unwrap();
                (
                    state.b4_images().unwrap(),
                    state.project(&j).unwrap(),
                    state.fold(&a).unwrap(),
                )
            };
            let direct = trace(&rows, PrivacyMode::ZkConstantTime);
            let reference = trace(&Planes(&rows), PrivacyMode::ZkStructuralZeroSkip);
            assert!(direct.0 == reference.0, "B4 image mismatch");
            assert!(direct.1 == reference.1, "projection or Gram mismatch");
            assert!(direct.2 == reference.2, "Z mismatch");
        }
    }
}

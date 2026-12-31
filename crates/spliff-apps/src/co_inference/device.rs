//! Optional resident checks for an entire live epoch. All images stay
//! local. The receipt still opens the same masked PM60 basis.
use super::*;
use spliff_core::{b4::IMAGE, BitSliceOp, PrivacyMode, SrelBundle, TableSpec};
use spliff_prover::{
    stage1::{FoldRow, FoldedLayout, BIN1_R},
    FusedTableEngine, TableInputStream,
};

struct Planes<'a>(&'a [[u64; EPOCH_SIZE / 64]]);

impl TableInputStream for Planes<'_> {
    fn total_rows(&self) -> u64 {
        EPOCH_SIZE as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(
            public.is_empty() && start <= EPOCH_SIZE as u64 && n <= EPOCH_SIZE - start as usize
        );
        let pitch = n.div_ceil(32);
        assert_eq!(hints.len(), pitch * self.0.len());
        if n == 0 {
            return;
        }
        for (plane, words) in self.0.iter().zip(hints.chunks_exact_mut(pitch)) {
            for (i, w) in words.iter_mut().enumerate() {
                let bit = start as usize + 32 * i;
                let mut x = plane[bit / 64] >> (bit % 64);
                if bit % 64 > 32 && bit / 64 + 1 < plane.len() {
                    x |= plane[bit / 64 + 1] << (64 - bit % 64);
                }
                *w = x as u32;
            }
            words[pitch - 1] &= u32::MAX >> ((32 - n % 32) % 32);
        }
    }
}

pub(super) fn sign(j: &TensorBin1, r: usize, w: usize) -> i32 {
    let a = j.s1[(r << j.l1) + (w >> (j.l2 + j.l3))];
    let b = j.s2[(r << j.l2) + ((w >> j.l3) & ((1 << j.l2) - 1))];
    let c = j.b3[(r << j.l3) + (w & ((1 << j.l3) - 1))];
    i32::from(a * b * c)
}

impl CoInferenceSession {
    /// Use a resident B4 backend for full epochs. Short pauses keep the
    /// factored CPU path, so they never need to manufacture extra tokens.
    pub fn with_stage1_engine(mut self, engine: Box<dyn FusedTableEngine>) -> Result<Self> {
        if !engine.accelerated_b4() {
            return Err("expected a resident B4 engine".into());
        }
        self.engine = Some(engine);
        Ok(self)
    }

    pub(super) fn resident_epoch(
        &self,
        engine: &dyn FusedTableEngine,
        j: &TensorBin1,
        alpha: &[FoldRow],
        z: &[[i32; TAU]],
        gram: &mut [[i64; VOCAB]; VOCAB],
        y: &mut [[i32; BIN1_R]],
    ) -> Result<usize> {
        let bits = self.planes.len();
        let width = (bits + 2).next_multiple_of(256);
        let prefix = width - bits;
        let t = TableSpec {
            name: "co-inference/epoch".into(),
            num_wires: width as u32,
            public_ties: 0,
            num_hints: bits as u32,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: (0..bits as u32)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: prefix as u32 + hint_idx,
                    hint_idx,
                })
                .collect(),
        };
        let s = SrelBundle {
            name: t.name.clone(),
            tables: vec![t],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        };
        let (l, shape) =
            spliff_verify::b4_folded::layout(&s, EPOCH_SIZE, &[]).ok_or("epoch geometry")?;
        let layout = FoldedLayout::for_schedule(&s, &l, Some(&shape)).ok_or("B4 epoch layout")?;
        if layout.log_j != j.l1 + j.l2 + j.l3 {
            return Err("epoch tensor extent".into());
        }
        let input = Planes(&self.planes);
        let err = |e| format!("{} epoch: {e:?}", engine.name());
        let mut state = engine
            .resident_b4_fold(&s, &layout, &[&input], &[], PrivacyMode::ZkConstantTime)
            .map_err(err)?;
        let images = Zeroizing::new(state.b4_images().map_err(err)?);
        let (projected, triangle) = state.project(j).map_err(err)?;
        let (projected, triangle) = (Zeroizing::new(projected), Zeroizing::new(triangle));
        let fold = Zeroizing::new(state.fold(alpha).map_err(err)?);
        if images.len() != EPOCH_SIZE * IMAGE
            || projected.len() != EPOCH_SIZE * BIN1_R
            || triangle.len() != EPOCH_SIZE * (EPOCH_SIZE + 1) / 2
            || fold.len() != 1
            || fold[0].len() != width
            || fold[0][prefix..]
                .iter()
                .zip(z)
                .any(|(a, b)| a.map(i32::from) != *b)
        {
            return Err("resident epoch fold mismatch".into());
        }
        // Collapse duplicate selectors back to the basis. The constant
        // wire at index one contributes one to every Gram entry and
        // J[:,1] to every projected column. Remove it before comparing Z.
        let mut first = [None; VOCAB];
        for (t, &id) in self.ids.iter().enumerate() {
            let i = (id & 7) as usize;
            let p = *first[i].get_or_insert(t);
            if t != p
                && (images[t * IMAGE..][..IMAGE] != images[p * IMAGE..][..IMAGE]
                    || projected[t * BIN1_R..][..BIN1_R] != projected[p * BIN1_R..][..BIN1_R])
            {
                return Err("inconsistent repeated stage column".into());
            }
        }
        for (i, &p) in first.iter().enumerate() {
            let Some(p) = p else { continue };
            for (r, v) in y[i].iter_mut().enumerate() {
                *v = projected[p * BIN1_R + r] - sign(j, r, 1);
            }
            for (k, &q) in first.iter().enumerate() {
                if let Some(q) = q {
                    let hi = p.max(q);
                    let g = triangle[hi * (hi + 1) / 2 + p.min(q)];
                    if !(1..=width as u64).contains(&g) {
                        return Err("invalid resident Gram entry".into());
                    }
                    gram[i][k] = g as i64 - 1;
                }
            }
        }
        Ok(prefix)
    }
}

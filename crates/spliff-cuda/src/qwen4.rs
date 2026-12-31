//! Full-precision Qwen4 projections. Linear has its own stream because
//! the verifier's challenge is drawn while the packed witness is live.
use super::*;
use crate::CudaAmpereEngine;
#[cfg(feature = "spliff-apps")]
use spliff_apps::qwen4_full::{fixed, Causal, Mixing};
use spliff_core::E4;
use std::{collections::HashMap, mem::size_of_val};

const DIM: usize = 8192;
const MAX_ROWS: usize = 8192;
const SPLIT: usize = 256;
const VOCAB: usize = 248320;
const CACHE_BYTES: usize = 12 << 30;
type Key = (String, usize, usize, usize);

#[cfg(feature = "spliff-apps")]
impl spliff_apps::qwen4_full::FullBackend for &CudaAmpereEngine {
    fn causal(&mut self, rows: Causal<'_, i32>) -> spliff_apps::Result<Option<Vec<i32>>> {
        Ok(Some(self.with_linear(|gpu| gpu.causal(rows))?))
    }

    fn matvec(
        &mut self,
        name: &str,
        first: usize,
        weights: &[i16],
        input: &[i32],
        raw: &mut [i64],
    ) -> spliff_apps::Result<()> {
        self.with_linear(|gpu| gpu.matvec(name, first, Some(weights), input, raw))?;
        Ok(())
    }

    fn cached_matvec(
        &mut self,
        name: &str,
        first: usize,
        input: &[i32],
        raw: &mut [i64],
    ) -> spliff_apps::Result<bool> {
        Ok(self.with_linear(|gpu| gpu.matvec(name, first, None, input, raw))?)
    }

    fn argmax(&mut self, logits: &[i32]) -> spliff_apps::Result<u32> {
        Ok(self.with_linear(|gpu| gpu.argmax(logits))?)
    }
}

pub(crate) struct Linear {
    gpu: Session,
    matrix: DevicePtr,
    input: DevicePtr,
    output: DevicePtr,
    partial: DevicePtr,
    cache: HashMap<Key, DevicePtr>,
    cached_bytes: usize,
}

impl CudaAmpereEngine {
    pub(crate) fn with_linear<T>(&self, f: impl FnOnce(&mut Linear) -> Result<T>) -> Result<T> {
        let mut state = self
            .linear
            .lock()
            .map_err(|_| "CUDA linear session poisoned")?;
        if state.is_none() {
            *state = Some(Linear::new()?);
        }
        let linear = state.as_mut().unwrap();
        let _ctx = linear.gpu.d.bind()?;
        f(linear)
    }
}

impl Linear {
    fn new() -> Result<Self> {
        let mut gpu = Session::new()?;
        let _ctx = gpu.d.bind()?;
        gpu.touch(spliff_core::PrivacyMode::ZkConstantTime);
        Ok(Self {
            matrix: gpu.d.alloc(DIM * MAX_ROWS * 2)?,
            input: gpu.d.alloc((MAX_ROWS * 32).max(VOCAB * 8))?,
            output: gpu.d.alloc((DIM * 32).max(VOCAB * 8))?,
            partial: gpu.d.alloc(DIM * 32 * MAX_ROWS.div_ceil(SPLIT))?,
            cache: HashMap::new(),
            cached_bytes: 0,
            gpu,
        })
    }

    fn upload(gpu: &mut Session, dst: DevicePtr, w: &[i16]) -> Result<()> {
        if w.len().is_multiple_of(2) {
            gpu.stage_digits(dst, w)
        } else {
            let mut padded = w.to_vec();
            padded.push(0);
            gpu.stage_digits(dst, &padded)
        }
    }

    fn matvec(
        &mut self,
        name: &str,
        first: usize,
        weights: Option<&[i16]>,
        input: &[i32],
        raw: &mut [i64],
    ) -> Result<bool> {
        let (nx, ny) = (input.len(), raw.len());
        if !(1..=DIM).contains(&nx)
            || !(1..=MAX_ROWS).contains(&ny)
            || weights.is_some_and(|w| w.len() != nx * ny)
        {
            return Err("invalid CUDA matvec dimensions".into());
        }
        let key = (name.to_owned(), first, nx, ny);
        let s = &mut self.gpu;
        let dst = if let Some(w) = weights {
            let bytes = size_of_val(w).next_multiple_of(4);
            // Keep room for the proof and the rest of the generation. Once
            // the cache fills, stream new experts through the staging buffer.
            let ptr = if let Some(&p) = self.cache.get(&key) {
                p
            } else if self.cached_bytes + bytes <= CACHE_BYTES {
                let p = s.d.alloc(bytes)?;
                self.cached_bytes += bytes;
                self.cache.insert(key, p);
                p
            } else {
                self.matrix
            };
            s.begin()?;
            Self::upload(s, ptr, w)?;
            ptr
        } else if let Some(&ptr) = self.cache.get(&key) {
            s.begin()?;
            ptr
        } else {
            return Ok(false);
        };
        // SAFETY: i32 and u32 have identical alignment and size, with no padding.
        let x = unsafe { std::slice::from_raw_parts(input.as_ptr().cast::<u32>(), nx) };
        s.stage_copy(self.input, x)?;
        let kernel = s.d.function(c"q4_matvec")?;
        launch!(s,@kernel,[ny.div_ceil(8) as u32,1,1],256,dst,self.input,self.output,nx as u32,ny as u32);
        for (v, pair) in raw
            .iter_mut()
            .zip(s.read(self.output, 2 * ny)?.chunks_exact(2))
        {
            *v = (i64::from(pair[1]) << 32) | i64::from(pair[0]);
        }
        s.complete();
        Ok(true)
    }

    #[cfg(feature = "spliff-apps")]
    fn causal(&mut self, rows: Causal<'_, i32>) -> Result<Vec<i32>> {
        let (n, delta, nx, stride) = match rows.mixing {
            Mixing::Delta(factors) if factors.len() == rows.keys.len() => {
                (factors.len(), 1u32, 2048, 6176)
            }
            Mixing::Attention(ids) if !ids.is_empty() => (ids.len(), 0u32, 4096, 1024),
            _ => return Err("invalid causal mixing rows".into()),
        };
        if rows.query.len() != nx
            || rows.values.len() != rows.keys.len()
            || n > (DIM * MAX_ROWS / 2 - nx) / stride
            || n > DIM
        {
            return Err("causal history exceeds device staging capacity".into());
        }
        if n == 0 {
            return Ok(vec![0; 4096]);
        }
        let mut data = Vec::<u32>::with_capacity(nx + stride * n);
        data.extend(rows.query.iter().map(|&x| x as u32));
        for i in 0..n {
            let (j, kw, vw, extra) = match rows.mixing {
                Mixing::Delta(factors) => (i, 2048, 4096, factors[i].as_slice()),
                Mixing::Attention(ids) => (ids[i], 512, 512, &[][..]),
            };
            if j >= rows.keys.len()
                || rows.keys[j].len() != kw
                || rows.values[j].len() != vw
                || kw + vw + extra.len() != stride
            {
                return Err("invalid causal KV row".into());
            }
            data.extend(
                rows.keys[j]
                    .iter()
                    .chain(&rows.values[j])
                    .chain(extra)
                    .map(|&x| x as u32),
            );
        }
        let s = &mut self.gpu;
        let n = n as u32;
        let heads = if delta != 0 { 32u32 } else { 16u32 };
        let scores = s.d.function(c"q4_scores")?;
        let context = s.d.function(c"q4_context")?;
        s.begin()?;
        if delta == 0 {
            let lut: [u32; 1025] =
                std::array::from_fn(|i| fixed::sample(fixed::Lut::Exp, i) as u32);
            data.extend(lut);
        }
        s.stage_copy(self.matrix, &data)?;
        launch!(s,@scores,[n.div_ceil(8),heads,1],256,self.matrix,self.partial,n,delta);
        if delta == 0 {
            let softmax = s.d.function(c"q4_softmax")?;
            let lut = self.matrix + 4 * (data.len() - 1025) as u64;
            launch!(s,@softmax,[heads,1,1],256,self.partial,n,lut);
        }
        launch!(s,@context,[heads,1,1],4096/heads,self.matrix,self.partial,self.output,n,delta);
        let result = s
            .read(self.output, 4096)?
            .iter()
            .map(|&x| x as i32)
            .collect();
        s.complete();
        Ok(result)
    }

    fn argmax(&mut self, scores: &[i32]) -> Result<u32> {
        let n = scores.len();
        if !(1..=VOCAB).contains(&n) {
            return Err("invalid logit dimensions".into());
        }
        let s = &mut self.gpu;
        let kernel = s.d.function(c"q4_argmax")?;
        s.begin()?;
        s.d.clear(s.compute, self.output, 8)?;
        // SAFETY: i32 and u32 have identical size and alignment.
        s.stage_copy(self.input, unsafe {
            std::slice::from_raw_parts(scores.as_ptr().cast::<u32>(), n)
        })?;
        launch!(s,@kernel,[n.div_ceil(256) as u32,1,1],256,self.input,self.output,n as u32);
        let index = !s.read(self.output, 1)?[0];
        s.complete();
        Ok(index)
    }

    pub(crate) fn dominance(
        &mut self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        score: i32,
    ) -> Result<Vec<i64>> {
        let n = raw.len();
        if !(2..=VOCAB).contains(&n) || winner >= n || shifts.len() != n {
            return Err("invalid dominance dimensions".into());
        }
        let s = &mut self.gpu;
        let kernel = s.d.function(c"q4_margins")?;
        s.begin()?;
        s.d.clear(s.compute, s.invalid, 4)?;
        // SAFETY: signed integer slices have the same layout as unsigned.
        let words = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u64>(), n) };
        s.stage_u64s(self.input, [words])?;
        let mut padded = vec![0i8; n.next_multiple_of(4)];
        for (d, &v) in padded.iter_mut().zip(shifts) {
            *d = v as i8;
        }
        s.stage_bytes(self.partial, &padded)?;
        launch!(s,@kernel,[n.div_ceil(256) as u32,1,1],256,
            self.input,self.partial,self.output,s.invalid,winner as u32,score,n as u32);
        let [flag, margins] = s.read_many([(s.invalid, 1), (self.output, 2 * (n - 1))])?;
        let result = if flag == [0] {
            Ok(margins
                .chunks_exact(2)
                .map(|p| (i64::from(p[1]) << 32) | i64::from(p[0]))
                .collect())
        } else {
            Err("invalid argmax winner or shift".into())
        };
        s.complete();
        result
    }

    pub(crate) fn project(&mut self, weights: &[i16], r: &[E4]) -> Result<Vec<E4>> {
        if r.is_empty()
            || !weights.len().is_multiple_of(r.len())
            || !(1..=DIM).contains(&(weights.len() / r.len()))
        {
            return Err("invalid CUDA weight projection dimensions".into());
        }
        self.project_rows(self.matrix, weights.len() / r.len(), Some(weights), r)
    }

    pub(crate) fn project_cached(
        &mut self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[E4],
    ) -> Result<Option<Vec<E4>>> {
        let Some(&ptr) = self.cache.get(&(name.to_owned(), first, cols, r.len())) else {
            return Ok(None);
        };
        // matvec only caches one bounded, fully uploaded panel per key.
        self.project_rows(ptr, cols, None, r).map(Some)
    }

    fn project_rows(
        &mut self,
        ptr: DevicePtr,
        nx: usize,
        weights: Option<&[i16]>,
        r: &[E4],
    ) -> Result<Vec<E4>> {
        let s = &mut self.gpu;
        let project = s.d.function(c"q4_rw")?;
        let merge = s.d.function(c"q4_merge")?;
        s.begin()?;
        s.d.clear(s.compute, self.output, nx * 32)?;
        for (i, chunk) in r.chunks(MAX_ROWS).enumerate() {
            let ny = chunk.len();
            if let Some(weights) = weights {
                Self::upload(s, ptr, &weights[i * MAX_ROWS * nx..][..ny * nx])?;
            }
            // SAFETY: E4 is repr(C), four u64s with no padding.
            let limbs = unsafe { std::slice::from_raw_parts(chunk.as_ptr().cast::<u64>(), ny * 4) };
            s.stage_u64s(self.input, [limbs])?;
            let splits = ny.div_ceil(SPLIT) as u32;
            launch!(s,@project,[nx.div_ceil(64) as u32,splits,1],128,
                ptr,self.input,self.partial,nx as u32,ny as u32,SPLIT as u32);
            launch!(s,@merge,[(nx*4).div_ceil(256) as u32,1,1],256,
                self.partial,self.output,nx as u32,splits);
            if (i + 1) * MAX_ROWS < r.len() {
                s.d.sync(s.compute)?;
            }
        }
        let result = s
            .read(self.output, nx * 8)?
            .chunks_exact(8)
            .map(|w| {
                E4(std::array::from_fn(|j| {
                    u64::from(w[2 * j]) | (u64::from(w[2 * j + 1]) << 32)
                }))
            })
            .collect();
        s.complete();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::{field::signed60, P60};
    use spliff_prover::FusedTableEngine;

    #[test]
    #[ignore = "requires an Ampere or newer GPU"]
    fn integer_projection_parity() {
        let engine = CudaAmpereEngine::try_new().unwrap();
        for (nx, ny) in [
            (1, 1),
            (67, 257),
            (2048, 260),
            (8192, 256),
            (256, 8192),
            (2048, 12288),
            (2048, 248320),
        ] {
            let w: Vec<_> = (0..nx * ny)
                .map(|i| [i16::MIN, i16::MAX, -1, 0, 259, -256, ((i * 173) as i16)][i % 7])
                .collect();
            let r: Vec<_> = (0..ny)
                .map(|i| {
                    E4([
                        P60 - 1,
                        0,
                        ((i as u64) * 0x123456789ab) % P60,
                        0xaffaceddeadbeef,
                    ])
                })
                .collect();
            let v = engine.project_i16(&w, &r).unwrap();
            for j in [0, 1, 7, 8, 15, 16, 63, 64, nx - 1]
                .into_iter()
                .filter(|&j| j < nx)
            {
                let expected = E4(std::array::from_fn(|l| {
                    signed60(
                        (0..ny)
                            .map(|i| i128::from(w[i * nx + j]) * i128::from(r[i].0[l]))
                            .sum(),
                    )
                }));
                assert_eq!(v[j], expected, "{nx}x{ny} at {j}");
            }
            let x: Vec<_> = (0..nx)
                .map(|i| [i32::MIN, i32::MAX, 0, -1, i as i32][i % 5])
                .collect();
            for (i, chunk) in w.chunks(MAX_ROWS * nx).enumerate() {
                let mut y = vec![0; chunk.len() / nx];
                let first = i * MAX_ROWS;
                engine
                    .with_linear(|s| s.matvec("test", first, Some(chunk), &x, &mut y))
                    .unwrap();
                let coins = &r[first..first + y.len()];
                assert_eq!(
                    engine.project_cached_i16("test", first, nx, coins).unwrap(),
                    engine.project_i16(chunk, coins).unwrap()
                );
                assert!(matches!(
                    engine.project_cached_i16("absent", first, nx, coins),
                    Err(spliff_prover::ProveError::Unsupported)
                ));
                let reference: Vec<_> = chunk
                    .chunks_exact(nx)
                    .map(|row| {
                        row.iter()
                            .zip(&x)
                            .map(|(&a, &b)| i64::from(a) * i64::from(b))
                            .sum::<i64>()
                    })
                    .collect();
                assert_eq!(y, reference);
                y.fill(0);
                assert!(engine
                    .with_linear(|s| s.matvec("test", first, None, &x, &mut y))
                    .unwrap());
                assert_eq!(y, reference);
            }
        }
    }
}

#[cfg(test)]
mod packed_tests {
    use super::*;
    use spliff_core::{
        srel::{Port, WireLink},
        BitSliceOp, HotwireLinkSpec, OneHotChunkSpec, PrivacyMode, SrelBundle, TableSpec,
    };
    use spliff_prover::{stage1::FoldedLayout, FusedTableEngine, TableInputStream};
    use spliff_verify::links::fold::Layout;

    struct Rows(Vec<u64>);
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            self.0.len() as u64
        }
        fn packed_words(&self) -> Option<&[u64]> {
            Some(&self.0)
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
            panic!("unexpected CPU fill_batch")
        }
    }

    #[test]
    #[ignore = "requires an Ampere or newer GPU"]
    fn vocabulary_packed_rows() {
        let engine = CudaAmpereEngine::try_new().unwrap();
        let mut scores = vec![i32::MIN; VOCAB];
        let winner = 123456;
        scores[winner] = i32::MAX;
        scores[winner + 1] = i32::MAX;
        assert_eq!(
            engine.with_linear(|s| s.argmax(&scores)).unwrap(),
            winner as u32
        );
        let raw: Vec<_> = scores.iter().copied().map(i64::from).collect();
        let shifts = vec![0; VOCAB];
        assert!(engine
            .dominance_raw(&raw, &shifts, winner + 1, i32::MAX)
            .is_err());
        let margins = engine
            .dominance_raw(&raw, &shifts, winner, i32::MAX)
            .unwrap();
        assert_eq!(margins.len(), VOCAB - 1);
        assert_eq!(margins[0], i64::from(u32::MAX) - 1);
        assert_eq!(margins[winner], 0);
        assert_eq!(margins[VOCAB - 2], i64::from(u32::MAX));
        assert_eq!(
            engine
                .dominance_raw(&[-7, -4, -3], &[1, 1, 1], 1, -2)
                .unwrap(),
            [2, 0]
        );
        let mut rows = Rows(
            margins
                .iter()
                .enumerate()
                .map(|(i, &m)| m as u64 | (1u64 << (32 + i % 16)))
                .collect(),
        );
        let spec = TableSpec {
            name: "packed".into(),
            num_wires: 50,
            num_hints: 48,
            public_ties: 0,
            constraints: vec![],
            onehot_chunks: vec![OneHotChunkSpec {
                base_wire: 34,
                log_width: 4,
            }],
            forward_schedule: (0..48)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: 2 + hint_idx,
                    hint_idx,
                })
                .collect(),
        };
        // Fixed pins declare the table extent. Pin the selected bit at both ends.
        let last = (VOCAB - 2) as u32;
        let bundle = SrelBundle {
            name: "packed".into(),
            tables: vec![spec],
            hotwire: Some(HotwireLinkSpec {
                regions: vec![],
                virtual_reads: vec![],
                bindings: vec![
                    WireLink::Pin(Port(0, 0, 34), 1, 1),
                    WireLink::Pin(Port(0, last, 34 + last % 16), 1, 1),
                ],
            }),
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let statement = crate::tests::app_statement(&bundle.name, Vec::new(), &[(VOCAB - 1) as u64]);
        let l = Layout::for_folded(&bundle, vec![VOCAB - 1], &statement, true).unwrap();
        let fl = FoldedLayout::for_schedule(&bundle, &l, None).unwrap();
        assert_eq!((fl.k, fl.p_cnt[0]), (1024, 243));
        let start = std::time::Instant::now();
        let mut state = engine
            .resident_fold(
                &bundle,
                &fl,
                &[&rows],
                &statement,
                PrivacyMode::ZkStructuralZeroSkip,
            )
            .unwrap();
        eprintln!(
            "packed trace and Gram {:.3} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        let words = state.link_words(0, &[0]).unwrap();
        for (&w, &m) in words.iter().zip(&rows.0) {
            assert_eq!(w, (m << 2) | 2);
        }
        assert!(words[VOCAB - 1..].iter().all(|&w| w == 0));
        drop(state);
        rows.0[VOCAB - 2] |= 3 << 32;
        assert!(engine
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

#[cfg(all(test, feature = "spliff-apps"))]
#[test]
#[ignore = "requires an Ampere or newer GPU"]
fn causal_parity() {
    use spliff_apps::qwen4_full::FullBackend;
    let engine = CudaAmpereEngine::try_new().unwrap();
    let mut backend = &engine;
    for delta in [false, true] {
        let (heads, d, qlen, klen, vlen) = if delta {
            (32, 128, 2048, 2048, 4096)
        } else {
            (16, 256, 4096, 512, 512)
        };
        for n in [1, 17, 257] {
            let make = |len, seed: usize| -> Vec<i32> {
                (0..len)
                    .map(|i| {
                        let x = (i + 131 * seed) as u32;
                        let z = x.wrapping_mul(2654435761).rotate_left(7) as i32;
                        if seed % 17 == 0 {
                            z
                        } else {
                            z >> 15
                        }
                    })
                    .collect()
            };
            let query = make(qlen, 1);
            let keys: Vec<_> = (0..n).map(|i| make(klen, i + 2)).collect();
            let values: Vec<_> = (0..n).map(|i| make(vlen, i + 100)).collect();
            let decays: Vec<_> = (0..n).map(|i| make(heads, i + 3)).collect();
            let ids: Vec<_> = (0..n).filter(|i| i % 3 != 1).collect();
            let result = backend
                .causal(Causal {
                    query: &query,
                    keys: &keys,
                    values: &values,
                    mixing: if delta {
                        Mixing::Delta(&decays)
                    } else {
                        Mixing::Attention(&ids)
                    },
                })
                .unwrap()
                .unwrap();
            let mut expected = vec![];
            for h in 0..heads {
                let q = if delta { h % 16 } else { h };
                let k = if delta { q } else { h / 8 };
                let v = if delta { h } else { k };
                let rows: Vec<_> = if delta { (0..n).collect() } else { ids.clone() };
                let mut coeff: Vec<_> = rows
                    .iter()
                    .map(|&j| {
                        let s = fixed::dot(&query[q * d..][..d], &keys[j][k * d..][..d]);
                        if delta {
                            fixed::mul(s, decays[j][h])
                        } else {
                            fixed::round_div(s as i128, 16)
                        }
                    })
                    .collect();
                if !delta {
                    coeff = fixed::softmax(&coeff);
                }
                for i in 0..d {
                    let col: Vec<_> = rows.iter().map(|&j| values[j][v * d + i]).collect();
                    expected.push(fixed::dot(&coeff, &col));
                }
            }
            for (j, (&got, &want)) in result.iter().zip(&expected).enumerate() {
                assert_eq!(got, want, "delta={delta}, n={n}, coordinate {j}");
            }
            assert_eq!(result.len(), 4096);
        }
    }
}

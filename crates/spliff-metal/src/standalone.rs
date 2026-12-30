//! Standalone B4 uses one logical row per column, up to 1024 columns,
//! and a single global Gram. Keep W in shared storage across challenges.
use crate::{
    plan,
    runtime::{Buffer, Device, Kernel, Pool},
};
use spliff_core::{b4, Ring60, SrelBundle, B4_RANK};
use spliff_cpu::{
    b4::Plan,
    cone::{Cone, XOR},
    panel::inputs,
};
use spliff_prover::{
    stage1::{FoldRow, FoldedLayout, ResidentFold, TensorBin1, BIN1_R},
    ProveError, TableInputStream,
};

type Proof<T> = Result<T, ProveError>;
const STANDALONE: u32 = u32::MAX;

// SAFETY: T is a packed array of integers without padding, all bit
// patterns valid. The closure waits for all writes before returning.
// Large page-aligned Vec allocations are shared directly. For a small or
// unaligned allocation the runtime provides its own shared buffer.
unsafe fn output<T: Copy + Default>(d: &Device, len: usize, write: impl FnOnce(&Buffer)) -> Vec<T> {
    let bytes = std::mem::size_of::<T>();
    assert!(bytes.is_multiple_of(4));
    let n = len.next_multiple_of(16384 / (1usize << bytes.trailing_zeros().min(14)));
    let mut data = vec![T::default(); n];
    let ptr = data.as_mut_ptr().cast::<u32>();
    if let Some(buf) = d.shared(ptr, n * bytes / 4) {
        write(&buf);
    } else {
        let words = len * bytes / 4;
        let buf = d.buffer(words);
        write(&buf);
        ptr.cast::<u8>()
            .copy_from_nonoverlapping(buf.read(words).as_ptr().cast(), words * 4);
    }
    data.truncate(len);
    data
}

fn geometry(fl: &FoldedLayout) -> Proof<(usize, usize, usize)> {
    let ([wr], [pack], [panels]) = (
        fl.w_rings.as_slice(),
        fl.c_pack.as_slice(),
        fl.p_cnt.as_slice(),
    ) else {
        return Err(ProveError::Unsupported);
    };
    let (wr, pack, panels) = (*wr, *pack, *panels);
    if !(1..=512).contains(&wr)
        || !(1..=64).contains(&panels)
        || pack != panels.next_power_of_two().min(32)
        || !fl.k.is_power_of_two()
        || fl.k > 1024
    {
        return Err(ProveError::Layout);
    }
    Ok((wr, pack, panels))
}

pub(super) fn packed(d: &Device, fl: &FoldedLayout, words: &[u64]) -> Proof<Vec<u32>> {
    let (wr, _, np) = geometry(fl)?;
    if words.len() != np * fl.k * wr {
        return Err(ProveError::Layout);
    }
    let _pool = Pool::new();
    // SAFETY: the slice is u32-aligned, fully initialized and only read
    // by Metal. No command or borrowed buffer leaves this call.
    let raw = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u32>(), words.len() * 2) };
    let w =
        unsafe { d.shared(raw.as_ptr().cast_mut(), raw.len()) }.unwrap_or_else(|| d.upload(raw));
    images(d, fl, &w)
}

fn images(d: &Device, fl: &FoldedLayout, w: &Buffer) -> Proof<Vec<u32>> {
    let (wr, pack, np) = geometry(fl)?;
    let blocks = wr.div_ceil(4) * pack;
    let cols = np.div_ceil(pack) * fl.k;
    let splits = blocks.div_ceil(32).min(8);
    let _pool = Pool::new();
    let shape = d.upload(&[
        wr.div_ceil(4) as u32 * 8,
        0,
        0,
        np as u32,
        pack as u32,
        2 * wr as u32,
        cols as u32,
        0,
        0,
        blocks as u32,
        splits as u32,
        STANDALONE,
        0,
        fl.k as u32,
    ]);
    let active = d.upload(&(0..blocks as u32).collect::<Vec<_>>());
    let tw = d.upload(&b4::simd_twiddles(b4::ROOTS));
    let key = d.upload(&plan::key(&Plan::new(&b4::key(blocks)).key));
    let partial = d.buffer(splits * cols * b4::IMAGE);
    let empty = d.buffer(0);
    // SAFETY: all column, key and partial bounds follow from geometry.
    // No hot selectors or masks are referenced for the dense B4 stack.
    Ok(unsafe {
        output(d, cols * b4::IMAGE, |cm| {
            let pool = Pool::new();
            let mut cmd = d.commands(&pool);
            cmd.dispatch(
                Kernel::b4_ntt_commit_1pass,
                &[&shape, w, &active, &tw, &key, &partial, &empty],
                [cols.div_ceil(16), 2, splits],
                512,
            );
            cmd.dispatch(
                Kernel::b4_reduce,
                &[&shape, &partial, cm],
                [cols * B4_RANK, 1, 1],
                256,
            );
            cmd.commit().wait();
        })
    })
}

struct State<'a> {
    d: &'a Device,
    fl: &'a FoldedLayout,
    w: Buffer,
    gram: Vec<u64>,
    width: usize,
}

pub(super) fn trace<'a>(
    d: &'a Device,
    s: &SrelBundle,
    fl: &'a FoldedLayout,
    streams: &[&dyn TableInputStream],
    statement: &[u8],
) -> Proof<Box<dyn ResidentFold + 'a>> {
    let ([t], [stream]) = (s.tables.as_slice(), streams) else {
        return Err(ProveError::Unsupported);
    };
    if !t.onehot_chunks.is_empty()
        || s.has_link_protocol()
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
    {
        return Err(ProveError::Unsupported);
    }
    let (wr, _, np) = geometry(fl)?;
    let k = fl.k;
    let n = stream.total_rows() as usize;
    let width = t.num_wires as usize;
    let ties = t.public_ties as usize;
    if !(2..=32768).contains(&width)
        || width.div_ceil(64) != wr
        || n == 0
        || n.div_ceil(k) != np
        || fl.n != [n]
        || fl.has_partial != [n % k != 0]
        || fl.w_bits_max != (64 * wr.next_power_of_two()).ilog2() as usize
        || fl.log_j != fl.w_bits_max + np.next_power_of_two().ilog2() as usize
        || !t.check_schedule()
        || statement.len() < (ties * n).div_ceil(8)
    {
        return Err(ProveError::Layout);
    }
    let mut cone = Cone::new(t).map_err(|_| ProveError::Unsupported)?;
    if n % k != 0 {
        // A common permutation of the physical, active-minus-physical
        // and virtual coordinates preserves every Gram dot product.
        cone.rows.extend((0..t.num_wires).map(|i| [XOR | 1, i]));
    }
    let vc = cone.rows.len();
    let cols = k * np;
    let stride = 2 * wr;
    let vs = vc.div_ceil(128) * 4;
    if vc * np > u32::MAX as usize
        || vs * cols > 1 << 27
        || (ties + t.num_hints as usize) * n.div_ceil(32) > 1 << 27
    {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let kind = plan::compiled(t);
    let prog = if kind == 0 {
        plan::windows(t)
    } else {
        Vec::new()
    };
    let data = inputs(t, *stream, 0, n);
    // check_schedule forbids overwriting public wires.
    for row in 0..n {
        for j in 0..ties {
            let pos = row * ties + j;
            if (data[j * n.div_ceil(32) + row / 32] >> (row % 32)) & 1
                != u32::from(statement[pos / 8] >> (pos % 8)) & 1
            {
                return Err(ProveError::InvalidRow);
            }
        }
    }
    let packed = d.upload(&data);
    let program = d.upload(&prog);
    let desc = d.upload(&cone.encode());
    let w = d.buffer(cols * stride);
    let v = d.buffer(cols * vs);
    let planes = d.buffer(if kind == 0 { n.div_ceil(32) * width } else { 0 });
    let bad = d.upload(&[0]);
    let mut dims = [
        width as u32,
        t.public_ties,
        prog.len() as u32,
        n as u32,
        1,
        stride as u32,
        cols as u32,
        vc as u32,
        vs as u32,
        0,
        0,
        kind,
        0,
        k as u32,
    ];
    let shape = d.upload(&dims);
    dims[11] = STANDALONE;
    let pack = d.upload(&dims);
    dims[6] = k as u32;
    dims[8] = (vs * np) as u32;
    let global = d.upload(&dims);
    // SAFETY: the trace emits exactly cols padded rows, the transposed
    // cone has k columns of np*vs words. Counts fit u32 by the vc bound.
    let gram = unsafe {
        output(d, k * (k + 1) / 2, |gram| {
            let pool = Pool::new();
            let mut cmd = d.commands(&pool);
            if kind == 0 {
                cmd.dispatch(
                    Kernel::bitslice_trace_32,
                    &[&shape, &program, &packed, &planes],
                    [n.div_ceil(32), 1, 1],
                    32,
                );
                cmd.dispatch(
                    Kernel::pack_columns,
                    &[&shape, &planes, &w],
                    [stride, cols, 1],
                    32,
                );
            } else {
                cmd.dispatch(
                    Kernel::compiled_table,
                    &[&shape, &packed, &w],
                    [cols.div_ceil(32), 1, 1],
                    32,
                );
            }
            cmd.dispatch(
                Kernel::pack_cone,
                &[&pack, &w, &desc, &v, &bad],
                [vs, cols, 1],
                32,
            );
            cmd.dispatch(
                Kernel::gram_popcount_simd,
                &[&global, &v, gram],
                [k.div_ceil(4), k.div_ceil(4), 1],
                32,
            );
            cmd.commit().wait();
        })
    };
    // SAFETY: the command has completed.
    if unsafe { bad.read(1) }[0] != 0 {
        return Err(ProveError::InvalidRow);
    }
    Ok(Box::new(State {
        d,
        fl,
        w,
        gram,
        width,
    }))
}

impl ResidentFold for State<'_> {
    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        images(self.d, self.fl, &self.w)
    }
    fn images(&mut self, _: &[Ring60]) -> Proof<Vec<Vec<Ring60>>> {
        Err(ProveError::Unsupported)
    }
    fn link_words(&mut self, _: usize, _: &[u32]) -> Proof<Vec<u64>> {
        Err(ProveError::Unsupported)
    }
    fn project(&mut self, j: &TensorBin1) -> Proof<(Vec<i32>, Vec<u64>)> {
        let fl = self.fl;
        if TensorBin1::dimensions(fl.log_j) != Some((j.l1, j.l2, j.l3))
            || j.s1.len() != BIN1_R << j.l1
            || j.s2.len() != BIN1_R << j.l2
            || j.b3.len() != BIN1_R << j.l3
        {
            return Err(ProveError::Layout);
        }
        let pool = Pool::new();
        let d = self.d;
        // Small tensors can straddle signs inside one word. Expand only
        // the public masks in that case (log_j < 15).
        let dense = j.l3 < 5;
        let (l1, l2, l3) = if dense {
            (0, 0, fl.log_j)
        } else {
            (j.l1, j.l2, j.l3)
        };
        let signs = |s: &[i8]| {
            if dense {
                d.upload(&vec![1; BIN1_R])
            } else {
                d.upload(&s.iter().map(|&v| v as u32).collect::<Vec<_>>())
            }
        };
        let a = signs(&j.s1);
        let b = signs(&j.s2);
        let mut masks = vec![[0u32; 2]; BIN1_R << (l3 - 5)];
        for (i, m) in masks.iter_mut().enumerate() {
            for bit in 0..32 {
                let x = i * 32 + bit;
                let mut s = j.b3[if dense {
                    (x >> l3 << j.l3) | (x % (1 << j.l3))
                } else {
                    x
                }];
                if dense {
                    s *= j.s1[x >> (j.l2 + j.l3)]
                        * j.s2[((x >> l3) << j.l2) | ((x >> j.l3) % (1 << j.l2))];
                }
                if s != 0 {
                    m[usize::from(s < 0)] |= 1 << bit;
                }
            }
        }
        let masks = d.upload(masks.as_flattened());
        let dims = d.upload(&[
            fl.k as u32,
            2 * fl.w_rings[0] as u32,
            fl.p_cnt[0] as u32,
            1 << (fl.w_bits_max - 5),
            1 << l1,
            1 << l2,
            1 << (l3 - 5),
        ]);
        // SAFETY: validated dimensions bound the three tensor indices.
        let y = unsafe {
            output(d, fl.k * BIN1_R, |out| {
                let mut cmd = d.commands(&pool);
                cmd.dispatch(
                    Kernel::standalone_project,
                    &[&dims, &self.w, &a, &b, &masks, out],
                    [fl.k, BIN1_R, 1],
                    32,
                );
                cmd.commit().wait();
            })
        };
        Ok((y, std::mem::take(&mut self.gram)))
    }
    fn fold(&mut self, alpha: &[FoldRow]) -> Proof<Vec<Vec<FoldRow>>> {
        let fl = self.fl;
        if alpha.len() != fl.k
            || alpha
                .as_flattened()
                .iter()
                .any(|x| !(-127..=127).contains(x))
        {
            return Err(ProveError::Layout);
        }
        let pool = Pool::new();
        let d = self.d;
        let mut bits = vec![0u32; fl.k.div_ceil(32) * 18 * 8];
        for (i, row) in alpha.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                for b in 0..8 {
                    bits[(i / 32 * 18 + j) * 8 + b] |= ((x as u32 >> b) & 1) << (i % 32);
                }
            }
        }
        let masks = d.upload(&bits);
        let dims = d.upload(&[fl.k as u32, 2 * fl.w_rings[0] as u32, self.width as u32]);
        let bad = d.upload(&[0]);
        // SAFETY: each SIMD group writes at most 32 disjoint 18-short
        // rows. The kernel checks i32 sums before narrowing to i16.
        let z = unsafe {
            output(d, self.width * fl.p_cnt[0], |out| {
                let mut cmd = d.commands(&pool);
                cmd.dispatch(
                    Kernel::standalone_fold,
                    &[&dims, &self.w, &masks, out, &bad],
                    [self.width.div_ceil(32), fl.p_cnt[0], 1],
                    32,
                );
                cmd.commit().wait();
            })
        };
        // SAFETY: all writes completed before returning the shared Vec.
        if unsafe { bad.read(1) }[0] != 0 {
            return Err(ProveError::InvalidRow);
        }
        Ok(vec![z])
    }
}

#[cfg(test)]
#[test]
fn standalone_shared_rounds() {
    use crate::MetalAmxEngine;
    use spliff_core::{srel::SparseRow, BitSliceOp::*, PrivacyMode, TableSpec, Transcript};
    use spliff_prover::FusedTableEngine;
    use spliff_verify::b4_folded::layout;
    struct Rows(usize);
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            self.0 as u64
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                let x = (i + start as usize) as u32;
                p[i] = x & 1;
                h[i / 32] |= (x >> 1 & 1) << (i % 32);
            }
        }
    }
    let engine = MetalAmxEngine::try_new().unwrap();
    let mode = PrivacyMode::ZkConstantTime;
    for (n, width) in [(1025usize, 69usize), (32, 16385)] {
        let spec = TableSpec {
            name: "shared".into(),
            num_wires: width as u32,
            public_ties: 1,
            num_hints: 1,
            onehot_chunks: vec![],
            constraints: vec![SparseRow::product(vec![(68, 1)], 2, 66)],
            forward_schedule: vec![
                Hint {
                    dst: 66,
                    hint_idx: 0,
                },
                And {
                    dst: 68,
                    a: 2,
                    b: 66,
                },
            ],
        };
        let s = SrelBundle {
            name: "shared".into(),
            tables: vec![spec],
            hotwire: None,
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let mut stmt = vec![0u8; n.div_ceil(8)];
        for r in 0..n {
            stmt[r / 8] |= ((r & 1) as u8) << (r % 8);
        }
        let (l, shape) = layout(&s, n, &stmt).unwrap();
        let fl = FoldedLayout::for_schedule(&s, &l, Some(&shape)).unwrap();
        let rows = Rows(n);
        let mut state = engine
            .resident_b4_fold(&s, &fl, &[&rows], &stmt, mode)
            .unwrap();
        let k = fl.k;
        let wr = fl.w_rings[0];
        let np = fl.p_cnt[0];
        let mut words = vec![0u64; np * k * wr];
        let bits = |i: usize| [1, i & 1, i >> 1 & 1, usize::from(i % 4 == 3)];
        for i in 0..n {
            for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(i)) {
                words[i * wr + w / 64] |= (b as u64) << (w % 64);
            }
        }
        let cm = state.b4_images().unwrap();
        assert!(cm == engine.packed_b4(&fl, &words, mode).unwrap());
        let cols: Vec<_> = (0..4)
            .map(|a| {
                let mut col = vec![0; shape.stride() * shape.pack];
                for p in 0..np {
                    if p * k + a < n {
                        for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(p * k + a)) {
                            col[p * shape.stride() + w] = b as u8;
                        }
                    }
                }
                col
            })
            .collect();
        let expected = spliff_cpu::CpuEngine::new()
            .commit_binary(&cols, &[], mode)
            .unwrap();
        assert!(cm[..expected.len()] == expected);
        let j = TensorBin1::new(&mut Transcript::new(&[7; 32], &[9; 32]), fl.log_j).unwrap();
        let (y, g) = state.project(&j).unwrap();
        for a in [0, 1, 2, 3, k - 1] {
            for r in 0..BIN1_R {
                let mut sum = 0;
                for p in 0..np {
                    if p * k + a >= n {
                        continue;
                    }
                    for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(p * k + a)) {
                        let index = (r << fl.log_j) + fl.j_base(0, p) as usize + w;
                        sum += b as i32
                            * i32::from(
                                j.s1[index >> (j.l2 + j.l3)]
                                    * j.s2[(r << j.l2) + (index >> j.l3) % (1 << j.l2)]
                                    * j.b3[(r << j.l3) + index % (1 << j.l3)],
                            );
                    }
                }
                assert_eq!(y[a * BIN1_R + r], sum);
            }
            for b in 0..=a {
                let mut want = 0;
                for p in 0..np {
                    if p * k + a >= n {
                        continue;
                    }
                    let x = bits(p * k + a);
                    let z = bits(p * k + b);
                    want += x[3] * z[3] + (x[1] ^ x[2]) * (z[1] ^ z[2]);
                    if n % k != 0 {
                        want += width - x.into_iter().zip(z).filter(|(i, j)| i != j).count();
                    } else {
                        want += x.into_iter().zip(z).map(|(i, j)| i * j).sum::<usize>();
                    }
                }
                assert_eq!(g[a * (a + 1) / 2 + b], want as u64);
            }
        }
        let alpha: Vec<FoldRow> = (0..k)
            .map(|a| std::array::from_fn(|t| ((a * 11 + t * 17) % 43) as i16 - 21))
            .collect();
        let z = state.fold(&alpha).unwrap();
        for p in 0..np {
            for (index, w) in [1, 2, 66, 68].into_iter().enumerate() {
                let expected: FoldRow = std::array::from_fn(|t| {
                    (0..k.min(n - p * k))
                        .map(|a| bits(p * k + a)[index] as i16 * alpha[a][t])
                        .sum()
                });
                assert_eq!(z[0][p * width + w], expected);
            }
        }
        if k == 1024 {
            assert!(state.fold(&vec![[127; 18]; k]).is_err());
        }
        stmt[0] ^= 1;
        assert!(matches!(
            engine.resident_b4_fold(&s, &fl, &[&rows], &stmt, mode),
            Err(ProveError::InvalidRow)
        ));
    }
}

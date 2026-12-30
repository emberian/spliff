//! One plane per wire. A vector holds independent rows, LSB first. The
//! active mask is also wire 1, so NOT cannot turn padding into a live row.
use spliff_core::BitSliceOp;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

macro_rules! evaluate {
    ($ops:expr, $w:ident, $h:ident, $and:expr, $xor:expr, $maj:expr, $xor3:expr) => {{
        let and = $and;
        let xor = $xor;
        let maj = $maj;
        let xor3 = $xor3;
        let live = $w[1];
        for op in $ops {
            use BitSliceOp::*;
            match *op {
                Hint { dst, hint_idx } => $w[dst as usize] = and($h[hint_idx as usize], live),
                Not { dst, a } => $w[dst as usize] = xor(live, $w[a as usize]),
                And { dst, a, b } => $w[dst as usize] = and($w[a as usize], $w[b as usize]),
                Xor { dst, a, b } => $w[dst as usize] = xor($w[a as usize], $w[b as usize]),
                Maj3 { dst, a, b, c } => {
                    $w[dst as usize] = maj($w[a as usize], $w[b as usize], $w[c as usize])
                }
                PopCount { dst, ref inputs } => {
                    let bits = spliff_core::srel::popcount_planes(
                        inputs,
                        $w[0],
                        |i| $w[i as usize],
                        |a, b, c| (xor3(a, b, c), maj(a, b, c)),
                    );
                    let n = spliff_core::srel::popcount_width(inputs.len()).unwrap();
                    $w[dst as usize..][..n].copy_from_slice(&bits[..n]);
                }
                SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    // Two full adders, then a third for the three unit bits.
                    // The three carries sum to floor(sum / 2).
                    let [a, b, c, d, e, f, g] = inputs.map(|i| $w[i as usize]);
                    let x = maj(a, b, c);
                    let y = maj(d, e, f);
                    let z = maj(xor3(a, b, c), xor3(d, e, f), g);
                    $w[dst_lo as usize] = xor3(x, y, z);
                    $w[dst_hi as usize] = maj(x, y, z);
                }
            }
        }
    }};
}

fn scalar<T>(ops: &[BitSliceOp], w: &mut [T], h: &[T])
where
    T: Copy + std::ops::BitAnd<Output = T> + std::ops::BitXor<Output = T>,
{
    evaluate!(
        ops,
        w,
        h,
        |a, b| a & b,
        |a, b| a ^ b,
        |a, b, c| (a & b) ^ ((a ^ b) & c),
        |a, b, c| a ^ b ^ c
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn neon(ops: &[BitSliceOp], w: &mut [uint32x4_t], h: &[uint32x4_t]) {
    evaluate!(
        ops,
        w,
        h,
        |a, b| vandq_u32(a, b),
        |a, b| veorq_u32(a, b),
        |a, b, c| vbslq_u32(veorq_u32(a, b), c, a),
        |a, b, c| veorq_u32(veorq_u32(a, b), c)
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(
    enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512ifma,avx512vpopcntdq,gfni,vaes"
)]
pub(super) unsafe fn zen(ops: &[BitSliceOp], w: &mut [__m512i], h: &[__m512i]) {
    evaluate!(
        ops,
        w,
        h,
        |a, b| _mm512_and_si512(a, b),
        |a, b| _mm512_xor_si512(a, b),
        |a, b, c| _mm512_ternarylogic_epi32::<0xe8>(a, b, c),
        |a, b, c| _mm512_ternarylogic_epi32::<0x96>(a, b, c)
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2(ops: &[BitSliceOp], w: &mut [__m256i], h: &[__m256i]) {
    evaluate!(
        ops,
        w,
        h,
        |a, b| _mm256_and_si256(a, b),
        |a, b| _mm256_xor_si256(a, b),
        |a, b, c| _mm256_xor_si256(
            _mm256_and_si256(a, b),
            _mm256_and_si256(_mm256_xor_si256(a, b), c)
        ),
        |a, b, c| _mm256_xor_si256(_mm256_xor_si256(a, b), c)
    );
}

// Output is one contiguous string of bits for each instance. Pad planes
// to a multiple of 64 before entering the vector transpose.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,gfni")]
pub(super) unsafe fn transpose_zen(w: &[__m512i], out: &mut [u32], stride: usize, n: usize) {
    assert!(
        n <= 512 && w.len().is_multiple_of(64) && stride * 32 >= w.len() && out.len() >= n * stride
    );
    let offsets = _mm512_set_epi32(
        240, 224, 208, 192, 176, 160, 144, 128, 112, 96, 80, 64, 48, 32, 16, 0,
    );
    let order = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    let reverse = _mm512_set1_epi64(0x8040201008040201u64 as i64);
    for (block, wires) in w.chunks_exact(64).enumerate() {
        for word in 0..n.div_ceil(32) {
            let base = wires.as_ptr().cast::<i32>().add(word);
            let mut v =
                [0, 16, 32, 48].map(|i| _mm512_i32gather_epi32::<4>(offsets, base.add(i * 16)));
            for byte in 0..4 {
                let start = word * 32 + byte * 8;
                let [a, b, c, d] = v.map(|x| _mm512_and_si512(x, _mm512_set1_epi32(255)));
                let packed =
                    _mm512_packus_epi16(_mm512_packus_epi32(a, b), _mm512_packus_epi32(c, d));
                // GFNI reverses bit order in every byte, putting row zero at
                // the sign bit. Each mask is a complete 64-wire column fragment.
                let mut x = _mm512_gf2p8affine_epi64_epi8::<0>(
                    _mm512_permutexvar_epi32(order, packed),
                    reverse,
                );
                for row in start..n.min(start + 8) {
                    let m = _mm512_movepi8_mask(x);
                    out[row * stride + block * 2] = m as u32;
                    out[row * stride + block * 2 + 1] = (m >> 32) as u32;
                    x = _mm512_add_epi8(x, x);
                }
                v = v.map(|x| _mm512_srli_epi32::<8>(x));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,gfni")]
pub(super) unsafe fn transpose_alder(w: &[__m256i], out: &mut [u32], stride: usize, n: usize) {
    transpose_256::<true>(w, out, stride, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_avx2(w: &[__m256i], out: &mut [u32], stride: usize, n: usize) {
    transpose_256::<false>(w, out, stride, n)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn transpose_256<const GFNI: bool>(w: &[__m256i], out: &mut [u32], stride: usize, n: usize) {
    assert!(
        n <= 256 && w.len().is_multiple_of(32) && stride * 32 >= w.len() && out.len() >= n * stride
    );
    let offsets = _mm256_setr_epi32(0, 8, 16, 24, 32, 40, 48, 56);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let reverse = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    for (block, wires) in w.chunks_exact(32).enumerate() {
        for word in 0..n.div_ceil(32) {
            let base = wires.as_ptr().cast::<i32>().add(word);
            let mut v =
                [0, 8, 16, 24].map(|i| _mm256_i32gather_epi32::<4>(base.add(i * 8), offsets));
            for byte in 0..4 {
                let start = word * 32 + byte * 8;
                if start >= n {
                    break;
                }
                let end = n.min(start + 8);
                let [a, b, c, d] = v.map(|x| _mm256_and_si256(x, _mm256_set1_epi32(255)));
                let packed =
                    _mm256_packus_epi16(_mm256_packus_epi32(a, b), _mm256_packus_epi32(c, d));
                let mut x = _mm256_permutevar8x32_epi32(packed, order);
                if GFNI {
                    x = _mm256_gf2p8affine_epi64_epi8::<0>(x, reverse);
                    for row in start..end {
                        out[row * stride + block] = _mm256_movemask_epi8(x) as u32;
                        x = _mm256_add_epi8(x, x);
                    }
                } else {
                    // On Comet Lake consume the sign bits in reverse row
                    // order. Skip high padding bits in the last byte.
                    let skip = (start + 8 - end) as i32;
                    x = _mm256_sll_epi16(x, _mm_cvtsi32_si128(skip));
                    for row in (start..end).rev() {
                        out[row * stride + block] = _mm256_movemask_epi8(x) as u32;
                        x = _mm256_add_epi8(x, x);
                    }
                }
                v = v.map(|x| _mm256_srli_epi32::<8>(x));
            }
        }
    }
}

use crate::{
    panel::{Panel, Session},
    Isa,
};
use spliff_prover::TableInputStream;

// 32x32 butterfly transpose. Swap one coordinate of the bit index with
// the corresponding coordinate of the wire index per stage.
fn transpose_words(w: &[u32], lanes: usize, out: &mut [u32], stride: usize, n: usize) {
    for base in (0..w.len() / lanes).step_by(32) {
        for j in 0..n.div_ceil(32) {
            let mut t: [u32; 32] = std::array::from_fn(|i| w[(base + i) * lanes + j]);
            for (shift, mask) in [
                (16, 0xffff),
                (8, 0x00ff00ff),
                (4, 0x0f0f0f0f),
                (2, 0x33333333),
                (1, 0x55555555),
            ] {
                for pair in t.chunks_exact_mut(2 * shift) {
                    for i in 0..shift {
                        let d = ((pair[i] >> shift) ^ pair[i + shift]) & mask;
                        pair[i] ^= d << shift;
                        pair[i + shift] ^= d;
                    }
                }
            }
            for i in 0..32.min(n - 32 * j) {
                out[(32 * j + i) * stride + base / 32] = t[i];
            }
        }
    }
}

// The input planes already have zero padding. All operations preserve it,
// so the final check covers the entire tile, including a partial last word.
#[inline]
fn affine<const N: usize>(terms: &[u32], wire: impl Fn(usize) -> [u32; N]) -> [u32; N] {
    let plane = |t: u32| wire((t & 0xff_ffff) as usize);
    let coeff = |t: u32| (t as i32) >> 24;

    // A half or full adder gives both the output and the exact carry
    // check for a+b(+c)-2d. These dominate compact SHA and short XORs.
    let adder = match *terms {
        [a, b, d] if [coeff(a), coeff(b), coeff(d)] == [1, 1, -2] => {
            Some((plane(a), plane(b), [0; N], plane(d)))
        }
        [a, b, c, d] if [coeff(a), coeff(b), coeff(c), coeff(d)] == [1, 1, 1, -2] => {
            Some((plane(a), plane(b), plane(c), plane(d)))
        }
        _ => None,
    };
    if let Some((a, b, c, d)) = adder {
        let mut invalid = 0;
        let mut parity = [0; N];
        for j in 0..N {
            let ab = a[j] ^ b[j];
            invalid |= d[j] ^ (a[j] & b[j]) ^ (ab & c[j]);
            parity[j] = ab ^ c[j];
        }
        assert!(invalid == 0, "non-Boolean affine row");
        return parity;
    }

    // Cone::new bounds the sum of magnitudes by i32::MAX. Compute modulo
    // 2^bits > norm + 1, so even the most negative possible sum cannot
    // wrap to 0 or 1. The loop bounds depend only on public coefficients.
    let norm: u32 = terms.iter().map(|&t| coeff(t).unsigned_abs()).sum();
    let bits = (norm + 1).ilog2() as usize + 1;
    let mut sum = [[0u32; N]; 32];
    for &t in terms {
        let k = coeff(t);
        let sign = (k >> 31) as u32;
        let mut magnitude = k.unsigned_abs();
        let x = plane(t);
        while magnitude != 0 {
            let shift = magnitude.trailing_zeros() as usize;
            magnitude &= magnitude - 1;
            let mut carry = x;
            for digit in &mut sum[shift..bits] {
                for j in 0..N {
                    // Add with carry (old & x) or subtract with borrow (!old & x).
                    let old = digit[j];
                    digit[j] ^= carry[j];
                    carry[j] &= old ^ sign;
                }
            }
        }
    }
    let invalid = sum[1..bits].iter().flatten().fold(0, |mask, v| mask | v);
    assert!(invalid == 0, "non-Boolean affine row");
    sum[0]
}

#[inline(always)]
fn put(w: &mut [u32], stride: usize, src: &[u32], width: usize, pack: usize, row: usize) {
    let offset = row % pack * width;
    let base = row / pack * stride + offset / 32;
    let shift = offset % 32;
    let len = width.div_ceil(32);
    if shift == 0 {
        w[base..base + len].copy_from_slice(&src[..len]);
    } else {
        // Only the first word overlaps the preceding packed row.
        let dst = &mut w[base..][..(width + shift).div_ceil(32)];
        let src = &src[..len];
        dst[0] |= src[0] << shift;
        for i in 1..len {
            dst[i] = (src[i - 1] >> (32 - shift)) | (src[i] << shift);
        }
        if dst.len() > len {
            dst[len] = src[len - 1] >> (32 - shift);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn put_bmi2(
    w: &mut [u32],
    stride: usize,
    src: &[u32],
    width: usize,
    pack: usize,
    row: usize,
) {
    put(w, stride, src, width, pack, row)
}

// Each ISA needs its own vector alignment. Only the variants used on this
// worker allocate storage, including the scalar fallback for very wide rows.
type Planes<T> = (Vec<T>, Vec<T>, Vec<T>);

#[derive(Default)]
pub(super) struct TraceScratch {
    pub(super) w_buf: Vec<u32>,
    v_buf: Vec<u32>,
    tmp: Vec<u32>,
    public_words: Vec<u32>,
    data: Vec<u32>,
    narrow: Planes<u32>,
    scalar: Planes<u64>,
    #[cfg(target_arch = "aarch64")]
    neon: Planes<uint32x4_t>,
    #[cfg(target_arch = "x86_64")]
    avx2: Planes<__m256i>,
    #[cfg(target_arch = "x86_64")]
    zen: Planes<__m512i>,
}

impl Drop for TraceScratch {
    fn drop(&mut self) {
        fn clear<T>(buf: &mut Vec<T>) {
            let cap = buf.capacity();
            if cap != 0 {
                // SAFETY: plain integer or SIMD vector storage; `cap` elements are
                // allocated and writable, and zero bytes are valid for every lane type.
                unsafe { std::ptr::write_bytes(buf.as_mut_ptr(), 0, cap) };
                std::hint::black_box(buf.as_ptr());
            }
        }
        fn clear_planes<T>((a, b, c): &mut Planes<T>) {
            clear(a);
            clear(b);
            clear(c);
        }
        clear(&mut self.w_buf);
        clear(&mut self.v_buf);
        clear(&mut self.tmp);
        clear(&mut self.public_words);
        clear(&mut self.data);
        clear_planes(&mut self.narrow);
        clear_planes(&mut self.scalar);
        #[cfg(target_arch = "aarch64")]
        clear_planes(&mut self.neon);
        #[cfg(target_arch = "x86_64")]
        clear_planes(&mut self.avx2);
        #[cfg(target_arch = "x86_64")]
        clear_planes(&mut self.zen);
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(super) fn render(
    isa: Isa,
    s: &Session,
    p: &Panel,
    stream: &dyn TableInputStream,
) -> (Vec<u32>, Vec<u32>) {
    let mut scratch = TraceScratch::default();
    render_into(isa, s, p, stream, true, &mut scratch);
    (
        std::mem::take(&mut scratch.w_buf),
        std::mem::take(&mut scratch.v_buf),
    )
}

// put overwrites the first word of a column, then each overlapping
// fragment starts in a word written by its predecessor. Transposed planes
// have zero high bits. Only whole padding words survive from an older panel.
fn prepare_columns(out: &mut Vec<u32>, p: &Panel, pack: usize, bits: usize, stride: usize) {
    let len = p.cols * stride;
    if len > out.capacity() {
        out.reserve_exact(len - out.len());
    }
    out.resize(len, 0);
    let used = (pack * bits).div_ceil(32);
    if used < stride {
        for col in out.chunks_exact_mut(stride) {
            col[used..].fill(0);
        }
    }
    let tail = p.rows % pack;
    if tail != 0 {
        let last = len - stride;
        out[last + (tail * bits).div_ceil(32)..last + used].fill(0);
    }
}

pub(super) fn render_into<'a>(
    isa: Isa,
    s: &Session,
    p: &Panel,
    stream: &dyn TableInputStream,
    include_cone: bool,
    buffers: &'a mut TraceScratch,
) -> (&'a [u32], &'a [u32]) {
    let spec = s.spec;
    let rows = if include_cone { &s.cone.rows[..] } else { &[] };
    let m = spec.num_wires as usize;
    let packed = &mut buffers.w_buf;
    let v = &mut buffers.v_buf;
    prepare_columns(packed, p, s.pack, m, s.stride);
    if include_cone {
        prepare_columns(v, p, s.pack, rows.len(), s.vstride);
    } else {
        v.clear();
    }
    let width = m.next_multiple_of(64);
    let stride = width / 32;
    let public = spec.public_ties as usize;
    // Wide circuits pack at most two logical rows per column. Narrow
    // the trace vector when a full 512-lane plane set would exceed 2 MiB.
    // The other kernels still use the originally selected ISA.
    #[cfg(target_arch = "x86_64")]
    let isa = if isa == Isa::Zen && width > 32768 {
        if Isa::alder() {
            Isa::Alder
        } else if Isa::avx2() {
            Isa::Avx2
        } else {
            Isa::Scalar
        }
    } else {
        isa
    };

    // On exceptionally wide schedules use 32 instances per word. This
    // caps the plane store at 2 MiB, even for 524288 wires.
    let isa = if width > 65536 { Isa::Scalar } else { isa };
    // BMI2 is optional on the generic AVX2 path. The two adjacent
    // shifted streams vectorize, with SHLX/SHRX for the edges.
    #[cfg(target_arch = "x86_64")]
    let use_bmi2 = isa != Isa::Scalar && Isa::avx2() && is_x86_feature_detected!("bmi2");
    let pack_row = |w: &mut [u32], stride, src: &[u32], width, row| {
        #[cfg(target_arch = "x86_64")]
        if use_bmi2 {
            return unsafe { put_bmi2(w, stride, src, width, s.pack, row) };
        }
        put(w, stride, src, width, s.pack, row);
    };
    macro_rules! tile {
        ($field:ident,$ty:ty,$words:literal,$eval:ident,$and:expr,$transpose:expr) => {{
            // All vector types here are plain integer lanes. Their native
            // alignment comes from Vec<T>, never from casting a u32 allocation.
            let zero: $ty = unsafe { std::mem::zeroed() };
            let (w, hints, vp) = &mut buffers.$field;
            let batch = ($words * 32).min(p.rows);
            let vw = rows.len().next_multiple_of(64);
            w.resize(width, zero);
            hints.resize(spec.num_hints as usize, zero);
            vp.resize(vw, zero);
            vp[rows.len()..].fill(zero);
            let direct = width == m && m * s.pack == s.stride * 32;
            let scratch = if direct { vw / 32 } else { stride.max(vw / 32) };
            let tmp = &mut buffers.tmp;
            tmp.resize(batch * scratch, 0);
            for first in (0..p.rows).step_by(batch) {
                let n = (p.rows - first).min(batch);
                let start = p.start + first as u64;
                let data = &mut buffers.data;
                s.read_batch_into(stream, start, n, &mut buffers.public_words, data);
                // The spec permits wires left unwritten (structural zero).
                w.fill(zero);
                let used = n.div_ceil(32);
                let live: [u32; $words] = std::array::from_fn(|j| {
                    u32::MAX
                        .checked_shr((32 - n.saturating_sub(32 * j).min(32)) as u32)
                        .unwrap_or(0)
                });
                let plane = |idx: usize| {
                    let mut v = [0u32; $words];
                    for j in 0..used {
                        v[j] = data[idx * used + j] & live[j];
                    }
                    unsafe { std::mem::transmute::<[u32; $words], $ty>(v) }
                };
                w[1] = unsafe { std::mem::transmute::<[u32; $words], $ty>(live) };
                for i in 0..public {
                    w[i + 2] = plane(i);
                }
                for (i, h) in hints.iter_mut().enumerate() {
                    *h = plane(i + public);
                }
                // SAFETY: the private ISA comes from runtime feature tests.
                #[allow(unused_unsafe)]
                unsafe {
                    $eval(&spec.forward_schedule, w, hints);
                }
                let transpose = $transpose;
                if vw != 0 {
                    use crate::cone::{AFFINE, XOR};
                    for (dst, &[a, b]) in vp.iter_mut().zip(rows) {
                        if a & AFFINE != 0 {
                            let start = (a & !AFFINE) as usize;
                            let terms = &s.cone.terms[start..start + b as usize];
                            let values = affine(terms, |idx| unsafe {
                                std::mem::transmute::<$ty, [u32; $words]>(w[idx])
                            });
                            *dst = unsafe { std::mem::transmute::<[u32; $words], $ty>(values) };
                        } else if a & XOR != 0 {
                            let x = unsafe {
                                std::mem::transmute::<$ty, [u32; $words]>(w[(a ^ XOR) as usize])
                            };
                            let y =
                                unsafe { std::mem::transmute::<$ty, [u32; $words]>(w[b as usize]) };
                            *dst = unsafe {
                                std::mem::transmute::<[u32; $words], $ty>(std::array::from_fn(
                                    |i| x[i] ^ y[i],
                                ))
                            };
                        } else {
                            #[allow(unused_unsafe)]
                            unsafe {
                                *dst = ($and)(w[a as usize], w[b as usize]);
                            }
                        }
                    }
                    transpose(vp, tmp, vw / 32, n);
                    for (i, src) in tmp.chunks_exact(vw / 32).take(n).enumerate() {
                        pack_row(v, s.vstride, src, rows.len(), first + i);
                    }
                }
                if direct {
                    transpose(w, &mut packed[first * stride..], stride, n);
                } else {
                    transpose(w, tmp, stride, n);
                    for (i, src) in tmp.chunks_exact(stride).take(n).enumerate() {
                        pack_row(packed, s.stride, src, m, first + i);
                    }
                }
            }
        }};
    }
    match isa {
        Isa::Scalar if width <= 65536 => tile!(
            scalar,
            u64,
            2,
            scalar,
            |a, b| a & b,
            |w: &[u64], out: &mut [u32], stride, n| {
                // Same native word order as the live mask above.
                let words = unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), w.len() * 2) };
                transpose_words(words, 2, out, stride, n)
            }
        ),
        Isa::Scalar => tile!(
            narrow,
            u32,
            1,
            scalar,
            |a, b| a & b,
            |w: &[u32], out: &mut [u32], stride, n| transpose_words(w, 1, out, stride, n)
        ),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => tile!(
            neon,
            uint32x4_t,
            4,
            neon,
            vandq_u32,
            |w: &[uint32x4_t], out: &mut [u32], stride, n| {
                let words = unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), w.len() * 4) };
                transpose_words(words, 4, out, stride, n)
            }
        ),
        #[cfg(target_arch = "x86_64")]
        Isa::Zen => tile!(
            zen,
            __m512i,
            16,
            zen,
            _mm512_and_si512,
            |w: &[__m512i], out: &mut [u32], stride, n| unsafe { transpose_zen(w, out, stride, n) }
        ),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => tile!(
            avx2,
            __m256i,
            8,
            avx2,
            _mm256_and_si256,
            |w: &[__m256i], out: &mut [u32], stride, n| unsafe {
                transpose_avx2(w, out, stride, n)
            }
        ),
        #[cfg(target_arch = "x86_64")]
        Isa::Alder => tile!(
            avx2,
            __m256i,
            8,
            avx2,
            _mm256_and_si256,
            |w: &[__m256i], out: &mut [u32], stride, n| unsafe {
                transpose_alder(w, out, stride, n)
            }
        ),
    }
    (packed, v)
}

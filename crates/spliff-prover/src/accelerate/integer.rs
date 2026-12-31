//! The two AMX operations below both accumulate a 32 x 32 outer product.
//! X streams 64 bytes from each input row. Y holds the 18 public challenges
//! in the first 18 halfwords. Only those 18 rows of Z are stored.
use rayon::prelude::*;
use spliff_core::field::B4_N;
use spliff_verify::links::fold::{Row, TAU};
use std::{arch::aarch64::*, ffi::c_void, sync::OnceLock};
use zeroize::Zeroizing;

/// Restrict integer dispatch to the measured hardware. In particular, the
/// private AMX encodings have no AArch64 feature bit and can trap in a VM.
pub fn native_m2_max() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                out: *mut c_void,
                len: *mut usize,
                new: *mut c_void,
                new_len: usize,
            ) -> i32;
        }
        let matches = |name: &std::ffi::CStr, expected: &[u8]| {
            let mut buf = [0u8; 64];
            let mut len = buf.len();
            // SAFETY: terminated name, writable buffer of len bytes, read only query.
            let rc = unsafe {
                sysctlbyname(
                    name.as_ptr(),
                    buf.as_mut_ptr().cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            rc == 0 && buf.get(..len) == Some(expected)
        };
        matches(c"machdep.cpu.brand_string", b"Apple M2 Max\0")
            && matches(c"kern.hv_vmm_present", &0i32.to_ne_bytes())
    })
}

type Coins = [i16; 32];
type Tile = [[i32; 32]; TAU];

/// Signed-byte challenges prepared once for all the tiles of a fold.
pub struct IntegerFold(Vec<Coins>);

impl IntegerFold {
    /// Returns None for unsupported hardware or inputs outside the i32 bound.
    pub fn new(alpha: &[Row]) -> Option<Self> {
        if !native_m2_max()
            || !(1..=65536).contains(&alpha.len())
            || alpha
                .as_flattened()
                .iter()
                .any(|&v| i8::try_from(v).is_err())
        {
            return None;
        }
        let mut coins = vec![[0; 32]; alpha.len()];
        for (dst, row) in coins.iter_mut().zip(alpha) {
            dst[..TAU].copy_from_slice(row);
        }
        Some(Self(coins))
    }

    /// Fold 64 contiguous byte channels from each row, beginning at data[0].
    /// The stride is in bytes. Every sum is bounded by 65536 * 128 * 128.
    pub fn bytes(&self, data: &[i8], stride: usize, dst: &mut [[i32; TAU]; 64]) {
        assert!(stride >= 64 && data.len() >= 64 && self.0.len() - 1 <= (data.len() - 64) / stride);
        let mut sums = Zeroizing::new([[0; 32]; TAU]);
        for parity in 0..2 {
            // SAFETY: the check above covers all K loads, even on a sub-slice.
            unsafe { outer::<false>(data.as_ptr(), stride, &self.0, parity, &mut sums) };
            for (i, row) in dst.iter_mut().skip(parity).step_by(2).enumerate() {
                for (v, col) in row.iter_mut().zip(sums.iter()) {
                    *v = col[i];
                }
            }
        }
    }

    pub(crate) fn packed(&self, data: &[u64], stride: usize, panel: &mut [Row]) -> Option<()> {
        assert!(stride >= panel.len().div_ceil(64) && stride > 0);
        let live = data.len() / stride;
        assert!(live > 0 && live <= self.0.len() && data.len() == live * stride);
        let coins = &self.0[..live];
        panel
            .par_chunks_mut(64)
            .with_min_len(4)
            .enumerate()
            .try_for_each_init(
                || Zeroizing::new(vec![[0u64; 8]; live]),
                |bytes, (word, dst)| {
                    // SAFETY: NEON is mandatory on Apple Silicon. Each input
                    // column has this word and each temporary row has 64 bytes.
                    unsafe { expand(data, stride, word, bytes) };
                    let mut sums = Zeroizing::new([[0; 32]; TAU]);
                    for parity in 0..2 {
                        // SAFETY: the scratch matrix has live complete rows.
                        unsafe {
                            outer::<false>(bytes.as_ptr().cast(), 64, coins, parity, &mut sums)
                        };
                        for (i, row) in dst.iter_mut().skip(parity).step_by(2).enumerate() {
                            for (v, col) in row.iter_mut().zip(sums.iter()) {
                                *v = i16::try_from(col[i]).ok()?;
                            }
                        }
                    }
                    Some(())
                },
            )
    }

    pub(crate) fn images(&self, data: &[u32], width: usize) -> Vec<[i64; B4_N]> {
        let k = self.0.len();
        assert!(width > 0 && width.is_multiple_of(B4_N) && data.len().is_multiple_of(k * width));
        let mut out = vec![[0i64; B4_N]; data.len() / k / B4_N * TAU];
        out.par_chunks_mut(width / B4_N * TAU)
            .zip(data.par_chunks(k * width))
            .for_each(|(dst, group)| {
                // Group disjoint output slices by coefficient, keeping the
                // protocol's [group][challenge][polynomial][coefficient] order.
                let mut rows = dst
                    .as_flattened_mut()
                    .chunks_exact_mut(width)
                    .map(|r| r.as_chunks_mut::<16>().0.iter_mut())
                    .collect::<Vec<_>>();
                let tiles = (0..width / 16)
                    .map(|_| std::array::from_fn::<_, TAU, _>(|t| rows[t].next().unwrap()))
                    .collect::<Vec<_>>();
                tiles.into_par_iter().enumerate().for_each(|(i, mut tile)| {
                    let mut sums = Zeroizing::new([[0; 32]; TAU]);
                    for (input, coins) in group.chunks(width * 256).zip(self.0.chunks(256)) {
                        // Each u32 is two unsigned base-65536 digits, already
                        // interleaved. 256 * 65535 * 128 fits even for -128.
                        // SAFETY: each input row has 16 u32s at this offset.
                        unsafe {
                            outer::<true>(
                                input[16 * i..].as_ptr().cast(),
                                width * 4,
                                coins,
                                0,
                                &mut sums,
                            )
                        };
                        for (row, partial) in tile.iter_mut().zip(sums.iter()) {
                            for j in 0..16 {
                                row[j] +=
                                    i64::from(partial[j]) + (i64::from(partial[16 + j]) << 16);
                            }
                        }
                    }
                });
            });
        out
    }
}

unsafe fn expand(data: &[u64], stride: usize, word: usize, bytes: &mut [[u64; 8]]) {
    let mask = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
    let pair = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
    for (row, dst) in data.chunks_exact(stride).zip(bytes) {
        let v = vreinterpretq_u8_u64(vdupq_n_u64(row[word]));
        for j in 0..4 {
            let bits = vqtbl1q_u8(v, vaddq_u8(pair, vdupq_n_u8(2 * j)));
            let expanded = vandq_u8(vtstq_u8(bits, mask), vdupq_n_u8(1));
            vst1q_u64(
                dst.as_mut_ptr().add(2 * j as usize),
                vreinterpretq_u64_u8(expanded),
            );
        }
    }
}

// SAFETY: native M2 Max, AMX disabled on entry, coins.len() nonempty
// 64-byte rows readable at x with the given byte stride. No calls, panic
// paths or exits between SET (which clears Z) and CLR. Encoding reference:
// https://github.com/corsix/amx (mac16, matint, ldst and setclr).
unsafe fn outer<const IMAGE: bool>(
    x: *const i8,
    stride: usize,
    coins: &[Coins],
    parity: usize,
    dst: &mut Tile,
) {
    // MATINT unsigned X * signed Y, widening mode 3. STZ separates
    // even/odd halfwords (low/high digits). MAC16 reads signed bytes
    // from even lanes at X offset 0 or 1. STZI restores linear order.
    let mode = if IMAGE {
        (3usize << 42) | (1 << 26)
    } else {
        (7usize << 60) | (parity << 10)
    };
    std::arch::asm!(
        "nop", "nop", "nop", ".word 0x201220", // SET
        "2:",
        ".word 0x201000", // LDX x0
        ".word 0x201021", // LDY x1
        ".word {multiply}",
        "add x0, x0, {stride}",
        "add x1, x1, #64",
        "subs {count}, {count}, #1",
        "b.ne 2b",
        "mov {count}, {stores}",
        "3:",
        ".word {store}",
        "add x3, x3, {step}",
        "subs {count}, {count}, #1",
        "b.ne 3b",
        ".word 0x201221", // CLR
        multiply = const if IMAGE { 0x201282 } else { 0x2011c2 },
        store = const if IMAGE { 0x2010a3 } else { 0x2010e3 },
        stores = const 2 * TAU,
        step = in(reg) ((1usize << 56) + 64),
        stride = in(reg) stride,
        count = inout(reg) coins.len() => _,
        inout("x0") x => _, inout("x1") coins.as_ptr() => _,
        in("x2") mode, inout("x3") dst.as_mut_ptr() => _,
        options(nostack),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn challenges(k: usize) -> Vec<Row> {
        (0..k)
            .map(|i| {
                std::array::from_fn(|j| match j {
                    0 => -128,
                    1 => 127,
                    _ => (i * 97 + j * 13) as i8 as i16,
                })
            })
            .collect()
    }

    #[test]
    fn signed_bytes_match_scalar_with_padding() {
        if !native_m2_max() {
            return;
        }
        assert!(IntegerFold::new(&[]).is_none());
        assert!(IntegerFold::new(&[[128; TAU]]).is_none());
        assert!(IntegerFold::new(&[[-129; TAU]]).is_none());
        for k in [1, 3, 63, 257, 1024, 2049] {
            let alpha = challenges(k);
            let stride = 79;
            let mut x: Vec<_> = (0..k * stride).map(|i| (i * 31) as i8).collect();
            for row in x.chunks_exact_mut(stride) {
                row[7] = -128;
                row[8] = 127;
            }
            x[7] = -127;
            let mut dst = [[0; TAU]; 64];
            IntegerFold::new(&alpha)
                .unwrap()
                .bytes(&x[7..], stride, &mut dst);
            for (i, row) in dst.iter().enumerate() {
                for t in 0..TAU {
                    let want: i32 = alpha
                        .iter()
                        .enumerate()
                        .map(|(a, r)| i32::from(r[t]) * i32::from(x[a * stride + i + 7]))
                        .sum();
                    assert_eq!(row[t], want);
                }
            }
        }
    }

    #[test]
    fn packed_tail_and_checked_i16() {
        if !native_m2_max() {
            return;
        }
        let mut alpha = challenges(1024);
        for (i, row) in alpha.iter_mut().enumerate() {
            row[0] = if i % 2 == 0 { -128 } else { 127 };
            row[1] = -row[0] - 1;
        }
        let fold = IntegerFold::new(&alpha).unwrap();
        for live in [1, 17, 257, 1023, 1024] {
            let mut seed = 13u64;
            let data: Vec<_> = (0..live * 4)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    seed ^ (seed >> 32)
                })
                .collect();
            let mut dst = vec![[0; TAU]; 135];
            fold.packed(&data, 4, &mut dst).unwrap();
            for (i, row) in dst.iter().enumerate() {
                for t in 0..TAU {
                    let want: i32 = (0..live)
                        .filter(|&a| data[a * 4 + i / 64] >> (i % 64) & 1 != 0)
                        .map(|a| i32::from(alpha[a][t]))
                        .sum();
                    assert_eq!(i32::from(row[t]), want);
                }
            }
        }
        let fold = IntegerFold::new(&challenges(1024)).unwrap();
        let mut z = [[0; TAU]; 1];
        fold.packed(&[!0; 256], 1, &mut z).unwrap();
        assert_eq!(z[0][0], i16::MIN);
        assert!(fold.packed(&[!0; 257], 1, &mut z).is_none());
        // Overflow in a padding bit must not affect a live wire.
        fold.packed(&[2; 1024], 1, &mut z).unwrap();
        assert_eq!(z[0], [0; TAU]);
    }

    #[test]
    fn unsigned_images_match_i64_across_chunk_boundaries() {
        if !native_m2_max() {
            return;
        }
        let width = B4_N * 3;
        for k in [1, 255, 256, 257, 1024] {
            let alpha = challenges(k);
            let x: Vec<_> = (0..2 * k * width)
                .map(|i| match i % 16 {
                    0 => u32::MAX,
                    1 => 0xffff,
                    2 => 0x8000_0000,
                    3 => 0x7fff_8000,
                    _ => (i as u32).wrapping_mul(0x9e3779b9),
                })
                .collect();
            let got = IntegerFold::new(&alpha).unwrap().images(&x, width);
            for (g, group) in x.chunks_exact(k * width).enumerate() {
                for t in 0..TAU {
                    let mut want = vec![0i64; width];
                    for (row, a) in group.chunks_exact(width).zip(&alpha) {
                        for (s, &v) in want.iter_mut().zip(row) {
                            *s += i64::from(v) * i64::from(a[t]);
                        }
                    }
                    assert_eq!(got.as_flattened()[(g * TAU + t) * width..][..width], want);
                }
            }
        }
    }
}

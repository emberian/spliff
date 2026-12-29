#![allow(dead_code)]
mod aligned;
pub mod hash;
pub mod ntt;
use aligned::AlignedBuf;
use ntt::{
    AjtaiKey, AjtaiKey7, AjtaiKey8, NttTables31, RankedAjtaiKey, RankedCommitment, P1, P2, RING_D,
};

unsafe fn import_key<const W: usize>(n: usize, a: *const u32) -> *mut RankedAjtaiKey<W> {
    if a.is_null() || n == 0 || n > (isize::MAX as usize) / (2 * W * size_of::<u32>()) {
        return std::ptr::null_mut();
    }
    let len = n * W;
    let mut k = RankedAjtaiKey {
        r_col: n,
        t1: NttTables31::new(P1),
        t2: NttTables31::new(P2),
        a_ntt1: AlignedBuf::new_zeroed(len),
        a_ntt2: AlignedBuf::new_zeroed(len),
    };
    k.a_ntt1.copy_from_slice(std::slice::from_raw_parts(a, len));
    k.a_ntt2
        .copy_from_slice(std::slice::from_raw_parts(a.add(len), len));
    Box::into_raw(Box::new(k))
}

unsafe fn write_columns<const W: usize>(v: &[RankedCommitment<W>], out: *mut u32) {
    for (i, c) in v.iter().enumerate() {
        let dst = out.add(i * 2 * W);
        std::ptr::copy_nonoverlapping(c.c1.as_ptr(), dst, W);
        std::ptr::copy_nonoverlapping(c.c2.as_ptr(), dst.add(W), W);
    }
}

// Use separate symbols for the wider profiles. The caller's allocation
// size and the key type must always agree with the selected rank.
macro_rules! export_profile {
    ($key:ty, $init:ident, $commit:ident, $folded:ident, $drop:ident) => {
        /// # Safety
        /// a contains two consecutive prime planes of n * rank * 256 words each.
        #[no_mangle]
        pub unsafe extern "C" fn $init(n: usize, a: *const u32) -> *mut $key {
            import_key(n, a)
        }

        /// # Safety
        /// w contains 256 columns of k.r_col * 8 packed words. out holds
        /// 256 disjoint columns of 2 * rank * 256 residues.
        #[no_mangle]
        pub unsafe extern "C" fn $commit(k: &$key, w: *const u32, out: *mut u32) {
            let m = k.r_col * (RING_D / 32);
            let v = k.commit_batch_neon(std::slice::from_raw_parts(w, m * 256), m, 256, 12);
            write_columns(&v, out);
        }

        /// # Safety
        /// w contains k.r_col * 256 rows of 18 contiguous signed entries.
        /// out holds 18 disjoint columns of 2 * rank * 256 residues.
        #[no_mangle]
        pub unsafe extern "C" fn $folded(k: &$key, w: *const i16, out: *mut u32) {
            let m = k.r_col * RING_D;
            let v = k.commit_i16_batch(std::slice::from_raw_parts(w, m * 18), m, 18, 12);
            write_columns(&v, out);
        }

        /// # Safety
        /// k is null or a live key from the matching initializer, released once.
        #[no_mangle]
        pub unsafe extern "C" fn $drop(k: *mut $key) {
            if !k.is_null() {
                drop(Box::from_raw(k));
            }
        }
    };
}

export_profile!(AjtaiKey, init_key, rust_commit, rust_folded, drop_key);
export_profile!(
    AjtaiKey7,
    init_key_7,
    rust_commit_7,
    rust_folded_7,
    drop_key_7
);
export_profile!(
    AjtaiKey8,
    init_key_8,
    rust_commit_8,
    rust_folded_8,
    drop_key_8
);

#[cfg(test)]
mod tests {
    use super::*;
    use hash::Hash;

    #[test]
    fn framing_and_seek() {
        let mut h = Hash::new(b"example");
        h.bind_blob(&[7; 65537]);
        let mut bytes = [0; 100];
        h.get(0, &mut bytes);
        // C++ bindBlob("example", [7; 65537]) spans two indexed chunks.
        let hex: String = bytes[..32].iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "71e5a049a90e07d92c73ab2e6216345239d0022d8bf11f5140c2cee0a587f16b"
        );
        let mut other = Hash::new(b"example\0");
        other.bind_blob(&[7; 65537]);
        let mut part = [0; 32];
        other.get(63, &mut part);
        assert_eq!(part, bytes[63..95]);
        other.bind_blob(&[]);
        other.get(63, &mut part);
        assert_ne!(part, bytes[63..95]);
    }

    #[test]
    fn ntt_key_matches_scalar_horner() {
        // At index 67 the 1023rd masked word is >= P2. Its replacement
        // must be read from the following XOF block.
        let k = AjtaiKey::expand_from_seed(b"key", 64);
        for (idx, p, table, key) in [(15, P1, &k.t1, &k.a_ntt1), (67, P2, &k.t2, &k.a_ntt2)] {
            let mut h = Hash::new(b"key");
            h.put_u32(idx);
            let mut buf = [0; 8192];
            h.get(0, &mut buf);
            if idx == 67 {
                let rejected = u32::from_le_bytes(buf[4088..4092].try_into().unwrap());
                assert!((rejected & 0x7fff_ffff) >= p);
            }
            let coeff: Vec<_> = buf
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()) & 0x7fffffff)
                .filter(|&x| x < p)
                .take(1024)
                .collect();
            for i in 0..1024 {
                let root = ntt::mod_pow(
                    table.zeta[128] as u64,
                    1 + 2 * (i as u8).reverse_bits() as u64,
                    p as u64,
                );
                let a = i / 256 * 256;
                let val = coeff[a..a + 256]
                    .iter()
                    .rev()
                    .fold(0, |acc, &x| (acc * root + x as u64) % p as u64);
                assert_eq!(key[(idx as usize % 64) * 1024 + i], val as u32);
            }
        }
    }

    #[test]
    fn folded_row_major_ffi() {
        let k = AjtaiKey::expand_from_seed(b"test-key", 5);
        let w: Vec<i16> = (0..5 * 256 * 18)
            .map(|i| ((i * 131) % 65025 - 32512) as i16)
            .collect();
        let mut got = vec![0; 18 * 2048];
        unsafe {
            rust_folded(&k, w.as_ptr(), got.as_mut_ptr());
            drop_key(std::ptr::null_mut());
        }
        for j in 0..18 {
            let col: Vec<i128> = w.chunks_exact(18).map(|row| row[j] as i128).collect();
            let cm = k.commit_i128_col_prefix(&col, 5);
            let out = &got[j * 2048..][..2048];
            assert_eq!(out[..1024], cm.c1);
            assert_eq!(out[1024..], cm.c2);
        }
    }

    #[test]
    fn ranked_ffi_strides() {
        macro_rules! check {
            ($key:ty, $init:ident, $commit:ident, $folded:ident, $drop:ident) => {{
                let k = <$key>::expand_from_seed(b"abi", 1);
                let width = k.a_ntt1.len();
                let a = [&k.a_ntt1[..], &k.a_ntt2[..]].concat();
                let mut bits = vec![0u32; 256 * 8];
                bits[255 * 8] = 1;
                let mut folded = vec![0i16; 18 * RING_D];
                folded[17] = 1;
                let mut got = vec![u32::MAX; 256 * 2 * width + 1];
                unsafe {
                    let raw = $init(1, a.as_ptr());
                    assert!(!raw.is_null());
                    $commit(&*raw, bits.as_ptr(), got.as_mut_ptr());
                    assert_eq!(&got[255 * 2 * width..256 * 2 * width], &a);
                    assert_eq!(got[256 * 2 * width], u32::MAX);
                    $folded(&*raw, folded.as_ptr(), got.as_mut_ptr());
                    assert_eq!(&got[17 * 2 * width..18 * 2 * width], &a);
                    assert!(got[..17 * 2 * width].iter().all(|&v| v == 0));
                    $drop(raw);
                }
            }};
        }
        check!(
            AjtaiKey7,
            init_key_7,
            rust_commit_7,
            rust_folded_7,
            drop_key_7
        );
        check!(
            AjtaiKey8,
            init_key_8,
            rust_commit_8,
            rust_folded_8,
            drop_key_8
        );
    }

    #[test]
    #[should_panic(expected = "page alignment overflow")]
    fn alignment_overflow() {
        let _ = AlignedBuf::<u8>::new_zeroed(usize::MAX);
    }
}

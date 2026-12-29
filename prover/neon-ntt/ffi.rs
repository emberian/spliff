#![allow(dead_code)]
mod aligned;
pub mod hash;
pub mod ntt;
use aligned::AlignedBuf;
use ntt::{AjtaiKey, NttTables31, P1, P2};
#[no_mangle]
pub unsafe extern "C" fn init_key(n: usize, a: *const u32) -> *mut AjtaiKey {
    if a.is_null() || n == 0 || n > (isize::MAX as usize) / (2048 * 4) {
        return std::ptr::null_mut();
    }
    let mut k = AjtaiKey {
        r_col: n,
        t1: NttTables31::new(P1),
        t2: NttTables31::new(P2),
        a_ntt1: AlignedBuf::new_zeroed(n * 1024),
        a_ntt2: AlignedBuf::new_zeroed(n * 1024),
    };
    k.a_ntt1
        .copy_from_slice(std::slice::from_raw_parts(a, n * 1024));
    k.a_ntt2
        .copy_from_slice(std::slice::from_raw_parts(a.add(n * 1024), n * 1024));
    Box::into_raw(Box::new(k))
}
#[no_mangle]
pub unsafe extern "C" fn rust_commit(k: &AjtaiKey, w: *const u32, out: *mut u32) {
    let m = k.r_col * 8;
    let v = k.commit_batch_neon(std::slice::from_raw_parts(w, m * 256), m, 256, 12);
    for (i, c) in v.iter().enumerate() {
        std::ptr::copy_nonoverlapping(c.c1.as_ptr(), out.add(i * 2048), 1024);
        std::ptr::copy_nonoverlapping(c.c2.as_ptr(), out.add(i * 2048 + 1024), 1024);
    }
}
#[no_mangle]
pub unsafe extern "C" fn drop_key(k: *mut AjtaiKey) {
    if !k.is_null() {
        drop(Box::from_raw(k));
    }
}
/// # Safety
/// `w` must have k.r_col * 256 rows of 18 contiguous signed entries.
/// `out` must be disjoint writable storage for 18 * 2048 residues.
#[no_mangle]
pub unsafe extern "C" fn rust_folded(k: &AjtaiKey, w: *const i16, out: *mut u32) {
    let m = k.r_col * 256;
    let v = k.commit_i16_batch(std::slice::from_raw_parts(w, m * 18), m, 18, 12);
    for (i, c) in v.iter().enumerate() {
        std::ptr::copy_nonoverlapping(c.c1.as_ptr(), out.add(i * 2048), 1024);
        std::ptr::copy_nonoverlapping(c.c2.as_ptr(), out.add(i * 2048 + 1024), 1024);
    }
}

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
    #[should_panic(expected = "page alignment overflow")]
    fn alignment_overflow() {
        let _ = AlignedBuf::<u8>::new_zeroed(usize::MAX);
    }
}

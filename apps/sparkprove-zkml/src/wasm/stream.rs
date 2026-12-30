//! StreamMatrix36::expand_poly in the native slot order. Like the AES-NI
//! shim, XOR the round key *before* SubBytes and ShiftRows. These tables
//! are used only for public model preparation.
const fn xtime(x: u8) -> u8 {
    (x << 1) ^ ((x >> 7) * 0x1b)
}
const fn sbox(x: u8) -> u8 {
    let mut a = x;
    let mut y = 1;
    let mut e = 254;
    while e > 0 {
        if e & 1 != 0 {
            y = product(y, a)
        }
        a = product(a, a);
        e >>= 1;
    }
    y ^ y.rotate_left(1) ^ y.rotate_left(2) ^ y.rotate_left(3) ^ y.rotate_left(4) ^ 0x63
}
const fn product(mut a: u8, mut b: u8) -> u8 {
    let mut v = 0;
    while b != 0 {
        if b & 1 != 0 {
            v ^= a
        }
        b >>= 1;
        a = xtime(a);
    }
    v
}
static ROUND: [u32; 256] = {
    let mut r = [0; 256];
    let mut i = 0;
    while i < 256 {
        let a = sbox(i as u8);
        r[i] = u32::from_le_bytes([xtime(a), a, a, xtime(a) ^ a]);
        i += 1;
    }
    r
};
struct Stream([[u32; 4]; 11]);
impl Stream {
    fn new(id: u32) -> Self {
        let seed = blake3::Hasher::new()
            .update(b"sparkprove/r36/matrix/v4\0")
            .update(&id.to_le_bytes())
            .finalize();
        let mut key = [0; 176];
        blake3::Hasher::new()
            .update(b"spliff/aes_rk/v2\0")
            .update(seed.as_bytes())
            .finalize_xof()
            .fill(&mut key);
        Self(unsafe { std::mem::transmute::<[u8; 176], [[u32; 4]; 11]>(key) })
    }
    #[inline]
    fn block(&self, ctr: u32, k: u32) -> [u64; 2] {
        let mut a = [ctr, 0, 0x5233364d, k];
        for key in &self.0[..9] {
            let b: [u32; 4] = std::array::from_fn(|i| a[i] ^ key[i]);
            a = std::array::from_fn(|i| {
                ROUND[(b[i] & 255) as usize]
                    ^ ROUND[((b[(i + 1) & 3] >> 8) & 255) as usize].rotate_left(8)
                    ^ ROUND[((b[(i + 2) & 3] >> 16) & 255) as usize].rotate_left(16)
                    ^ ROUND[(b[(i + 3) & 3] >> 24) as usize].rotate_left(24)
            });
        }
        let b: [u32; 4] = std::array::from_fn(|i| a[i] ^ self.0[9][i]);
        a = std::array::from_fn(|i| {
            let byte = |j: usize| (ROUND[((b[(i + j) & 3] >> (8 * j)) & 255) as usize] >> 8) as u8;
            u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]) ^ self.0[10][i]
        });
        [
            a[0] as u64 | ((a[1] as u64) << 32),
            a[2] as u64 | ((a[3] as u64) << 32),
        ]
    }
}
pub fn expand(id: usize, rank: usize, first: usize, end: usize, mut emit: impl FnMut([u64; 8])) {
    let mut aes = Stream::new((id + 4096 * (first / 2048)) as u32);
    for r in first..end {
        if r != first && r % 2048 == 0 {
            aes = Stream::new((id + 4096 * (r / 2048)) as u32)
        }
        for k in 0..rank {
            let mut ctr = (r % 2048 * 64) as u32;
            let mut slot = [0; 8];
            let mut j = 0;
            while j < 64 {
                for v in aes.block(ctr, k as u32) {
                    let x = v & ((1 << 36) - 1);
                    if x < super::q36::Q {
                        slot[j % 8] = x;
                        j += 1;
                        if j % 8 == 0 {
                            emit(slot)
                        }
                        if j == 64 {
                            break;
                        }
                    }
                }
                ctr += 1;
            }
        }
    }
}

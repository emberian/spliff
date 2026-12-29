//! ABI of the bundled blake3.h. All state and XOF operations are performed by C.
use std::{ffi::c_void, mem::MaybeUninit};

#[repr(C)]
struct Chunk {
    cv: [u32; 8],
    counter: u64,
    buf: [u8; 64],
    buf_len: u8,
    blocks: u8,
    flags: u8,
}

#[repr(C)]
struct Hasher {
    key: [u32; 8],
    chunk: Chunk,
    stack_len: u8,
    stack: [u8; 55 * 32],
}

extern "C" {
    fn blake3_hasher_init(h: *mut Hasher);
    fn blake3_hasher_update(h: *mut Hasher, input: *const c_void, len: usize);
    fn blake3_hasher_finalize_seek(h: *const Hasher, offset: u64, out: *mut u8, len: usize);
}

pub struct Hash(Hasher);

impl Hash {
    pub fn new(domain: &[u8]) -> Self {
        let domain = domain.strip_suffix(&[0]).unwrap_or(domain);
        assert!(!domain.contains(&0), "embedded NUL in domain");
        let mut state = MaybeUninit::zeroed();
        let mut hash = unsafe {
            blake3_hasher_init(state.as_mut_ptr());
            Self(state.assume_init())
        };
        hash.bytes(domain);
        hash.bytes(&[0]);
        hash
    }

    fn bytes(&mut self, data: &[u8]) {
        unsafe { blake3_hasher_update(&mut self.0, data.as_ptr().cast(), data.len()) };
    }

    // Fixed-width fields have no additional length, as in the native B4 key.
    pub fn put_u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn bind_blob(&mut self, data: &[u8]) {
        self.bytes(&(data.len() as u64).to_le_bytes());
        for (index, block) in data.chunks(65536).enumerate() {
            let mut h = Hash::new(b"spliff/blob/v1");
            h.put_u32(index.try_into().expect("too many chunks"));
            h.bytes(block);
            let mut digest = [0; 32];
            h.get(0, &mut digest);
            self.bytes(&digest);
        }
    }

    pub fn get(&self, offset: u64, out: &mut [u8]) {
        unsafe { blake3_hasher_finalize_seek(&self.0, offset, out.as_mut_ptr(), out.len()) };
    }
}

//! PM60 weight setup, local trace checks and a separate folded-vector opening.
#[allow(dead_code)]
#[path = "../qwen4/descriptor.rs"]
pub mod descriptor;
#[cfg(not(target_arch = "wasm32"))]
pub mod integer;
pub mod model;
#[cfg(not(target_arch = "wasm32"))]
pub mod online;
pub mod ring;
#[cfg(not(target_arch = "wasm32"))]
pub mod setup;
pub mod terminal;
#[cfg(target_arch = "wasm32")]
mod wasm;

pub type Digest = [u8; 32];
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub fn hash(label: &str, parts: &[&[u8]]) -> Digest {
    let mut h = blake3::Hasher::new_derive_key("Q4/native-int4/PM60/v1");
    h.update(label.as_bytes()).update(&[0]);
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes()).update(p);
    }
    *h.finalize().as_bytes()
}
pub fn request(bytes: &[u8]) -> Result<[u32; 64]> {
    if bytes.len() != 272
        || &bytes[..8] != b"SPREQ001"
        || bytes[8..12] != 48u32.to_le_bytes()
        || bytes[204..208] != 16u32.to_le_bytes()
    {
        return Err("expected SPREQ001, 48+16 tokens".into());
    }
    let ids = std::array::from_fn(|i| {
        let j = 12 + 4 * i + 4 * usize::from(i >= 48);
        u32::from_le_bytes(bytes[j..j + 4].try_into().unwrap())
    });
    if ids.iter().any(|&i| i >= 248320) {
        return Err("token outside vocabulary".into());
    }
    Ok(ids)
}
#[cfg(not(target_arch = "wasm32"))]
pub fn entropy() -> Result<Digest> {
    use std::io::Read;
    let mut d = [0; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut d)?;
    Ok(d)
}

#[cfg(not(target_arch = "wasm32"))]
mod checkpoint;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod examples;

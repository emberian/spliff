//! One-pass tensor setup. Each worker keeps one expanded short block.
//! The key and index are shared. Scales and other opaque parameters are
//! committed byte for byte, as signed octets.
use crate::{descriptor::Part, model::*, ring::*, Result};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
};

pub fn unpack(raw: &[u8], bits: usize) -> Vec<i8> {
    if bits == 8 {
        return raw.iter().map(|&v| v as i8).collect();
    }
    assert_eq!(bits, 4);
    raw.iter()
        .flat_map(|&v| [((v << 4) as i8) >> 4, (v as i8) >> 4])
        .collect()
}
fn block_key() -> Vec<Ring> {
    let mut h = blake3::Hasher::new();
    h.update(b"SPLIFF-PM60/v1/block-key\0").update(&[0; 32]);
    let mut r = h.finalize_xof();
    expand(&mut r, RANK * L)
}

// Evaluate each degree-seven slot at -7,...,7 for a degree-14 product.
const F: usize = 120;
fn evaluate(mut x: Ring, out: &mut [u64], stride: usize) {
    transform(&mut x, false);
    for s in 0..8 {
        for k in 0..15 {
            let mut y = x[8 * s + 7] as i128;
            for i in (0..7).rev() {
                y = y * (k as i128 - 7) + x[8 * s + i] as i128
            }
            out[(15 * s + k) * stride] = signed(y);
        }
    }
}
// Interpolation is constructed column by column and consumed by row.
#[allow(clippy::needless_range_loop)]
fn inverse() -> [[[u64; 15]; 8]; 8] {
    let mut interp = [[[0; 15]; 8]; 8];
    for k in 0..15 {
        let mut p = [0; 15];
        p[0] = 1;
        let mut deg = 0;
        let mut den = 1;
        for j in 0..15 {
            if j == k {
                continue;
            }
            deg += 1;
            for i in (0..=deg).rev() {
                p[i] = sub(
                    if i == 0 { 0 } else { p[i - 1] },
                    mul(p[i], signed(j as i128 - 7)),
                );
            }
            den = mul(den, signed(k as i128 - j as i128));
        }
        let scale = pow(den, P - 2);
        for s in 0..8 {
            for i in 0..8 {
                let hi = if i == 7 { 0 } else { mul(OMEGA[s], p[i + 8]) };
                interp[s][i][k] = mul(add(p[i], hi), scale);
            }
        }
    }
    interp
}

// 52+8-bit split of each operand. At L=1024 the middle limb has
// at most 3072 terms below 2^52. Recombine 2^104 as 399 * 2^44.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512ifma"))]
fn dot(x: &[u64], y: &[u64]) -> u64 {
    use std::arch::x86_64::*;
    assert_eq!((x.len(), y.len()), (L, L));
    // SAFETY: the compile-time CPU feature enables IFMA, and each
    // unaligned load reads eight elements from a full block.
    unsafe {
        let mut lo = _mm512_setzero_si512();
        let mut mid = lo;
        let mut hi = lo;
        for j in (0..L).step_by(8) {
            let a = _mm512_loadu_si512(x.as_ptr().add(j).cast());
            let b = _mm512_loadu_si512(y.as_ptr().add(j).cast());
            let u = _mm512_srli_epi64::<52>(a);
            let v = _mm512_srli_epi64::<52>(b);
            lo = _mm512_madd52lo_epu64(lo, a, b);
            mid = _mm512_madd52hi_epu64(mid, a, b);
            mid = _mm512_madd52lo_epu64(mid, a, v);
            mid = _mm512_madd52lo_epu64(mid, u, b);
            hi = _mm512_madd52hi_epu64(hi, a, v);
            hi = _mm512_madd52hi_epu64(hi, u, b);
            hi = _mm512_madd52lo_epu64(hi, u, v);
        }
        let sum = |x| _mm512_reduce_add_epi64(x) as u64 as u128;
        red(sum(lo) + (sum(mid) << 52) + ((399 * sum(hi)) << 44))
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512ifma")))]
fn dot(x: &[u64], y: &[u64]) -> u64 {
    let mut total = 0u128;
    for (a, b) in x.chunks_exact(128).zip(y.chunks_exact(128)) {
        let t = a
            .iter()
            .zip(b)
            .fold(0u128, |t, (&v, &w)| t + v as u128 * w as u128);
        total += red(t) as u128;
    }
    red(total)
}
pub struct Key {
    a: Vec<u64>,
    interp: [[[u64; 15]; 8]; 8],
}
impl Default for Key {
    fn default() -> Self {
        Self::new()
    }
}
impl Key {
    pub fn new() -> Self {
        let key = block_key();
        let mut a = vec![0; F * RANK * L];
        for (i, &r) in key.iter().enumerate() {
            evaluate(r, &mut a[i..], L * RANK)
        }
        Self {
            a,
            interp: inverse(),
        }
    }
    pub fn commit(&self, w: &[i8]) -> Vec<Ring> {
        assert!(w.len() <= H);
        let mut v = vec![0; F * L];
        for (i, r) in w.chunks(D).enumerate() {
            let mut x = [0; D];
            for (d, &b) in x.iter_mut().zip(r) {
                *d = if b < 0 {
                    (P as i64 + b as i64) as u64
                } else {
                    b as u64
                }
            }
            evaluate(x, &mut v[i..], L);
        }
        let mut tmp = [[0; F]; RANK];
        for (f, row) in v.chunks_exact(L).enumerate() {
            for (i, t) in tmp.iter_mut().enumerate() {
                let j = (f * RANK + i) * L;
                t[f] = dot(row, &self.a[j..j + L]);
            }
        }
        tmp.iter()
            .map(|t| {
                let mut y = [0; D];
                for (s, points) in t.chunks_exact(15).enumerate() {
                    for (j, coeff) in self.interp[s].iter().enumerate() {
                        y[8 * s + j] = red(points
                            .iter()
                            .zip(coeff)
                            .map(|(&u, &v)| u as u128 * v as u128)
                            .sum())
                    }
                }
                transform(&mut y, true);
                y
            })
            .collect()
    }
}

// Independent signed-byte-plane kernel. A coefficient is the sum of
// eight radix-256 products. Each exact i32 dot has <=65536 terms.
fn byte_planes(key: &[Ring], w: &[i8]) -> Vec<Ring> {
    assert!(w.len() <= H);
    key.par_chunks_exact(L)
        .map(|row| {
            let mut acc = [[0i32; D]; 8];
            for (r, chunk) in row.iter().zip(w.chunks(D)) {
                for (k, &x) in r.iter().enumerate() {
                    let mut carry = x;
                    for plane in &mut acc {
                        let a = carry as i8 as i32;
                        carry = ((carry as i64 - a as i64) >> 8) as u64;
                        for (j, &z) in chunk.iter().enumerate() {
                            plane[(j + k) % D] += if j + k < D { a } else { -a } * z as i32;
                        }
                    }
                    debug_assert_eq!(carry, 0)
                }
            }
            std::array::from_fn(|i| {
                signed(acc.iter().rev().fold(0i128, |a, d| a * 256 + d[i] as i128))
            })
        })
        .collect()
}

#[derive(Default)]
pub struct Counts {
    pub bytes: u64,
    pub w4: u64,
    pub w8: u64,
    pub blocks: u64,
    pub old: u64,
}
pub fn counts(scope: Scope) -> Counts {
    let mut c = Counts::default();
    for p in scope.parts() {
        let n = experts(&p);
        let b = (p.bytes / n * (8 / bits(&p))).div_ceil(H) * n;
        if bits(&p) == 4 {
            c.w4 += b as u64
        } else {
            c.w8 += b as u64
        }
        c.bytes += p.bytes as u64;
    }
    c.blocks = c.w4 + c.w8;
    c.old = c.bytes.div_ceil(1 << 21) * 256;
    c
}
fn check_scale(p: &Part, data: &[u8]) -> Result<()> {
    if p.name.ends_with(".scale")
        && data.chunks_exact(4).any(|b| {
            let x = f32::from_le_bytes(b.try_into().unwrap());
            !x.is_finite() || x <= 0.
        })
    {
        return Err(format!("invalid scales in {}", p.name).into());
    }
    Ok(())
}
pub const PACKET: &[u8] = include_bytes!("../../results/qwen4_35b_packet/qwen4_35b_64tok.req");

/// Allow the slice benchmark to gather directly from an existing checkpoint.
/// The order includes duplicates and follows the pinned packet.
pub fn gather_rows(dir: &Path, name: &str) -> Result<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let (tensor, width) = match name {
        "rows" => ("embed_tokens.weight", 2048),
        "rows.scale" => ("embed_tokens.weight.scale", 4),
        _ => return Err("expected slice embedding tensor".into()),
    };
    let f = File::open(dir.join(tensor))?;
    let mut rows = vec![0; 64 * width];
    for (dst, id) in rows.chunks_exact_mut(width).zip(crate::request(PACKET)?) {
        f.read_exact_at(dst, id as u64 * width as u64)?;
    }
    Ok(rows)
}

pub fn run(scope: Scope, path: &Path) -> Result<Catalog> {
    let checkpoint = crate::checkpoint::Checkpoint::detect(path, scope)?;
    let mut scales = Vec::new();
    let byte_mode = match std::env::var("Q4_PM60_BACKEND").as_deref() {
        Ok("byte-planes") => true,
        Ok("slots") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("Q4_PM60_BACKEND expects slots or byte-planes".into()),
    };
    let key = (!byte_mode).then(Key::new);
    let planes = byte_mode.then(block_key);
    let mut stream: Option<Box<dyn Read>> = if path == Path::new("-") {
        Some(Box::new(io::stdin().lock()))
    } else if path.is_file() {
        Some(Box::new(File::open(path)?))
    } else {
        None
    };
    let mut records = vec![];
    for p in scope.parts() {
        let mut file;
        let mut cursor;
        let scale = p.name.ends_with(".scale");
        let mut reader: Option<&mut dyn Read> = if let Some(s) = stream.as_mut() {
            Some(s.as_mut())
        } else if scope == Scope::Layer31
            && p.name.starts_with("rows")
            && !path.join(&p.name).exists()
        {
            cursor = std::io::Cursor::new(gather_rows(path, &p.name)?);
            Some(&mut cursor)
        } else if checkpoint.is_some() {
            if scale {
                if scales.len() != p.bytes {
                    return Err("scale stream length".into());
                }
                cursor = std::io::Cursor::new(std::mem::take(&mut scales));
                Some(&mut cursor)
            } else {
                None
            }
        } else {
            file = File::open(path.join(&p.name))?;
            if file.metadata()?.len() != p.bytes as u64 {
                return Err(format!("wrong length for {}", p.name).into());
            }
            Some(&mut file)
        };
        let n = experts(&p);
        let size = p.bytes / n;
        let width = bits(&p);
        let packed = H * width / 8;
        let mut rs = Vec::with_capacity(n);
        for e in 0..n {
            let mut content = blake3::Hasher::new();
            let mut image = blake3::Hasher::new_derive_key("Q4/PM60/blocks/v1");
            image
                .update(&[width as u8])
                .update(&(size as u64).to_le_bytes());
            let mut left = size;
            while left != 0 {
                let len = left.min(256 * packed);
                let buf = if let Some(reader) = reader.as_mut() {
                    let mut buf = vec![0; len];
                    reader.read_exact(&mut buf)?;
                    buf
                } else {
                    checkpoint.as_ref().unwrap().read_rows(
                        &p.name,
                        e * size + size - left,
                        len,
                        &mut scales,
                    )?
                };
                check_scale(&p, &buf)?;
                left -= buf.len();
                content.update(&buf);
                let images: Vec<_> = buf
                    .par_chunks(packed)
                    .map(|b| {
                        let w = unpack(b, width);
                        let norm2 = w.iter().map(|&x| i64::from(x).pow(2)).sum::<i64>();
                        assert!(norm2 <= ((1i64 << (width - 1)).pow(2) * H as i64));
                        let mut h = blake3::Hasher::new_derive_key("Q4/PM60/short/v1");
                        let cm = match &key {
                            Some(k) => k.commit(&w),
                            None => byte_planes(planes.as_ref().unwrap(), &w),
                        };
                        h.update(&norm2.to_le_bytes()).update(&encode(&cm));
                        h.finalize()
                    })
                    .collect();
                for v in images {
                    image.update(v.as_bytes());
                }
            }
            rs.push([*content.finalize().as_bytes(), *image.finalize().as_bytes()]);
        }
        records.push(rs);
    }
    if let Some(mut s) = stream {
        if s.read(&mut [0])? != 0 {
            return Err("extra bytes after last tensor".into());
        }
    }
    Ok(Catalog { scope, records })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn endpoints_and_partial_ring() {
        assert_eq!(unpack(&[0x78, 0xf0, 0x8f], 4), [-8, 7, 0, -1, -1, -8]);
        assert_eq!(unpack(&[0x80, 127], 8), [-128, 127]);
        let k = Key::new();
        let w: Vec<i8> = (0..137).map(|i| (i * 41 + 128) as i8).collect();
        assert_eq!(k.commit(&w), byte_planes(&block_key(), &w));
        let c = counts(Scope::Full);
        assert_eq!(c.bytes, 29950207672);
        assert_eq!(c.old, 3656192);
        assert!(4 * c.blocks <= c.old);
    }
    #[test]
    fn full_width_ring_reference() {
        let w: Vec<i8> = (0..H)
            .map(|i| if i % 2 == 0 { -128 } else { 127 })
            .collect();
        let y = Key::new().commit(&w);
        let key = block_key();
        for i in [0, 19] {
            for j in [0, 32, 63] {
                let mut z = 0i128;
                for (r, &v) in w.iter().enumerate() {
                    let a = key[i * L + r / D][(j + D - r % D) % D];
                    z += a as i128 * v as i128 * if r % D <= j { 1 } else { -1 };
                }
                assert_eq!(y[i][j], signed(z));
            }
        }
    }
}

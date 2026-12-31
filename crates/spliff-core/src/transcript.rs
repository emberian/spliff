//! Domain-separated BLAKE3 Fiat-Shamir transcript & deterministic XOF challenge draws.

use crate::field::{Slot8, E4, P60, PM60_D};

pub const BEGIN_DOMAIN: [u8; 32] = *b"spliff/pm60/begin/v2............";
pub const NONCE_DOMAIN: [u8; 32] = *b"spliff/pm60/nonce/v2............";
pub const CASCADE_DOMAIN: [u8; 32] = *b"spliff/pm60/cascade/v2..........";

#[derive(Clone)]
pub struct Transcript {
    hasher: blake3::Hasher,
    #[cfg(feature = "std")]
    frames: Option<alloc::vec::Vec<u8>>,
}

impl Transcript {
    pub fn new(domain: &[u8; 32], vk_digest: &[u8; 32]) -> Self {
        let mut hasher = blake3::Hasher::new_keyed(domain);
        hasher.update(b"SPLIFF-PM60-V2");
        hasher.update(vk_digest);
        Self {
            hasher,
            #[cfg(feature = "std")]
            frames: None,
        }
    }

    /// Capture the exact framed suffix for a fixed, public link transcript.
    /// The caller starts recording after absorbing the direct commitment.
    #[cfg(feature = "std")]
    pub fn record_suffix(
        &mut self,
        f: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<alloc::vec::Vec<u8>> {
        self.frames = Some(alloc::vec::Vec::new());
        let result = f(self);
        let frames = self.frames.take();
        result.and(frames)
    }

    #[inline]
    fn write(&mut self, data: &[u8]) {
        self.hasher.update(data);
        #[cfg(feature = "std")]
        if let Some(bytes) = self.frames.as_mut() {
            bytes.extend_from_slice(data);
        }
    }

    pub fn cascade() -> Self {
        Self::new(&CASCADE_DOMAIN, &[0; 32])
    }

    // All lengths are byte counts, independent of the target word size.
    #[inline]
    fn frame(&mut self, kind: u8, label: &[u8], n: usize) {
        // A single hasher update covers the protocol's short labels.
        let mut header = [0; 9 + 32 + 8];
        header[0] = kind;
        header[1..9].copy_from_slice(&(label.len() as u64).to_le_bytes());
        let count = (n as u64).to_le_bytes();
        if label.len() <= 32 {
            let end = 9 + label.len();
            header[9..end].copy_from_slice(label);
            header[end..end + 8].copy_from_slice(&count);
            self.write(&header[..end + 8]);
        } else {
            self.write(&header[..9]);
            self.write(label);
            self.write(&count);
        }
    }

    #[inline]
    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.frame(1, label, data.len());
        self.write(data);
    }

    #[inline]
    pub fn absorb_u64(&mut self, v: u64) {
        self.frame(2, &[], 8);
        self.write(&v.to_le_bytes());
    }

    #[inline]
    pub fn absorb_slot8(&mut self, s: &Slot8) {
        self.absorb_words(3, &[], &s.0);
    }

    #[inline]
    pub fn absorb_e4(&mut self, e: &E4) {
        self.absorb_words(7, &[], &e.0);
    }

    pub fn draw_e4(&mut self, tag: &[u8]) -> E4 {
        E4(self.draw_limbs(tag))
    }

    pub fn squeeze_digest(&mut self, tag: &[u8]) -> [u8; 32] {
        self.frame(5, tag, 32);
        let d = *self.hasher.finalize().as_bytes();
        self.frame(6, &[], d.len());
        self.write(&d);
        d
    }

    pub fn draw_u64_p60(&mut self, tag: &[u8]) -> u64 {
        self.draw_limbs::<1>(tag)[0]
    }

    pub fn draw_slot8(&mut self, tag: &[u8]) -> Slot8 {
        Slot8(self.draw_limbs(tag))
    }

    fn draw_limbs<const N: usize>(&mut self, tag: &[u8]) -> [u64; N] {
        let seed = self.squeeze_digest(tag);
        let mut xof = blake3::Hasher::new_keyed(&seed).finalize_xof();
        let mut out = [0u64; N];
        let mut i = 0;
        // Read each XOF block once. Rejection still consumes consecutive
        // little-endian words, and the reader is local to this challenge.
        loop {
            let mut buf = [0u8; 64];
            xof.fill(&mut buf);
            for &word in buf.as_chunks::<8>().0 {
                let w = u64::from_le_bytes(word) & ((1u64 << 60) - 1);
                if w < P60 {
                    out[i] = w;
                    i += 1;
                    if i == out.len() {
                        return out;
                    }
                }
            }
        }
    }

    /// Nonzero quinary unit challenge `c ∈ {-2, -1, 0, 1, 2}^64 \ {0}` (`||c||_∞ <= 2 <= 63`).
    pub fn draw_quinary_unit(digest: &[u8; 32]) -> [i8; PM60_D] {
        let mut xof = blake3::Hasher::new_keyed(digest).finalize_xof();
        loop {
            let mut c = [0i8; PM60_D];
            let mut nonzero = false;
            let mut i = 0;
            while i < PM60_D {
                let mut bytes = [0; 64];
                xof.fill(&mut bytes);
                for b in bytes {
                    if b >= 250 {
                        continue;
                    }
                    let v = (b % 5) as i8 - 2;
                    if v != 0 {
                        nonzero = true;
                    }
                    c[i] = v;
                    i += 1;
                    if i == PM60_D {
                        break;
                    }
                }
            }
            if nonzero {
                return c;
            }
        }
    }

    pub fn absorb_rings(&mut self, label: &[u8], rings: &[crate::Ring60]) {
        self.absorb_words(4, label, rings.as_flattened());
    }

    #[inline]
    fn absorb_words(&mut self, kind: u8, label: &[u8], words: &[u64]) {
        let n = core::mem::size_of_val(words);
        self.frame(kind, label, n);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: u64s have no padding and this view borrows exactly
            // the initialized bytes of words for the duration of update.
            let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), n) };
            self.write(bytes);
        }
        #[cfg(target_endian = "big")]
        for w in words {
            self.write(&w.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_frames_match_little_endian_stream() {
        let mut tr = Transcript::cascade();
        let mut reference = tr.clone();
        let slot = Slot8(core::array::from_fn(|j| P60 - 1 - j as u64));
        let e = E4([1, 2, 3, 4]);
        let rings = [[P60 - 2; 64]; 2];
        tr.absorb_slot8(&slot);
        tr.absorb_e4(&e);
        tr.absorb_rings(b"r", &rings);
        tr.absorb_rings(&[1; 32], &rings);
        tr.absorb_rings(&[2; 33], &rings);
        for (kind, label, words) in [
            (3, &b""[..], &slot.0[..]),
            (7, &b""[..], &e.0[..]),
            (4, &b"r"[..], rings.as_flattened()),
            (4, &[1; 32][..], rings.as_flattened()),
            (4, &[2; 33][..], rings.as_flattened()),
        ] {
            reference.hasher.update(&[kind]);
            reference.hasher.update(&(label.len() as u64).to_le_bytes());
            reference.hasher.update(label);
            reference
                .hasher
                .update(&(8 * words.len() as u64).to_le_bytes());
            for x in words {
                reference.hasher.update(&x.to_le_bytes());
            }
        }
        assert_eq!(tr.hasher.finalize(), reference.hasher.finalize());
    }

    #[test]
    fn extension_draws_follow_the_scalar_xof_stream() {
        let mut tr = Transcript::new(&BEGIN_DOMAIN, &[42; 32]);
        for _ in 0..16 {
            let mut one = tr.clone();
            let mut four = tr.clone();
            let mut eight = tr.clone();
            let seed = tr.squeeze_digest(b"point");
            let mut xof = blake3::Hasher::new_keyed(&seed).finalize_xof();
            let words: [u64; 8] = core::array::from_fn(|_| loop {
                let mut buf = [0; 8];
                xof.fill(&mut buf);
                let w = u64::from_le_bytes(buf) & ((1 << 60) - 1);
                if w < P60 {
                    break w;
                }
            });
            assert_eq!(one.draw_u64_p60(b"point"), words[0]);
            assert_eq!(four.draw_e4(b"point").0, words[..4]);
            assert_eq!(eight.draw_slot8(b"point").0, words);
            let next = tr.squeeze_digest(b"next");
            assert_eq!(one.squeeze_digest(b"next"), next);
            assert_eq!(four.squeeze_digest(b"next"), next);
            assert_eq!(eight.squeeze_digest(b"next"), next);
        }
    }

    #[test]
    fn typed_prefixes_and_domains() {
        let digest = |domain: &[u8; 32], write: fn(&mut Transcript)| {
            let mut t = Transcript::new(domain, &[0; 32]);
            write(&mut t);
            t.squeeze_digest(b"end")
        };
        let d = digest(&BEGIN_DOMAIN, |_| {});
        assert_ne!(d, digest(&NONCE_DOMAIN, |_| {}));
        assert_ne!(d, digest(&CASCADE_DOMAIN, |_| {}));
        assert_ne!(
            digest(&BEGIN_DOMAIN, |t| t.absorb_bytes(b"x", &[0; 512])),
            digest(&BEGIN_DOMAIN, |t| t.absorb_rings(b"x", &[[0; 64]]))
        );
        assert_ne!(
            digest(&BEGIN_DOMAIN, |t| t.absorb_slot8(&Slot8::ZERO)),
            digest(&BEGIN_DOMAIN, |t| for _ in 0..8 {
                t.absorb_u64(0)
            })
        );
        assert_ne!(
            digest(&BEGIN_DOMAIN, |t| {
                t.squeeze_digest(b"ab");
                t.squeeze_digest(b"c");
            }),
            digest(&BEGIN_DOMAIN, |t| {
                t.squeeze_digest(b"a");
                t.squeeze_digest(b"bc");
            })
        );
    }
}

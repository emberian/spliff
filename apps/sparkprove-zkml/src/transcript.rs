//! Canonical little-endian public-coin transcript. The same parser drives both roles.
use crate::field::*;
pub type Check<T> = Result<T, &'static str>;
pub struct Coins {
    #[cfg(target_arch = "wasm32")]
    seed: [u8; 32],
    x: blake3::OutputReader,
    buf: [u8; 4096],
    p: usize,
    end: usize,
}
impl Coins {
    pub fn new(seed: &[u8; 32]) -> Self {
        Self {
            #[cfg(target_arch = "wasm32")]
            seed: *seed,
            x: blake3::Hasher::new_keyed(seed).finalize_xof(),
            buf: [0; 4096],
            p: 0,
            end: 0,
        }
    }
    pub fn secret() -> Self {
        #[cfg(target_arch = "wasm32")]
        unreachable!("prover only");
        #[cfg(not(target_arch = "wasm32"))]
        Self::new(&crate::gaussian::entropy())
    }
    pub fn word(&mut self) -> u64 {
        if self.p == self.end {
            // Most per-round readers consume just one cubic challenge.
            // Continue the same XOF in large chunks for longer streams.
            self.end = if self.end == 0 { 64 } else { self.buf.len() };
            #[cfg(target_arch = "wasm32")]
            if self.end == self.buf.len() {
                let start = self.x.position();
                crate::xof::blocks(&self.seed, start / 64, &mut self.buf);
                self.x.set_position(start + self.end as u64);
            } else {
                self.x.fill(&mut self.buf[..self.end]);
            }
            #[cfg(not(target_arch = "wasm32"))]
            self.x.fill(&mut self.buf[..self.end]);
            self.p = 0;
        }
        self.p += 8;
        u64::from_le_bytes(self.buf[self.p - 8..self.p].try_into().unwrap())
    }
    pub fn base(&mut self) -> u64 {
        loop {
            let x = self.word() >> 3;
            if x < P {
                return x;
            }
        }
    }
    pub fn f(&mut self) -> F {
        F(std::array::from_fn(|_| self.base()))
    }
}
#[derive(Clone, Copy, Default)]
pub struct ProverOptions {
    pub constant_time_zk: bool,
    pub report_skips: bool,
}

pub struct Tape {
    pub options: ProverOptions,
    pub proving: bool,
    pub deferred: crate::terminal::Deferred,
    #[cfg(test)]
    pub inject: bool,
    pub bytes: Vec<u8>,
    pos: usize,
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
    h: blake3::Hasher,
}
impl Tape {
    pub fn new(proof: Option<Vec<u8>>, model: &[u8], request: &[u8]) -> Self {
        let mut h = blake3::Hasher::new_derive_key("sparkprove/int4/rank7/r36/v3");
        for x in [model, request] {
            h.update(&(x.len() as u64).to_le_bytes());
            h.update(x);
        }
        Self {
            options: ProverOptions::default(),
            proving: proof.is_none(),
            deferred: Default::default(),
            #[cfg(test)]
            inject: false,
            bytes: proof.unwrap_or_default(),
            pos: 0,
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
            h,
        }
    }
    #[inline(always)]
    pub fn is_proving(&self) -> bool {
        !cfg!(target_arch = "wasm32") && self.proving
    }
    pub fn peek(&self, n: usize) -> Self {
        assert!(!self.proving);
        Self {
            options: self.options,
            proving: false,
            #[cfg(test)]
            inject: false,
            deferred: Default::default(),
            bytes: self.bytes[self.pos..self.bytes.len().min(self.pos + n)].to_vec(),
            pos: 0,
            #[cfg(not(target_arch = "wasm32"))]
            start: self.start,
            h: self.h.clone(),
        }
    }
    pub fn raw(&mut self, x: &mut [u8]) -> Check<()> {
        if self.proving {
            self.bytes.extend_from_slice(x)
        } else {
            x.copy_from_slice(
                self.bytes
                    .get(self.pos..self.pos + x.len())
                    .ok_or("truncated proof")?,
            );
        }
        self.pos += x.len();
        self.h.update(x);
        Ok(())
    }
    // All packed arrays consist of complete bytes. There are no unused
    // high bits, and field decoding still enforces the strict modulus.
    pub fn fixed(&mut self, x: &mut [u64], bits: usize) -> Check<()> {
        assert!(bits > 0 && bits <= 63 && x.len().is_multiple_of(8));
        let mut data = vec![0; x.len() / 8 * bits];
        if self.proving {
            let mut acc = 0u128;
            let mut used = 0;
            let mut dest = data.iter_mut();
            for &v in x.iter() {
                assert!(v < 1u64 << bits);
                acc |= (v as u128) << used;
                used += bits;
                while used >= 8 {
                    *dest.next().unwrap() = acc as u8;
                    acc >>= 8;
                    used -= 8;
                }
            }
        }
        self.raw(&mut data)?;
        if !self.proving {
            let mut acc = 0u128;
            let mut left = 0;
            let mut src = data.into_iter();
            for v in x {
                while left < bits {
                    acc |= (src.next().unwrap() as u128) << left;
                    left += 8;
                }
                *v = (acc as u64) & ((1u64 << bits) - 1);
                acc >>= bits;
                left -= bits;
            }
        }
        Ok(())
    }
    pub fn scalars(&mut self, x: &mut [u64]) -> Check<()> {
        if x.len().is_multiple_of(8) {
            self.fixed(x, 61)?;
            if x.iter().any(|&a| a >= P) {
                return Err("noncanonical field element");
            }
            return Ok(());
        }
        for a in x {
            let mut b = a.to_le_bytes();
            self.raw(&mut b)?;
            *a = u64::from_le_bytes(b);
            if *a >= P {
                return Err("noncanonical field element");
            }
        }
        Ok(())
    }
    pub fn send(&mut self, a: F) -> Check<F> {
        let mut v = a;
        self.scalars(&mut v.0)?;
        Ok(v)
    }
    pub fn seed(&mut self, tag: &str) -> [u8; 32] {
        self.h.update(&(tag.len() as u64).to_le_bytes());
        self.h.update(tag.as_bytes());
        let d = *self.h.finalize().as_bytes();
        self.h.update(&d);
        d
    }
    pub fn coins(&mut self, tag: &str) -> Coins {
        Coins::new(&self.seed(tag))
    }
    pub fn profile(&self, stage: &str) {
        #[cfg(target_arch = "wasm32")]
        crate::profile(stage);
        #[cfg(not(target_arch = "wasm32"))]
        if std::env::var_os("CONE_PROFILE").is_some() {
            extern "C" {
                fn spark_peak_rss() -> i64;
            }
            eprintln!(
                "end={stage} proof_offset={} peak_rss={} ms={:.3}",
                self.pos,
                unsafe { spark_peak_rss() },
                self.start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
    pub fn offset(&self) -> usize {
        self.pos
    }
    pub fn finish_at(&mut self, end: usize) -> Check<()> {
        self.pos = end;
        if self.proving {
            self.bytes.truncate(end);
        }
        self.profile("response");
        if self.pos != self.bytes.len() {
            Err("trailing bytes")
        } else {
            Ok(())
        }
    }
}

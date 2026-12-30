//! Shared rank-seven commitments and the ordered root. Only one small
//! batch of images, blinders and outer multipliers is live at a time.
use super::{scan, Part};
use crate::{
    backend,
    field::{mul, red},
    gaussian::Masks,
    metal,
    ntt::{Image, Key, BLIND, BLOCK, C},
    outer::cm_digits,
    transcript::Coins,
    Result,
};
use qwen4_wasm_verify::descriptor::{BLOCK_BITS, BLOCK_BYTES, KEY_LABEL};
use rayon::prelude::*;
use std::{fs, path::Path};

const STRIPE: usize = 8192;
const ROOT_BATCH: usize = 64;
const _: () = assert!(BLOCK_BITS == BLOCK && (ROOT_BATCH * C) % STRIPE == 0);
const PRIVATE: &[u8; 8] = b"Q4BLND02";

pub struct Opening {
    seed: [u8; 32],
}

impl Opening {
    pub fn fresh() -> Self {
        Self {
            seed: crate::gaussian::entropy(),
        }
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        use std::{io::Write, os::unix::fs::OpenOptionsExt};
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(dir.join("private"))?;
        file.write_all(PRIVATE)?;
        file.write_all(&self.seed)?;
        file.sync_all()?;
        Ok(())
    }

    pub fn read(dir: &Path) -> Result<Self> {
        let data = fs::read(dir.join("private"))?;
        let seed = data
            .strip_prefix(PRIVATE)
            .ok_or("private opening version")?
            .try_into()?;
        Ok(Self { seed })
    }

    // Index the root blind immediately after the last data block. Each
    // commitment gets fresh entropy, even if its input bytes are identical.
    pub fn blind(&self, index: usize) -> Vec<i64> {
        let seed = blake3::keyed_hash(&self.seed, &(index as u64).to_le_bytes());
        let mut out = vec![0; BLIND];
        Masks::with_seed(seed.as_bytes()).fill_base_groups(&mut out);
        out
    }
}

pub(crate) struct OrderedRoot {
    key: Key,
    seed: [u8; 32],
    remaining: usize,
    stripe: usize,
    pending: Vec<i64>,
    image: Image,
}

impl OrderedRoot {
    fn new(label: &str, blocks: usize) -> Self {
        Self::with_len(label, blocks * 4 * C + BLIND)
    }

    pub(crate) fn with_len(label: &str, n: usize) -> Self {
        assert!(n >= BLIND && n.is_multiple_of(4 * crate::ntt::D));
        let mut hash = blake3::Hasher::new_derive_key("sparkprove/root-blocks/v3");
        hash.update(label.as_bytes());
        hash.update(&(n as u64).to_le_bytes());
        Self {
            key: Key::new(&format!("block/{label}"), n.min(BLOCK)),
            seed: *hash.finalize().as_bytes(),
            remaining: n,
            stripe: 0,
            pending: Vec::with_capacity(ROOT_BATCH * BLOCK),
            image: vec![0; C],
        }
    }

    pub(crate) fn push(&mut self, mut digits: &[i64]) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(digits.len())
            .ok_or("too many root digits")?;
        while !digits.is_empty() {
            let take = (ROOT_BATCH * BLOCK - self.pending.len()).min(digits.len());
            self.pending.extend_from_slice(&digits[..take]);
            digits = &digits[take..];
            if self.pending.len() == ROOT_BATCH * BLOCK {
                self.flush();
            }
        }
        Ok(())
    }

    // Reproduce RootKey::new's XOF stripes, including the global counter
    // across batch boundaries. Only the last call may end in a short stripe.
    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        self.pending
            .resize(self.pending.len().next_multiple_of(self.key.n), 0);
        let mut mix = vec![0; C * (self.pending.len() / self.key.n)];
        mix.par_chunks_mut(STRIPE).enumerate().for_each(|(i, dst)| {
            let index = ((self.stripe + i) as u64).to_le_bytes();
            let mut rng = Coins::new(blake3::keyed_hash(&self.seed, &index).as_bytes());
            for x in dst {
                *x = rng.base();
            }
        });
        self.stripe += mix.len().div_ceil(STRIPE);
        if let Some(image) = backend::packed_root(&self.key, &mix, &self.pending)
            .or_else(|| backend::root(&self.key.a, &mix, &self.pending, self.key.n, true))
        {
            for (x, y) in self.image.iter_mut().zip(image) {
                *x = red(*x + y);
            }
        } else {
            let images: Vec<_> = self
                .pending
                .par_chunks_exact(self.key.n)
                .map(|d| self.key.commit_digits(d, true))
                .collect();
            for (row, factors) in images.iter().zip(mix.chunks_exact(C)) {
                for ((dst, &x), &y) in self.image.iter_mut().zip(row).zip(factors) {
                    *dst = red(*dst + mul(x, y));
                }
            }
        }
        self.pending.clear();
    }

    pub(crate) fn finish(mut self) -> Result<Image> {
        if self.remaining != 0 {
            return Err("short root preimage".into());
        }
        self.flush();
        Ok(self.image)
    }
}

pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

// Padding belongs to the input stream. A logical 2 MiB column contributes
// 256 separate images, even if its tail consists entirely of zeroes.
pub fn commit(
    dir: &Path,
    parts: &[Part],
    padding: usize,
    label: &str,
    opening: &Opening,
    mut visit: impl FnMut(&[u8], &[Vec<i64>], &[Image]) -> Result<()>,
) -> Result<Image> {
    let bytes = parts.iter().map(|p| p.bytes).sum::<usize>();
    if bytes == 0 || padding == 0 || !padding.is_multiple_of(BLOCK_BYTES) {
        return Err("invalid block layout".into());
    }
    let blocks = bytes.next_multiple_of(padding) / BLOCK_BYTES;
    let key = Key::new(KEY_LABEL, BLOCK_BITS + BLIND);
    let mut root = OrderedRoot::new(label, blocks);
    let mut start = 0;
    scan(dir, parts, padding, 1, |bytes| {
        for bits in bytes.chunks(256 * BLOCK_BYTES) {
            let count = bits.len() / BLOCK_BYTES;
            let blinds: Vec<_> = (start..start + count)
                .into_par_iter()
                .map(|i| opening.blind(i))
                .collect();
            let images = metal::commit(&key, &words(bits), &blinds, None);
            visit(bits, &blinds, &images)?;
            root.push(&cm_digits(&images))?;
            start += count;
        }
        Ok(())
    })?;
    if start != blocks {
        return Err("incomplete block stream".into());
    }
    root.push(&opening.blind(blocks))?;
    root.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ntt::RootKey;
    use qwen4_wasm_verify::descriptor::ROOT_LABEL;

    #[test]
    fn batch_blinds_match_the_scalar_sampler() {
        let o = Opening { seed: [29; 32] };
        for i in [0u64, 1, 255, 256, 3_656_192] {
            let key = blake3::keyed_hash(&o.seed, &i.to_le_bytes());
            let mut reference = vec![0; BLIND];
            Masks::with_seed(key.as_bytes())
                .fill_discrete_gaussian(&mut reference, crate::gaussian::Width::BASE);
            assert_eq!(o.blind(i as usize), reference);
        }
    }

    #[test]
    fn streamed_root_preserves_stripes_order_and_final_blind() -> Result<()> {
        // Cross an XOF batch, ending with a partial outer block.
        let blocks = ROOT_BATCH * BLOCK / (4 * C) + 2;
        let mut root = OrderedRoot::new(ROOT_LABEL, blocks);
        let mut rng = Coins::new(&[41; 32]);
        let mut digits: Vec<_> = (0..blocks * 4 * C + BLIND)
            .map(|_| rng.word() as i16 as i64)
            .collect();
        for batch in digits.chunks(53 * 4 * C) {
            root.push(batch)?;
        }
        let result = root.finish()?;
        let key = RootKey::new(ROOT_LABEL, digits.len());
        assert_eq!(result, key.commit(&digits, false));
        digits[..8 * C].rotate_left(4 * C);
        assert_ne!(result, key.commit(&digits, false));
        Ok(())
    }
}

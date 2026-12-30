//! Fixed copies and pins use little-endian, unsigned limbs.
use super::{Limbs, Transcript, F, P60};

pub(super) struct Coins {
    reader: blake3::OutputReader,
    block: [u8; 2048],
    pos: usize,
}

impl Coins {
    pub fn new(tr: &mut Transcript) -> Self {
        let seed = tr.squeeze_digest(b"fixed-ties/e4/xof/v1");
        Self {
            reader: blake3::Hasher::new_keyed(&seed).finalize_xof(),
            block: [0; 2048],
            pos: 2048,
        }
    }

    pub fn next(&mut self) -> F {
        F(core::array::from_fn(|_| loop {
            if self.pos == self.block.len() {
                self.reader.fill(&mut self.block);
                self.pos = 0;
            }
            let bytes = &self.block[self.pos..self.pos + 8];
            self.pos += 8;
            let x = u64::from_le_bytes(bytes.try_into().unwrap()) & ((1 << 60) - 1);
            if x < P60 {
                break x;
            }
        }))
    }
}

// Deposit the two endpoints of each geometric progression. A single
// prefix pass then reconstructs all overlapping runs on this table.
pub(super) fn scatter(dst: &mut [F], limbs: &Limbs, mix: F) {
    for &(i, n, c) in limbs {
        let v = if c == F::ONE { mix } else { mix.mul(c) };
        dst[i] = dst[i].add(v);
        if let Some(end) = dst.get_mut(i + n) {
            *end = end.sub(v.scale(1 << n));
        }
    }
}

pub(super) fn expand(dst: &mut [F]) {
    let mut prev = F::ZERO;
    for x in dst {
        *x = x.add(prev.add(prev));
        prev = *x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffered_coins_follow_consecutive_xof_words() {
        let mut tr = Transcript::cascade();
        let mut coins = Coins::new(&mut tr.clone());
        let seed = tr.squeeze_digest(b"fixed-ties/e4/xof/v1");
        let mut xof = blake3::Hasher::new_keyed(&seed).finalize_xof();
        for _ in 0..257 {
            let want = F(core::array::from_fn(|_| loop {
                let mut bytes = [0; 8];
                xof.fill(&mut bytes);
                let x = u64::from_le_bytes(bytes) % (1 << 60);
                if x < P60 {
                    break x;
                }
            }));
            assert_eq!(coins.next(), want);
        }
    }

    #[test]
    fn overlapping_limbs_match_bit_transpose() {
        let mut coins = Coins::new(&mut Transcript::cascade());
        let mut diff = [F::ZERO; 120];
        let mut want = diff;
        for _ in 0..4 {
            let limbs = alloc::vec![
                (61, 59, coins.next()),
                (49, 32, F::ONE),
                (0, 1, coins.next())
            ];
            let mix = coins.next();
            scatter(&mut diff, &limbs, mix);
            for (i, n, k) in limbs {
                for j in 0..n {
                    want[i + j] = want[i + j].add(mix.mul(k.scale(1 << j)));
                }
            }
        }
        expand(&mut diff);
        assert_eq!(diff, want);
    }
}

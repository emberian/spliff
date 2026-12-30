//! Values the verifier holds only up to committed pads.
//!
//! A hidden quantity is `c + sum k_i pad_i`: `c` and the `k_i` are public,
//! the pads were committed before the first challenge. An equality between
//! such quantities is one linear equation on the pads. The ledger batches
//! those equations; whoever owns the pad commitment discharges the batch.
use alloc::vec::Vec;
use spliff_core::{Transcript, E4};

pub mod masks;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Aff {
    pub c: E4,
    pub terms: Vec<(u32, E4)>,
}

impl Aff {
    pub fn public(c: E4) -> Self {
        Self {
            c,
            terms: Vec::new(),
        }
    }
    pub fn pad(index: u32, k: E4) -> Self {
        Self {
            c: E4::ZERO,
            terms: alloc::vec![(index, k)],
        }
    }
    pub fn is_public(&self) -> bool {
        self.terms.is_empty()
    }
    pub fn add(mut self, rhs: &Self) -> Self {
        self.c = self.c.add(rhs.c);
        self.terms.extend_from_slice(&rhs.terms);
        self
    }
    pub fn sub(mut self, rhs: &Self) -> Self {
        self.c = self.c.sub(rhs.c);
        self.terms
            .extend(rhs.terms.iter().map(|&(i, k)| (i, E4::ZERO.sub(k))));
        self
    }
    pub fn add_public(mut self, c: E4) -> Self {
        self.c = self.c.add(c);
        self
    }
    pub fn scale(mut self, k: E4) -> Self {
        self.c = self.c.mul(k);
        for term in &mut self.terms {
            term.1 = term.1.mul(k);
        }
        self
    }
    /// The hidden value, for a party that knows the pads.
    pub fn eval(&self, pads: &[E4]) -> Option<E4> {
        self.terms.iter().try_fold(self.c, |v, &(i, k)| {
            Some(v.add(k.mul(*pads.get(i as usize)?)))
        })
    }
}

/// `sum pads[k] * pad_k == rhs` after every obligation.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    pub pads: Vec<E4>,
    pub rhs: E4,
}

impl Ledger {
    /// Require `aff == 0`. A public value is checked at once and draws no
    /// coin. Otherwise the equation enters the batch with a coin drawn now,
    /// after every message that fixes its coefficients.
    pub fn oblige(&mut self, tr: &mut Transcript, aff: &Aff) -> Option<()> {
        if aff.is_public() {
            return (aff.c == E4::ZERO).then_some(());
        }
        let len = usize::try_from(aff.terms.iter().map(|t| t.0).max()?).ok()?.checked_add(1)?;
        if len > self.pads.len() {
            self.pads.try_reserve(len - self.pads.len()).ok()?;
            self.pads.resize(len, E4::ZERO);
        }
        let beta = tr.draw_e4(b"oblige");
        self.rhs = self.rhs.sub(beta.mul(aff.c));
        for &(i, k) in &aff.terms {
            let i = i as usize;
            self.pads[i] = self.pads[i].add(beta.mul(k));
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_obligations_hold_exactly_when_each_one_does() {
        let mut tr = Transcript::new(&[1; 32], &[2; 32]);
        let pads: Vec<_> = (0..5).map(|_| tr.draw_e4(b"pad")).collect();
        let coin = |tr: &mut Transcript| tr.draw_e4(b"k");
        let mut ledger = Ledger::default();
        let mut wrong = Ledger::default();
        for round in 0..4u32 {
            let mut aff = Aff::public(coin(&mut tr));
            for i in 0..=round {
                aff = aff.add(&Aff::pad(i, coin(&mut tr)).scale(coin(&mut tr)));
            }
            // Shift the constant so that the equation holds on these pads.
            let value = aff.eval(&pads).unwrap();
            let held = aff.clone().add_public(E4::ZERO.sub(value));
            assert_eq!(held.eval(&pads), Some(E4::ZERO));
            ledger.oblige(&mut tr, &held).unwrap();
            let broken = if round == 2 { aff } else { held };
            wrong.oblige(&mut tr, &broken).unwrap();
        }
        let dot = |l: &Ledger| {
            l.pads
                .iter()
                .zip(&pads)
                .fold(E4::ZERO, |v, (&k, &p)| v.add(k.mul(p)))
        };
        assert_eq!(dot(&ledger), ledger.rhs);
        assert_ne!(dot(&wrong), wrong.rhs);
        assert!(ledger.oblige(&mut tr, &Aff::public(E4::ZERO)).is_some());
        assert!(ledger.oblige(&mut tr, &Aff::public(E4::ONE)).is_none());
    }
}

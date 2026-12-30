//! Application-level PM60 polynomial images. The key is public. Blinds,
//! errors and signed coefficients are private. This small one-ring fixture
//! has no independent production hiding or binding security claim.
use super::*;

pub(super) const IMAGE: usize = D * 60 / 8;
const RADIX: i64 = 1 << 20;

pub(super) struct Opening {
    key: Vec<[i64; D]>,
    blind: [u8; D],
    noise: [u8; D],
}

impl Opening {
    pub fn new(domain: &'static str, messages: usize) -> Result<Self> {
        let mut stream = blake3::Hasher::new_derive_key(domain).finalize_xof();
        let key = (0..=messages)
            .map(|_| {
                std::array::from_fn(|_| {
                    let mut bytes = [0; 8];
                    stream.fill(&mut bytes);
                    (u64::from_le_bytes(bytes) % P60) as i64
                })
            })
            .collect();
        let mut blind = [0; D];
        let mut noise = [0; D];
        getrandom::fill(&mut blind).map_err(|_| "missing blinding randomness")?;
        getrandom::fill(&mut noise).map_err(|_| "missing error randomness")?;
        Ok(Self { key, blind, noise })
    }

    // C = sum A_i m_i + A_r r + e mod (X^64+1, 2^60-399).
    // Use three exact radix-2^20 equations per coefficient so the
    // largest quotient term stays inside the 38-bit integer port.
    pub fn tie(&self, c: &mut Circuit, messages: &[Word], offset: usize) {
        let mut x = messages.to_vec();
        for b in self.blind {
            x.push(c.signed(i64::from(b as i8), 8));
        }
        assert_eq!(x.len(), self.key.len() * D);
        let mut encoded = [0u64; IMAGE / 8];
        let mut bytes = Row {
            data: &mut encoded,
            pos: 0,
        };
        for i in 0..D {
            let err = c.signed(i64::from(self.noise[i] as i8), 8);
            let weight = |j: usize| {
                let a = self.key[j / D][(D + i - j % D) % D];
                if i < j % D {
                    -a
                } else {
                    a
                }
            };
            let sum = x.iter().enumerate().fold(i128::from(err.n), |n, (j, w)| {
                n + i128::from(weight(j)) * i128::from(w.n)
            });
            let out = sum.rem_euclid(P60.into()) as i64;
            bytes.put(out as u64, 60);
            // A 60-bit public word must be canonical. Prove C+399
            // fits in 60 bits using three limbs and Boolean carries.
            let mut plus = 399;
            let mut carry_in: Option<Word> = None;
            for k in 0..3 {
                let digit = Word::unsigned(
                    2 + ((offset * 8 + i * 60) as u32) + 20 * k,
                    20,
                    out / RADIX.pow(k) % RADIX,
                );
                let value = digit.n + plus;
                let reduced = c.uint(value % RADIX, 20);
                plus = value / RADIX;
                let carry_out = (k < 2).then(|| c.uint(plus, 1));
                c.eq(|p| {
                    digit.add(p, 1);
                    if let Some(v) = carry_in {
                        v.add(p, 1);
                    } else {
                        p.add(1, 399);
                    }
                    reduced.add(p, -1);
                    if let Some(v) = carry_out {
                        v.add(p, -RADIX);
                    }
                });
                carry_in = carry_out;
            }
            let q = c.signed(sum.div_euclid(P60.into()) as i64, 18);
            let mut carry: Option<Word> = None;
            for k in 0..3 {
                let limb = |j| weight(j) / RADIX.pow(k) % RADIX;
                let digit = Word::unsigned(
                    2 + ((offset * 8 + i * 60) as u32) + 20 * k,
                    20,
                    out / RADIX.pow(k) % RADIX,
                );
                let acc = x
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w.n * limb(j))
                    .sum::<i64>()
                    + carry.map_or(err.n + 399 * q.n, |w| w.n)
                    - digit.n;
                let next = if k == 2 { q } else { c.signed(acc / RADIX, 18) };
                c.eq(|p| {
                    for (j, w) in x.iter().enumerate() {
                        w.add(p, limb(j));
                    }
                    if let Some(v) = carry {
                        v.add(p, 1);
                    } else {
                        err.add(p, 1);
                        q.add(p, 399);
                    }
                    digit.add(p, -1);
                    next.add(p, -RADIX);
                });
                carry = Some(next);
            }
        }
        for (dst, word) in c.public[offset..offset + IMAGE]
            .chunks_exact_mut(8)
            .zip(encoded)
        {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
}

pub(super) fn lora(c: &mut Circuit, x: &[Word], ab: &[Word]) -> Vec<Word> {
    let (a, b) = ab.split_at(D);
    c.mark("adapter", a[0].base);
    let mut products = vec![];
    for (&w, &v) in a.iter().zip(x) {
        products.push(ProductRom::signed().read(c, w, &[v])[0]);
    }
    let h = c.round(products.iter().map(|z| z.n).sum(), 4, 8, |p| {
        for z in products {
            z.add(p, 1);
        }
    });
    b.iter()
        .map(|&w| ProductRom::signed().read(c, w, &[h])[0])
        .collect()
}

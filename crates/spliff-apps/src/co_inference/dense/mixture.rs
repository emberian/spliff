//! Local signed projections after the router, calls and mixtures are bound.
//! The token masks never replace the independent Stage 1 fold.
use super::*;

// Two signed anchors and 255 nonnegative margins. Zero-pad to a multiple
// of 256 bits for the B4 polynomial packing.
pub(super) const MARGIN_WORDS: usize = (48 + 25 * (EXPERTS - 1)).div_ceil(256) * 4;

fn encode(ids: [u8; TOP], scores: &[i32]) -> Result<[u64; MARGIN_WORDS]> {
    let mut seen = [false; EXPERTS];
    for &id in &ids {
        if std::mem::replace(&mut seen[id as usize], true) {
            return Err("duplicate router winner".into());
        }
    }
    let mut words = [0; MARGIN_WORDS];
    let score = |id: u8| scores[id as usize];
    let anchor = |rank: usize| score(ids[rank]) as u64 & 0xffffff;
    words[0] = anchor(0) | (anchor(TOP - 1) << 24);
    let losers = (0..EXPERTS).filter(|&i| !seen[i]).map(|i| i as u8);
    for (i, id) in ids[1..].iter().copied().chain(losers).enumerate() {
        let ahead = ids[i.min(TOP - 1)];
        // Equal scores win in ascending id order. Strictness is public.
        let delta = score(ahead) - score(id) - i32::from(ahead > id);
        if delta < 0 {
            return Err("invalid router ranking margin".into());
        }
        let bit = 48 + i * 25;
        let (word, shift) = (bit / 64, bit % 64);
        words[word] |= (delta as u64) << shift;
        if shift > 39 {
            words[word + 1] |= (delta as u64) >> (64 - shift);
        }
    }
    Ok(words)
}

impl<'a> Panels<'a> {
    /// The scores remain available for the local router identity. Only
    /// their lossless margin encoding enters the commitment.
    pub fn ranked(keys: &'a [u64], x: &'a [i8], scores: &'a [i32]) -> Result<Self> {
        let mut p = Self::new(keys, x, scores)?;
        if p.inputs != HIDDEN {
            return Err("expected router rows".into());
        }
        p.margins = Some(
            keys.par_iter()
                .zip(scores.par_chunks_exact(EXPERTS))
                .map(|(&key, row)| encode(key.to_le_bytes(), row))
                .collect::<Result<_>>()?,
        );
        Ok(p)
    }
}

impl Buckets {
    /// Check sum_e (R W_e) (h_e beta) = R (Mixed beta), including the
    /// shared factor four. The two sides are contracted independently.
    /// This local check reads the immutable rows used by the commitment
    /// writer. It is not a standalone opening of a second B4 fold.
    pub fn check_mixture(
        &self,
        calls: &Panels<'_>,
        mixed: &Panels<'_>,
        beta: &[Row],
        v: &[E4],
        r: &[E4],
    ) -> bool {
        if calls.outputs != 2 * INTER
            || mixed.inputs != 0
            || calls.keys.len() != self.calls.len()
            || mixed.keys.len() != self.winners.len()
            || beta.len() != self.winners.len()
            || beta
                .as_flattened()
                .iter()
                .any(|a| !(-127..=127).contains(a))
            || v.len() != (EXPERTS + 1) * INTER
            || r.len() != HIDDEN
            || self
                .calls
                .iter()
                .zip(calls.keys)
                .any(|(c, &key)| c.key() != key)
            || self
                .winners
                .iter()
                .zip(mixed.keys)
                .any(|(&ids, &key)| u64::from_le_bytes(ids) != key)
        {
            return false;
        }
        const STRIP: usize = 128;
        let sums = (0..EXPERTS + 1 + HIDDEN / STRIP)
            .into_par_iter()
            .map(|e| {
                let mut acc = [[0i128; 4]; TAU];
                if e > SHARED {
                    let j = (e - SHARED - 1) * STRIP;
                    contract(&mut acc, &mixed.y[j..], HIDDEN, beta, &r[j..j + STRIP], -1);
                } else {
                    let rows = self.range(e);
                    if !rows.is_empty() {
                        let a: Vec<_> = self.calls[rows.clone()]
                            .iter()
                            .map(|c| beta[c.token as usize])
                            .collect();
                        let start = rows.start * calls.inputs + HIDDEN;
                        contract_inputs(
                            &mut acc,
                            &calls.x[start..rows.end * calls.inputs],
                            calls.inputs,
                            &a,
                            &v[e * INTER..][..INTER],
                        );
                        if e == SHARED {
                            for x in acc.as_flattened_mut() {
                                *x *= 4;
                            }
                        }
                    }
                }
                acc
            })
            .reduce_with(|mut a, b| {
                for (x, y) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
                    *x += y;
                }
                a
            })
            .unwrap();
        sums.into_iter().all(|row| row.map(signed60) == [0; 4])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(planes: &[u32], n: usize, row: usize, start: usize, bits: usize) -> i32 {
        (0..bits)
            .map(|b| {
                (((planes[(start + b) * n.div_ceil(32) + row / 32] >> (row % 32)) & 1) as i32) << b
            })
            .sum()
    }

    #[test]
    fn ranked_router_recovers_every_score_and_enforces_ties() -> Result<()> {
        let mut scores: Vec<_> = (0..EXPERTS).map(|i| (i * 17 % 5) as i32 - 4).collect();
        scores[4] = -(1 << 23);
        scores[255] = (1 << 23) - 1;
        let ids = Buckets::route(&scores)?.winners()[0];
        let keys = [u64::from_le_bytes(ids)];
        let input = vec![0; HIDDEN];
        let router = Panels::ranked(&keys, &input, &scores)?;
        assert_eq!(router.spec().num_wires, 23296);
        let mut dst = vec![!0; router.hints()];
        router.fill_batch(0, 1, &mut [], &mut dst);
        let base = 64 + 8 * HIDDEN;
        let anchor = |offset| read(&dst, 1, 0, base + offset, 24) << 8 >> 8;
        let mut decoded = [0; EXPERTS];
        decoded[ids[0] as usize] = anchor(0);
        let losers = (0..EXPERTS).map(|i| i as u8).filter(|i| !ids.contains(i));
        for (i, id) in ids[1..].iter().copied().chain(losers).enumerate() {
            let prev = ids[i.min(TOP - 1)];
            let d = read(&dst, 1, 0, base + 48 + i * 25, 25);
            decoded[id as usize] = decoded[prev as usize] - d - i32::from(prev > id);
        }
        assert_eq!(decoded[ids[TOP - 1] as usize], anchor(24));
        assert_eq!(decoded.as_slice(), scores);
        assert!(dst[base + 48 + 255 * 25..].iter().all(|x| *x == 0));
        let mut bad = ids;
        bad.swap(1, 2);
        assert!(Panels::ranked(&[u64::from_le_bytes(bad)], &input, &scores).is_err());
        assert!(Panels::ranked(&[0], &input, &scores).is_err());
        Ok(())
    }

    #[test]
    fn mixture_i28_roundtrip_including_partial_panel() -> Result<()> {
        let n = 65;
        let keys = vec![0; n + 1];
        let mut data: Vec<_> = (0..(n + 1) * HIDDEN)
            .map(|i| [-(1 << 27), (1 << 27) - 1, -1, 0, 1][i % 5])
            .collect();
        let p = Panels::new(&keys, &[], &data)?;
        assert_eq!(p.spec().num_wires, 57600);
        let mut dst = vec![!0; p.hints() * 3];
        p.fill_batch(1, n, &mut [], &mut dst);
        for t in 0..n {
            for j in [0, 1, 3, 4, 1023, 1024, 2047] {
                assert_eq!(
                    read(&dst, n, t, 64 + j * 28, 28) << 4 >> 4,
                    data[(t + 1) * HIDDEN + j]
                );
            }
        }
        assert!(dst.chunks_exact(3).all(|row| row[2] <= 1));
        data[0] = 1 << 27;
        assert!(Panels::new(&keys, &[], &data).is_err());
        data[0] = -(1 << 27) - 1;
        assert!(Panels::new(&keys, &[], &data).is_err());
        Ok(())
    }

    #[test]
    fn shared_down_uses_token_not_call_masks() -> Result<()> {
        // Both tokens occur nine times in one panel, once per active expert.
        let b = Buckets::route(&[0; 2 * EXPERTS])?;
        let winners = b
            .winners()
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect::<Vec<_>>();
        let keys = b.calls().iter().map(|c| c.key()).collect::<Vec<_>>();
        assert_eq!(keys.len(), 18);
        let mut x = vec![0; keys.len() * (HIDDEN + INTER)];
        let y = vec![0; keys.len() * 2 * INTER];
        let mut r = vec![E4::ZERO; HIDDEN];
        let mut v = vec![E4::ZERO; (SHARED + 1) * INTER];
        let mut m = vec![0; 2 * HIDDEN];
        let mut beta = [[0; TAU]; 2];
        beta[0][TAU - 1] = 127;
        beta[1][TAU - 1] = -126;
        r[HIDDEN - 1] = E4([3, 5, spliff_core::P60 - 1, 7]);
        for (i, c) in b.calls().iter().enumerate() {
            let e = c.expert as usize;
            let h = if c.token == 0 { -128i8 } else { 127 };
            x[(i + 1) * (HIDDEN + INTER) - 1] = h;
            let scale = if e == SHARED { 4 } else { 1 };
            let w = if e == SHARED { -31 } else { e as i32 };
            v[(e + 1) * INTER - 1] = r[HIDDEN - 1].scale(signed60(w.into()));
            m[(c.token as usize + 1) * HIDDEN - 1] += scale * w * i32::from(h);
        }
        let check = |x: &[i8], m: &[i32], beta: &[Row]| -> Result<bool> {
            let calls = Panels::new(&keys, x, &y)?;
            assert_eq!(calls.spec().num_wires, 45312);
            Ok(b.check_mixture(&calls, &Panels::new(&winners, &[], m)?, beta, &v, &r))
        };
        assert!(check(&x, &m, &beta)?);
        // Opposite changes preserve the unweighted sum across tokens.
        m[HIDDEN - 1] += 1;
        m[2 * HIDDEN - 1] -= 1;
        assert!(!check(&x, &m, &beta)?);
        m[HIDDEN - 1] -= 1;
        m[2 * HIDDEN - 1] += 1;
        *x.last_mut().unwrap() -= 1;
        assert!(!check(&x, &m, &beta)?);
        *x.last_mut().unwrap() += 1;
        assert!(!check(&x, &m, &beta[..1])?);
        beta[1][0] = -128;
        assert!(!check(&x, &m, &beta)?);
        Ok(())
    }
}

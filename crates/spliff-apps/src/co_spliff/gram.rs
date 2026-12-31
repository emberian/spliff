//! Stage-1 arithmetic experiment with a hidden Gram matrix.
//!
//! Each party keeps its masked local term as an additive share of
//! `G = V^T V` modulo 2^32. No function of `G` is broadcast or returned in
//! the clear. The fold coins come from a transcript of three hash
//! commitments to the shares. The parties then check
//! `alpha_s^T G alpha_t = <Z_s, Z_t>` for `s <= t < TAU` on shares and open
//! only the difference, which is zero.
//!
//! For parties that follow the protocol each difference packet is a
//! function of the edge tapes and public fold coins: a local Gram term folds to its
//! local product term identically, so only its masks remain
//! (`tests::rep3_gram_broadcasts_do_not_depend_on_the_matrix`). The check
//! detects a share changed between commitment and fold, and nothing else.
//! The commitments hide by their 256-bit nonces in the random-oracle
//! model. That part is computational.
//!
//! Not provided: a public receipt binding `G` or `Z`. The commitments are
//! hashes, so nobody outside can check a relation on them. That needs the
//! folded prover's committed sumcheck under MPC. There is no range proof
//! that the committed shares open to counts in `[0, n]`, and no protection
//! against a party that deviates from the protocol.
use super::*;
use rayon::prelude::*;
use spliff_core::Transcript;
use spliff_verify::links::fold::{alpha, Row, TAU};

/// Unordered pairs `s <= t < TAU`.
pub const CHECKS: usize = TAU * (TAU + 1) / 2;

/// Column-major additive components over Z/(2^32). Shares are full-width
/// integers. Popcount on the XOR shares would compute a different product.
pub struct GramShare {
    columns: Pair<Vec<u32>>,
}

impl GramShare {
    pub fn new(columns: Pair<Vec<u32>>) -> Self {
        Self { columns }
    }
}

impl Drop for GramShare {
    fn drop(&mut self) {
        self.columns.zeroize();
    }
}

/// Input owner only. Takes one byte per bit, sends two LE u32 arrays per
/// recipient. The online fold itself never receives a clear matrix.
pub fn share_matrix(bits: &[u8]) -> Result<Three<GramShare>> {
    if bits.iter().any(|&b| b > 1) {
        return Err("non-binary Gram input".into());
    }
    let n = bits.len();
    let count = n.checked_mul(3).ok_or("Gram size overflow")?;
    std::alloc::Layout::array::<u32>(count)?;
    let mut random = Zeroizing::new(vec![0; 8 * n]);
    entropy(&mut random)?;
    let mut shares = Zeroizing::new(Vec::<u32>::with_capacity(count));
    shares.extend(words(&random));
    drop(random);
    for (i, &v) in bits.iter().enumerate() {
        let other = shares[i].wrapping_add(shares[n + i]);
        shares.push(u32::from(v).wrapping_sub(other));
    }
    Ok(array::from_fn(|p| {
        GramShare::new(array::from_fn(|h| {
            let start = (p + h) % 3 * n;
            shares[start..start + n].to_vec()
        }))
    }))
}

const TILE: usize = 64;

// For each tile, reuse U_i + W_i across all columns j. The two dot
// products (U_i + W_i) U_j + U_i W_j include all three REP3 terms.
// Keep the full 32 bits of every lane, even on binary owner inputs.
#[inline(always)]
fn product(sum: &[u32], own: &[u32], c: &[u32], d: &[u32]) -> u32 {
    let mut acc = 0u32;
    for ((&s, &a), (&c, &d)) in sum.iter().zip(own).zip(c.iter().zip(d)) {
        acc = acc
            .wrapping_add(s.wrapping_mul(c))
            .wrapping_add(a.wrapping_mul(d));
    }
    acc
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
}

type Folded = Pair<Vec<[u32; TAU]>>;

impl GramShare {
    /// The party's additive share of the upper triangle, row-major with
    /// the diagonal: its local term plus the zero-sum edge mask.
    fn triangle(&self, n: usize, k: usize, [left, right]: &Pair<Vec<u8>>) -> Vec<u32> {
        let [a, b] = &self.columns;
        let len = k * (k + 1) / 2;
        let mut out = vec![0; len];
        let mut rest = out.as_mut_slice();
        let mut rows = Vec::with_capacity(k);
        for i in 0..k {
            let (row, tail) = rest.split_at_mut(k - i);
            rows.push(row);
            rest = tail;
        }
        let fill = |(i, row): (usize, &mut [u32])| {
            let offset = 4 * (len - row.len() * (row.len() + 1) / 2);
            let masks = words(&left[offset..]).zip(words(&right[offset..]));
            let ai = &a[i * n..(i + 1) * n];
            let bi = &b[i * n..(i + 1) * n];
            for (dst, (m, r)) in row.iter_mut().zip(masks) {
                *dst = m.wrapping_sub(r);
            }
            let mut sum = Zeroizing::new([0; TILE]);
            for (tile, (x, y)) in ai.chunks(TILE).zip(bi.chunks(TILE)).enumerate() {
                let sum = &mut sum[..x.len()];
                for ((dst, &a), &b) in sum.iter_mut().zip(x).zip(y) {
                    *dst = a.wrapping_add(b);
                }
                let mut accumulate = |width: usize| {
                    let offset = i * n + tile * TILE;
                    let (sum, x) = (&sum[..width], &x[..width]);
                    for (j, dst) in row.iter_mut().enumerate() {
                        let start = offset + j * n;
                        let end = start + width;
                        *dst = dst.wrapping_add(product(sum, x, &a[start..end], &b[start..end]));
                    }
                };
                // Keep a fixed trip count for the vectorized inner reduction.
                if x.len() == TILE {
                    accumulate(TILE);
                } else {
                    accumulate(x.len());
                }
            }
        };
        if n.saturating_mul(len) >= 65536 && k > 1 {
            rows.into_par_iter().enumerate().for_each(fill);
        } else {
            rows.into_iter().enumerate().for_each(fill);
        }
        out
    }

    fn fold(&self, n: usize, coins: &[Row]) -> Folded {
        self.columns.each_ref().map(|v| {
            let mut z = vec![[0u32; TAU]; n];
            for (tile, rows) in z.chunks_mut(TILE).enumerate() {
                let start = tile * TILE;
                for (col, row) in v.chunks_exact(n).zip(coins) {
                    let weights = row.map(|a| a as u32);
                    for (&x, out) in col[start..].iter().zip(rows.iter_mut()) {
                        for (dst, &a) in out.iter_mut().zip(&weights) {
                            *dst = dst.wrapping_add(x.wrapping_mul(a));
                        }
                    }
                }
            }
            z
        })
    }
}

fn commitment(id: usize, n: usize, k: usize, nonce: &[u8; 32], share: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("spliff/rep3/gram/share-commitment/v1");
    h.update(&[id as u8]);
    h.update(&(n as u64).to_le_bytes());
    h.update(&(k as u64).to_le_bytes());
    h.update(nonce);
    let mut bytes = Zeroizing::new([[0u8; 4]; 256]);
    for chunk in share.chunks(bytes.len()) {
        for (dst, word) in bytes.iter_mut().zip(chunk) {
            *dst = word.to_le_bytes();
        }
        h.update(bytes[..chunk.len()].as_flattened());
    }
    *h.finalize().as_bytes()
}

/// One party's packet of the folded identity check: its share of
/// `alpha_s^T G alpha_t - <Z_s, Z_t>` for `s <= t`, plus a zero-sum mask.
fn difference(
    k: usize,
    coins: &[Row],
    share: &[u32],
    [own, next]: &Folded,
    [left, right]: &Pair<Vec<u8>>,
) -> Vec<u8> {
    // M = G_p alpha from the symmetric extension of the triangle.
    let mut m = Zeroizing::new(vec![[0u32; TAU]; k]);
    let mut g = share.iter();
    for (a, row) in coins.iter().enumerate() {
        let (diag, tail) = m[a..].split_first_mut().unwrap();
        let scale = row.map(|v| v as u32);
        let d = *g.next().unwrap();
        for t in 0..TAU {
            diag[t] = diag[t].wrapping_add(d.wrapping_mul(scale[t]));
        }
        for (other, col) in tail.iter_mut().zip(&coins[a + 1..]) {
            let v = *g.next().unwrap();
            for t in 0..TAU {
                diag[t] = diag[t].wrapping_add(v.wrapping_mul(col[t] as u32));
                other[t] = other[t].wrapping_add(v.wrapping_mul(scale[t]));
            }
        }
    }
    // Accumulate all folded pairs while the two 18-word rows are hot.
    let mut gram = Zeroizing::new([[0u32; TAU]; TAU]);
    for (x, y) in own.iter().zip(next) {
        for s in 0..TAU {
            let sum = x[s].wrapping_add(y[s]);
            for t in s..TAU {
                gram[s][t] = gram[s][t]
                    .wrapping_add(sum.wrapping_mul(x[t]))
                    .wrapping_add(x[s].wrapping_mul(y[t]));
            }
        }
    }
    let mut masks = words(left).zip(words(right));
    let mut packet = Vec::with_capacity(4 * CHECKS);
    for s in 0..TAU {
        for t in s..TAU {
            let mut v = gram[s][t].wrapping_neg();
            for (row, image) in coins.iter().zip(m.iter()) {
                v = v.wrapping_add((row[s] as u32).wrapping_mul(image[t]));
            }
            let (l, r) = masks.next().unwrap();
            packet.extend(v.wrapping_add(l).wrapping_sub(r).to_le_bytes());
        }
    }
    packet
}

/// Everything except `commitments`, `alpha` and `traffic` is private to
/// one party. This in-process harness returns the three private outputs
/// side by side. A deployment keeps each at its own endpoint.
pub struct GramFold {
    /// Broadcast hash commitments to the three additive Gram shares.
    pub commitments: Three<[u8; 32]>,
    pub alpha: Vec<Row>,
    /// Party `p`'s additive share of the upper triangle modulo 2^32,
    /// row-major with the diagonal. Never opened.
    pub gram_shares: Three<Vec<u32>>,
    /// Party `p`'s commitment opening.
    pub nonces: Three<[u8; 32]>,
    /// Local replicated results. Center modulo 2^32 only after addition.
    pub shares: Three<Folded>,
    pub traffic: Traffic,
}

/// For binary inputs `|Z_ij| <= 127 k`, so signed reconstruction of the
/// folded columns is exact. The alpha sampler is shared with SPLIFF, in a
/// separate experiment transcript. See the module comment for the limits.
pub fn prove_rep3_gram_fold(n: usize, k: usize, inputs: Three<GramShare>) -> Result<GramFold> {
    fold_with(n, k, inputs, |_| {})
}

fn fold_with(
    n: usize,
    k: usize,
    inputs: Three<GramShare>,
    after_commit: impl FnOnce(&mut Three<Vec<u32>>),
) -> Result<GramFold> {
    let size = n.checked_mul(k).ok_or("Gram size overflow")?;
    if !(1..=i32::MAX as usize).contains(&n)
        || !(1..=1024).contains(&k)
        || inputs
            .iter()
            .any(|p| p.columns.iter().any(|v| v.len() != size))
    {
        return Err("invalid Gram dimensions".into());
    }
    let mut traffic = Traffic {
        owner_bytes: size.checked_mul(24).ok_or("Gram traffic overflow")?,
        ..Default::default()
    };
    let mut parties = PartyState::setup(&mut traffic.setup)?;
    let len = k * (k + 1) / 2;
    let mut gram_shares = map_parties(parties.each_mut(), n.saturating_mul(len) >= 65536, |p| {
        let masks = Zeroizing::new(p.random(4 * len));
        inputs[p.id].triangle(n, k, &masks)
    });
    let mut nonces = [[0; 32]; 3];
    entropy(nonces.as_flattened_mut())?;
    let commitments = map_parties([0, 1, 2], len >= 4096, |p| {
        commitment(p, n, k, &nonces[p], &gram_shares[p])
    });
    traffic.proof.broadcast(commitments.each_ref());
    let mut tr = Transcript::new(blake3::hash(b"spliff/rep3/gram/v2").as_bytes(), &[0; 32]);
    tr.absorb_u64(n as u64);
    tr.absorb_u64(k as u64);
    tr.absorb_bytes(b"gram-share-commitments", commitments.as_flattened());
    let alpha = alpha(&mut tr, k);
    after_commit(&mut gram_shares);
    let shares = map_parties(inputs, size >= 4096, |p| p.fold(n, &alpha));
    let packets = map_parties(parties.each_mut(), len >= 4096 || n >= 256, |p| {
        let masks = Zeroizing::new(p.random(4 * CHECKS));
        difference(k, &alpha, &gram_shares[p.id], &shares[p.id], &masks)
    });
    let [a, b, c] = traffic.proof.broadcast(packets);
    if words(&a)
        .zip(words(&b))
        .zip(words(&c))
        .any(|((a, b), c)| a.wrapping_add(b).wrapping_add(c) != 0)
    {
        return Err("folded Gram identity".into());
    }
    Ok(GramFold {
        commitments,
        alpha,
        gram_shares,
        nonces,
        shares,
        traffic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 3;
    const K: usize = 2;
    const FIXED: Pair<[u32; 6]> = [[17, 6, 4, 11, 21, 5], [7, 10, 15, 21, 8, 2]];

    // An additive sharing of the bits with the given first two components.
    fn make_with(w: [u32; 6], fixed: Pair<[u32; 6]>) -> Three<GramShare> {
        let d = array::from_fn(|i| w[i].wrapping_sub(fixed[0][i]).wrapping_sub(fixed[1][i]));
        let x = [fixed[0], fixed[1], d];
        array::from_fn(|p| GramShare::new([x[p].to_vec(), x[(p + 1) % 3].to_vec()]))
    }

    fn make(w: [u32; 6]) -> Three<GramShare> {
        make_with(w, FIXED)
    }

    // Edge tape e is held by parties e and e-1. Party p uses tapes p, p+1.
    fn tape(edge: usize, label: &[u8], len: usize) -> Vec<u8> {
        let mut out = vec![0; len];
        blake3::Hasher::new_keyed(&[edge as u8; 32])
            .update(label)
            .finalize_xof()
            .fill(&mut out);
        out
    }

    fn coins() -> Vec<Row> {
        let mut tr = Transcript::new(&[9; 32], &[0; 32]);
        alpha(&mut tr, K)
    }

    // For fixed edge tapes and fold coins: the three additive Gram shares
    // and the three difference packets as broadcast.
    fn run(input: &Three<GramShare>) -> (Three<Vec<u32>>, Three<Vec<u8>>) {
        let alpha = coins();
        let edges =
            |p: usize, label: &[u8], len: usize| [p, (p + 1) % 3].map(|e| tape(e, label, len));
        let shares: Three<Vec<u32>> =
            array::from_fn(|p| input[p].triangle(N, K, &edges(p, b"gram", 12)));
        let packets = array::from_fn(|p| {
            let z = input[p].fold(N, &alpha);
            difference(K, &alpha, &shares[p], &z, &edges(p, b"check", 4 * CHECKS))
        });
        (shares, packets)
    }

    fn gram(w: [u32; 6]) -> [u32; 3] {
        let dot = |i: usize, j: usize| (0..N).map(|r| w[i * N + r] * w[j * N + r]).sum();
        [dot(0, 0), dot(0, 1), dot(1, 1)]
    }

    fn opened(shares: &Three<Vec<u32>>) -> Vec<u32> {
        (0..3)
            .map(|i| shares.iter().fold(0u32, |a, s| a.wrapping_add(s[i])))
            .collect()
    }

    #[test]
    fn rep3_gram_broadcasts_do_not_depend_on_the_matrix() {
        // Equal diagonal (1, 1) with overlap 0 and 1, then column weights
        // (3, 2), then the zero matrix.
        let disjoint = [1, 0, 0, 0, 1, 0];
        let equal = [1, 0, 0, 1, 0, 0];
        let heavy = [1, 1, 1, 0, 1, 1];
        assert_eq!((gram(disjoint), gram(equal)), ([1, 0, 1], [1, 1, 1]));
        assert_eq!(gram(heavy), [3, 2, 2]);
        let other: Pair<[u32; 6]> = [[3, u32::MAX, 9, 0, 77, 1 << 31], [5, 5, 8, 1, 2, 3]];
        let (reference_shares, reference) = run(&make(disjoint));
        assert!(reference.iter().all(|p| p.len() == 4 * CHECKS));
        for w in [disjoint, equal, heavy, [0; 6]] {
            for fixed in [FIXED, other] {
                let (shares, packets) = run(&make_with(w, fixed));
                // All three packets, byte for byte, whatever the matrix
                // and however it was shared.
                assert_eq!(packets, reference);
                // The comparison can fail: what the earlier protocol
                // opened, the sum of the three shares, tells them apart.
                assert_eq!(opened(&shares), gram(w));
                assert_eq!(
                    opened(&shares) == opened(&reference_shares),
                    gram(w) == gram(disjoint)
                );
            }
        }
        // A packet is not a constant either: it moves with the tapes.
        let alpha = coins();
        let input = make(disjoint);
        let z = input[1].fold(N, &alpha);
        let masks = [tape(1, b"other", 4 * CHECKS), tape(2, b"check", 4 * CHECKS)];
        assert_ne!(
            difference(K, &alpha, &reference_shares[1], &z, &masks),
            reference[1]
        );
    }

    #[test]
    fn rep3_gram_shares_reconstruct_and_stay_private() -> Result<()> {
        for w in [[1, 0, 0, 0, 1, 0], [1, 0, 0, 1, 0, 0], [1, 1, 1, 0, 1, 1]] {
            let f = prove_rep3_gram_fold(N, K, make(w))?;
            let sum: Vec<u32> = (0..3)
                .map(|i| f.gram_shares.iter().fold(0u32, |a, s| a.wrapping_add(s[i])))
                .collect();
            assert_eq!(sum, gram(w));
            for p in 0..3 {
                assert_eq!(
                    f.commitments[p],
                    commitment(p, N, K, &f.nonces[p], &f.gram_shares[p])
                );
                assert_eq!(f.shares[p][1], f.shares[(p + 1) % 3][0]);
            }
            assert_eq!(f.traffic.proof.rounds, 2);
            assert_eq!(f.traffic.proof.bytes_per_party, 32 + 4 * CHECKS);
        }
        Ok(())
    }

    #[test]
    fn rep3_gram_check_rejects_a_changed_share() {
        let w = [1, 0, 1, 0, 1, 1];
        for entry in 0..3 {
            for party in 0..3 {
                let result = fold_with(N, K, make(w), |shares| {
                    shares[party][entry] = shares[party][entry].wrapping_add(1);
                });
                assert_eq!(
                    result.err().map(|e| e.to_string()),
                    Some("folded Gram identity".into())
                );
            }
        }
        assert!(fold_with(N, K, make(w), |_| {}).is_ok());
    }

    #[test]
    fn rep3_gram_commitment_binds_party_shape_nonce_and_share() {
        let base = commitment(0, N, K, &[1; 32], &[1, 2, 3]);
        assert_ne!(base, commitment(1, N, K, &[1; 32], &[1, 2, 3]));
        assert_ne!(base, commitment(0, K, N, &[1; 32], &[1, 2, 3]));
        assert_ne!(base, commitment(0, N, K, &[2; 32], &[1, 2, 3]));
        assert_ne!(base, commitment(0, N, K, &[1; 32], &[1, 2, 4]));
    }
}

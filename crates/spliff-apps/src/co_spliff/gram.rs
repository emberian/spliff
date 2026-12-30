use super::*;
use spliff_core::Transcript;
use spliff_verify::links::fold::{alpha, Row, TAU};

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

/// Input owner only. Takes one byte per bit, sends two LE u32 arrays per
/// recipient. The online fold itself never receives a clear matrix.
pub fn share_matrix(bits: &[u8]) -> Result<Three<GramShare>> {
    if bits.iter().any(|&b| b > 1) {
        return Err("non-binary Gram input".into());
    }
    let n = bits.len();
    let mut random = vec![0; 8 * n];
    entropy(&mut random)?;
    let mut shares: Vec<_> = random
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    for (i, &v) in bits.iter().enumerate() {
        shares.push(
            u32::from(v)
                .wrapping_sub(shares[i])
                .wrapping_sub(shares[n + i]),
        );
    }
    Ok(array::from_fn(|p| {
        GramShare::new(array::from_fn(|h| {
            let start = (p + h) % 3 * n;
            shares[start..start + n].to_vec()
        }))
    }))
}

fn product(a: &[u32], b: &[u32], c: &[u32], d: &[u32]) -> u32 {
    let mut sum = 0u32;
    for j in 0..a.len() {
        let own = a[j].wrapping_mul(c[j]);
        let cross = a[j]
            .wrapping_mul(d[j])
            .wrapping_add(b[j].wrapping_mul(c[j]));
        sum = sum.wrapping_add(own).wrapping_add(cross);
    }
    sum
}

impl GramShare {
    fn send(&self, state: &mut PartyState, n: usize, k: usize) -> Vec<u8> {
        let len = k * (k + 1) / 2;
        self.masked_triangle(n, k, state.random(4 * len))
    }

    fn masked_triangle(&self, n: usize, k: usize, [mut packet, right]: Pair<Vec<u8>>) -> Vec<u8> {
        let [a, b] = &self.columns;
        let mut masks = packet
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(right.as_chunks::<4>().0);
        for i in 0..k {
            let ai = &a[i * n..(i + 1) * n];
            let bi = &b[i * n..(i + 1) * n];
            for j in i..k {
                let v = product(ai, bi, &a[j * n..(j + 1) * n], &b[j * n..(j + 1) * n]);
                let (m, r) = masks.next().unwrap();
                *m = v
                    .wrapping_add(u32::from_le_bytes(*m))
                    .wrapping_sub(u32::from_le_bytes(*r))
                    .to_le_bytes();
            }
        }
        packet
    }

    fn fold(&self, n: usize, coins: &[Row]) -> Pair<Vec<[u32; TAU]>> {
        self.columns.each_ref().map(|v| {
            let mut z = vec![[0u32; TAU]; n];
            for (col, row) in v.chunks_exact(n).zip(coins) {
                for (&x, out) in col.iter().zip(&mut z) {
                    for (dst, &a) in out.iter_mut().zip(row) {
                        *dst = dst.wrapping_add(x.wrapping_mul(a as u32));
                    }
                }
            }
            z
        })
    }
}

pub struct GramFold {
    /// Upper triangle, row-major including the diagonal. Public leakage.
    pub gram: Vec<i32>,
    pub alpha: Vec<Row>,
    /// Local replicated results. Center modulo 2^32 only after addition.
    pub shares: Three<Pair<Vec<[u32; TAU]>>>,
    pub traffic: Traffic,
}

/// Stage-1 arithmetic experiment only. For binary inputs 0 <= Gij <= n
/// and |Zij| <= 127 k, so signed reconstruction is exact. The alpha
/// sampler is shared with SPLIFF, in a separate experiment transcript.
pub fn prove_rep3_gram_fold(n: usize, k: usize, inputs: Three<GramShare>) -> Result<GramFold> {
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
        owner_bytes: 24 * size,
        ..Default::default()
    };
    let mut parties = PartyState::setup(&mut traffic.setup)?;
    let packets = parties.each_mut().map(|p| inputs[p.id].send(p, n, k));
    let [a, b, c] = traffic.proof.broadcast(packets);
    let words = |s: Vec<u8>| {
        s.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let mut gram = words(a);
    for buf in [b, c] {
        for (v, u) in gram.iter_mut().zip(words(buf)) {
            *v = v.wrapping_add(u);
        }
    }
    if gram.iter().any(|&v| v < 0 || v as usize > n) {
        return Err("invalid Gram counts".into());
    }
    let mut tr = Transcript::new(blake3::hash(b"spliff/rep3/gram/v1").as_bytes(), &[0; 32]);
    tr.absorb_u64(n as u64);
    tr.absorb_u64(k as u64);
    tr.absorb_bytes(
        b"gram",
        &gram
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let alpha = alpha(&mut tr, k);
    let shares = inputs.map(|p| p.fold(n, &alpha));
    Ok(GramFold {
        gram,
        alpha,
        shares,
        traffic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // The statistical statement is conditional on the opened functions,
    // in the ideal uniform tape model. Rotating rows preserves column sums
    // and G. Changing a column weight demonstrably changes the public view.
    #[test]
    fn rep3_single_party_view_is_statistically_independent_of_secret_witness() -> Result<()> {
        let a = [1, 0, 0, 0, 1, 0];
        let b = [0, 1, 0, 0, 0, 1];
        assert_ne!(a, b);
        let fixed = [[17u32, 6, 4, 11, 21, 5], [7, 10, 15, 21, 8, 2]];
        let make = |w: [u32; 6]| {
            let d = array::from_fn(|i| w[i].wrapping_sub(fixed[0][i]).wrapping_sub(fixed[1][i]));
            let x = [fixed[0], fixed[1], d];
            array::from_fn::<_, 3, _>(|p| GramShare::new([x[p].to_vec(), x[(p + 1) % 3].to_vec()]))
        };
        let (left, right) = (make(a), make(b));
        assert_eq!(left[0].columns, right[0].columns);
        let states = || {
            array::from_fn::<_, 3, _>(|id| PartyState {
                id,
                coins: array::from_fn(|j| {
                    blake3::Hasher::new_keyed(&[((id + j) % 3) as u8; 32]).finalize_xof()
                }),
            })
        };
        // Fixed party-0 tapes and replicated components. Use the real
        // field encoder for a linear opening on the same binary inputs.
        let linear = |w: [u32; 6]| {
            states().map(|mut p| {
                let values = array::from_fn::<_, 6, _>(|i| match p.id {
                    0 | 1 => u64::from(fixed[p.id][i]),
                    _ => signed60(
                        i128::from(w[i]) - i128::from(fixed[0][i]) - i128::from(fixed[1][i]),
                    ),
                });
                p.masked(
                    values
                        .chunks_exact(3)
                        .map(|c| c.iter().copied().fold(0, add60)),
                )
            })
        };
        assert_eq!(linear(a), linear(b));
        assert_eq!(open(&mut ChannelStats::default(), linear(a)), [1, 1]);
        let mut masks = states().map(|mut p| p.random(12)[0].clone());
        let packets = |input: &[GramShare; 3], m: &[Vec<u8>; 3]| {
            array::from_fn::<_, 3, _>(|p| {
                input[p].masked_triangle(3, 2, [m[p].clone(), m[(p + 1) % 3].clone()])
            })
        };
        let expected = packets(&left, &masks);
        let actual = packets(&right, &masks);
        assert_eq!(expected[0], actual[0]);
        assert_ne!(expected[1], actual[1]);
        // Translation of the unseen edge tape is a bijection of *all*
        // 2^96 possibilities. Both incident keys stay fixed. Compare
        // all three encoded packets, not just their sum.
        for ((m, x), y) in masks[2]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(actual[1].as_chunks::<4>().0)
            .zip(expected[1].as_chunks::<4>().0)
        {
            *m = u32::from_le_bytes(*m)
                .wrapping_add(u32::from_le_bytes(*x))
                .wrapping_sub(u32::from_le_bytes(*y))
                .to_le_bytes();
        }
        assert_eq!(expected, packets(&right, &masks));
        let first = prove_rep3_gram_fold(3, 2, left)?;
        let other = prove_rep3_gram_fold(3, 2, right)?;
        assert_eq!(first.gram, other.gram);
        assert_eq!(first.shares[0], other.shares[0]);
        assert_ne!(first.gram, prove_rep3_gram_fold(3, 2, make([0; 6]))?.gram);
        Ok(())
    }
}

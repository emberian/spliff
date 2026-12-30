//! In-process three-party REP3 experiment. A party holds components p and
//! p+1. Only the input owner sees clear hints. Private links, authenticated
//! broadcast and one passive corruption are assumed. The transport counts
//! encoded payloads, including the pairwise seed exchange.
//!
//! The direct path (`direct`) produces a receipt under its own profile
//! tag 5. Sumcheck values and ties are hidden by exactly uniform pads, the
//! response by an exact shared rejection on the witness coordinates and by
//! each party's own Gaussian rejection on the rest, and the root by the
//! statistical budget of the free salt. `direct` states the parameters,
//! `lean/Spliff/CoSpliff.lean` what is proved. The Gram experiment (`gram`)
//! keeps `G` shared and opens nothing about it.
//!
//! Scope and assumptions
//!
//! * The tag identifies the checked parameters. It cannot certify how
//!   the producer sampled. The verifier has only upper bounds on the
//!   response, so anyone holding the witness can emit a valid tag-5
//!   receipt whose response leaks it.
//! * Participants see the exact root, mask images and ties. Lean bounds
//!   the root and rejected image distances averaged over keys, assuming
//!   coordinate entropy, slot collisions and key-independent rejection
//!   with probability at least 2^-128. The hash-dependent retry loop and
//!   simulation of the disclosed ties remain outside that theorem.
//! * Masks, zero sharings and shared bits are BLAKE3 expansions of
//!   256-bit seeds, so privacy between the parties is computational in
//!   that expansion.
//! * One passive corruption. There are no MACs and no security with
//!   abort. One process plays all three parties, without isolation, and
//!   no code here is constant time.
//!
//! Use synthetic inputs only.
use crate::{Result, Witness};
use spliff_core::{field::*, TableSpec};
use std::array;
use zeroize::{Zeroize, Zeroizing};

/// A full 68-round SIMON128/128 permutation with a public output.
/// The CLI evaluates its shared trace and returns it privately to the
/// input owner for the wide, single-row PCS proof.
pub fn simon128() -> Result<Witness> {
    crate::hashes::batch(crate::hashes::Hash::Simon128, 1, false)
}

mod direct;
mod gram;
mod trace;
pub use direct::{prove_rep3, Receipt};
pub use gram::{prove_rep3_gram_fold, share_matrix, GramFold, GramShare};
pub use trace::trace_rep3;

type Pair<T> = [T; 2];
type Three<T> = [T; 3];

// Each party owns its edge streams. Join in roster order before exchanging
// messages so worker scheduling cannot change the transcript.
fn map_parties<T: Send, U: Send>(
    parties: Three<T>,
    parallel: bool,
    f: impl Fn(T) -> U + Sync,
) -> Three<U> {
    if !parallel || rayon::current_num_threads() == 1 {
        return parties.map(f);
    }
    let [a, b, c] = parties;
    let (a, (b, c)) = rayon::join(|| f(a), || rayon::join(|| f(b), || f(c)));
    [a, b, c]
}

/// Sent bytes per participant. A broadcast costs one payload on a broadcast
/// channel, two payloads when sent separately to the other participants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChannelStats {
    pub rounds: usize,
    pub bytes_per_party: usize,
    pub broadcast_bytes_per_party: usize,
}

impl ChannelStats {
    pub fn wan_bytes_per_party(self) -> usize {
        self.bytes_per_party + self.broadcast_bytes_per_party
    }

    fn send(&mut self, packets: &Three<Vec<u8>>, broadcast: bool) {
        let n = packets[0].len();
        assert!(packets.iter().all(|b| b.len() == n));
        self.rounds += 1;
        self.bytes_per_party += n;
        if broadcast {
            self.broadcast_bytes_per_party += n;
        }
    }

    // p sends component p to p-1. Move ownership of each buffer.
    fn exchange(&mut self, mut packets: Three<Vec<u8>>) -> Three<Vec<u8>> {
        self.send(&packets, false);
        packets.rotate_left(1);
        packets
    }

    // The sender keeps its component for the next round.
    fn exchange_refs<'a>(&mut self, packets: &'a Three<Vec<u8>>) -> Three<&'a [u8]> {
        self.send(packets, false);
        let mut received = packets.each_ref().map(Vec::as_slice);
        received.rotate_left(1);
        received
    }

    fn broadcast(&mut self, packets: Three<Vec<u8>>) -> Three<Vec<u8>> {
        self.send(&packets, true);
        packets
    }

    pub fn plus(mut self, other: Self) -> Self {
        self.rounds += other.rounds;
        self.bytes_per_party += other.bytes_per_party;
        self.broadcast_bytes_per_party += other.broadcast_bytes_per_party;
        self
    }
}

fn entropy(buf: &mut [u8]) -> Result<()> {
    getrandom::fill(buf).map_err(|_| "co-SPLIFF entropy unavailable".into())
}

// One fresh stream per edge per session. All parties consume the two
// streams in lockstep, including rejection of noncanonical field words.
struct PartyState {
    id: usize,
    coins: Pair<blake3::OutputReader>,
}

impl PartyState {
    fn setup(channel: &mut ChannelStats) -> Result<Three<Self>> {
        let mut keys = Zeroizing::new([[0; 32]; 3]);
        entropy(keys.as_flattened_mut())?;
        let received = Zeroizing::new(channel.exchange(keys.each_ref().map(|k| k.to_vec())));
        Ok(array::from_fn(|id| Self {
            id,
            coins: [&keys[id], received[id].as_slice().try_into().unwrap()].map(|key| {
                blake3::Hasher::new_keyed(key)
                    .update(b"spliff/rep3/session/v1")
                    .finalize_xof()
            }),
        }))
    }

    fn random(&mut self, n: usize) -> Pair<Vec<u8>> {
        self.coins.each_mut().map(|rng| {
            let mut buf = vec![0; n];
            rng.fill(&mut buf);
            buf
        })
    }

    /// `n` canonical field elements from each edge stream. The two
    /// holders of a stream read the same block and then the same
    /// replacements for its noncanonical words, in order.
    fn uniform(&mut self, n: usize) -> Pair<Vec<u8>> {
        self.coins.each_mut().map(|rng| {
            let mut block = vec![0; n * 8];
            rng.fill(&mut block);
            for word in block.as_chunks_mut::<8>().0 {
                while u64::from_le_bytes(*word) >> 4 >= P60 {
                    rng.fill(word);
                }
                *word = (u64::from_le_bytes(*word) >> 4).to_le_bytes();
            }
            block
        })
    }

    fn masked(&mut self, values: impl ExactSizeIterator<Item = u64>) -> Vec<u8> {
        let [mut bytes, mut b] = self.uniform(values.len());
        for ((v, left), right) in values.zip(bytes.as_chunks_mut::<8>().0).zip(fields(&b)) {
            *left = add60(v, sub60(u64::from_le_bytes(*left), right)).to_le_bytes();
        }
        b.zeroize();
        bytes
    }
}

fn fields(buf: &[u8]) -> impl ExactSizeIterator<Item = u64> + '_ {
    buf.as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
}

fn open(channel: &mut ChannelStats, packets: Three<Vec<u8>>) -> Vec<u64> {
    let [a, b, c] = channel.broadcast(packets);
    fields(&a)
        .zip(fields(&b))
        .zip(fields(&c))
        .map(|((a, b), c)| add60(add60(a, b), c))
        .collect()
}

/// Private inputs delivered by the owner, independently of online proving.
/// Each component is bit-packed, row-major. The owner sends two to each
/// party, in a single fanout. Keep the three buffers at separate endpoints.
pub struct HintShare {
    rows: usize,
    bits: Pair<Vec<u8>>,
}

impl HintShare {
    pub fn new(rows: usize, bits: Pair<Vec<u8>>) -> Self {
        Self { rows, bits }
    }
}

impl Drop for HintShare {
    fn drop(&mut self) {
        self.bits.zeroize();
    }
}

pub fn share_hints(w: &Witness) -> Result<Three<HintShare>> {
    let streams = w.streams();
    let [s] = streams.as_slice() else {
        return Err("expected one input stream".into());
    };
    let [t] = w.srel.tables.as_slice() else {
        return Err("expected one relation table".into());
    };
    let rows = usize::try_from(s.total_rows())?;
    let pitch = rows.div_ceil(32);
    let nh = t.num_hints as usize;
    let n = rows.checked_mul(nh).ok_or("hint size")?.div_ceil(8);
    let words = rows
        .checked_mul(t.public_ties.div_ceil(32) as usize)
        .ok_or("public size")?;
    std::alloc::Layout::array::<u32>(words)?;
    std::alloc::Layout::array::<u32>(nh * pitch)?;
    let mut public = vec![0; words];
    let mut planes = Zeroizing::new(vec![0; nh * pitch]);
    s.fill_batch(0, rows, &mut public, &mut planes);
    let mut bits = Zeroizing::new(vec![0; 3 * n]);
    entropy(&mut bits[..2 * n])?;
    trace::pack_rows(&mut bits[2 * n..], rows, nh, |i, k| planes[i * pitch + k]);
    let (masks, last) = bits.split_at_mut(2 * n);
    let (left, right) = masks.split_at(n);
    for ((dst, a), b) in last.iter_mut().zip(left).zip(right) {
        *dst ^= a ^ b;
    }
    Ok(array::from_fn(|p| {
        HintShare::new(
            rows,
            array::from_fn(|j| {
                let start = (p + j) % 3 * n;
                bits[start..start + n].to_vec()
            }),
        )
    }))
}

/// Online traffic starts with pre-shared hints. The input owner and offline
/// traffic are separate to make end-to-end accounting reproducible.
#[derive(Default, Debug)]
pub struct Traffic {
    pub owner_bytes: usize,
    pub setup: ChannelStats,
    pub gates: ChannelStats,
    pub conversion: ChannelStats,
    pub proof: ChannelStats,
}

impl Traffic {
    pub fn online(&self) -> ChannelStats {
        self.gates.plus(self.conversion).plus(self.proof)
    }
    pub fn total(&self) -> ChannelStats {
        self.setup.plus(self.online())
    }
}

#[cfg(test)]
mod tests;

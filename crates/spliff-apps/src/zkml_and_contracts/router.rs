//! Single-byte integer ports. The Q4PM60K1 leaves are 32-byte digests
//! of native PM60 block images and tensor hashes. Do not interpret them
//! as single field elements or truncate them to a machine word.
use super::*;
#[cfg(test)]
use spliff_core::{b4, codec::DiscreteGaussian, field::B4_RANK, B4Ring, B4_N};
#[cfg(test)]
use std::sync::OnceLock;

pub(super) const KEY: &[u8] = include_bytes!("../../fixtures/qwen4/model.pub");
pub(super) const LAYERS: usize = 40;
pub(super) const SLOTS: usize = 8;
pub(super) const EXPERTS: usize = 256;
const LEAF_BYTES: usize = 32;
pub(super) const SLOT_BITS: usize = EXPERTS + LEAF_BYTES * 8;
const PRIVATE_NAME: &str = "qwen4-35b-a3b/unbound-replay-private";
const PUBLIC_NAME: &str = "qwen4-35b-a3b/unbound-replay-public";
pub(super) const UNBOUND_REPLAY_TAG: &[u8] = b"UNBOUND-ARITHMETIC-REPLAY\x01";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterPrivacy {
    /// Keep IDs in the private one-hot hints. Unbound replay salts each
    /// table's transcript and needs the same private seed for replay.
    PrivateMlweOneHot,
    /// Bind eight raw ID bytes per layer and token as public wires.
    PublicSchedule,
}

pub(super) fn leaf(layer: usize, id: u8) -> &'static [u8] {
    let off = 41 + (layer * EXPERTS + usize::from(id)) * LEAF_BYTES;
    &KEY[off..off + LEAF_BYTES]
}

fn one_hot(t: &mut TableSpec, base_wire: u32) {
    t.onehot_chunks.push(OneHotChunkSpec {
        base_wire,
        log_width: 8,
    });
}

fn write_hot(r: &mut Row, v: u8) -> [u64; 4] {
    let words = std::array::from_fn(|i| u64::from(i == usize::from(v / 64)) << (v % 64));
    for word in words {
        r.put(word, 64);
    }
    words
}

fn write_member(r: &mut Row, ids: &[u8], mut after: impl FnMut(&mut Row, u8)) {
    let mut member = [0u64; 4];
    for &id in ids {
        for (dst, word) in member.iter_mut().zip(write_hot(r, id)) {
            *dst |= word;
        }
        after(r, id);
    }
    for word in member {
        r.put(word, 64);
    }
}

// Each signed byte is its own integer equation. A whole 256-bit leaf
// therefore needs neither a modular lift nor 2^255-sized coefficients.
fn select_byte(t: &mut TableSpec, e: u32, out: u32, column: impl Fn(u8) -> u8) {
    linear(
        t,
        (0..=255u8)
            .map(|v| (e + u32::from(v), column(v) as i8))
            .filter(|&(_, k)| k != 0)
            .chain((0..7).map(|j| (out + j, -(1i8 << j))))
            .chain([(out + 7, 127), (out + 7, 1)]),
    );
}

fn layer_spec(layer: usize, privacy: RouterPrivacy) -> TableSpec {
    let public = if privacy == RouterPrivacy::PublicSchedule {
        64
    } else {
        0
    };
    let mut t = contracts::public_table(
        &format!("router_top8_layer_{layer}"),
        public,
        (SLOTS * SLOT_BITS + EXPERTS) as u32,
    );
    let base = |slot: usize| 2 + public + (slot * SLOT_BITS) as u32;
    for slot in 0..SLOTS {
        let e = base(slot);
        one_hot(&mut t, e);
        if public != 0 {
            select_byte(&mut t, e, 2 + 8 * slot as u32, |v| v);
        }
        for j in 0..LEAF_BYTES {
            select_byte(&mut t, e, e + EXPERTS as u32 + 8 * j as u32, |v| {
                leaf(layer, v)[j]
            });
        }
    }
    // A binary membership wire equals the integer multiplicity. This
    // excludes repeated experts without an outer product or a sort.
    for v in 0..EXPERTS as u32 {
        linear(
            &mut t,
            (0..SLOTS)
                .map(|slot| (base(slot) + v, 1))
                .chain([(base(SLOTS) + v, -1)]),
        );
    }
    t
}

pub(super) fn layer_table(
    w: &mut Witness,
    layer: usize,
    ids: Arc<Vec<u8>>,
    privacy: RouterPrivacy,
) {
    let spec = layer_spec(layer, privacy);
    let public = (privacy == RouterPrivacy::PublicSchedule).then(|| ids.as_ref().clone());
    w.output_table(spec, ids.len() / SLOTS, public, 1, move |i, r| {
        write_member(r, &ids[i * SLOTS..(i + 1) * SLOTS], |r, id| {
            if privacy == RouterPrivacy::PublicSchedule {
                r.bytes(leaf(layer, id));
                return;
            }
            let mut selected = [0; LEAF_BYTES];
            for v in 0..=255u8 {
                let mask = 0u8.wrapping_sub(u8::from(v == id));
                for (dst, &byte) in selected.iter_mut().zip(leaf(layer, v)) {
                    *dst |= byte & mask;
                }
            }
            r.bytes(&selected);
        });
    });
}

// Stable order on nonnegative binary32 values. One unit in the high
// part dominates all possible index differences, even at the pivot.
const ONE: u32 = 1f32.to_bits();
const KEY_BITS: u32 = 38;
pub(super) const SCORES: u32 = 2;
pub(super) const IDS: u32 = SCORES + 32 * EXPERTS as u32;
pub(super) const HOT: u32 = IDS + 64;
const MEMBER: u32 = HOT + 8 * 256;
const UPPER: u32 = MEMBER + 256;
const RANK: u32 = UPPER + 256 * 30;
const GAP: u32 = RANK + 8 * KEY_BITS;
const MARGIN: u32 = GAP + 7 * KEY_BITS;

#[derive(Clone)]
pub(crate) struct Decision {
    pub scores: [u32; EXPERTS],
    pub ids: [u8; SLOTS],
}

impl Decision {
    fn key(&self, id: u8) -> u64 {
        (u64::from(self.scores[id as usize]) << 8) | u64::from(!id)
    }

    fn ranked_keys(&self) -> [u64; SLOTS] {
        let mut keys = [0; SLOTS];
        for v in 0..=255u8 {
            let key = self.key(v);
            for (dst, id) in keys.iter_mut().zip(self.ids) {
                *dst |= key & 0u64.wrapping_sub(u64::from(v == id));
            }
        }
        keys
    }

    pub fn parse(raw: &[u8], ids: &[u8]) -> Result<Self> {
        if raw.len() != 4 * EXPERTS {
            return Err("router probability row size".into());
        }
        let scores =
            std::array::from_fn(|i| u32::from_le_bytes(raw[i * 4..][..4].try_into().unwrap()));
        if scores.iter().any(|&x| x > ONE) {
            return Err("invalid router probability".into());
        }
        let row = Self { scores, ids: ids.try_into()? };
        let ranks = row.ranked_keys();
        // The index suffix makes every key unique. Exactly seven keys
        // must outrank the pivot, in the claimed strict order.
        let above = (0..=255u8).filter(|&i| row.key(i) > ranks[SLOTS - 1]).count();
        if above != SLOTS - 1 || ranks.windows(2).any(|p| p[0] <= p[1]) {
            return Err("router ranks disagree with stable top eight".into());
        }
        Ok(row)
    }

    fn write(&self, r: &mut Row) {
        for score in self.scores {
            r.put(score.into(), 32);
        }
        r.bytes(&self.ids);
        write_member(r, &self.ids, |_, _| {});
        for score in self.scores {
            r.put((ONE - score).into(), 30);
        }
        let ranks = self.ranked_keys();
        for k in ranks {
            r.put(k, KEY_BITS as usize);
        }
        for pair in ranks.windows(2) {
            r.put(pair[0] - pair[1] - 1, KEY_BITS as usize);
        }
        for v in 0..EXPERTS {
            let gap = self.key(v as u8).wrapping_sub(ranks[SLOTS - 1]);
            r.put(gap & ((1 << KEY_BITS) - 1), KEY_BITS as usize);
        }
    }
}

pub(super) fn decisions(w: &mut Witness, rows: Vec<Decision>) -> u16 {
    let mut t = table("stable_top8_of_256", MARGIN + KEY_BITS * 256 - 2);
    for slot in 0..8 {
        let e = HOT + slot * 256;
        one_hot(&mut t, e);
        select_byte(&mut t, e, IDS + slot * 8, |i| i);
        let rank = RANK + slot * KEY_BITS;
        // Extract the selected 30-bit score, tie it to this exact ID,
        // and order consecutive ranks strictly.
        let mut low = Port::default();
        low.word(rank, 8, 1);
        low.word(IDS + slot * 8, 8, 1);
        low.add(1, -255);
        low.check(&mut t);
        // Exactly one product per bit can be nonzero. Select each bit
        // separately so even the sum of absolute coefficients is small.
        for b in 0..30 {
            let start = t.num_wires;
            for v in 0..256 {
                let a = e + v;
                let x = SCORES + v * 32 + b;
                let dst = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::And { dst, a, b: x });
                t.constraints.push(SparseRow::product(vec![(dst, 1)], a, x));
            }
            linear(
                &mut t,
                (start..start + 256)
                    .map(|w| (w, 1))
                    .chain([(rank + 8 + b, -1)]),
            );
        }
        if slot < 7 {
            let mut gap = Port::default();
            gap.word(rank, KEY_BITS, 1);
            gap.word(rank + KEY_BITS, KEY_BITS, -1);
            gap.word(GAP + slot * KEY_BITS, KEY_BITS, -1);
            gap.add(1, -1);
            gap.check(&mut t);
        }
    }
    for v in 0..256 {
        let score = SCORES + 32 * v;
        let mut range = Port::default();
        range.word(score, 32, 1);
        range.word(UPPER + v * 30, 30, 1);
        range.add(1, -i64::from(ONE));
        range.check(&mut t);
        linear(
            &mut t,
            (0..8)
                .map(|j| (HOT + j * 256 + v, 1))
                .chain([(MEMBER + v, -1)]),
        );
        // key - pivot + (1 - member) * 2^38 must fit in 38 bits.
        // Thus selected keys are >= pivot, all others strictly below it.
        let mut m = Port::default();
        m.word(score, 30, 256);
        m.add(1, 255 - i64::from(v));
        m.word(RANK + 7 * KEY_BITS, KEY_BITS, -1);
        m.add(MEMBER + v, -(1i64 << KEY_BITS));
        m.encode(1, 1i64 << KEY_BITS);
        m.word(MARGIN + v * KEY_BITS, KEY_BITS, -1);
        m.check(&mut t);
    }
    w.table(t, rows.len(), move |i, r| rows[i].write(r))
}

// One 65536-bit block holds 32 tokens. Each e_slot is the coefficient
// vector of X^id. Compute C = A_blk e + A_s s + error in both B4 limbs.
// The MLWE secret and error are fresh for every block. Absorb C in
// canonical rank/prime/frequency order. Replay reconstructs the same C
// from the checked schedule and the *private* seed, never from public IDs.
#[cfg(test)]
fn commitment(ids: &[Arc<Vec<u8>>], seed: &[u8; 32]) -> Result<[u8; 32]> {
    let mut coins = blake3::Hasher::new_keyed(seed);
    coins.update(b"spliff/qwen4/router/blinds/v1");
    for layer in ids {
        coins
            .update(&(layer.len() as u64).to_le_bytes())
            .update(layer);
    }
    let mut gaussian = DiscreteGaussian::new(4, coins.finalize_xof()).ok_or("MLWE sampler")?;
    let mut noise = || {
        let mut ring = B4Ring::default();
        for i in 0..B4_N {
            let x = gaussian.sample();
            ring.p1[i] = x.rem_euclid(i64::from(b4::PRIMES[0])) as u32;
            ring.p2[i] = x.rem_euclid(i64::from(b4::PRIMES[1])) as u32;
        }
        b4::transform(&mut ring, false);
        ring
    };
    // Only public material is shared across requests. An entire slot is
    // one of 256 possible monomials, including on the final partial block.
    static KEY_COLUMNS: OnceLock<Vec<B4Ring>> = OnceLock::new();
    static MONOMIALS: OnceLock<Vec<B4Ring>> = OnceLock::new();
    let key = KEY_COLUMNS.get_or_init(|| b4::key(EXPERTS + B4_RANK));
    let monomials = MONOMIALS.get_or_init(|| {
        (0..EXPERTS)
            .map(|i| {
                let mut v = B4Ring::default();
                v.p1[i] = 1;
                v.p2[i] = 1;
                b4::transform(&mut v, false);
                v
            })
            .collect()
    });
    let mut digest = blake3::Hasher::new_derive_key("spliff/qwen4/router/b4/v1");
    for layer in ids {
        digest.update(&(layer.len() as u64).to_le_bytes());
        for block in layer.chunks(EXPERTS) {
            let mut sums = [[0u128; B4_N * 2]; B4_RANK];
            for (col, keys) in key.chunks_exact(B4_RANK).enumerate() {
                let random;
                let v = if col >= EXPERTS {
                    random = noise();
                    &random
                } else if let Some(&id) = block.get(col) {
                    &monomials[usize::from(id)]
                } else {
                    continue;
                };
                for (acc, a) in sums.iter_mut().zip(keys) {
                    for i in 0..B4_N {
                        acc[i] += u128::from(v.p1[i]) * u128::from(a.p1[i]);
                        acc[B4_N + i] += u128::from(v.p2[i]) * u128::from(a.p2[i]);
                    }
                }
            }
            for row in sums {
                let err = noise();
                for (limb, e) in [&err.p1, &err.p2].into_iter().enumerate() {
                    for i in 0..B4_N {
                        let c = (row[B4_N * limb + i] + u128::from(e[i]))
                            % u128::from(b4::PRIMES[limb]);
                        digest.update(&(c as u32).to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(*digest.finalize().as_bytes())
}

pub(super) fn witness(
    ids: &[Arc<Vec<u8>>],
    tokens: usize,
    privacy: RouterPrivacy,
) -> Result<Witness> {
    if ids.len() != LAYERS
        || ids.iter().any(|layer| layer.len() != tokens * SLOTS)
        || KEY.len() != 41 + LAYERS * EXPERTS * LEAF_BYTES
        || !KEY.starts_with(b"Q4PM60K1\x28")
    {
        return Err("invalid full Qwen router or PM60 key layout".into());
    }
    // Unbound replay does not wire router leaves or BLAKE3 weight trees into
    // dot-product rows; never emit unverified model/request/authenticated flags
    // or host-only commitments into its statement. For cryptographically bound
    // model/weight/router proofs, use `qwen4_35b::{Projections, routers, greedy}`.
    let data = [UNBOUND_REPLAY_TAG, &[tokens as u8]].concat();
    let name = match privacy {
        RouterPrivacy::PublicSchedule => PUBLIC_NAME,
        RouterPrivacy::PrivateMlweOneHot => PRIVATE_NAME,
    };
    let mut w = Witness::new(name, &data);
    for (layer, route) in ids.iter().enumerate() {
        layer_table(&mut w, layer, route.clone(), privacy);
    }
    Ok(w)
}

// The engine also publishes a digest of *each* table's B4 transcript.
// Give each one independent private randomness so replaying a guessed
// route with the public statement does not reproduce those digests.
// Spread the 256 bits across rows, adding one hint plane to large tables.
struct Salted {
    source: Box<dyn TableInputStream>,
    planes: usize,
    width: usize,
    salt: Zeroizing<[u8; 32]>,
}
impl TableInputStream for Salted {
    fn total_rows(&self) -> u64 {
        self.source.total_rows()
    }
    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        let stride = count.div_ceil(32);
        let (data, extra) = hints.split_at_mut(self.width * stride);
        self.source.fill_batch(start, count, public, data);
        extra.fill(0);
        for lane in 0..count {
            let base = (start as usize + lane) * self.planes;
            if base >= 256 {
                break;
            }
            for j in 0..self.planes.min(256 - base) {
                let b = base + j;
                let bit = (self.salt[b / 8] >> (b % 8)) & 1;
                extra[j * stride + lane / 32] |= u32::from(bit) << (lane % 32);
            }
        }
    }
}

pub(super) fn salt_transcripts(w: &mut Witness, seed: &[u8; 32]) {
    let mut prf = blake3::Hasher::new_keyed(seed)
        .update(b"spliff/qwen4/panels/v1")
        .update(&w.statement)
        .finalize_xof();
    for (t, source) in w.srel.tables.iter_mut().zip(std::mem::take(&mut w.streams)) {
        let planes = 256usize.div_ceil(source.total_rows() as usize);
        let mut salt = Zeroizing::new([0; 32]);
        prf.fill(&mut salt[..]);
        let width = t.num_hints as usize;
        for _ in 0..planes {
            t.forward_schedule.push(BitSliceOp::Hint {
                dst: t.num_wires,
                hint_idx: t.num_hints,
            });
            t.num_hints += 1;
            t.num_wires += 1;
        }
        // Wrap the existing stream without touching any public or gate wire.
        w.streams.push(Box::new(Salted {
            source,
            planes,
            width,
            salt,
        }));
    }
}

const LUT_BITS: [usize; 3] = [8, 11, 13];
pub(super) fn activation(which: usize, addr: u8) -> i32 {
    match which {
        0 => tables::SILU_TABLE[addr as usize],
        1 => ((1 << 20) / (1 + i32::from(addr))).isqrt(),
        2 => tables::EXP_TABLE[addr as usize],
        _ => unreachable!(),
    }
}

pub(super) fn activation_spec() -> TableSpec {
    let mut t = table(
        "activation_byte",
        (3 * (EXPERTS + 8) + LUT_BITS.iter().sum::<usize>()) as u32,
    );
    let mut e = 2;
    for (which, bits) in LUT_BITS.into_iter().enumerate() {
        one_hot(&mut t, e);
        let addr = e + EXPERTS as u32;
        select_byte(&mut t, e, addr, |v| v);
        let mut terms = vec![];
        for v in 0..=255u8 {
            let value = activation(which, v);
            for shift in [0u8, 7] {
                let k = (value / (1 << shift)) % 128;
                if k != 0 {
                    terms.push((e + u32::from(v), k as i8, shift));
                }
            }
        }
        for b in 0..bits {
            let k = if which == 0 && b == bits - 1 { 1 } else { -1 };
            terms.push((addr + 8 + b as u32, k, b as u8));
        }
        t.constraints.push(SparseRow::weighted(terms));
        e = addr + 8 + bits as u32;
    }
    t
}

pub(super) fn put_activations(r: &mut Row, addresses: [u8; 3]) {
    for (which, addr) in addresses.into_iter().enumerate() {
        let bits = LUT_BITS[which];
        write_hot(r, addr);
        r.put(addr.into(), 8);
        r.put((activation(which, addr) as u64) & ((1 << bits) - 1), bits);
    }
}

// Q4INDEX1 pairs a content hash with a PM60 image hash for every part.
// Authenticate the four ordered records of each expert against Q4PM60K1.
// Only the two packed W4 tensors are consumed by our integer projections.
pub(super) fn catalog(raw: &[u8]) -> Result<std::collections::HashMap<String, &[u8]>> {
    let mut bytes = raw
        .strip_prefix(b"Q4INDEX1\x28")
        .ok_or("expected full Q4INDEX1")?;
    let mut records = std::collections::HashMap::new();
    let mut hashes = vec![blake3::Hasher::new_derive_key("Q4/expert/v1"); LAYERS * EXPERTS];
    for part in layout::layout() {
        let expert = part.name.contains(".mlp.experts.");
        let size = if expert { EXPERTS * 64 } else { 64 };
        let data = bytes.get(..size).ok_or("truncated Q4INDEX1")?;
        bytes = &bytes[size..];
        if expert {
            let layer: usize = part.name.split('.').nth(1).ok_or("expert layer")?.parse()?;
            for (v, record) in data.chunks_exact(64).enumerate() {
                hashes[layer * EXPERTS + v]
                    .update(part.name.as_bytes())
                    .update(&[0, v as u8])
                    .update(record);
            }
        }
        records.insert(part.name, data);
    }
    if !bytes.is_empty()
        || hashes
            .iter()
            .enumerate()
            .any(|(i, h)| h.finalize().as_bytes() != leaf(i / EXPERTS, i as u8))
    {
        return Err("expert catalog disagrees with the pinned PM60 key".into());
    }
    Ok(records)
}

pub(super) fn authenticate_pages(
    weights: &File,
    bytes: usize,
    ids: &[u8],
    records: &[u8],
) -> Result<Vec<Option<blake3::Hash>>> {
    if !bytes.is_multiple_of(PAGE) || bytes == 0 || records.len() != EXPERTS * 64 {
        return Err("invalid expert page layout".into());
    }
    let mut pages = vec![None; EXPERTS * (bytes / PAGE)];
    for &v in ids {
        let v = usize::from(v);
        let first = v * (bytes / PAGE);
        if pages[first].is_some() {
            continue;
        }
        let packed = read(weights, (v * bytes) as u64, bytes)?;
        if blake3::hash(&packed).as_bytes() != &records[v * 64..v * 64 + 32] {
            return Err("active expert does not open the PM60 catalog".into());
        }
        for (dst, page) in pages[first..].iter_mut().zip(packed.chunks_exact(PAGE)) {
            *dst = Some(blake3::hash(page));
        }
    }
    Ok(pages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const RANKS: [u8; 8] = [0, 12, 18, 34, 44, 128, 199, 255];

    fn row(w: &Witness, table: usize, i: u64) -> (Vec<bool>, Vec<bool>) {
        let t = &w.srel.tables[table];
        let mut p = vec![0; t.public_ties.div_ceil(32) as usize];
        let mut h = vec![0; t.num_hints as usize];
        w.streams()[table].fill_batch(i, 1, &mut p, &mut h);
        let public: Vec<_> = (0..t.public_ties as usize)
            .map(|j| p[j / 32] >> (j % 32) & 1 != 0)
            .collect();
        let hints: Vec<_> = h.into_iter().map(|v| v != 0).collect();
        assert!(
            t.check_forward_satisfies_matrix(&public, &hints),
            "{} row {i}",
            t.name
        );
        (public, hints)
    }

    fn linear_only(t: &TableSpec) {
        assert!(t.constraints.iter().all(|g| g.is_linear()));
        assert!(t
            .forward_schedule
            .iter()
            .all(|op| matches!(op, BitSliceOp::Hint { .. })));
        assert!(t.onehot_chunks.iter().all(|c| c.log_width == 8));
    }

    #[test]
    fn route_and_leaf_must_agree() {
        let mut w = Witness::new("router", &[]);
        layer_table(
            &mut w,
            39,
            Arc::new(RANKS.repeat(33)),
            RouterPrivacy::PrivateMlweOneHot,
        );
        let t = &w.srel.tables[0];
        linear_only(t);
        assert_eq!(t.onehot_chunks.len(), 8);
        let (_, h) = row(&w, 0, 32);
        for slot in 0..SLOTS {
            let start = slot * SLOT_BITS;
            assert!(h[start + RANKS[slot] as usize]);
            for changed in [
                start + RANKS[slot] as usize,
                start + 1,
                start + EXPERTS + 255,
            ] {
                let mut bad = h.clone();
                bad[changed] ^= true;
                assert!(!t.check_forward_satisfies_matrix(&[], &bad));
            }
        }
        let mut bad = h.clone();
        bad.copy_within(0..SLOT_BITS, SLOT_BITS);
        bad[SLOT_BITS * SLOTS + RANKS[1] as usize] = false;
        assert!(!t.check_forward_satisfies_matrix(&[], &bad));
        let mut swapped = h.clone();
        // Preserve membership and all one-hot equations, swap only IDs.
        for i in 0..EXPERTS {
            swapped.swap(i, SLOT_BITS + i);
        }
        assert!(!t.check_forward_satisfies_matrix(&[], &swapped));
        let mut public = Witness::new("router", &[]);
        layer_table(
            &mut public,
            39,
            Arc::new(RANKS.to_vec()),
            RouterPrivacy::PublicSchedule,
        );
        assert_eq!(public.statement[..8], RANKS);
        let (mut p, hints) = row(&public, 0, 0);
        assert_eq!(hints, h);
        p[0] ^= true;
        assert!(!public.srel.tables[0].check_forward_satisfies_matrix(&p, &h));
    }

    #[test]
    fn private_image_changes_with_blinds_or_schedule() -> Result<()> {
        let ids = [Arc::new(RANKS.repeat(33))];
        let a = commitment(&ids, &[1; 32])?;
        assert_eq!(commitment(&ids, &[1; 32])?, a);
        assert_ne!(commitment(&ids, &[2; 32])?, a);
        let mut changed = ids[0].as_ref().clone();
        changed.swap(257, 258);
        assert_ne!(commitment(&[Arc::new(changed)], &[1; 32])?, a);
        Ok(())
    }

    fn private_fixture() -> Result<Witness> {
        let ids = Arc::new(
            (0..33)
                .flat_map(|i| RANKS.map(|v| v.wrapping_add(i)))
                .collect(),
        );
        let seed = [19; 32];
        let digest = commitment(std::slice::from_ref(&ids), &seed)?;
        let mut w = Witness::new(PRIVATE_NAME, &digest);
        layer_table(&mut w, 0, ids, RouterPrivacy::PrivateMlweOneHot);
        w.table(activation_spec(), 129, |i, r| {
            put_activations(r, [i as u8, 0, 255 - i as u8])
        });
        salt_transcripts(&mut w, &seed);
        Ok(w)
    }

    #[test]
    fn cpu_fold_binds_private_router_and_luts() -> Result<()> {
        use spliff_prover::{FusedTableEngine, ProveError};
        let w = private_fixture()?;
        assert!(matches!(
            spliff_prover::links::prove(&w.srel, &w.statement, &w.streams()),
            Err(ProveError::Unsupported)
        ));
        let cpu = spliff_cpu::CpuEngine::new();
        let vk = spliff_verify::VerifierKey::from_srel(w.srel.clone());
        let mut states: Vec<_> = w
            .srel
            .tables
            .iter()
            .zip(w.streams())
            .enumerate()
            .map(|(i, (t, s))| {
                let mut hash = blake3::Hasher::new_keyed(&vk.vk_digest);
                hash.update(blake3::hash(&w.statement).as_bytes())
                    .update(&(i as u32).to_le_bytes());
                cpu.prove_table_fused(i as u16, t, s, hash.finalize().as_bytes(), QWEN_PRIVACY)
            })
            .collect();
        spliff_prover::cascade::replay_binding(&vk, &w.statement, &states).unwrap();
        for (idx, wire) in [(0, 2), (0, 2 + EXPERTS), (1, 2 + EXPERTS + 8)] {
            states[idx].folded_z[wire] += 1;
            assert!(matches!(
                spliff_prover::cascade::replay_binding(&vk, &w.statement, &states),
                Err(ProveError::InvalidRow)
            ));
            states[idx].folded_z[wire] -= 1;
        }
        Ok(())
    }

    #[test]
    #[ignore = "full PM60 terminal opening and independent CPU replay"]
    fn private_router_receipt() -> Result<()> {
        let w = private_fixture()?;
        let cpu = spliff_cpu::CpuEngine::new();
        let vk = spliff_verify::VerifierKey::from_srel(w.srel.clone());
        let binding =
            spliff_prover::replay_relation(&cpu, &vk, &w.statement, &w.streams(), QWEN_PRIVACY)
                .unwrap();
        let proof = spliff_prover::try_prove_relation(
            &cpu,
            &w.srel,
            &w.statement,
            &w.streams(),
            QWEN_PRIVACY,
        )
        .unwrap();
        assert!(!vk.verify(&w.statement, &proof));
        assert!(vk.verify_folded(&w.statement, &proof, &binding));
        let mut bad = w.statement.clone();
        let offset = bad.len() - 17;
        bad[offset] ^= 1;
        assert!(!vk.verify_folded(&bad, &proof, &binding));
        Ok(())
    }

    #[test]
    fn byte_ports_exhaustive() {
        let mut w = Witness::new("lut", &[]);
        w.table(activation_spec(), 256, |i, r| {
            put_activations(r, [i as u8; 3])
        });
        let t = &w.srel.tables[0];
        linear_only(t);
        assert!(w.srel.shout_roms.is_empty());
        assert_eq!(t.onehot_chunks.len(), 3);
        for i in 0..256 {
            let (_, mut h) = row(&w, 0, i);
            for c in &t.onehot_chunks {
                for pos in [c.base_wire - 2 + 256, c.base_wire - 2 + 264] {
                    h[pos as usize] ^= true;
                    assert!(!t.check_forward_satisfies_matrix(&[], &h));
                    h[pos as usize] ^= true;
                }
            }
        }
    }

    #[test]
    fn authenticate_only_selected_pages() -> Result<()> {
        let path = std::env::temp_dir().join(format!("spliff-pages-{}", std::process::id()));
        let mut f = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        std::fs::remove_file(&path)?;
        let mut records = vec![0; 64 * EXPERTS];
        let data = vec![19; PAGE];
        f.write_all(&data)?;
        records[..32].copy_from_slice(blake3::hash(&data).as_bytes());
        let pages = authenticate_pages(&f, PAGE, &[0, 0], &records)?;
        assert_eq!(pages[0], Some(blake3::hash(&data)));
        assert!(pages[1..].iter().all(Option::is_none));
        records[0] ^= 1;
        assert!(authenticate_pages(&f, PAGE, &[0], &records).is_err());
        assert!(catalog(b"Q4INDEX1\x28").is_err());
        Ok(())
    }

    // Sparse W4 files share two inodes. Expert 255 alone has a nonzero
    // first weight. This exercises production geometry and actual routed
    // addressing without requiring the pretrained checkpoint.
    #[test]
    fn full_layout_private_and_public() -> Result<()> {
        let root = std::env::temp_dir().join(format!("spliff-qwen-{}", std::process::id()));
        std::fs::create_dir(&root)?;
        struct Fixture<'a>(&'a Path);
        impl Drop for Fixture<'_> {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(self.0);
            }
        }
        let _fixture = Fixture(&root);
        let weights = root.join("weights");
        std::fs::create_dir(&weights)?;
        let g = layout::geometry(&layout::layout());
        let mut file = File::create(root.join("projections"))?;
        file.set_len(g.projection_bytes)?;
        for (off, b) in &g.trace.headers {
            file.seek(SeekFrom::Start(*off))?;
            file.write_all(b)?;
        }
        let tokens = 64;
        let mut scores = [0u8; 1024];
        for v in RANKS {
            let pos = 4 * usize::from(v);
            scores[pos..pos + 4].copy_from_slice(&0.125f32.to_le_bytes());
        }
        for route in &g.trace.routers {
            file.seek(SeekFrom::Start(route.probabilities))?;
            file.write_all(&scores.repeat(tokens))?;
            file.seek(SeekFrom::Start(route.ranks))?;
            file.write_all(&RANKS.repeat(tokens))?;
        }
        for m in g.trace.projections.iter().filter(|m| m.experts == 256) {
            let size = 128 * u64::from(m.width) * u64::from(m.rows);
            let target = weights.join(size.to_string());
            if !target.exists() {
                let mut tensor = File::create(&target)?;
                tensor.set_len(size)?;
                tensor.seek(SeekFrom::Start(255 * (size / 256)))?;
                tensor.write_all(&[3])?;
            }
            std::fs::hard_link(&target, weights.join(&m.name))?;
            // Byte zero is -128. Only the final routed slot uses expert 255.
            for i in 0..tokens {
                let rank = i * SLOTS + SLOTS - 1;
                file.seek(SeekFrom::Start(
                    m.products + 4 * rank as u64 * u64::from(m.rows),
                ))?;
                file.write_all(&(-384i32).to_le_bytes())?;
            }
        }
        std::fs::write(root.join("router.seed"), [29; 32])?;
        assert!(qwen_with_catalog(
            &root,
            tokens,
            None,
            RouterPrivacy::PrivateMlweOneHot,
            b"Q4INDEX1\x28"
        )
        .is_err());
        let w = qwen_tokens(&root, tokens)?;
        assert!(w.statement.starts_with(b"SPLIFF-APP"));
        assert!(w.srel.shout_roms.is_empty());
        let regions = &w.srel.hotwire.as_ref().unwrap().regions;
        assert_eq!(regions.len(), 4);
        assert_eq!(w.srel.tables.len(), LAYERS + regions.len() + 1);
        for (spec, stream) in w.srel.tables.iter().zip(w.streams()) {
            let pack = b4::layout(spec.num_wires as usize).unwrap().0;
            assert!(stream.total_rows().div_ceil(pack as u64) <= i32::MAX as u64 / 127);
        }
        for layer in 0..LAYERS {
            let t = &w.srel.tables[layer];
            assert_eq!(t.public_ties, 0);
            linear_only(t);
            row(&w, layer, 15);
        }
        let dots: u64 = regions
            .iter()
            .map(|r| w.streams()[r.0 as usize].total_rows())
            .sum();
        assert_eq!(dots as usize, LAYERS * tokens * SLOTS * (1024 * 4 + 2048));
        assert_eq!(
            dots as usize * 32,
            LAYERS * tokens * EXPERTS * (1024 * 4 + 2048)
        );
        for region in regions {
            let id = region.0 as usize;
            for i in [0, 3, 4096, 8191, w.streams()[id].total_rows() - 1] {
                row(&w, id, i);
            }
            let h = row(&w, id, 7 * 4096).1;
            assert_eq!(h[..4], [true, true, false, false]);
            row(&w, id, 7 * 4096 + 3);
            row(&w, id, (tokens * SLOTS * 4096 + 7 * 2048) as u64);
        }
        let lut = LAYERS + regions.len();
        row(&w, lut, w.streams()[lut].total_rows() - 1);
        let last = row(&w, 39, 15).1;
        drop(w);
        let public = qwen_with_router(&root, tokens, None, RouterPrivacy::PublicSchedule)?;
        assert!(matches!(
            spliff_prover::links::prove(&public.srel, &public.statement, &public.streams()),
            Err(spliff_prover::ProveError::Unsupported)
        ));
        assert_eq!(
            public.statement[..LAYERS * tokens * SLOTS],
            RANKS.repeat(LAYERS * tokens)
        );
        let plain = row(&public, 39, 15).1;
        assert_eq!(plain, last[..plain.len()]);
        // Change the first recorded rank without changing the scores.
        file.seek(SeekFrom::Start(g.trace.routers[0].ranks))?;
        file.write_all(&[1])?;
        assert!(qwen_tokens(&root, tokens).is_err());
        Ok(())
    }
}

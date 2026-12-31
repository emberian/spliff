//! Hash compression inputs shared by throughput, signature and ledger jobs.
//! All block words are in the native message order of the compression function.
use super::*;
use std::array::from_fn;

pub(crate) const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
/// Committed row widths, including public inputs, constants and cleared scratch.
pub const SHA_BITS: u32 = 20_465;
pub const BLAKE_BITS: u32 = 15_962;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hash {
    Sha256,
    Blake3,
    Simon128,
    Keccak,
}
impl Hash {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "sha256" => Self::Sha256,
            "blake3" => Self::Blake3,
            "simon128" => Self::Simon128,
            "keccak" => Self::Keccak,
            _ => return Err(format!("unknown hash {s}").into()),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
            Self::Simon128 => "simon128",
            Self::Keccak => "keccak",
        }
    }
}

/// What a SHA-256 or BLAKE3 batch row says about its chaining value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chaining {
    /// Eight weighted rows equate the chaining value with the initial value,
    /// word by word.
    PinnedIv,
    /// The chaining value is a private input like the block. A row then
    /// says only that its output lies in the image of the compression
    /// function: some chaining value and some block are mapped to it.
    Free,
}

#[derive(Clone, Copy, zeroize::Zeroize)]
pub(crate) struct Block {
    pub cv: [u32; 8],
    pub words: [u32; 16],
    pub len: u32,
    pub flags: u32,
    pub counter: u64,
}

impl Block {
    pub(crate) fn field(&self, j: usize) -> u32 {
        match j {
            0..8 => self.cv[j],
            8..24 => self.words[j - 8],
            24 => self.len,
            25 => self.flags,
            26 => self.counter as u32,
            27 => (self.counter >> 32) as u32,
            _ => unreachable!(),
        }
    }

    pub fn new(cv: [u32; 8], bytes: &[u8], flags: u32) -> Self {
        let mut buf = [0; 64];
        buf[..bytes.len()].copy_from_slice(bytes);
        let words = from_fn(|i| {
            let a = buf[i * 4..i * 4 + 4].try_into().unwrap();
            u32::from_le_bytes(a)
        });
        Self {
            cv,
            words,
            len: bytes.len() as u32,
            flags,
            counter: 0,
        }
    }

    pub fn sha(&self) -> [u32; 8] {
        let mut cv = self.cv;
        let mut block = [0; 64];
        for (chunk, w) in block.chunks_exact_mut(4).zip(self.words) {
            chunk.copy_from_slice(&w.to_be_bytes());
        }
        sha2::compress256(&mut cv, &[block.into()]);
        cv
    }

    pub fn blake(&self) -> [u32; 8] {
        self.blake16()[..8].try_into().unwrap()
    }

    pub fn blake16(&self) -> [u32; 16] {
        let mut state = [0; 16];
        state[..8].copy_from_slice(&self.cv);
        state[8..12].copy_from_slice(&IV[..4]);
        state[12] = self.counter as u32;
        state[13] = (self.counter >> 32) as u32;
        state[14] = self.len;
        state[15] = self.flags;
        let mut msg = self.words;
        for _ in 0..7 {
            for i in 0..8 {
                let a = i % 4;
                let b = 4 + (a + i / 4) % 4;
                let c = 8 + (a + 2 * (i / 4)) % 4;
                let d = 12 + (a + 3 * (i / 4)) % 4;
                for (k, p, q) in [(0, 16, 12), (1, 8, 7)] {
                    state[a] = state[a].wrapping_add(state[b]).wrapping_add(msg[i * 2 + k]);
                    state[d] = (state[d] ^ state[a]).rotate_right(p);
                    state[c] = state[c].wrapping_add(state[d]);
                    state[b] = (state[b] ^ state[c]).rotate_right(q);
                }
            }
            msg = PERM.map(|i| msg[i]);
        }
        from_fn(|i| {
            if i < 8 {
                state[i] ^ state[i + 8]
            } else {
                state[i] ^ self.cv[i - 8]
            }
        })
    }
}

const PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

pub(crate) fn sha_chain(
    trace: &mut impl Extend<Block>,
    mut cv: [u32; 8],
    prefix: usize,
    parts: &[&[u8]],
) -> [u8; 32] {
    let bits = parts
        .iter()
        .try_fold(prefix as u64, |n, p| n.checked_add(p.len() as u64))
        .and_then(|n| n.checked_mul(8))
        .expect("SHA-256 message too long");
    let mut compress = |buf: &[u8; 64]| {
        let mut b = Block::new(cv, buf, 0);
        b.words = b.words.map(u32::swap_bytes);
        cv = b.sha();
        trace.extend([b]);
    };
    let mut buf = [0; 64];
    let mut used = 0;
    for mut part in parts.iter().copied() {
        while !part.is_empty() {
            let n = (64 - used).min(part.len());
            buf[used..used + n].copy_from_slice(&part[..n]);
            used += n;
            part = &part[n..];
            if used == 64 {
                compress(&buf);
                used = 0;
            }
        }
    }
    buf[used] = 128;
    buf[used + 1..].fill(0);
    if used >= 56 {
        compress(&buf);
        buf.fill(0);
    }
    buf[56..].copy_from_slice(&bits.to_be_bytes());
    compress(&buf);
    from_fn(|i| cv[i / 4].to_be_bytes()[i % 4])
}

const SIMON_KEYS: [u64; 68] = {
    let mut keys = [0; 68];
    keys[0] = 0x0706050403020100;
    keys[1] = 0x0f0e0d0c0b0a0908;
    let mut i = 0;
    while i < 66 {
        let k: u64 = keys[i + 1];
        let z = ((0x17369f885192c0ef5u128 >> i) & 1) as u64;
        keys[i + 2] = keys[i] ^ k.rotate_right(3) ^ k.rotate_right(4) ^ !3 ^ z;
        i += 1;
    }
    keys
};

pub(crate) fn simon([mut a, mut b]: [u64; 2]) -> [u64; 2] {
    for k in SIMON_KEYS {
        (a, b) = (
            b ^ (a.rotate_left(1) & a.rotate_left(8)) ^ a.rotate_left(2) ^ k,
            a,
        );
    }
    [a, b]
}

/// Reproducible, independently addressable rows for throughput runs. Compact
/// and FastBool use the same seed, order and public outputs. Keccak has
/// different row counts.
///
/// One row has a public output `D` and a private input. It proves that the
/// prover knows an input with:
///
/// * `Sha256`: `D = compress(IV, B)` for sixteen 32-bit words `B`, where
///   `compress` is the FIPS 180-4 compression function with its final
///   addition of the chaining value, and `IV` the initial hash value. `B`
///   is one raw 512-bit block. The relation fixes neither padding nor a
///   length, so `D` is the SHA-256 state after the first block of any
///   message that begins with `B`. It is the SHA-256 digest of a message
///   only if `B` itself ends in the padding of a message of at most 55
///   bytes, which the relation does not require and the generated blocks
///   do not. The statement holds the eight words of `D` little-endian
///   (a SHA-256 digest writes each word big-endian).
/// * `Blake3`: `D = BLAKE3(B)`, the 32-byte hash of a 64-byte message `B`.
///   That is one compression whose key words are the initial value, with
///   counter 0, block length 64 and the flags CHUNK_START, CHUNK_END and
///   ROOT, all constants of the table.
/// * `Simon128`: `D = SIMON128/128(P)` for one 128-bit block `P` under the
///   fixed key `0x0f0e..0100`. There is no chaining value. The key is a
///   constant of the relation, so anyone can decrypt `D`.
/// * `Keccak`: `D = Keccak-f[1600](S)` with all 1,600 bits of `D` public
///   and the whole state `S` private. There is no chaining value, rate,
///   capacity or padding: this is the permutation, and every `D` has one
///   preimage that anyone can compute. It is not SHA-3 or SHAKE of a message.
///
/// For SHA-256 and BLAKE3 the chaining value is pinned ([Chaining::PinnedIv]).
/// [compression_batch] leaves it free.
pub fn batch(hash: Hash, n: usize, fast_bool: bool) -> Result<Witness> {
    batch_with(hash, n, fast_bool, Chaining::PinnedIv)
}

/// The SHA-256 or BLAKE3 batch with a free chaining value: a row proves
/// that some `(cv, B)` satisfies `D = compress(cv, B)`, which is a statement
/// about the compression function and not about a hash. For BLAKE3 the
/// counter, block length and flags stay the constants of [batch]. These are
/// the tables of `srel/sha256.srel` and `srel/blake3.srel`. Inputs,
/// outputs and statement bytes equal those of [batch].
pub fn compression_batch(hash: Hash, n: usize, fast_bool: bool) -> Result<Witness> {
    if !matches!(hash, Hash::Sha256 | Hash::Blake3) {
        return Err(format!("{} has no chaining value", hash.name()).into());
    }
    batch_with(hash, n, fast_bool, Chaining::Free)
}

fn batch_with(hash: Hash, n: usize, fast_bool: bool, chaining: Chaining) -> Result<Witness> {
    if !(1..=65536).contains(&n) {
        return Err("hash rows must be in 1..=65536".into());
    }
    use rayon::prelude::*;

    let mut seed = blake3::Hasher::new();
    seed.update(b"spliff/hash inputs/v1")
        .update(hash.name().as_bytes());
    let mut w = Witness::new(hash.name(), &[]);
    // An absolute byte offset keeps the XOF independent of task order.
    match hash {
        Hash::Sha256 | Hash::Blake3 => {
            let mut stmt = vec![0; n * 32];
            let blocks = stmt
                .par_chunks_exact_mut(32)
                .with_min_len(128)
                .enumerate()
                .map_init(
                    || seed.finalize_xof(),
                    |inputs, (i, dst)| {
                        let mut data = [0; 64];
                        inputs.set_position((i * 64) as u64);
                        inputs.fill(&mut data);
                        let mut b =
                            Block::new(IV, &data, if hash == Hash::Blake3 { 11 } else { 0 });
                        if hash == Hash::Sha256 {
                            b.words = b.words.map(u32::swap_bytes);
                        }
                        let out = if hash == Hash::Blake3 {
                            b.blake()
                        } else {
                            b.sha()
                        };
                        for (bytes, x) in dst.chunks_exact_mut(4).zip(out) {
                            bytes.copy_from_slice(&x.to_le_bytes());
                        }
                        b
                    },
                )
                .collect();
            compression_table(&mut w, hash, blocks, fast_bool, Some(stmt), chaining)?;
        }
        Hash::Simon128 => {
            let (states, stmt) = permutation_inputs(&seed, n, simon);
            simon_table(&mut w, states, fast_bool, Some(stmt))?;
        }
        Hash::Keccak => {
            let (states, stmt) = permutation_inputs(&seed, n, |mut words| {
                keccak::f1600(&mut words);
                words
            });
            keccak_table(&mut w, states, fast_bool, Some(stmt))?;
        }
    }
    Ok(w)
}

/// Generate independent one-time keys and sign each byte, LSB first.
/// Each hash is tied to the message-selected public key in the same row.
pub(crate) fn lamport(messages: &[u8]) -> Result<Witness> {
    use zeroize::Zeroizing;

    let n = messages
        .len()
        .checked_mul(8)
        .ok_or("too many Lamport bits")?;
    let mut public = Vec::with_capacity(n.checked_mul(68).ok_or("Lamport output too large")?);
    let mut signatures = Zeroizing::new(vec![[0u8; 64]; n]);
    // Fill a batch of key pairs at once. Only the selected openings
    // live as long as the witness stream.
    let mut pairs = Zeroizing::new([[[0u8; 32]; 2]; 64]);
    for (batch, openings) in signatures.chunks_mut(64).enumerate() {
        let keys = &mut pairs[..openings.len()];
        getrandom::fill(keys.as_flattened_mut().as_flattened_mut())
            .map_err(|_| "Lamport key entropy")?;
        for (bit, (opening, pair)) in openings.iter_mut().zip(keys).enumerate() {
            let value = (messages[batch * 8 + bit / 8] >> (bit % 8)) & 1;
            let pk = pair.each_ref().map(|secret| blake3::hash(secret));
            public.extend_from_slice(pk[0].as_bytes());
            public.extend_from_slice(pk[1].as_bytes());
            public.extend_from_slice(&u32::from(value).to_le_bytes());
            opening[..32].copy_from_slice(&pair[value as usize]);
            opening[32..].copy_from_slice(pk[value as usize].as_bytes());
        }
    }
    let t = compact::lamport();
    let source = Packed::new(n, &t, move |out| {
        out.words(16, |i, j| {
            u32::from_le_bytes(signatures[i][4 * j..4 * j + 4].try_into().unwrap())
        });
    });
    let mut w = Witness::new("lamport-blake3", &[]);
    w.with_outputs(t, source, Some(public), 1);
    Ok(w)
}

/// Private compressions with free chaining values. The caller binds each
/// chaining value, by links to another row or by pinning a constant.
pub(crate) fn compressions(w: &mut Witness, hash: Hash, blocks: Vec<Block>) -> Result<()> {
    if hash == Hash::Sha256 {
        let spec = relation(hash, false, false)?;
        let blocks = zeroize::Zeroizing::new(blocks);
        w.packed(spec, blocks.len(), move |out| {
            out.words(24, |i, j| blocks[i].field(j));
        });
        return Ok(());
    }
    compression_table(w, hash, blocks, false, None, Chaining::Free)
}

/// Variable-length BLAKE3 relation with explicit 64-bit chunk counters.
pub(crate) fn blake3_tree_spec() -> TableSpec {
    compact::tree(true)
}

/// Eight weighted rows that equate the chaining value with `value`: row `i`
/// is `sum_j 2^j (cv[32 i + j] - value[i]_j) = 0`. All wires are bits, so
/// the only solution is the word itself.
fn pin_rows(t: &TableSpec, value: [u32; 8]) -> Result<Vec<Vec<(u32, i8, u8)>>> {
    let mut cv = [None; 256];
    for op in &t.forward_schedule {
        if let BitSliceOp::Hint { dst, hint_idx } = *op {
            if let Some(slot) = cv.get_mut(hint_idx as usize) {
                *slot = Some(dst);
            }
        }
    }
    let mut rows = Vec::with_capacity(8);
    for (i, word) in value.into_iter().enumerate() {
        let mut terms = Vec::with_capacity(64);
        for j in 0..32 {
            let wire = cv[32 * i + j].ok_or("chaining value is not a hint")?;
            terms.push((wire, 1, j as u8));
            if word >> j & 1 != 0 {
                terms.push((1, -1, j as u8));
            }
        }
        rows.push(terms);
    }
    Ok(rows)
}

fn pin_chaining_value(t: &mut TableSpec, value: [u32; 8]) -> Result<()> {
    for terms in pin_rows(t, value)? {
        t.constraints.push(SparseRow::weighted(terms));
    }
    t.name.push_str("-iv");
    Ok(())
}

// Transpose each immutable field once. The stream retains only the
// sliced data, so repeated passes and unaligned reads need no row buffers.
fn sliced(
    rows: usize,
    spec: &TableSpec,
    load: impl Fn(usize, usize) -> u32 + Sync,
) -> impl TableInputStream + 'static {
    use rayon::prelude::*;
    let width = spec.num_hints as usize;
    assert!(width != 0 && width % 32 == 0);
    let mut groups = zeroize::Zeroizing::new(vec![0u64; rows.div_ceil(64) * width]);
    let pack = |(group, dst): (usize, &mut [u64])| {
        let start = 64 * group;
        let live = (rows - start).min(64);
        for (field, tile) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            for (i, x) in tile.iter_mut().take(live).enumerate() {
                *x = u64::from(load(start + i, field));
            }
            for (i, x) in tile.iter_mut().take(live.saturating_sub(32)).enumerate() {
                *x |= u64::from(load(start + 32 + i, field)) << 32;
            }
            super::planes::transpose_pair(tile);
        }
    };
    if rows >= 512 {
        groups
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(pack);
    } else {
        groups.chunks_exact_mut(width).enumerate().for_each(pack);
    }
    Packed::new(rows, spec, move |out| out.copy_groups(width, &groups))
}

fn sliced_states<const N: usize>(
    states: Vec<[u64; N]>,
    spec: &TableSpec,
) -> impl TableInputStream + 'static {
    assert_eq!(spec.num_hints as usize, 64 * N);
    sliced(states.len(), spec, move |i, j| {
        (states[i][j / 2] >> (32 * (j % 2))) as u32
    })
}

fn compression_table(
    w: &mut Witness,
    hash: Hash,
    blocks: Vec<Block>,
    fast: bool,
    outputs: Option<Vec<u8>>,
    chaining: Chaining,
) -> Result<()> {
    // BLAKE3 uses a variable final block length and flags in a tree.
    let dynamic = hash == Hash::Blake3
        && blocks
            .iter()
            .any(|b| b.flags != 11 || b.len != 64 || b.counter != 0);
    let (mut spec, fields) = if dynamic {
        let counter = blocks.iter().any(|b| b.counter != 0);
        (compact::tree(counter), if counter { 28 } else { 26 })
    } else {
        (relation(hash, fast, outputs.is_some())?, 24)
    };
    if spec.num_hints != fields * 32 {
        return Err("unexpected compression hints".into());
    }
    if chaining == Chaining::PinnedIv {
        pin_chaining_value(&mut spec, IV)?;
    }
    let blocks = zeroize::Zeroizing::new(blocks);
    let source = sliced(blocks.len(), &spec, move |i, j| blocks[i].field(j));
    w.with_outputs(spec, source, outputs, 1);
    Ok(())
}

// Fill the output buffer in place, retaining exactly the input lanes
// needed by the witness. Each row has its own absolute XOF offset.
fn permutation_inputs<const N: usize>(
    seed: &blake3::Hasher,
    n: usize,
    permute: impl Fn([u64; N]) -> [u64; N] + Sync,
) -> (Vec<[u64; N]>, Vec<u8>) {
    use rayon::prelude::*;
    let len = N * 8;
    let mut stmt = vec![0; n * len];
    let states = stmt
        .par_chunks_exact_mut(len)
        .with_min_len(128)
        .enumerate()
        .map_init(
            || seed.finalize_xof(),
            |inputs, (i, dst)| {
                inputs.set_position((i * len) as u64);
                inputs.fill(dst);
                let words = dst.as_chunks_mut::<8>().0;
                let input = from_fn(|j| u64::from_le_bytes(words[j]));
                for (bytes, x) in words.iter_mut().zip(permute(input)) {
                    *bytes = x.to_le_bytes();
                }
                input
            },
        )
        .collect();
    (states, stmt)
}

fn simon_table(
    w: &mut Witness,
    states: Vec<[u64; 2]>,
    fast: bool,
    outputs: Option<Vec<u8>>,
) -> Result<()> {
    let spec = relation(Hash::Simon128, fast, outputs.is_some())?;
    if spec.num_hints == 256 {
        let pairs: Vec<_> = states
            .into_iter()
            .map(|s| {
                let [a, b] = simon(s);
                [s[0], s[1], a, b]
            })
            .collect();
        let source = sliced_states(pairs, &spec);
        w.with_outputs(spec, source, outputs, 1);
        return Ok(());
    }
    let source = sliced_states(states, &spec);
    w.with_outputs(spec, source, outputs, 1);
    Ok(())
}

fn keccak_table(
    w: &mut Witness,
    states: Vec<[u64; 25]>,
    fast: bool,
    outputs: Option<Vec<u8>>,
) -> Result<()> {
    if fast {
        let (spec, links) = circuit::chain_rounds(true, outputs.is_some());
        return round_table(w, states, outputs, spec, links, true);
    }
    // An explicitly selected public fixture can use the original
    // Lean round ABI. Private sponge wiring always uses full states.
    let spec = if outputs.is_some() && std::env::var_os("SPLIFF_SREL_DIR").is_some() {
        let mut bundle = emitted(Hash::Keccak)?.ok_or("missing Keccak fixture")?;
        let spec = bundle.tables.remove(0);
        if let Some(links) = bundle.hotwire {
            let include_output = spec.num_hints == 3234;
            if (!include_output && spec.num_hints != 1634)
                || spec.public_ties != 1600
                || links.regions.len() != 1
            {
                return Err("Keccak round ABI".into());
            }
            return round_table(w, states, outputs, spec, links, include_output);
        }
        if spec.num_hints != 1600 || spec.public_ties != 1600 {
            return Err("Keccak permutation ABI".into());
        }
        spec
    } else {
        compact::keccak(outputs.is_some())
    };
    let source = sliced_states(states, &spec);
    w.with_outputs(spec, source, outputs, 1);
    Ok(())
}

fn round_table(
    w: &mut Witness,
    states: Vec<[u64; 25]>,
    outputs: Option<Vec<u8>>,
    mut spec: TableSpec,
    mut links: spliff_core::HotwireLinkSpec,
    include_output: bool,
) -> Result<()> {
    let (clock, index) = circuit::batch_clock(&mut spec, &mut links, states.len())?;
    links.regions[0].0 = u16::try_from(w.srel.tables.len())?;
    w.srel.hotwire = Some(links);
    let source = Packed::new(24 * states.len(), &spec, move |out| {
        // Only the leading partial permutation needs a prefix replay.
        let mut state = [0; 25];
        let mut first = true;
        let mut next = |i: usize| {
            if first || i % 24 == 0 {
                first = false;
                state = states[i / 24];
                for j in 0..i % 24 {
                    circuit::round(&mut state, j);
                }
            }
            let input = state;
            circuit::round(&mut state, i % 24);
            (input, state)
        };
        let selectors = |out: &mut Planes| out.bits(24, |i| 1 << (i % 24));
        if include_output {
            out.transitions(selectors, next);
        } else {
            out.generated(|i| next(i).0);
            selectors(out);
        }
        out.pointer(5, |i| i as u64 & 31);
        if index != 0 {
            out.pointer(clock - 5, |i| i as u64 >> 5);
            out.bits(index as usize, |i| (i / 24) as u64);
        }
    });
    w.with_outputs(spec, source, outputs, 24);
    Ok(())
}

// Signature trees use variable-length BLAKE3 blocks with counter zero.
pub(super) fn tree_compression(hash: Hash) -> Result<TableSpec> {
    if hash == Hash::Blake3 {
        Ok(compact::tree(false))
    } else {
        relation(hash, false, false)
    }
}

fn emitted(hash: Hash) -> Result<Option<SrelBundle>> {
    let Some(dir) = std::env::var_os("SPLIFF_SREL_DIR").map(std::path::PathBuf::from) else {
        return Ok(None);
    };
    let path = dir.join(format!("{}.srel", hash.name()));
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(test)]
    let allow_fixture = std::env::var_os("SPLIFF_TEST_ALLOW_UNPINNED_SREL").as_deref()
        == Some(std::ffi::OsStr::new("1"));
    #[cfg(not(test))]
    let allow_fixture = false;
    if !allow_fixture {
        check_digest(hash, &bytes)?;
    }
    let b = SrelBundle::decode(&bytes).ok_or("invalid hash .srel")?;
    if b.tables.len() != 1
        || !b.shout_roms.is_empty()
        || !b.twist_memories.is_empty()
        || b.tables[0].constraints.is_empty()
        || (b.hotwire.is_some() && hash != Hash::Keccak)
    {
        return Err("incompatible hash relation".into());
    }
    Ok(Some(b))
}

// Pin the complete emitted file before applying private-output rewrites.
fn check_digest(hash: Hash, bytes: &[u8]) -> Result<()> {
    let expected = match hash {
        Hash::Sha256 => "a8fe6369e37c6f4dbc50d8dbe867187cf3eadc4d2350dab0b6ad84468334271c",
        Hash::Blake3 => "03cf69dae44ed847c7eb5465074d4376cf8f65c991073925bbd7ba3edafdc397",
        _ => return Ok(()),
    };
    if blake3::hash(bytes) != blake3::Hash::from_hex(expected)? {
        return Err(format!("unexpected {}.srel digest", hash.name()).into());
    }
    Ok(())
}

fn relation(hash: Hash, fast: bool, public: bool) -> Result<TableSpec> {
    if fast {
        return Ok(circuit::build(hash, fast, public));
    }
    let mut t = match emitted(hash)? {
        Some(mut bundle) => bundle.tables.remove(0),
        None if hash == Hash::Simon128 => return Ok(circuit::simon_compact(public)),
        None => compact::build(hash),
    };
    let (inputs, outputs) = match hash {
        Hash::Simon128 => (128, 128),
        _ => (768, 256),
    };
    if (t.num_hints, t.public_ties) != (inputs, outputs) {
        return Err("hash input/output ABI".into());
    }
    if !public && matches!(hash, Hash::Sha256 | Hash::Blake3) {
        compact::private_output(&mut t, hash)?;
    } else if !public {
        // Preserve the exact matrix and wire numbering for private calls.
        t.forward_schedule.splice(
            ..0,
            (0..outputs).map(|i| BitSliceOp::Hint {
                dst: 2 + i,
                hint_idx: inputs + i,
            }),
        );
        t.num_hints += outputs;
        t.public_ties = 0;
    }
    Ok(t)
}

mod circuit;
mod compact;
pub(crate) use compact::{account_xof_block, blake3_keyed_block, keccak, xof_block, TreeNodes};

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_compressions_reject_substitution() -> Result<()> {
        for (hash, bytes) in [
            (Hash::Sha256, &include_bytes!("../../../srel/sha256.srel")[..]),
            (Hash::Blake3, &include_bytes!("../../../srel/blake3.srel")[..]),
        ] {
            check_digest(hash, bytes)?;
            let mut changed = SrelBundle::decode(bytes).unwrap();
            changed.tables[0].constraints.pop();
            assert!(check_digest(hash, &changed.encode()).is_err());
        }
        Ok(())
    }

    #[test]
    fn account_xof_binds_dead_inputs_and_both_output_halves() {
        let t = account_xof_block();
        assert_eq!((t.num_wires, t.constraints.len()), (16_384, 7_695));
        let mut block = Block::new(IV, &[0xa5; 64], 12);
        block.counter = u64::from(u32::MAX);
        let mut hints: Vec<_> = (0..896)
            .map(|i| block.field(i / 32) >> (i % 32) & 1 != 0)
            .collect();
        let mut row = t.checked_row(&[], &hints).unwrap();
        for (i, word) in block.blake16().into_iter().enumerate() {
            for j in 0..32 {
                assert_eq!(row[2 + i * 32 + j], word >> j & 1 != 0);
            }
        }
        for bit in (24 * 32 + 7..25 * 32)
            .chain(25 * 32 + 4..26 * 32)
            .chain(27 * 32..896)
        {
            hints[bit] = true;
            assert!(t.checked_row(&[], &hints).is_none(), "hint {bit}");
            hints[bit] = false;
        }
        for bit in (2..514).step_by(19) {
            row[bit] ^= true;
            assert!(!t.check_assignment(&row), "wire {bit}");
            row[bit] ^= true;
        }
    }

    #[test]
    fn lamport_binds_message_key_and_preimage() -> Result<()> {
        let w = lamport(&[0x5a, 0x81])?;
        let t = &w.srel.tables[0];
        assert!(
            t.num_wires <= 16384,
            "one commitment block per signature bit"
        );
        for i in 0..16 {
            let mut row = crate::tests::check_row(&w, 0, i);
            let bit = usize::from(row[514]);
            assert_eq!(bit, ([0x5a, 0x81][i as usize / 8] >> (i % 8)) & 1);
            for j in [514, 2 + bit * 256, 515, 515 + 256] {
                row[j] ^= true;
                assert!(!t.check_assignment(&row), "row {i}, wire {j}");
                row[j] ^= true;
            }
        }
        Ok(())
    }

    #[test]
    fn simon_packed_tail_matches_scalar() -> Result<()> {
        let states: Vec<[u64; 2]> = (0..70u64)
            .map(|i| from_fn(|j| (!i).rotate_left(13 * j as u32)))
            .collect();
        for fast in [false, true] {
            let mut w = Witness::new("simon", &[]);
            simon_table(&mut w, states.clone(), fast, None)?;
            let width = w.srel.tables[0].num_hints as usize;
            let reference = Inputs {
                rows: states.len(),
                width,
                write: |i: usize, r: &mut Row| {
                    let pair = states[i];
                    for v in pair {
                        r.put(v, 64);
                    }
                    if width == 256 {
                        for v in simon(pair) {
                            r.put(v, 64);
                        }
                    }
                },
            };
            for (start, n) in [(3, 65usize), (31, 32), (1, 33), (69, 1), (70, 0)] {
                let mut actual = vec![!0; width * n.div_ceil(32) + 3];
                let mut expected = actual.clone();
                reference.fill_batch(start, n, &mut [], &mut expected);
                w.streams[0].fill_batch(start, n, &mut [], &mut actual);
                assert_eq!(actual, expected);
            }
            crate::tests::check_row(&w, 0, 69);
        }
        Ok(())
    }

    #[test]
    fn weighted_rows_match_emission_and_reject_changed_wires() {
        for (hash, width) in [(Hash::Sha256, SHA_BITS), (Hash::Blake3, BLAKE_BITS)] {
            let free = compression_batch(hash, 3, false).unwrap();
            assert!(free.srel.tables[0] == compact::build(hash));
            let w = batch(hash, 3, false).unwrap();
            let t = &w.srel.tables[0];
            assert_eq!(t.num_wires, width);
            // The pinned table is the emitted one followed by eight rows.
            let (emitted, pins) = t.constraints.split_at(t.constraints.len() - 8);
            assert!(emitted == free.srel.tables[0].constraints);
            assert!(pins.iter().all(|row| row.is_linear()));
            assert!(t.forward_schedule == free.srel.tables[0].forward_schedule);
            let b = w.srel.encode();
            assert!(SrelBundle::decode(&b).as_ref() == Some(&w.srel));
            assert_eq!(w.statement, batch(hash, 3, true).unwrap().statement);
            assert_eq!(w.statement, free.statement);
            let mut p = [0u32; 8];
            let mut hints = vec![0; t.num_hints as usize];
            w.streams()[0].fill_batch(2, 1, &mut p, &mut hints);
            let pub_bits: Vec<_> = (0..256).map(|i| p[i / 32] >> (i % 32) & 1 != 0).collect();
            let hints: Vec<_> = hints.into_iter().map(|x| x != 0).collect();
            let mut row = t.checked_row(&pub_bits, &hints).unwrap();
            for j in (2..row.len()).step_by(317).chain([row.len() - 1]) {
                row[j] = !row[j];
                assert!(!t.check_assignment(&row), "{hash:?} wire {j}");
                row[j] = !row[j];
            }
        }
    }

    // One public row with chaining value `cv` in the free table.
    fn chained(hash: Hash, cv: [u32; 8], fast: bool) -> Witness {
        let mut b = Block::new(cv, &[0x3c; 64], if hash == Hash::Blake3 { 11 } else { 0 });
        b.words[5] = 0x0123_4567;
        let out = if hash == Hash::Blake3 {
            b.blake()
        } else {
            b.sha()
        };
        let stmt = out.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut w = Witness::new(hash.name(), &[]);
        compression_table(&mut w, hash, vec![b], fast, Some(stmt), Chaining::Free).unwrap();
        w
    }

    fn other_iv(word: usize, bit: u32) -> [u32; 8] {
        let mut cv = IV;
        cv[word] ^= 1 << bit;
        cv
    }

    // The matrix of the pinned table. A chaining value one bit away from
    // the initial value satisfies every emitted row, and of the eight pin
    // rows it breaks exactly the row of its word.
    #[test]
    fn pin_rows_fix_each_chaining_word() {
        for hash in [Hash::Sha256, Hash::Blake3] {
            for fast in [false, true] {
                for (word, bit) in [(0, 0), (3, 17), (7, 31)] {
                    let w = chained(hash, other_iv(word, bit), fast);
                    let row = crate::tests::check_row(&w, 0, 0);
                    let mut t = w.srel.tables[0].clone();
                    pin_chaining_value(&mut t, IV).unwrap();
                    assert_eq!(t.name, format!("{}-iv", w.srel.tables[0].name));
                    assert!(!t.check_assignment(&row));
                    let first = t.constraints.len() - 8;
                    for i in 0..8 {
                        let mut one = t.clone();
                        one.constraints = vec![t.constraints[first + i].clone()];
                        assert_eq!(one.check_assignment(&row), i != word, "{hash:?} word {i}");
                    }
                }
                let w = batch(hash, 2, fast).unwrap();
                let free = compression_batch(hash, 2, fast).unwrap();
                assert_eq!(
                    w.srel.tables[0].constraints.len(),
                    free.srel.tables[0].constraints.len() + 8
                );
                crate::tests::check_row(&w, 0, 1);
            }
        }
        assert!(compression_batch(Hash::Keccak, 1, false).is_err());
        assert!(compression_batch(Hash::Simon128, 1, false).is_err());
    }

    // The verifier's pin rows. A witness whose chaining value is one bit
    // away from the initial value, with the public output that belongs to
    // it, never becomes a receipt: the honest prover refuses it with
    // `InvalidRow`. So the row is put to the verifier's own linear equation
    // (`spliff_verify::folded::linear_port_table`, see `linear_port_holds`).
    // That equation holds for it under the free key and fails under the
    // pinned key, and `pin_rows_fix_each_chaining_word` shows the two keys
    // differ for this row in exactly the pin row of the changed word.
    #[test]
    fn verifier_rejects_a_chaining_value_other_than_the_iv() -> Result<()> {
        use spliff_core::TerminalProfile::CompactZk;
        use spliff_prover::{folded::prove_folded_standalone, ProveError};
        use spliff_verify::VerifierKey;
        for hash in [Hash::Sha256, Hash::Blake3] {
            for fast in [false, true] {
                let honest = chained(hash, IV, fast);
                let mut pinned = honest.srel.clone();
                pin_chaining_value(&mut pinned.tables[0], IV)?;
                assert!(pinned == batch(hash, 1, fast)?.srel);
                let port = |key: &SrelBundle, w: &Witness| {
                    let rows = [crate::tests::check_row(w, 0, 0)];
                    crate::reprove::linear_port_holds(key, &w.statement, &[1], 0, &rows)
                };
                assert!(port(&honest.srel, &honest) && port(&pinned, &honest));
                for (word, bit) in [(0, 0), (2, 9), (7, 31)] {
                    let tampered = chained(hash, other_iv(word, bit), fast);
                    assert!(port(&tampered.srel, &tampered), "{hash:?} free key");
                    assert!(!port(&pinned, &tampered), "{hash:?} word {word} bit {bit}");
                }
                let tampered = chained(hash, other_iv(6, 30), fast);
                let key = VerifierKey::from_srel(pinned.clone());
                let refused = prove_folded_standalone(
                    &key,
                    &tampered.statement,
                    &tampered.streams(),
                    CompactZk,
                );
                assert!(matches!(refused, Err(ProveError::InvalidRow)));
                // The same row under the free key, and the honest row under
                // the pinned key, are proved and verified.
                for (key, w) in [(&tampered.srel, &tampered), (&pinned, &honest)] {
                    assert!(crate::reprove::claim(
                        key,
                        &w.statement,
                        &w.statement,
                        &w.streams()
                    ));
                }
            }
        }
        Ok(())
    }

    // Key digests of the two weighted batches in each mode. The Vulkan and
    // Metal engines pick their compiled trace kernels by the digests of the
    // free tables (`spliff-vulkan/src/trace.rs`, `spliff-metal/src/plan.rs`)
    // and trace any other table with their generic evaluator.
    #[test]
    fn key_digests_of_both_modes() -> Result<()> {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        for (hash, free, pinned) in [
            (
                Hash::Sha256,
                "a8fe6369e37c6f4dbc50d8dbe867187cf3eadc4d2350dab0b6ad84468334271c",
                "18e2a9c0eff1b438e84eb2b3752f1f4e09c2989d888c03500342dbe55ea5e376",
            ),
            (
                Hash::Blake3,
                "03cf69dae44ed847c7eb5465074d4376cf8f65c991073925bbd7ba3edafdc397",
                "5f4d6060c4a0bc2493f71500ed59d55ed07f6dea73a41742c9b8e1ba61b9367d",
            ),
        ] {
            assert_eq!(
                hex(compression_batch(hash, 1, false)?.srel.vk_digest()),
                free
            );
            assert_eq!(hex(batch(hash, 1, false)?.srel.vk_digest()), pinned);
        }
        Ok(())
    }

    // A claim whose public output differs from the witness in one bit.
    #[test]
    fn verifier_ties_public_outputs() -> Result<()> {
        for (hash, fast, bit) in [
            (Hash::Sha256, false, 255),
            (Hash::Blake3, false, 0),
            (Hash::Simon128, false, 77),
            (Hash::Keccak, false, 1599),
            (Hash::Keccak, true, 24 * 1600 - 800),
        ] {
            let w = batch(hash, 1, fast)?;
            crate::reprove::assert_public_ties_bind(&w.srel, &w.statement, &w.streams(), &[bit]);
        }
        Ok(())
    }

    // Lamport rows: one bit of the second public key, and the message bit.
    #[test]
    fn verifier_ties_lamport_keys_and_message() -> Result<()> {
        let w = lamport(&[0x5a])?;
        let row = 3 * 513;
        crate::reprove::assert_public_ties_bind(
            &w.srel,
            &w.statement,
            &w.streams(),
            &[row + 256 + 19, row + 512],
        );
        Ok(())
    }

    // A receipt that declares fewer rows than its statement lists.
    #[test]
    fn verifier_rejects_dropped_rows() -> Result<()> {
        let w = batch(Hash::Sha256, 4, false)?;
        crate::reprove::assert_dropped_rows_rejected(&w.srel, &w.statement, &w.streams(), &[1]);
        let w = lamport(&[0x5a])?;
        crate::reprove::assert_dropped_rows_rejected(&w.srel, &w.statement, &w.streams(), &[1]);
        Ok(())
    }

    #[test]
    fn private_compression_and_counter() {
        for hash in [Hash::Sha256, Hash::Blake3] {
            for counter in [0, 0xdead_beef_0123_4567] {
                let mut block = Block::new([u32::MAX; 8], &[255; 64], 11);
                block.counter = counter;
                let mut w = Witness::new("tree", &[]);
                compressions(&mut w, hash, vec![block]).unwrap();
                let t = &w.srel.tables[0];
                let mut bits = vec![0; t.num_hints as usize];
                w.streams()[0].fill_batch(0, 1, &mut [], &mut bits);
                let hints: Vec<_> = bits.into_iter().map(|x| x != 0).collect();
                let mut row = t.checked_row(&[], &hints).unwrap();
                let digest = if hash == Hash::Blake3 {
                    block.blake()
                } else {
                    block.sha()
                };
                for i in 0..256 {
                    assert_eq!(row[2 + i], (digest[i / 32] >> (i % 32)) & 1 != 0);
                }
                row[257] ^= true;
                assert!(!t.check_assignment(&row));
            }
        }
    }
    #[test]
    fn known_answers() {
        assert_eq!(
            simon([0x6373656420737265, 0x6c6c657661727420]),
            [0x49681b1e1e54fe3f, 0x65aa832af84e0bbc]
        );
        let mut trace = Vec::new();
        assert_eq!(
            &sha_chain(&mut trace, IV, 0, &[b"abc"])[..4],
            &[0xba, 0x78, 0x16, 0xbf]
        );
        let b = Block::new(IV, &[13; 64], 11);
        let cv = b.blake();
        let bytes: [u8; 32] = from_fn(|i| cv[i / 4].to_le_bytes()[i % 4]);
        assert_eq!(&bytes, blake3::hash(&[13; 64]).as_bytes());
        let mut state = [0; 25];
        keccak::f1600(&mut state);
        let mut staged = [0; 25];
        for i in 0..24 {
            circuit::round(&mut staged, i);
        }
        assert_eq!(state, staged);
        assert_eq!(state[0], 0xf1258f7940e1dde7);
    }
}

#[test]
fn hash_rows_match_outputs() -> Result<()> {
    for h in [Hash::Sha256, Hash::Blake3, Hash::Simon128, Hash::Keccak] {
        for fast in [true, false] {
            let w = batch(h, 67, fast)?;
            let t = &w.srel.tables[0];
            let stream = w.streams[0].as_ref();
            let width = t.num_hints as usize;
            let words = t.public_ties.div_ceil(32) as usize;
            let mut planes = vec![!0; width * 3];
            let mut p = vec![!0; words * 65];
            for (start, n) in [(0, 64usize), (32, 32), (stream.total_rows() - 65, 65)] {
                let pitch = n.div_ceil(32);
                stream.fill_batch(start, n, &mut p, &mut planes);
                assert!(planes[width * pitch..].iter().all(|&v| v == 0));
                let lane = n - 1;
                let hints: Vec<_> = planes[..width * pitch]
                    .chunks_exact(pitch)
                    .map(|v| v[lane / 32] >> (lane % 32) & 1 != 0)
                    .collect();
                if n == 65 {
                    assert!(planes.chunks_exact(3).all(|v| v[2] <= 1));
                }
                let mut public: Vec<_> = (0..t.public_ties as usize)
                    .map(|j| p[lane * words + j / 32] >> (j % 32) & 1 != 0)
                    .collect();
                let mut row = t.checked_row(&public, &hints).expect("honest hash row");
                if n != 65 {
                    continue;
                }
                let carry = row.len() - 1;
                row[carry] ^= true;
                assert!(!t.check_assignment(&row), "{h:?} {fast} final wire");
                public[0] ^= true;
                assert!(!t.check_forward_satisfies_matrix(&public, &hints));
                if !fast && w.srel.hotwire.is_none() {
                    let private = if h == Hash::Keccak {
                        compact::keccak(false)
                    } else {
                        relation(h, false, false)?
                    };
                    if private.num_hints == t.num_hints {
                        let private_row = private.checked_row(&[], &hints).unwrap();
                        assert_eq!(private_row[2..2 + words * 32], row[2..2 + words * 32]);
                    }
                }
            }
            if !fast && h != Hash::Keccak {
                let free = if h == Hash::Simon128 {
                    w
                } else {
                    compression_batch(h, 1, false)?
                };
                let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../srel")
                    .join(format!("{}.srel", h.name()));
                assert!(
                    free.srel.encode() == std::fs::read(file)?,
                    "{h:?} Lean bytes"
                );
            }
        }
    }
    let raw = include_bytes!("../../../srel/keccak.srel");
    let mut bundle = SrelBundle::decode(raw).unwrap();
    assert!(bundle.encode() == raw);
    let t = bundle.tables.remove(0);
    let links = bundle.hotwire.unwrap();
    let mut w = Witness::new("keccak", &[]);
    let mut zero = [0; 25];
    keccak::f1600(&mut zero);
    let public = zero
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(2);
    round_table(&mut w, vec![[0; 25]; 2], Some(public), t, links, false)?;
    let (_, _, start, end) = &w.srel.hotwire.as_ref().unwrap().regions[0];
    let mut prev = vec![false; start.len()];
    for i in 0..48 {
        let row = crate::tests::check_row(&w, 0, i);
        assert!(start
            .iter()
            .map(|&id| row[id as usize])
            .eq(prev.iter().copied()));
        for (bit, &id) in prev.iter_mut().zip(end) {
            *bit = row[id as usize];
        }
    }
    assert!(prev.iter().all(|&bit| !bit));
    Ok(())
}

#[test]
fn compact_keccak_known_answers_and_links() -> Result<()> {
    // NIST SHAKE256_Msg0, first permutation, including the capacity lanes.
    let mut padded = [0; 25];
    padded[0] = 0x1f;
    padded[16] = 1 << 63;
    let expected = [
        0x138da80b2bddb946,
        0x24eb3e74eb3f3b23,
        0x821bb862ea52cd3f,
        0x2f76d56e64270cb5,
        0x00f2c0d8ddc45dd7,
        0xf692b5679d0105cb,
        0x86b49a47491c82fc,
        0xbec4b7b3ac2e2940,
        0x5739b16f61961e14,
        0xe35ab4d0edc72c69,
        0x7b93928e3c2207dc,
        0x532886ab0ebc84ef,
        0xb78ff54655c79e34,
        0x10502c46385c77c2,
        0xe51151c185c146d8,
        0x86cf16cd6b2a5295,
        0xdd1f3b9e1022d1f3,
        0x3a875b0deff46433,
        0xb8ff7998f9f60fe4,
        0x0162d17ae444523d,
        0xe22da86c64fd3bd6,
        0xd395c1c0d7fde4b7,
        0xd8eb09f89dc15112,
        0x71ddd284a934f091,
        0xec77442301d68b89,
    ];
    let states = vec![padded, [0; 25], [u64::MAX; 25], from_fn(|j| j as u64)];
    let bits = |s: &[u64; 25]| {
        (0..1600)
            .map(|j| s[j / 64] >> (j % 64) & 1 != 0)
            .collect::<Vec<_>>()
    };
    for public in [false, true] {
        let mut w = Witness::new("keccak", &[]);
        let outputs = states
            .iter()
            .copied()
            .map(|mut s| {
                keccak::f1600(&mut s);
                s
            })
            .collect::<Vec<_>>();
        assert_eq!(outputs[0], expected);
        let data = public.then(|| {
            outputs
                .iter()
                .flatten()
                .flat_map(|x| x.to_le_bytes())
                .collect()
        });
        keccak_table(&mut w, states.clone(), false, data)?;
        let t = &w.srel.tables[0];
        assert_eq!(w.streams[0].total_rows(), states.len() as u64);
        assert!(w.srel.hotwire.is_none());
        assert!(t.check_schedule());
        assert_eq!((t.num_wires, t.num_hints), (102_724, 1600));
        assert_eq!(
            t.forward_schedule
                .iter()
                .filter(|op| matches!(op, BitSliceOp::And { .. }))
                .count(),
            24 * 1600
        );
        assert_eq!(spliff_verify::folded::table_v_count(t, false), 157_764);
        assert_eq!(
            t.constraints
                .iter()
                .filter(|row| row.bilinear().is_some())
                .count(),
            23 * 1280
        );
        let layout =
            spliff_verify::links::fold::Layout::new(&w.srel, vec![states.len()], &w.statement)
                .unwrap();
        let fl = spliff_verify::folded::FoldedLayout::new(&w.srel, &layout).unwrap();
        assert!(!fl.non_linear);
        assert_eq!(fl.sb_cnt, [4]);
        for (i, s) in states.iter().enumerate() {
            let out = bits(&outputs[i]);
            assert!(t.check_forward_satisfies_matrix(if public { &out } else { &[] }, &bits(s)));
            let mut row = crate::tests::check_row(&w, 0, i as u64);
            assert_eq!(row[2..1602], out);
            if i == 0 {
                for j in (0..25)
                    .map(|lane| 2 + 64 * lane + lane)
                    .chain((1602..row.len()).step_by(2047))
                {
                    row[j] ^= true;
                    assert!(!t.check_assignment(&row), "wire {j}");
                    row[j] ^= true;
                }
            }
        }
        crate::tests::check_stage1(&w, 0);
    }
    Ok(())
}

#[test]
fn fast_round_batches_link_across_permutations() -> Result<()> {
    let w = batch(Hash::Keccak, 3, true)?;
    let t = &w.srel.tables[0];
    let (_, addr, start, end) = &w.srel.hotwire.as_ref().unwrap().regions[0];
    let pw = t.public_ties.div_ceil(32) as usize;
    let mut previous: Option<Vec<bool>> = None;
    for (base, n) in [(0, 17usize), (17, 51), (68, 4)] {
        let pitch = n.div_ceil(32);
        let mut public = vec![!0; pw * n];
        let mut hints = vec![!0; t.num_hints as usize * pitch];
        w.streams[0].fill_batch(base, n, &mut public, &mut hints);
        for i in 0..n {
            let p: Vec<_> = (0..t.public_ties as usize)
                .map(|j| public[i * pw + j / 32] >> (j % 32) & 1 != 0)
                .collect();
            let h: Vec<_> = hints
                .chunks_exact(pitch)
                .map(|x| x[i / 32] >> (i % 32) & 1 != 0)
                .collect();
            let row = t.checked_row(&p, &h).unwrap();
            let clock = addr.iter().rev().fold(0, |v, c| {
                let pos = row[c.base_wire as usize..][..1 << c.log_width]
                    .iter()
                    .position(|&x| x)
                    .unwrap();
                (v << c.log_width) | pos
            });
            assert_eq!(clock, base as usize + i);
            let extract =
                |wires: &[u32]| wires.iter().map(|&j| row[j as usize]).collect::<Vec<_>>();
            if let Some(last) = previous {
                assert_eq!(last, extract(start));
            }
            previous = Some(extract(end));
        }
    }
    Ok(())
}

#[test]
#[ignore = "CPU Stage 1 comparison for 1024 permutations"]
fn keccak_stage1_comparison() -> Result<()> {
    use spliff_prover::FusedTableEngine;
    let states = (0..1024u64)
        .map(|i| from_fn(|j| i.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(j as u32)))
        .collect::<Vec<_>>();
    let mut rounds = Witness::new("rounds", &[]);
    let (table, links) = circuit::chain_rounds(false, false);
    round_table(&mut rounds, states.clone(), None, table, links, false)?;
    let mut compact = Witness::new("compact", &[]);
    keccak_table(&mut compact, states, false, None)?;
    let engine = spliff_cpu::composite::CompositeEngine::new(4);
    for w in [&rounds, &compact, &compact, &rounds] {
        let t = &w.srel.tables[0];
        let s = w.streams[0].as_ref();
        let start = std::time::Instant::now();
        let state =
            engine.prove_table_fused(0, t, s, &[0; 32], spliff_core::PrivacyMode::default());
        state.telemetry.assert_no_reread_regression();
        eprintln!(
            "{} rows={} wires={} panels={} stage1_ms={:.2}",
            t.name,
            s.total_rows(),
            t.num_wires,
            state.num_panels,
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(())
}

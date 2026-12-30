//! Hash compression inputs shared by throughput, signature and ledger jobs.
//! All block words are in the native message order of the compression function.
use super::*;
use std::array::from_fn;

pub(crate) const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
/// Committed row widths, including public inputs, constants and cleared scratch.
pub const SHA_BITS: u32 = 20_562;
pub const BLAKE_BITS: u32 = 16_090;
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

#[derive(Clone, Copy)]
pub(crate) struct Block {
    pub cv: [u32; 8],
    pub words: [u32; 16],
    pub len: u32,
    pub flags: u32,
    pub counter: u64,
}

impl Block {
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
    let bits = (prefix + parts.iter().map(|p| p.len()).sum::<usize>()) as u64 * 8;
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

pub(crate) fn simon([mut a, mut b]: [u64; 2]) -> [u64; 2] {
    let (mut k, mut next) = (0x0706050403020100u64, 0x0f0e0d0c0b0a0908u64);
    for i in 0..68 {
        (a, b) = (
            b ^ (a.rotate_left(1) & a.rotate_left(8)) ^ a.rotate_left(2) ^ k,
            a,
        );
        let z = ((0x17369f885192c0ef5u128 >> i) & 1) as u64;
        (k, next) = (
            next,
            k ^ next.rotate_right(3) ^ next.rotate_right(4) ^ (!3) ^ z,
        );
    }
    [a, b]
}

// Reproducible, independently addressable rows. Compact and FastBool use the
// same seed, order and public outputs. Keccak has different row counts.
pub fn batch(hash: Hash, n: usize, fast_bool: bool) -> Result<Witness> {
    if !(1..=65536).contains(&n) {
        return Err("hash rows must be in 1..=65536".into());
    }
    let mut stmt = Vec::new();
    let mut seed = blake3::Hasher::new();
    seed.update(b"spliff/hash inputs/v1")
        .update(hash.name().as_bytes());
    let mut inputs = seed.finalize_xof();
    let mut blocks = Vec::with_capacity(n);
    let mut states = Vec::new();
    for _ in 0..n {
        match hash {
            Hash::Sha256 | Hash::Blake3 => {
                let mut data = [0; 64];
                inputs.fill(&mut data);
                let mut b = Block::new(IV, &data, if hash == Hash::Blake3 { 11 } else { 0 });
                if hash == Hash::Sha256 {
                    b.words = b.words.map(u32::swap_bytes);
                }
                let out = if hash == Hash::Blake3 {
                    b.blake()
                } else {
                    b.sha()
                };
                for x in out {
                    stmt.extend_from_slice(&x.to_le_bytes());
                }
                blocks.push(b);
            }
            Hash::Simon128 | Hash::Keccak => {
                let mut bytes = [0; 200];
                let len = if hash == Hash::Keccak { 200 } else { 16 };
                inputs.fill(&mut bytes[..len]);
                let mut words: [u64; 25] =
                    from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()));
                states.push(words);
                if hash == Hash::Keccak {
                    keccak::f1600(&mut words)
                } else {
                    let out = simon([words[0], words[1]]);
                    words[..2].copy_from_slice(&out);
                }
                for x in &words[..len / 8] {
                    stmt.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    let mut w = Witness::new(hash.name(), &[]);
    if !blocks.is_empty() {
        compression_table(&mut w, hash, blocks, fast_bool, Some(stmt))?;
    } else {
        permutation_table(&mut w, hash, states, fast_bool, Some(stmt))?;
    }
    Ok(w)
}

/// Generate independent one-time keys and sign each byte, LSB first.
/// Each hash is tied to the message-selected public key in the same row.
pub(crate) fn lamport(messages: &[u8]) -> Result<Witness> {
    let n = messages.len() * 8;
    let mut public = Vec::with_capacity(n * 68);
    let mut signatures = Vec::with_capacity(n);
    for &message in messages {
        for bit in 0..8 {
            let value = (message >> bit) & 1;
            let mut pair = [[0u8; 32]; 2];
            getrandom::fill(pair.as_flattened_mut()).map_err(|_| "Lamport key entropy")?;
            let pk = pair.map(|secret| blake3::hash(&secret));
            public.extend_from_slice(pk[0].as_bytes());
            public.extend_from_slice(pk[1].as_bytes());
            public.extend_from_slice(&u32::from(value).to_le_bytes());
            let mut opening = [0; 64];
            opening[..32].copy_from_slice(&pair[value as usize]);
            opening[32..].copy_from_slice(pk[value as usize].as_bytes());
            signatures.push(opening);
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

pub(crate) fn compressions(w: &mut Witness, hash: Hash, blocks: Vec<Block>) -> Result<()> {
    compression_table(w, hash, blocks, false, None)
}

fn compression_table(
    w: &mut Witness,
    hash: Hash,
    blocks: Vec<Block>,
    fast: bool,
    outputs: Option<Vec<u8>>,
) -> Result<()> {
    // BLAKE3 uses a variable final block length and flags in a tree.
    let dynamic = hash == Hash::Blake3
        && blocks
            .iter()
            .any(|b| b.flags != 11 || b.len != 64 || b.counter != 0);
    let (spec, fields) = if dynamic {
        let counter = blocks.iter().any(|b| b.counter != 0);
        (compact::tree(counter), if counter { 28 } else { 26 })
    } else {
        (relation(hash, fast, outputs.is_some())?, 24)
    };
    if spec.num_hints != fields * 32 {
        return Err("unexpected compression hints".into());
    }
    let source = Packed::new(blocks.len(), &spec, move |out| {
        out.words(fields as usize, |i, j| {
            let b = &blocks[i];
            match j {
                0..8 => b.cv[j],
                8..24 => b.words[j - 8],
                24 => b.len,
                25 => b.flags,
                26 => b.counter as u32,
                27 => (b.counter >> 32) as u32,
                _ => unreachable!(),
            }
        });
    });
    w.with_outputs(spec, source, outputs, 1);
    Ok(())
}

#[cfg(test)]
fn permutations(w: &mut Witness, hash: Hash, states: Vec<[u64; 25]>, fast: bool) -> Result<()> {
    permutation_table(w, hash, states, fast, None)
}
fn permutation_table(
    w: &mut Witness,
    hash: Hash,
    states: Vec<[u64; 25]>,
    fast: bool,
    outputs: Option<Vec<u8>>,
) -> Result<()> {
    if hash == Hash::Keccak && fast {
        let (spec, links) = circuit::chain_rounds(true, outputs.is_some());
        return round_table(w, states, outputs, spec, links, true);
    }
    if hash == Hash::Keccak {
        // An explicitly selected public fixture can use the original
        // Lean round ABI. Private sponge wiring always uses full states.
        let spec = if outputs.is_some() && std::env::var_os("SPLIFF_SREL_DIR").is_some() {
            let mut bundle = emitted(hash)?.ok_or("missing Keccak fixture")?;
            let spec = bundle.tables.remove(0);
            if let Some(links) = bundle.hotwire {
                if spec.num_hints != 3234 || spec.public_ties != 1600 || links.regions.len() != 1 {
                    return Err("Keccak round ABI".into());
                }
                return round_table(w, states, outputs, spec, links, true);
            }
            if spec.num_hints != 1600 || spec.public_ties != 1600 {
                return Err("Keccak permutation ABI".into());
            }
            spec
        } else {
            compact::keccak(outputs.is_some())
        };
        let source = Packed::new(states.len(), &spec, move |out| out.generated(|i| states[i]));
        w.with_outputs(spec, source, outputs, 1);
    } else {
        let spec = relation(hash, fast, outputs.is_some())?;
        let output = spec.num_hints == 256;
        let source = Packed::new(states.len(), &spec, move |out| {
            let input = |i: usize| [states[i][0], states[i][1]];
            out.generated(input);
            if output {
                out.generated(|i| simon(input(i)));
            }
        });
        w.with_outputs(spec, source, outputs, 1);
    }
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
    links.regions[0].0 = w.srel.tables.len() as u16;
    w.srel.hotwire = Some(links);
    let source = Packed::new(24 * states.len(), &spec, move |out| {
        // Only the leading partial permutation needs a prefix replay.
        let emit = |out: &mut Planes, after: bool| {
            let mut state = [0; 25];
            let mut first = true;
            out.generated(|i| {
                if first || i % 24 == 0 {
                    first = false;
                    state = states[i / 24];
                    for j in 0..i % 24 {
                        circuit::round(&mut state, j);
                    }
                }
                let input = state;
                circuit::round(&mut state, i % 24);
                if after {
                    state
                } else {
                    input
                }
            });
        };
        emit(out, false);
        out.bits(24, |i| 1 << (i % 24));
        if include_output {
            emit(out, true);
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

fn emitted(hash: Hash) -> Result<Option<SrelBundle>> {
    let dir = std::env::var_os("SPLIFF_SREL_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../srel"));
    let path = dir.join(format!("{}.srel", hash.name()));
    if !path.try_exists()? && std::env::var_os("SPLIFF_SREL_DIR").is_none() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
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

fn relation(hash: Hash, fast: bool, public: bool) -> Result<TableSpec> {
    if fast {
        return Ok(circuit::build(hash, fast, false, public));
    }
    let mut t = match emitted(hash)? {
        Some(mut bundle) => bundle.tables.remove(0),
        None if hash == Hash::Simon128 => return Ok(circuit::build(hash, false, false, public)),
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
pub(crate) use circuit::round as keccak_round;
pub(crate) use compact::{blake3_keyed_block, keccak, xof_block};

#[cfg(test)]
mod tests {
    use super::*;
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
        let states: Vec<[u64; 25]> = (0..70u64)
            .map(|i| from_fn(|j| (!i).rotate_left(13 * j as u32)))
            .collect();
        for fast in [false, true] {
            let mut w = Witness::new("simon", &[]);
            permutations(&mut w, Hash::Simon128, states.clone(), fast)?;
            let width = w.srel.tables[0].num_hints as usize;
            let reference = Inputs {
                rows: states.len(),
                width,
                write: |i: usize, r: &mut Row| {
                    let pair = [states[i][0], states[i][1]];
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
            let w = batch(hash, 3, false).unwrap();
            let t = &w.srel.tables[0];
            assert_eq!(t.num_wires, width);
            assert!(t == &compact::build(hash));
            let b = w.srel.encode();
            assert!(SrelBundle::decode(&b).as_ref() == Some(&w.srel));
            assert_eq!(w.statement, batch(hash, 3, true).unwrap().statement);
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
fn hash_rows_match_outputs() {
    for h in [Hash::Sha256, Hash::Blake3, Hash::Simon128, Hash::Keccak] {
        for fast in [true, false] {
            let w = batch(h, 1, fast).unwrap();
            let t = &w.srel.tables[0];
            let mut planes = vec![0; t.num_hints as usize];
            let mut p = vec![0; t.public_ties.div_ceil(32) as usize];
            let stream = w.streams()[0];
            stream.fill_batch(stream.total_rows() - 1, 1, &mut p, &mut planes);
            let hints: Vec<_> = planes.iter().map(|&v| v != 0).collect();
            let mut public: Vec<_> = (0..t.public_ties as usize)
                .map(|j| p[j / 32] >> (j % 32) & 1 != 0)
                .collect();
            assert!(
                t.check_forward_satisfies_matrix(&public, &hints),
                "{h:?} {fast}"
            );
            public[0] ^= true;
            assert!(!t.check_forward_satisfies_matrix(&public, &hints));
        }
    }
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
        permutation_table(&mut w, Hash::Keccak, states.clone(), false, data)?;
        let t = &w.srel.tables[0];
        assert_eq!(w.streams[0].total_rows(), states.len() as u64);
        assert!(w.srel.hotwire.is_none());
        assert!(t.check_schedule());
        assert_eq!((t.num_wires, t.num_hints), (103_047, 1600));
        assert_eq!(spliff_verify::folded::table_v_count(t, false), 157_767);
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
    permutations(&mut compact, Hash::Keccak, states, false)?;
    let engine = spliff_cpu::composite::CompositeEngine::new(4);
    for w in [&rounds, &compact, &compact, &rounds] {
        let t = &w.srel.tables[0];
        let s = w.streams[0].as_ref();
        let start = std::time::Instant::now();
        let state =
            engine.prove_table_fused(0, t, s, &[0; 32], spliff_core::PrivacyMode::ZkConstantTime);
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

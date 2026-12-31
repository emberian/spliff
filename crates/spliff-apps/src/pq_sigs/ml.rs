//! FIPS 204 ML-DSA-44 for 32-byte messages and the empty context.
//! The public key and message determine ExpandA, NTT(t1) and mu in
//! verification-key preprocessing. No signature values are pinned.
use super::*;
use ml_dsa::{Keypair, MlDsa44, Signer, SigningKey};
use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake128, Shake256,
};
use spliff_core::srel::{
    HotwireLinkSpec, Port, WireLink,
    WireLink::{Copy, Pin},
};
use std::{array::from_fn, sync::Arc};

mod coeff;
mod ntt;
mod sample;
#[cfg(test)]
mod tests;

const Q: i64 = 8_380_417;
const MAX_Z: i64 = (1 << 17) - 78 - 1;
const PUBLIC: usize = 1312 + 32;
const PITCH: usize = PUBLIC + 2420;
type Poly = [i64; 256];
type State = [u64; 25];

// Encode an integer scalar as signed byte digits. All callers
// have |scalar| < 2^39, including the shifted quotient weights.
fn weight(terms: &mut Vec<(u32, i8, u8)>, wire: u32, mut k: i64) {
    let mut shift = 0;
    while k != 0 {
        let zeros = k.trailing_zeros();
        shift += zeros as u8;
        k >>= zeros;
        let digit = k as i8;
        terms.push((wire, digit, shift));
        k = (k - i64::from(digit)) >> 8;
        shift += 8;
    }
}
fn equation(t: &mut TableSpec, fields: &[(u32, u32, i64)], constant: i64) {
    let mut terms = Vec::new();
    for &(base, len, k) in fields {
        for j in 0..len {
            weight(&mut terms, base + j, k << j);
        }
    }
    weight(&mut terms, 1, constant);
    t.constraints.push(SparseRow::weighted(terms));
}
fn and_wire(t: &mut TableSpec, a: u32, b: u32) -> u32 {
    let dst = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::And { dst, a, b });
    t.constraints.push(SparseRow::product(vec![(dst, 1)], a, b));
    dst
}

// Materialize each row once. Small tables transpose directly from the
// packed words. For larger tables keep 64-lane planes for arbitrary
// prover replays, including unaligned intervals and short final panels.
fn packed_rows(
    w: &mut Witness,
    t: TableSpec,
    rows: usize,
    public: Option<Vec<u8>>,
    prover: bool,
    emit: impl Fn(usize, &mut Row) + Sync,
) -> u16 {
    if !prover {
        let source = Packed::new(rows, &t, |_| unreachable!("relation has no witness"));
        return w.with_outputs(t, source, public, 1);
    }
    let width = t.num_hints as usize;
    let words = width.div_ceil(64);
    let mut data = Zeroizing::new(vec![0u64; words * rows]);
    data.par_chunks_exact_mut(words)
        .enumerate()
        .for_each(|(i, data)| {
            let mut row = Row { data, pos: 0 };
            emit(i, &mut row);
            assert_eq!(row.pos, width);
        });
    if rows < 64 {
        return w.prepacked_table(t, rows, public, data);
    }
    let mut planes = Zeroizing::new(vec![0u64; width * rows.div_ceil(64)]);
    planes
        .par_chunks_exact_mut(width)
        .zip(data.par_chunks(64 * words))
        .for_each(|(dst, src)| {
            for (j, out) in dst.chunks_mut(32).enumerate() {
                for (half, group) in src.chunks(32 * words).enumerate() {
                    let mut tile = [0; 32];
                    for (x, row) in tile.iter_mut().zip(group.chunks_exact(words)) {
                        *x = (row[j / 2] >> (32 * (j % 2))) as u32;
                    }
                    spliff_core::srel::transpose32(&mut tile);
                    for (v, x) in out.iter_mut().zip(tile) {
                        *v |= u64::from(x) << (32 * half);
                    }
                }
            }
        });
    let source = Packed::new(rows, &t, move |out| out.copy_groups(width, &planes));
    w.with_outputs(t, source, public, 1)
}

fn pin(links: &mut Vec<WireLink>, Port(t, r, w): Port, bytes: &[u8]) {
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut data = [0; 8];
        data[..chunk.len()].copy_from_slice(chunk);
        links.push(Pin(
            Port(t, r, w + 64 * i as u32),
            8 * chunk.len() as u8,
            u64::from_le_bytes(data),
        ));
    }
}

fn padded(tail: &[u8]) -> [u8; 136] {
    let mut block = [0; 136];
    block[..tail.len()].copy_from_slice(tail);
    block[tail.len()] = 31;
    block[135] |= 128;
    block
}
fn shake(states: &mut Vec<State>, message: &[u8]) -> State {
    let blocks = message.chunks_exact(136);
    let last = padded(blocks.remainder());
    let mut s = [0; 25];
    for chunk in blocks.chain([last.as_slice()]) {
        for (lane, b) in s.iter_mut().zip(chunk.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(b.try_into().unwrap());
        }
        states.push(s);
        keccak::f1600(&mut s);
    }
    s
}

fn unpack(bytes: &[u8], i: usize, bits: usize) -> i64 {
    let start = i * bits;
    let val = bytes[start / 8..]
        .iter()
        .take(4)
        .enumerate()
        .fold(0i64, |v, (k, &x)| v | ((x as i64) << (8 * k)));
    (val >> (start % 8)) & ((1 << bits) - 1)
}

#[derive(zeroize::ZeroizeOnDrop)]
struct Record {
    #[zeroize(skip)]
    key: Arc<ntt::Key>,
    states: Vec<State>,
    sample: sample::Sample,
    // Four z, one c, four w in coefficient and NTT order.
    polys: Vec<Poly>,
    hat: Vec<Poly>,
    hints: [bool; 1024],
    preimage: [u8; 832],
    digest: [u8; 32],
    seed: [u8; 32],
}

// The verifier uses these same public parameters to rebuild the exact
// relation without parsing or supplying a signature.
struct Parameters {
    key: Arc<ntt::Key>,
    mu: [u8; 64],
    first: u32,
    blocks: u32,
}

fn prepare(public: &[u8]) -> Vec<Parameters> {
    let expand = |pk: &[u8]| {
        let mut framed = [0; 98];
        Shake256::default()
            .chain(pk)
            .finalize_xof()
            .read(&mut framed[..64]);
        (Arc::new(ntt::Key::new(pk)), framed)
    };
    let shared = public
        .chunks_exact(PUBLIC)
        .all(|r| r[..1312] == public[..1312])
        .then(|| expand(&public[..1312]));
    public
        .par_chunks_exact(PUBLIC)
        .map(|pair| {
            let (pk, msg) = pair.split_at(1312);
            let (key, mut framed) = shared.clone().unwrap_or_else(|| expand(pk));
            framed[66..].copy_from_slice(msg);
            let mut mu = [0; 64];
            Shake256::default()
                .chain(&framed)
                .finalize_xof()
                .read(&mut mu);
            Parameters {
                key,
                mu,
                first: 0,
                blocks: 1,
            }
        })
        .collect()
}

fn record(sig: &[u8], params: &Parameters) -> Result<Record> {
    let key = params.key.clone();
    let mut preimage = [0; 832];
    preimage[..64].copy_from_slice(&params.mu);
    let mut states = Vec::with_capacity(8);
    let seed = sig[..32].try_into()?;
    let sample = sample::Sample::new(&mut states, &sig[..32]);
    let mut polys = Vec::with_capacity(9);
    for j in 0..4 {
        let z: Poly = from_fn(|i| 131072 - unpack(&sig[32..], 256 * j + i, 18));
        if z.iter().any(|v| v.abs() > MAX_Z) {
            return Err("ML-DSA-44 z is out of range".into());
        }
        polys.push(z.map(|x| x.rem_euclid(Q)));
    }
    polys.push(sample.polynomial());
    let mut hat = Vec::with_capacity(9);
    hat.extend(polys.iter().copied().map(ntt::forward));
    let h = &sig[2336..];
    let mut hints = [false; 1024];
    let mut pos = 0;
    for i in 0..4 {
        let end = h[80 + i] as usize;
        if end < pos || end > 80 || h[pos..end].windows(2).any(|p| p[0] >= p[1]) {
            return Err("ML-DSA hint positions".into());
        }
        for &j in &h[pos..end] {
            hints[256 * i + j as usize] = true;
        }
        pos = end;
        let product = from_fn(|k| key.product(&hat, 256 * i + k));
        let w = ntt::inverse(product);
        // Four little-endian six-bit coefficients occupy exactly three bytes.
        let packed = &mut preimage[64 + i * 192..][..192];
        for (j, dst) in packed.chunks_exact_mut(3).enumerate() {
            let word = (0..4).fold(0u32, |word, k| {
                let p = 4 * j + k;
                word | ((coeff::high(w[p], hints[256 * i + p]) as u32) << (6 * k))
            });
            dst.copy_from_slice(&word.to_le_bytes()[..3]);
        }
        polys.push(w);
        hat.push(product);
    }
    if h[pos..80].iter().any(|&x| x != 0) {
        return Err("nonzero hint padding".into());
    }
    let state = shake(&mut states, &preimage);
    let digest = from_fn(|i| state[i / 8].to_le_bytes()[i % 8]);
    if digest != seed {
        return Err("ML-DSA-44 challenge mismatch".into());
    }
    Ok(Record {
        key,
        states,
        sample,
        polys,
        hat,
        hints,
        preimage,
        digest,
        seed,
    })
}

const KECCAK: u16 = 0;
const OUT: u32 = 2;
const INPUT: u32 = OUT + 1600;
const RATE: u32 = 1088;
const BLOCK: u32 = 2 + RATE;
const XOR: u32 = BLOCK + RATE;
fn absorb() -> TableSpec {
    let mut t = table("shake256_absorb", 2 * RATE);
    t.num_wires += 2 * RATE;
    for j in 0..RATE {
        let (a, b, dst) = (2 + j, BLOCK + j, XOR + j);
        let carry = dst + RATE;
        t.forward_schedule.push(BitSliceOp::SkipAdd {
            dst_lo: dst,
            dst_hi: carry,
            inputs: [a, a, b, b, 0, 0, 0],
        });
        linear(&mut t, [(a, 1), (b, 1), (carry, -2), (dst, -1)]);
    }
    t
}

const SEED: u32 = 2 + 8 * PUBLIC as u32;
const DIGEST: u32 = SEED + 256;
const HINTS: u32 = DIGEST + 256;
const SLACK: u32 = HINTS + 1024;
fn challenge(w: &mut Witness, records: &[Record], public: Vec<u8>) -> (u16, Vec<OneHotChunkSpec>) {
    let n = public.len() / PUBLIC;
    let bits = n.next_power_of_two().ilog2() as u8;
    let mut t = public_table("challenge", SEED - 2, SLACK + 7 - SEED + 2 * bits as u32);
    let clock = pointer(&mut t, SLACK + 7, bits);
    for i in (0..256).step_by(32) {
        equation(&mut t, &[(SEED + i, 32, 1), (DIGEST + i, 32, -1)], 0);
    }
    // A bitmap of weight <=80 has a unique canonical HintBitPack.
    let mut terms = vec![(SLACK, 7, 1)];
    // Compress 32 full groups and two 15-bit groups. The two remaining
    // bits enter the final equality directly, alongside the seven slack bits.
    let mut builder = crate::Builder::new(&mut t);
    let mut first = HINTS;
    for size in [31; 32].into_iter().chain([15, 15]) {
        let count = builder.popcount(&(first..first + size).collect::<Vec<_>>());
        terms.push((count.start, count.len() as u32, 1));
        first += size;
    }
    terms.extend((first..SLACK).map(|i| (i, 1, 1)));
    equation(&mut t, &terms, -80);
    let id = packed_rows(w, t, n, Some(public), !records.is_empty(), |i, row| {
        let rec = &records[i];
        row.bytes(&rec.seed);
        row.bytes(&rec.digest);
        let mut weight = 0;
        for chunk in rec.hints.chunks_exact(64) {
            let word = chunk
                .iter()
                .rev()
                .fold(0u64, |w, &h| (w << 1) | u64::from(h));
            weight += u64::from(word.count_ones());
            row.put(word, 64);
        }
        row.put(80 - weight, 7);
        row.pointer(i as u64, bits);
    });
    (id, clock)
}

fn linked(data: &[u8]) -> Result<Witness> {
    let public: Vec<u8> = data
        .chunks_exact(PITCH)
        .flat_map(|rec| rec[..PUBLIC].iter().copied())
        .collect();
    let mut params = prepare(&public);
    let records = data
        .par_chunks_exact(PITCH)
        .zip(params.par_iter_mut())
        .map(|(r, p)| {
            let rec = record(&r[PUBLIC..], p)?;
            p.blocks = u32::try_from(rec.states.len() - 7)?;
            Ok(rec)
        })
        .collect::<Result<Vec<_>>>()?;
    assemble(&public, params, records)
}

/// Derive the verification relation and statement for concatenated
/// 1312-byte public keys and 32-byte messages. Supply one SampleInBall
/// block count per record (normally 1). These are public shape parameters.
/// The returned key material is independent of private signature data.
pub fn ml_dsa44_relation(public: &[u8], sample_blocks: &[u8]) -> Result<(SrelBundle, Vec<u8>)> {
    if !(1..=1024).contains(&sample_blocks.len())
        || sample_blocks.contains(&0)
        || public.len() != PUBLIC * sample_blocks.len()
    {
        return Err("invalid ML-DSA-44 public batch shape".into());
    }
    let mut params = prepare(public);
    for (p, &blocks) in params.iter_mut().zip(sample_blocks) {
        p.blocks = blocks.into();
    }
    // Only the prover fills streams. All table sizes and edges below are
    // derived from the public data, including the rare extra squeezes.
    let w = assemble(public, params, vec![])?;
    Ok((w.srel, w.statement))
}

fn assemble(public: &[u8], mut params: Vec<Parameters>, records: Vec<Record>) -> Result<Witness> {
    let n = params.len();
    let mut count = 0u32;
    for p in &mut params {
        p.first = count;
        count = count
            .checked_add(p.blocks)
            .and_then(|x| x.checked_add(7))
            .ok_or("too many permutations")?;
    }
    let mut w = Witness::new("ml-dsa-44", &[]);
    let uniform = params.iter().all(|p| p.blocks == params[0].blocks);
    let stride = (params[0].blocks + 7) as usize;
    let starts: Vec<_> = params.iter().map(|p| p.first as usize).collect();
    packed_rows(
        &mut w,
        hashes::keccak(false),
        count as usize,
        None,
        !records.is_empty(),
        |i, row| {
            let index = if uniform {
                i / stride
            } else {
                starts.partition_point(|&start| start <= i) - 1
            };
            for word in records[index].states[i - starts[index]] {
                row.put(word, 64);
            }
        },
    );
    let coeff = packed_rows(
        &mut w,
        coeff::spec(),
        coeff::ROWS * n,
        None,
        !records.is_empty(),
        |i, row| {
            let rec = &records[i / coeff::ROWS];
            let start = (i % coeff::ROWS) * coeff::LANES as usize;
            let (p, j) = (start / 256, start % 256);
            let len = coeff::LANES as usize;
            coeff::write(
                row,
                &rec.polys[p][j..j + len],
                &rec.polys[5 + p][j..j + len],
                &rec.hints[start..start + len],
            );
        },
    );
    let (challenge, clock) = challenge(&mut w, &records, public.to_vec());
    let absorption = packed_rows(
        &mut w,
        absorb(),
        7 * n,
        None,
        !records.is_empty(),
        |i, row| {
            let rec = &records[i / 7];
            let j = i % 7;
            let last;
            let bytes = if j == 6 {
                last = padded(&rec.preimage[816..]);
                last.as_slice()
            } else {
                &rec.preimage[j * 136..][..136]
            };
            let input = &rec.states[rec.states.len() - 7 + j];
            for (&lane, b) in input.iter().zip(bytes.chunks_exact(8)) {
                row.put(lane ^ u64::from_le_bytes(b.try_into().unwrap()), 64);
            }
            row.bytes(bytes);
        },
    );
    let mut links = vec![];
    let ntt = ntt::attach(&mut w, &records, &params, &mut links);
    sample::attach(&mut w, &records, &params, ntt, &mut links);
    // Keep the message, mu and mixed public keys record-specific. A
    // variable number of squeezes also changes the Keccak row pitch.
    let uniform = n > 1 && uniform;
    let shared_key = params.iter().all(|p| Arc::ptr_eq(&p.key, &params[0].key));
    let prefix = if shared_key { PUBLIC - 32 } else { 0 };
    for (i, (rec, bytes)) in params.iter().zip(public.chunks_exact(PUBLIC)).enumerate() {
        let i = i as u32;
        let first = rec.first;
        let hash = first + rec.blocks;
        if uniform {
            pin(
                &mut links,
                Port(challenge, i, 2 + 8 * prefix as u32),
                &bytes[prefix..],
            );
            pin(&mut links, Port(absorption, i * 7, BLOCK), &rec.mu);
            if i > 0 {
                continue;
            }
        }
        let first_link = links.len();
        pin(
            &mut links,
            Port(challenge, i, 2),
            &bytes[..if uniform { prefix } else { PUBLIC }],
        );
        links.push(Copy(
            Port(challenge, i, SEED),
            Port(KECCAK, first, INPUT),
            256,
        ));
        pin(
            &mut links,
            Port(KECCAK, first, INPUT + 256),
            &padded(&[0; 32])[32..],
        );
        pin(&mut links, Port(KECCAK, first, INPUT + RATE), &[0; 64]);
        for j in first + 1..hash {
            links.push(Copy(Port(KECCAK, j - 1, OUT), Port(KECCAK, j, INPUT), 1600));
        }
        links.push(Copy(
            Port(KECCAK, hash + 6, OUT),
            Port(challenge, i, DIGEST),
            256,
        ));
        let start = i * 7;
        pin(&mut links, Port(absorption, start, 2), &[0; 136]);
        if !uniform {
            pin(&mut links, Port(absorption, start, BLOCK), &rec.mu);
        }
        pin(
            &mut links,
            Port(absorption, start + 6, BLOCK + 128),
            &padded(&[0; 16])[16..],
        );
        pin(&mut links, Port(KECCAK, hash, INPUT + RATE), &[0; 64]);
        for j in 0..7 {
            links.push(Copy(
                Port(absorption, start + j, XOR),
                Port(KECCAK, hash + j, INPUT),
                RATE as u16,
            ));
            if j != 0 {
                links.push(Copy(
                    Port(KECCAK, hash + j - 1, OUT),
                    Port(absorption, start + j, 2),
                    RATE as u16,
                ));
                links.push(Copy(
                    Port(KECCAK, hash + j - 1, OUT + RATE),
                    Port(KECCAK, hash + j, INPUT + RATE),
                    512,
                ));
            }
        }
        if uniform {
            repeat_links(&mut links[first_link..], n, &w);
        }
        if i > 0 {
            continue;
        }
        let coeff_links = links.len();
        for row in 0..coeff::ROWS as u32 {
            let j = row * coeff::LANES;
            for (src, poly) in [(coeff::Z, 0), (coeff::W, 5)] {
                links.push(Copy(
                    Port(coeff, row, src),
                    Port(ntt, poly + j / 256, 2 + 23 * (j % 256)),
                    (23 * coeff::LANES) as u16,
                ));
            }
            links.push(Copy(
                Port(coeff, row, coeff::HINT),
                Port(challenge, 0, HINTS + j),
                coeff::LANES as u16,
            ));
            // Split the packed run exactly at SHAKE rate boundaries.
            let bit = 512 + j * 6;
            let (block, off) = (bit / RATE, bit % RATE);
            let width = 6 * coeff::LANES;
            let first = (RATE - off).min(width);
            links.push(Copy(
                Port(coeff, row, coeff::W1),
                Port(absorption, block, BLOCK + off),
                first as u16,
            ));
            if first < width {
                links.push(Copy(
                    Port(coeff, row, coeff::W1 + first),
                    Port(absorption, block + 1, BLOCK),
                    (width - first) as u16,
                ));
            }
        }
        repeat_links(&mut links[coeff_links..], n, &w);
    }
    let mut hw = HotwireLinkSpec {
        regions: vec![(challenge, clock, vec![], vec![])],
        bindings: links,
        virtual_reads: vec![],
    };
    hw.coalesce_bindings();
    w.srel.hotwire = Some(hw);
    Ok(w)
}

pub(super) fn batch(input: Option<&Path>, n: usize) -> Result<Witness> {
    if !(1..=1024).contains(&n) {
        return Err("ML-DSA batch must have 1..=1024 records".into());
    }
    let data = if let Some(p) = input {
        let data = read_batch(p, n * PITCH)?;
        if data.len() != PITCH * n {
            return Err("bad ML-DSA batch length".into());
        }
        data
    } else {
        // Reproducible benchmark keys only.
        let sk = SigningKey::<MlDsa44>::from_seed(&[42; 32].into());
        let pk = sk.verifying_key().encode();
        let mut data = Zeroizing::new(vec![0; n * PITCH]);
        data.par_chunks_exact_mut(PITCH)
            .enumerate()
            .for_each(|(i, rec)| {
                let msg = blake3::hash(&(i as u64).to_le_bytes());
                let sig = sk.sign(msg.as_bytes());
                rec[..1312].copy_from_slice(&pk);
                rec[1312..1344].copy_from_slice(msg.as_bytes());
                rec[1344..].copy_from_slice(&sig.encode());
            });
        data
    };
    linked(&data)
}

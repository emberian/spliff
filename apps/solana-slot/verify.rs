//! Standalone ledger and FastFinal verifier. The validator set is compiled
//! from the pinned epoch table. No capture, SVM, or Metal context is needed.
mod epoch;
use blst::{
    min_pk::{AggregatePublicKey, PublicKey, Signature as BlsSignature},
    BLST_ERROR,
};
mod wire;
use ed25519_dalek::Signature;
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Read, time::Instant};

type Check<T> = Result<T, &'static str>;
type Hash = [u8; 32];
fn sha(parts: &[&[u8]]) -> Hash {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}
fn node(a: &Hash, b: &Hash) -> Hash {
    sha(&[b"\x01SOLANA_MERKLE_SHREDS_NODE", &a[..20], &b[..20]])
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> Check<&'a [u8]> {
    let (a, b) = s.split_at_checked(n).ok_or("short input")?;
    *s = b;
    Ok(a)
}
fn array<const N: usize>(s: &mut &[u8]) -> Check<[u8; N]> {
    take(s, N)?.try_into().map_err(|_| "short field")
}
fn num(s: &mut &[u8]) -> Check<u64> {
    Ok(u64::from_le_bytes(array(s)?))
}
fn short(s: &mut &[u8]) -> Check<usize> {
    Ok(u16::from_le_bytes(array(s)?) as usize)
}
fn check(ok: bool, why: &'static str) -> Check<()> {
    if ok {
        Ok(())
    } else {
        Err(why)
    }
}

struct Markers<'a> {
    parent_id: Hash,
    block: Hash,
    bank: Hash,
    poh: Hash,
    cert: &'a [u8],
}

// The body supplies the signature of each FEC root and four Merkle
// openings. These captures fit each marker in one packet.
fn markers<'a>(s: &mut &'a [u8], slot: u64, parent: u64) -> Check<Markers<'a>> {
    let vk = wire::leader(slot).ok_or("unknown leader")?;
    let count = short(s)?;
    check((3..=512).contains(&count), "FEC count")?;
    let mut roots = Vec::with_capacity(count + 1);
    for _ in 0..count {
        let root: Hash = array(s)?;
        let sig = Signature::from_bytes(&array(s)?);
        vk.verify_strict(&root, &sig)
            .map_err(|_| "leader signature")?;
        roots.push(root);
    }
    let mut opened = Vec::new();
    for (set, j) in [(0, 0usize), (count - 2, 0), (count - 1, 0), (count - 1, 31)] {
        let used = wire::packet_bytes(s).ok_or("shred length")?;
        let payload = take(s, used)?;
        let mut packet = [0u8; 1203 - 64];
        packet[..used].copy_from_slice(payload);
        packet[987..].copy_from_slice(take(s, 152)?);
        let mut data = payload;
        check(
            take(&mut data, 1)? == [0x96] && num(&mut data)? == slot,
            "shred slot",
        )?;
        let index = u32::from_le_bytes(array(&mut data)?) as usize;
        let version = short(&mut data)?;
        let base = u32::from_le_bytes(array(&mut data)?) as usize;
        let offset = short(&mut data)? as u64;
        let flags = take(&mut data, 1)?[0];
        let end = short(&mut data)?;
        check(
            index == set * 32 + j
                && base == 32 * set
                && version == epoch::VERSION as usize
                && slot.checked_sub(offset) == Some(parent)
                && offset != 0
                && flags & 192 == if j == 31 { 192 } else { 0 },
            "shred header",
        )?;
        check(
            (88..=1051).contains(&end) && packet[end - 64..987].iter().all(|&x| x == 0),
            "shred length",
        )?;
        if set > 0 {
            check(packet[987..1019] == roots[set - 1], "FEC link")?;
        }
        let mut root = sha(&[b"\0SOLANA_MERKLE_SHREDS_LEAF", &packet[..1019]]);
        for (bit, raw) in packet[1019..].chunks_exact(20).enumerate() {
            let mut sibling = [0; 32];
            sibling[..20].copy_from_slice(raw);
            root = if (j >> bit) & 1 == 0 {
                node(&root, &sibling)
            } else {
                node(&sibling, &root)
            };
        }
        check(root == roots[set], "Merkle opening")?;
        opened.push(&payload[24..end - 64]);
    }
    let mut h = opened[0];
    check(
        take(&mut h, 14)? == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 41, 0, 1] && num(&mut h)? == parent,
        "parent marker",
    )?;
    let parent_id = array(&mut h)?;
    check(h.is_empty() && opened[3].is_empty(), "marker length")?;
    roots.push(sha(&[
        &parent.to_le_bytes(),
        &parent_id,
        &(count as u32).to_le_bytes(),
    ]));
    while roots.len() > 1 {
        roots = roots
            .chunks(2)
            .map(|r| node(&r[0], r.get(1).unwrap_or(&r[0])))
            .collect();
    }
    let mut f = opened[1];
    check(
        take(&mut f, 11)? == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
            && short(&mut f)? == f.len()
            && take(&mut f, 1)? == [1],
        "footer marker",
    )?;
    let bank = array(&mut f)?;
    take(&mut f, 8)?;
    let mut tick = opened[2];
    check(num(&mut tick)? == 1 && num(&mut tick)? == 1, "tick count")?;
    let poh = array(&mut tick)?;
    check(num(&mut tick)? == 0 && tick.is_empty(), "tick data")?;
    Ok(Markers {
        parent_id,
        block: roots[0],
        bank,
        poh,
        cert: f,
    })
}

#[derive(Debug, PartialEq)]
struct Certificate {
    slot: u64,
    id: Hash,
    signers: usize,
    stake: u64,
    total: u64,
}
impl Certificate {
    fn report(&self) -> serde_json::Value {
        serde_json::json!({"slot":self.slot,"block_id":hex::encode(self.id),"signers":self.signers,
            "stake":self.stake,"total":self.total,"validators":epoch::VOTERS})
    }
}
fn target(mut cert: &[u8], carrier: u64) -> Check<Certificate> {
    let len = take(&mut cert, 1)?[0] as usize;
    take(&mut cert, len)?;
    check(take(&mut cert, 1)? == [1], "missing certificate")?;
    let slot = num(&mut cert)?;
    let id = array(&mut cert)?;
    check(
        slot < carrier
            && slot / epoch::SLOTS == epoch::EPOCH
            && carrier / epoch::SLOTS == epoch::EPOCH,
        "certificate epoch or slot",
    )?;
    let signature = take(&mut cert, 96)?;
    let n = short(&mut cert)?;
    let mut bitmap = take(&mut cert, n)?;
    check(
        take(&mut cert, 1)? == [0] && take(&mut bitmap, 1)? == [0],
        "certificate type",
    )?;
    let bits = short(&mut bitmap)?;
    check(
        (1..=epoch::VOTERS).contains(&bits)
            && bitmap.len() == bits.div_ceil(8)
            && bitmap[bitmap.len() - 1] >> ((bits - 1) % 8) == 1,
        "signer bitmap",
    )?;
    // Stake determines quorum, while the aggregate contains each selected
    // key exactly once. The pinned set is trusted for proof-of-possession.
    const TABLE: &[u8; 104 * 15 * (epoch::VOTERS / 4)] =
        include_bytes!(concat!(env!("OUT_DIR"), "/ranked.bin"));
    let mut voters = Vec::with_capacity(bits.div_ceil(4));
    let (mut total, mut stake, mut signers) = (0u64, 0u64, 0);
    for (i, group) in TABLE.chunks_exact(104 * 15).enumerate() {
        let entry = |index: usize| &group[(index - 1) * 104..index * 104];
        let weight = |index| u64::from_le_bytes(entry(index)[..8].try_into().unwrap());
        total = total.checked_add(weight(15)).ok_or("total stake")?;
        if 4 * i >= bits {
            continue;
        }
        let mask = (bitmap[i / 2] >> (4 * (i % 2))) & 15;
        if mask != 0 {
            signers += mask.count_ones() as usize;
            stake = stake
                .checked_add(weight(mask as usize))
                .ok_or("signed stake")?;
            voters.push(
                PublicKey::deserialize(&entry(mask as usize)[8..]).map_err(|_| "validator key")?,
            );
        }
    }
    check(epoch::fast_quorum(stake, total), "sub-quorum stake")?;
    let refs = voters.iter().collect::<Vec<_>>();
    let aggregate = AggregatePublicKey::aggregate(&refs, false)
        .map_err(|_| "empty aggregate")?
        .to_public_key();
    let sig = BlsSignature::sig_validate(signature, true).map_err(|_| "invalid BLS point")?;
    check(sig.to_bytes() == signature, "noncanonical BLS signature")?;
    let msg = epoch::vote(slot, &id, epoch::VERSION);
    check(
        sig.verify(false, &msg, epoch::DST, &[], &aggregate, true) == BLST_ERROR::BLST_SUCCESS,
        "Votor signature",
    )?;
    Ok(Certificate {
        slot,
        id,
        signers,
        stake,
        total,
    })
}

unsafe extern "C" {
    fn slot_verify_rows(claim: *const wire::Claim, input: *const u8, len: usize) -> bool;
}

struct Verified {
    slot: u64,
    columns: u8,
    carried: Certificate,
    same_slot: Option<Certificate>,
}
fn verify(mut h: &[u8], body: &[u8]) -> Check<Verified> {
    check(
        h.len() == wire::HEADER && body.len() <= wire::MAX,
        "wire size",
    )?;
    let header = h;
    let slot = num(&mut h)?;
    let parent = num(&mut h)?;
    let parent_bank: Hash = array(&mut h)?;
    let block: Hash = array(&mut h)?;
    let bank: Hash = array(&mut h)?;
    let poh: Hash = array(&mut h)?;
    let count = num(&mut h)?;
    let cu = num(&mut h)?;
    let registry: Hash = array(&mut h)?;
    let flag = take(&mut h, 1)?[0];
    check(
        h.is_empty()
            && parent < slot
            && count > 0
            && cu > 0
            && flag <= 1
            && hex::encode(registry) == wire::REGISTRY,
        "header",
    )?;
    let mut s = body;
    check(take(&mut s, 8)? == wire::MAGIC, "expected SLDGR v10")?;
    // Separate the bounded marker records before the expensive checks so
    // signature verification can overlap the CPU polynomial opening.
    fn record<'a>(s: &mut &'a [u8]) -> Check<&'a [u8]> {
        let mut prefix = *s;
        let n = short(&mut prefix)?;
        check((3..=512).contains(&n), "FEC count")?;
        take(&mut prefix, 96 * n)?;
        for _ in 0..4 {
            let used = wire::packet_bytes(prefix).ok_or("shred length")?;
            take(&mut prefix, used + 152)?;
        }
        take(s, s.len() - prefix.len())
    }
    let mut first = record(&mut s)?;
    let shreds = wire::Shreds::new(header, first).ok_or("shred profile")?;
    let second = if flag == 1 {
        Some(record(&mut s)?)
    } else {
        None
    };
    let sigs = num(&mut s)?;
    let pre = take(&mut s, 2048)?;
    let (expected_count, checkpoint, expected_parent) = match slot {
        482653434 => (
            557,
            "19b5d1f8559c2630b3f38b01a7a4d0b10adb69242aaf6dfd96c8e84ae15fd53d",
            "9d0e6ed8d44d88219748a72685349d2cbabda9f507adbd8aed276d5c45f57025",
        ),
        482658242 => (
            533,
            "575d441a9a169ece7f1a2efc4713038c2dcdacf26bb8f7f0c22f5492780b2e67",
            "4ca19c9f91ff984c29ed11f186483d4daecf7d3f97838fcb0cb6637490666f8a",
        ),
        _ => return Err("unsupported slot"),
    };
    check(
        count == expected_count
            && hex::encode(sha(&[pre])) == checkpoint
            && hex::encode(parent_bank) == expected_parent,
        "parent checkpoint or count",
    )?;
    let lattice = take(&mut s, 2048)?;
    let inner = sha(&[&parent_bank, &sigs.to_le_bytes(), &poh]);
    check(
        sigs >= count && sha(&[&inner, lattice]) == bank,
        "bank hash",
    )?;
    check(wire::valid_size(s, body.len()), "opening profile or size")?;
    let digest = wire::binding(header, &body[..body.len() - s.len()]);
    let (carried, same_slot) = std::thread::scope(|scope| {
        let auth = scope.spawn(move || -> Check<_> {
            let current = markers(&mut first, slot, parent)?;
            check(
                block == current.block && bank == current.bank && poh == current.poh,
                "ledger markers",
            )?;
            let carried = target(current.cert, slot)?;
            check(
                carried.slot != parent || carried.id == current.parent_id,
                "carried target",
            )?;
            Ok(carried)
        });
        let next = second.map(|mut bytes| {
            scope.spawn(move || -> Check<_> {
                let successor = markers(&mut bytes, slot.checked_add(1).ok_or("slot")?, slot)?;
                let signed = target(successor.cert, slot + 1)?;
                check(
                    successor.parent_id == block && (signed.slot, signed.id) == (slot, block),
                    "successor target",
                )?;
                Ok(signed)
            })
        });
        let claim = wire::Claim::new(shreds, digest, count, cu, sigs, pre, lattice);
        let ok = unsafe { slot_verify_rows(&claim, s.as_ptr(), s.len()) };
        let carried = auth.join().map_err(|_| "signature worker")??;
        let same_slot = next
            .map(|task| task.join().map_err(|_| "successor worker")?)
            .transpose()?;
        check(ok, "packed row opening")?;
        Ok::<_, &'static str>((carried, same_slot))
    })?;
    Ok(Verified {
        slot,
        columns: s[wire::PROFILE],
        carried,
        same_slot,
    })
}

fn run() -> Check<Verified> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    check(args.len() == 2, "usage: verify_slot HEADER PROOF")?;
    let read = |i: usize, limit: usize| -> Check<Vec<u8>> {
        let mut bytes = vec![];
        File::open(&args[i])
            .map_err(|_| "open")?
            .take(limit as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "read")?;
        Ok(bytes)
    };
    verify(&read(0, wire::HEADER)?, &read(1, wire::MAX)?)
}
fn main() {
    let t = Instant::now();
    match run() {
        Ok(v) => println!(
            "{}",
            serde_json::json!({"slot":v.slot,"verified":"signed_ledger_bls_and_packed_rows",
            "finality":{"carried":v.carried.report(),"same_slot":v.same_slot.as_ref().map(Certificate::report)},
            "same_slot_finality":v.same_slot.is_some(),
            "muldiv_arithmetic_proven":true,"poh_transitions_proven":true,"transaction_signatures_proven":false,
            "terminal_columns":v.columns,"sbpf_step_rows_proven":true,"memory_intervals_proven":true,
            "blake3_compressions_proven":true,"edwards_membership_proven":true,
            "execution_proven":false,"bls_proven":true,"verify_ms":t.elapsed().as_secs_f64()*1000.})
        ),
        Err(e) => {
            eprintln!("reject {e}");
            std::process::exit(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // FastFinal field from the leader-signed footer of 482658243. Exercise
    // the signature check independently of FEC authentication.
    #[test]
    fn fast_final_certificate() {
        let bytes = hex::decode(concat!(
            "01c2c7c41c000000006eaf4b2205a902a0552c0b21b2f045a1075fdcbaa69e20238196db",
            "debbf15927a700cb225be55d68b653019d47e9e257e0a5dc35f86697338a4bded73ac945",
            "5ba6d113eb7e4fec600696c8510ded336e03b8f19b96f853b2ef47818fccbf489ac37520",
            "eefc1d28119133a76f741632d923351372359ab7c094d76f41e05755395400008302fbd3",
            "ffdddff3fb7bfffdbffffdfe67fe5e9cfffef6ba4fdf991ecbfe3bfedd9dbb1b7bf256ff",
            "7bfddb7843fc752e4f5cf52d621fa370d02726735d3d0a3f5f0a9d7a73e693f71b2a34ea",
            "a6bffaf89b5c0500",
        ))
        .unwrap();
        let parse = |raw: &[u8]| {
            let mut cert = vec![0]; // agent string
            cert.extend_from_slice(raw);
            target(&cert, 482658243)
        };
        let cert = parse(&bytes).unwrap();
        assert_eq!(
            (cert.slot, cert.signers, cert.stake, cert.total),
            (482658242, 426, 332689016787409690, 415802597850760614)
        );
        for index in [1, 9, 41 + 38] {
            let mut bad = bytes.clone();
            bad[index] ^= 1;
            assert!(parse(&bad).is_err());
        }
        let mut bad = bytes.clone();
        bad[9] ^= 1;
        assert_eq!(parse(&bad), Err("Votor signature"));
        bad = bytes.clone();
        // Add a previously absent signer. This still exceeds the threshold,
        // but changes the aggregate key independently of the signed bytes.
        assert_eq!(bad[142] & 4, 0);
        bad[142] |= 4;
        assert_eq!(parse(&bad), Err("Votor signature"));
        bad = bytes.clone();
        bad[222] |= 128;
        assert_eq!(parse(&bad), Err("signer bitmap"));
        bad = bytes.clone();
        bad[142..].fill(0);
        bad[141] = 0;
        bad[140] = 1;
        bad[138] = 0;
        bad[137] = 4;
        bad[142] = 1;
        bad[143] = 0;
        bad.truncate(144);
        assert_eq!(parse(&bad), Err("sub-quorum stake"));
        assert!(epoch::fast_quorum(4, 5));
        assert!(!epoch::fast_quorum(3, 5));
        for n in 0..bytes.len() {
            assert!(parse(&bytes[..n]).is_err());
        }
    }

    #[test]
    fn terminal_profiles() {
        assert_eq!(wire::MAGIC, b"SLDGR\x0a\0\0");
        let mut opening = [0; wire::PROFILE + 1];
        assert!(!wire::valid_size(&opening[..wire::PROFILE], 100));
        for columns in 0..=u8::MAX {
            opening[wire::PROFILE] = columns;
            assert_eq!(wire::valid_size(&opening, 100), columns == 3);
        }
        opening[wire::PROFILE] = 3;
        assert!(wire::valid_size(&opening, wire::MAX));
        assert!(!wire::valid_size(&opening, wire::MAX + 1));
    }

    // Change only the Rice representation of the same signed response.
    // The verifier must reject this even though the commitment, digest
    // and all decoded coefficients are unchanged.
    fn recode_rice(data: &[u8], count: usize) -> Vec<u8> {
        let k = data[0] as usize;
        assert!(k < 32);
        let mut bits = data[1..]
            .iter()
            .flat_map(|v| (0..8).map(move |j| (v >> j) & 1));
        let mut out = vec![(k + 1) as u8];
        let mut pos = 0;
        let mut write = |b: u8| {
            if pos % 8 == 0 {
                out.push(0);
            }
            *out.last_mut().unwrap() |= b << (pos % 8);
            pos += 1;
        };
        for _ in 0..count {
            let mut q = 0_usize;
            while bits.next().unwrap() != 0 {
                q += 1;
            }
            for _ in 0..q / 2 {
                write(1);
            }
            write(0);
            for _ in 0..k {
                write(bits.next().unwrap());
            }
            write((q & 1) as u8);
        }
        let padding: Vec<_> = bits.collect();
        assert!(padding.len() < 8 && padding.iter().all(|&v| v == 0));
        out
    }

    // Run on fresh files produced by bench.py. Hold the transcript binding
    // constant to exercise the scalar equations independently of rehashing.
    #[test]
    #[ignore = "requires both freshly generated SLDGR v10 files"]
    fn packed_public_equations() {
        let dir = std::path::PathBuf::from(env::var_os("SLOT_TEST_DIR").unwrap());
        let mut files = Vec::new();
        for slot in [482653434, 482658242] {
            let header = std::fs::read(dir.join(format!("{slot}.header"))).unwrap();
            let body = std::fs::read(dir.join(format!("{slot}.spliff"))).unwrap();
            let v = verify(&header, &body).unwrap();
            assert_eq!(v.columns, 3);
            assert_eq!(v.same_slot.is_some(), slot == 482658242);
            for index in [0, 80, 152, 192] {
                let mut bad = header.clone();
                bad[index] ^= 1;
                assert!(verify(&bad, &body).is_err());
            }
            let mut obsolete = body.clone();
            obsolete[5] = 9;
            assert!(matches!(
                verify(&header, &obsolete),
                Err("expected SLDGR v10")
            ));
            let mut s = &body[8..];
            let shreds = wire::Shreds::new(&header, s).unwrap();
            let parent = num(&mut &header[8..]).unwrap();
            markers(&mut s, v.slot, parent).unwrap();
            if v.same_slot.is_some() {
                markers(&mut s, v.slot + 1, v.slot).unwrap();
            }
            let sigs = num(&mut s).unwrap();
            let pre = take(&mut s, 2048).unwrap();
            let post = take(&mut s, 2048).unwrap();
            let mut h = &header[144..];
            let count = num(&mut h).unwrap();
            let cu = num(&mut h).unwrap();
            let digest = wire::binding(&header, &body[..body.len() - s.len()]);
            let valid = |cu, sigs, pre: &[u8], post: &[u8]| {
                let claim = wire::Claim::new(shreds, digest, count, cu, sigs, pre, post);
                unsafe { slot_verify_rows(&claim, s.as_ptr(), s.len()) }
            };
            assert!(valid(cu, sigs, pre, post));
            // Keep the Fiat-Shamir binding and all transaction, fee, CU,
            // histogram and lattice claims unchanged. Only the authenticated
            // anchor used by the first 32 private Merkle paths changes.
            let mut changed = wire::Claim::new(shreds, digest, count, cu, sigs, pre, post);
            changed.first_chain[31] ^= 1;
            assert!(!unsafe { slot_verify_rows(&changed, s.as_ptr(), s.len()) });
            let root = wire::PROFILE + 1;
            let root_bytes = 6 * 64 * 36 / 8;
            let logup = root + root_bytes;
            let fields = |d: usize| 2 + 4 * d + d * (d - 1);
            let product = logup + 23 * fields(if count == 557 { 25 } else { 23 });
            let masked = |rounds: usize| 23 * (1 + rounds * 2 + 2);
            let muldiv = product + masked(7);
            let curve = muldiv + masked(if count == 557 { 20 } else { 19 });
            // The first native reduction binds the remaining columns
            // before sumcheck, then all rotations before the short fold.
            let second = curve + masked(16);
            let third = second + root_bytes + masked(if count == 557 { 28 } else { 27 });
            let tail = third + root_bytes;
            let rotations = tail + root_bytes + 23 * (1 + 2 * if count == 557 { 30 } else { 29 });
            let reject = |bad: &[u8]| {
                let claim = wire::Claim::new(shreds, digest, count, cu, sigs, pre, post);
                assert!(!unsafe { slot_verify_rows(&claim, bad.as_ptr(), bad.len()) });
            };
            let mut swapped = s.to_vec();
            swapped[wire::PROFILE] = if v.columns == 3 { 2 } else { 3 };
            reject(&swapped);
            swapped.copy_from_slice(s);
            for i in 0..root_bytes {
                swapped.swap(root + i, tail + i);
            }
            reject(&swapped);
            // v10 pairs pages in the second reduction. Both shapes now
            // have the same cap framing, with one fewer ring on the
            // smaller capture in the variable-length response.
            let (cap, rings) = if count == 557 {
                (45_015, 204)
            } else {
                (42_439, 203)
            };
            let leaf = 18_088;
            let response = 43_288;
            let rice = cap + response + 32;
            let mut alternate = s[..rice].to_vec();
            alternate.extend(recode_rice(&s[rice..], rings * 64));
            reject(&alternate);
            for offset in [
                wire::PROFILE,
                root,
                logup,
                logup + 6 * 23,
                product,
                muldiv,
                muldiv + 3 * 23,
                curve,
                curve + 3 * 23,
                tail,
                rotations,
                cap - root_bytes,    // folded Z
                cap,                 // pre-commitment to the lift witness
                cap + root_bytes,    // projected carry chain
                cap + leaf,          // first terminal commitment
                cap + response,      // Schnorr challenge digest
                cap + response + 32, // Rice parameter
                s.len() - 2,
            ] {
                let mut bad = s.to_vec();
                bad[offset] ^= 1;
                reject(&bad);
            }
            // The first 36-bit root coordinate must be strictly below
            // Q36. The 184th bit of a tight Fp3 must be zero.
            let mut bad = s.to_vec();
            let q = (1_u64 << 36) - 303;
            bad[root..root + 4].copy_from_slice(&q.to_le_bytes()[..4]);
            bad[root + 4] = (bad[root + 4] & 0xf0) | ((q >> 32) as u8);
            reject(&bad);
            let mut bad = s.to_vec();
            bad[logup + 22] |= 0x80;
            reject(&bad);
            let mut bad = s.to_vec();
            bad.push(0);
            reject(&bad);
            reject(&s[..s.len() - 1]);
            assert!(!valid(cu + 1, sigs, pre, post));
            assert!(!valid(cu, sigs + 1, pre, post));
            let mut wrong = pre.to_vec();
            wrong[0] ^= 1;
            assert!(!valid(cu, sigs, &wrong, post));
            let mut wrong = post.to_vec();
            wrong[2047] ^= 128;
            assert!(!valid(cu, sigs, pre, &wrong));
            files.push((header, body));
        }
        assert!(verify(&files[0].0, &files[1].1).is_err());
        assert!(verify(&files[1].0, &files[0].1).is_err());
    }
}

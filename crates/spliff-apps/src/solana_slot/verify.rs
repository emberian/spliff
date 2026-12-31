//! Application policy for an independently authenticated capture key.
use super::*;
use spliff_core::srel::{
    Port,
    WireLink::{Copy, Pin},
};

/// Both digests must come from the verifier's own state or trusted capture.
/// The key fixes the guest path, journal identities and epoch assumptions.
/// The pre-lattice digest is a separate public input, absent from the key.
#[derive(Clone, Copy)]
pub struct CaptureExpectation {
    pub slot: u64,
    pub pre_lattice_digest: [u8; 32],
    pub vk_digest: [u8; 32],
}

/// Only 482658242 has a successor certificate for its own block id.
/// The in-footer certificate for 482653432 does not finalize 482653434.
pub fn certificate_target(slot: u64) -> Result<u64> {
    match slot {
        482658242 => Ok(slot),
        482653434 => Ok(482653432),
        _ => Err("unsupported slot".into()),
    }
}

/// Authenticate the exact relation and check its public claim. Verify the
/// receipt against this same statement using the returned key. A caller
/// requiring same-slot finality must also require certificate_target(slot)
/// to equal slot. The earlier target authenticates a separate block.
pub fn capture_verifier(
    srel: SrelBundle,
    statement: &[u8],
    expected: CaptureExpectation,
) -> Result<spliff_verify::VerifierKey> {
    let digest = *blake3::hash(&srel.try_encode().ok_or("invalid capture key")?).as_bytes();
    if digest != expected.vk_digest {
        return Err("unexpected Solana verification key".into());
    }
    check_capture(&srel, statement, expected.slot, expected.pre_lattice_digest)?;
    Ok(spliff_verify::VerifierKey::from_srel_with_digest(
        srel, digest,
    ))
}

pub(super) fn check_capture(
    s: &SrelBundle,
    statement: &[u8],
    slot: u64,
    pre: Digest,
) -> Result<()> {
    let target = certificate_target(slot)?;
    if s.name != format!("solana/{slot}/certificate/{target}") {
        return Err("unexpected capture slot or certificate target".into());
    }
    let size = s.tables.len().checked_mul(8).ok_or("too many tables")?;
    let end = statement
        .len()
        .checked_sub(size)
        .ok_or("truncated capture statement")?;
    let (prefix, mut counts) = statement.split_at(end);
    let mut rows = Vec::with_capacity(s.tables.len());
    let mut offsets = Vec::with_capacity(s.tables.len());
    let mut bits = 0usize;
    for t in &s.tables {
        let n = usize::try_from(num(&mut counts)?)?;
        if n == 0 {
            return Err("empty capture table".into());
        }
        rows.push(n);
        offsets.push(bits);
        bits = n
            .checked_mul(t.public_ties as usize)
            .and_then(|width| bits.checked_add(width))
            .ok_or("capture bit offset overflow")?;
    }
    // check_app_statement also checks the receipt counts when the proof
    // is verified. Validate key-side extents before reading any public bit.
    s.check_row_counts(&rows)
        .ok_or("capture row counts disagree with wiring")?;
    let (public, trailer) = prefix
        .split_at_checked(bits.div_ceil(8))
        .ok_or("short public rows")?;
    if (bits % 8 != 0 && public[bits / 8] >> (bits % 8) != 0)
        || trailer != Witness::new(&s.name, blake3::hash(REGISTRY).as_bytes()).statement
    {
        return Err("invalid capture framing or registry".into());
    }
    let singleton = |name: &str, width: u32| -> Result<(u16, usize)> {
        let mut ids = s.tables.iter().enumerate().filter(|(_, t)| t.name == name);
        let (i, t) = ids.next().ok_or_else(|| format!("missing {name}"))?;
        if ids.next().is_some() || t.public_ties != width || rows[i] != 1 {
            return Err(format!("invalid {name} layout").into());
        }
        Ok((u16::try_from(i)?, offsets[i]))
    };
    let (pre_id, start) = singleton("bank_pre_lattice", 256)?;
    let (head, bank) = singleton("sbpf_bank_hash", 832)?;
    let (block, header) = singleton("solana_block", 640)?;
    let (cert, vote) = singleton("votor_certificate", 1496)?;
    singleton("sbpf_exit", 64)?;
    singleton("votor_quorum", 644)?;
    let links = &s.hotwire.as_ref().ok_or("missing capture wiring")?.bindings;
    let signed_slot = Port(cert, 0, 10);
    if !links.contains(&Copy(Port(head, 0, 578), Port(block, 0, 66), 256))
        || !links.contains(&Copy(signed_slot, Port(block, 0, 578), 64))
    {
        return Err("missing bank or certificate link".into());
    }
    if !links.iter().any(|&link| matches!(link,
        Copy(Port(t, 32, 2), Port(dst, 0, 258), 256)
        if dst == pre_id && s.tables.get(t as usize).is_some_and(|spec| spec.name == "sha256-weighted")
    )) {
        return Err("missing starting lattice SHA link".into());
    }
    // The quorum bitmap leaves all subsequent public rows unaligned.
    let byte = |pos: usize| -> u8 {
        let (index, shift) = (pos / 8, pos % 8);
        let word = u16::from_le_bytes([public[index], public.get(index + 1).copied().unwrap_or(0)]);
        (word >> shift) as u8
    };
    let word = |base: usize| u64::from_le_bytes(std::array::from_fn(|i| byte(base + 8 * i)));
    let digest = |base: usize| -> Digest { std::array::from_fn(|i| byte(base + 8 * i)) };
    if digest(start) != pre {
        return Err("starting lattice digest mismatch".into());
    }
    if word(header) != slot
        || word(header + 576) != target
        || word(vote + 8) != target
        || byte(vote) != 1
        || digest(bank + 576) != digest(header + 64)
    {
        return Err("inconsistent slot, vote or bank hash".into());
    }
    if target == slot {
        if !links.contains(&Copy(signed_slot, Port(block, 0, 2), 64))
            || !links.contains(&Copy(Port(cert, 0, 74), Port(block, 0, 322), 256))
            || digest(vote + 72) != digest(header + 320)
        {
            return Err("successor certificate does not finalize this block".into());
        }
    } else if !links.contains(&Pin(signed_slot, 64, target)) {
        return Err("missing in-footer certificate target".into());
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use spliff_core::srel::WireLink;

    fn output(w: &mut Witness, name: &str, mut data: Vec<u8>) -> u16 {
        let mut spec = public_table(name, data.len() as u32 * 8, 0);
        linear(&mut spec, [(2, 1), (1, -((data[0] & 1) as i8))]);
        data.resize(data.len().next_multiple_of(4), 0);
        w.output_table(spec, 1, Some(data), 1, |_, _| {})
    }

    // Keep the real journal, digest and quorum but use small public outputs
    // for the guest and signature circuits so this receipt runs without SOLCAP.
    fn fixture(slot: u64) -> Result<(Witness, CaptureExpectation, WireLink)> {
        let target = certificate_target(slot)?;
        let name = format!("solana/{slot}/certificate/{target}");
        let mut w = Witness::new(&name, blake3::hash(REGISTRY).as_bytes());
        quorum(&mut w, &[true; 644], &registry())?;
        let initial = [0x1234; 1024];
        let mut j = journal::Journal::new(&w, initial);
        let mut blocks = vec![];
        let key = [0x31; 32];
        let neg = xof(&key, &mut blocks);
        j.record(&blocks, 0..32, 32..32, &key, &neg, &[0; 1024])?;
        j.emit(&mut w, blocks)?;
        let exit = output(&mut w, "sbpf_exit", vec![0; 8]);
        let head = output(&mut w, "sbpf_bank_hash", vec![9; 104]);
        let mut vote = vec![1; 187];
        vote[1..9].copy_from_slice(&target.to_le_bytes());
        let cert = output(&mut w, "votor_certificate", vote);
        let mut header = slot.to_le_bytes().to_vec();
        header.extend([9; 32]);
        header.extend([if slot == target { 1 } else { 2 }; 32]);
        header.extend(target.to_le_bytes());
        let block = output(&mut w, "solana_block", header);
        let bank = Copy(Port(head, 0, 578), Port(block, 0, 66), 256);
        let links = &mut w.srel.hotwire.as_mut().unwrap().bindings;
        let signed = Port(cert, 0, 10);
        links.extend([
            bank,
            Copy(signed, Port(block, 0, 578), 64),
            Pin(Port(exit, 0, 2), 1, 0),
            Pin(Port(0, 0, 2), 1, 1),
        ]);
        if target == slot {
            links.extend([
                Copy(signed, Port(block, 0, 2), 64),
                Copy(Port(cert, 0, 74), Port(block, 0, 322), 256),
            ]);
        } else {
            links.push(Pin(signed, 64, target));
        }
        let expected = CaptureExpectation {
            slot,
            pre_lattice_digest: pre_lattice_digest(&initial),
            vk_digest: w.srel.vk_digest(),
        };
        Ok((w, expected, bank))
    }

    fn offset(w: &Witness, name: &str) -> usize {
        w.srel
            .tables
            .iter()
            .zip(&w.streams)
            .take_while(|(t, _)| t.name != name)
            .map(|(t, s)| t.public_ties as usize * s.total_rows() as usize)
            .sum()
    }

    // Repeat the actual public bits (including the unaligned 644-bit row)
    // and update its count so the framing is otherwise valid.
    fn duplicate(w: &Witness, name: &str) -> Vec<u8> {
        let id = w.srel.tables.iter().position(|t| t.name == name).unwrap();
        let width = w.srel.tables[id].public_ties as usize;
        let at = offset(w, name);
        let mut bad = vec![0; (w.public_bits + width).div_ceil(8)];
        for (i, j) in (0..at + width).chain(at..w.public_bits).enumerate() {
            bad[i / 8] |= ((w.statement[j / 8] >> (j % 8)) & 1) << (i % 8);
        }
        bad.extend_from_slice(&w.statement[w.public_bits.div_ceil(8)..]);
        let count = bad.len() - 8 * (w.srel.tables.len() - id);
        bad[count..count + 8].copy_from_slice(&2u64.to_le_bytes());
        bad
    }

    // Run the same policy checks on the unmodified capture layout too.
    pub(in crate::solana_slot) fn check_mainnet(
        w: &Witness,
        expected: CaptureExpectation,
    ) -> Result<()> {
        capture_verifier(w.srel.clone(), &w.statement, expected)?;
        let check =
            |key, stmt: &[u8]| check_capture(key, stmt, expected.slot, expected.pre_lattice_digest);
        let mut bad = w.statement.clone();
        let bit = offset(w, "bank_pre_lattice");
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(check(&w.srel, &bad).is_err());
        for name in ["sbpf_exit", "votor_quorum"] {
            assert!(check(&w.srel, &duplicate(w, name)).is_err());
        }
        let mut key = w.srel.clone();
        let id = |name: &str| w.srel.tables.iter().position(|t| t.name == name).unwrap() as u16;
        let bank = Copy(
            Port(id("sbpf_bank_hash"), 0, 578),
            Port(id("solana_block"), 0, 66),
            256,
        );
        let links = &mut key.hotwire.as_mut().unwrap().bindings;
        let pos = links.iter().position(|link| *link == bank).unwrap();
        links.swap_remove(pos);
        assert!(check(&key, &w.statement).is_err());
        assert!(capture_verifier(key, &w.statement, expected).is_err());
        Ok(())
    }

    #[test]
    fn capture_receipt_checks_key_lattice_header_and_row_counts() -> Result<()> {
        let (w, expected, bank) = fixture(482658242)?;
        let vk = capture_verifier(w.srel.clone(), &w.statement, expected)?;
        let proof = spliff_prover::try_prove_relation(
            &spliff_cpu::composite::CompositeEngine::new(2),
            &w.srel,
            &w.statement,
            &w.streams(),
            spliff_core::PrivacyMode::ZkConstantTime,
        )
        .map_err(|e| format!("capture receipt {e:?}"))?;
        assert!(vk.verify(&w.statement, &proof));
        for bad in [
            CaptureExpectation {
                pre_lattice_digest: [0; 32],
                ..expected
            },
            CaptureExpectation {
                slot: 482653434,
                ..expected
            },
            CaptureExpectation {
                vk_digest: [0; 32],
                ..expected
            },
        ] {
            assert!(capture_verifier(w.srel.clone(), &w.statement, bad).is_err());
        }
        for change in [None, Some(Copy(Port(0, 0, 2), Port(1, 0, 2), 256))] {
            let mut s = w.srel.clone();
            let links = &mut s.hotwire.as_mut().unwrap().bindings;
            links.retain(|&link| link != bank);
            links.extend(change);
            assert!(capture_verifier(s.clone(), &w.statement, expected).is_err());
            // Check the structural rule independently of key pinning.
            assert!(
                check_capture(&s, &w.statement, expected.slot, expected.pre_lattice_digest)
                    .is_err()
            );
        }
        for name in ["sbpf_exit", "votor_quorum"] {
            let bad = duplicate(&w, name);
            assert!(capture_verifier(w.srel.clone(), &bad, expected)
                .err()
                .unwrap()
                .to_string()
                .contains("row counts"));
            assert!(!vk.verify(&bad, &proof));
        }
        for bit in [
            offset(&w, "bank_pre_lattice"),
            offset(&w, "sbpf_bank_hash") + 576,
            offset(&w, "votor_certificate") + 72,
            offset(&w, "solana_block"),
            offset(&w, "solana_block") + 576,
            w.public_bits.div_ceil(8) * 8 + 8,
        ] {
            let mut bad = w.statement.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert!(capture_verifier(w.srel.clone(), &bad, expected).is_err());
            assert!(!vk.verify(&bad, &proof));
        }
        Ok(())
    }

    #[test]
    fn in_footer_vote_is_for_a_different_block() -> Result<()> {
        let (w, expected, _) = fixture(482653434)?;
        assert_eq!(certificate_target(expected.slot)?, 482653432);
        capture_verifier(w.srel.clone(), &w.statement, expected)?;
        let mut bad = w.statement.clone();
        for bit in [
            offset(&w, "solana_block") + 576,
            offset(&w, "votor_certificate") + 8,
        ] {
            bad[bit / 8] ^= 2 << (bit % 8);
        }
        assert!(capture_verifier(w.srel, &bad, expected).is_err());
        Ok(())
    }
}

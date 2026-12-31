//! Benchmarks sized in completed operations instead of instruction prefixes.
use super::*;
use spliff_core::srel::{Port, WireLink};

/// Iterate SHA-256 on a public 32-byte seed. The statement starts with
/// the seed, final digest and little-endian u32 iteration count.
pub fn sha2_chain(seed: [u8; 32], iters: usize) -> Result<Witness> {
    chain("sha2_chain", seed, iters)
}

/// Like [`sha2_chain`], using Keccak-256 with the original Keccak padding.
pub fn sha3_chain(seed: [u8; 32], iters: usize) -> Result<Witness> {
    chain("sha3_chain", seed, iters)
}

fn input(seed: &[u8; 32], iters: u32) -> [u32; 9] {
    let mut words = [0; 9];
    for (word, bytes) in words.iter_mut().zip(seed.as_chunks::<4>().0) {
        *word = u32::from_le_bytes(*bytes);
    }
    words[8] = iters;
    words
}

fn digest(state: &Machine) -> Result<[u8; 32]> {
    let mut bytes = [0; 32];
    for (i, chunk) in bytes.chunks_exact_mut(8).enumerate() {
        let word = state
            .ram
            .get(&(OUTPUT + 8 * i as u64))
            .ok_or("missing digest")?;
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(bytes)
}

// Specialize the compiled loop to one full hash per invocation. This keeps
// the instruction schedule and the SSA graph independent of the chain length.
pub(super) fn chain(guest: &str, seed: [u8; 32], iters: usize) -> Result<Witness> {
    if !(1..=32768).contains(&iters) {
        return Err("hash iterations must be in 1..=32768".into());
    }
    let code = image(guest)?;
    let mut step = table("hash", 512);
    let inputs = (0..8)
        .map(|i| std::array::from_fn(|j| 2 + 32 * i + j as u32))
        .chain([std::array::from_fn(|j| u32::from(j == 0))]);
    let (roots, pcs) = static_image::compile(code, &mut step, inputs, 8, |_, _, _| {
        Err("unexpected dynamic address in hash guest".into())
    })?;
    gates::equal(&mut step, &roots, &(258..514).collect::<Vec<_>>());
    if !step.check_schedule() || spliff_core::b4::layout(step.num_wires as usize).is_none() {
        return Err(format!("unsupported hash schedule ({} wires)", step.num_wires).into());
    }

    let rom = decode_image(code)?;
    let mut state = Machine::default();
    let mut values = Vec::with_capacity(iters + 1);
    values.push(seed);
    for i in 0..iters {
        interpret(
            &mut state,
            code,
            &rom,
            &input(&values[i], 1),
            Schedule::Compiled(&pcs),
        )?;
        if state.regs[10] != 0 {
            return Err("hash guest failed".into());
        }
        values.push(digest(&state)?);
    }

    let mut w = Witness::new(
        &format!("rv64im/{guest}/{iters}/{}", blake3::hash(code)),
        &[],
    );
    stream::install(&mut w, step, iters, |i, out| {
        out.bytes(&values[i]);
        out.bytes(&values[i + 1]);
    });
    // The links fix both endpoints and every adjacent pair of physical rows.
    let mut bindings = vec![
        WireLink::Copy(Port(1, 0, 2), Port(0, 0, 2), 256),
        WireLink::Copy(Port(0, iters as u32 - 1, 258), Port(1, 0, 258), 256),
    ];
    copy_rows(
        &mut bindings,
        Port(0, 0, 258),
        Port(0, 1, 2),
        256,
        iters - 1,
        1,
    );
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        bindings,
        virtual_reads: vec![],
    });
    let mut public = [seed, values[iters]].concat();
    public.extend_from_slice(&(iters as u32).to_le_bytes());
    let mut exit = public_table("chain", 544, 0);
    gates::equal(
        &mut exit,
        &gates::bits(514)[..32],
        &gates::constant(iters as u64)[..32],
    );
    let empty = Packed::new(1, &exit, |_: &mut Planes| {});
    w.with_outputs(exit, empty, Some(public), 1);
    Ok(w)
}

/// Insert `ops` distinct keys, look them up, delete the smallest quarter
/// and sum a key range. The guest returns the checksum in a0 and output RAM.
pub fn btreemap(ops: usize) -> Result<Witness> {
    if !(1..=16384).contains(&ops) {
        return Err("B-tree insertions must be in 1..=16384".into());
    }
    // The last ROM word is the public operation count. It is covered by
    // the image digest and its load is checked by the general compiler.
    let mut code = image("btreemap")?.to_vec();
    let count = code.last_chunk_mut::<4>().ok_or("missing B-tree count")?;
    if *count != 16u32.to_le_bytes() {
        return Err("unexpected B-tree image layout".into());
    }
    *count = (ops as u32).to_le_bytes();
    let rom = decode_image(&code)?;
    let mut state = Machine::default();
    let trace = interpret(&mut state, &code, &rom, &[], Schedule::UntilEcall)?;
    if state.ram.get(&(OUTPUT + 8)) != Some(&(ops as u64)) {
        return Err("B-tree count mismatch".into());
    }
    witness("btreemap", &code, state, trace, rom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use sha3::Keccak256;
    use std::collections::BTreeMap;

    fn receipt(guest: &str, n: usize, w: Witness, fields: &[usize]) -> Result<()> {
        let encoded = w.srel.try_encode().ok_or("invalid .srel")?;
        let relation = SrelBundle::decode(&encoded).ok_or("failed to decode .srel")?;
        let mut proof = spliff_prover::try_prove_relation(
            &spliff_cpu::CpuEngine::new(),
            &relation,
            &w.statement,
            &w.streams(),
            spliff_core::PrivacyMode::default(),
        )
        .unwrap();
        assert!(proof.starts_with(spliff_core::PROOF_MAGIC));
        let vk = verifier(guest, n, &w.statement, &proof)?;
        assert_eq!(vk.vk_digest, relation.vk_digest());
        assert!(vk.verify(&w.statement, &proof));
        for &offset in fields {
            let mut changed = w.statement.clone();
            changed[offset] ^= 1;
            assert!(!vk.verify(&changed, &proof));
        }
        let mid = proof.len() / 2;
        proof[mid] ^= 1;
        assert!(!vk.verify(&w.statement, &proof));
        Ok(())
    }

    fn check_chain(guest: &str, n: usize, hash: impl Fn([u8; 32]) -> [u8; 32]) -> Result<()> {
        let seed = std::array::from_fn(|i| (7 + 17 * i) as u8);
        let expected = (0..n).fold(seed, |h, _| hash(h));
        // Check the C loop in one invocation as well as linked single steps.
        let code = image(guest)?;
        let mut state = Machine::default();
        interpret(
            &mut state,
            code,
            &decode_image(code)?,
            &input(&seed, n as u32),
            Schedule::UntilEcall,
        )?;
        assert_eq!(digest(&state)?, expected);
        let w = chain(guest, seed, n)?;
        assert_eq!(w.statement[..32], seed);
        assert_eq!(w.statement[32..64], expected);
        assert_eq!(w.statement[64..68], (n as u32).to_le_bytes());
        receipt(guest, n, w, &[0, 32, 64])
    }

    #[test]
    fn sha2_chain_receipt() -> Result<()> {
        check_chain("sha2_chain", 3, |x| Sha256::digest(x).into())
    }

    #[test]
    fn sha3_chain_receipt() -> Result<()> {
        check_chain("sha3_chain", 2, |x| Keccak256::digest(x).into())
    }

    #[test]
    fn btreemap_receipt() -> Result<()> {
        const OPS: u32 = 16;
        let keys = (0..OPS).map(|i| (40503 * i + 137) & 65535);
        let mut map = BTreeMap::new();
        for (key, i) in keys.clone().zip(1..=OPS) {
            map.insert(key, i.wrapping_mul(2654435761));
        }
        let mut checksum = keys
            .rev()
            .fold(0u64, |acc, k| acc.rotate_left(5) ^ u64::from(map[&k]));
        let pair = |k: u32, v: u32| (u64::from(k) << 32) | u64::from(v);
        for _ in 0..OPS.div_ceil(4) {
            let (key, value) = map.pop_first().unwrap();
            checksum = checksum.wrapping_add(pair(key, value));
        }
        checksum ^= map
            .range(0x2000..0xc000)
            .fold(0u64, |acc, (&k, &v)| acc.wrapping_add(pair(k, v)));
        let w = execute("btreemap", OPS as usize)?;
        assert_eq!(w.statement[120..128], checksum.to_le_bytes());
        assert_eq!(w.statement[296..304], checksum.to_le_bytes());
        assert_eq!(w.statement[304..312], u64::from(OPS).to_le_bytes());
        receipt("btreemap", OPS as usize, w, &[120, 296, 304])
    }

    #[test]
    fn invalid_sizes() {
        for guest in ["sha2_chain", "sha3_chain", "btreemap"] {
            assert!(execute(guest, 0).is_err());
            assert!(execute(guest, 32769).is_err());
        }
        assert!(btreemap(16385).is_err());
    }
}

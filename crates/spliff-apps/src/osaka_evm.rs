//! Pure Rust ethcap-1 replay and Osaka table streams. REVM checks the full
//! execution before lowering. The IR currently represents local equations
//! and memory/lookup ports, not all of REVM's consensus checks.
use super::*;
use spliff_core::{HotwireLinkSpec, ShoutRomSpec, TwistMemSpec, VirtualOperandSpec};
use std::{
    fs,
    path::Path,
    sync::{Arc, OnceLock},
};

const TEMPLATES: [&str; 19] = [
    "block_anchor",
    "opcode_lut",
    "keccak_round8",
    "keccak_sponge",
    "bytecode_rom",
    "call_frame",
    "stack_rw",
    "rw_table",
    "mem_window_stream",
    "opcode_step",
    "alu256",
    "mul256_poly",
    "secp_mod_poly",
    "mpt_node",
    "account_leaf",
    "tx_receipt_bloom",
    "sha256_block",
    "secp256k1_recover",
    "bls_mul384_kzg",
];
#[cfg(test)]
const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../apps/evm-block");
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    pub number: u64,
    pub gas: u64,
    /// Pre-state root, current block hash and post-state root.
    pub roots: [[u8; 32]; 3],
    /// Configuration, parent block hash and current block hash.
    pub statement: [u8; 96],
}

impl Fixture {
    pub fn parent_hash(&self) -> &[u8] {
        &self.statement[32..64]
    }

    pub fn check_successor(&self, next: &Self) -> Result<()> {
        if next.parent_hash() != self.roots[1] {
            return Err(format!("block {} has a different parent than {}", next.number, self.number).into());
        }
        if next.roots[0] != self.roots[2] {
            return Err(format!("state root discontinuity at {}", next.number).into());
        }
        if self.number.checked_add(1) != Some(next.number) {
            return Err("nonconsecutive block heights".into());
        }
        Ok(())
    }
}

/// Historical pins are available offline. Other blocks require an actual recording.
pub fn fixture(number: u64) -> Result<Fixture> {
    if let Some(pin) = pinned(number)? {
        return Ok(pin);
    }
    let dir = std::env::var_os("ETHCAP_DIR").or_else(|| std::env::var_os("CAPTURES"))
        .ok_or("supply ETHCAP_DIR or call capture with a recording path")?;
    Ok(replay::run(number, Path::new(&dir))?.0)
}

fn pinned(number: u64) -> Result<Option<Fixture>> {
    // The root and configuration pins travel with the verifier fixture.
    // A deployed binary has no dependency on its build directory.
    let (text, bytes) = match number {
        26651203 => (
            include_str!("../../../apps/evm-block/inputs/26651203"),
            include_bytes!("../../../apps/evm-block/proofs/26651203.pub"),
        ),
        26652316 => (
            include_str!("../../../apps/evm-block/inputs/26652316"),
            include_bytes!("../../../apps/evm-block/proofs/26652316.pub"),
        ),
        _ => return Ok(None),
    };
    templates()?;
    let mut fields = text.split_whitespace();
    let mut roots = [[0; 32]; 3];
    for root in &mut roots {
        let hex = fields
            .next()
            .and_then(|s| s.strip_prefix("0x"))
            .filter(|s| s.len() == 64 && s.is_ascii())
            .ok_or("invalid block root")?;
        for (i, b) in root.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
        }
    }
    let gas = fields.next().ok_or("missing gas")?.parse()?;
    let mut statement = [0; 96];
    if fields.next().is_some()
        || bytes.len() != 96
        || bytes[..32] != *blake3::Hash::from_hex(FIXTURE_CONFIG)?.as_bytes()
        || bytes[64..] != roots[1]
    {
        return Err("block fixture mismatch".into());
    }
    statement.copy_from_slice(bytes);
    Ok(Some(Fixture {
        number,
        gas,
        roots,
        statement,
    }))
}

// These captures carry the original configuration ID in their public
// statement. Pin it together with its compiled template VK. This keeps
// previously recorded public bytes stable when loading the v0.3 relation.
const FIXTURE_CONFIG: &str = "3b0e4809384653b3eeda1cfa8f7d4bc42a2c92a3936bceecaf8a1002138ff65d";
const TEMPLATE_VK: &str = "4465c76493c675c6af825074befeb558cc609dbc5c08451adcdf9bd3ffede80b";

fn templates() -> Result<&'static SrelBundle> {
    static BUNDLE: OnceLock<std::result::Result<SrelBundle, &'static str>> = OnceLock::new();
    match BUNDLE.get_or_init(|| {
        let raw = include_bytes!("../../../srel/osaka_evm.srel");
        if blake3::hash(raw).to_hex().as_str() != TEMPLATE_VK {
            return Err("Osaka template VK differs from the recorded configuration");
        }
        let s = SrelBundle::decode(raw).ok_or("invalid Osaka SREL")?;
        if s.name != "osaka_evm" || !s.tables.iter().map(|t| t.name.as_str()).eq(TEMPLATES) {
            return Err("wrong Osaka templates");
        }
        Ok(s)
    }) {
        Ok(s) => Ok(s),
        Err(msg) => Err((*msg).into()),
    }
}

// The replay specializes a subset of the Lean templates, adds the dynamic
// tables below and assigns the block-specific Hotwire clocks in link().
fn local(name: &str) -> Result<TableSpec> {
    templates()?
        .tables
        .iter()
        .find(|t| t.name == name)
        .cloned()
        .ok_or_else(|| format!("missing Osaka table {name}").into())
}

fn lut() -> Result<Vec<Vec<i64>>> {
    let rom = templates()?
        .shout_roms
        .iter()
        .find(|r| r.name == "opcode_lut")
        .ok_or("missing Osaka opcode lookup")?;
    if rom.log_entries != 8
        || rom.value_cols.len() != 10
        || !rom.value_cols.iter().all(|c| c.len() == 256)
    {
        return Err("wrong opcode lookup shape".into());
    }
    Ok(rom.value_cols.clone())
}

mod replay;
mod trie;
use alloy_primitives::U512;
use replay::Trace;
use revm::primitives::{keccak256, Address, B256, U256};
use serde_json::Value;
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "expected a string".into())
}

pub const TABLES: [&str; 17] = [
    "block_anchor",
    "opcode_step",
    "alu256",
    "mul256_poly",
    "byte_pair",
    "stack",
    "mem_window_stream",
    "storage",
    "transient_storage",
    "call_frame",
    "tx_receipt_bloom",
    "sha256_block",
    "secp256k1_recover",
    "bls_mul384_kzg",
    "keccak_round8",
    "keccak_sponge",
    "operand_window",
];

fn anchor(w: &mut Witness, f: &Fixture, tr: &Trace) -> Result<()> {
    let t = local("block_anchor")?;
    let gas = tr.gas_limit;
    let wd = tr.withdrawals_root;
    let used = f.gas;
    let txs = tr.receipts.len();
    let [p, b] = [255, 256].map(|i| tr.messages[i].clone());
    if p.len() > 688 || b.len() > 688 || t.num_hints != 12556 {
        return Err("Osaka anchor layout".into());
    }
    w.output_table(t, 1, Some(f.statement.to_vec()), 1, move |_, r| {
        r.put(0, 64);
        for _ in 1..12 {
            r.put(0, 64);
        }
        for (id, h) in [(256, &p), (257, &b)] {
            r.put(id, 32);
            r.put(h.len() as u64, 16);
        }
        r.put(txs as u64, 16);
        r.put(used, 32);
        r.put(gas.into(), 32);
        r.bytes(wd.as_slice());
        for h in [&p, &b] {
            r.bytes(h);
            r.bytes(&[0; 688][h.len()..]);
        }
        r.put(7, 3);
        r.put(0, 1);
        for _ in 0..5 {
            r.put(0, 64);
        }
        r.put(0, 24);
    });
    Ok(())
}

fn execution(w: &mut Witness, tr: &mut Trace, time: u8) -> Result<()> {
    let base = 2 + 2 * time as u32;
    let mut t = table("opcode_step", 16 + 32 + 32 + 11 + 11 + 96);
    let addr_chunks = pointer(&mut t, 2, 8);
    let g = 2 + 16 + 32 + 32 + 22;
    word_add(&mut t, g, 1, false);
    let steps = std::mem::take(&mut tr.steps);
    let id = w.packed(t, steps.len(), move |out| {
        out.pointer(8, |i| steps[i].op.into());
        out.words(2, |i, j| if j == 0 { steps[i].frame } else { steps[i].pc });
        out.bits(22, |i| {
            u64::from(steps[i].sp) | (u64::from(steps[i].next_sp) << 11)
        });
        out.words(3, |i, j| {
            let s = &steps[i];
            [s.remaining, s.gas - s.remaining, s.gas][j]
        });
    });
    w.srel.shout_roms.push(ShoutRomSpec {
        name: "opcode_lut".into(),
        log_entries: 8,
        value_cols: lut()?,
        reader_table: id,
        addr_chunks,
        virtual_out_id: 0,
    });

    let mut t = table("alu256", base - 2 + 768 + 8);
    pointer(&mut t, 2, time);
    word_add(&mut t, base, 8, true);
    let alu = std::mem::take(&mut tr.alu);
    tr.operands.extend(alu.iter().map(|row| row.1));
    for &(_, x, _) in &tr.mul {
        tr.operands.extend(std::iter::repeat_n(x, 16));
    }
    w.packed(t, alu.len(), move |out| {
        out.pointer(time, |i| alu[i].0.into());
        out.words(24, |i, j| {
            let (_, a, b, z, sub) = &alu[i];
            let args = if *sub { [z, b, a] } else { [a, b, z] };
            (args[j / 8].as_limbs()[j / 2 % 4] >> (32 * (j % 2))) as u32
        });
        out.bits(8, |i| {
            let (_, a, b, z, sub) = &alu[i];
            let (x, sum) = if *sub { (z, a) } else { (a, z) };
            let mut carries = 0;
            for j in 0..4 {
                let (x, y, s) = (x.as_limbs()[j], b.as_limbs()[j], sum.as_limbs()[j]);
                let c = (x & y) | ((x ^ y) & !s);
                carries |= ((c >> 31 & 1) | (c >> 63) << 1) << (2 * j);
            }
            carries
        });
    });
    multiply(w, std::mem::take(&mut tr.mul), time);
    let mut t = table("byte_pair", base - 2 + 32);
    pointer(&mut t, 2, time);
    let addr = pointer(&mut t, base, 16);
    let pairs = std::mem::take(&mut tr.pairs);
    let id = w.packed(t, pairs.len() * 32, move |out| {
        out.pointer(time, |i| pairs[i / 32].0.into());
        out.pointer(16, |i| {
            let (_, x, y) = &pairs[i / 32];
            u64::from(x.byte(i % 32)) | (u64::from(y.byte(i % 32)) << 8)
        });
    });
    w.srel.shout_roms.push(rv64im::byte_lut(id, addr));
    for (j, access) in std::mem::take(&mut tr.access).into_iter().enumerate() {
        let name = TABLES[5 + j];
        let mut t = table(name, 64 + 8 * 33);
        let addr_chunks = pointer(&mut t, 2, 32);
        let id = w.packed(t, access.len(), move |out| {
            out.pointer(32, |i| access[i].addr.into());
            for k in 0..8 {
                out.bits(33, |i| {
                    let a = &access[i];
                    u64::from(a.diff[k]) | (u64::from(a.signs >> k & 1) << 32)
                });
            }
        });
        // One shared block pointer, eight exact signed 33-bit increments.
        for k in 0..8 {
            w.srel.twist_memories.push(TwistMemSpec {
                name: format!("{name}_{k}"),
                log_cells: 32,
                block_words: 8,
                accessor_table: id,
                addr_chunks: addr_chunks.clone(),
                delta_wires: signed_delta(66 + k * 33, 33),
            });
        }
    }
    Ok(())
}

// Adjacent 32-bit limbs share one carry bit. For exact addition the
// last equation has no overflow term, so wraparound cannot satisfy it.
fn word_add(t: &mut TableSpec, base: u32, limbs: u32, wrapping: bool) {
    let width = 32 * limbs;
    let carry = base + 3 * width;
    for j in 0..limbs {
        let mut terms = Vec::new();
        for i in 0..32 {
            let x = base + 32 * j + i;
            terms.extend([
                (x, 1, i as u8),
                (x + width, 1, i as u8),
                (x + 2 * width, -1, i as u8),
            ]);
        }
        if j != 0 {
            terms.push((carry + j - 1, 1, 0));
        }
        if wrapping || j + 1 < limbs {
            terms.push((carry + j, -1, 32));
        }
        t.constraints.push(SparseRow::weighted(terms));
    }
}

// Sixteen base-2^16 digits. For each digit enforce the exact polynomial
// coefficients of a*b_digit + accumulator = low + 2^16 * next.
fn multiply(w: &mut Witness, rows: Vec<(u32, U256, U256)>, time: u8) {
    let a = 2 + 2 * time as u32;
    let b = a + 256;
    let prev = b + 16;
    let out = prev + 256;
    let carries = out + 272;
    // Seventeen addends (accumulator and 16 shifted partial
    // products) carry at most 16. A radix-2^30 boundary leaves room
    // for five carry bits under the SREL shift limit of 34.
    const LIMB: u32 = 30;
    const BOUNDARIES: u32 = 271 / LIMB;
    let mut t = table("mul256_poly", carries - 2 + BOUNDARIES * 5);
    pointer(&mut t, 2, time);
    for limb in 0..=BOUNDARIES {
        let mut eq = vec![];
        for k in limb * LIMB..272.min((limb + 1) * LIMB) {
            let weight = (k % LIMB) as u8;
            eq.push((out + k, -1, weight));
            if k < 256 {
                eq.push((prev + k, 1, weight));
            }
            for j in k.saturating_sub(255)..16.min(k + 1) {
                let dst = t.num_wires;
                t.num_wires += 1;
                let (x, y) = (a + k - j, b + j);
                t.forward_schedule.push(BitSliceOp::And { dst, a: x, b: y });
                t.constraints.push(SparseRow::product(vec![(dst, 1)], x, y));
                eq.push((dst, 1, weight));
            }
        }
        for j in 0..5 {
            if limb != 0 {
                eq.push((carries + 5 * (limb - 1) + j, 1, j as u8));
            }
            if limb < BOUNDARIES {
                eq.push((carries + 5 * limb + j, -1, (LIMB + j) as u8));
            }
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    w.table(t, rows.len() * 16, move |i, r| {
        let (cycle, x, y) = rows[i / 16];
        let shift = i % 16 * 16;
        let digit = (y >> shift).as_limbs()[0] as u16;
        let lo = y & ((U256::ONE << shift) - U256::ONE);
        let before = (U512::from(x) * U512::from(lo)) >> shift;
        let after = before + U512::from(x) * U512::from(digit);
        r.pointer(cycle.into(), time);
        r.bytes(&x.to_le_bytes::<32>());
        r.put(digit.into(), 16);
        r.bytes(&before.to_le_bytes::<64>()[..32]);
        r.bytes(&after.to_le_bytes::<64>()[..34]);
        let mask = (1u64 << LIMB) - 1;
        let mut c = 0u64;
        for limb in 0..BOUNDARIES {
            let bit = (limb * LIMB) as usize;
            c += (before >> bit).as_limbs()[0] & mask;
            let window = if bit == 0 {
                x.as_limbs()[0] << 15
            } else {
                (x >> (bit - 15)).as_limbs()[0]
            };
            for j in 0..16 {
                c += u64::from(digit >> j & 1) * ((window >> (15 - j)) & mask);
            }
            c >>= LIMB;
            r.put(c, 5);
        }
    });
}

// Trie decoding and account updates are checked in replay::run. Only
// the header roots cross that boundary, not a second dump of every leaf.
fn ledger(w: &mut Witness, tr: &mut Trace) {
    let mut t = table("tx_receipt_bloom", 3 * 64 + 8 + 3 * 2048);
    byte_add(&mut t, [2, 66, 130], 194, 8, false);
    for j in 0..2048 {
        let x = 202 + j;
        let y = x + 2048;
        let z = y + 2048;
        t.constraints
            .push(SparseRow::product(vec![(x, 1), (y, 1), (z, -1)], x, y));
    }
    let receipts = std::mem::take(&mut tr.receipts);
    w.table(t, receipts.len(), move |i, r| {
        let (g, d, b, m) = &receipts[i];
        for x in [*g, *d, g + d] {
            r.put(x, 64);
        }
        byte_carries(r, &g.to_le_bytes(), &d.to_le_bytes());
        r.bytes(b);
        r.bytes(m);
        for (&a, &v) in b.iter().zip(m) {
            r.put((a | v).into(), 8);
        }
    });
}

fn precompiles(w: &mut Witness, tr: &mut Trace) -> Result<()> {
    let sha = std::mem::take(&mut tr.sha);
    tr.operands.extend(sha.iter().map(|b| {
        U256::from_le_bytes::<32>(std::array::from_fn(|i| b.cv[i / 4].to_le_bytes()[i % 4]))
    }));
    // This replay uses Hotwire for the global position. The legacy
    // active/id/multiplicity bus is absent, so use the private weighted
    // compression directly and keep the table name for link().
    hashes::compressions(w, hashes::Hash::Sha256, sha)?;
    w.srel.tables.last_mut().unwrap().name = "sha256_block".into();
    let mut sigs = vec![];
    let p = U256::MAX - U256::from(0x1000003d0u64);
    for (h, raw, addr, kind) in std::mem::take(&mut tr.signatures) {
        tr.operands.push(U256::from_be_bytes(h.0));
        let sig = alloy_primitives::Signature::try_from(raw.as_slice())?;
        let pk = sig.recover_from_prehash(&h)?.to_encoded_point(false);
        let key = &pk.as_bytes()[1..];
        let digest = keccak256(key);
        if digest[12..] != addr[..] {
            return Err("signer mismatch".into());
        }
        tr.hash(key);
        let x = sig.r();
        let rhs = x.mul_mod(x, p).mul_mod(x, p).add_mod(U256::from(7), p);
        let mut y = rhs.pow_mod((p + U256::ONE) >> 2, p);
        if y.bit(0) != sig.v() {
            y = p - y;
        }
        if y.mul_mod(y, p) != rhs {
            return Err("invalid recovery witness".into());
        }
        let sq = U512::from(y) * U512::from(y);
        let q = sq / U512::from(p);
        let v = [
            U256::from_be_bytes(h.0),
            U256::from(raw[64] + 27),
            x,
            sig.s(),
            U256::from_be_slice(&key[..32]),
            U256::from_be_slice(&key[32..]),
            y,
        ];
        sigs.push((kind, v, tr.messages.len(), digest, sq, q, q * U512::from(p)));
    }
    w.table(local("secp256k1_recover")?, sigs.len(), move |i, r| {
        let (kind, v, id, digest, sq, q, d) = sigs[i];
        r.put(1, 1);
        r.put((kind == 1) as u64, 1);
        r.put((kind != 0) as u64, 1);
        for x in v {
            r.bytes(&x.to_le_bytes::<32>());
        }
        r.put(3, 2);
        r.put(id as u64, 32);
        r.bytes(digest.as_slice());
        r.bytes(&sq.to_le_bytes::<64>());
        r.bytes(&q.to_le_bytes::<64>()[..32]);
        r.bytes(&d.to_le_bytes::<64>());
        r.put(0, 1);
        r.put(1, 24);
    });

    // REVM checks the complete pairing using Arkworks. Here the emitted
    // KZG head carries the first decompression product x*x, its quotient,
    // remainder and the signed radix-65536 carry chain.
    let kzg = std::mem::take(&mut tr.kzg);
    for x in &kzg {
        tr.operands.push(U256::from_be_slice(&x[..32]));
        revm::precompile::kzg_point_evaluation::run(x, 50000).map_err(|_| "KZG input rejected")?;
    }
    let modulus=alloy_primitives::aliases::U1024::from_str_radix("1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab",16)?;
    w.table(local("bls_mul384_kzg")?, kzg.len(), move |i, r| {
        use alloy_primitives::aliases::U1024;
        use sha2::Digest;
        let data = &kzg[i];
        let x = U1024::from_be_slice(&data[96..144]) & ((U1024::ONE << 381usize) - U1024::ONE);
        let (q, rem) = (x * x).div_rem(modulus);
        r.put(3, 2);
        for v in [x, x, q, rem] {
            r.bytes(&v.to_le_bytes::<128>()[..48]);
        }
        let digit = |v: U1024, j: usize| ((v.as_limbs()[j / 4] >> (16 * (j % 4))) & 65535) as i64;
        let mut c = 0;
        for k in 0..46usize {
            c -= digit(rem, k);
            for j in k.saturating_sub(23)..=23.min(k) {
                c += digit(x, j) * digit(x, k - j) - digit(q, j) * digit(modulus, k - j);
            }
            debug_assert_eq!(c & 65535, 0);
            c >>= 16;
            r.put((c + (1 << 21)) as u64, 22);
        }
        for bytes in [
            &data[..32],
            &data[32..64],
            &data[64..96],
            &data[96..144],
            &data[144..],
        ] {
            for b in bytes.iter().rev() {
                r.put((*b).into(), 8);
            }
        }
        r.put(i as u64 + 1, 32);
        for word in sha2::Sha256::digest(&data[96..144]).chunks_exact(4) {
            r.put(u32::from_be_bytes(word.try_into().unwrap()).into(), 32);
        }
        r.put(1, 1);
        r.put(1, 64);
        for _ in 1..12 {
            r.put(0, 64);
        }
        r.put(1, 24);
    });
    Ok(())
}

struct Absorb {
    before: [u64; 25],
    msg: [u8; 136],
    len: usize,
    id: usize,
    index: usize,
}
impl Absorb {
    fn start(&self) -> [u64; 25] {
        let mut s = self.before;
        for (lane, bytes) in s.iter_mut().zip(self.msg.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(bytes.try_into().unwrap());
        }
        if self.len < 136 {
            s[self.len / 8] ^= 1 << (8 * (self.len % 8));
            s[16] ^= 1 << 63;
        }
        s
    }
    fn end(&self) -> [u64; 25] {
        let mut s = self.start();
        keccak::f1600(&mut s);
        s
    }
}
fn sponge(w: &mut Witness, msgs: Vec<Vec<u8>>, operands: &mut Vec<U256>) -> Result<()> {
    let mut blocks = Vec::with_capacity(msgs.iter().map(|m| 1 + m.len() / 136).sum());
    for (i, data) in msgs.into_iter().enumerate() {
        let mut before = [0; 25];
        for j in 0..=data.len() / 136 {
            let part = &data[j * 136..(j * 136 + 136).min(data.len())];
            let mut msg = [0; 136];
            msg[..part.len()].copy_from_slice(part);
            let row = Absorb {
                before,
                msg,
                len: part.len(),
                id: i + 1,
                index: j,
            };
            before = row.end();
            blocks.push(row);
        }
    }
    // Interleave the sponge read and its three groups of eight rounds.
    let word = |s: &[u64; 25]| U256::from_limbs([s[0], s[1], s[2], s[3]]);
    for b in &blocks {
        operands.push(word(&b.before));
        let mut state = b.start();
        for k in 0..3 {
            operands.push(word(&state));
            if k < 2 {
                for r in 8 * k..8 * k + 8 {
                    hashes::keccak_round(&mut state, r);
                }
            }
        }
    }
    let blocks = Arc::new(blocks);
    let round = blocks.clone();
    w.table(local("keccak_round8")?, blocks.len() * 3, move |i, r| {
        let mut state = round[i / 3].start();
        for k in 0..8 * (i % 3) {
            hashes::keccak_round(&mut state, k);
        }
        r.put(1, 1);
        r.put((i % 3) as u64, 2);
        r.put((i / 3 + 1) as u64, 32);
        for v in state {
            r.put(v, 64);
        }
    });
    w.table(local("keccak_sponge")?, blocks.len(), move |i, r| {
        let b = &blocks[i];
        r.put(1, 1);
        r.put((b.id == 256 || b.id == 257) as u64, 1);
        r.put(b.id as u64, 32);
        r.put(i as u64 + 1, 32);
        r.put(b.index as u64, 24);
        r.put((b.index * 136) as u64, 32);
        r.put((b.index == 0) as u64, 1);
        r.put((b.len < 136) as u64, 1);
        r.put(b.len as u64, 8);
        for v in b.before.into_iter().chain(b.end()) {
            r.put(v, 64);
        }
        r.bytes(&b.msg);
        r.put((b.len < 136) as u64, 24);
    });
    Ok(())
}

/// Accept either the mainnet directory or its numbered ethcap-1 child.
pub fn block(number: u64, dir: &Path) -> Result<Witness> {
    Ok(capture(number, dir)?.1)
}

/// Derive the public boundary and the corresponding witness from one verified replay.
pub fn capture(number: u64, dir: &Path) -> Result<(Fixture, Witness)> {
    let (f, mut trace) = replay::run(number, dir)?;
    let mut public = f.statement.to_vec();
    public.extend(f.roots.concat());
    public.extend(f.gas.to_le_bytes());
    let mut w = Witness::new(&format!("osaka/{number}"), &public);
    let bits = trace.steps.len().max(2).next_power_of_two().ilog2() as u8;
    anchor(&mut w, &f, &trace)?;
    execution(&mut w, &mut trace, bits)?;
    ledger(&mut w, &mut trace);
    precompiles(&mut w, &mut trace)?;
    sponge(&mut w, trace.messages, &mut trace.operands)?;
    debug_assert!(w.srel.tables.iter().map(|t| t.name.as_str())
        .eq(TABLES[..TABLES.len() - 1].iter().copied()));
    omit_empty(&mut w);
    link(&mut w, trace.operands)?;
    Ok((f, w))
}

// A block can have no KZG calls (or no storage accesses). Folded
// tables require positive row counts. Remove empty streams and their
// ports before assigning Hotwire IDs, without inventing dummy operations.
fn omit_empty(w: &mut Witness) {
    for i in (0..w.streams.len()).rev() {
        if w.streams[i].total_rows() != 0 {
            continue;
        }
        let at = w.statement.len() - (w.streams.len() - i) * 8;
        w.statement.drain(at..at + 8);
        w.streams.remove(i);
        w.srel.tables.remove(i);
        let remap = |id: &mut u16| {
            if *id == i as u16 {
                return false;
            }
            *id -= u16::from(*id > i as u16);
            true
        };
        w.srel.shout_roms.retain_mut(|r| remap(&mut r.reader_table));
        w.srel.twist_memories.retain_mut(|m| remap(&mut m.accessor_table));
    }
}

#[derive(Clone, Copy)]
enum Position {
    Run(u64),
    Sponge(u64),
    Round(u64),
}
impl Position {
    fn index(self, row: u64) -> u64 {
        match self {
            Self::Run(start) => start + row,
            Self::Sponge(start) => start + 4 * row,
            Self::Round(start) => start + 4 * (row / 3) + 1 + row % 3,
        }
    }
}

struct Clocked {
    source: Box<dyn TableInputStream>,
    position: Position,
    bits: u8,
    hints: usize,
}
impl TableInputStream for Clocked {
    fn total_rows(&self) -> u64 {
        self.source.total_rows()
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        let stride = n.div_ceil(32);
        let (old, clock) = h.split_at_mut(self.hints * stride);
        self.source.fill_batch(start, n, p, old);
        let (active, extra) = clock.split_at_mut(2 * self.bits as usize * stride);
        extra.fill(0);
        Planes::new(start as usize, n, active)
            .pointer(self.bits, |i| self.position.index(i as u64));
    }
}

// Derive both endpoints from the pointer. On the unique sequence of
// active rows, the next state is the current state plus one.
fn link_clock(t: &mut TableSpec, id: u16, bits: u8, hw: &mut HotwireLinkSpec) {
    let first = t.num_wires;
    for _ in 0..2 * bits {
        t.forward_schedule.push(BitSliceOp::Hint {
            dst: t.num_wires,
            hint_idx: t.num_hints,
        });
        t.num_wires += 1;
        t.num_hints += 1;
    }
    let chunks = pointer(t, first, bits);
    let mut start = vec![];
    let mut end = vec![];
    // One reusable carry plane. The weighted equation fixes all
    // successor bits and the final overflow, including power-of-two T.
    assert!((1..=34).contains(&bits));
    let overflow = t.num_wires;
    t.num_wires += 1;
    let mut terms = vec![(1, 1, 0), (overflow, -1, bits)];
    for chunk in &chunks {
        for j in 0..chunk.log_width {
            let a = chunk.base_wire + (1 << j);
            let bit = if chunk.log_width == 1 {
                a
            } else {
                let b = chunk.base_wire + 3;
                let dst = t.num_wires;
                t.num_wires += 1;
                t.forward_schedule.push(BitSliceOp::Xor { dst, a, b });
                linear(t, [(dst, 1), (a, -1), (b, -1)]);
                dst
            };
            let shift = start.len() as u8;
            let carry = if shift == 0 { 1 } else { overflow };
            let next = t.num_wires;
            t.num_wires += 1;
            t.forward_schedule.push(BitSliceOp::SkipAdd {
                dst_lo: next,
                dst_hi: overflow,
                inputs: [bit, bit, carry, carry, 0, 0, 0],
            });
            terms.extend([(bit, 1, shift), (next, -1, shift)]);
            start.push(bit);
            end.push(next);
        }
    }
    t.constraints.push(SparseRow::weighted(terms));
    hw.regions.push((id, chunks, start, end));
}

fn link(w: &mut Witness, operands: Vec<U256>) -> Result<()> {
    let mut hw = HotwireLinkSpec {
        regions: vec![],
        bindings: Default::default(),
        virtual_reads: vec![],
    };
    let bits = operands.len().next_power_of_two().ilog2() as u8;
    let mut offset = 0;
    let mut sponge_rows = 0;
    let first_space = w.srel.twist_memories.len() as u16;
    for (idx, stream) in std::mem::take(&mut w.streams).into_iter().enumerate() {
        let t = &mut w.srel.tables[idx];
        let position = match t.name.as_str() {
            "block_anchor" | "opcode_step" | "alu256" | "mul256_poly" | "sha256_block"
            | "secp256k1_recover" | "bls_mul384_kzg" => {
                let p = Position::Run(offset);
                offset += stream.total_rows();
                p
            }
            "keccak_round8" => {
                sponge_rows = stream.total_rows();
                Position::Round(offset)
            }
            "keccak_sponge" => {
                if sponge_rows != 3 * stream.total_rows() {
                    return Err("incomplete permutation".into());
                }
                let p = Position::Sponge(offset);
                offset += 4 * stream.total_rows();
                p
            }
            _ => {
                w.streams.push(stream);
                continue;
            }
        };
        if idx != 0 {
            for word_offset in 0..8 {
                hw.virtual_reads.push(VirtualOperandSpec {
                    source_table: idx as u16,
                    target_space: first_space + word_offset,
                    word_offset,
                });
            }
        }
        let hints = t.num_hints as usize;
        link_clock(t, idx as u16, bits, &mut hw);
        w.streams.push(Box::new(Clocked {
            source: stream,
            position,
            bits,
            hints,
        }));
    }
    if offset != operands.len() as u64 {
        return Err("operand schedule and cycle count differ".into());
    }
    // One vector register. Row c reads its old value, then writes the
    // next operand. The anchor loads the first word, the last read clears it.
    use spliff_core::srel::{Port, WireLink};
    let mut window = table("operand_window", 8 * (33 + 32 + 32));
    const OLD: u32 = 2 + 264;
    const NEXT: u32 = OLD + 256;
    for k in 0..8 {
        let mut eq = vec![(2 + 33 * k + 32, -1, 32)];
        for j in 0..32 {
            eq.extend([
                (OLD + 32 * k + j, 1, j as u8),
                (2 + 33 * k + j, 1, j as u8),
                (NEXT + 32 * k + j, -1, j as u8),
            ]);
        }
        window.constraints.push(SparseRow::weighted(eq));
    }
    let last = u32::try_from(operands.len() - 1)?;
    let id = w.packed(window, operands.len(), move |out| {
        let limb = |i: usize, k: usize| {
            operands.get(i).map_or(0, |x| (x.as_limbs()[k / 2] >> (32 * (k % 2))) as u32)
        };
        for k in 0..8 {
            out.bits(33, |i| {
                u64::from(limb(i + 1, k)).wrapping_sub(u64::from(limb(i, k))) & 0x1_ffff_ffff
            });
        }
        out.words(8, limb);
        out.words(8, |i, k| limb(i + 1, k));
    });
    for k in 0..8 {
        hw.bindings
            .push(WireLink::Memory(first_space + k as u16, OLD + 32 * k, 32));
        hw.bindings
            .push(WireLink::Pin(Port(id, last, NEXT + 32 * k), 32, 0));
        w.srel.twist_memories.push(TwistMemSpec {
            name: format!("operand_{k}"),
            log_cells: 0,
            block_words: 8,
            accessor_table: id,
            addr_chunks: vec![],
            delta_wires: signed_delta(2 + 33 * k, 33),
        });
    }
    w.srel.hotwire = Some(hw);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weighted_integer_rows() -> Result<()> {
        let mut w = Witness::new("mul", &[]);
        let mut tr = Trace::default();
        for (i, (x, y)) in [
            (U256::MAX, U256::MAX),
            (U256::ONE, U256::MAX),
            (U256::ZERO, U256::ONE),
            (
                U256::from_limbs([1, 0xaaaa5555, 0, u64::MAX]),
                U256::from(65535),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            tr.alu.push((i as u32, x, y, x.wrapping_add(y), false));
            tr.alu.push((i as u32, x, y, x.wrapping_sub(y), true));
            tr.mul.push((i as u32, x, y));
        }
        execution(&mut w, &mut tr, 2)?;
        for id in [1, 2] {
            let t = &w.srel.tables[id];
            for i in 0..w.streams[id].total_rows() {
                crate::tests::check_row(&w, id, i);
            }
            let mut h = vec![0; t.num_hints as usize];
            w.streams[id].fill_batch(0, 1, &mut [], &mut h);
            let mut hints: Vec<_> = h.iter().map(|&x| x != 0).collect();
            let n = hints.len();
            for i in n - if id == 1 { 8 } else { 45 }..n {
                hints[i] ^= true;
                assert!(!t.check_forward_satisfies_matrix(&[], &hints));
                hints[i] ^= true;
            }
        }
        Ok(())
    }

    #[test]
    fn cycle_coverage() -> Result<()> {
        let mut w = Witness::new("clock-test", &[]);
        for (name, rows) in [
            ("block_anchor", 1),
            ("opcode_step", 2),
            ("keccak_round8", 6),
            ("keccak_sponge", 2),
        ] {
            let mut spec = table(name, 1);
            linear(&mut spec, [(2, 1)]);
            w.table(spec, rows, |_, r| r.put(0, 1));
        }
        link(&mut w, (0..11).map(U256::from).collect())?;
        let mut seen = vec![];
        for (id, _, start, end) in &w.srel.hotwire.as_ref().unwrap().regions {
            let s = w.streams()[*id as usize];
            let t = &w.srel.tables[*id as usize];
            for i in 0..s.total_rows() {
                let mut h = vec![0; t.num_hints as usize];
                s.fill_batch(i, 1, &mut [], &mut h);
                let bits = t
                    .checked_row(&[], &h.iter().map(|&x| x != 0).collect::<Vec<_>>())
                    .unwrap();
                let decode = |wires: &[u32]| {
                    wires
                        .iter()
                        .rev()
                        .fold(0u32, |v, &x| 2 * v + u32::from(bits[x as usize]))
                };
                assert_eq!(decode(start) + 1, decode(end));
                seen.push(decode(start));
            }
        }
        let id = w.streams.len() - 1;
        for i in 0..11 {
            let mut row = crate::tests::check_row(&w, id, i);
            for wire in [2, 34, 266, 522] {
                row[wire] ^= true;
                assert!(!w.srel.tables[id].check_assignment(&row));
                row[wire] ^= true;
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..11).collect::<Vec<_>>());
        let proof = spliff_prover::try_prove_relation(
            &spliff_cpu::CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            spliff_core::PrivacyMode::ZkConstantTime,
        )
        .map_err(|e| format!("operand window proof {e:?}"))?;
        assert!(spliff_verify::VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
        Ok(())
    }
    #[test]
    fn descriptors() -> Result<()> {
        assert_eq!(fixture(26651203)?.gas, 59_943_811);
        assert_eq!(fixture(26652316)?.gas, 38_590_421);
        assert_eq!(lut()?[4][1], 3);
        for name in [
            "block_anchor",
            "keccak_round8",
            "keccak_sponge",
            "sha256_block",
            "secp256k1_recover",
            "bls_mul384_kzg",
        ] {
            let t = local(name)?;
            assert!(!t.constraints.is_empty());
            assert!(
                t.check_forward_satisfies_matrix(
                    &vec![false; t.public_ties as usize],
                    &vec![false; t.num_hints as usize]
                ),
                "{name}"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "needs ethcap-1 recordings"]
    fn consecutive_mainnet() -> Result<()> {
        use spliff_verify::{folded::FoldedLayout, links::fold::Layout};
        let dir = std::env::var_os("CAPTURES").map(std::path::PathBuf::from)
            .unwrap_or_else(|| Path::new(DIR).join("../../../eth-mainnet-block-recordings/mainnet"));
        for range in [26651203..=26651203, 26652316..=26652317, 26661076..=26661076, 26664656..=26664665] {
            let mut chain: Vec<Fixture> = Vec::new();
            for number in range {
                let (f, w) = capture(number, &dir).map_err(|e| format!("block {number}: {e}"))?;
                assert_eq!(&w.statement[..96], &f.statement);
                assert_eq!(&w.statement[64..96], &f.roots[1]);
                if let Some(prev) = chain.last() {
                    prev.check_successor(&f)?;
                    assert_eq!(prev.roots[1], f.statement[32..64]);
                    assert_eq!(prev.roots[2], f.roots[0]);
                    let mut broken = f.clone();
                    broken.roots[0][0] ^= 1;
                    assert!(prev.check_successor(&broken).is_err());
                    broken = f.clone();
                    broken.statement[32] ^= 1;
                    assert!(prev.check_successor(&broken).is_err());
                }
                if number == 26664658 {
                    assert!(chain[0].check_successor(&f).is_err());
                }
                let counts = w.streams().iter().map(|s| s.total_rows() as usize).collect();
                let layout = Layout::new(&w.srel, counts, &w.statement).ok_or("invalid layout")?;
                let fl = FoldedLayout::new(&w.srel, &layout)
                    .ok_or_else(|| format!("block {number} exceeds fold limits"))?;
                eprintln!("{number} gas={} tables={} log_j={} w0={}", f.gas, w.srel.tables.len(), fl.log_j, fl.w0_total);
                chain.push(f);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs ethcap-1 recordings"]
    fn mainnet() -> Result<()> {
        for (number, steps, txs) in [(26651203, 955660, 281), (26652316, 1474139, 373)] {
            let dir = std::env::var_os("CAPTURES")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| {
                    Path::new(DIR).join("../../../eth-mainnet-block-recordings/mainnet")
                });
            let w = block(number, &dir)?;
            let rows = |name| {
                let id = w.srel.tables.iter().position(|t| t.name == name).unwrap();
                w.streams[id].total_rows()
            };
            assert_eq!(rows("opcode_step"), steps);
            assert_eq!(rows("tx_receipt_bloom"), txs);
            assert_eq!(w.srel.tables.len(), TABLES.len());
            let hw = w.srel.hotwire.as_ref().unwrap();
            let total: u64 = hw
                .regions
                .iter()
                .map(|(id, ..)| w.streams()[*id as usize].total_rows())
                .sum();
            assert!(!total.is_power_of_two());
            assert_eq!(rows("operand_window"), total);
            assert!(hw
                .virtual_reads
                .iter()
                .all(|v| hw.regions.iter().any(|r| r.0 == v.source_table)));
            assert_eq!(&w.statement[..96], fixture(number)?.statement.as_slice());
            for (id, (t, s)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
                crate::tests::check_stage1(&w, id);
                eprintln!(
                    "{number} {} {} rows {} wires",
                    t.name,
                    s.total_rows(),
                    t.num_wires
                );
                for i in [0, s.total_rows() / 2, s.total_rows() - 1] {
                    let mut h = vec![0; t.num_hints as usize];
                    let mut p = vec![0; t.public_ties.div_ceil(32) as usize];
                    s.fill_batch(i, 1, &mut p, &mut h);
                    let bits: Vec<_> = (0..t.public_ties as usize)
                        .map(|k| p[k / 32] >> (k % 32) & 1 != 0)
                        .collect();
                    assert!(
                        t.check_forward_satisfies_matrix(
                            &bits,
                            &h.iter().map(|&x| x != 0).collect::<Vec<_>>()
                        ),
                        "{} row {}",
                        t.name,
                        i
                    );
                }
            }
        }
        Ok(())
    }
}

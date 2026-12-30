//! One statically scheduled RV64IM program per block. Hotwire joins the
//! output root and both balances to the next invocation in a single fold.
//! The verification key depends only on the program and block count.
use super::*;
use spliff_core::srel::WireLink;
mod compile;

const CODE: &[u8] = include_bytes!("../../guest/state_rollup.bin");
pub(super) const INPUT: u64 = 0x280000;
const OUTPUT: u64 = 0x300000;
const CAP_BITS: u32 = 12;
const PUBLIC_BYTES: usize = 100;
pub const MAX_BLOCKS: usize = 4096;
type Digest = [u8; 32];

#[derive(Clone, Debug)]
pub struct Chain {
    pub balances: [u32; 2],
    pub sibling: Digest,
    pub transfers: Vec<[u32; 2]>,
}
fn words(data: &[u8]) -> impl Iterator<Item = u32> + '_ {
    data.chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}
fn digest<const N: usize>(data: &[u32; N]) -> Digest {
    *blake3::hash(data.map(u32::to_le_bytes).as_flattened()).as_bytes()
}
fn pair(a: Digest, b: Digest) -> Digest {
    *blake3::hash([a, b].as_flattened()).as_bytes()
}
fn leaf(id: u32, value: u32) -> Digest {
    digest(&[0x4641454c, id, value])
}
fn root([a, b]: [u32; 2], sibling: Digest) -> Digest {
    pair(pair(leaf(0, a), leaf(1, b)), sibling)
}

fn check_count(n: usize) -> Result<()> {
    if !(1..=MAX_BLOCKS).contains(&n) {
        return Err(format!("expected 1..={MAX_BLOCKS} blocks").into());
    }
    Ok(())
}

impl Chain {
    pub fn example(n: usize) -> Result<Self> {
        check_count(n)?;
        Ok(Self {
            balances: [1_000_000, 500_000],
            sibling: pair(leaf(2, 41), leaf(3, 73)),
            transfers: (0..n as u32).map(|i| [17 + i % 13, 3 + i % 5]).collect(),
        })
    }
    /// Little-endian balances, sibling digest, then one pair of payments per block.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 48 || bytes.len() % 8 != 0 {
            return Err("expected 40-byte initial state and 8 bytes per block".into());
        }
        check_count((bytes.len() - 40) / 8)?;
        let read_pair = |b: &[u8]| {
            let mut w = words(b);
            [w.next().unwrap(), w.next().unwrap()]
        };
        Ok(Self {
            balances: read_pair(bytes),
            sibling: bytes[8..40].try_into()?,
            transfers: bytes[40..].chunks_exact(8).map(read_pair).collect(),
        })
    }
}

struct Block {
    private: [u32; 12],
    public: [u8; PUBLIC_BYTES],
    next: [u32; 2],
}
fn run_block(
    pcs: &[u16],
    prev: Digest,
    sibling: Digest,
    balances: [u32; 2],
    tx: [u32; 2],
    height: u32,
) -> Result<Block> {
    let mut input = zeroize::Zeroizing::new([0u32; 21]);
    for (dst, v) in input.iter_mut().zip(
        words(&prev)
            .chain(words(&sibling))
            .chain(balances)
            .chain(tx)
            .chain([height]),
    ) {
        *dst = v;
    }
    let (machine, _, _) = interpret(CODE, pcs.len(), &input[..], Some(pcs))?;
    let pc = usize::try_from(machine.pc.checked_sub(START).ok_or("bad exit PC")?)?;
    if CODE.get(pc..).and_then(|tail| tail.get(..4)) != Some(&0x73u32.to_le_bytes())
        || machine.regs[10] != 0
    {
        return Err(format!("rollup guest rejected block {height}").into());
    }
    let mut out = zeroize::Zeroizing::new([0u8; 112]);
    for (i, chunk) in out.chunks_exact_mut(8).enumerate() {
        chunk.copy_from_slice(
            &machine
                .ram
                .get(&(OUTPUT + i as u64 * 8))
                .ok_or("guest omitted output")?
                .to_le_bytes(),
        );
    }
    Ok(Block {
        private: input[8..20].try_into()?,
        public: out[..PUBLIC_BYTES].try_into()?,
        next: [
            u32::from_le_bytes(out[100..104].try_into()?),
            u32::from_le_bytes(out[104..108].try_into()?),
        ],
    })
}

pub struct Execution {
    pub witness: Witness,
    pub retirements: usize,
}

fn relation(image: compile::Image, n: usize) -> Result<SrelBundle> {
    let compile::Image {
        mut table,
        cycles,
        rom,
        balances,
        ..
    } = image;
    if !table.check_schedule() || spliff_core::b4::layout(table.num_wires as usize).is_none() {
        return Err(format!("unsupported compiled schedule ({} wires)", table.num_wires).into());
    }
    let mut bindings = vec![WireLink::Rom(0, 0, 2 + 800 + 384, CAP_BITS as u8)];
    let mut twist_memories = vec![];
    // Initialize Twist on the first row. For subsequent rows its exact
    // before-read must equal the balance loaded by the guest. Pin all
    // heights to physical order since Twist uses accessor order.
    for i in 0..n {
        bindings.push(WireLink::Pin(
            spliff_core::srel::Port(0, i as u32, 770),
            32,
            i as u64,
        ));
    }
    let mut populated = 0;
    for c in &cycles {
        let bit = c.base_wire + 1;
        let dst = table.num_wires;
        table.num_wires += 1;
        table.forward_schedule.push(BitSliceOp::Maj3 {
            dst,
            a: populated,
            b: bit,
            c: 1,
        });
        table.constraints.push(SparseRow::product(
            vec![(populated, 1), (bit, 1), (dst, -1)],
            populated,
            bit,
        ));
        populated = dst;
    }
    for (i, [before, after]) in balances.into_iter().enumerate() {
        let old = table.num_wires;
        bindings.push(WireLink::Memory(i as u16, old, 32));
        for bit in before {
            let dst = table.num_wires;
            table.num_wires += 1;
            table.forward_schedule.push(BitSliceOp::And {
                dst,
                a: populated,
                b: bit,
            });
            table
                .constraints
                .push(SparseRow::product(vec![(dst, 1)], populated, bit));
        }
        let addr = OneHotChunkSpec {
            base_wire: 0,
            log_width: 1,
        };
        twist_memories.push(TwistMemSpec {
            name: format!("balance_{i}"),
            log_cells: 1,
            block_words: 1,
            accessor_table: 0,
            addr_chunks: vec![addr],
            delta_wires: (0..32)
                .flat_map(|j| [(after[j], 1i64 << j), (old + j as u32, -(1i64 << j))])
                .collect(),
        });
    }
    Ok(SrelBundle {
        name: format!("rv64im/state_rollup/{n}/{}", blake3::hash(CODE)),
        tables: vec![table],
        shout_roms: vec![rom],
        twist_memories,
        hotwire: Some(HotwireLinkSpec {
            regions: vec![(0, cycles, (2..258).collect(), (258..514).collect())],
            bindings,
            virtual_reads: vec![],
        }),
    })
}

pub fn execute(chain: Chain) -> Result<Execution> {
    let n = chain.transfers.len();
    check_count(n)?;
    let image = compile::image(n)?;
    let retirements = image.pcs.len() * n;
    let mut balances = chain.balances;
    let mut prev = root(balances, chain.sibling);
    let mut public = Vec::with_capacity(n * PUBLIC_BYTES);
    let mut private = zeroize::Zeroizing::new(Vec::with_capacity(n));
    for (height, tx) in chain.transfers.into_iter().enumerate() {
        let block = run_block(&image.pcs, prev, chain.sibling, balances, tx, height as u32)?;
        public.extend(block.public);
        private.push(block.private);
        balances = block.next;
        prev = block.public[32..64].try_into()?;
    }
    let mut srel = relation(image, n)?;
    let t = srel.tables.pop().unwrap();
    let caps = srel.shout_roms[0].value_cols[0].clone();
    let mut witness = Witness::new(&srel.name, &[]);
    witness.srel = srel;
    let stream = Packed::new(n, &t, move |out: &mut Planes| {
        out.words(12, |i, j| private[i][j]);
        out.bits(CAP_BITS as usize, |i| caps[i % 4] as u64);
    });
    witness.with_outputs(t, stream, Some(public), 1);
    witness.statement.truncate(n * PUBLIC_BYTES);
    Ok(Execution {
        witness,
        retirements,
    })
}

/// Derive the key without executing the private inputs. Check the public
/// framing and ordering as well as the proof's authenticated active count.
pub fn verifier(n: usize, statement: &[u8], proof: &[u8]) -> Result<spliff_verify::VerifierKey> {
    check_count(n)?;
    if statement.len() != PUBLIC_BYTES * n {
        return Err("wrong rollup statement length".into());
    }
    for (i, b) in statement.chunks_exact(PUBLIC_BYTES).enumerate() {
        if b[96..] != (i as u32).to_le_bytes()
            || i != 0
                && b[..32] != statement[(i - 1) * PUBLIC_BYTES + 32..(i - 1) * PUBLIC_BYTES + 64]
        {
            return Err("invalid block height or root junction".into());
        }
    }
    let parsed = spliff_core::SpliffProof::from_bytes(proof).ok_or("invalid rollup proof")?;
    if parsed.needs_replay() || parsed.tables.len() != 1 || parsed.tables[0].active_rows != n as u64
    {
        return Err("wrong rollup receipt shape".into());
    }
    Ok(spliff_verify::VerifierKey::from_srel(relation(
        compile::image(n)?,
        n,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compiled_transitions() -> Result<()> {
        let chain = Chain::example(3)?;
        let x = execute(chain.clone())?;
        let w = &x.witness;
        eprintln!(
            "{} instructions, {} wires/block",
            x.retirements, w.srel.tables[0].num_wires
        );
        let [mut a, mut b] = chain.balances;
        for (height, [fwd, rev]) in chain.transfers.into_iter().enumerate() {
            let mut row = crate::tests::check_row(w, 0, height as u64);
            let out = &w.statement[height * 100..][..100];
            assert_eq!(out[..32], root([a, b], chain.sibling));
            a = a - fwd + rev;
            b = b + fwd - rev;
            assert_eq!(out[32..64], root([a, b], chain.sibling));
            assert_eq!(
                out[64..96],
                digest(&[0x31535854, height as u32, 0, 1, fwd, 1, 0, rev])
            );
            assert_eq!(out[96..], (height as u32).to_le_bytes());
            let t = &w.srel.tables[0];
            for i in [
                2,
                258,
                514,
                770,
                802,
                1058,
                1122,
                1200,
                row.len() / 2,
                row.len() - 1,
            ] {
                row[i] = !row[i];
                assert!(!t.check_assignment(&row), "unbound bit {i}");
                row[i] = !row[i];
            }
        }
        Ok(())
    }
    #[test]
    fn guest_rejects_bad_merkle_path_and_transfers() -> Result<()> {
        let img = compile::image(1)?;
        let chain = Chain::example(1)?;
        let run = |ab, tx| run_block(&img.pcs, root(ab, chain.sibling), chain.sibling, ab, tx, 0);
        assert!(run([3, 1], [4, 1]).is_err());
        assert!(run([1, u32::MAX], [1, 1]).is_err());
        assert!(run([1, 0], [1, 2]).is_err());
        assert!(run([1, 0], [0, 1]).is_err());
        assert!(run([2000, 0], [1001, 1]).is_err());
        assert!(run_block(
            &img.pcs,
            root(chain.balances, chain.sibling),
            [0; 32],
            chain.balances,
            [1, 1],
            0
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn standalone_rollup_tamper() -> Result<()> {
        let chain = Chain::example(3)?;
        let w = execute(chain.clone())?.witness;
        let engine = spliff_cpu::CpuEngine::scalar();
        let prove = |statement: &[u8], stream: &dyn TableInputStream| {
            spliff_prover::try_prove_relation(
                &engine,
                &w.srel,
                statement,
                &[stream],
                spliff_core::PrivacyMode::default(),
            )
        };
        let proof = prove(&w.statement, w.streams()[0]).unwrap();
        let vk = verifier(3, &w.statement, &proof)?;
        assert!(vk.verify(&w.statement, &proof));
        assert!(verifier(2, &w.statement, &proof).is_err());
        for i in [0, 32, 64, 96, 100, 232, 299] {
            let mut public = w.statement.clone();
            public[i] ^= 1;
            assert!(!vk.verify(&public, &proof));
            if [96, 100, 299].contains(&i) {
                assert!(verifier(3, &public, &proof).is_err());
            }
        }
        for i in [0, proof.len() / 2, proof.len() - 1] {
            let mut changed = proof.clone();
            changed[i] ^= 1;
            assert!(!vk.verify(&w.statement, &changed));
        }
        // Each row is locally valid, including a full re-execution of
        // its Merkle path. The two halves use unrelated starting states.
        let mut other = chain;
        other.balances[0] += 1;
        let other = execute(other)?.witness;
        assert_eq!(other.srel.vk_digest(), vk.vk_digest);
        let mut mixed = w.statement.clone();
        mixed[100..].copy_from_slice(&other.statement[100..]);
        let mut hints = vec![0; 396];
        let mut replacement = vec![0; 396];
        w.streams()[0].fill_batch(0, 3, &mut [0; 75], &mut hints);
        other.streams()[0].fill_batch(0, 3, &mut [0; 75], &mut replacement);
        for (h, r) in hints.iter_mut().zip(replacement) {
            *h = (*h & 1) | (r & 6);
        }
        struct Rows(Vec<u32>, Vec<u32>);
        impl TableInputStream for Rows {
            fn total_rows(&self) -> u64 {
                3
            }
            fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
                let i = start as usize;
                p[..25 * n].copy_from_slice(&self.0[25 * i..25 * (i + n)]);
                for (d, x) in h.iter_mut().zip(&self.1) {
                    *d = (x >> i) & ((1 << n) - 1);
                }
            }
        }
        let refuse = |stmt: &[u8], hints: Vec<u32>| {
            let rows = Rows(words(stmt).collect(), hints);
            if let Ok(receipt) = prove(stmt, &rows) {
                assert!(!vk.verify(stmt, &receipt));
            }
        };
        refuse(&mixed, hints);
        // An altered cap still allows the same small transfers. Only
        // the binding to the guest's LWU lookup distinguishes this row.
        let mut hints = vec![0; 396];
        w.streams()[0].fill_batch(0, 3, &mut [0; 75], &mut hints);
        hints[384] ^= 1;
        refuse(&w.statement, hints);
        Ok(())
    }
}

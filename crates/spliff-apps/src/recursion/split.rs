//! The step verifies sumcheck and projection. The matrix verifies the
//! opening, including its norm, both linear maps and the nonce. They
//! commit to the incoming and outgoing BLAKE3 states and the projected
//! rows. No response coefficient crosses this boundary.
//!
//! A receipt requires both folded proofs. Each child is a direct receipt.
use super::wire::{self, Digest};
use super::*;
mod chain;
pub use chain::{Chain, ChainKey, Extension};
pub use wire::Head;

const DOMAIN: Digest = *b"spliff/pm60/private-split/v2....";
const OPENING: Digest = *b"spliff/pm60/split-opening/v2....";

// The digest that joins the two circuits of one child. Tests also keep
// what it commits to.
#[derive(Default)]
struct Link {
    joint: Digest,
    #[cfg(test)]
    z: Vec<u32>,
    #[cfg(test)]
    err: Vec<u32>,
    #[cfg(test)]
    boundary: Vec<u8>,
}

pub(super) fn digest(g: &Graph, bits: &[u32]) -> Digest {
    from_fn(|i| g.value(&bits[8 * i..8 * i + 8]) as u8)
}

// Append the exact same bit string on the two sides of a crossing.
// Each circuit has its own wire numbering and independently hashes its
// copy. Contents are private, lengths and directions are fixed in the key.
fn transfer(from: &Graph, to: &mut Graph, src: &mut Bits, dst: &mut Bits, bits: &[u32]) -> Bits {
    src.extend_from_slice(bits);
    let ids = to.append(bits.iter().map(|&x| from.values[x as usize]));
    dst.extend_from_slice(&ids);
    ids
}

impl Framed {
    // Domain key, chunk count and block count depend only on the
    // transcript schema. Every other bit of live state must cross.
    fn transfer(
        &mut self,
        from: &mut Graph,
        h: &Hashes,
        to: &mut Graph,
        src: &mut Bits,
        dst: &mut Bits,
    ) {
        self.flush(from, h);
        for x in [&mut self.cv, &mut self.buf]
            .into_iter()
            .chain(&mut self.stack)
        {
            *x = transfer(from, to, src, dst, x);
        }
    }
}

pub(super) struct Step {
    g: Graph,
    h: Hashes,
    iv: Bits,
    out: Bits,
    step_bits: Bits,
    matrix_bits: Bits,
    link: Link,
    statement: Bits,
}

impl Step {
    fn new(record: bool, prev: Digest) -> Self {
        let mut g = Graph::new(record, SlotProduct::Ntt16);
        let h = Hashes::new(&mut g);
        let iv = g.data(&prev);
        Self {
            g,
            h,
            iv,
            out: vec![],
            step_bits: vec![],
            matrix_bits: vec![],
            link: Link::default(),
            statement: vec![],
        }
    }

    fn transition(&mut self, state: Digest) -> [Bits; 2] {
        let state = self.g.data(&state);
        let block = [state.clone(), self.statement.clone()].concat();
        [state, self.h.short_hash(&mut self.g, &block)]
    }

    pub(super) fn project(
        &mut self,
        matrix: &mut Graph,
        h: &Hashes,
        stmt: &[u32],
        tr: &mut Framed,
        p: &SpliffProof,
        setup: &DirectCircuit,
        msg: &[u32],
    ) -> Result<[Projection; 3]> {
        let (a, b) = (&mut self.step_bits, &mut self.matrix_bits);
        let stmt = transfer(matrix, &mut self.g, b, a, stmt);
        self.statement = stmt.clone();
        let msg = transfer(matrix, &mut self.g, b, a, msg);
        self.out = self
            .h
            .short_hash(&mut self.g, &[self.iv.clone(), stmt].concat());
        tr.transfer(matrix, h, &mut self.g, b, a);
        let f = Arithmetic::new(&mut self.g);
        let mut rows = linear_rows(&mut self.g, &self.h, &f, tr, p, setup, &msg)?;
        tr.transfer(&mut self.g, &self.h, matrix, a, b);
        for row in &mut rows {
            for w in row
                .data
                .iter_mut()
                .chain(&mut row.pads)
                .chain([&mut row.rhs])
            {
                *w = transfer(&self.g, matrix, a, b, w);
            }
        }
        Ok(rows)
    }

    pub(super) fn finish(
        &mut self,
        g: &mut Graph,
        h: &Hashes,
        p: &SpliffProof,
        z: &[Bits],
        err: &[Bits],
    ) -> Bits {
        #[cfg(test)]
        {
            self.link.z = z.iter().map(|x| g.value(x) as u32).collect();
            self.link.err = err.iter().map(|x| g.value(x) as u32).collect();
        }
        // Commit once to the exact signed opening, so that the link
        // identifies it. Its image is determined by [A I] and is checked
        // in this same graph.
        let mut opening = Framed::new(&OPENING, bytes(&p.vk_digest));
        opening.add(1, b"profile", &bytes(&[p.profile as u8]));
        opening.add(1, b"z", &z.concat());
        opening.add(1, b"error", &err.concat());
        let d = opening.squeeze(g, h, b"opening");
        for bits in [&mut self.matrix_bits, &mut self.step_bits] {
            bits.resize(bits.len().next_multiple_of(8), 0);
        }
        transfer(
            g,
            &mut self.g,
            &mut self.matrix_bits,
            &mut self.step_bits,
            &d,
        );
        let commit = |g: &mut Graph, h: &Hashes, bits: &[u32]| {
            let mut tr = Framed::new(&DOMAIN, bytes(&p.vk_digest));
            tr.add(1, b"profile", &bytes(&[p.profile as u8]));
            tr.add(1, b"boundary", bits);
            tr.squeeze(g, h, b"link")
        };
        let a = commit(&mut self.g, &self.h, &self.step_bits);
        let b = commit(g, h, &self.matrix_bits);
        self.link.joint = digest(g, &b);
        assert_eq!(digest(&self.g, &a), self.link.joint);
        #[cfg(test)]
        {
            self.link.boundary = self
                .matrix_bits
                .chunks_exact(8)
                .map(|x| g.value(x) as u8)
                .collect();
        }
        self.out = self
            .h
            .short_hash(&mut self.g, &[std::mem::take(&mut self.out), a].concat());
        b
    }
}

#[derive(Default)]
pub(super) struct Component {
    pub(super) prev: Digest,
    stages: Vec<Stage>,
    iv: Bits,
    out: Bits,
    rows: Vec<Zeroizing<Vec<u8>>>,
}

impl Component {
    pub(super) fn append(&mut self, g: Graph, iv: Bits, out: Bits, private: bool) {
        self.prev = digest(&g, &out);
        if g.record {
            self.stages = g.stages;
            self.iv = iv;
            self.out = out;
        }
        if private {
            self.rows.push(g.values);
        }
    }
    pub(super) fn lower(self, count: usize, vk: Digest, output: Output) -> Result<Witness> {
        let data = if self.rows.is_empty() {
            Assignments::KeyOnly(count)
        } else {
            Assignments::Private(self.rows)
        };
        lower(self.stages, data, vk, self.iv, self.out, self.prev, output)
    }
}

impl DirectCircuit {
    fn child<'a, S: AsRef<[u8]>>(
        &'a self,
        child: Option<&'a Child<S>>,
    ) -> Result<(SpliffProof, &'a [u8])> {
        match child {
            Some(c) => Ok((self.parse(c, true)?, c.statement.as_ref())),
            None => Ok((self.empty()?, &self.template)),
        }
    }
}

fn steps<S: AsRef<[u8]>>(
    setup: &DirectCircuit,
    count: usize,
    children: Option<&[Child<S>]>,
) -> Result<([Witness; 2], Vec<Link>)> {
    dimensions(count, setup.profile)?;
    let vk = &setup.vk;
    let (mut step, mut matrix) = (Component::default(), Component::default());
    let mut links = vec![];
    for i in 0..if children.is_some() { count } else { 1 } {
        let (p, statement) = setup
            .child(children.map(|batch| &batch[i]))
            .map_err(|e| format!("child {i}: {e}"))?;
        let mut g = Graph::new(i == 0, SlotProduct::Ntt16);
        let mut s = Step::new(i == 0, step.prev);
        let (iv, out) = graph(&mut g, &p, statement, setup, matrix.prev, Some(&mut s))?;
        step.append(s.g, s.iv, s.out, children.is_some());
        matrix.append(g, iv, out, children.is_some());
        links.push(s.link);
    }
    Ok((
        [
            step.lower(count, vk.vk_digest, Output::Batch)?,
            matrix.lower(count, vk.vk_digest, Output::Batch)?,
        ],
        links,
    ))
}

/// Both component keys are derived without reading any child assignment.
pub struct SplitKey {
    step: VerifierKey,
    matrix: VerifierKey,
    profile: TerminalProfile,
    count: usize,
    child_key: Digest,
}

pub struct SplitReceipt {
    pub step_proof: Vec<u8>,
    pub acc_proof: Vec<u8>,
    pub link: Digest,
}

/// One pair of outer proofs for the ordered batch. The two digest chains
/// bind every private opening to the corresponding statement in order.
pub struct BatchReceipt {
    pub step_proof: Vec<u8>,
    pub acc_proof: Vec<u8>,
    pub links: Vec<Digest>,
}

impl SplitKey {
    pub(super) fn into_keys(self) -> [VerifierKey; 2] {
        [self.step, self.matrix]
    }

    pub fn new(profile: TerminalProfile) -> Result<Self> {
        Self::for_batch(1, profile)
    }

    pub fn for_batch(count: usize, profile: TerminalProfile) -> Result<Self> {
        Self::for_circuit(&DirectCircuit::product(profile)?, count)
    }

    pub fn for_circuit(setup: &DirectCircuit, count: usize) -> Result<Self> {
        let ([step, matrix], _) = steps::<Vec<u8>>(setup, count, None)?;
        Ok(Self {
            step: VerifierKey::from_srel(step.srel),
            matrix: VerifierKey::from_srel(matrix.srel),
            profile: setup.profile,
            count,
            child_key: setup.vk.vk_digest,
        })
    }

    fn check(&self, tags: &[u8], links: &[Digest], proofs: [&[u8]; 2]) -> bool {
        tags.len() == self.count
            && wire::verify_split(
                [&self.step, &self.matrix],
                self.profile,
                self.child_key,
                tags,
                links,
                proofs,
            )
    }

    pub fn verify(&self, statement: [u8; 1], receipt: &SplitReceipt) -> bool {
        self.check(
            &statement,
            &[receipt.link],
            [&receipt.step_proof, &receipt.acc_proof],
        )
    }

    pub fn verify_statements<S: AsRef<[u8]>>(
        &self,
        statements: &[S],
        receipt: &BatchReceipt,
    ) -> bool {
        if statements.len() != self.count || receipt.links.len() != self.count {
            return false;
        }
        let [step, matrix] = wire::statement_rows(
            self.child_key,
            statements.iter().map(AsRef::as_ref),
            &receipt.links,
        );
        wire::verify_rows(
            [&self.step, &self.matrix],
            self.profile,
            [step, matrix],
            [&receipt.step_proof, &receipt.acc_proof],
        )
    }

    pub fn verify_batch(&self, tags: &[u8], receipt: &BatchReceipt) -> bool {
        self.check(
            tags,
            &receipt.links,
            [&receipt.step_proof, &receipt.acc_proof],
        )
    }
}

fn prove_one(
    engine: &dyn FusedTableEngine,
    w: Witness,
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<Vec<u8>> {
    try_prove_relation_with_profile(
        engine,
        &w.srel,
        &w.statement,
        &w.streams(),
        privacy,
        profile,
    )
    .map_err(|e| format!("split proof failed ({e:?})").into())
}

pub fn prove_batch(
    engine: &dyn FusedTableEngine,
    children: &[Child],
    profile: TerminalProfile,
) -> Result<BatchReceipt> {
    prove_batch_for(engine, children, &DirectCircuit::product(profile)?)
}

pub fn prove_batch_for<S: AsRef<[u8]>>(
    engine: &dyn FusedTableEngine,
    children: &[Child<S>],
    setup: &DirectCircuit,
) -> Result<BatchReceipt> {
    let profile = setup.profile;
    let ([step, matrix], links) = steps(setup, children.len(), Some(children))?;
    let privacy = PrivacyMode::default();
    Ok(BatchReceipt {
        step_proof: prove_one(engine, step, profile, privacy)?,
        acc_proof: prove_one(engine, matrix, profile, privacy)?,
        links: links.iter().map(|l| l.joint).collect(),
    })
}

pub fn prove(
    engine: &dyn FusedTableEngine,
    child: &Child,
    profile: TerminalProfile,
) -> Result<SplitReceipt> {
    let r = prove_batch(engine, std::slice::from_ref(child), profile)?;
    Ok(SplitReceipt {
        step_proof: r.step_proof,
        acc_proof: r.acc_proof,
        link: r.links[0],
    })
}

#[cfg(test)]
mod tests {
    use super::wire::combine;
    use super::*;
    use spliff_core::Transcript;
    use spliff_cpu::CpuEngine;

    #[test]
    fn split_private_link() -> Result<()> {
        let _lock = super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let child = batch(&CpuEngine::new(), 1, profile)?.pop().unwrap();
        let p = SpliffProof::from_bytes(&child.proof).unwrap();
        let ([w, matrix], links) = steps(
            &DirectCircuit::product(profile)?,
            1,
            Some(std::slice::from_ref(&child)),
        )?;
        let private = &links[0];
        let joint = private.joint;
        let mut tr = Transcript::new(&OPENING, &p.vk_digest);
        tr.absorb_bytes(b"profile", &[profile as u8]);
        for (label, v) in [(b"z".as_slice(), &private.z), (b"error", &private.err)] {
            tr.absorb_bytes(
                label,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            );
        }
        let opening = tr.squeeze_digest(b"opening");
        let mut tr = Transcript::new(&DOMAIN, &p.vk_digest);
        tr.absorb_bytes(b"profile", &[profile as u8]);
        tr.absorb_bytes(b"boundary", &private.boundary);
        assert_eq!(private.boundary[..32], p.statement_digest);
        assert!(private.boundary.ends_with(&opening));
        assert!(private.boundary.len() < 2048);
        assert_eq!(joint, tr.squeeze_digest(b"link"));
        let batch = combine([0; 32], p.statement_digest);
        assert_eq!(
            w.statement[..64],
            [p.vk_digest, combine(batch, joint)].concat()
        );
        assert!(w
            .srel
            .tables
            .iter()
            .all(|t| !matches!(t.name.as_str(), "matrix-image" | "matrix-dot")));
        for (name, w) in [("step", w), ("matrix", matrix)] {
            if name == "matrix" {
                assert_eq!(
                    w.statement[..64],
                    [p.vk_digest, combine([0; 32], joint)].concat()
                );
            }
            let wires = super::super::tests::check_witness_and_bindings(&w);
            // The projection and the fused tie stage both constrain every
            // output bit and the 30 × 2 links at the top of each product.
            let (stage, output) = if name == "step" {
                ("projection", 16 * 60)
            } else {
                ("tie-ntt16", 32 * 60)
            };
            let id = w.srel.tables.iter().position(|t| t.name == stage).unwrap();
            let t = &w.srel.tables[id];
            let mut h = vec![0; t.num_hints as usize];
            w.streams()[id].fill_batch(0, 1, &mut [], &mut h);
            let mut bits: Vec<_> = h.into_iter().map(|x| x == 1).collect();
            let mut row = t.checked_row(&[], &bits).unwrap();
            bits[output + 59] ^= true;
            assert!(t.checked_row(&[], &bits).is_none());
            let links = &w.srel.hotwire.as_ref().unwrap().bindings;
            let top = links
                .iter()
                .find_map(|link| match *link {
                    WireLink::Product {
                        table,
                        out,
                        a_bits: 30,
                        b_bits: 2,
                        ..
                    } if table == id as u16 => Some(out + 31),
                    _ => None,
                })
                .unwrap();
            row[top as usize] ^= true;
            assert!(!super::super::tests::product_links_hold(
                &row, id as u16, links
            ));
            eprintln!(
                "{name} {wires} wires ({} tables, {} bindings)",
                w.srel.tables.len(),
                w.srel.hotwire.as_ref().unwrap().bindings.len()
            );
            for (i, t) in w.srel.tables.iter().enumerate() {
                let rows = w.streams()[i].total_rows();
                eprintln!(
                    "  {name}[{i}] {:20} {:4} rows x {:7} wires = {:9}",
                    t.name,
                    rows,
                    t.num_wires,
                    u64::from(t.num_wires) * rows
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "two full private SPLF60 proofs and independent verification keys"]
    fn split_standalone() -> Result<()> {
        let _lock = super::super::tests::lock();
        let cpu = CpuEngine::new();
        let profile = TerminalProfile::CompactZk;
        let child = batch(&cpu, 1, profile)?.pop().unwrap();
        let statement = child.statement;
        let t = std::time::Instant::now();
        let mut receipt = prove(&cpu, &child, profile)?;
        eprintln!(
            "split proofs {} + {} + 32 bytes in {:?}",
            receipt.step_proof.len(),
            receipt.acc_proof.len(),
            t.elapsed()
        );
        drop(child);
        let key = SplitKey::new(profile)?;
        let t = std::time::Instant::now();
        assert!(key.verify(statement, &receipt));
        eprintln!("split verify {:?}", t.elapsed());
        assert!(!key.verify([statement[0] ^ 2], &receipt));
        receipt.link[0] ^= 1;
        assert!(!key.verify(statement, &receipt));
        receipt.link[0] ^= 1;
        receipt.acc_proof[220] ^= 1;
        assert!(!key.verify(statement, &receipt));
        Ok(())
    }
}

#[cfg(test)]
mod bench;

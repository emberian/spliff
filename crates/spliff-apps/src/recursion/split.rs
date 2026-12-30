//! Private split of the direct product verifier. One circuit checks the
//! transcript, projection, bounds and u = high*2^drop + c*T. The other
//! checks [A I](z,e) = u. Both commit to the exact same signed response,
//! residual and canonical image. Neither proof alone is a receipt.
//!
//! This is a one-level reference construction. The second circuit still
//! pays for the private matrix check. Both outer proofs use folded PCS,
//! so they cannot be fed to the direct product circuit as children.
use super::*;

use super::wire::{self, Digest};
mod chain;
pub use chain::{Chain, Tip};
const DOMAIN: Digest = *b"spliff/pm60/private-split/v1....";

#[derive(Default)]
pub(super) struct Link {
    z: Vec<u32>,
    err: Vec<u32>,
    image: Vec<u64>,
    pub(super) digest_bits: Bits,
    joint: Digest,
}

fn commitment(
    g: &mut Graph,
    h: &Hashes,
    vk: Digest,
    profile: TerminalProfile,
    z: &[Bits],
    err: &[Bits],
    image: &[Bits],
) -> Bits {
    let mut tr = Framed::new(&DOMAIN, bytes(&vk));
    tr.add(1, b"profile", &bytes(&[profile as u8]));
    tr.add(1, b"z", &z.concat());
    tr.add(1, b"error", &err.concat());
    tr.rings(b"image", image);
    tr.squeeze(g, h, b"link")
}

fn digest(g: &Graph, bits: &[u32]) -> Digest {
    from_fn(|i| g.value(&bits[8 * i..8 * i + 8]) as u8)
}

impl Link {
    pub(super) fn capture(
        &mut self,
        g: &mut Graph,
        h: &Hashes,
        f: &Arithmetic,
        p: &SpliffProof,
        z: &[Bits],
        err: &[Bits],
        high: &[Ring60],
        c: &Ring60,
        roots: &[Ring60],
    ) -> Vec<Bits> {
        self.z = z.iter().map(|x| g.value(x) as u32).collect();
        self.err = err.iter().map(|x| g.value(x) as u32).collect();
        let drop = p.profile.rice(1) + 2;
        for (w, t) in high.iter().zip(roots) {
            let mut ct = inner60(std::slice::from_ref(c), std::slice::from_ref(t));
            transform_ring60(&mut ct, true);
            self.image
                .extend(w.iter().zip(ct).map(|(&x, y)| add60(x << drop, y)));
        }
        let u: Vec<_> = self.image.iter().map(|&x| f.field(g, x)).collect();
        self.digest_bits = commitment(g, h, p.vk_digest, p.profile, z, err, &u);
        self.joint = digest(g, &self.digest_bits);
        u
    }

    fn matrix(
        &self,
        g: &mut Graph,
        t: &TableSpec,
        profile: TerminalProfile,
        key: &[Ring60],
        prev: Digest,
    ) -> (Bits, Bits) {
        let h = Hashes::new(g, t);
        let iv = g.data(&prev);
        let z: Vec<_> = self.z.iter().map(|&x| g.bits(x.into(), 32)).collect();
        let err: Vec<_> = self.err.iter().map(|&x| g.bits(x.into(), 32)).collect();
        let u: Vec<_> = self.image.iter().map(|&x| g.bits(x, 60)).collect();
        let d = commitment(g, &h, child_relation().vk_digest(), profile, &z, &err, &u);
        let out = h.short_hash(g, &[iv.clone(), d].concat());
        lattice(g, profile, key, &z, &err, Some(u));
        (iv, out)
    }
}

// Record one copy of the program. The other children execute exactly
// the same graph with the preceding child's digest as their IV.
fn component(
    profile: TerminalProfile,
    count: usize,
    key_only: bool,
    mut build: impl FnMut(usize, &mut Graph, &TableSpec, &[Ring60], Digest) -> Result<(Bits, Bits)>,
) -> Result<Witness> {
    dimensions(count, profile)?;
    let vk = child_relation().vk_digest();
    let key = terminal::expand(&vk, 1 + profile.secret_rings() + PADS);
    let t = hash_table()?;
    let mut prev = [0; 32];
    let mut rows = vec![];
    let mut layout = None;
    for i in 0..if key_only { 1 } else { count } {
        let mut g = Graph::new(i == 0, SlotProduct::Ntt16);
        let (iv, out) = build(i, &mut g, &t, &key, prev)?;
        prev = digest(&g, &out);
        if i == 0 {
            layout = Some((g.stages, iv, out));
        }
        if !key_only {
            rows.push(g.values);
        }
    }
    let (stages, iv, out) = layout.unwrap();
    let data = if key_only {
        Assignments::KeyOnly(count)
    } else {
        Assignments::Private(rows)
    };
    lower(stages, data, vk, iv, out, prev)
}

fn steps(
    profile: TerminalProfile,
    count: usize,
    children: Option<&[Child]>,
) -> Result<(Witness, Vec<Link>)> {
    let vk = VerifierKey::from_srel(child_relation());
    let mut links = vec![];
    let w = component(profile, count, children.is_none(), |i, g, t, key, prev| {
        let (p, statement) = if let Some(batch) = children {
            let child = &batch[i];
            let p = SpliffProof::from_bytes(&child.proof).ok_or("malformed child")?;
            if !shape(&p, child, profile, &vk.vk_digest)
                || !vk.verify_with_profile(&child.statement, &child.proof, profile)
            {
                return Err(format!("invalid direct product child {i}").into());
            }
            (p, child.statement)
        } else {
            (empty_child(profile)?.1, [1])
        };
        let mut link = Link::default();
        let result = graph(g, &p, statement, key, prev, t, Some(&mut link))?;
        links.push(link);
        Ok(result)
    })?;
    Ok((w, links))
}

fn matrices(
    profile: TerminalProfile,
    count: usize,
    links: &[Link],
    key_only: bool,
) -> Result<Witness> {
    component(profile, count, key_only, |i, g, t, key, prev| {
        Ok(links[i].matrix(g, t, profile, key, prev))
    })
}

/// Both component keys are derived without reading any child assignment.
pub struct SplitKey {
    step: VerifierKey,
    matrix: VerifierKey,
    profile: TerminalProfile,
    count: usize,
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
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        Self::for_batch(1, profile)
    }

    pub fn for_batch(count: usize, profile: TerminalProfile) -> Result<Self> {
        let (w, links) = steps(profile, count, None)?;
        Ok(Self {
            step: VerifierKey::from_srel(w.srel),
            matrix: VerifierKey::from_srel(matrices(profile, count, &links, true)?.srel),
            profile,
            count,
        })
    }

    fn check(
        &self,
        tags: &[u8],
        links: &[Digest],
        history: Option<[Digest; 2]>,
        proofs: [&[u8]; 2],
    ) -> bool {
        tags.len() == self.count
            && wire::verify_split(
                [&self.step, &self.matrix],
                self.profile,
                child_relation().vk_digest(),
                tags,
                links,
                history,
                proofs,
            )
    }

    pub fn verify(&self, statement: [u8; 1], receipt: &SplitReceipt) -> bool {
        self.check(
            &statement,
            &[receipt.link],
            None,
            [&receipt.step_proof, &receipt.acc_proof],
        )
    }

    pub fn verify_batch(&self, tags: &[u8], receipt: &BatchReceipt) -> bool {
        self.check(
            tags,
            &receipt.links,
            None,
            [&receipt.step_proof, &receipt.acc_proof],
        )
    }
}

fn prove_parts(
    engine: &dyn FusedTableEngine,
    step: Witness,
    links: &[Link],
    profile: TerminalProfile,
    history: Option<[Digest; 2]>,
) -> Result<BatchReceipt> {
    let prove_one = |mut w: Witness| {
        wire::bind(&mut w.statement, history);
        try_prove_relation_with_profile(
            engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            profile,
        )
        .map_err(|e| format!("split proof failed ({e:?})"))
    };
    let step_proof = prove_one(step)?;
    let acc_proof = prove_one(matrices(profile, links.len(), links, false)?)?;
    Ok(BatchReceipt {
        step_proof,
        acc_proof,
        links: links.iter().map(|l| l.joint).collect(),
    })
}

pub fn prove_batch(
    engine: &dyn FusedTableEngine,
    children: &[Child],
    profile: TerminalProfile,
) -> Result<BatchReceipt> {
    let (w, links) = steps(profile, children.len(), Some(children))?;
    prove_parts(engine, w, &links, profile, None)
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
        let (w, links) = steps(profile, 1, Some(std::slice::from_ref(&child)))?;
        let private = &links[0];
        let joint = private.joint;
        let mut tr = Transcript::new(&DOMAIN, &p.vk_digest);
        tr.absorb_bytes(b"profile", &[profile as u8]);
        for (label, v) in [(b"z".as_slice(), &private.z), (b"error", &private.err)] {
            tr.absorb_bytes(
                label,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            );
        }
        tr.absorb_rings(b"image", private.image.as_chunks::<64>().0);
        assert_eq!(joint, tr.squeeze_digest(b"link"));
        let batch = combine([0; 32], p.statement_digest);
        assert_eq!(w.statement, [p.vk_digest, combine(batch, joint)].concat());
        assert!(w
            .srel
            .tables
            .iter()
            .all(|t| !matches!(t.name.as_str(), "terminal-image" | "terminal-matrix")));
        for (name, w) in [
            ("step", w),
            ("matrix", matrices(profile, 1, &links, false)?),
        ] {
            if name == "matrix" {
                assert_eq!(w.statement, [p.vk_digest, combine([0; 32], joint)].concat());
            }
            let wires = super::super::tests::check_witness_and_bindings(&w);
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

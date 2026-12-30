//! Private split of the direct product verifier. One circuit checks the
//! transcript, projection, bounds and u = high*2^drop + c*T. The other
//! checks [A I](z,e) = u. Both commit to the exact same signed response,
//! residual and canonical image. Neither proof alone is a receipt.
//!
//! This is a one-level reference construction. The second circuit still
//! pays for the private matrix check. Both outer proofs use folded PCS,
//! so they cannot be fed to the direct product circuit as children.
use super::*;

type Digest = [u8; 32];
const DOMAIN: Digest = *b"spliff/pm60/private-split/v1....";

#[derive(Default)]
pub(super) struct Link {
    z: Vec<u32>,
    err: Vec<u32>,
    image: Vec<u64>,
    pub(super) digest_bits: Bits,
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
        u
    }

    fn matrix(&self, profile: TerminalProfile, key_only: bool) -> Result<Witness> {
        let vk = child_relation().vk_digest();
        let key = terminal::expand(&vk, 1 + profile.secret_rings() + PADS);
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        let h = Hashes::new(&mut g, &hash_table()?);
        let iv = g.data(&[0; 32]);
        let z: Vec<_> = self.z.iter().map(|&x| g.bits(x.into(), 32)).collect();
        let err: Vec<_> = self.err.iter().map(|&x| g.bits(x.into(), 32)).collect();
        let u: Vec<_> = self.image.iter().map(|&x| g.bits(x, 60)).collect();
        let d = commitment(&mut g, &h, vk, profile, &z, &err, &u);
        let out = h.short_hash(&mut g, &[iv.clone(), d].concat());
        lattice(
            &mut g,
            profile,
            Left::Matrix(&key, &z, &err),
            Right::Image(&u),
            None,
        );
        finish(g, iv, out, key_only)
    }
}

fn finish(g: Graph, iv: Bits, out: Bits, key_only: bool) -> Result<Witness> {
    let value = digest(&g, &out);
    let data = if key_only {
        Assignments::KeyOnly(1)
    } else {
        Assignments::Private(vec![g.values])
    };
    lower(g.stages, data, child_relation().vk_digest(), iv, out, value)
}

fn step(p: &SpliffProof, statement: [u8; 1], key_only: bool) -> Result<(Witness, Link, Digest)> {
    let key = terminal::expand(&p.vk_digest, 1 + p.profile.secret_rings() + PADS);
    let mut g = Graph::new(true, SlotProduct::Ntt16);
    let mut link = Link::default();
    let (iv, out) = graph(
        &mut g,
        p,
        statement,
        &key,
        [0; 32],
        &hash_table()?,
        Some(&mut link),
    )?;
    let joint = digest(&g, &link.digest_bits);
    Ok((finish(g, iv, out, key_only)?, link, joint))
}

/// Both component keys are derived without reading any child assignment.
pub struct SplitKey {
    step: VerifierKey,
    matrix: VerifierKey,
    profile: TerminalProfile,
}

pub struct SplitReceipt {
    pub step_proof: Vec<u8>,
    pub acc_proof: Vec<u8>,
    pub link: Digest,
}

fn combine(left: Digest, right: Digest) -> Digest {
    *blake3::hash(&[left, right].concat()).as_bytes()
}

impl SplitKey {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        dimensions(1, profile)?;
        let (_, shape) = empty_child(profile)?;
        let (w, link, _) = step(&shape, [1], true)?;
        Ok(Self {
            step: VerifierKey::from_srel(w.srel),
            matrix: VerifierKey::from_srel(link.matrix(profile, true)?.srel),
            profile,
        })
    }

    pub fn verify(&self, statement: [u8; 1], receipt: &SplitReceipt) -> bool {
        let vk = child_relation().vk_digest();
        let batch = combine([0; 32], *blake3::hash(&statement).as_bytes());
        let step = [vk, combine(batch, receipt.link)].concat();
        let acc = [vk, combine([0; 32], receipt.link)].concat();
        self.step
            .verify_with_profile(&step, &receipt.step_proof, self.profile)
            && self
                .matrix
                .verify_with_profile(&acc, &receipt.acc_proof, self.profile)
    }
}

/// Prove the two components sequentially to release the large step witness
/// before constructing the matrix circuit. Keep the original child private.
pub fn prove(
    engine: &dyn FusedTableEngine,
    child: &Child,
    profile: TerminalProfile,
) -> Result<SplitReceipt> {
    dimensions(1, profile)?;
    let vk = VerifierKey::from_srel(child_relation());
    let p = SpliffProof::from_bytes(&child.proof).ok_or("malformed child")?;
    if !shape(&p, child, profile, &vk.vk_digest)
        || !vk.verify_with_profile(&child.statement, &child.proof, profile)
    {
        return Err("expected a valid direct product child".into());
    }
    let prove_one = |w: Witness| {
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
    let (w, opening, link) = step(&p, child.statement, false)?;
    let step_proof = prove_one(w)?;
    let acc_proof = prove_one(opening.matrix(profile, false)?)?;
    Ok(SplitReceipt {
        step_proof,
        acc_proof,
        link,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::Transcript;
    use spliff_cpu::CpuEngine;

    #[test]
    fn split_private_link() -> Result<()> {
        let _lock = super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let child = batch(&CpuEngine::new(), 1, profile)?.pop().unwrap();
        let p = SpliffProof::from_bytes(&child.proof).unwrap();
        let (w, private, joint) = step(&p, child.statement, false)?;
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
        for (name, w) in [("step", w), ("matrix", private.matrix(profile, false)?)] {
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

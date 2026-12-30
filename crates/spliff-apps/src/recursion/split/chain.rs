//! Incremental product receipts with a private norm reset. At depth n
//! the two proofs recheck all n original direct children. This gives a
//! standalone prefix check at the cost of linear work per extension.
//! The previous folded proofs and the reset are checked on the host.
use super::*;
use crate::pq_pickles::{ResetNorm, RESET_INF};
use spliff_core::Transcript;
use spliff_verify::hop::add_product;

/// The previous tip identifier and reset image digest are public context.
/// The opening and the original children stay with the prover.
pub struct Tip {
    pub receipt: BatchReceipt,
    pub previous: Digest,
    pub reset: Digest,
}

impl Tip {
    pub fn id(&self) -> Digest {
        let mut h = blake3::Hasher::new_derive_key("spliff/product-prefix/v1");
        h.update(&self.previous);
        h.update(&self.reset);
        h.update(self.receipt.links.as_flattened());
        for proof in [&self.receipt.step_proof, &self.receipt.acc_proof] {
            h.update(blake3::hash(proof).as_bytes());
        }
        *h.finalize().as_bytes()
    }
}

impl SplitKey {
    /// Verify the ordered prefix from its tags and tip. Checking a
    /// specific transition additionally needs the preceding tip.
    pub fn verify_tip(&self, tags: &[u8], tip: &Tip) -> bool {
        let r = &tip.receipt;
        (self.count != 1 || tip.previous == [0; 32])
            && self.check(
                tags,
                &r.links,
                Some([tip.previous, tip.reset]),
                [&r.step_proof, &r.acc_proof],
            )
    }

    /// From an already verified prefix, require continuity of both the
    /// receipt identifier and all previous private opening commitments.
    pub fn verify_extension(&self, tags: &[u8], previous: Option<&Tip>, next: &Tip) -> bool {
        let follows = match previous {
            None => self.count == 1,
            Some(p) => {
                p.receipt.links.len() + 1 == self.count
                    && next.previous == p.id()
                    && next.receipt.links.starts_with(&p.receipt.links)
            }
        };
        follows && self.verify_tip(tags, next)
    }
}

// Coefficients of both inputs are signed i32. The quinary coin has
// l1 <= 128. Thus a centered lift recovers the integer convolution,
// and balanced radix 2h gives two digits of magnitude at most h.
const H: i64 = 1 << 21;
const _: () = {
    assert!(129 * (1i64 << 31) < P60 as i64 / 2);
    assert!(129 * (1i64 << 31) <= 2 * H * H - H);
    assert!(129 * H == RESET_INF as i64);
};

struct Reset {
    z: Vec<Ring60>,
    u: Vec<Ring60>,
}

fn coefficients(mut v: Ring60) -> [i64; 64] {
    transform_ring60(&mut v, true);
    v.map(codec::centered)
}

impl Reset {
    fn decide(&self, vk: &VerifierKey, profile: TerminalProfile) -> Result<ResetNorm> {
        if self.z.len() != 1 + profile.secret_rings() + PADS + profile.rank()
            || vk.terminal_key_slots.map(&self.z, profile.rank()).as_ref() != Some(&self.u)
        {
            return Err("wrong product accumulator image".into());
        }
        let mut stats = ResetNorm {
            max_abs: 0,
            norm_sq: 0,
            bound_sq: (64 * self.z.len()) as u128 * u128::from(RESET_INF).pow(2),
        };
        for x in self.z.iter().copied().flat_map(coefficients) {
            if x.unsigned_abs() > RESET_INF {
                return Err("product reset bound".into());
            }
            stats.max_abs = stats.max_abs.max(x.unsigned_abs());
            stats.norm_sq += i128::from(x).pow(2) as u128;
        }
        Ok(stats)
    }

    fn digest(&self) -> Digest {
        let mut h = blake3::Hasher::new_derive_key("spliff/product-reset-image/v1");
        for ring in &self.u {
            h.update(ring.map(u64::to_le_bytes).as_flattened());
        }
        *h.finalize().as_bytes()
    }

    fn append(
        prior: Option<&Self>,
        child: &Link,
        previous: Digest,
        profile: TerminalProfile,
    ) -> Result<(Self, ResetNorm)> {
        let vk = VerifierKey::from_srel(child_relation());
        let rank = profile.rank();
        let z: Vec<_> = child
            .z
            .chunks_exact(64)
            .chain(child.err.chunks_exact(64))
            .map(|v| slots60(&from_fn::<_, 64, _>(|i| i64::from(v[i] as i32))))
            .collect();
        let u: Vec<_> = child
            .image
            .as_chunks::<64>()
            .0
            .iter()
            .copied()
            .map(|mut v| {
                transform_ring60(&mut v, false);
                v
            })
            .collect();
        let map = |v: &[Ring60]| {
            vk.terminal_key_slots
                .map(v, rank)
                .ok_or("product reset width")
        };
        if map(&z)? != u {
            return Err("child opening mismatch".into());
        }
        let zero;
        let old = if let Some(p) = prior {
            p.decide(&vk, profile)?;
            p
        } else {
            zero = Self {
                z: vec![[0; 64]; z.len()],
                u: vec![[0; 64]; rank],
            };
            &zero
        };
        let mut tr = Transcript::new(b"spliff/pm60/product-reset/v1....", &vk.vk_digest);
        tr.absorb_bytes(b"profile", &[profile as u8]);
        tr.absorb_bytes(b"previous", &previous);
        tr.absorb_bytes(b"child", &child.joint);
        tr.absorb_rings(b"left", &old.u);
        tr.absorb_rings(b"right", &u);
        let coin = |seed| slots60(&Transcript::draw_quinary_unit(&seed).map(i64::from));
        let q = coin(tr.squeeze_digest(b"fold"));
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for (a, b) in old.z.iter().zip(&z) {
            let v = coefficients(add_product(a, &q, b));
            let d = v.map(|x| (x + H).div_euclid(2 * H));
            hi.push(slots60(&d));
            lo.push(slots60(&from_fn::<_, 64, _>(|i| v[i] - 2 * H * d[i])));
        }
        let (t0, t1) = (map(&lo)?, map(&hi)?);
        for i in 0..rank {
            let want = add_product(&old.u[i], &q, &u[i]);
            if (0..64).any(|j| want[j] != add60(t0[i][j], mul60((2 * H) as u64, t1[i][j]))) {
                return Err("product digit recomposition".into());
            }
        }
        tr.absorb_rings(b"low", &t0);
        tr.absorb_rings(b"high", &t1);
        let r = coin(tr.squeeze_digest(b"reset"));
        let join = |a: &[Ring60], b: &[Ring60]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| add_product(x, &r, y))
                .collect()
        };
        let out = Self {
            z: join(&lo, &hi),
            u: join(&t0, &t1),
        };
        let norm = out.decide(&vk, profile)?;
        Ok((out, norm))
    }
}

pub struct Chain {
    profile: TerminalProfile,
    children: Vec<Child>,
    state: Option<(Tip, Reset)>,
}

impl Chain {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        dimensions(1, profile)?;
        Ok(Self {
            profile,
            children: vec![],
            state: None,
        })
    }

    pub fn tip(&self) -> Option<&Tip> {
        self.state.as_ref().map(|(tip, _)| tip)
    }

    /// The old state is retained on any failure. Each extension verifies
    /// the preceding pair and carries forward the same leaf commitments.
    pub fn advance(&mut self, engine: &dyn FusedTableEngine, child: Child) -> Result<ResetNorm> {
        let n = self.children.len() + 1;
        dimensions(n, self.profile)?;
        let (previous, prior) = if let Some((tip, state)) = &self.state {
            let key = SplitKey::for_batch(n - 1, self.profile)?;
            let tags: Vec<_> = self.children.iter().map(|c| c.statement[0]).collect();
            if state.digest() != tip.reset || !key.verify_tip(&tags, tip) {
                return Err("invalid product prefix".into());
            }
            (tip.id(), Some(state))
        } else {
            ([0; 32], None)
        };
        let mut children = self.children.clone();
        children.push(child);
        let (w, links) = steps(self.profile, n, Some(&children))?;
        if let Some(tip) = self.tip() {
            if !links[..n - 1]
                .iter()
                .map(|l| l.joint)
                .eq(tip.receipt.links.iter().copied())
            {
                return Err("changed product prefix".into());
            }
        }
        let (state, norm) = Reset::append(prior, &links[n - 1], previous, self.profile)?;
        let reset = state.digest();
        let receipt = prove_parts(engine, w, &links, self.profile, Some([previous, reset]))?;
        self.state = Some((
            Tip {
                receipt,
                previous,
                reset,
            },
            state,
        ));
        self.children = children;
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_rejects_changed_image_and_private_opening() -> Result<()> {
        let _guard = super::super::super::tests::lock();
        let profile = TerminalProfile::CompactZk;
        let cpu = spliff_cpu::CpuEngine::new();
        let children = batch(&cpu, 1, profile)?;
        let (_, mut links) = steps(profile, 1, Some(&children))?;
        let mut child = links.pop().unwrap();
        let (mut state, norm) = Reset::append(None, &child, [0; 32], profile)?;
        assert!(norm.norm_sq <= norm.bound_sq);
        let id = state.digest();
        state.z[0][0] ^= 1;
        assert!(Reset::append(Some(&state), &child, id, profile).is_err());
        state.z[0][0] ^= 1;
        child.image[0] ^= 1;
        assert!(Reset::append(Some(&state), &child, id, profile).is_err());
        Ok(())
    }
}

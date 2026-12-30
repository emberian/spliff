//! Prover-side normResetFold from Spliff.Recursion. Fold signed coefficients
//! in Z[X]/(X^64 + 1), then reset with a second coin *after* committing the
//! balanced digits. AccFoldCheck holds in slot order. The host checks both
//! identities and the decision equation, with no witness in the receipt.
//! These native checks do not by themselves prove the fold to a third party.
use super::*;
use spliff_core::{field::*, Transcript};
use spliff_verify::hop::add_product;

const DOMAIN: Digest = *b"spliff/pm60/payment-reset/v1....";
// The deployed quinary coin has l1 <= 128. A carry exception can
// contribute 16 bins plus rounding. The wider profile uses k = 29.
const L1: i64 = 2 * PM60_D as i64;
const MAX_INPUT: i64 = 17 << 31;
const H: i64 = 1 << 21;
const RADIX: i64 = 2 * H;
pub const RESET_INF: u64 = ((1 + L1) * H) as u64;
const _: () = {
    assert!((1 + L1) * MAX_INPUT <= 2 * H * H - H);
    assert!((1 + L1) * MAX_INPUT < P60 as i64 / 2);
    assert!(RESET_INF <= MAX_INPUT as u64);
};

pub(super) struct PrivateOpening {
    z: Vec<i64>,
    u: Vec<Ring60>,
}

#[derive(Debug, Eq, PartialEq, Clone, Copy)]
pub struct ResetNorm {
    pub norm_sq: u128,
    pub bound_sq: u128,
    pub max_abs: u64,
}

fn norm(v: &[i64]) -> Option<ResetNorm> {
    let max_abs = v.iter().map(|x| x.unsigned_abs()).max()?;
    if max_abs > RESET_INF {
        return None;
    }
    let norm_sq = v
        .iter()
        .map(|&x| i128::from(x).pow(2) as u128)
        .sum::<u128>();
    let bound_sq = v.len() as u128 * u128::from(RESET_INF).pow(2);
    (norm_sq <= bound_sq).then_some(ResetNorm {
        norm_sq,
        bound_sq,
        max_abs,
    })
}

fn image(vk: &VerifierKey, z: &[i64], rank: usize) -> Result<Vec<Ring60>> {
    let rings: Vec<_> = z.chunks_exact(PM60_D).map(slots60).collect();
    vk.terminal_key_slots
        .map(&rings, rank)
        .ok_or_else(|| "invalid reset width".into())
}

fn add_integer_product(x: &mut [i64], q: &[i8; PM60_D], y: &[i64]) {
    for (dst, src) in x.chunks_exact_mut(PM60_D).zip(y.chunks_exact(PM60_D)) {
        for (j, &k) in q.iter().enumerate() {
            let k = i64::from(k);
            for i in 0..PM60_D - j {
                dst[i + j] += k * src[i];
            }
            for i in PM60_D - j..PM60_D {
                dst[i + j - PM60_D] -= k * src[i];
            }
        }
    }
}

/// Keep the dimensions and Fiat–Shamir domain tied to the application.
/// Every operand of a reset must use this same matrix.
#[derive(Clone, Copy)]
pub(super) struct ResetKey<'a> {
    vk: &'a VerifierKey,
    profile: TerminalProfile,
    width: usize,
    domain: Digest,
}

impl<'a> ResetKey<'a> {
    fn payment(circuit: &'a StepCircuit) -> Self {
        let table = &circuit.relation().tables[0];
        let equations = (table.num_wires + table.public_ties) as usize + table.constraints.len();
        let rounds = (2 * equations + 2).next_power_of_two().ilog2() as usize;
        let width = WIDTH as usize / PM60_D
            + spliff_verify::sumcheck::bank_width(circuit.profile, rounds, true)
            + circuit.profile.rank();
        Self { vk: &circuit.vk, profile: circuit.profile, width, domain: DOMAIN }
    }

    pub(super) fn osaka(vk: &'a VerifierKey, profile: TerminalProfile) -> Self {
        // Either leaf format has at most 256 data rings per column.
        let width = 256 + spliff_verify::sumcheck::bank_width(profile, 0, true) + profile.rank();
        Self { vk, profile, width, domain: *b"spliff/pm60/osaka-reset/v1......" }
    }

    /// Block-specific VKs select different terminal matrices. Only after
    /// full native verification, map the response into the common key.
    /// Pad *before* the identity block so the signed residual stays intact.
    /// This recommitment does not defer the original matrix check.
    pub(super) fn absorb(
        self,
        prior: Option<&PrivateOpening>,
        checked: OpeningSummary,
        context: [Digest; 2],
    ) -> Result<PrivateOpening> {
        let rank = self.profile.rank();
        let mut z = checked.response;
        let n = z.len();
        if n <= rank * PM60_D || n > self.width * PM60_D || n % PM60_D != 0 {
            return Err("wrong folded response width".into());
        }
        z.resize(self.width * PM60_D, 0);
        z[n-rank*PM60_D..].rotate_right(self.width * PM60_D - n);
        let u = image(self.vk, &z, rank)?;
        reset_under(self, prior, &PrivateOpening { z, u }, context)
    }
}

impl PrivateOpening {
    pub(super) fn digest(&self) -> Digest {
        let mut h = blake3::Hasher::new();
        for r in &self.u {
            h.update(r.map(u64::to_le_bytes).as_flattened());
        }
        *h.finalize().as_bytes()
    }

    pub(super) fn decide(&self, circuit: &StepCircuit) -> Result<ResetNorm> {
        self.decide_under(ResetKey::payment(circuit))
    }

    pub(super) fn decide_under(&self, key: ResetKey<'_>) -> Result<ResetNorm> {
        let rank = key.profile.rank();
        let width = key.width;
        if self.u.len() != rank || self.z.len() != width * PM60_D {
            return Err("wrong accumulator dimensions".into());
        }
        let stats = norm(&self.z).ok_or("accumulator norm")?;
        if image(key.vk, &self.z, rank)? != self.u {
            return Err("accumulator opening mismatch".into());
        }
        Ok(stats)
    }
}

// Inputs are either already decided private accumulators or a checked
// response, including its identity-block error. None denotes the zero map.
pub(super) fn reset(
    circuit: &StepCircuit,
    left: Option<&PrivateOpening>,
    right: &PrivateOpening,
    context: [Digest; 2],
) -> Result<PrivateOpening> {
    reset_under(ResetKey::payment(circuit), left, right, context)
}

fn reset_under(
    key: ResetKey<'_>,
    left: Option<&PrivateOpening>,
    right: &PrivateOpening,
    context: [Digest; 2],
) -> Result<PrivateOpening> {
    let vk = key.vk;
    let rank = key.profile.rank();
    let zero;
    let left = if let Some(value) = left {
        value
    } else {
        zero = PrivateOpening {
            z: vec![0; right.z.len()],
            u: vec![[0; PM60_D]; rank],
        };
        &zero
    };
    if left.z.len() != right.z.len()
        || right.z.len() % PM60_D != 0
        || left.u.len() != rank
        || right.u.len() != rank
        || left
            .z
            .iter()
            .chain(&right.z)
            .any(|v| v.unsigned_abs() > MAX_INPUT as u64)
    {
        return Err("invalid accumulator inputs".into());
    }
    let mut tr = Transcript::new(&key.domain, &vk.vk_digest);
    tr.absorb_bytes(b"profile", &[key.profile as u8]);
    tr.absorb_bytes(b"children", context.as_flattened());
    tr.absorb_rings(b"left", &left.u);
    tr.absorb_rings(b"right", &right.u);
    let q = Transcript::draw_quinary_unit(&tr.squeeze_digest(b"fold"));
    let mut d0 = left.z.clone();
    add_integer_product(&mut d0, &q, &right.z);
    let d1: Vec<_> = d0
        .iter_mut()
        .map(|v| {
            let hi = (*v + H).div_euclid(RADIX);
            *v -= hi * RADIX;
            hi
        })
        .collect();
    let t0 = image(vk, &d0, rank)?;
    let t1 = image(vk, &d1, rank)?;
    let c = slots60(&q.map(i64::from));
    for r in 0..rank {
        let expected = add_product(&left.u[r], &c, &right.u[r]);
        for (i, x) in expected.into_iter().enumerate() {
            if x != add60(t0[r][i], mul60(RADIX as u64, t1[r][i])) {
                return Err("digit commitments do not recompose".into());
            }
        }
    }
    tr.absorb_rings(b"low", &t0);
    tr.absorb_rings(b"high", &t1);
    let reset = Transcript::draw_quinary_unit(&tr.squeeze_digest(b"reset"));
    let coin = slots60(&reset.map(i64::from));
    add_integer_product(&mut d0, &reset, &d1);
    let u = t0
        .iter()
        .zip(&t1)
        .map(|(a, b)| add_product(a, &coin, b))
        .collect();
    let out = PrivateOpening { z: d0, u };
    out.decide_under(key)?;
    Ok(out)
}

pub(super) fn roll(
    circuit: &StepCircuit,
    prior: Option<&PrivateOpening>,
    id: Digest,
    opening: OpeningSummary,
) -> Result<PrivateOpening> {
    let response = PrivateOpening {
        z: opening.response,
        u: opening.target,
    };
    reset(circuit, prior, &response, [id, NONE])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_private_state_cannot_advance() -> Result<()> {
        let circuit = StepCircuit::new(TerminalProfile::CompactZk)?;
        let cpu = spliff_cpu::CpuEngine::new();
        let leaf = circuit.leaf(
            &cpu,
            State {
                debit: 50,
                credit: 0,
            },
            1,
        )?;
        let mut acc = circuit.advance(&cpu, &leaf, 10)?;
        acc.history.as_mut().unwrap().z[3] ^= 1;
        assert!(circuit.advance(&cpu, &acc, 4).is_err());
        acc.history.as_mut().unwrap().z[3] ^= 1;
        acc.history.as_mut().unwrap().u[0][0] ^= 1;
        assert!(circuit.advance(&cpu, &acc, 4).is_err());
        Ok(())
    }
    #[test]
    fn negative_digits_wrap_and_repeated_resets() -> Result<()> {
        let circuit = StepCircuit::new(TerminalProfile::ZeroAbortZk)?;
        let rank = circuit.profile.rank();
        let z = (0..65 * 64)
            .map(|i| [-MAX_INPUT, MAX_INPUT, -H, -1, 0, H, H + 1][i % 7])
            .collect::<Vec<_>>();
        let u = image(&circuit.vk, &z, rank)?;
        let input = PrivateOpening { z, u };
        let mut out = reset(&circuit, None, &input, [NONE; 2])?;
        let limit = out.decide(&circuit)?.bound_sq;
        for i in 1..=16 {
            out = reset(&circuit, Some(&out), &input, [[i; 32], NONE])?;
            let norm = out.decide(&circuit)?;
            assert_eq!(norm.bound_sq, limit);
            assert!(norm.norm_sq <= limit && norm.max_abs <= RESET_INF);
        }
        out.z[2] ^= 1;
        assert!(out.decide(&circuit).is_err());
        assert!(reset(&circuit, Some(&out), &input, [NONE; 2]).is_err());
        Ok(())
    }
}

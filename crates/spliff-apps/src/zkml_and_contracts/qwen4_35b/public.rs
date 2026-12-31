//! Check the complete set of measured subclaims using only public data.
use super::*;
use spliff_core::{SpliffProof, TerminalProfile};

#[derive(Clone, Copy)]
pub struct Receipt<'a> {
    pub statement: &'a [u8],
    pub proof: &'a [u8],
}

impl<'a> Receipt<'a> {
    fn digests(self, n: usize) -> Result<&'a [[u8; 32]]> {
        let prefix = self.statement.get(..32 * n).ok_or("short digest list")?;
        Ok(prefix.as_chunks::<32>().0)
    }

    /// Reconstruct the expected statement and router key for this receipt's domain.
    pub fn router_key(self, model: &[u8], request: &[u8]) -> Result<(VerifierKey, Vec<u8>)> {
        let count = LAYERS * 64 + 2;
        let old = has_statement_name(self.statement, count, choices::OLD_ROUTERS);
        choices::routers_key(model, request, self.digests(count)?, old)
    }

    /// Reconstruct the expected statement and greedy key for this receipt's domain.
    pub fn greedy_key(
        self,
        model: &[u8],
        request: &[u8],
        outputs: std::ops::Range<usize>,
    ) -> Result<(VerifierKey, Vec<u8>)> {
        if outputs.is_empty() || outputs.end > 16 {
            return Err("expected output indices in 0..16".into());
        }
        let count = outputs.len();
        let old = has_statement_name(self.statement, count, choices::OLD_GREEDY);
        choices::greedy_key(model, request, outputs, self.digests(count)?, old)
    }

    fn check(self, (vk, expected): (VerifierKey, Vec<u8>)) -> Result<()> {
        if expected != self.statement {
            return Err("unexpected statement metadata".into());
        }
        let profile = SpliffProof::profile_from_bytes(self.proof).ok_or("invalid SPLF60 header")?;
        if !matches!(
            profile,
            TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk
        ) || !vk.verify_hiding(&expected, self.proof, profile)
        {
            return Err("standalone receipt rejected".into());
        }
        Ok(())
    }
}

/// Each position in 47..63 must refer to the same probability row as
/// the corresponding authenticated selection in the router receipt.
pub struct Components<'a> {
    pub routers: Receipt<'a>,
    pub greedy: Receipt<'a>,
    pub layer0_moe: [Receipt<'a>; 16],
}

/// Verify 2,560 routing decisions, the layer-zero integer projections
/// for all 16 prediction positions, and all 16 full-vocabulary argmaxes.
/// The score and activation digests are claimed endpoints. This does
/// not certify the missing FP32 operations or a prompt-to-logit path.
pub fn verify_components(model: &[u8], request: &[u8], set: &Components<'_>) -> Result<()> {
    let ranks = set.routers.digests(LAYERS * 64 + 2)?;
    for (i, r) in set.layer0_moe.iter().enumerate() {
        if r.digests(43)?[0] != ranks[47 + i] {
            return Err("inconsistent layer-zero router digest".into());
        }
    }
    set.routers.check(set.routers.router_key(model, request)?)?;
    set.greedy
        .check(set.greedy.greedy_key(model, request, 0..16)?)?;
    for (i, r) in set.layer0_moe.iter().enumerate() {
        let projection = Projections {
            layer: 0,
            position: 47 + i,
            scope: Scope::Moe,
        };
        r.check(projection.verifier_for_statement(model, request, r.statement)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_commitments_follow_prediction_positions() {
        // Reject at the public boundary, before the first proof is decoded.
        let mut digests = vec![0; (LAYERS * 64 + 2) * 32];
        let row = [0; 43 * 32];
        let claim = Receipt {
            statement: &row,
            proof: &[],
        };
        for position in 47..63 {
            digests[position * 32] = 1;
            let claims = Components {
                routers: Receipt {
                    statement: &digests,
                    proof: &[],
                },
                greedy: claim,
                layer0_moe: [claim; 16],
            };
            let err = verify_components(router::KEY, REQUEST, &claims).unwrap_err();
            assert_eq!(err.to_string(), "inconsistent layer-zero router digest");
            digests[position * 32] = 0;
        }
    }
}

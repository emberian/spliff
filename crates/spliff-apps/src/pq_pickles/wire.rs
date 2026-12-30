//! Shared native and WebAssembly boundary checks for payment tips.
use spliff_verify::{terminal::OpeningSummary, TerminalProfile, VerifierKey};
pub(super) const NAME: &str = "spliff/payment-scan/v1";
pub(super) type Digest = [u8; 32];
pub(super) const NONE: Digest = [0; 32];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct State {
    pub debit: u64,
    pub credit: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Segment {
    pub(super) start: State,
    pub(super) end: State,
    pub(super) steps: u64,
}

#[derive(Clone)]
pub struct PqPicklesChainReceipt {
    pub(super) statement: Vec<u8>,
    pub(super) proof: Vec<u8>,
}

/// Canonical fixed transport, including the statement. The native SPLF60
/// Rice and carry-hint encodings inside are variable length. At <= 41 rings
/// and k <= 29 the unary quotients sum to <= 2 sqrt(2624 * 8320) by
/// Cauchy-Schwarz and the checked response norm. Even allowing an exception
/// at every hint position gives <= 11,009 Rice bytes and <= 3,266 hint bytes.
pub const TIP_BYTES: usize = 36 * 1024;
pub(super) const STATEMENT_BYTES: usize =
    80 + b"SPLIFF-APP\x01".len() + 4 + NAME.len() + 8 + 96 + 8;

impl PqPicklesChainReceipt {
    pub fn statement(&self) -> &[u8] {
        &self.statement
    }
    pub fn proof(&self) -> &[u8] {
        &self.proof
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(TIP_BYTES);
        buf.extend_from_slice(&self.statement);
        buf.extend_from_slice(&(self.proof.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.proof);
        assert!(buf.len() <= TIP_BYTES);
        buf.resize(TIP_BYTES, 0);
        buf
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != TIP_BYTES {
            return None;
        }
        let (statement, tail) = bytes.split_at(STATEMENT_BYTES);
        let len = u32::from_le_bytes(tail[..4].try_into().ok()?) as usize;
        let (proof, padding) = tail[4..].split_at_checked(len)?;
        if len == 0 || padding.iter().any(|&x| x != 0) {
            return None;
        }
        let receipt = Self {
            statement: statement.to_vec(),
            proof: proof.to_vec(),
        };
        receipt.boundaries()?;
        Some(receipt)
    }

    pub(super) fn boundaries(&self) -> Option<([Segment; 2], [Digest; 2], Digest)> {
        let (public, rest) = self.statement.split_at_checked(80)?;
        let rest = rest
            .strip_prefix(b"SPLIFF-APP\x01")?
            .strip_prefix(&(NAME.len() as u32).to_le_bytes())?
            .strip_prefix(NAME.as_bytes())?
            .strip_prefix(&96u64.to_le_bytes())?
            .strip_suffix(&2u64.to_le_bytes())?;
        let (ids, extra) = rest.split_at_checked(64)?;
        let ids: [Digest; 2] = ids.as_chunks::<32>().0.try_into().ok()?;
        let image: Digest = extra.try_into().ok()?;
        let words = |i: usize| u64::from_le_bytes(public[8 * i..8 * i + 8].try_into().unwrap());
        let [a, b] = [0, 5].map(|i| Segment {
            start: State {
                debit: words(i),
                credit: words(i + 1),
            },
            end: State {
                debit: words(i + 2),
                credit: words(i + 3),
            },
            steps: words(i + 4),
        });
        if a.end != b.start
            || b.steps == 0
            || (a.steps == 0) != (ids[0] == NONE)
            || (a.steps == 0) != (image == NONE)
            || (ids[1] == NONE && b.steps != 1)
            || (a.steps == 0 && ids[1] != NONE)
        {
            return None;
        }
        Some(([a, b], ids, image))
    }

    pub(super) fn check(
        &self,
        vk: &VerifierKey,
        profile: TerminalProfile,
        start: State,
        end: State,
        steps: u64,
        summary: Option<&mut OpeningSummary>,
    ) -> Option<()> {
        let ([a, b], _, _) = self.boundaries()?;
        (a.start == start && b.end == end && a.steps.checked_add(b.steps)? == steps)
            .then_some(())?;
        vk.verify_pair(&self.statement, &self.proof, profile, summary)
            .then_some(())
    }
}

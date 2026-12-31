//! Full-width integer MoE receipts live in [`qwen4`]. The direct-opening
//! demo below is a small finite-state fixture for regression tests.
//!
//! The checkpoint has eight input IDs. This allows an exact factorization:
//! if D contains one column per possible input, epoch p is D P_p where
//! P_p is the public one-hot selection matrix. We commit D once, including
//! all intermediate bits, before the first selection. Each epoch root
//! binds this masked commitment, its predecessor and the ordered selections.
//! Gram, Bin1 and Z are implicit functions of this opening. No clear Gram,
//! activation digest, routing decision or unblinded column goes on the wire.
//!
//! The direct sumcheck proves bitness and routing on D itself. The verifier
//! pushes the epoch masks through P_p and checks the final projection on
//! exactly these columns. Only public IDs and epoch boundaries grow with T.
//! As in the fixed-layout closing argument in Spliff.CoInference, V is
//! disclosed. Hiding covers the trace relative to these public values.
//! This specialization does not handle arbitrary hidden KV state or prove
//! inference of an entire GGUF language model.
use crate::Result;
use spliff_core::{
    field::{add60, inner60, signed60, slots60},
    Ring60, SpliffProof, TableFoldSummary, TerminalProfile, Transcript, E4, P60, PM60_RANK,
};
use spliff_prover::{direct_bits::DirectBits, pcs::E4Sink};
use spliff_verify::{
    links::fold::{alpha, TAU},
    pcs::E4Cursor,
    sumcheck,
    tensor_bin1::{eq_e4, TensorBin1},
    terminal,
};
use std::time::{Duration, Instant};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

pub mod dense;
pub mod qwen4;
mod device;
mod model;
mod relation;
use model::*;
pub use model::{
    Checkpoint, LayerTrace, ModelCommitment, PrecommittedWeightBank, TokenTraceStep, EXPERTS,
    TOP_K, VOCAB, WIDTH,
};
use relation::Layout;

pub const EPOCH_SIZE: usize = 1024;
pub const MAX_TOKENS: usize = 65536;
pub const MAX_RECEIPT: usize = 90 * 1024;
const MAGIC: &[u8; 8] = b"SCILOG01";
type Mask = [[i32; TAU]; VOCAB];
type Batch = [[E4; TAU]; VOCAB];

#[derive(Clone, Debug)]
pub struct EpochSummary {
    pub index: usize,
    pub tokens: usize,
    pub commitment: [u8; 32],
    pub elapsed: Duration,
    pub buffer_bytes: usize,
}

pub struct CoInferenceReceipt {
    pub statement: Vec<u8>,
    pub receipt_bytes: Vec<u8>,
}

fn log_header(vk: &ModelCommitment) -> Vec<u8> {
    let mut log = MAGIC.to_vec();
    log.extend(vk.digest());
    log
}

fn selector(input: u8, output: u8) -> u8 {
    0x80 | input | output << 3
}

/// Construct the expected public statement without the prover or weights.
/// Each slice contains one sealed epoch of (input, output) token IDs.
/// Include automatic 1,024-token boundaries as well as explicit pauses.
/// The verifier binds exactly these ordered pairs. Callers decide which
/// inputs are prompts and where an output must feed the next step.
pub fn encode_statement(vk: &ModelCommitment, epochs: &[&[(u8, u8)]]) -> Result<Vec<u8>> {
    if epochs.is_empty() {
        return Err("empty session".into());
    }
    let mut log = log_header(vk);
    let mut tokens = 0;
    for &pairs in epochs {
        if !(1..=EPOCH_SIZE).contains(&pairs.len()) || tokens + pairs.len() > MAX_TOKENS {
            return Err("invalid epoch length".into());
        }
        log.extend((pairs.len() as u16).to_le_bytes());
        for &(input, output) in pairs {
            if usize::from(input.max(output)) >= VOCAB {
                return Err("token outside vocabulary".into());
            }
            log.push(selector(input, output));
        }
        tokens += pairs.len();
    }
    Ok(log)
}

fn begin(vk: &ModelCommitment, profile: TerminalProfile, root: &[Ring60]) -> Transcript {
    let mut tr = Transcript::new(
        &blake3::derive_key("spliff/co-inference/v1", MAGIC),
        &vk.digest(),
    );
    tr.absorb_u64(profile as u64);
    tr.absorb_rings(b"co/basis", root);
    tr
}

// Each selector byte packs the public input and output IDs. Epoch lengths
// are framed on the wire so that explicit pauses survive serialization.
fn epoch(
    tr: &mut Transcript,
    ids: &[u8],
    bits: usize,
    project: bool,
) -> (
    [u8; 32],
    Mask,
    Option<(TensorBin1, Vec<spliff_prover::stage1::FoldRow>)>,
) {
    tr.absorb_bytes(b"co/select", ids);
    let root = tr.squeeze_digest(b"co/u-c");
    let mut local = tr.clone();
    // TensorBin1 consumes exactly this one squeeze. The verifier uses
    // direct bit equations and never needs to expand the tensor.
    let j = if project {
        TensorBin1::new(&mut local, bits.next_power_of_two().ilog2() as usize)
    } else {
        local.squeeze_digest(b"tensor-bin1/v3");
        None
    };
    let mut f = [[0; TAU]; VOCAB];
    let weights = alpha(&mut local, ids.len());
    for (&id, &a) in ids.iter().zip(&weights) {
        for (s, v) in f[(id & 7) as usize].iter_mut().zip(a) {
            *s += i32::from(v);
        }
    }
    tr.absorb_bytes(b"co/fold", &local.squeeze_digest(b"co/end"));
    (root, f, j.map(|j| (j, weights)))
}

fn fold_selectors(batch: &mut Batch, f: &Mask, power: E4) {
    for (dst, src) in batch.iter_mut().zip(f) {
        for (b, &a) in dst.iter_mut().zip(src) {
            *b = b.add(power.scale(signed60(a.into())));
        }
    }
}

fn challenges(tr: &mut Transcript, stmt: &[u8], rows: usize) -> (E4, Vec<E4>) {
    tr.absorb_bytes(b"co/log", blake3::hash(stmt).as_bytes());
    let gamma = tr.draw_e4(b"co/gamma");
    let r: Vec<_> = (0..rows.next_power_of_two().ilog2())
        .map(|_| tr.draw_e4(b"co/r"))
        .collect();
    let mut eq = eq_e4(&r);
    eq.truncate(rows);
    (gamma, eq)
}

fn project_weights(weights: &[i16], eq: &[E4]) -> Vec<E4> {
    let mut v = vec![E4::ZERO; eq.len() / Y * X];
    for (row, (&r, w)) in eq.iter().zip(weights.chunks_exact(WIDTH)).enumerate() {
        let off = row / Y * X + x_start(row % Y);
        for (z, &a) in v[off..].iter_mut().zip(w) {
            *z = z.add(r.scale(signed60(a.into())));
        }
    }
    v
}

pub struct CoInferenceSession {
    engine: Option<Box<dyn spliff_prover::FusedTableEngine>>,
    vk: ModelCommitment,
    profile: TerminalProfile,
    basis: Zeroizing<Vec<u64>>,
    traces: Vec<TokenTraceStep>,
    layout: Layout,
    opening: DirectBits,
    columns: [Option<Zeroizing<Vec<Ring60>>>; VOCAB],
    planes: Zeroizing<Vec<[u64; EPOCH_SIZE / 64]>>,
    ids: [u8; EPOCH_SIZE],
    len: usize,
    sealed: usize,
    epochs: usize,
    last: Option<EpochSummary>,
    statement: Vec<u8>,
    tr: Transcript,
}

impl CoInferenceSession {
    pub fn new(bank: &dyn PrecommittedWeightBank, profile: TerminalProfile) -> Result<Self> {
        if !supported(profile) {
            return Err("unsupported terminal profile".into());
        }
        let vk = bank.model_vk().clone();
        if bank.weights().len() != vk.layers * WEIGHTS {
            return Err("wrong weight count".into());
        }
        let layout = Layout::new(&vk);
        let mut basis = Zeroizing::new(vec![0; layout.offset(VOCAB) / 64]);
        basis[..layout.weight_words].copy_from_slice(&weight_bits(vk.bits, bank.weights())?);
        let mut traces = Vec::with_capacity(VOCAB);
        for i in 0..VOCAB {
            let step = evaluate(bank, i as u8)?;
            layout.pack(&step, &mut basis[layout.offset(i) / 64..][..layout.words]);
            traces.push(step);
        }
        let opening = DirectBits::commit(vk.key(), &basis, profile, layout.rounds())
            .map_err(|e| format!("basis commitment: {e:?}"))?;
        let tr = begin(&vk, profile, opening.root());
        let planes = Zeroizing::new(vec![[0; EPOCH_SIZE / 64]; layout.words * 64]);
        let statement = log_header(&vk);
        Ok(Self {
            engine: None,
            vk,
            profile,
            basis,
            traces,
            layout,
            opening,
            columns: Default::default(),
            planes,
            ids: [0; EPOCH_SIZE],
            len: 0,
            sealed: 0,
            epochs: 0,
            last: None,
            statement,
            tr,
        })
    }

    pub fn tokens(&self) -> usize {
        self.sealed + self.len
    }
    pub fn sealed_tokens(&self) -> usize {
        self.sealed
    }
    pub fn last_epoch(&self) -> Option<&EpochSummary> {
        self.last.as_ref()
    }
    pub fn buffer_bytes(&self) -> usize {
        self.planes.len() * EPOCH_SIZE / 8 + self.ids.len()
    }

    fn row(&self, i: usize) -> &[u64] {
        &self.basis[self.layout.offset(i) / 64..][..self.layout.words]
    }

    /// Deposit the exact supplied transition. A repeated ID refers to
    /// the same private basis column, including the same PM60 key offset.
    pub fn push_token(&mut self, step: TokenTraceStep) -> Result<()> {
        let i = step.input_id as usize;
        if self.tokens() >= MAX_TOKENS || self.len == EPOCH_SIZE {
            return Err("session full".into());
        }
        if self.traces.get(i) != Some(&step) {
            return Err("invalid activation, projection, route or output ID".into());
        }
        if self.columns[i].is_none() {
            let key = self.vk.key();
            let stride = key.len() / PM60_RANK;
            let first = self.layout.offset(i) / 64;
            let slots = Zeroizing::new(
                self.row(i)
                    .iter()
                    .map(|w| slots60(&std::array::from_fn::<_, 64, _>(|b| ((w >> b) & 1) as i64)))
                    .collect::<Vec<_>>(),
            );
            self.columns[i] = Some(Zeroizing::new(
                (0..self.profile.rank())
                    .map(|k| inner60(&key[k * stride + first..][..slots.len()], &slots))
                    .collect(),
            ));
        }
        self.ids[self.len] = selector(step.input_id, step.output_id);
        self.len += 1;
        if self.len.is_multiple_of(64) {
            self.pack_last_word();
        }
        if self.len == EPOCH_SIZE {
            self.flush_epoch()?;
        }
        Ok(())
    }

    // A rollback within a tile can change any suffix. Rebuild that word
    // from the current public selectors, zeroing every lane past the tail.
    fn pack_last_word(&mut self) {
        let word = (self.len - 1) / 64;
        let ids = &self.ids[word * 64..self.len];
        let mut tile = [0; 64];
        for (k, planes) in self.planes.chunks_exact_mut(64).enumerate() {
            for (x, &id) in tile.iter_mut().zip(ids) {
                *x = self.basis[self.layout.offset((id & 7) as usize) / 64 + k];
            }
            tile[ids.len()..].fill(0);
            dense::transpose64(&mut tile);
            for (dst, &bits) in planes.iter_mut().zip(&tile) {
                dst[word] = bits;
            }
        }
        tile.zeroize();
    }

    /// The argument is an absolute prefix length. Stale bits lie outside
    /// the live span. They are overwritten on reuse or wiped at flush.
    pub fn rollback_to(&mut self, committed_tokens: usize) -> Result<()> {
        if !(self.sealed..=self.tokens()).contains(&committed_tokens) {
            return Err("cannot roll back a sealed epoch or extend the draft".into());
        }
        self.len = committed_tokens - self.sealed;
        Ok(())
    }

    pub fn flush_epoch(&mut self) -> Result<EpochSummary> {
        if self.len == 0 {
            return Err("empty epoch".into());
        }
        let start = Instant::now();
        if !self.len.is_multiple_of(64) {
            self.pack_last_word();
        }
        let mut tr = self.tr.clone();
        let ids = &self.ids[..self.len];
        let (commitment, f, j) = epoch(&mut tr, ids, self.planes.len(), true);
        let (j, weights) = j.ok_or("invalid Bin1 shape")?;
        self.check_epoch(&f, &j, &weights)?;
        self.statement.extend((self.len as u16).to_le_bytes());
        self.statement.extend(ids);
        self.tr = tr;
        self.sealed += self.len;
        self.epochs += 1;
        let tokens = self.len;
        self.len = 0;
        self.planes.as_flattened_mut().zeroize();
        self.ids.zeroize();
        let summary = EpochSummary {
            index: self.epochs - 1,
            tokens,
            commitment,
            elapsed: start.elapsed(),
            buffer_bytes: self.buffer_bytes(),
        };
        self.last = Some(summary.clone());
        Ok(summary)
    }

    pub fn seal(
        mut self,
        weights: &dyn PrecommittedWeightBank,
        profile: TerminalProfile,
    ) -> Result<CoInferenceReceipt> {
        if profile != self.profile
            || weights.model_vk().digest() != self.vk.digest()
            || weights.weights().len() != self.vk.layers * WEIGHTS
            || *weight_bits(self.vk.bits, weights.weights())?
                != self.basis[..self.layout.weight_words]
        {
            return Err("model or terminal profile changed".into());
        }
        if self.len != 0 {
            self.flush_epoch()?;
        }
        if self.sealed == 0 {
            return Err("empty session".into());
        }
        let digest = self.tr.squeeze_digest(b"co/stages");
        let mut proof = SpliffProof {
            vk_digest: self.vk.digest(),
            statement_digest: *blake3::hash(&self.statement).as_bytes(),
            profile,
            columns: 1,
            tables: vec![table(self.sealed, self.epochs, digest)],
            root_commitment: self.opening.root().to_vec(),
            sumcheck_rounds: vec![],
            cascade_commitments: vec![],
            linear_tie_rings: [[0; 64]; 3],
            schnorr_digest: [0; 32],
            rice_response: vec![],
        };
        let log = Log::parse(&self.vk, &self.statement, &proof).ok_or("inconsistent epoch log")?;
        let v = project_weights(weights.weights(), &log.eq);
        self.check_collapse(&log, &v)?;
        let (sys, tr) = log.compile(&self.vk, &self.layout, &proof, &v);
        self.opening
            .open(self.vk.key(), &mut proof, &sys, tr)
            .map_err(|e| format!("co-inference opening: {e:?}"))?;
        proof.sumcheck_rounds.extend(E4Sink::from(v).finish());
        let bytes = proof.try_to_bytes().ok_or("invalid opening")?;
        if bytes.len() >= MAX_RECEIPT {
            return Err("receipt size limit".into());
        }
        Ok(CoInferenceReceipt {
            statement: self.statement,
            receipt_bytes: bytes,
        })
    }
}

fn table(tokens: usize, epochs: usize, digest: [u8; 32]) -> TableFoldSummary {
    TableFoldSummary {
        table_idx: 0,
        active_rows: tokens as u64,
        num_panels: epochs as u32,
        pack_rows: 1,
        stage1_digest: digest,
    }
}

fn supported(profile: TerminalProfile) -> bool {
    matches!(
        profile,
        TerminalProfile::CompactZk
            | TerminalProfile::ZeroAbortZk
            | TerminalProfile::StatisticalLhlZk
    )
}

struct Log {
    endpoints: [Option<u8>; VOCAB],
    batch: Batch,
    eq: Vec<E4>,
}

impl Log {
    fn parse(vk: &ModelCommitment, stmt: &[u8], proof: &SpliffProof) -> Option<Self> {
        let [summary] = proof.tables.as_slice() else {
            return None;
        };
        let mut rest = stmt.strip_prefix(MAGIC)?.strip_prefix(&vk.digest())?;
        let mut tr = begin(vk, proof.profile, &proof.root_commitment);
        let mut global = terminal::begin(proof);
        let (gamma, eq) = challenges(&mut global, stmt, vk.layers * Y);
        let mut endpoints = [None; VOCAB];
        let mut batch = [[E4::ZERO; TAU]; VOCAB];
        let mut power = E4::ONE;
        let mut epochs = 0;
        let mut tokens = 0;
        while !rest.is_empty() {
            let n = u16::from_le_bytes(rest.get(..2)?.try_into().ok()?) as usize;
            if !(1..=EPOCH_SIZE).contains(&n) || tokens + n > MAX_TOKENS {
                return None;
            }
            let (ids, next) = rest[2..].split_at_checked(n)?;
            for &id in ids {
                if id & 0xc0 != 0x80 {
                    return None;
                }
                let out = (id >> 3) & 7;
                if endpoints[(id & 7) as usize]
                    .replace(out)
                    .is_some_and(|x| x != out)
                {
                    return None;
                }
            }
            let (_, f, _) = epoch(&mut tr, ids, 0, false);
            fold_selectors(&mut batch, &f, power);
            power = power.mul(gamma);
            tokens += n;
            epochs += 1;
            rest = next;
        }
        if tokens == 0 || *summary != table(tokens, epochs, tr.squeeze_digest(b"co/stages")) {
            return None;
        }
        Some(Self {
            endpoints,
            batch,
            eq,
        })
    }

    fn compile(
        &self,
        vk: &ModelCommitment,
        layout: &Layout,
        proof: &SpliffProof,
        v: &[E4],
    ) -> (spliff_verify::relation::System, Transcript) {
        let mut sys = layout.base(&self.endpoints);
        let mut tr = terminal::begin(proof);
        tr.absorb_bytes(b"co/direct/v1", MAGIC);
        layout.bind(&mut sys, vk, &mut tr, &self.eq, v, &self.batch);
        (sys, tr)
    }
}

/// Verify using only the independently pinned public image, ordered public
/// token pairs (with pause boundaries), and one canonical SPLF60 receipt.
/// The application-specific table summary and V suffix are mandatory.
pub fn verify_co_inference(
    model_vk: &ModelCommitment,
    statement: &[u8],
    receipt_bytes: &[u8],
    profile: TerminalProfile,
) -> bool {
    let verify = || {
        if !supported(profile)
            || statement.len() > 40 + 3 * MAX_TOKENS
            || receipt_bytes.len() >= MAX_RECEIPT
        {
            return None;
        }
        let mut p = SpliffProof::from_bytes(receipt_bytes)?;
        if p.profile != profile
            || p.columns != 1
            || p.needs_replay()
            || !p.cascade_commitments.is_empty()
            || p.vk_digest != model_vk.digest()
            || p.statement_digest != *blake3::hash(statement).as_bytes()
        {
            return None;
        }
        let layout = Layout::new(model_vk);
        let n = layout.inputs.len();
        let prefix = p.sumcheck_rounds.len().checked_sub(n.div_ceil(4))?;
        let suffix = p.sumcheck_rounds.split_off(prefix);
        let mut reader = E4Cursor::new(&suffix);
        let v = (0..n)
            .map(|_| reader.next_e4())
            .collect::<Option<Vec<_>>>()?;
        reader.finish()?;
        let log = Log::parse(model_vk, statement, &p)?;
        let (sys, mut tr) = log.compile(model_vk, &layout, &p, &v);
        let (rows, rhs) = sumcheck::linear(&sys, &mut tr, &p)?;
        terminal::verify(model_vk.key(), &p, tr, &rows, rhs)
    };
    verify().is_some()
}

impl CoInferenceSession {
    // The terminal root covers each basis column once. Sum the corresponding
    // key intervals for live IDs only. A rolled-back ID contributes nothing.
    fn check_epoch(
        &self,
        f: &Mask,
        j: &TensorBin1,
        weights: &[spliff_prover::stage1::FoldRow],
    ) -> Result<()> {
        let device = self.engine.as_deref().filter(|_| self.len == EPOCH_SIZE);
        let mut positions = [[0u64; EPOCH_SIZE / 64]; VOCAB];
        let mut live = [false; VOCAB];
        for (t, &id) in self.ids[..self.len].iter().enumerate() {
            let i = (id & 7) as usize;
            positions[i][t / 64] |= 1 << (t % 64);
            live[i] = true;
        }
        let mut used = [false; spliff_verify::hop::MULTI / 64];
        let mut sum = Zeroizing::new(vec![[0; 64]; self.profile.rank()]);
        let mut gram = [[0i64; VOCAB]; VOCAB];
        let mut y = Zeroizing::new(vec![[0i32; spliff_verify::tensor_bin1::R]; VOCAB]);
        for i in 0..VOCAB {
            if !live[i] {
                continue;
            }
            let col = self.columns[i].as_ref().ok_or("missing stage image")?;
            for (a, &b) in sum.as_flattened_mut().iter_mut().zip(col.as_flattened()) {
                *a = add60(*a, b);
            }
            used[self.layout.offset(i) / 64..][..self.layout.words].fill(true);
            if device.is_some() {
                continue;
            }
            for k in 0..=i {
                if live[k] {
                    let g = self
                        .row(i)
                        .iter()
                        .zip(self.row(k))
                        .map(|(a, b)| i64::from((a & b).count_ones()))
                        .sum();
                    gram[i][k] = g;
                    gram[k][i] = g;
                }
            }
            y[i] = j.apply_bits(self.row(i), self.planes.len());
        }
        if !self
            .opening
            .matches_columns(self.vk.key(), &used[..self.basis.len()], &sum)
        {
            return Err("stage-one image mismatch".into());
        }
        if !self.layout.router_gram(&self.planes, self.len) {
            return Err("router cutoff Gram mismatch".into());
        }

        // Validate every deposited bit, then fold repeated columns together.
        // The last word's dead lanes may still contain speculative tokens.
        let pitch = self.len.div_ceil(64);
        let tail = u64::MAX >> ((64 - self.len % 64) % 64);
        let mut z = Zeroizing::new(vec![[0i32; TAU]; self.planes.len()]);
        for (wire, (planes, dst)) in self.planes.iter().zip(z.iter_mut()).enumerate() {
            let mut expected = [0u64; EPOCH_SIZE / 64];
            for i in 0..VOCAB {
                if !live[i] || self.row(i)[wire / 64] >> (wire % 64) & 1 == 0 {
                    continue;
                }
                for (a, &b) in expected.iter_mut().zip(&positions[i]).take(pitch) {
                    *a |= b;
                }
                for (a, b) in dst.iter_mut().zip(f[i]) {
                    *a += b;
                }
            }
            if planes[..pitch - 1] != expected[..pitch - 1]
                || planes[pitch - 1] & tail != expected[pitch - 1]
            {
                return Err("corrupted epoch bit plane".into());
            }
        }
        let prefix = if let Some(engine) = device {
            self.resident_epoch(engine, j, weights, &z, &mut gram, &mut y)?
        } else {
            0
        };
        for a in 0..TAU {
            let mut projected = 0i64;
            for i in 0..VOCAB {
                for k in 0..VOCAB {
                    projected += gram[i][k] * i64::from(f[i][a]) * i64::from(f[k][a]);
                }
            }
            if projected != z.iter().map(|r| i64::from(r[a]).pow(2)).sum::<i64>() {
                return Err("Gram projection mismatch".into());
            }
        }
        // Check J Z = Y_bin1 alpha on the compressed selector basis.
        for r in 0..spliff_verify::tensor_bin1::R {
            let mut lhs = [0i32; TAU];
            let mut rhs = [0i32; TAU];
            for (w, values) in z.iter().enumerate() {
                let sign = device::sign(j, r, prefix + w);
                if sign != 0 {
                    for (v, &x) in lhs.iter_mut().zip(values) {
                        *v += sign * x;
                    }
                }
            }
            for (row, coeff) in y.iter().zip(f) {
                for (v, &k) in rhs.iter_mut().zip(coeff) {
                    *v += k * row[r];
                }
            }
            if lhs != rhs {
                return Err("Bin1 projection mismatch".into());
            }
        }
        // Keep the exact signed X and Y fold in factored form D(P alpha).
        // It is recoverable from the public selectors, so no private epoch
        // log is required at seal.
        for word in self.layout.inputs.iter().chain(&self.layout.outputs) {
            let values = word.fold(&z);
            if values.iter().any(|v| v.unsigned_abs() >= P60 / 2) {
                return Err("integer fold overflow".into());
            }
        }
        gram.zeroize();
        Ok(())
    }

    fn check_collapse(&self, log: &Log, v: &[E4]) -> Result<()> {
        // D * sum_p gamma^p P_p alpha_p. Accumulate all 18 columns before
        // applying the single weight projection, even on a one-token tail.
        let fold = |words: &[relation::Word]| {
            let mut out = Zeroizing::new(vec![[E4::ZERO; TAU]; words.len()]);
            for (i, coeff) in log.batch.iter().enumerate() {
                for (dst, w) in out.iter_mut().zip(words) {
                    let x = signed60(w.signed(self.row(i)).into());
                    for (a, &c) in dst.iter_mut().zip(coeff) {
                        *a = a.add(c.scale(x));
                    }
                }
            }
            out
        };
        let x = fold(&self.layout.inputs);
        let y = fold(&self.layout.outputs);
        for a in 0..TAU {
            let lhs = E4::sum_products(v.iter().zip(x.iter()).map(|(&c, r)| (c, r[a])));
            let rhs = E4::sum_products(log.eq.iter().zip(y.iter()).map(|(&c, r)| (c, r[a])));
            if lhs != rhs {
                return Err("two-sided projection mismatch".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

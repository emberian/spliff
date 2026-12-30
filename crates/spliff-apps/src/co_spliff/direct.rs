use super::*;
use spliff_core::{
    codec::{
        centered, compress_root, expand_root, high_bits, mod4_label, pack_hint, pack_lift, use_hint,
    },
    rice_pack,
    wire::{direct_size_limit, TIES},
    SpliffProof, TableFoldSummary, TerminalProfile,
};
use spliff_verify::{
    hop::add_product,
    relation::{self, Equation, Form, System},
    sumcheck::{self, Rows, DIGITS, MASK_RINGS, PAD_START},
    terminal, VerifierKey,
};
const PROFILE: TerminalProfile = TerminalProfile::StatisticalLhlZk72;
const RANK: usize = PROFILE.rank();
const K: u32 = PROFILE.rice(1);

pub struct Receipt {
    pub proof: Vec<u8>,
    pub traffic: Traffic,
    pub row_rounds: usize,
}

#[derive(Default, Copy, Clone)]
struct Row {
    l: Slot8,
    r: Slot8,
    o: Slot8,
}

impl Row {
    fn fold(self, b: Self, t: Slot8) -> Self {
        let f = |x: Slot8, y: Slot8| x.add(t.mul(y.sub(x)));
        Self {
            l: f(self.l, b.l),
            r: f(self.r, b.r),
            o: f(self.o, b.o),
        }
    }
}

fn contribution([a, b]: Pair<Row>) -> Slot8 {
    a.l.mul(a.r).add(a.l.mul(b.r)).add(b.l.mul(a.r)).sub(a.o)
}

fn pad(src: &[i64]) -> Slot8 {
    Slot8(array::from_fn(|j| {
        DIGITS
            .iter()
            .zip(&src[j * DIGITS.len()..])
            .fold(0, |v, (&d, &x)| add60(v, mul60(d, signed60(x.into()))))
    }))
}

fn short(bytes: &[u8]) -> impl Iterator<Item = i64> + '_ {
    bytes
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&[a, b, c]| i64::from(u32::from_le_bytes([a, b, c & 3, 0])) - (1 << 17))
}

struct Prover {
    state: PartyState,
    data: Pair<Vec<i64>>,
    x: Vec<Ring60>,
    y: Vec<Ring60>,
    pads: Vec<Slot8>,
    endpoints: Pair<Pair<Slot8>>,
    table: Vec<Pair<Row>>,
    prefix: Slot8,
}

impl Prover {
    fn new(input: trace::Arithmetic, rounds: usize) -> Result<Self> {
        let trace::Arithmetic { mut state, x: data } = input;
        let mut x = data[0].clone();
        x.resize(x.len().next_multiple_of(PM60_D), 0);
        let start = x.len();
        let bank = sumcheck::bank_width(PROFILE, rounds, false);
        let extra = (bank + RANK) * PM60_D;
        // Fresh independent 18-bit contributions. Only the dedicated
        // dummy row ring needs replication for the local cross products.
        let mut coins = vec![0; 3 * (extra + start + extra)];
        entropy(&mut coins)?;
        let (salt, mask) = coins.split_at(3 * extra);
        x.extend(short(salt));
        for j in 0..MASK_RINGS {
            x[start + j * PM60_D] = 0;
        }
        let pad_start = start + PAD_START;
        let dummy = pad_start + rounds * PM60_D;
        let pads = x[pad_start..dummy]
            .chunks_exact(PM60_D / 2)
            .map(pad)
            .collect();
        let pair = state
            .random(3 * PM60_D)
            .map(|b| short(&b).collect::<Vec<_>>());
        x[dummy..dummy + PM60_D].copy_from_slice(&pair[0]);
        let endpoints = pair.map(|v| [pad(&v), pad(&v[PM60_D / 2..])]);
        let rings = |v: &[i64]| v.chunks_exact(PM60_D).map(slots60).collect();
        Ok(Self {
            state,
            data,
            x: rings(&x),
            y: rings(&short(mask).collect::<Vec<_>>()),
            pads,
            endpoints,
            table: vec![],
            prefix: Slot8::ZERO,
        })
    }

    fn commit(&mut self, vk: &VerifierKey) -> Result<Vec<u8>> {
        let mut images = Vec::with_capacity(2 * RANK);
        for v in [&self.x, &self.y] {
            images.extend(vk.terminal_key_slots.map(v, RANK).ok_or("terminal width")?);
        }
        Ok(self.state.masked(images.as_flattened().iter().copied()))
    }

    fn prepare(&mut self, sys: &System, gamma: Slot8, n: usize) {
        let mut power = Slot8::ONE;
        self.table = vec![[Row::default(); 2]; n];
        for (dst, Equation(l, r, o)) in self.table.iter_mut().zip(&sys.equations) {
            for (h, v) in dst.iter_mut().enumerate() {
                // Constants belong to component zero exactly once.
                let eval = |f: &Form| {
                    let a = f.eval(&self.data[h]);
                    if (self.state.id + h).is_multiple_of(3) {
                        a
                    } else {
                        sub60(a, f.constant)
                    }
                };
                *v = Row {
                    l: power.scale(eval(l)),
                    r: Slot8::from_scalar(eval(r)),
                    o: power.scale(eval(o)),
                };
            }
            power = power.mul(gamma);
        }
        for h in 0..2 {
            self.table[n - 2][h].l = self.endpoints[h][0];
            self.table[n - 1][h].r = self.endpoints[h][1];
        }
    }

    fn libra(&self, i: usize, t: Slot8) -> Slot8 {
        let [a, b] = sumcheck::basis(t);
        self.prefix
            .scale(P60.div_ceil(2))
            .add(a.mul(self.pads[2 * i]))
            .add(b.mul(self.pads[2 * i + 1]))
    }

    fn round(&mut self, i: usize) -> Vec<u8> {
        let mut evaluations = [0, 1, 2].map(|t| self.libra(i, Slot8::from_scalar(t)));
        for pair in self.table.chunks_exact(2) {
            let [a, b] = [pair[0], pair[1]];
            let two = array::from_fn(|h| {
                let extrapolate = |x: Slot8, y: Slot8| y.add(y).sub(x);
                Row {
                    l: extrapolate(a[h].l, b[h].l),
                    r: extrapolate(a[h].r, b[h].r),
                    o: extrapolate(a[h].o, b[h].o),
                }
            });
            for (v, term) in evaluations.iter_mut().zip([a, b, two]) {
                *v = v.add(contribution(term));
            }
        }
        let words = evaluations.map(|s| s.0);
        self.state.masked(words.as_flattened().iter().copied())
    }

    fn bind(&mut self, i: usize, t: Slot8) {
        self.prefix = self.libra(i, t);
        let half = self.table.len() / 2;
        for j in 0..half {
            self.table[j] =
                array::from_fn(|h| self.table[2 * j][h].fold(self.table[2 * j + 1][h], t));
        }
        self.table.truncate(half);
    }

    fn finish(&mut self) -> Vec<u8> {
        let a = self.table[0][0];
        self.state
            .masked([a.l.0, a.r.0].as_flattened().iter().copied())
    }

    fn ties(&mut self, rows: &Rows) -> Vec<u8> {
        let images =
            [&self.x, &self.y].map(|v| rows.each_ref().map(|row| inner60(row, &v[..row.len()])));
        self.state
            .masked(images.as_flattened().as_flattened().iter().copied())
    }

    fn respond(&mut self, c: &Ring60) -> Vec<u8> {
        let z: Vec<_> = self
            .x
            .iter()
            .zip(&self.y)
            .take(self.x.len() - RANK)
            .map(|(x, y)| add_product(y, c, x))
            .collect();
        self.state.masked(z.as_flattened().iter().copied())
    }
}

fn sumcheck_rounds(
    parties: &mut Three<Prover>,
    sys: &System,
    proof: &mut SpliffProof,
    channel: &mut ChannelStats,
    n: usize,
) -> Result<()> {
    let mut tr = terminal::begin(proof);
    let gamma = tr.draw_slot8(b"rows");
    for p in &mut *parties {
        p.prepare(sys, gamma, n);
    }
    let mut claim = Slot8::ZERO;
    for i in 0..n.ilog2() as usize {
        let values = open(channel, parties.each_mut().map(|p| p.round(i)));
        let [zero, one, two] = array::from_fn(|j| Slot8(values.as_chunks::<8>().0[j]));
        if zero.add(one) != claim {
            return Err("inconsistent shared row claim".into());
        }
        // The wire format omits the checked middle evaluation.
        proof.sumcheck_rounds.push((zero, two));
        let r = sumcheck::challenge(&mut tr, zero, two);
        claim = sumcheck::next(claim, zero, two, r);
        for p in &mut *parties {
            p.bind(i, r);
        }
    }
    let final_values = open(channel, parties.each_mut().map(Prover::finish));
    let ab = final_values.as_chunks::<8>().0;
    proof.sumcheck_rounds.push((Slot8(ab[0]), Slot8(ab[1])));
    Ok(())
}

fn opening(
    vk: &VerifierKey,
    parties: &mut Three<Prover>,
    sys: &System,
    proof: &mut SpliffProof,
    channel: &mut ChannelStats,
    high: &[Ring60],
) -> Result<()> {
    let mut tr = terminal::begin(proof);
    let (rows, rhs) = sumcheck::linear(sys, &mut tr, proof).ok_or("linear projection")?;
    let opened = open(channel, parties.each_mut().map(|p| p.ties(&rows)));
    let (ties, nonce_ties) = opened.as_chunks::<PM60_D>().0.split_at(TIES);
    proof.linear_tie_rings = ties.try_into()?;
    terminal::check_constants(&proof.linear_tie_rings, rhs).ok_or("invalid shared witness")?;
    tr.absorb_rings(b"linear", ties);
    proof.schnorr_digest = terminal::nonce(
        &tr.squeeze_digest(b"terminal"),
        high,
        nonce_ties.try_into()?,
    );
    // Least-magnitude signed representative. All lifts have l1 <= 128,
    // and pairing j with j+32 gives operator norm <= 32 sqrt(8).
    let lift = mod4_label(&proof.schnorr_digest).map(|x| if x >= 2 { x - 4 } else { x });
    if !terminal::profile_operator_bound(PROFILE, &lift) {
        return Err("challenge bound".into());
    }
    let c = slots60(&lift.map(i64::from));
    let mut z = open(channel, parties.each_mut().map(|p| p.respond(&c)));
    let roots: Vec<_> = proof.root_commitment.iter().map(expand_root).collect();
    let v = z.as_chunks_mut::<PM60_D>().0;
    let mut base = terminal::hint_base(vk, v, &roots, &c).ok_or("response width")?;
    for ring in v {
        transform_ring60(ring, true);
    }
    let z: Vec<_> = z.into_iter().map(centered).collect();
    let hint = pack_hint(&base, high, K + 2).ok_or("rounding hints")?;
    let carry = use_hint(&mut base, &hint, K + 2).ok_or("invalid carries")?;
    let norm = z
        .iter()
        .map(|&v| i128::from(v).pow(2) as u128)
        .sum::<u128>();
    if norm + carry > (2 * ((rows[0].len() + RANK) * PM60_D) as u128) << (2 * K)
        || z.iter().any(|v| v.unsigned_abs() > 12u64 << K)
    {
        return Err("response norm".into());
    }
    let mut bytes = pack_lift(PROFILE, &lift).ok_or("challenge lift")?;
    bytes.extend(hint);
    bytes.extend(rice_pack(&z, K).ok_or("Rice response")?);
    proof.rice_response = bytes;
    Ok(())
}

/// Standalone unlinked one-column proof. No input stream, reconstructed
/// assignment or single-prover entry point is available to these parties.
pub fn prove_rep3(vk: &VerifierKey, statement: &[u8], hints: Three<HintShare>) -> Result<Receipt> {
    let [t] = vk.srel.tables.as_slice() else {
        return Err("expected one table".into());
    };
    if spliff_verify::links::required(&vk.srel) {
        return Err("linked tables need a link transcript".into());
    }
    let tables = vec![TableFoldSummary {
        table_idx: 0,
        active_rows: hints[0].rows as u64,
        num_panels: 1,
        pack_rows: 1,
        stage1_digest: [0; 32],
    }];
    let (sys, _) = relation::compile_packed(&vk.srel, &tables, statement)
        .ok_or("invalid or oversized direct relation")?;
    let n = (sys.equations.len() + 2).next_power_of_two();
    let rounds = n.ilog2() as usize;
    let width = sys.coords.div_ceil(PM60_D) + sumcheck::bank_width(PROFILE, rounds, false);
    // Worst-case ZigZag quotient 1. The challenge times root rounding
    // plus the identity response is less than half a carry bin.
    let max_size = 76
        + 48
        + 336 * RANK
        + 4
        + 120 * (rounds + 1)
        + 480 * TIES
        + 32
        + 4
        + 32
        + 8 * RANK
        + 2
        + width * PM60_D * (K as usize + 2) / 8;
    if max_size >= direct_size_limit(1) {
        return Err("cannot guarantee one-column receipt size".into());
    }
    let mut traffic = Traffic::default();
    let binary = trace::evaluate(t, statement, hints, &mut traffic)?;
    let arithmetic = trace::convert(binary, sys.coords, &mut traffic);
    let [a, b, c] = arithmetic.map(|p| Prover::new(p, rounds));
    let mut parties = [a?, b?, c?];
    let channel = &mut traffic.proof;
    let [a, b, c] = parties.each_mut().map(|p| p.commit(vk));
    let images = open(channel, [a?, b?, c?]);
    let (t, w) = images.as_chunks::<PM60_D>().0.split_at(RANK);
    let high: Vec<_> = w
        .iter()
        .copied()
        .map(|mut row| {
            transform_ring60(&mut row, true);
            row.map(|v| high_bits(v, K + 2))
        })
        .collect();
    let mut proof = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest: *blake3::hash(statement).as_bytes(),
        continuation: None,
        profile: PROFILE,
        columns: 1,
        tables,
        root_commitment: t.iter().copied().map(compress_root).collect(),
        sumcheck_rounds: vec![],
        cascade_commitments: vec![],
        linear_tie_rings: [[0; PM60_D]; TIES],
        schnorr_digest: [0; 32],
        rice_response: vec![],
    };
    sumcheck_rounds(&mut parties, &sys, &mut proof, channel, n)?;
    opening(vk, &mut parties, &sys, &mut proof, channel, &high)?;
    let proof = proof.to_bytes();
    if proof.len() > max_size || !vk.verify(statement, &proof) {
        return Err("standard verifier rejected co-SPLIFF receipt".into());
    }
    Ok(Receipt {
        proof,
        traffic,
        row_rounds: rounds,
    })
}

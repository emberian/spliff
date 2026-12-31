use super::*;
use rayon::prelude::*;
use ruint::aliases::U256;

pub(super) use crate::public_table;

#[derive(Clone, Copy)]
pub enum Asset {
    Weth9,
    Spl,
}
#[derive(Clone, Copy)]
pub struct Transfer {
    pub debit: U256,
    pub credit: U256,
    pub amount: U256,
}

/// Independent debit and credit balances. The caller identifies the accounts
/// and checks that they are distinct. All five balance words are public,
/// and the carries between 32-bit limbs are private. An overflow cannot
/// be certified as conservation, even for a wrapping ERC20.
pub fn transfers(asset: Asset, rows: Vec<Transfer>) -> Result<Witness> {
    if rows.is_empty() {
        return Err("empty transfer batch".into());
    }
    let mut w = Witness::new("semvm", &[]);
    transfer_table(&mut w, asset, rows)?;
    Ok(w)
}

fn transfer_table(w: &mut Witness, asset: Asset, rows: Vec<Transfer>) -> Result<()> {
    let (name, n) = match asset {
        Asset::Weth9 => ("weth9_conservation", 32),
        Asset::Spl => ("spl_transfer_checked", 8),
    };
    let width = 8 * n;
    let limbs = width / 32;
    let mut t = public_table(name, 5 * width, 2 * (limbs - 1));
    // Group four bytes per V8 equation. The top limb has no outgoing
    // carry, so equality holds over the integers at both endpoints.
    for (side, x, z) in [(0, 0, 2), (1, 3, 4)] {
        let carry = 2 + 5 * width + side * (limbs - 1);
        for i in 0..limbs {
            let mut eq = Port::default();
            for (word, sign) in [(x, 1), (1, 1), (z, -1)] {
                eq.word(2 + word * width + 32 * i, 32, sign);
            }
            if i > 0 {
                eq.add(carry + i - 1, 1);
            }
            if i + 1 < limbs {
                eq.add(carry + i, -(1i64 << 32));
            }
            eq.check(&mut t);
        }
    }
    let bits = rows
        .len()
        .checked_mul(5 * width as usize)
        .ok_or("transfer batch size")?;
    let mut public = vec![0; bits / 8];
    // Both carry vectors fit in one word. Compute them from the
    // checked public operands and keep only that word for later batches.
    let mut carries = Zeroizing::new(vec![0u64; rows.len()]);
    let bytes = n as usize;
    rows.par_iter()
        .zip_eq(public.par_chunks_exact_mut(5 * bytes))
        .zip_eq(carries.par_iter_mut())
        .with_min_len(256)
        .try_for_each(|((&record, out), carry)| -> Result<()> {
            let Transfer {
                debit,
                credit,
                amount,
            } = record;
            let after = debit.checked_sub(amount).ok_or("insufficient funds")?;
            let received = credit.checked_add(amount).ok_or("credit overflow")?;
            let values = [after, amount, debit, credit, received];
            for (dest, v) in out.chunks_exact_mut(bytes).zip(values) {
                if v.bit_len() > width as usize {
                    return Err("SPL amount exceeds u64".into());
                }
                dest.copy_from_slice(&v.to_le_bytes::<32>()[..bytes]);
            }
            let amount = &out[bytes..2 * bytes];
            for (side, offset) in [0, 3 * bytes].into_iter().enumerate() {
                let mut c = 0u64;
                for i in 0..limbs as usize - 1 {
                    let limb = |buf: &[u8]| {
                        u64::from(u32::from_le_bytes(buf[4 * i..][..4].try_into().unwrap()))
                    };
                    c = (limb(&out[offset..]) + limb(amount) + c) >> 32;
                    *carry |= c << (side * (limbs as usize - 1) + i);
                }
            }
            Ok(())
        })?;
    w.prepacked_table(t, rows.len(), public, carries);
    Ok(())
}

fn transfer_fixture(n: usize, asset: Asset) -> Vec<Transfer> {
    (0..n)
        .map(|i| {
            let balance = match asset {
                Asset::Weth9 => U256::ONE << 192usize,
                Asset::Spl => U256::from(1_000_000),
            };
            Transfer {
                debit: balance + U256::from(i),
                credit: U256::from(10000 + i),
                amount: U256::from(i % 1000 + 1),
            }
        })
        .collect()
}

// The streamed contract is a deterministic, public arithmetic example.
// Use Custody for actual random PM60 sharings. Here W=(x,y), A_blk=(1,1),
// A_mask=1, J_blk=(1,-1). Every worker's C and Y are public ties.
const FIELD_BITS: usize = 60;
const LIMB: i64 = 1 << 30;
const SLACK: usize = 15;
const _: () = assert!(P60 == (1 << FIELD_BITS) - 399);

// A 60-bit word is >= P60 exactly when the top 51 bits are all ones
// and the low nine bits are >= 113. Count each missing high bit as 512.
// 0 <= 512 * missing + 112 - low <= 26224 fits a 15-bit slack.
fn canonical(t: &mut TableSpec, index: usize, slack: u32) {
    let base = 2 + (FIELD_BITS * index) as u32;
    let mut eq = Port::default();
    eq.add(1, 51 * 512 + 112);
    eq.word(base, 9, -1);
    for bit in 9..60 {
        eq.add(base + bit, -512);
    }
    eq.word(slack, SLACK as u32, -1);
    eq.check(t);
}

fn slack(v: u64) -> u64 {
    512 * (51 - u64::from((v >> 9).count_ones())) + 112 - (v & 511)
}

// Each sign of (X-1)^d has weight D = 2^(d-1), d <= 8. Including
// the optional canonical output gives -D <= quotient < D. The carry
// can range from -D-1 to D because of the 399*quotient correction.
// For sums of two or three residues the quotient is in 0..arity and
// the carry in 0..=arity. Both limb residuals stay below 2^40.
struct FieldEquation {
    terms: Vec<(usize, i64)>,
    output: Option<usize>,
    order: usize,
}

impl FieldEquation {
    fn add(inputs: &[usize], out: usize) -> Self {
        assert!(matches!(inputs.len(), 2 | 3));
        Self {
            terms: inputs.iter().map(|&i| (i, 1)).collect(),
            output: Some(out),
            order: 0,
        }
    }

    fn widths(&self) -> [usize; 2] {
        if self.order == 0 {
            [self.terms.len() - 1, 2]
        } else {
            [self.order, self.order + 1]
        }
    }

    fn aux(&self) -> usize {
        self.widths().into_iter().sum()
    }

    fn constrain(&self, t: &mut TableSpec, q: u32) {
        let mut lo = Port::default();
        let mut hi = Port::default();
        for (index, c) in self
            .terms
            .iter()
            .copied()
            .chain(self.output.map(|i| (i, -1)))
        {
            let base = 2 + (index * FIELD_BITS) as u32;
            lo.word(base, 30, c);
            hi.word(base + 30, 30, c);
        }
        let [quotient, carry] = self.widths();
        let mut wire = q;
        for (bits, low, high) in [(quotient, 399, -LIMB), (carry, -LIMB, 1)] {
            for j in 0..bits {
                let sign = if self.order != 0 && j + 1 == bits {
                    -1
                } else {
                    1
                };
                lo.add(wire, (sign * low) << j);
                hi.add(wire, (sign * high) << j);
                wire += 1;
            }
        }
        lo.check(t);
        hi.check(t);
    }

    fn sum(&self, words: &[u64]) -> i128 {
        self.terms
            .iter()
            .map(|&(i, c)| i128::from(c) * i128::from(words[i]))
            .sum()
    }

    fn write(&self, words: &[u64], r: &mut Row) {
        let out = self.output.map_or(0, |i| words[i]);
        let total = self.sum(words) - i128::from(out);
        assert_eq!(signed60(total), 0);
        let q = (total / i128::from(P60)) as i64;
        let low = |v: u64| v as i64 & (LIMB - 1);
        let sum = self
            .terms
            .iter()
            .map(|&(i, c)| c * low(words[i]))
            .sum::<i64>();
        let carry = (sum - low(out) + 399 * q) / LIMB;
        for (value, bits) in [q, carry].into_iter().zip(self.widths()) {
            let bias = if self.order == 0 { 0 } else { 1 << (bits - 1) };
            assert!((0..1 << bits).contains(&(value + bias)));
            r.put(value as u64 & ((1 << bits) - 1), bits);
        }
    }
}

// Bind the scalar example to a public roster, independently of the
// witness writer. The image polynomials have degree < t. Their values
// at zero and t-1 other points uniquely fix BOTH images at every worker,
// even for errors that cancel in the Lagrange combination.
fn delegation_links(
    instances: usize,
    t: usize,
    factors: &[(u64, u64)],
) -> Result<HotwireLinkSpec> {
    use spliff_core::{
        field::{add60, mul60, sub60},
        srel::{Port, WireLink},
    };
    let port = |row: usize, word: usize| Port(0, row as u32, 2 + (word * FIELD_BITS) as u32);
    let mut bindings = Vec::new();
    bindings.try_reserve_exact(instances * (1 + 32 * t))?;
    for i in 0..instances {
        let mut x = i as u64;
        bindings.push(WireLink::Pin(port(16 * i, 0), 60, x));
        for hop in 0..16 {
            let row = 16 * i + hop;
            let idx = row as u64;
            let y = i as u64 + 1 + 13 * hop as u64;
            let c = add60(add60(x, y), idx + 41);
            let projection = sub60(x, y);
            let mut pin = |k: usize, c, y| {
                bindings.push(WireLink::Pin(port(row, 3 + 2 * k), 60, c));
                bindings.push(WireLink::Pin(port(row, 4 + 2 * k), 60, y));
            };
            pin(0, c, projection);
            for (j, &(sum, weighted)) in factors[..t - 1].iter().enumerate() {
                // Sum and difference of the public polynomial coefficients.
                let shift = add60(mul60(155 + 3 * idx, sum), mul60(3, weighted));
                pin(j + 1, add60(c, shift), sub60(projection, mul60(17, sum)));
            }
            x = add60(x, y);
        }
    }
    for hop in 0..15 {
        copy_rows(&mut bindings, port(hop, 2), port(hop + 1, 0), 60, instances, 16);
    }
    Ok(HotwireLinkSpec { regions: vec![], virtual_reads: vec![], bindings })
}

/// Check t-th forward differences at consecutive PM60 points, including
/// the constant at x=0. Each 16-hop chain uses deterministic example shares.
pub fn threshold_delegation(instances: usize, threshold: Threshold) -> Result<Witness> {
    use spliff_core::field::{add60, mul60, sub60};
    if !(1..=65536).contains(&instances) {
        return Err("contract batch must have 1..=65536 instances".into());
    }
    let (t, n) = (threshold.required(), threshold.custodians());
    if n > 524288 / (5 * (FIELD_BITS + SLACK)) {
        return Err("committee exceeds single-row SREL layout".into());
    }
    // Public x(0), y(0), z(0), then (C_i, Y_i) for i=0..N. Private x,y,m on
    // points 1..N, m(0), intermediate differences, slacks and carries.
    let public = 5 + 2 * n;
    let initial = public + 3 * n + 1;
    let word = move |line: usize, point: usize| {
        if point > 0 {
            public + 3 * (point - 1) + line
        } else if line == 2 {
            initial - 1
        } else {
            line
        }
    };
    let mut count = initial;
    let mut equations = vec![];
    for line in 0..3 {
        let mut points: Vec<_> = (0..=n).map(|k| word(line, k)).collect();
        for start in (0..t).step_by(8) {
            let order = (t - start).min(8);
            let mut coeffs = vec![1i64];
            for _ in 0..order {
                coeffs.push(0);
                for i in (1..coeffs.len()).rev() {
                    coeffs[i] = coeffs[i - 1] - coeffs[i];
                }
                coeffs[0] = -coeffs[0];
            }
            let mut next = vec![];
            for window in points.windows(order + 1) {
                let output = (start + order < t).then(|| {
                    next.push(count);
                    count += 1;
                    count - 1
                });
                let terms = window.iter().copied().zip(coeffs.iter().copied()).collect();
                equations.push(FieldEquation {
                    terms,
                    output,
                    order,
                });
            }
            if count * (FIELD_BITS + SLACK) > 524288 {
                return Err("differences exceed single-row SREL layout".into());
            }
            points = next;
        }
    }
    equations.push(FieldEquation::add(&[0, 1], 2));
    // Including point zero in the same degree constraints enforces
    // interpolation there for every t-subset, with no large field weights
    // in the integer matrix.
    for k in 0..=n {
        // Substitute z_i = x_i + y_i mod p directly into the commitment.
        let [x, y, m] = std::array::from_fn(|line| word(line, k));
        let c = 3 + 2 * k;
        equations.push(FieldEquation::add(&[x, y, m], c));
        equations.push(FieldEquation::add(&[y, c + 1], x));
    }
    let hints = (count - public) * FIELD_BITS
        + count * SLACK
        + equations.iter().map(FieldEquation::aux).sum::<usize>();
    let ties = (public * FIELD_BITS) as u32;
    spliff_core::b4::layout(2 + ties as usize + hints)
        .ok_or("committee exceeds B4 row capacity")?;
    let mut spec = public_table(&format!("threshold_pm60_{t}_of_{n}"), ties, hints as u32);
    let mut aux = 2 + (count * FIELD_BITS) as u32;
    for i in 0..count {
        canonical(&mut spec, i, aux);
        aux += SLACK as u32;
    }
    for equation in &equations {
        equation.constrain(&mut spec, aux);
        aux += equation.aux() as u32;
    }
    assert_eq!(aux, spec.num_wires);
    // The three coefficient bases are 29, 46 and 80, plus idx + 11*a.
    // Evaluate the two common polynomials once per roster position.
    let factors: Vec<_> = (1..=n)
        .map(|k| {
            let k = k as u64;
            let (mut sum, mut weighted) = (0, 0);
            for a in (1..t).rev() {
                sum = mul60(add60(sum, 1), k);
                weighted = mul60(add60(weighted, 11 * a as u64), k);
            }
            (sum, weighted)
        })
        .collect();
    let links = delegation_links(instances, t, &factors)?;
    let weights = threshold.interpolation(&(0..t).collect::<Vec<_>>())?;
    let fields = move |idx: usize, words: &mut [u64]| {
        let (i, hop) = ((idx / 16) as u64, (idx % 16) as u64);
        let x = i + hop * (i + 1) + 13 * hop * (hop.saturating_sub(1)) / 2;
        let y = i + 1 + 13 * hop;
        words[2] = add60(x, y);
        for (line, constant, offset) in [(0, x, 29), (1, y, 46), (2, idx as u64 + 41, 80)] {
            words[word(line, 0)] = constant;
            let base = offset + idx as u64;
            for (j, &(sum, weighted)) in factors.iter().enumerate() {
                words[word(line, j + 1)] = add60(add60(mul60(sum, base), weighted), constant);
            }
        }
        for k in 1..=n {
            let [x, y, m] = std::array::from_fn(|line| word(line, k));
            let c = 3 + 2 * k;
            words[c] = add60(add60(words[x], words[y]), words[m]);
            words[c + 1] = sub60(words[x], words[y]);
        }
        for j in [3, 4] {
            words[j] = weights.iter().enumerate().fold(0, |acc, (k, &lambda)| {
                add60(acc, mul60(lambda, words[j + 2 * (k + 1)]))
            });
        }
    };
    let emit = move |words: &mut [u64], r: &mut Row| {
        for eq in &equations {
            if let Some(i) = eq.output.filter(|&i| i >= initial) {
                words[i] = signed60(eq.sum(&words[..i]));
            }
        }
        for &v in &words[public..] {
            r.put(v, FIELD_BITS);
        }
        for &v in words.iter() {
            r.put(slack(v), SLACK);
        }
        for eq in &equations {
            eq.write(words, r);
        }
    };
    let mut domain = Vec::with_capacity(24);
    for x in [instances, t, n] {
        domain.extend((x as u64).to_le_bytes());
    }
    let stride = ties.div_ceil(32) as usize * 4;
    (instances * 16)
        .checked_mul(ties as usize)
        .ok_or("delegation public bit count")?;
    let bytes = (instances * 16)
        .checked_mul(stride)
        .ok_or("delegation batch size overflow")?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(bytes)?;
    rows.resize(bytes, 0u8);
    // Reuse the shares already evaluated for the public chain. Bound
    // retained memory for large committees and stream those by tile.
    let pitch = hints.div_ceil(64);
    let write_chain = |words: &mut Vec<u64>, i: usize, chain: &mut [u8], private: &mut [u64]| {
        for (hop, row) in chain.chunks_exact_mut(stride).enumerate() {
            fields(16 * i + hop, words);
            if !private.is_empty() {
                let data = &mut private[hop * pitch..][..pitch];
                let mut r = Row { data, pos: 0 };
                emit(words, &mut r);
                assert_eq!(r.pos, hints);
            }
            // Two 60-bit words occupy 15 bytes. The public count is odd.
            let (pairs, tail) = words[..public].as_chunks::<2>();
            for (dst, &[a, b]) in row.chunks_exact_mut(15).zip(pairs) {
                let both = u128::from(a) | (u128::from(b) << FIELD_BITS);
                dst.copy_from_slice(&both.to_le_bytes()[..15]);
            }
            row[pairs.len() * 15..][..8].copy_from_slice(&tail[0].to_le_bytes());
        }
    };
    let chains = rows.par_chunks_exact_mut(16 * stride).enumerate();
    let cache = (instances * 16)
        .checked_mul(pitch)
        .filter(|&n| n <= (64 << 20) / 8);
    let mut saved = cache.map(|len| Zeroizing::new(vec![0u64; len]));
    if let Some(data) = &mut saved {
        chains
            .zip_eq(data.par_chunks_exact_mut(16 * pitch))
            .for_each_init(
                || vec![0; count],
                |words, ((i, chain), dst)| write_chain(words, i, chain, dst),
            );
    } else {
        chains.for_each_init(
            || vec![0; initial],
            |words, (i, chain)| write_chain(words, i, chain, &mut []),
        );
    }
    let mut w = Witness::new("homomorphic-delegation", &domain);
    w.srel.hotwire = Some(links);
    if let Some(data) = saved {
        w.prepacked_table(spec, instances * 16, rows, data);
    } else {
        let source = Packed::new(instances * 16, &spec, move |out| {
            out.row_tiles(
                hints,
                || vec![0; count],
                |words, idx, r| {
                    fields(idx, words);
                    emit(words, r);
                },
            );
        });
        w.with_outputs(spec, source, Some(rows), 1);
    }
    Ok(w)
}

/// Contract batches. Shielded notes use fresh openings. n counts independent instances, including
/// n distinct 16-hop chains for the delegation workload.
pub fn contract(name: &str, n: usize) -> Result<Witness> {
    if !(1..=65536).contains(&n) {
        return Err("contract batch must have 1..=65536 instances".into());
    }
    let mut w = Witness::new(name, &(n as u64).to_le_bytes());
    match name {
        "sbpf-spl-transfer" | "sbpf-system-transfer" => {
            if n != 1 {
                return Err("one bank transition per sBPF receipt".into());
            }
            return crate::solana_slot::sbpf_vm::demo(name == "sbpf-spl-transfer");
        }
        "shielded-transfer" => return shielded::fixture(n),
        "semvm" | "weth9" | "spl" => {
            for asset in [Asset::Weth9, Asset::Spl] {
                if matches!((name, asset), ("weth9", Asset::Spl) | ("spl", Asset::Weth9)) {
                    continue;
                }
                transfer_table(&mut w, asset, transfer_fixture(n, asset))?;
            }
        }
        "certified-opt" | "auction" | "flow" => {
            if name != "flow" {
                optimization::batch(&mut w, n, false)?;
            }
            if name != "auction" {
                optimization::batch(&mut w, n, true)?;
            }
        }
        // Retain the original workload as the default CLI example.
        "homomorphic-delegation" => return threshold_delegation(n, Threshold::new(2, 3)?),
        "heterogeneous-dag" => dag::build(&mut w, n)?,
        _ => return Err("unknown contract".into()),
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pm60_canonical_boundary_and_double_carry() {
        let mut range = table("range", (FIELD_BITS + SLACK) as u32);
        canonical(&mut range, 0, 62);
        let bits = |value: u64, n: usize| (0..n).map(move |i| (value >> i) & 1 != 0);
        for value in [0, 511, P60 - 113, P60 - 1] {
            let h: Vec<_> = bits(value, FIELD_BITS)
                .chain(bits(slack(value), SLACK))
                .collect();
            assert!(range.check_forward_satisfies_matrix(&[], &h));
        }
        for value in P60..(1 << 60) {
            let h: Vec<_> = bits(value, FIELD_BITS).chain(bits(0, SLACK)).collect();
            assert!(!range.check_forward_satisfies_matrix(&[], &h));
        }

        let add = FieldEquation::add(&[0, 1], 2);
        let mut t = table("add", (3 * FIELD_BITS + add.aux()) as u32);
        add.constrain(&mut t, 182);
        let x = (1 << 59) + (1 << 30) - 1;
        let mut h: Vec<_> = [x, x, 2 * x - P60]
            .into_iter()
            .flat_map(|v| bits(v, FIELD_BITS))
            .chain(bits(1, 1))
            .chain(bits(2, 2))
            .collect();
        assert!(t.check_forward_satisfies_matrix(&[], &h));
        for i in 0..h.len() {
            h[i] ^= true;
            assert!(!t.check_forward_satisfies_matrix(&[], &h), "bit {i}");
            h[i] ^= true;
        }
    }

    #[test]
    fn threshold_rows_bind_each_response() -> Result<()> {
        for (t, n) in [
            (1, 1),
            (1, 4),
            (2, 3),
            (3, 5),
            (7, 11),
            (9, 12),
            (16, 24),
            (5, 5),
            (2, 257),
        ] {
            let w = threshold_delegation(1, Threshold::new(t, n)?)?;
            let table = &w.srel.tables[0];
            let mut public = vec![0; table.public_ties.div_ceil(32) as usize];
            let mut hints = vec![0; table.num_hints as usize];
            w.streams()[0].fill_batch(15, 1, &mut public, &mut hints);
            let mut p: Vec<_> = (0..table.public_ties as usize)
                .map(|i| public[i / 32] >> (i % 32) & 1 != 0)
                .collect();
            let h: Vec<_> = hints.iter().map(|&b| b != 0).collect();
            assert!(table.check_forward_satisfies_matrix(&p, &h));
            assert_eq!(p.len(), (5 + 2 * n) * FIELD_BITS);
            for k in 0..2 * (1 + n.min(24)) {
                let bit = (3 + k) * FIELD_BITS + k % FIELD_BITS;
                p[bit] ^= true;
                assert!(!table.check_forward_satisfies_matrix(&p, &h));
                p[bit] ^= true;
            }
        }
        Ok(())
    }

    #[test]
    fn delegation_rejects_unbound_response_and_broken_hop() -> Result<()> {
        use spliff_core::{srel::WireLink, PrivacyMode};
        use spliff_verify::VerifierKey;

        let w = threshold_delegation(1, Threshold::new(2, 3)?)?;
        let vk = VerifierKey::from_srel(w.srel.clone());
        let engine = spliff_cpu::CpuEngine::new();
        let proof = spliff_prover::try_prove_relation(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
        )
        .unwrap();
        assert!(vk.verify(&w.statement, &proof));

        // Construct the exact locally-consistent forged row on hop 0:
        // m' = (43; 133, 223, 313) => C' = (44; 231, 418, 605).
        let table = &w.srel.tables[0];
        let mut pwords = vec![0u32; table.public_ties.div_ceil(32) as usize];
        let mut hwords = vec![0u32; table.num_hints as usize];
        w.streams()[0].fill_batch(0, 1, &mut pwords, &mut hwords);
        let mut p: Vec<bool> = (0..table.public_ties as usize)
            .map(|i| pwords[i / 32] >> (i % 32) & 1 != 0)
            .collect();
        let mut h: Vec<bool> = hwords.iter().map(|&b| b != 0).collect();
        let write_bits = |bits: &mut [bool], offset: usize, val: u64, width: usize| {
            for j in 0..width {
                bits[offset + j] = (val >> j) & 1 != 0;
            }
        };
        let public = 5 + 2 * 3; // 11 public words: x0,y0,z0, C0,Y0, C1,Y1, C2,Y2, C3,Y3
        let count = public + 3 * 3 + 1; // 21 words total (m1=13, m2=16, m3=19, m0=20)
        // Update public C0=44 (word 3), C1=231 (word 5), C3=605 (word 9) and private m0..m3.
        for (word_idx, val) in [(3, 44u64), (5, 231), (9, 605)] {
            write_bits(&mut p, word_idx * FIELD_BITS, val, FIELD_BITS);
        }
        for (word_idx, val) in [(13, 133u64), (16, 223), (19, 313), (20, 43)] {
            write_bits(&mut h, (word_idx - public) * FIELD_BITS, val, FIELD_BITS);
        }
        let slack_base = (count - public) * FIELD_BITS;
        for (word_idx, val) in [
            (3, 44u64),
            (5, 231),
            (9, 605),
            (13, 133),
            (16, 223),
            (19, 313),
            (20, 43),
        ] {
            write_bits(&mut h, slack_base + word_idx * SLACK, slack(val), SLACK);
        }
        // Every local row equation still holds for the forged mask line!
        assert!(table.check_forward_satisfies_matrix(&p, &h));
        let row0 = table.checked_row(&p, &h).expect("locally valid forged row");
        // Key-side Pin links on C0 and C1 reject the forged worker responses.
        let hw = w.srel.hotwire.as_ref().expect("delegation hotwire links");
        let pin_violated = hw.bindings.iter().any(|link| match *link {
            WireLink::Pin(spliff_core::srel::Port(0, 0, base), bits, expected) => {
                let got: u64 = (0..bits as usize)
                    .map(|j| u64::from(row0[base as usize + j]) << j)
                    .sum();
                got != expected
            }
            _ => false,
        });
        assert!(pin_violated, "key Pin links must reject forged C'");
        // Key-side Copy links bind hop h's z(0) to hop h+1's x(0).
        let hop_linked = (0..15u32).all(|hop| {
            hw.bindings.iter().any(|link| {
                matches!(
                    *link,
                    WireLink::Copy(
                        spliff_core::srel::Port(0, r0, 122),
                        spliff_core::srel::Port(0, r1, 2),
                        60,
                    ) if r0 == hop && r1 == hop + 1
                )
            })
        });
        assert!(hop_linked, "key Copy links must bind all 15 hop transitions");
        // Real verifier rejects the forged public statement (C0/C1/C3 replaced).
        let mut forged_stmt = w.statement.clone();
        for (i, &bit) in p.iter().enumerate() {
            if bit {
                forged_stmt[i / 8] |= 1 << (i % 8);
            } else {
                forged_stmt[i / 8] &= !(1 << (i % 8));
            }
        }
        assert!(!crate::reprove::claim(
            &w.srel,
            &w.statement,
            &forged_stmt,
            &w.streams()
        ));
        Ok(())
    }

    fn products_hold(w: &Witness, id: usize, row: &[bool]) -> bool {
        use spliff_core::srel::WireLink;
        let read = |base: u32, len: u8| -> u64 {
            (0..len)
                .map(|j| u64::from(row[base as usize + j as usize]) << j)
                .sum()
        };
        w.srel
            .hotwire
            .iter()
            .flat_map(|hw| &hw.bindings)
            .all(|link| match *link {
                WireLink::Product {
                    table,
                    a,
                    b,
                    a_bits,
                    b_bits,
                    out,
                } if table as usize == id => {
                    read(a, a_bits) * read(b, b_bits) == read(out, a_bits + b_bits)
                }
                _ => true,
            })
    }

    #[test]
    fn contract_rows_bind_public_inputs_and_links() -> Result<()> {
        use spliff_core::srel::WireLink;
        for (name, tables) in [
            ("semvm", 2),
            ("certified-opt", 2),
            ("homomorphic-delegation", 1),
            ("heterogeneous-dag", 7),
        ] {
            let w = contract(name, 3)?;
            assert_eq!(w.srel.tables.len(), tables);
            for (id, (t, s)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
                if name == "homomorphic-delegation" {
                    assert_eq!(s.total_rows(), 48);
                }
                for i in 0..s.total_rows() {
                    let mut row = crate::tests::check_row(&w, id, i);
                    assert!(products_hold(&w, id, &row), "{} {i}", t.name);
                    // Primary inputs can legitimately select another execution.
                    // Private DAG edges are tested through the link transcript.
                    if t.public_ties == 0 || t.name == "sbpf_alu64" {
                        continue;
                    }
                    row[1 + t.public_ties as usize] ^= true;
                    assert!(!t.check_assignment(&row), "{} public mutation", t.name);
                }
            }
        }
        // A 65-bit total with a negative carry at the first byte boundary.
        let note = |value, id| Note {
            value,
            blinding: [id; 32],
        };
        let transfer = ShieldedJoin {
            inputs: [note(u64::MAX - 255, 1), note(512, 2)],
            outputs: [note(u64::MAX, 3), note(255, 4)],
            fee: 2,
        };
        let paths = [[([5; 32], false)], [([6; 32], true)]];
        let w = shielded_joins_with_paths(vec![(transfer, paths)])?;
        let t = &w.srel.tables[0];
        let mut row = crate::tests::check_row(&w, 0, 0);
        let links = &w.srel.hotwire.as_ref().unwrap().bindings;
        assert_eq!(links.len(), 20);
        assert!(products_hold(&w, 0, &row));
        let fee = 2 + 6 * 256;
        row[fee] ^= true;
        assert!(!t.check_assignment(&row));
        row[fee] ^= true;
        // Reverse both selectors together, keeping their sum equal to one.
        // Only the product checks distinguish this from an honest opening.
        let WireLink::Product { a, .. } = links[0] else {
            unreachable!()
        };
        row[a as usize] ^= true;
        row[a as usize + 1] ^= true;
        assert!(t.check_assignment(&row));
        assert!(!products_hold(&w, 0, &row));
        let over = Transfer {
            debit: U256::ONE,
            amount: U256::ONE,
            credit: U256::from(u64::MAX),
        };
        assert!(transfers(Asset::Spl, vec![over]).is_err());
        assert!(transfers(Asset::Weth9, vec![over]).is_ok());
        Ok(())
    }
}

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
/// and the two byte-carry vectors are private. An
/// overflow cannot be certified as conservation, even for a wrapping ERC20.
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
    let mut t = public_table(name, 5 * width, 2 * n);
    byte_add(
        &mut t,
        [2, 2 + width, 2 + 2 * width],
        2 + 5 * width,
        n,
        false,
    );
    byte_add(
        &mut t,
        [2 + 3 * width, 2 + width, 2 + 4 * width],
        2 + 5 * width + n,
        n,
        false,
    );
    let bits = rows.len().checked_mul(5 * width as usize).ok_or("transfer batch size")?;
    let mut public = vec![0; bits / 8];
    // Both byte-carry vectors fit in one word. Compute them from the
    // checked public operands and keep only that word for later batches.
    let mut carries = Zeroizing::new(vec![0u64; rows.len()]);
    let bytes = n as usize;
    rows.par_iter()
        .zip_eq(public.par_chunks_exact_mut(5 * bytes))
        .zip_eq(carries.par_iter_mut())
        .with_min_len(256)
        .try_for_each(|((&record, out), carry)| -> Result<()> {
            let Transfer { debit, credit, amount } = record;
            let after = debit.checked_sub(amount).ok_or("insufficient funds")?;
            let received = credit.checked_add(amount).ok_or("credit overflow")?;
            let values = [after, amount, debit, credit, received];
            for (dest, v) in out.chunks_exact_mut(bytes).zip(values) {
                if v.bit_len() > width as usize {
                    return Err("SPL amount exceeds u64".into());
                }
                dest.copy_from_slice(&v.to_le_bytes::<32>()[..bytes]);
            }
            let mut r = Row { data: std::slice::from_mut(carry), pos: 0 };
            let amount = &out[bytes..2 * bytes];
            byte_carries(&mut r, &out[..bytes], amount);
            byte_carries(&mut r, &out[3 * bytes..4 * bytes], amount);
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
const AUX: usize = 8 + 9;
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

// Stage forward differences in batches of at most eight. The positive
// and negative coefficient sums of (X-1)^d are each <= 128. Subtracting
// a canonical output therefore leaves -129p < sum < 128p. The exact
// quotient fits signed 8 bits and the low-limb carry fits signed 9 bits.
// Both integer residuals are bounded by 2^40, well below P60.
struct FieldEquation {
    terms: Vec<(usize, i64)>,
    output: Option<usize>,
}

impl FieldEquation {
    fn add(a: usize, b: usize, out: usize) -> Self {
        Self {
            terms: vec![(a, 1), (b, 1)],
            output: Some(out),
        }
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
        for (wire, k) in signed_delta(q, 8) {
            lo.add(wire, 399 * k);
            hi.add(wire, -LIMB * k);
        }
        for (wire, k) in signed_delta(q + 8, 9) {
            lo.add(wire, -LIMB * k);
            hi.add(wire, k);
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
        debug_assert_eq!(signed60(total), 0);
        let q = (total / i128::from(P60)) as i64;
        let low = |v: u64| v as i64 & (LIMB - 1);
        let sum = self
            .terms
            .iter()
            .map(|&(i, c)| c * low(words[i]))
            .sum::<i64>();
        let carry = (sum - low(out) + 399 * q) / LIMB;
        debug_assert!((-128..128).contains(&q) && (-256..256).contains(&carry));
        r.put(q as u64 & 255, 8);
        r.put(carry as u64 & 511, 9);
    }
}

/// Check t-th forward differences at consecutive PM60 points, including
/// the constant at x=0. Each 16-hop chain uses deterministic example shares.
pub fn threshold_delegation(instances: usize, threshold: Threshold) -> Result<Witness> {
    use spliff_core::field::{add60, mul60, sub60};
    if !(1..=65536).contains(&instances) {
        return Err("contract batch must have 1..=65536 instances".into());
    }
    let (t, n) = (threshold.required(), threshold.custodians());
    if n > 524288 / (6 * (FIELD_BITS + SLACK)) {
        return Err("committee exceeds single-row SREL layout".into());
    }
    // Public x(0), y(0), z(0), then (C_i, Y_i). Private x,y,z,m on
    // points 1..N, m(0), intermediate differences, slacks and carries.
    let public = 3 + 2 * n;
    let initial = public + 4 * n + 1;
    let word = move |line: usize, point: usize| {
        if point > 0 {
            public + 4 * (point - 1) + line
        } else if line == 3 {
            initial - 1
        } else {
            line
        }
    };
    let mut count = initial;
    let mut equations = vec![];
    for line in [0, 1, 3] {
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
                equations.push(FieldEquation { terms, output });
            }
            if count * (FIELD_BITS + SLACK) > 524288 {
                return Err("differences exceed single-row SREL layout".into());
            }
            points = next;
        }
    }
    for k in 0..=n {
        let [x, y, z, m] = std::array::from_fn(|line| word(line, k));
        equations.push(FieldEquation::add(x, y, z));
        if k > 0 {
            let c = 3 + 2 * (k - 1);
            equations.push(FieldEquation::add(z, m, c));
            equations.push(FieldEquation::add(y, c + 1, x));
        }
    }
    let hints = (count - public) * FIELD_BITS + count * SLACK + equations.len() * AUX;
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
        aux += AUX as u32;
    }
    debug_assert_eq!(aux, spec.num_wires);
    // Every nonconstant coefficient is (29 + 17*line + idx) + 11*a.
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
    let fields = move |idx: usize, words: &mut [u64]| {
        let (i, hop) = ((idx / 16) as u64, (idx % 16) as u64);
        let x = i + hop * (i + 1) + 13 * hop * (hop.saturating_sub(1)) / 2;
        let y = i + 1 + 13 * hop;
        for (line, constant) in [(0, x), (1, y), (3, idx as u64 + 41)] {
            words[word(line, 0)] = constant;
            let base = 29 + 17 * line as u64 + idx as u64;
            for (j, &(sum, weighted)) in factors.iter().enumerate() {
                words[word(line, j + 1)] = add60(add60(mul60(sum, base), weighted), constant);
            }
        }
        for k in 0..=n {
            let [x, y, z, m] = std::array::from_fn(|line| word(line, k));
            words[z] = add60(words[x], words[y]);
            if k > 0 {
                let c = 3 + 2 * (k - 1);
                words[c] = add60(words[z], words[m]);
                words[c + 1] = sub60(words[x], words[y]);
            }
        }
    };
    let mut domain = Vec::with_capacity(24 + 32 * instances);
    for x in [instances, t, n] {
        domain.extend((x as u64).to_le_bytes());
    }
    let stride = ties.div_ceil(32) as usize * 4;
    (instances * 16).checked_mul(ties as usize).ok_or("delegation public bit count")?;
    let bytes = (instances * 16)
        .checked_mul(stride)
        .ok_or("delegation batch size overflow")?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(bytes)?;
    rows.resize(bytes, 0u8);
    let chain_root = |words: &mut Vec<u64>, (i, chain): (usize, &mut [u8])| {
        let mut root = blake3::derive_key("spliff/delegation/pm60/v3", &(i as u64).to_le_bytes());
        for (hop, row) in chain.chunks_exact_mut(stride).enumerate() {
            fields(16 * i + hop, words);
            // Two 60-bit words occupy 15 bytes. The public count is odd.
            let (pairs, tail) = words[..public].as_chunks::<2>();
            for (dst, &[a, b]) in row.chunks_exact_mut(15).zip(pairs) {
                let both = u128::from(a) | (u128::from(b) << FIELD_BITS);
                dst.copy_from_slice(&both.to_le_bytes()[..15]);
            }
            row[pairs.len() * 15..][..8].copy_from_slice(&tail[0].to_le_bytes());
            root = *blake3::Hasher::new()
                .update(&root)
                .update(&(hop as u32).to_le_bytes())
                .update(row)
                .finalize()
                .as_bytes();
        }
        root
    };
    let roots: Vec<_> = rows.par_chunks_exact_mut(16 * stride)
        .enumerate()
        .map_init(|| vec![0; initial], chain_root)
        .collect();
    domain.extend_from_slice(roots.as_flattened());
    let mut w = Witness::new("homomorphic-delegation", &domain);
    w.output_table(spec, instances * 16, Some(rows), 1, move |idx, r| {
        let mut stack = [0; 128];
        let mut heap;
        let words = if count <= stack.len() {
            &mut stack[..count]
        } else {
            heap = vec![0; count];
            &mut heap[..]
        };
        fields(idx, words);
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
    });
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

        let mut t = table("add", (3 * FIELD_BITS + AUX) as u32);
        FieldEquation::add(0, 1, 2).constrain(&mut t, 182);
        let x = (1 << 59) + (1 << 30) - 1;
        let mut h: Vec<_> = [x, x, 2 * x - P60]
            .into_iter()
            .flat_map(|v| bits(v, FIELD_BITS))
            .chain(bits(1, 8))
            .chain(bits(2, 9))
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
            assert_eq!(p.len(), (3 + 2 * n) * FIELD_BITS);
            for k in 0..2 * n.min(24) {
                let bit = (3 + k) * FIELD_BITS + k % FIELD_BITS;
                p[bit] ^= true;
                assert!(!table.check_forward_satisfies_matrix(&p, &h));
                p[bit] ^= true;
            }
        }
        Ok(())
    }
    #[test]
    fn contracts() -> Result<()> {
        for (name, tables) in [
            ("semvm", 2),
            ("certified-opt", 2),
            ("homomorphic-delegation", 1),
            ("heterogeneous-dag", 7),
        ] {
            let w = contract(name, 3)?;
            assert_eq!(w.srel.tables.len(), tables);
            for (t, s) in w.srel.tables.iter().zip(w.streams()) {
                if name == "homomorphic-delegation" {
                    assert_eq!(s.total_rows(), 48);
                }
                for i in 0..s.total_rows() {
                    let mut h = vec![0; t.num_hints as usize];
                    let mut p = vec![0; t.public_ties.div_ceil(32) as usize];
                    s.fill_batch(i, 1, &mut p, &mut h);
                    let mut public: Vec<_> = (0..t.public_ties as usize)
                        .map(|j| p[j / 32] >> (j % 32) & 1 != 0)
                        .collect();
                    let hints: Vec<_> = h.iter().map(|&x| x != 0).collect();
                    assert!(
                        t.check_forward_satisfies_matrix(&public, &hints),
                        "{} {i}",
                        t.name
                    );
                    // Primary inputs can legitimately select another execution.
                    // Private DAG edges are tested through the link transcript.
                    if name == "heterogeneous-dag" && (public.is_empty() || t.name == "sbpf_alu64")
                    {
                        continue;
                    }
                    let pos = public.len() - 1;
                    public[pos] ^= true;
                    assert!(
                        !t.check_forward_satisfies_matrix(&public, &hints),
                        "{} public mutation",
                        t.name
                    );
                }
            }
        }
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

use super::*;
use alloy_primitives::U256;

pub(super) fn public_table(name: &str, public: u32, hints: u32) -> TableSpec {
    let mut t = table(name, hints);
    t.public_ties = public;
    t.num_wires += public;
    for op in &mut t.forward_schedule {
        if let BitSliceOp::Hint { dst, .. } = op {
            *dst += public;
        }
    }
    t
}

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

/// Independent debit and credit records for distinct accounts. All five
/// balance words are public, the two byte-carry vectors are private. An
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
    let mut public = Vec::with_capacity(rows.len() * 5 * n as usize);
    for record in &rows {
        let Transfer {
            debit,
            credit,
            amount,
        } = *record;
        let after = debit.checked_sub(amount).ok_or("insufficient funds")?;
        let received = credit.checked_add(amount).ok_or("credit overflow")?;
        for v in [after, amount, debit, credit, received] {
            if v.bit_len() > width as usize {
                return Err("SPL amount exceeds u64".into());
            }
            public.extend(&v.to_le_bytes::<32>()[..n as usize]);
        }
    }
    w.output_table(t, rows.len(), Some(public), 1, move |i, r| {
        let Transfer {
            debit,
            credit,
            amount,
        } = rows[i];
        for x in [debit - amount, credit] {
            byte_carries(
                r,
                &x.to_le_bytes::<32>()[..n as usize],
                &amount.to_le_bytes::<32>()[..n as usize],
            );
        }
    });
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
struct FieldEquation {
    inputs: Vec<(usize, u64)>,
    output: usize,
    quotient_bits: usize,
}

impl FieldEquation {
    fn new(inputs: Vec<(usize, u64)>, output: usize) -> Self {
        // All coefficients are canonical nonnegative representatives.
        // 0 <= (sum - output) / p < sum of the coefficients.
        let bound = inputs.iter().map(|&(_, c)| c).sum::<u64>();
        Self {
            inputs,
            output,
            quotient_bits: (bound - 1).checked_ilog2().map_or(0, |b| b as usize + 1),
        }
    }

    fn constrain(&self, table: &mut TableSpec, bits: u32, q: u32) -> Result<()> {
        let mut terms = vec![];
        for &(i, c) in &self.inputs {
            for shift in (0..bits).step_by(7) {
                let k = ((c >> shift) & 127) as i8;
                if k != 0 {
                    for b in 0..bits {
                        terms.push((2 + bits * i as u32 + b, k, (shift + b) as u8));
                    }
                }
            }
        }
        for b in 0..bits {
            terms.push((2 + bits * self.output as u32 + b, -1, b as u8));
        }
        // p = 1 + 2^(bits-1). Shift the coefficient in two pieces if
        // necessary to stay within the weighted SREL format.
        for b in 0..self.quotient_bits as u32 {
            terms.push((q + b, -1, b as u8));
            let high = bits - 1 + b;
            if high > 41 {
                return Err("field quotient exceeds SREL shift range".into());
            }
            terms.push((q + b, (-1i8) << high.saturating_sub(34), high.min(34) as u8));
        }
        if terms.len() > u16::MAX as usize {
            return Err("field equation exceeds SREL term capacity".into());
        }
        table.constraints.push(SparseRow::weighted(terms));
        Ok(())
    }

    fn quotient(&self, words: &[u64], p: u64) -> u64 {
        let sum = self.inputs.iter().map(|&(i, c)| words[i] * c).sum::<u64>();
        debug_assert_eq!(sum % p, words[self.output]);
        sum / p
    }
}

/// Check t-th forward differences on consecutive evaluation points. This
/// characterizes degree < t in O(N*t), including the constant at x=0.
/// The committee size never appears in an array type.
pub fn threshold_delegation(instances: usize, threshold: Threshold) -> Result<Witness> {
    if !(1..=65536).contains(&instances) {
        return Err("contract batch must have 1..=65536 instances".into());
    }
    let (t, n) = (threshold.required(), threshold.custodians());
    let bits = if n <= 256 { 9u32 } else { 17 };
    let p = (1u64 << (bits - 1)) + 1;
    // Public x(0),y(0),z(0), then (C_i,Y_i). Private shares x,y,z,m
    // on points 1..N followed by m(0) and the modular quotients.
    if n >= p as usize || (6 * n + 4) * bits as usize > 524288 {
        return Err("committee exceeds single-row SREL layout".into());
    }
    let public = 3 + 2 * n;
    let count = public + 4 * n + 1;
    let word = move |line: usize, point: usize| {
        if point > 0 {
            public + 4 * (point - 1) + line
        } else if line == 3 {
            count - 1
        } else {
            line
        }
    };
    // Coefficients of -(X-1)^t excluding the leading -1.
    let mut diff = vec![p - 1];
    for _ in 0..t {
        diff.push(0);
        for i in (1..diff.len()).rev() {
            diff[i] = (diff[i - 1] + p - diff[i]) % p;
        }
        diff[0] = p - diff[0];
    }
    let mut equations = vec![];
    for line in [0, 1, 3] {
        for k in t..=n {
            equations.push(FieldEquation::new(
                (0..t).map(|j| (word(line, k - t + j), diff[j])).collect(),
                word(line, k),
            ));
        }
    }
    for k in 0..=n {
        let [x, y, z, m] = std::array::from_fn(|line| word(line, k));
        equations.push(FieldEquation::new(vec![(x, 1), (y, 1)], z));
        if k > 0 {
            let c = 3 + 2 * (k - 1);
            equations.push(FieldEquation::new(vec![(z, 1), (m, 1)], c));
            equations.push(FieldEquation::new(vec![(y, 1), (c + 1, 1)], x));
        }
    }
    let hints =
        (count - public) * bits as usize + equations.iter().map(|e| e.quotient_bits).sum::<usize>();
    let ties = public as u32 * bits;
    spliff_core::b4::layout(2 + ties as usize + hints)
        .ok_or("committee exceeds B4 row capacity")?;
    let mut spec = public_table(&format!("threshold_{t}_of_{n}"), ties, hints as u32);
    for i in 0..count as u32 {
        let base = 2 + i * bits;
        for b in 0..bits - 1 {
            spec.constraints
                .push(SparseRow::product(vec![], base + bits - 1, base + b));
        }
    }
    let mut q = 2 + count as u32 * bits;
    for equation in &equations {
        equation.constrain(&mut spec, bits, q)?;
        q += equation.quotient_bits as u32;
    }
    let fields = move |idx: usize| {
        let (i, hop) = ((idx / 16) as u64, (idx % 16) as u64);
        let x = (i + hop * (i + 1) + 13 * hop * (hop.saturating_sub(1)) / 2) % p;
        let y = (i + 1 + 13 * hop) % p;
        let mut words = vec![0; count];
        for (line, constant) in [(0, x), (1, y), (3, (idx as u64 + 41) % p)] {
            words[word(line, 0)] = constant;
            for k in 1..=n {
                let mut v = 0;
                for a in (1..t).rev() {
                    v = (v * k as u64 + 29 + 17 * line as u64 + idx as u64 + 11 * a as u64) % p;
                }
                words[word(line, k)] = (v * k as u64 + constant) % p;
            }
        }
        for k in 0..=n {
            let [x, y, z, m] = std::array::from_fn(|line| word(line, k));
            words[z] = (words[x] + words[y]) % p;
            if k > 0 {
                let c = 3 + 2 * (k - 1);
                words[c] = (words[z] + words[m]) % p;
                words[c + 1] = (words[x] + p - words[y]) % p;
            }
        }
        words
    };
    let mut domain = vec![];
    for x in [instances, t, n] {
        domain.extend((x as u64).to_le_bytes());
    }
    let stride = ties.div_ceil(32) as usize * 4;
    let mut rows = vec![0u8; instances * 16 * stride];
    for (i, chain) in rows.chunks_exact_mut(16 * stride).enumerate() {
        let mut root = blake3::derive_key("spliff/delegation/v2", &(i as u64).to_le_bytes());
        for (hop, row) in chain.chunks_exact_mut(stride).enumerate() {
            for (j, &v) in fields(16 * i + hop)[..public].iter().enumerate() {
                for b in 0..bits as usize {
                    let k = j * bits as usize + b;
                    row[k / 8] |= ((v >> b) as u8 & 1) << (k % 8);
                }
            }
            root = *blake3::Hasher::new()
                .update(&root)
                .update(&(hop as u32).to_le_bytes())
                .update(row)
                .finalize()
                .as_bytes();
        }
        domain.extend(root);
    }
    let mut w = Witness::new("homomorphic-delegation", &domain);
    w.output_table(spec, instances * 16, Some(rows), 1, move |idx, r| {
        let words = fields(idx);
        for &v in &words[public..] {
            r.put(v, bits as usize);
        }
        for eq in &equations {
            r.put(eq.quotient(&words, p), eq.quotient_bits);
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
    fn threshold_rows_bind_each_response() -> Result<()> {
        for (t, n) in [
            (1, 1),
            (1, 4),
            (2, 3),
            (3, 5),
            (7, 11),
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
            let bits = if n <= 256 { 9 } else { 17 };
            for k in 0..2 * n.min(24) {
                let bit = (3 + k) * bits;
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

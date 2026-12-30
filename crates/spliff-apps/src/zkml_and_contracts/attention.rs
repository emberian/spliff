//! A rank-four integer attention head over the public packet. The fixture
//! contains no checkpoint tensors. It supplies the token columns and the
//! expert catalog from which this example derives its own W4 weights.
//!
//! X has one column per token. Q=A X (private sign adapter), K=B X
//! (public Hadamard projection). Represent all T² scores as Xᵀ H X.
//! With Α=Xᵀ and M=XΑ, enforce (A M)ᵀ (B M) = Mᵀ H M over the integers.
//! M is nonsingular because the first four columns span the feature space.
//! Thus this fold is exact for this score representation. No challenge or
//! new verifier opcode is needed. It does not cover arbitrary dense scores.
use super::*;
use std::array::from_fn;

type Vector = [i32; 4];
type Matrix = [Vector; 4];
const B: Matrix = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]];

// The public tie is a signed Q4 SiLU result. H stores (H_ij + 4) / 2.
const OUT: u32 = 2;
const A: u32 = OUT + 8;
const H: u32 = A + 16;
const ROUTE: u32 = H + 16 * 3;
const SILU: u32 = ROUTE + 256;
const NORM: u32 = SILU + 256;
const LOW: u32 = NORM + 7;

fn sign(x: u8) -> i32 {
    2 * i32::from(x & 1) - 1
}

fn columns(p: &Packet, tokens: usize) -> (Vec<Vector>, Vec<i32>) {
    let mut x = Vec::new();
    let mut v = Vec::new();
    let seed = blake3::hash(p.model);
    for (i, &id) in p.prompt.iter().chain(&p.generated).take(tokens).enumerate() {
        let digest = blake3::keyed_hash(
            seed.as_bytes(),
            &[id.to_le_bytes(), (i as u32).to_le_bytes()].concat(),
        );
        let byte = digest.as_bytes()[0];
        x.push(if i < 4 {
            B[i].map(|b| b * sign(byte))
        } else {
            from_fn(|j| sign(byte >> j))
        });
        v.push(sign(byte >> 4));
    }
    (x, v)
}

impl Port {
    fn score(&mut self, i: usize, j: usize, weight: i32) {
        self.word(H + 3 * (4 * i + j) as u32, 3, 2 * weight);
        self.add(1, -4 * weight);
    }
    fn read(&mut self, base: u32, column: impl Fn(u8) -> i32) {
        for index in 0..=255u8 {
            self.add(base + u32::from(index), column(index));
        }
    }
}

fn cross_gram(t: &mut TableSpec, x: &[Vector]) {
    let m: Matrix = from_fn(|i| from_fn(|j| x.iter().map(|c| c[i] * c[j]).sum()));
    let km: Matrix = from_fn(|i| from_fn(|j| (0..4).map(|k| B[i][k] * m[k][j]).sum()));
    for a in 0..4 {
        for b in 0..4 {
            let mut eq = Port::default();
            for i in 0..4 {
                for j in 0..4 {
                    let coeff = m[i][a] * km[j][b];
                    eq.add(A + (4 * j + i) as u32, 2 * coeff);
                    eq.add(1, -coeff);
                    eq.score(i, j, -m[i][a] * m[j][b]);
                }
            }
            eq.check(t);
        }
    }
}

// Read a signed nibble from a domain-separated synthetic expert bank.
// The leaf itself is a digest, never interpreted as a checkpoint tensor.
fn weight(id: u8) -> i32 {
    let bytes = blake3::derive_key("spliff/packet/w4/v1", router::leaf(0, id));
    i32::from(bytes[0] & 15) - 8
}

fn activation(id: u8) -> i32 {
    i32::from(id >> 4) - 8
}
fn rms(bin: u8) -> i32 {
    router::activation(1, bin)
}
fn silu(index: u8) -> i32 {
    router::activation(0, index)
}

fn normalized(id: u8) -> i32 {
    let x = activation(id);
    (x * rms((x * x) as u8)) >> 4
}

fn moe(t: &mut TableSpec) {
    // d=1 Shout lowers to two integer ports: sum e=1, read(T)=Σ e_i T_i.
    // The single-table Wasm verifier needs no auxiliary link transcript.
    for base in [ROUTE, SILU] {
        linear(t, (base..base + 256).map(|w| (w, 1)).chain([(1, -1)]));
    }
    // The mean square is a function of the routing byte. Compose the
    // 256-entry inverse RMS LUT into its ROM column: the virtual selector
    // for bin b is exactly Σ_{id: x(id)^2=b} e_id. Keep the signed Q6
    // normalized value as a wire so it feeds the expert's residual.
    let mut norm = Port::default();
    norm.read(ROUTE, normalized);
    norm.word(NORM, 6, -1);
    norm.add(NORM + 6, 64);
    norm.check(t);

    // idx = 128 + x W_selected + floor(x * inv_rms_Q10 / 16).
    // For -8 <= x,W <= 7 this stays inside the byte table.
    let mut gate = Port::default();
    gate.word(NORM, 6, 1);
    gate.add(NORM + 6, -64);
    gate.read(ROUTE, |id| activation(id) * weight(id));
    gate.read(SILU, |index| 128 - i32::from(index));
    gate.check(t);

    let mut output = Port::default();
    output.read(SILU, silu);
    output.word(OUT, 7, -1);
    output.add(OUT + 7, 128);
    output.check(t);
}

/// Reproducible public test adapter. Use attention_with_query to supply
/// private sign bits. The demo seed and the small dimensions offer no secrecy.
pub fn attention_gram(tokens: usize) -> Result<Witness> {
    let digest = blake3::derive_key("spliff/packet/adapter/v1", REQUEST);
    attention_with_query(tokens, u16::from_le_bytes([digest[0], digest[1]]))
}

/// Prove the last token's routed activation for a private binary query
/// projection on the fixed prefix. This is linear attention, without softmax.
pub fn attention_with_query(tokens: usize, query: u16) -> Result<Witness> {
    if !(16..=64).contains(&tokens) {
        return Err("Qwen prefix must have 16..=64 positions".into());
    }
    let p = packet()?;
    let (x, v) = columns(&p, tokens);
    let last = x[tokens - 1];
    let xv: Vector = from_fn(|j| x.iter().zip(&v).map(|(c, value)| c[j] * value).sum());
    // Bound |x_lastᵀ H (X v)| for every binary query adapter.
    let bound = 16 * xv.iter().map(|a| a.abs()).sum::<i32>();
    let shift = (32 - bound.leading_zeros()).saturating_sub(7);
    let mut t = contracts::public_table("cross_gram_moe_silu_rmsnorm", 8, LOW + shift - A);
    cross_gram(&mut t, &x);
    let mut mix = Port::default();
    let mut h = [0u8; 16];
    let mut value = 0;
    for i in 0..4 {
        for j in 0..4 {
            let dot: i32 = (0..4)
                .map(|k| sign((query >> (4 * k + i)) as u8) * B[k][j])
                .sum();
            h[4 * i + j] = ((dot + 4) / 2) as u8;
            let coeff = last[i] * xv[j];
            mix.score(i, j, coeff);
            value += dot * coeff;
        }
    }
    mix.read(ROUTE, |id| (128 - i32::from(id)) << shift);
    mix.word(LOW, shift, -1);
    mix.check(&mut t);
    moe(&mut t);

    let id = u8::try_from(128 + (value >> shift))?;
    let a = activation(id);
    let norm = normalized(id);
    let index = u8::try_from(128 + a * weight(id) + norm)?;
    let output = vec![silu(index) as u8, 0, 0, 0];
    let public = [
        MODEL,
        REQUEST,
        blake3::hash(router::KEY).as_bytes(),
        &[tokens as u8],
    ]
    .concat();
    let mut w = Witness::new("transformer-attention-gram", &public);
    w.output_table(t, 1, Some(output), 1, move |_, r| {
        r.put(query.into(), 16);
        for n in h {
            r.put(n.into(), 3);
        }
        r.select(id as usize, 256);
        r.select(index as usize, 256);
        r.put((norm & 127) as u64, 7);
        r.put((value & ((1 << shift) - 1)) as u64, shift as usize);
    });
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_scores_equal_dense_attention() -> Result<()> {
        for (n, query) in [
            (16, 0),
            (31, 0xabc4),
            (48, 0xffff),
            (63, 0x5e85),
            (64, 0x11f7),
        ] {
            let w = attention_with_query(n, query)?;
            let row = crate::tests::check_row(&w, 0, 0);
            let read = |base: u32, bits: u32| {
                (0..bits)
                    .map(|i| i32::from(row[(base + i) as usize]) << i)
                    .sum::<i32>()
            };
            let (x, values) = columns(&packet()?, n);
            let a: Matrix = from_fn(|i| from_fn(|j| sign((query >> (4 * i + j)) as u8)));
            let h: Matrix = from_fn(|i| from_fn(|j| 2 * read(H + 3 * (4 * i + j) as u32, 3) - 4));
            let dot = |u: Vector, v: Vector| u.into_iter().zip(v).map(|(a, b)| a * b).sum::<i32>();
            let project = |m: Matrix, c: Vector| m.map(|r| dot(r, c));
            let mut mix = 0;
            for (i, &left) in x.iter().enumerate() {
                for (j, &right) in x.iter().enumerate() {
                    let score = dot(project(a, left), project(B, right));
                    assert_eq!(dot(left, project(h, right)), score);
                    if i + 1 == n {
                        mix += score * values[j];
                    }
                }
            }
            let shift = w.srel.tables[0].num_hints + A - LOW;
            let route = u8::try_from(128 + (mix >> shift))?;
            assert!(row[ROUTE as usize + route as usize]);
            let a = activation(route);
            let norm = a * ((1 << 20) / (1 + a * a)).isqrt() >> 4;
            assert_eq!(read(NORM, 7), norm & 127);
            let index = 128 + norm + weight(route) * a;
            assert_eq!(w.statement[0], silu(u8::try_from(index)?) as u8);
        }
        Ok(())
    }

    #[test]
    fn packet_rejects_wrong_ports_and_input() -> Result<()> {
        assert!(qwen_workload(Some(Path::new("missing-checkpoint")), 64, None).is_err());
        assert!(attention_gram(15).is_err() && attention_gram(65).is_err());
        let w = qwen_workload(None, 64, None)?;
        let spec = &w.srel.tables[0];
        let row = crate::tests::check_row(&w, 0, 0);
        for start in [OUT, A, H, NORM, LOW, spec.num_wires - 1] {
            let mut changed = row.clone();
            changed[start as usize] ^= true;
            assert!(!spec.check_assignment(&changed), "wire {start}");
        }
        for base in [ROUTE, SILU] {
            let mut changed = row.clone();
            let e = &mut changed[base as usize..][..256];
            let pos = e.iter().position(|&v| v).unwrap();
            e.swap(pos, pos ^ 1);
            assert!(!spec.check_assignment(&changed), "misdirected port {base}");
        }
        Ok(())
    }
}

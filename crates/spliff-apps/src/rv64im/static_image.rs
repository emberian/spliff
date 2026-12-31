//! Specialize the immutable image, never a concrete trace. A bit is either
//! 0/1 or an SSA definition. Branches, indirect jumps and mutable addresses
//! must be static. Unsupported instructions and data-dependent control fail
//! during key construction. An indexed load needs an explicit ROM constraint.
use super::*;
use std::array::from_fn;
use std::collections::HashMap;

use super::symbolic::{alu, literal, SsaBit, SsaDag, SsaWord as Word};
const ZERO: SsaBit = SsaBit::ZERO;

fn load(cell: Word, addr: u64, width: usize, signed: bool) -> Word {
    let offset = (addr as usize & 7) * 8;
    from_fn(|i| {
        if i < width {
            cell[offset + i]
        } else if signed {
            cell[offset + width - 1]
        } else {
            ZERO
        }
    })
}
fn store(ram: &mut HashMap<u64, Word>, addr: u64, data: &[SsaBit]) {
    let offset = (addr as usize & 7) * 8;
    ram.entry(addr & !7).or_insert([ZERO; 64])[offset..offset + data.len()].copy_from_slice(data);
}

/// Map little-endian input words to table wires (0 and 1 are literals).
/// Enforce a successful return to ECALL and expose the resulting output
/// wires and the exact instruction schedule for the interpreter.
pub(super) fn compile(
    code: &[u8],
    t: &mut TableSpec,
    inputs: impl IntoIterator<Item = [u32; 32]>,
    output_words: usize,
    mut indexed_load: impl FnMut(&mut SsaDag, Decoded, Word) -> Result<Word>,
) -> Result<(Vec<u32>, Vec<u16>)> {
    let mut g = SsaDag::new();
    let mut ram = HashMap::new();
    for (i, chunk) in code.chunks(8).enumerate() {
        let mut cell = [0; 8];
        cell[..chunk.len()].copy_from_slice(chunk);
        ram.insert(
            START + 8 * i as u64,
            SsaDag::constant(u64::from_le_bytes(cell)),
        );
    }
    for (i, word) in inputs.into_iter().enumerate() {
        store(&mut ram, INPUT + 4 * i as u64, &g.external_word(word));
    }
    let mut pc = START;
    let mut regs = [[ZERO; 64]; 32];
    let mut pcs = Vec::new();
    loop {
        let i = usize::try_from(pc.checked_sub(START).ok_or("bad instruction address")?)?;
        if i % 4 != 0 || pcs.len() >= 100_000 {
            return Err("invalid guest control flow".into());
        }
        let inst = u32::from_le_bytes(
            code.get(i..)
                .and_then(|tail| tail.get(..4))
                .ok_or("fetch outside image")?
                .try_into()?,
        );
        if inst == 0x73 {
            break;
        }
        pcs.push(u16::try_from(i / 4)?);
        let d = decode(inst);
        let Decoded {
            op,
            rd,
            a,
            b,
            imm,
            f,
            ..
        } = d;
        let (x, y) = (regs[a], regs[b]);
        let mut next = pc + 4;
        let val = match op {
            0x6f => {
                next = pc.wrapping_add(imm);
                SsaDag::constant(pc + 4)
            }
            0x67 if f == 0 => {
                next = literal(x).ok_or("dynamic jump")?.wrapping_add(imm) & !1;
                SsaDag::constant(pc + 4)
            }
            0x63 => {
                let x = literal(x).ok_or("dynamic branch")?;
                let y = literal(y).ok_or("dynamic branch")?;
                if branch_taken(f, x, y)? {
                    next = pc.wrapping_add(imm);
                }
                SsaDag::constant(0)
            }
            0x03 | 0x23 if f < 7 && (op == 3 || f < 4) => {
                let width = 8 << (f & 3);
                if let Some(base) = literal(x) {
                    let addr = base.wrapping_add(imm);
                    if addr % (width / 8) as u64 != 0 {
                        return Err("misaligned access".into());
                    }
                    if op == 0x23 {
                        if (START..START + code.len() as u64).contains(&addr) {
                            return Err("write to ROM".into());
                        }
                        store(&mut ram, addr, &y[..width]);
                        SsaDag::constant(0)
                    } else {
                        load(
                            *ram.get(&(addr & !7)).unwrap_or(&[ZERO; 64]),
                            addr,
                            width,
                            f < 4,
                        )
                    }
                } else {
                    indexed_load(&mut g, d, x)?
                }
            }
            _ => alu(&mut g, d, pc, x, y, SsaDag::constant(imm))
                .ok_or_else(|| format!("unsupported instruction {inst:08x} at {pc:x}"))?,
        };
        if rd != 0 {
            regs[rd] = val;
        }
        pc = next;
    }
    let status = g.require_zero(&regs[10]);
    let mut roots = Vec::with_capacity(output_words * 32 + 2 * status.len());
    for j in 0..output_words as u64 {
        let addr = OUTPUT + j * 4;
        roots.extend(
            &load(
                *ram.get(&(addr & !7)).ok_or("missing public output")?,
                addr,
                32,
                false,
            )[..32],
        );
    }
    roots.extend(status.into_iter().flat_map(|(x, y)| [x, y]));
    let roots = g.lower_into(t, &roots);
    for pair in roots[output_words * 32..].chunks_exact(2) {
        linear(t, [(pair[0], 1), (pair[1], -1)]);
    }
    Ok((roots[..output_words * 32].to_vec(), pcs))
}

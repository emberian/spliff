//! Register semantics shared by the trace scheduler and the static image compiler.
//! Values here are handles in a single DAG, never physical column numbers.
use super::{relation::opcode, Decoded};
pub(super) use spliff_core::srel::ssa::{SsaBit, SsaDag, SsaWord};

pub(super) fn literal(x: SsaWord) -> Option<u64> {
    x.into_iter().rev().try_fold(0u64, |v, bit| {
        (bit <= SsaBit::ONE).then(|| (v << 1) | u64::from(bit.0))
    })
}

pub(super) fn extend(mut x: SsaWord, n: usize, signed: bool) -> SsaWord {
    let fill = if signed { x[n - 1] } else { SsaBit::ZERO };
    x[n..].fill(fill);
    x
}

pub(super) fn compare(g: &mut SsaDag, x: SsaWord, y: SsaWord, f: u32) -> SsaBit {
    let test = match f & !1 {
        0 => {
            let diff = g.sub(x, y);
            let nz = diff.into_iter().fold(SsaBit::ZERO, |a, b| g.or(a, b));
            g.not(nz)
        }
        4 => {
            let lt = g.sub_with_borrow(x, y).1;
            let opposite = g.xor(x[63], y[63]);
            g.xor(lt, opposite)
        }
        6 => g.sub_with_borrow(x, y).1,
        _ => unreachable!(),
    };
    if f & 1 != 0 {
        g.not(test)
    } else {
        test
    }
}

// Register shifts and M operations use separate, bounded product checks.
// The immediate count, including its top bit, belongs to the instruction.
pub(super) fn alu(
    g: &mut SsaDag,
    d: Decoded,
    pc: u64,
    x: SsaWord,
    y: SsaWord,
    imm: SsaWord,
) -> Option<SsaWord> {
    let tag = opcode(d);
    if tag == 0 || tag & 2048 != 0 {
        return None;
    }
    let word = matches!(d.op, 0x1b | 0x3b);
    let rhs = if d.op & 32 == 0 { imm } else { y };
    let z = match d.op {
        0x37 => imm,
        0x17 => SsaDag::constant(pc.wrapping_add(d.imm)),
        0x6f | 0x67 => SsaDag::constant(pc + 4),
        0x13 | 0x1b | 0x33 | 0x3b => match d.f {
            0 if tag & 1024 != 0 => g.sub(x, rhs),
            0 => g.add(x, rhs),
            1 | 5 if d.op & 32 == 0 => {
                let s = (d.imm & 63) as usize;
                if d.f == 1 {
                    g.slli(x, s)
                } else {
                    let n = if word { 32 } else { 64 };
                    let fill = if tag & 1024 != 0 {
                        x[n - 1]
                    } else {
                        SsaBit::ZERO
                    };
                    std::array::from_fn(|i| if i + s < n { x[i + s] } else { fill })
                }
            }
            2 | 3 => {
                let mut v = SsaDag::constant(0);
                v[0] = compare(g, x, rhs, if d.f == 2 { 4 } else { 6 });
                v
            }
            4 => g.xor_word(x, rhs),
            6 => g.or_word(x, rhs),
            7 => g.and_word(x, rhs),
            _ => return None,
        },
        _ => return None,
    };
    Some(if word { extend(z, 32, true) } else { z })
}

//! Specialize the immutable image, never a concrete trace. A bit is either
//! 0/1 or an SSA definition. Branches, indirect jumps and mutable addresses
//! must be static. Unsupported instructions and data-dependent control fail
//! during key construction. Only the public height may index read-only data.
use super::*;
use std::array::from_fn;
use std::collections::HashMap;

use super::super::symbolic::{alu, literal, SsaBit, SsaDag, SsaWord as Word};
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

pub(super) struct Image {
    pub table: TableSpec,
    pub cycles: Vec<OneHotChunkSpec>,
    pub rom: ShoutRomSpec,
    pub balances: [[[u32; 32]; 2]; 2],
    pub pcs: Vec<u16>,
}

pub(super) fn image(blocks: usize) -> Result<Image> {
    let bits = blocks.next_power_of_two().ilog2().max(2) as u8;
    // The last 12 hints are the dynamic LWU result. The Shout port
    // constrains the entire limb to the indexed word from this binary.
    let mut t = public_table("rv64im_block", 25 * 32, 12 * 32 + CAP_BITS);
    let private = 2 + t.public_ties;
    let height = 2 + 24 * 32;
    // Public height supplies both the Shout address and Hotwire clock
    // without additional hints. Use two binary chunks for the low digit.
    let mut cycles = Vec::new();
    for i in 0..u32::from(bits) {
        let bit = height + i;
        let base = t.num_wires;
        t.num_wires += 2;
        t.forward_schedule
            .push(BitSliceOp::Not { dst: base, a: bit });
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: base + 1,
            a: bit,
            b: 0,
        });
        linear(&mut t, [(bit, 1), (base + 1, -1)]);
        cycles.extend(pointer(&mut t, base, 1));
    }
    linear(
        &mut t,
        (height + u32::from(bits)..height + 32).map(|i| (i, 1)),
    );
    let mut g = SsaDag::new();
    let mut ram = HashMap::new();
    for (i, chunk) in CODE.chunks(8).enumerate() {
        let mut cell = [0; 8];
        cell[..chunk.len()].copy_from_slice(chunk);
        ram.insert(
            START + 8 * i as u64,
            SsaDag::constant(u64::from_le_bytes(cell)),
        );
    }
    for i in 0..21 {
        let base = match i {
            0..=7 => 2 + 32 * i,
            8..=19 => private + 32 * (i - 8),
            _ => height,
        };
        store(
            &mut ram,
            INPUT + 4 * i as u64,
            &g.external_word(from_fn::<_, 32, _>(|j| base + j as u32)),
        );
    }
    let mut pc = START;
    let mut regs = [[ZERO; 64]; 32];
    let mut pcs = Vec::new();
    let mut rom = None;
    loop {
        let i = usize::try_from(pc.checked_sub(START).ok_or("bad instruction address")?)?;
        if i % 4 != 0 || pcs.len() >= 100_000 {
            return Err("invalid guest control flow".into());
        }
        let inst = u32::from_le_bytes(
            CODE.get(i..)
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
            0x63 if f <= 1 => {
                let equal =
                    literal(x).ok_or("dynamic branch")? == literal(y).ok_or("dynamic branch")?;
                if equal == (f == 0) {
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
                        if (START..START + CODE.len() as u64).contains(&addr) {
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
                    // LWU indexed by the bottom two height bits.
                    let mut base = x;
                    if op != 3
                        || f != 6
                        || imm != 0
                        || base[2..4] != g.external_word([height, height + 1])
                        || rom.is_some()
                    {
                        return Err("unsupported dynamic RAM access".into());
                    }
                    base[2..4].fill(ZERO);
                    let addr = literal(base).ok_or("dynamic ROM base")?;
                    let offset =
                        usize::try_from(addr.checked_sub(START).ok_or("ROM outside image")?)?;
                    if offset % 16 != 0 {
                        return Err("misaligned ROM".into());
                    }
                    let data = CODE
                        .get(offset..)
                        .and_then(|tail| tail.get(..16))
                        .ok_or("ROM outside image")?;
                    let col: Vec<_> = data
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64)
                        .collect();
                    if col.iter().any(|&x| x >= 1 << CAP_BITS) {
                        return Err("cap exceeds limb".into());
                    }
                    let mut value = [ZERO; 64];
                    for j in 0..CAP_BITS {
                        value[j as usize] = g.external(private + 384 + j);
                    }
                    rom = Some(ShoutRomSpec {
                        name: "limit".into(),
                        log_entries: 2,
                        value_cols: vec![col],
                        reader_table: 0,
                        addr_chunks: cycles[..2].to_vec(),
                        virtual_out_id: 0,
                    });
                    value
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
    let mut roots = Vec::with_capacity(27 * 32 + 2 * status.len());
    for j in 0..27 {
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
    let roots = g.lower_into(&mut t, &roots);
    for pair in roots[27 * 32..].chunks_exact(2) {
        linear(&mut t, [(pair[0], 1), (pair[1], -1)]);
    }
    gates::equal(&mut t, &roots[..800], &(2..802).collect::<Vec<_>>());
    let balances = from_fn(|i| {
        [
            from_fn(|j| private + 256 + (32 * i + j) as u32),
            from_fn(|j| roots[800 + 32 * i + j]),
        ]
    });
    Ok(Image {
        table: t,
        cycles,
        rom: rom.ok_or("missing ROM read")?,
        balances,
        pcs,
    })
}

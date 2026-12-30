//! Flat RV64IM guest images linked at 0x10000 by guest/src/link.ld.
//! Keep only compact transition data. ROM columns are shared by all retirements.
use super::*;
use spliff_core::{HotwireLinkSpec, ShoutRomSpec, TwistMemSpec};
use std::collections::HashMap;

mod fibonacci;
mod gates;
mod multiply;
mod relation;
pub mod rollup;

const START: u64 = 0x10000;
pub const GUESTS: [&str; 5] = [
    "fibonacci",
    "sha256",
    "mul_chain50",
    "mul_chain88",
    "ram_pointer_chase",
];
fn image(guest: &str) -> Result<&'static [u8]> {
    Ok(match guest {
        "fibonacci" => include_bytes!("../guest/fibonacci.bin"),
        "sha256" => include_bytes!("../guest/sha256_guest.bin"),
        "mul_chain50" => include_bytes!("../guest/chain50.bin"),
        "mul_chain88" => include_bytes!("../guest/chain88.bin"),
        "ram_pointer_chase" => include_bytes!("../guest/ram_pointer_chase.bin"),
        _ => return Err(format!("unknown guest {guest}").into()),
    })
}

#[derive(Clone, Copy)]
struct Decoded {
    op: u32,
    rd: usize,
    a: usize,
    b: usize,
    imm: u64,
    f: u32,
    high: u32,
}
fn decode(i: u32) -> Decoded {
    let op = i & 127;
    let s = |w: u32, n: u32| ((w << (32 - n)) as i32 >> (32 - n)) as u64;
    let imm = match op {
        0x37 | 0x17 => (i & !4095) as i32 as u64,
        0x23 => s((i >> 25) << 5 | (i >> 7) & 31, 12),
        0x63 => s(
            (i >> 31) << 12 | (i >> 7 & 1) << 11 | (i >> 25 & 63) << 5 | (i >> 8 & 15) << 1,
            13,
        ),
        0x6f => s(
            (i >> 31) << 20 | i & 0xff000 | (i >> 20 & 1) << 11 | (i >> 21 & 1023) << 1,
            21,
        ),
        _ => s(i >> 20, 12),
    };
    let reg = |n: u32| ((i >> n) & 31) as usize;
    Decoded {
        op,
        rd: if matches!(op, 0x23 | 0x63) { 0 } else { reg(7) },
        a: reg(15),
        b: reg(20),
        imm,
        f: i >> 12 & 7,
        high: i >> 25,
    }
}

#[derive(Default)]
struct Machine {
    pc: u64,
    regs: [u64; 32],
    ram: HashMap<u64, u64>,
}

fn muldiv(a: u64, b: u64, op: u32, word: bool) -> (u64, u64) {
    let (x, y) = if word {
        (a as u32 as u64, b as u32 as u64)
    } else {
        (a, b)
    };
    let (sx, sy) = if word {
        (x as i32 as i64, y as i32 as i64)
    } else {
        (x as i64, y as i64)
    };
    if op < 4 {
        // The stream only needs the two halves. Widen once, then
        // subtract sign-extension terms for the signed high variants.
        let product = u128::from(x) * u128::from(y);
        let lo = product as u64;
        let mut hi = (product >> 64) as u64;
        if matches!(op, 1 | 2) && sx < 0 {
            hi = hi.wrapping_sub(y);
        }
        if op == 1 && sy < 0 {
            hi = hi.wrapping_sub(x);
        }
        return if op == 0 { (lo, hi) } else { (hi, lo) };
    }
    let (q, r) = if y == 0 {
        (!0, x)
    } else if op & 1 != 0 {
        (x / y, x % y)
    } else {
        (sx.wrapping_div(sy) as u64, sx.wrapping_rem(sy) as u64)
    };
    if op < 6 {
        (q, r)
    } else {
        (r, q)
    }
}

#[derive(Default)]
struct Trace {
    pc: Vec<u16>,
    delta: Vec<u64>,
    mem: Vec<(u32, u64, u64, u64)>,
    operands: Vec<[u64; 4]>,
    m: Vec<(u32, multiply::Product)>,
    pairs: Vec<(u32, u64, u64)>,
}

fn run(code: &[u8], n: usize) -> Result<(Machine, Trace, Vec<Decoded>)> {
    interpret(code, n, &[], true)
}

fn run_with_input(code: &[u8], n: usize, input: &[u32]) -> Result<(Machine, Trace, Vec<Decoded>)> {
    interpret(code, n, input, false)
}

fn interpret(
    code: &[u8],
    n: usize,
    input: &[u32],
    record: bool,
) -> Result<(Machine, Trace, Vec<Decoded>)> {
    if code.len() > 4 * (1 << 16) || code.len() % 4 != 0 {
        return Err("invalid RV64IM image length".into());
    }
    let rom: Vec<_> = code
        .chunks_exact(4)
        .map(|b| decode(u32::from_le_bytes(b.try_into().unwrap())))
        .collect();
    let mut state = Machine {
        pc: START,
        ..Default::default()
    };
    for (i, chunk) in code.chunks(8).enumerate() {
        let mut b = [0; 8];
        b[..chunk.len()].copy_from_slice(chunk);
        state
            .ram
            .insert(START + 8 * i as u64, u64::from_le_bytes(b));
    }
    for (i, &x) in input.iter().enumerate() {
        let cell = state
            .ram
            .entry(rollup::INPUT + 8 * (i as u64 / 2))
            .or_default();
        *cell |= (x as u64) << (32 * (i % 2));
    }
    let mut t = Trace {
        operands: Vec::with_capacity(if record { n } else { 0 }),
        pc: Vec::with_capacity(n),
        delta: Vec::with_capacity(n),
        ..Default::default()
    };
    for cycle in 0..n as u32 {
        let pc = state.pc;
        if pc < START || pc % 4 != 0 {
            return Err(format!("invalid PC {pc:x}").into());
        }
        let idx = ((pc - START) / 4) as usize;
        let &Decoded {
            op,
            rd,
            a,
            b,
            imm,
            f,
            high,
        } = rom.get(idx).ok_or("PC outside image")?;
        if relation::opcode(rom[idx]) == 0 && op != 0x73 {
            return Err(format!("illegal instruction at {pc:x}").into());
        }
        let (x, y) = (state.regs[a], state.regs[b]);
        let addr = x.wrapping_add(imm);
        let mut next = pc + 4;
        let mut val = match op {
            0x37 => imm,
            0x17 => pc.wrapping_add(imm),
            0x6f => {
                next = pc.wrapping_add(imm);
                pc + 4
            }
            0x67 if f == 0 => {
                next = addr & !1;
                pc + 4
            }
            0x63 => {
                let take = match f {
                    0 => x == y,
                    1 => x != y,
                    4 => (x as i64) < (y as i64),
                    5 => (x as i64) >= (y as i64),
                    6 => x < y,
                    7 => x >= y,
                    _ => return Err("illegal branch".into()),
                };
                if take {
                    next = pc.wrapping_add(imm)
                }
                0
            }
            0x03 | 0x23 => {
                let width = 8 << (f & 3);
                if addr % (width / 8) != 0 || f == 7 || op == 0x23 && f > 3 {
                    return Err("invalid RAM operation".into());
                }
                let base = addr & !7;
                let cell = state.ram.entry(base).or_default();
                let shift = (addr & 7) * 8;
                let mask = u64::MAX >> (64 - width);
                let old = *cell;
                let read = (old >> shift) & mask;
                if op == 0x23 {
                    *cell = (old & !(mask << shift)) | ((y & mask) << shift)
                }
                t.mem.push((cycle, base >> 3, cell.wrapping_sub(old), old));
                if f >= 4 {
                    read
                } else {
                    ((read << (64 - width)) as i64 >> (64 - width)) as u64
                }
            }
            0x13 | 0x1b | 0x33 | 0x3b => {
                let word = op & 8 != 0;
                let reg = op & 32 != 0;
                let rhs = if reg { y } else { imm };
                let shift = rhs & if word { 31 } else { 63 };
                if reg && high == 1 {
                    t.m.push((cycle, multiply::Product::new(x, y, f, word)));
                    muldiv(x, y, f, word).0
                } else {
                    if matches!(f, 1 | 4 | 5 | 6 | 7) {
                        t.pairs.push((
                            cycle,
                            x,
                            if matches!(f, 1 | 5) {
                                0x0101_0101_0101_0101 * (shift & 7)
                            } else {
                                rhs
                            },
                        ));
                    }
                    let sub = f == 0 && reg && high == 32;
                    match f {
                        0 if sub => x.wrapping_sub(rhs),
                        0 => x.wrapping_add(rhs),
                        1 => x << shift,
                        2 => ((x as i64) < (rhs as i64)) as u64,
                        3 => (x < rhs) as u64,
                        4 => x ^ rhs,
                        5 if high & 32 != 0 => {
                            if word {
                                (x as i32 >> shift) as u64
                            } else {
                                (x as i64 >> shift) as u64
                            }
                        }
                        5 => {
                            if word {
                                (x as u32 >> shift) as u64
                            } else {
                                x >> shift
                            }
                        }
                        6 => x | rhs,
                        7 => x & rhs,
                        _ => unreachable!(),
                    }
                }
            }
            0x73 => return Err(format!("guest stopped after {cycle} retirements").into()),
            _ => return Err(format!("illegal opcode at {pc:x}").into()),
        };
        if matches!(op, 0x1b | 0x3b) {
            val = val as i32 as u64
        }
        if record {
            t.operands.push([x, y, state.regs[rd], val]);
        }
        if rd == 0 {
            val = 0
        }
        t.pc.push(idx as u16);
        t.delta.push(val.wrapping_sub(state.regs[rd]));
        state.regs[rd] = val;
        state.pc = next;
    }
    Ok((state, t, rom))
}

pub(crate) fn byte_lut(reader_table: u16, addr_chunks: Vec<OneHotChunkSpec>) -> ShoutRomSpec {
    let mut value_cols = vec![Vec::with_capacity(65536); 5];
    for i in 0..65536u32 {
        let (x, y) = (i as u8, (i >> 8) as u8);
        let s = y & 7;
        for (c, v) in
            value_cols
                .iter_mut()
                .zip([x & y, x ^ y, x << s, x >> s, ((x as i8) >> s) as u8])
        {
            c.push(v.into());
        }
    }
    ShoutRomSpec {
        name: "byte_pair".into(),
        log_entries: 16,
        value_cols,
        reader_table,
        addr_chunks,
        virtual_out_id: 1,
    }
}

// In a small straight-line program with one back edge, the current
// one-hot PC also represents every fall-through successor except at
// the branch. Two direction bits suffice there. Use a flat ROM only
// when the entire retirement row stays within the radix-four budget.
fn single_loop(rom: &[Decoded], pc_bits: u8, rd_bits: u8) -> Option<(usize, usize)> {
    if (1usize << pc_bits) + 2 + 2 * rd_bits as usize > 4 * pc_bits as usize + 10
        || rom.last()?.op != 0x73
    {
        return None;
    }
    let mut edge = None;
    for (i, d) in rom[..rom.len() - 1].iter().enumerate() {
        match d.op {
            0x63 if edge.is_none() && d.imm % 4 == 0 => {
                let dst = i.checked_add_signed((d.imm as i64 / 4) as isize)?;
                if dst >= i {
                    return None;
                }
                edge = Some((i, dst));
            }
            0x63 | 0x67 | 0x6f | 0x73 => return None,
            _ => (),
        }
    }
    edge
}

pub fn execute(guest: &str, n: usize) -> Result<Witness> {
    if !(1..=1 << 24).contains(&n) {
        return Err("retirements must be in 1..=16777216".into());
    }
    let code = image(guest)?;
    let fused = guest == "fibonacci" && n >= 5;
    let (state, trace, rom) = if fused {
        interpret(code, n, &[], false)?
    } else {
        run(code, n)?
    };
    witness(guest, code, state, trace, rom)
}

fn witness(
    guest: &str,
    code: &[u8],
    state: Machine,
    trace: Trace,
    rom: Vec<Decoded>,
) -> Result<Witness> {
    let n = trace.pc.len();
    let mut public = blake3::hash(code).as_bytes().to_vec();
    public.extend_from_slice(&state.pc.to_le_bytes());
    for r in state.regs {
        public.extend_from_slice(&r.to_le_bytes());
    }
    for i in 0..4 {
        let value = state.ram.get(&(0x300000 + 8 * i)).copied().unwrap_or(0);
        public.extend_from_slice(&value.to_le_bytes());
    }
    if guest == "fibonacci" && n >= 5 {
        return fibonacci::witness(code, n, trace, public);
    }
    let mut w = Witness::new(&format!("rv64im/{guest}"), &[]);
    let pc_bits = rom.len().next_power_of_two().ilog2().max(3) as u8;
    let time = n.next_power_of_two().ilog2().max(1) as u8;
    let rd_bits = rom
        .iter()
        .map(|d| d.rd + 1)
        .max()
        .unwrap()
        .next_power_of_two()
        .ilog2()
        .max(1) as u8;
    let edge = single_loop(&rom, pc_bits, rd_bits);
    let width = if edge.is_some() {
        1 << pc_bits
    } else {
        2 * pc_bits as u32
    };
    let rd_base = 2 + width;
    let delta_base = rd_base + 2 * rd_bits as u32;
    let clock_base = delta_base + 64;
    let next_base = clock_base + 2 * time as u32;
    let next_width = if edge.is_some() { 2 } else { width };
    let mut steps = table("retire", next_base + next_width - 2);
    let ip = if edge.is_some() {
        let c = OneHotChunkSpec {
            base_wire: 2,
            log_width: pc_bits,
        };
        steps.onehot_chunks.push(c);
        vec![c]
    } else {
        pointer(&mut steps, 2, pc_bits)
    };
    let rd = pointer(&mut steps, rd_base, rd_bits);
    let cycles = pointer(&mut steps, clock_base, time);
    let (start, end): (Vec<u32>, Vec<u32>) = if let Some((branch, target)) = edge {
        // Exclude ecall and padded cells. Bind each radix-four rd
        // digit to the same decoded instruction as the Shout read.
        linear(&mut steps, (rom.len() as u32 + 1..rd_base).map(|w| (w, 1)));
        for (j, c) in rd.iter().enumerate() {
            for v in 0..1 << c.log_width {
                let decoding = rom
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| (d.rd >> (2 * j)) & 3 == v)
                    .map(|(i, _)| (2 + i as u32, 1));
                linear(&mut steps, decoding.chain([(c.base_wire + v as u32, -1)]));
            }
        }
        linear(
            &mut steps,
            [(next_base, 1), (next_base + 1, 1), (2 + branch as u32, -1)],
        );
        // Omit the target coordinate from both endpoints. The all-zero
        // vector encodes the target, including the taken branch.
        (0..rom.len())
            .filter(|&i| i != target)
            .map(|i| {
                let prev = if i == 0 {
                    0
                } else if i == branch + 1 {
                    next_base
                } else {
                    1 + i as u32
                };
                (2 + i as u32, prev)
            })
            .unzip()
    } else {
        pointer(&mut steps, next_base, pc_bits);
        (
            (2..rd_base).collect(),
            (next_base..next_base + width).collect(),
        )
    };
    let layout = relation::Layout {
        pc_bits,
        time,
        rd_bits,
        delta_base,
        edge,
    };
    let packet = layout.retire(&mut w, &mut steps, &rom, ip, rd, cycles, start, end);
    if state.pc < START || state.pc % 4 != 0 {
        return Err("invalid successor PC".into());
    }
    let final_pc = state.pc.wrapping_sub(START) / 4;
    if final_pc >= 1 << pc_bits {
        return Err("successor PC outside decoded program".into());
    }
    let data = std::sync::Arc::new(relation::Data {
        trace,
        rom,
        final_pc,
    });
    let rows = data.clone();
    w.packed(steps, n, move |out| {
        let Trace { pc, delta, .. } = &rows.trace;
        let rom = &rows.rom;
        out.split(
            (delta_base - 2 + 64) as usize,
            |out| {
                if edge.is_some() {
                    out.bits(width as usize, |i| 1 << pc[i]);
                } else {
                    out.pointer(pc_bits, |i| pc[i].into());
                }
                out.pointer(rd_bits, |i| rom[pc[i] as usize].rd as u64);
                out.bits(64, |i| delta[i]);
            },
            |out| {
                out.pointer(time, |i| i as u64);
                let successor =
                    |i: usize| pc.get(i + 1).copied().map(u64::from).unwrap_or(final_pc);
                if let Some((branch, target)) = edge {
                    out.bits(2, |i| {
                        if pc[i] as usize != branch {
                            0
                        } else if successor(i) == target as u64 {
                            2
                        } else {
                            1
                        }
                    });
                } else {
                    out.pointer(pc_bits, successor);
                }
            },
        );
        layout.write_retire(out, &rows);
    });
    layout.install(
        &mut w,
        data,
        packet,
        code,
        public,
        guest == "ram_pointer_chase",
    )?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guest_results() -> Result<()> {
        let (m, _, _) = run(image("fibonacci")?, 54)?;
        assert_eq!((m.regs[10], m.regs[11]), (55, 89));
        let (m, _, _) = run(image("sha256")?, 7000)?;
        assert_eq!(m.ram.get(&0x300000), Some(&0x8f01cfea_ba7816bf));
        for g in GUESTS {
            let w = execute(g, 257)?;
            let (_, _, start, end) = &w.srel.hotwire.as_ref().unwrap().regions[0];
            for (id, (t, s)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
                crate::tests::check_stage1(&w, id);
                let n = s.total_rows() as usize;
                if t.public_ties != 0 {
                    assert_eq!(n, 1);
                    crate::tests::check_row(&w, id, 0);
                    continue;
                }
                let pitch = n.div_ceil(32);
                let mut h = vec![!0; pitch * t.num_hints as usize];
                s.fill_batch(0, n, &mut [], &mut h);
                let mut args = vec![false; t.num_hints as usize];
                let mut previous = None;
                for i in 0..n {
                    for (dst, plane) in args.iter_mut().zip(h.chunks_exact(pitch)) {
                        *dst = plane[i / 32] >> (i % 32) & 1 != 0;
                    }
                    let row = t
                        .checked_row(&[], &args)
                        .unwrap_or_else(|| panic!("{g} {} row {i}", t.name));
                    if id == 0 {
                        let extract =
                            |ws: &[u32]| ws.iter().map(|&j| row[j as usize]).collect::<Vec<_>>();
                        if let Some(last) = previous {
                            assert_eq!(last, extract(start), "{g} cycle {i}");
                        }
                        previous = Some(extract(end));
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn packed_auxiliary_clocks() -> Result<()> {
        for (guest, n) in [
            ("sha256", 7000),
            ("ram_pointer_chase", 83_000),
            ("mul_chain88", 1025),
        ] {
            let (_, trace, _) = run(image(guest)?, n)?;
            let w = execute(guest, n)?;
            for (id, t) in w.srel.tables.iter().enumerate().skip(1) {
                let time = n.next_power_of_two().ilog2() as usize;
                let digit = if t.name == "byte_ops" {
                    time.div_ceil(8)
                } else {
                    time
                };
                let (first, rows) = match t.name.as_str() {
                    "ram" => (
                        if guest == "ram_pointer_chase" {
                            0
                        } else {
                            image(guest)?.len().div_ceil(8)
                        },
                        trace.mem.len(),
                    ),
                    "byte_ops" => (0, 8 * trace.pairs.len()),
                    "muldiv" => (0, trace.m.len()),
                    _ => continue,
                };
                assert!(w.streams()[id].total_rows() as usize >= first + rows);
                let read = |i: usize| {
                    let bits = crate::tests::check_row(&w, id, (first + i) as u64);
                    let end = 2 + t.num_hints as usize;
                    bits[end - digit..end]
                        .iter()
                        .rev()
                        .fold(0u32, |a, b| (a << 1) | *b as u32)
                };
                for row in [0, 1, 31, rows / 2, rows - 1] {
                    match t.name.as_str() {
                        "ram" => assert_eq!(read(row), trace.mem[row].0),
                        "muldiv" => assert_eq!(read(row), trace.m[row].0),
                        "byte_ops" => {
                            let value = (0..8)
                                .rev()
                                .fold(0u32, |v, j| (v << digit) | read(8 * (row / 8) + j));
                            assert_eq!(value, trace.pairs[row / 8].0);
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn m_edges() {
        for (x, y) in [(u64::MAX, u64::MAX), (1 << 63, 3), (1234, 987654321)] {
            let p = x as u128 * y as u128;
            assert_eq!(muldiv(x, y, 0, false), (p as u64, (p >> 64) as u64));
            assert_eq!(
                muldiv(x, y, 1, false).0,
                ((x as i64 as i128 * y as i64 as i128) >> 64) as u64
            );
        }
        assert_eq!(muldiv(123, 0, 4, false), (!0, 123));
        assert_eq!(muldiv(1 << 63, !0, 4, false), (1 << 63, 0));
    }
}

#[cfg(test)]
#[test]
fn linked_guest_uses_shared_columns() {
    for guest in ["mul_chain50", "fibonacci"] {
        let w = execute(guest, 128).unwrap();
        if guest == "fibonacci" {
            assert_eq!(
                execute("fibonacci", 4).unwrap().srel.shout_roms[0]
                    .addr_chunks
                    .len(),
                1
            );
            assert_eq!(w.streams()[0].total_rows(), 25);
            assert!(!w.srel.hotwire.as_ref().unwrap().bindings.is_empty());
            assert!(w.srel.tables[0].constraints.iter().all(|c| c.is_linear()));
        } else {
            assert!(w.srel.tables.len() > 1);
        }
        let engine = spliff_cpu::composite::CompositeEngine::new(2);
        let proof = spliff_prover::try_prove_relation(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            spliff_core::PrivacyMode::ZkConstantTime,
        )
        .unwrap();
        assert!(spliff_verify::VerifierKey::from_srel(w.srel).verify(&w.statement, &proof));
    }
}

#[test]
#[ignore = "streams 2^24 retirements without a proof"]
fn full_fibonacci_stream() -> Result<()> {
    let n = 1 << 24;
    let w = execute("fibonacci", n)?;
    let table = &w.srel.tables[0];
    let rows = w.streams[0].total_rows() as usize;
    assert_eq!(table.num_wires, 240);
    assert!(rows * table.num_wires as usize + 2626 < 48 * n + 3000);
    let mut h = vec![0; table.num_hints as usize * 256];
    let timer = std::time::Instant::now();
    for start in (0..rows).step_by(8192) {
        w.streams[0].fill_batch(start as u64, (rows - start).min(8192), &mut [], &mut h);
        std::hint::black_box(&h);
    }
    eprintln!(
        "{n} retirements, {rows} loop rows, {} wires per row, fill {:?}",
        table.num_wires,
        timer.elapsed()
    );
    Ok(())
}

#[test]
fn rv64im_wide_fold_rejects_tamper() {
    use spliff_core::{SpliffProof, TerminalProfile};
    let w = execute("ram_pointer_chase", 1025).unwrap();
    let vk = spliff_verify::VerifierKey::from_srel(w.srel.clone());
    let proof = spliff_prover::folded::prove_folded_1024(
        &vk,
        &w.statement,
        &w.streams(),
        TerminalProfile::ZeroAbortZk,
    )
    .unwrap();
    assert!(vk.verify(&w.statement, &proof));
    let mut parsed = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(parsed.tables[0].num_panels, 2);
    assert!(!parsed.needs_replay());
    parsed.tables[0].num_panels = 9;
    assert!(!vk.verify(&w.statement, &parsed.to_bytes()));
}

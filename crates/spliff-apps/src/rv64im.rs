//! Flat RV64IM guest images linked at 0x10000 by guest/src/link.ld.
//! The dynamic relation binds the decoded schedule one block at a time.
use super::*;
use spliff_core::{HotwireLinkSpec, ShoutRomSpec, TwistMemSpec};

mod benchmarks;
mod fibonacci;
mod gates;
mod multiply;
mod ram;
mod relation;
pub mod rollup;
mod static_image;
mod stream;
mod symbolic;

pub use benchmarks::{btreemap, sha2_chain, sha3_chain};

const START: u64 = 0x10000;
const INPUT: u64 = 0x280000;
const OUTPUT: u64 = 0x300000;
pub const GUESTS: [&str; 10] = [
    "fibonacci",
    "sha256",
    "chacha20",
    "ipv4",
    "mul_chain50",
    "mul_chain88",
    "ram_pointer_chase",
    "sha2_chain",
    "sha3_chain",
    "btreemap",
];
/// Guests whose size is measured in retired instructions.
pub const RETIREMENT_GUESTS: &[&str] = GUESTS.split_at(7).0;

fn image(guest: &str) -> Result<&'static [u8]> {
    Ok(match guest {
        "fibonacci" => include_bytes!("../guest/fibonacci.bin"),
        "chacha20" => include_bytes!("../guest/chacha20.bin"),
        "ipv4" => include_bytes!("../guest/ipv4.bin"),
        "sha2_chain" => include_bytes!("../guest/sha2_chain.bin"),
        "sha3_chain" => include_bytes!("../guest/sha3_chain.bin"),
        "btreemap" => include_bytes!("../guest/btreemap.bin"),
        "sha256" => include_bytes!("../guest/sha256_guest.bin"),
        "mul_chain50" => include_bytes!("../guest/chain50.bin"),
        "mul_chain88" => include_bytes!("../guest/chain88.bin"),
        "ram_pointer_chase" => include_bytes!("../guest/ram_pointer_chase.bin"),
        _ => return Err(format!("unknown guest {guest}").into()),
    })
}

#[derive(Clone, Copy)]
struct Decoded {
    // The ROM is immutable. Normalize and validate the encoding once
    // even when the same instruction retires millions of times.
    tag: u32,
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
    let f = i >> 12 & 7;
    let high = i >> 25;
    Decoded {
        tag: relation::opcode_fields(op, f, high),
        op,
        rd: if matches!(op, 0x23 | 0x63) { 0 } else { reg(7) },
        a: reg(15),
        b: reg(20),
        imm,
        f,
        high,
    }
}

#[derive(Default)]
struct Machine {
    pc: u64,
    regs: [u64; 32],
    ram: ram::Ram,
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
    mem: Vec<(u32, u64, u64, u64)>,
    // The block wiring derives the previous destination from its producer.
    operands: Vec<[u64; 3]>,
}

fn run(code: &[u8], n: usize) -> Result<(Machine, Trace, Vec<Decoded>)> {
    let rom = decode_image(code)?;
    let mut state = Machine::default();
    let trace = interpret(&mut state, code, &rom, &[], Schedule::Prefix(n))?;
    Ok((state, trace, rom))
}

fn decode_image(code: &[u8]) -> Result<Vec<Decoded>> {
    if code.len() > 4 * (1 << 16) || code.len() % 4 != 0 {
        return Err("invalid RV64IM image length".into());
    }
    Ok(code
        .chunks_exact(4)
        .map(|b| decode(u32::from_le_bytes(b.try_into().unwrap())))
        .collect())
}

enum Schedule<'a> {
    Prefix(usize),
    Compiled(&'a [u16]),
    UntilEcall,
}

fn branch_taken(f: u32, x: u64, y: u64) -> Result<bool> {
    Ok(match f {
        0 => x == y,
        1 => x != y,
        4 => (x as i64) < (y as i64),
        5 => (x as i64) >= (y as i64),
        6 => x < y,
        7 => x >= y,
        _ => return Err("illegal branch".into()),
    })
}

fn interpret(
    state: &mut Machine,
    code: &[u8],
    rom: &[Decoded],
    input: &[u32],
    schedule: Schedule<'_>,
) -> Result<Trace> {
    let (n, capacity, expected_pcs) = match schedule {
        Schedule::Prefix(n) => (n, n, None),
        Schedule::Compiled(pcs) => (pcs.len(), 0, Some(pcs)),
        Schedule::UntilEcall => (1 << 24, 0, None),
    };
    let cycles = u32::try_from(n)?;
    state.pc = START;
    state.regs.fill(0);
    state.ram.clear();
    state.ram.load_image(code);
    for (i, pair) in input.chunks(2).enumerate() {
        let high = pair.get(1).copied().unwrap_or(0);
        *state.ram.cell(INPUT + 8 * i as u64) = u64::from(pair[0]) | (u64::from(high) << 32);
    }
    // Statically compiled blocks check their schedule as they run and
    // need only the resulting machine state.
    let record = expected_pcs.is_none();
    let mut t = Trace {
        operands: Vec::with_capacity(capacity),
        pc: Vec::with_capacity(capacity),
        ..Default::default()
    };
    for cycle in 0..cycles {
        let pc = state.pc;
        if pc < START || pc % 4 != 0 {
            return Err(format!("invalid PC {pc:x}").into());
        }
        let idx = usize::try_from((pc - START) / 4).map_err(|_| "PC outside image")?;
        if let Some(pcs) = expected_pcs {
            if pcs.get(cycle as usize).copied().map(usize::from) != Some(idx) {
                return Err("guest departed from compiled schedule".into());
            }
        }
        let &Decoded {
            tag,
            op,
            rd,
            a,
            b,
            imm,
            f,
            high,
        } = rom.get(idx).ok_or("PC outside image")?;
        if tag == 0 && op != 0x73 {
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
                if branch_taken(f, x, y)? {
                    next = pc.wrapping_add(imm)
                }
                0
            }
            0x03 | 0x23 => {
                let width = 8 << (f & 3);
                if addr % (width / 8) != 0 || f == 7 || op == 0x23 && f > 3 {
                    return Err("invalid RAM operation".into());
                }
                // Instructions are fetched from the decoded image, never
                // from RAM. A store into the image would change the RAM
                // copy only, so the guest could not observe its own patch.
                // Natural alignment keeps a store that starts below the
                // image from reaching into it.
                if op == 0x23 && (START..START + code.len() as u64).contains(&addr) {
                    return Err("write to ROM".into());
                }
                let base = addr & !7;
                let cell = state.ram.cell(base);
                let shift = (addr & 7) * 8;
                let mask = u64::MAX >> (64 - width);
                let old = *cell;
                let read = (old >> shift) & mask;
                if op == 0x23 {
                    *cell = (old & !(mask << shift)) | ((y & mask) << shift)
                }
                if record {
                    t.mem.push((cycle, base >> 3, cell.wrapping_sub(old), old));
                }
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
                    muldiv(x, y, f, word).0
                } else {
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
            0x73 if matches!(schedule, Schedule::UntilEcall)
                && code[4 * idx..4 * idx + 4] == 0x73u32.to_le_bytes() =>
            {
                return Ok(t);
            }
            0x73 => return Err(format!("guest stopped after {cycle} retirements").into()),
            _ => return Err(format!("illegal opcode at {pc:x}").into()),
        };
        if matches!(op, 0x1b | 0x3b) {
            val = val as i32 as u64
        }
        if record {
            let [rs1, rs2, _] = relation::accesses(op);
            t.operands
                .push([if rs1 { x } else { 0 }, if rs2 { y } else { 0 }, val]);
            t.pc.push(idx as u16);
        }
        if rd == 0 {
            val = 0
        }
        state.regs[rd] = val;
        state.pc = next;
    }
    if matches!(schedule, Schedule::UntilEcall) {
        return Err("guest exceeded retirement limit before ECALL".into());
    }
    Ok(t)
}

/// Build a built-in guest's relation, public statement and witness streams.
/// For the two chains, `n` counts hashes starting at a zero seed. Use
/// [`sha2_chain`] or [`sha3_chain`] for another public seed. For [`btreemap`]
/// it counts insertions. For [`RETIREMENT_GUESTS`] it counts retirements.
///
/// The B-tree and instruction prefixes except `fibonacci` use the general retirement relation,
/// which decodes each instruction from the image and checks its operands,
/// result, control flow and memory accesses. From five retirements on,
/// `fibonacci` uses a circuit specialized to that one binary: it checks
/// the additions of the loop and takes the PC, the loop counter and all
/// other registers of the exit state as constants computed here from `n`.
/// It is a proof of the Fibonacci recurrence with RISC-V bookkeeping
/// supplied by the host, and its width per retirement is not comparable
/// with the general relation's.
pub fn execute(guest: &str, n: usize) -> Result<Witness> {
    match guest {
        "sha2_chain" | "sha2-chain" => return sha2_chain([0; 32], n),
        "sha3_chain" | "sha3-chain" => return sha3_chain([0; 32], n),
        "btreemap" => return btreemap(n),
        _ => {}
    }
    if !(1..=1 << 24).contains(&n) {
        return Err("retirements must be in 1..=16777216".into());
    }
    build(guest, image(guest)?, n)
}

/// Compile a flat, public RV64IM image linked at 0x10000 using the general
/// block scheduler. The image and retirement count determine the path.
pub fn execute_image(code: &[u8], n: usize) -> Result<Witness> {
    if !(1..=1 << 24).contains(&n) {
        return Err("retirements must be in 1..=16777216".into());
    }
    build("image", code, n)
}

fn build(guest: &str, code: &[u8], n: usize) -> Result<Witness> {
    if guest == "fibonacci" && n >= 5 {
        return fibonacci::witness(code, n);
    }
    let (state, trace, rom) = run(code, n)?;
    witness(guest, code, state, trace, rom)
}

/// Derive the verification key for a built-in guest using the same units as
/// [`execute`]. For chains, compare the first 32 statement bytes against the
/// intended seed. Call `verify` on the returned key to check the receipt.
/// The specialized Fibonacci path regenerates the recurrence and exit
/// state directly from the checked image and retirement count.
///
/// The general key fixes the PC of every retirement, the decoded register
/// dependencies, the order of RAM accesses and the height of each table.
/// Each branch and indirect jump must still produce the scheduled target.
/// The relation checks register values, effective addresses and byte lanes.
/// When a loop uses a literal as a multiplier or divisor, the key also
/// pins its reaching definition to the constant used in the equations.
///
/// For the general relation, a verifier pays for one interpretation, linear in
/// `n`, or must trust whoever handed it an `.srel` file. The built-in guests
/// read no private input, so the image and `n` determine the run and the
/// key reveals nothing beyond them. The verifier compares the complete
/// statement to the expected bytes. A guest whose control flow depended
/// on a secret would publish its execution path through the key. Such
/// a guest needs a relation with a static schedule, like [`rollup`], whose
/// key depends only on the binary and the block count.
pub fn verifier(
    guest: &str,
    n: usize,
    statement: &[u8],
    proof: &[u8],
) -> Result<spliff_verify::VerifierKey> {
    let w = match guest {
        "sha2_chain" | "sha2-chain" | "sha3_chain" | "sha3-chain" => {
            let seed = statement
                .get(..32)
                .ok_or("missing chain seed")?
                .try_into()?;
            benchmarks::chain(&guest.replace('-', "_"), seed, n)?
        }
        _ => execute(guest, n)?,
    };
    checked_key(w, statement, proof)
}

/// Re-execute a caller-supplied public image and check the statement and
/// receipt shape. Call `verify` on the returned key to check the proof.
pub fn image_verifier(
    code: &[u8],
    n: usize,
    statement: &[u8],
    proof: &[u8],
) -> Result<spliff_verify::VerifierKey> {
    checked_key(execute_image(code, n)?, statement, proof)
}

fn checked_key(w: Witness, statement: &[u8], proof: &[u8]) -> Result<spliff_verify::VerifierKey> {
    if statement != w.statement {
        return Err("statement differs from the re-executed guest".into());
    }
    let parsed = spliff_core::SpliffProof::from_bytes(proof).ok_or("invalid RV64IM proof")?;
    let rows = w.streams.iter().map(|s| s.total_rows());
    if parsed.needs_replay()
        || parsed.tables.len() != w.streams.len()
        || parsed
            .tables
            .iter()
            .zip(rows)
            .enumerate()
            .any(|(i, (t, n))| usize::from(t.table_idx) != i || t.active_rows != n)
    {
        return Err("wrong RV64IM receipt shape".into());
    }
    Ok(spliff_verify::VerifierKey::from_srel(w.srel))
}

// A sparse pair layout is available to any image with this address
// pattern. The arithmetic relation reconstructs all omitted address bits.
fn sparse_pairs(trace: &Trace) -> bool {
    !trace.mem.is_empty()
        && trace
            .mem
            .iter()
            .all(|&(_, cell, _, _)| cell & ((1 << 48) - 2) == 0x1000)
}

fn witness(
    guest: &str,
    code: &[u8],
    state: Machine,
    trace: Trace,
    rom: Vec<Decoded>,
) -> Result<Witness> {
    let n = trace.pc.len();
    let mut public = Vec::with_capacity(328);
    public.extend_from_slice(blake3::hash(code).as_bytes());
    public.extend_from_slice(&state.pc.to_le_bytes());
    for r in state.regs {
        public.extend_from_slice(&r.to_le_bytes());
    }
    for i in 0..4 {
        let value = state.ram.get(&(OUTPUT + 8 * i)).copied().unwrap_or(0);
        public.extend_from_slice(&value.to_le_bytes());
    }
    let mut w = Witness::new(&format!("rv64im/{guest}"), &[]);
    let pc_bits = rom.len().next_power_of_two().ilog2().max(3) as u8;
    let time = n.next_power_of_two().ilog2().max(1) as u8;
    let layout = relation::Layout {
        pc_bits,
        time,
        image_bytes: code.len() as u32,
        chase: sparse_pairs(&trace),
    };
    if state.pc < START || state.pc % 4 != 0 {
        return Err("invalid successor PC".into());
    }
    let final_pc = state.pc.wrapping_sub(START) / 4;
    if final_pc >= 1 << pc_bits {
        return Err("successor PC outside decoded program".into());
    }
    let rows = relation::Data::new(trace, rom, final_pc);
    layout.install(&mut w, rows, code, public)?;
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
        for &g in RETIREMENT_GUESTS {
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
    fn packed_ram_order() -> Result<()> {
        for (guest, n) in [("sha256", 7000), ("ram_pointer_chase", 83_000)] {
            let code = image(guest)?;
            let (_, trace, _) = run(code, n)?;
            let w = build(guest, code, n)?;
            let id = w.srel.tables.iter().position(|t| t.name == "ram").unwrap();
            let width = if guest == "ram_pointer_chase" { 14 } else { 19 };
            let mem: Vec<_> = trace
                .mem
                .into_iter()
                .filter(|&(_, a, _, _)| a.wrapping_sub(START / 8) >= (code.len() / 8) as u64)
                .collect();
            let rows = mem.len();
            assert_eq!(
                w.streams[id].total_rows() as usize,
                rows + if width == 19 { 4 } else { 0 }
            );
            for i in [0, 1, 31, rows / 2, rows - 1] {
                let bits = crate::tests::check_row(&w, id, i as u64);
                let (cycle, a, delta, old) = mem[i];
                assert!(i == 0 || cycle > mem[i - 1].0);
                let address = if width == 14 {
                    (a >> 48) * 2 + (a & 1)
                } else {
                    a
                };
                for k in 0..width {
                    assert_eq!(bits[3 + 2 * k], (address >> k) & 1 != 0);
                }
                for (j, v) in [old, old.wrapping_add(delta)].into_iter().enumerate() {
                    for k in 0..64 {
                        assert_eq!(bits[2 + 2 * width + 64 * j + k], v >> k & 1 != 0);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn store_into_the_image_is_refused() -> Result<()> {
        let program =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        // lui x1,0x10 ; <store> ; ecall ; one data word.
        let store = |f: u32, offset: u32| {
            program(&[
                0x000100b7,
                (offset >> 5) << 25 | 1 << 15 | f << 12 | (offset & 31) << 7 | 0x23,
                0x73,
                0,
            ])
        };
        let refused = |code: &[u8]| run(code, 2).err().map(|e| e.to_string());
        // SW over the first instruction, SB into the last byte of the
        // image, and SD over its last two words.
        for (f, offset) in [(2, 0), (0, 15), (3, 8)] {
            assert_eq!(
                refused(&store(f, offset)).as_deref(),
                Some("write to ROM"),
                "funct3 {f} offset {offset}"
            );
        }
        // The first byte after the image is ordinary RAM, and loads from
        // the image stay legal.
        let (m, t, _) = run(&store(0, 16), 2)?;
        assert_eq!(t.mem, vec![(1, (START + 16) >> 3, 0, 0)]);
        assert_eq!(m.pc, START + 8);
        let load = program(&[0x000100b7, 0x0000a103, 0x73]);
        let (m, _, _) = run(&load, 2)?;
        assert_eq!(m.regs[2], 0x000100b7);
        // Key derivation re-executes, so no key exists for such a guest.
        assert!(build("patch", &store(2, 0), 2).is_err());
        Ok(())
    }

    #[test]
    fn verifier_key_comes_from_re_execution() -> Result<()> {
        let w = execute("mul_chain50", 128)?;
        let engine = spliff_cpu::CpuEngine::scalar();
        let proof = spliff_prover::try_prove_relation(
            &engine,
            &w.srel,
            &w.statement,
            &w.streams(),
            spliff_core::PrivacyMode::default(),
        )
        .unwrap();
        let vk = verifier("mul_chain50", 128, &w.statement, &proof)?;
        assert!(vk.verify(&w.statement, &proof));
        // One more retirement routes one more cycle: a different key,
        // and a statement that no longer matches the re-execution.
        let longer = execute("mul_chain50", 129)?;
        assert_ne!(longer.srel.vk_digest(), vk.vk_digest);
        let refused = |guest, n, statement: &[u8]| {
            verifier(guest, n, statement, &proof)
                .err()
                .map(|e| e.to_string())
        };
        let differs = Some("statement differs from the re-executed guest".to_string());
        assert_eq!(refused("mul_chain50", 129, &w.statement), differs);
        assert_eq!(refused("mul_chain88", 128, &w.statement), differs);
        let mut public = w.statement.clone();
        public[40 + 8 * 10] ^= 1;
        assert_eq!(refused("mul_chain50", 128, &public), differs);
        // A receipt of another execution has other table heights.
        assert_eq!(
            verifier("mul_chain50", 129, &longer.statement, &proof)
                .err()
                .map(|e| e.to_string()),
            Some("wrong RV64IM receipt shape".to_string())
        );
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
            let short = execute("fibonacci", 4).unwrap();
            assert_eq!(short.streams()[0].total_rows(), 1);
            assert_eq!(short.srel.twist_memories[0].name, "block_step");
            assert_eq!(w.streams()[0].total_rows(), 2);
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
            spliff_core::PrivacyMode::default(),
        )
        .unwrap();
        let vk = verifier(guest, 128, &w.statement, &proof).unwrap();
        assert!(vk.verify(&w.statement, &proof));
    }
}

#[test]
#[ignore = "streams 2^24 retirements without a proof"]
fn full_fibonacci_stream() -> Result<()> {
    let n = 1 << 24;
    let w = execute("fibonacci", n)?;
    let table = &w.srel.tables[0];
    let rows = w.streams[0].total_rows() as usize;
    assert_eq!(table.num_wires, 1222);
    assert!(rows * table.num_wires as usize + 2626 < 16 * n + 3000);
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
    // 1,025 complete ten-instruction iterations plus the prologue.
    let n = 10_256;
    let w = execute("ram_pointer_chase", n).unwrap();
    let proof = spliff_prover::folded::prove_folded_1024(
        &spliff_verify::VerifierKey::from_srel(w.srel.clone()),
        &w.statement,
        &w.streams(),
        TerminalProfile::ZeroAbortZk,
    )
    .unwrap();
    let vk = verifier("ram_pointer_chase", n, &w.statement, &proof).unwrap();
    assert!(vk.verify(&w.statement, &proof));
    let mut parsed = SpliffProof::from_bytes(&proof).unwrap();
    assert_eq!(parsed.tables[0].num_panels, 2);
    assert!(!parsed.needs_replay());
    parsed.tables[0].num_panels = 9;
    assert!(!vk.verify(&w.statement, &parsed.to_bytes()));
}

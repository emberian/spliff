//! A path-specialized sBPF relation. The key fixes the instruction classes,
//! routing, memory footprint and byte shifts. Public endpoints are dense row
//! bits. The trace supplies operands, never a trusted result or branch oracle.
//! The two 32-bit Twist lanes of a word share a pointer. An unsplit u64
//! would alias in PM60. Each increment is the exact difference of two
//! unsigned lane values, so its prefix equals the value before the write.
use super::*;
use spliff_core::{
    srel::{Port, WireLink},
    HotwireLinkSpec, ShoutRomSpec,
};
use std::collections::{BTreeMap, HashMap};
use zeroize::Zeroizing;

const STACK: u64 = 2 << 32;
const HEAP: u64 = 3 << 32;
const INPUT: u64 = 4 << 32;
const MAX_STEPS: usize = 65536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V2,
    V3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Op {
    Mov,
    Wide,
    Add,
    Sub,
    ReverseSub,
    Neg,
    And,
    Or,
    Xor,
    Left,
    Right,
    Arsh,
    Hor,
    Endian(bool, u8),
    Mul,
    Div(bool),
    Rem(bool),
    Branch(u8, bool),
    Load(u8),
    Store(u8),
    Exit,
}

#[derive(Clone, Copy)]
struct Insn {
    raw: u64,
    op: Op,
    dst: usize,
    src: usize,
    off: i16,
    imm: u64,
    reg: bool,
}

impl Insn {
    // PQR immediate divisors are either u32 or sign-extended i32.
    fn short_divisor(self) -> bool {
        !self.reg && self.raw & 7 == 6 && matches!(self.op, Op::Div(_) | Op::Rem(_))
    }
    fn rom_immediate(self) -> u64 {
        if self.short_divisor() && matches!(self.op, Op::Div(true) | Op::Rem(true)) {
            // Keep the raw low word. Its sign bit and the unsigned
            // magnitude in the upper word form one contiguous ROM read.
            self.imm as u32 as u64 | ((self.imm as i64).unsigned_abs() << 32)
        } else {
            self.imm
        }
    }
}

fn decode(bytes: &[u8], version: Version) -> Result<Vec<Option<Insn>>> {
    use Op::*;
    if bytes.is_empty() || bytes.len() % 8 != 0 || bytes.len() > 8 * MAX_STEPS {
        return Err("expected nonempty sBPF text, up to 65536 slots of 8 bytes".into());
    }
    let v2 = version == Version::V2;
    let mut rom = vec![None; bytes.len() / 8];
    let mut pc = 0;
    while pc < rom.len() {
        let data = &bytes[8 * pc..8 * pc + 8];
        let raw = u64::from_le_bytes(data.try_into()?);
        let code = data[0];
        let (dst, src) = ((data[1] & 15) as usize, (data[1] >> 4) as usize);
        let off = (raw >> 16) as i16;
        let mut imm = (raw >> 32) as i32 as u64;
        let mut reg = code & 8 != 0;
        let op = match code {
            0x18 if !v2 => {
                let next = bytes.get(8 * pc + 8..8 * pc + 16).ok_or("short LDDW")?;
                if next[..4] != [0; 4] {
                    return Err("invalid LDDW continuation".into());
                }
                imm = (raw >> 32) | u64::from_le_bytes(next.try_into()?);
                reg = false;
                Wide
            }
            0x61 | 0x69 | 0x71 | 0x79 if !v2 => {
                reg = true;
                Load([4, 2, 1, 8][usize::from(code >> 3 & 3)])
            }
            0x62 | 0x6a | 0x72 | 0x7a | 0x63 | 0x6b | 0x73 | 0x7b if !v2 => {
                reg = code & 7 == 3;
                Store([4, 2, 1, 8][usize::from(code >> 3 & 3)])
            }
            0x2c | 0x3c | 0x8c | 0x9c if v2 => Load(match code {
                0x2c => 1,
                0x3c => 2,
                0x8c => 4,
                _ => 8,
            }),
            0x27 | 0x2f | 0x37 | 0x3f | 0x87 | 0x8f | 0x97 | 0x9f if v2 => Store(match code >> 4 {
                2 => 1,
                3 => 2,
                8 => 4,
                _ => 8,
            }),
            0x07 | 0x0f => Add,
            0x17 if v2 => ReverseSub,
            0x17 | 0x1f => Sub,
            0x87 => Neg,
            0x47 | 0x4f => Or,
            0x57 | 0x5f => And,
            0x67 | 0x6f => Left,
            0x77 | 0x7f => Right,
            0xa7 | 0xaf => Xor,
            0xb7 | 0xbf => Mov,
            0xc7 | 0xcf => Arsh,
            0xf7 if v2 => Hor,
            0xd4 | 0xdc if (!v2 || code == 0xdc) && matches!(imm, 16 | 32 | 64) => {
                reg = false;
                Endian(code == 0xdc, imm as u8 / 8)
            }
            0x27 | 0x2f => Mul,
            0x37 | 0x3f => Div(false),
            0x97 | 0x9f => Rem(false),
            // SIMD-0174 is v2 only. v3 assigns class 6 to JMP32.
            0x96 | 0x9e if v2 => Mul,
            0x56 | 0x5e | 0x76 | 0x7e if v2 => {
                imm &= u32::MAX as u64;
                if code & 32 == 0 {
                    Div(false)
                } else {
                    Rem(false)
                }
            }
            0xd6 | 0xde if v2 => Div(true),
            0xf6 | 0xfe if v2 => Rem(true),
            0x95 => Exit,
            0x05 => Branch(0, false),
            _ if (code & 7 == 5 || (!v2 && code & 7 == 6))
                && matches!(code >> 4,1..=3|5..=7|10..=13) =>
            {
                Branch(code >> 4, code & 7 == 6)
            }
            _ => return Err(format!("unsupported {version:?} opcode {code:#04x} at {pc}").into()),
        };
        if dst > 10
            || src > 10
            || (dst == 10 && !matches!(op, Store(_)) && !(v2 && code == 7 && imm % 64 == 0))
            || (!reg && matches!(op, Left | Right | Arsh) && imm >= 64)
            || (!reg && matches!(op, Div(_) | Rem(_)) && imm == 0)
            || (op == Exit && raw != 0x95)
        {
            return Err(format!("invalid operands at {pc}").into());
        }
        rom[pc] = Some(Insn {
            raw,
            op,
            dst,
            src,
            off,
            imm,
            reg,
        });
        pc += if op == Wide { 2 } else { 1 };
    }
    for (i, insn) in rom.iter().enumerate() {
        if let Some(Insn {
            op: Branch(..),
            off,
            ..
        }) = insn
        {
            let target = (i + 1)
                .checked_add_signed(*off as isize)
                .ok_or("negative branch target")?;
            if !matches!(rom.get(target), Some(Some(_))) {
                return Err("branch outside text or into LDDW".into());
            }
        }
    }
    Ok(rom)
}

#[derive(Clone, Copy)]
struct Access {
    addr: u64,
    old: u64,
    new: u64,
}

#[derive(Default)]
struct Ram {
    words: HashMap<u64, u64>,
    accesses: Vec<Access>,
    input: usize,
    writable: Vec<std::ops::Range<u64>>,
}
impl Ram {
    fn record(&mut self, addr: u64, new: u64) -> usize {
        let old = self.words.insert(addr, new).unwrap_or_default();
        self.accesses.push(Access {
            addr: ram_cell(addr),
            old,
            new,
        });
        self.accesses.len() - 1
    }
    fn access(&mut self, addr: u64, n: u8, write: Option<u64>, v: Version) -> Result<u64> {
        let end = addr.checked_add(n.into()).ok_or("address overflow")?;
        let frame = if v == Version::V3 { 4096 } else { 64 * 4096 };
        if !(addr >= STACK && end <= STACK + frame
            || addr >= HEAP && end <= HEAP + 32768
            || addr >= INPUT
                && end <= INPUT + self.input as u64
                && (write.is_none()
                    || self
                        .writable
                        .iter()
                        .any(|r| r.start <= addr && end <= r.end)))
        {
            return Err("unmapped or read-only sBPF access".into());
        }
        let mut result = 0;
        let mut i = 0;
        while i < n {
            let a = addr + u64::from(i);
            let lo = (a & 7) as u8;
            let len = (n - i).min(8 - lo);
            let mask = u64::MAX >> (64 - 8 * len);
            let base = a & !7;
            let cell = self.words.entry(base).or_default();
            let old = *cell;
            result |= ((old >> (8 * lo)) & mask) << (8 * i);
            let new = write.map_or(old, |x| {
                (old & !(mask << (8 * lo))) | (((x >> (8 * i)) & mask) << (8 * lo))
            });
            *cell = new;
            self.accesses.push(Access {
                addr: ram_cell(base),
                old,
                new,
            });
            i += len;
        }
        Ok(result)
    }
}

struct Step {
    pc: usize,
    next: usize,
    insn: Insn,
    x: u64,
    y: u64,
    z: u64,
    taken: bool,
    addr: u64,
    mem: usize,
    dst_row: u32,
}

fn condition(test: u8, narrow: bool, x: u64, y: u64) -> bool {
    let (a, b, s, t) = if narrow {
        (
            x as u32 as u64,
            y as u32 as u64,
            x as i32 as i64,
            y as i32 as i64,
        )
    } else {
        (x, y, x as i64, y as i64)
    };
    match test {
        0 => true,
        1 => a == b,
        2 => a > b,
        3 => a >= b,
        5 => a != b,
        6 => s > t,
        7 => s >= t,
        10 => a < b,
        11 => a <= b,
        12 => s < t,
        13 => s <= t,
        _ => unreachable!(),
    }
}

struct Run {
    steps: Vec<Step>,
    regs: Vec<Access>,
    result: u64,
}
fn run(rom: &[Option<Insn>], version: Version, ram: &mut Ram, limit: usize) -> Result<Run> {
    use Op::*;
    if !(1..=MAX_STEPS).contains(&limit) {
        return Err("invalid sBPF step bound".into());
    }
    let mut r = [0u64; 11];
    let mut pc = 0;
    let capacity = rom.len().min(limit);
    let mut regs = Vec::with_capacity(2 + 2 * capacity);
    r[1] = INPUT;
    r[10] = STACK
        + if version == Version::V2 {
            64 * 4096
        } else {
            4096
        };
    for i in [1, 10] {
        regs.push(Access {
            addr: i as u64,
            old: 0,
            new: r[i],
        });
    }
    let mut steps = Vec::with_capacity(capacity);
    for _ in 0..limit {
        let d = rom.get(pc).copied().flatten().ok_or("invalid sBPF PC")?;
        let (x, src) = (r[d.dst], r[d.src]);
        let y = if d.reg { src } else { d.imm };
        let mut next = pc + 1;
        let mut taken = false;
        let mut addr = 0;
        let mem = ram.accesses.len();
        let z = match d.op {
            Mov => y,
            Wide => {
                next += 1;
                y
            }
            Add => x.wrapping_add(y),
            Sub => x.wrapping_sub(y),
            ReverseSub => y.wrapping_sub(x),
            Neg => x.wrapping_neg(),
            And => x & y,
            Or => x | y,
            Xor => x ^ y,
            Hor => x | (y << 32),
            Left => x.wrapping_shl(y as u32),
            Right => x.wrapping_shr(y as u32),
            Arsh => (x as i64).wrapping_shr(y as u32) as u64,
            Endian(be, n) => {
                let a = x << (64 - 8 * n);
                if be {
                    a.swap_bytes()
                } else {
                    a >> (64 - 8 * n)
                }
            }
            Mul => x.wrapping_mul(y),
            Div(signed) | Rem(signed) => {
                if y == 0 || signed && x == 1 << 63 && y == u64::MAX {
                    return Err("sBPF division trap".into());
                }
                match (signed, d.op) {
                    (true, Div(_)) => ((x as i64) / (y as i64)) as u64,
                    (true, _) => ((x as i64) % (y as i64)) as u64,
                    (false, Div(_)) => x / y,
                    _ => x % y,
                }
            }
            Branch(test, narrow) => {
                taken = condition(test, narrow, x, y);
                if taken {
                    next = next
                        .checked_add_signed(d.off as isize)
                        .ok_or("branch underflow")?;
                }
                x
            }
            Load(n) => {
                addr = y.wrapping_add_signed(d.off.into());
                ram.access(addr, n, None, version)?
            }
            Store(n) => {
                addr = x.wrapping_add_signed(d.off.into());
                ram.access(addr, n, Some(y), version)?;
                x
            }
            Exit => x,
        };
        // Only register operands need a source read. The destination event
        // also reads the old value, including when src and dst coincide.
        if d.reg && d.src != d.dst {
            regs.push(Access {
                addr: d.src as u64,
                old: src,
                new: src,
            });
        }
        let dst_row = regs.len() as u32;
        regs.push(Access {
            addr: d.dst as u64,
            old: x,
            new: z,
        });
        r[d.dst] = z;
        steps.push(Step {
            pc,
            next,
            insn: d,
            x,
            y,
            z,
            taken,
            addr,
            mem,
            dst_row,
        });
        pc = next;
        if d.op == Exit {
            return Ok(Run {
                steps,
                regs,
                result: r[0],
            });
        }
    }
    Err("sBPF instruction limit reached".into())
}

// The arithmetic builder records the same bit allocation used by the
// streaming writer. The arithmetic results are independent of the key.
#[derive(Clone, Copy)]
struct Word {
    w: u32,
    v: u64,
}
impl Word {
    fn limb(self, offset: u32, n: u8) -> Self {
        Self {
            w: self.w + offset,
            v: (self.v >> offset) & (u64::MAX >> (64 - n)),
        }
    }
}
struct Circuit {
    t: TableSpec,
    fields: Vec<(u64, u8)>,
    products: Vec<(u32, u32, u32, u8, u8)>,
    // After the first row of an instruction shape, only collect field values.
    replay: bool,
}

impl Circuit {
    fn new(name: &str) -> Self {
        Self {
            t: table(name, 0),
            fields: vec![],
            products: vec![],
            replay: false,
        }
    }
    fn output(self, w: &mut Witness, data: Vec<u8>) -> Result<u16> {
        let slabs = Slabs::pack(1, self.t.num_hints as usize, |_, row| {
            write_fields(row, &self.fields);
            Ok(())
        })?;
        Ok(w.with_outputs(self.t, slabs, Some(data), 1))
    }
    fn bits(&mut self, v: u64, n: u8) -> Word {
        self.fields.push((v, n));
        if self.replay {
            return Word { w: 0, v };
        }
        let w = self.t.num_wires;
        for _ in 0..n {
            self.t.forward_schedule.push(BitSliceOp::Hint {
                dst: self.t.num_wires,
                hint_idx: self.t.num_hints,
            });
            self.t.num_wires += 1;
            self.t.num_hints += 1;
        }
        Word { w, v }
    }
    fn word(&mut self, v: u64) -> Word {
        self.bits(v, 64)
    }
    fn match_bits(&mut self, a: u32, n: u32, expected: impl Fn(u32) -> u32) {
        if self.replay {
            return;
        }
        for start in (0..n).step_by(32) {
            let limb = start..n.min(start + 32);
            self.t
                .constraints
                .push(SparseRow::weighted(limb.flat_map(|j| {
                    let shift = (j - start) as u8;
                    [(a + j, 1, shift), (expected(j), -1, shift)]
                })));
        }
    }
    fn equal(&mut self, a: u32, b: u32, n: u32) {
        self.match_bits(a, n, |j| b + j);
    }
    fn fixed(&mut self, a: u32, v: u64, n: u32) {
        self.match_bits(a, n, |j| (v >> j & 1) as u32);
    }
    // Doubling both inputs makes SkipAdd expose XOR and carry. The
    // integer equation pins both outputs without a multiplication gate.
    fn half_add(&mut self, a: u32, b: u32, lo: u32, hi: u32) {
        self.t.forward_schedule.push(BitSliceOp::SkipAdd {
            dst_lo: lo,
            dst_hi: hi,
            inputs: [a, a, b, b, 0, 0, 0],
        });
        linear(&mut self.t, [(a, 1), (b, 1), (lo, -1), (hi, -2)]);
    }
    fn add(&mut self, a: Word, b: Word, c: Word) -> u32 {
        let base = self.bits(crate::add64_carries(a.v, b.v), 2).w;
        if !self.replay {
            crate::add64(&mut self.t, a.w, b.w, c.w, base);
        }
        base
    }
    // b + diff = a modulo the comparison width. Its final carry is [a < b].
    fn subtract(&mut self, a: Word, b: Word, narrow: bool) -> (Word, u32) {
        let v = a.v.wrapping_sub(b.v);
        if !narrow {
            let diff = self.word(v);
            return (diff, self.add(b, diff, a) + 1);
        }
        let diff = self.bits(v as u32 as u64, 32);
        let carry = self.bits(u64::from((a.v as u32) < b.v as u32), 1).w;
        if !self.replay {
            let terms = (0..32).flat_map(|i| {
                [
                    (b.w + i, 1, i as u8),
                    (diff.w + i, 1, i as u8),
                    (a.w + i, -1, i as u8),
                ]
            });
            self.t
                .constraints
                .push(SparseRow::weighted(terms.chain([(carry, -1, 32)])));
        }
        (diff, carry)
    }
    // For n = 32 or 64, popcount(x) + n - 1 crosses n exactly when x != 0.
    fn nonzero(&mut self, x: Word, n: u32) -> u32 {
        let count = x.v.count_ones() + n - 1;
        let width = n.ilog2();
        let base = self.bits(count.into(), (width + 1) as u8).w;
        if !self.replay {
            linear(
                &mut self.t,
                (x.w..x.w + n)
                    .map(|w| (w, 1))
                    .chain([(1, (n - 1) as i8)])
                    .chain((0..=width).map(|i| (base + i, -(1 << i)))),
            );
        }
        base + width
    }
    fn branch(&mut self, a: Word, b: Word, test: u8, narrow: bool, taken: u32) {
        if test == 0 {
            self.fixed(taken, 1, 1);
            return;
        }
        let reverse = matches!(test, 2 | 6 | 11 | 13);
        let (x, y) = if reverse { (b, a) } else { (a, b) };
        let (diff, lt) = self.subtract(x, y, narrow);
        let n = if narrow { 32 } else { 64 };
        let bit = if matches!(test, 1 | 5) {
            self.nonzero(diff, n)
        } else {
            lt
        };
        if self.replay {
            return;
        }
        let mut cmp = vec![(bit, 1)];
        if matches!(test, 6 | 7 | 12 | 13) {
            cmp.extend([(x.w + n - 1, 1), (y.w + n - 1, -1)]);
        }
        if matches!(test, 1 | 3 | 7 | 11 | 13) {
            cmp.extend([(taken, 1), (1, -1)]);
        } else {
            cmp.push((taken, -1));
        }
        linear(&mut self.t, cmp);
    }
    fn multiply(&mut self, a: Word, na: u8, b: Word, nb: u8) -> Word {
        let p = self.bits(a.v * b.v, na + nb);
        if !self.replay {
            self.products.push((a.w, b.w, p.w, na, nb));
        }
        p
    }
    // out = x - 2 * sign * x mod 2^64. Each signed column is either
    // x_i - borrow or -x_i - borrow, so one outgoing borrow suffices.
    fn signed(&mut self, x: Word, sign: Word, out: Word) {
        let mut borrow = Word { w: 0, v: 0 };
        for off in [0, 32] {
            let limb = x.limb(off, 32);
            let mask = self.multiply(sign, 1, limb, 32);
            let next = self.bits(u64::from(limb.v < 2 * mask.v + borrow.v), 1);
            if !self.replay {
                let terms = (0..32)
                    .flat_map(|i| [(limb.w + i, 1, i as u8), (out.w + off + i, -1, i as u8)]);
                self.t.constraints.push(SparseRow::weighted(
                    terms
                        .chain((0..33).map(|i| (mask.w + i, -2, i as u8)))
                        .chain([(borrow.w, -1, 0), (next.w, 1, 32)]),
                ));
            }
            borrow = next;
        }
    }
    fn magnitude(&mut self, x: Word) -> Word {
        let out = self.word((x.v as i64).unsigned_abs());
        self.signed(x, x.limb(63, 1), out);
        out
    }
    // Split the multiplicand at bit 37. The low limb fits with 22 bits
    // of the multiplier, the high one with 32. These five rectangles
    // cover the full product exactly and each fits in 59 bits. For MUL
    // split at 35 and trim both factors to the surviving low bits.
    fn product(
        &mut self,
        a: Word,
        b: Word,
        rem: Option<Word>,
        out: Word,
        short: bool,
    ) -> Result<()> {
        // (offset of a, width of a, offset of b, width of b)
        let tiles: &[(u32, u8, u32, u8)] = match (rem, short) {
            (None, _) => &[
                (0, 35, 0, 24),
                (0, 35, 24, 24),
                (0, 16, 48, 16),
                (35, 29, 0, 29),
            ],
            (Some(_), true) => &[(0, 27, 0, 32), (27, 27, 0, 32), (54, 10, 0, 32)],
            (Some(_), false) => &[
                (0, 37, 0, 22),
                (0, 37, 22, 22),
                (0, 37, 44, 20),
                (37, 27, 0, 32),
                (37, 27, 32, 32),
            ],
        };
        let mut cols = [Vec::new(), Vec::new()];
        let mut sums = [0u64; 2];
        for &(oa, na, ob, nb) in tiles {
            let p = self.multiply(a.limb(oa, na), na, b.limb(ob, nb), nb);
            let shifted = u128::from(p.v) << (oa + ob);
            if rem.is_some() && shifted >> 64 != 0 {
                return Err("sBPF division product overflow".into());
            }
            sums[0] += shifted as u32 as u64;
            sums[1] += shifted as u64 >> 32;
            if !self.replay {
                for k in 0..u32::from(na + nb) {
                    let pos = oa + ob + k;
                    if pos < 64 {
                        cols[pos as usize / 32].push((p.w + k, 1, (pos % 32) as u8));
                    } else if rem.is_some() {
                        // Any high bit contributes more than the entire
                        // target limb. All addends are nonnegative.
                        cols[1].push((p.w + k, 1, 32));
                    }
                }
            }
        }
        // At most five product slices, one remainder and the incoming
        // carry. Division admits no carry out of the upper column.
        let mut carry = Word { w: 0, v: 0 };
        for (j, mut eq) in cols.into_iter().enumerate() {
            let off = j as u32 * 32;
            let sum = sums[j] + carry.v + rem.map_or(0, |r| r.limb(off, 32).v);
            if sum as u32 as u64 != out.limb(off, 32).v
                || (rem.is_some() && j == 1 && sum >> 32 != 0)
            {
                return Err("sBPF product column mismatch".into());
            }
            let next = (j == 0 || rem.is_none()).then(|| self.bits(sum >> 32, 3));
            if !self.replay {
                if j != 0 {
                    eq.extend((0..3).map(|i| (carry.w + i, 1, i as u8)));
                }
                if let Some(r) = rem {
                    eq.extend((0..32).map(|i| (r.w + off + i, 1, i as u8)));
                }
                eq.extend((0..32).map(|i| (out.w + off + i, -1, i as u8)));
                if let Some(c) = next {
                    eq.extend((0..3).map(|i| (c.w + i, -1, 32 + i as u8)));
                }
                self.t.constraints.push(SparseRow::weighted(eq));
            }
            if let Some(c) = next {
                carry = c;
            }
        }
        Ok(())
    }
    fn division(&mut self, x: Word, z: Word, step: &Step, signed: bool) -> Result<()> {
        let short = step.insn.short_divisor();
        let rem = matches!(step.insn.op, Op::Rem(_));
        let (b, sy) = if short && signed {
            let sign = self.bits(step.y >> 63, 1);
            (self.bits((step.y as i64).unsigned_abs(), 32), sign)
        } else {
            let y = self.bits(step.y, if short { 32 } else { 64 });
            (if signed { self.magnitude(y) } else { y }, y.limb(63, 1))
        };
        let a = if signed { self.magnitude(x) } else { x };
        let q = if signed || rem {
            self.word(a.v / b.v)
        } else {
            z
        };
        let r = if signed || !rem {
            self.word(a.v % b.v)
        } else {
            z
        };
        self.product(q, b, Some(r), a, short)?;
        if short {
            self.fixed(r.w + 32, 0, 32);
        }
        let (_, lt) = self.subtract(r, b, short);
        self.fixed(lt, 1, 1);
        if signed {
            let sx = x.limb(63, 1);
            let sq = Word {
                w: self.t.num_wires,
                v: sx.v ^ sy.v,
            };
            if !self.replay {
                self.t.num_wires += 2;
                self.half_add(sx.w, sy.w, sq.w, sq.w + 1);
            }
            // A positive quotient of 2^63 traps, including for SREM.
            let slack = self.bits(sq.v.checked_sub(q.v >> 63).ok_or("sBPF division trap")?, 1);
            if !self.replay {
                linear(&mut self.t, [(sq.w, 1), (q.w + 63, -1), (slack.w, -1)]);
            }
            if rem {
                self.signed(r, sx, z);
            } else {
                self.signed(q, sq, z);
            }
        }
        Ok(())
    }
}

fn write_fields(r: &mut Row, fields: &[(u64, u8)]) {
    for &(v, n) in fields {
        r.put(v, n as usize);
    }
}

fn plus(Port(t, r, w): Port, bits: usize) -> Port {
    Port(t, r, w + bits as u32)
}
fn byte_port(p: Port, n: usize) -> Port {
    plus(p, 8 * n)
}
fn connect(w: &mut Witness, link: WireLink) {
    w.srel.hotwire.as_mut().unwrap().bindings.push(link);
}
fn pin(w: &mut Witness, p: Port, bits: u8, value: u64) {
    connect(w, WireLink::Pin(p, bits, value));
}
fn tie(w: &mut Witness, a: Port, b: Port, n: u16) {
    connect(w, WireLink::Copy(a, b, n));
}

// Store complete 32-lane planes once. Repeated prover passes can copy
// aligned panels directly, and an arbitrary slice joins at most two words.
struct Slabs {
    rows: usize,
    planes: Zeroizing<Vec<u32>>,
}
impl Slabs {
    fn pack(
        rows: usize,
        width: usize,
        mut write: impl FnMut(usize, &mut Row) -> Result<()>,
    ) -> Result<Self> {
        let pitch = rows.div_ceil(32);
        let words = width.div_ceil(64);
        let mut planes = Zeroizing::new(vec![0u32; width * pitch]);
        let mut tile = Zeroizing::new(vec![0u64; words * rows.min(32)]);
        for group in 0..pitch {
            let start = 32 * group;
            let n = (rows - start).min(32);
            tile.fill(0);
            for (lane, data) in tile.chunks_exact_mut(words).take(n).enumerate() {
                let mut row = Row { data, pos: 0 };
                write(start + lane, &mut row)?;
                assert_eq!(row.pos, width);
            }
            for (j, field) in planes.chunks_mut(64 * pitch).enumerate() {
                if n == 1 {
                    for (i, dst) in field.chunks_exact_mut(pitch).enumerate() {
                        dst[group] = (tile[j] >> i & 1) as u32;
                    }
                    continue;
                }
                let mut bits = [0; 32];
                for (v, row) in bits.iter_mut().zip(tile.chunks_exact(words)) {
                    *v = row[j];
                }
                crate::planes::transpose_pair(&mut bits);
                let (lo, hi) = field.split_at_mut(field.len().min(32 * pitch));
                for (dst, &v) in lo.chunks_exact_mut(pitch).zip(&bits) {
                    dst[group] = v as u32;
                }
                for (dst, &v) in hi.chunks_exact_mut(pitch).zip(&bits) {
                    dst[group] = (v >> 32) as u32;
                }
            }
        }
        Ok(Self { rows, planes })
    }
}

impl TableInputStream for Slabs {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        public.fill(0);
        let pitch = self.rows.div_ceil(32);
        let stride = n.div_ceil(32);
        let (out, tail) = hints.split_at_mut(self.planes.len() / pitch * stride);
        tail.fill(0);
        if n == 0 {
            return;
        }
        if n == self.rows {
            out.copy_from_slice(&self.planes);
            return;
        }
        let (first, shift) = (start as usize / 32, start % 32);
        let mask = u32::MAX >> ((32 - n % 32) % 32);
        for (src, dst) in self
            .planes
            .chunks_exact(pitch)
            .zip(out.chunks_exact_mut(stride))
        {
            let src = &src[first..];
            if shift == 0 {
                dst.copy_from_slice(&src[..stride]);
            } else {
                for (i, v) in dst.iter_mut().enumerate() {
                    let next = src.get(i + 1).copied().unwrap_or(0);
                    *v = (src[i] >> shift) | (next << (32 - shift));
                }
            }
            dst[stride - 1] &= mask;
        }
    }
}

fn log(n: usize) -> u8 {
    n.next_power_of_two().ilog2().max(1) as u8
}

// The entire radix-four pointer fits in one pin. No binary address copy
// is needed in a table whose footprint is fixed by the key.
fn selector(value: u64, bits: u8) -> u64 {
    assert!(value >> bits == 0);
    let mut mask = 0;
    for j in (0..bits).step_by(2) {
        mask |= 1 << (2 * j + ((value >> j) & 3) as u8);
    }
    mask
}
const OLD: u32 = 2;
const NEW: u32 = 66;
const ADDRESS: u32 = 130;
const REG_BITS: u8 = 4;
const RAM_BITS: u8 = 17;

// Every mapped region fits in 2^15 aligned cells. Keep the region tag
// and all intra-region word bits, omitting only the gap between them.
fn ram_cell(addr: u64) -> u64 {
    assert!((2..=4).contains(&(addr >> 32)) && (addr as u32) < 1 << 18);
    ((addr >> 32) - 2) << 15 | (addr as u32 >> 3) as u64
}
fn memory(w: &mut Witness, name: &str, bits: u8, events: &[Access]) -> Result<u16> {
    let mut t = table(name, 128 + 2 * u32::from(bits));
    let ptr = pointer(&mut t, ADDRESS, bits);
    let slabs = Slabs::pack(events.len(), t.num_hints as usize, |i, row| {
        let event = events[i];
        row.put(event.old, 64);
        row.put(event.new, 64);
        row.put(selector(event.addr, bits), 2 * bits as usize);
        Ok(())
    })?;
    let id = w.push(t, slabs);
    for limb in 0..2 {
        let delta_wires = (0..32)
            .flat_map(|i| {
                let k = 32 * limb + i;
                [(NEW + k, 1i64 << i), (OLD + k, -(1i64 << i))]
            })
            .collect();
        let index = w.srel.twist_memories.len() as u16;
        w.srel.twist_memories.push(TwistMemSpec {
            name: format!("{name}_{limb}"),
            log_cells: bits,
            block_words: 2,
            accessor_table: id,
            addr_chunks: ptr.clone(),
            delta_wires,
        });
        connect(w, WireLink::Memory(index, OLD + 32 * limb, 32));
    }
    Ok(id)
}

// The first ROM column binds opcode, both register indices and off16.
// The other two hold the decoded immediate, including LDDW continuation
// and the version-specific extension of 32-bit immediates.
const OPCODE: u32 = 2;
const OFF: u32 = 18;
const IMM: u32 = 34;
const FPC: u32 = 98;
fn fetch(w: &mut Witness, rom: &[Option<Insn>], steps: &[Step], pc_bits: u8) -> Result<u16> {
    let bits = log(rom.len()).max(3);
    let base = FPC + u32::from(pc_bits);
    let mut t = table("sbpf_fetch", base - 2 + 2 * u32::from(bits));
    let addr = pointer(&mut t, base, bits);
    decode_pointer(&mut t, &addr, FPC);
    if pc_bits > bits {
        linear(&mut t, [(FPC + u32::from(bits), 1)]);
    }
    let mut cols = vec![vec![0i64; 1 << bits]; 3];
    for (i, d) in rom.iter().enumerate() {
        if let Some(d) = d {
            cols[0][i] = d.raw as u32 as i64;
            cols[1][i] = d.imm as u32 as i64;
            cols[2][i] = (d.rom_immediate() >> 32) as i64;
        }
    }
    let slabs = Slabs::pack(steps.len(), t.num_hints as usize, |i, row| {
        let s = &steps[i];
        row.put(s.insn.raw as u32 as u64, 32);
        row.put(s.insn.rom_immediate(), 64);
        row.put(s.pc as u64, pc_bits as usize);
        row.put(selector(s.pc as u64, bits), 2 * bits as usize);
        Ok(())
    })?;
    let id = w.push(t, slabs);
    let index = w.srel.shout_roms.len() as u16;
    w.srel.shout_roms.push(ShoutRomSpec {
        name: "sbpf_program".into(),
        log_entries: bits,
        value_cols: cols,
        reader_table: id,
        addr_chunks: addr,
        virtual_out_id: index,
    });
    for (j, base) in [OPCODE, IMM, IMM + 32].into_iter().enumerate() {
        connect(w, WireLink::Rom(index, j as u16, base, 32));
    }
    Ok(id)
}

// Read-modify-write rows keep X and Z adjacent, like OLD and NEW.
const X: u32 = 2;
const Z: u32 = X + 64;
const Y: u32 = Z + 64;
const DISP: u32 = X + 64;
const EFFECTIVE: u32 = DISP + 16;

fn kernel_name(op: Op) -> &'static str {
    use Op::*;
    match op {
        Add => "sbpf_add64",
        Sub | ReverseSub => "sbpf_sub64",
        Branch(..) => "sbpf_branch",
        Load(_) => "sbpf_load",
        Store(_) => "sbpf_store",
        Mul | Div(_) | Rem(_) => "sbpf_muldiv",
        Exit => "sbpf_exit",
        _ => "sbpf_alu",
    }
}

fn kernel(c: &mut Circuit, step: &Step, pc_bits: u8, time: u8, cycle: usize) -> Result<u32> {
    use Op::*;
    let d = step.insn;
    let mut taken = 1;
    match d.op {
        // Pure copies go directly between ROM and register ports.
        Mov | Wide | Exit | Branch(0, _) => {}
        Branch(test, narrow) => {
            let n = if narrow { 32 } else { 64 };
            let mask = u64::MAX >> (64 - n);
            let x = c.bits(step.x & mask, n);
            let y = c.bits(step.y & mask, n);
            taken = c.bits(step.taken as u64, 1).w;
            c.branch(x, y, test, narrow, taken);
        }
        Load(_) | Store(_) => {
            let base = if matches!(d.op, Store(_)) {
                step.x
            } else {
                step.y
            };
            c.word(base);
            c.bits(d.off as u16 as u64, 16);
            c.bits(step.addr, 35);
            if !c.replay {
                // Every mapped address is more than 2^15 from either
                // endpoint of [0, 2^35). Subtracting off16 cannot wrap.
                linear(&mut c.t, (X + 35..X + 64).map(|w| (w, 1)));
                let terms =
                    (0..35).flat_map(|i| [(X + i, 1, i as u8), (EFFECTIVE + i, -1, i as u8)]);
                c.t.constraints.push(SparseRow::weighted(
                    terms.chain((0..16).map(|i| (DISP + i, if i == 15 { -1 } else { 1 }, i as u8))),
                ));
            }
        }
        Xor => {
            c.word(step.x);
            if !c.replay {
                c.t.num_wires += 64; // Z is generated by the half adders.
            }
            c.word(step.y);
            if !c.replay {
                c.t.num_wires += 64;
                for j in 0..64 {
                    c.half_add(X + j, Y + j, Z + j, Y + 64 + j);
                }
            }
        }
        Neg | Endian(..) | Left | Right | Arsh => {
            c.word(step.x);
            c.word(step.z);
            if d.op == Neg {
                let carry = c.bits(crate::add64_carries(step.x, step.z), 2);
                if !c.replay {
                    for j in 0..2 {
                        let cin = if j == 0 { 0 } else { carry.w };
                        let terms = (0..32).flat_map(|i| {
                            let k = j * 32 + i;
                            [(X + k, 1, i as u8), (Z + k, 1, i as u8)]
                        });
                        c.t.constraints.push(SparseRow::weighted(
                            terms.chain([(cin, 1, 0), (carry.w + j, -1, 32)]),
                        ));
                    }
                }
            } else if !c.replay {
                let s = (step.y & 63) as u32;
                c.match_bits(Z, 64, |i| match d.op {
                    Endian(be, n) => {
                        let n = u32::from(n);
                        if i >= 8 * n {
                            0
                        } else if be {
                            X + 8 * (n - 1 - i / 8) + i % 8
                        } else {
                            X + i
                        }
                    }
                    Left if i >= s => X + i - s,
                    Right | Arsh if i + s < 64 => X + i + s,
                    Arsh => X + 63,
                    _ => 0,
                });
            }
        }
        Div(signed) | Rem(signed) => {
            let x = c.word(step.x);
            let z = c.word(step.z);
            c.division(x, z, step, signed)?;
        }
        Add | Sub | ReverseSub | Hor | And | Or | Mul => {
            let x = c.word(step.x);
            let z = c.word(step.z);
            let y = if d.op == Hor {
                c.bits(step.y as u32 as u64, 32)
            } else {
                c.word(step.y)
            };
            match d.op {
                Add => {
                    c.add(x, y, z);
                }
                Sub => {
                    c.add(y, z, x);
                }
                ReverseSub => {
                    c.add(x, z, y);
                }
                Mul => c.product(x, y, None, z, false)?,
                And | Or | Hor if !c.replay => {
                    let lo = if d.op == Hor { 32 } else { 0 };
                    c.equal(X, Z, lo);
                    for j in lo..64 {
                        let (a, b) = (X + j, Y + j - lo);
                        let terms = if d.op == And {
                            vec![(Z + j, 1)]
                        } else {
                            vec![(a, 1), (b, 1), (Z + j, -1)]
                        };
                        c.t.constraints.push(SparseRow::product(terms, a, b));
                    }
                }
                And | Or | Hor => {}
                _ => unreachable!(),
            }
        }
    }
    // Hotwire equates each successor to the next fetch in cycle order.
    // The extra representable slot accommodates an EXIT at the ROM end.
    let ip = c.bits(step.pc as u64, pc_bits).w;
    let next = c.bits(step.next as u64, pc_bits).w;
    if !c.replay {
        let mut pc = vec![(1, if d.op == Wide { 2 } else { 1 }, 0)];
        for j in 0..u32::from(pc_bits) {
            pc.extend([(ip + j, 1, j as u8), (next + j, -1, j as u8)]);
        }
        if matches!(d.op, Branch(..)) {
            for i in 0..16 {
                if (d.off >> i) & 1 != 0 {
                    pc.push((taken, if i == 15 { -1 } else { 1 }, i));
                }
            }
        }
        c.t.constraints.push(SparseRow::weighted(pc));
    }
    c.bits(selector(cycle as u64, time), 2 * time);
    Ok(ip)
}

// A read leaves its entire cell unchanged. A write copies both untouched
// intervals and replaces exactly the bytes covered by the store.
fn access_links(w: &mut Witness, ram: u16, s: &Step, width: u8, value: Port) {
    let store = matches!(s.insn.op, Op::Store(_));
    let mut done = 0;
    while done < width {
        let addr = s.addr + u64::from(done);
        let row = s.mem as u32 + u32::from(done != 0);
        let p = |wire| Port(ram, row, wire);
        pin(
            w,
            p(ADDRESS),
            2 * RAM_BITS,
            selector(ram_cell(addr), RAM_BITS),
        );
        let start = (addr & 7) as u8;
        let len = (8 - start).min(width - done);
        let finish = start + len;
        let v = byte_port(value, done as usize);
        if store {
            if start != 0 {
                tie(w, p(OLD), p(NEW), 8 * u16::from(start));
            }
            tie(w, v, byte_port(p(NEW), start as usize), 8 * u16::from(len));
            if finish != 8 {
                let k = 8 * u32::from(finish);
                tie(w, p(OLD + k), p(NEW + k), 8 * u16::from(8 - finish));
            }
        } else {
            tie(w, p(OLD), p(NEW), 64);
            tie(w, byte_port(p(OLD), start as usize), v, 8 * u16::from(len));
        }
        done += len;
    }
    if !store && width != 8 {
        pin(w, byte_port(value, width as usize), 8 * (8 - width), 0);
    }
}

fn instructions(
    w: &mut Witness,
    rom: &[Option<Insn>],
    run: Run,
    version: Version,
    ram: Ram,
    transfer: bool,
) -> Result<u16> {
    use Op::*;
    let Run {
        steps,
        regs,
        result,
    } = run;
    if !steps.last().is_some_and(|s| s.insn.op == Exit) {
        return Err("missing exit".into());
    }
    w.srel
        .hotwire
        .as_mut()
        .unwrap()
        .bindings
        .reserve(6 * steps.len() + 2 * regs.len() + 3 * ram.accesses.len());
    let pc_bits = log(rom.len() + 1).max(3);
    let code = fetch(w, rom, &steps, pc_bits)?;
    pin(w, Port(code, 0, FPC), pc_bits, 0);
    let time = log(steps.len());
    let mut groups = BTreeMap::new();
    for (cycle, s) in steps.iter().enumerate() {
        let d = s.insn;
        let shape = match d.op {
            Left | Right | Arsh => (s.y & 63) as i16,
            Branch(..) => d.off,
            Div(_) | Rem(_) => i16::from(d.short_divisor()),
            _ => 0,
        };
        groups
            .entry((d.op, shape))
            .or_insert_with(Vec::new)
            .push(cycle);
    }
    if groups.len() > 1024 {
        return Err("too many distinct sBPF instruction shapes".into());
    }
    let reg_id = memory(w, "sbpf_registers", REG_BITS, &regs)?;
    let frame = if version == Version::V2 {
        64 * 4096
    } else {
        4096
    };
    for (i, (reg, v)) in [(1, INPUT), (10, STACK + frame)].into_iter().enumerate() {
        pin(w, Port(reg_id, i as u32, NEW), 64, v);
        pin(
            w,
            Port(reg_id, i as u32, ADDRESS),
            2 * REG_BITS,
            selector(reg, REG_BITS),
        );
    }
    let ram_id = w.srel.tables.len() as u16;
    if !ram.accesses.is_empty() {
        memory(w, "sbpf_ram", RAM_BITS, &ram.accesses)?;
    }
    for ((op, _), cycles) in groups {
        let id = u16::try_from(w.srel.tables.len())?;
        let mut c = Circuit::new(kernel_name(op));
        let public = (op == Exit).then(|| {
            c.t.public_ties = 64;
            c.t.num_wires += 64;
            if transfer {
                linear(&mut c.t, (2..66).map(|i| (i, 1)));
            }
            result.to_le_bytes().to_vec()
        });
        let first = cycles[0];
        let ip = kernel(&mut c, &steps[first], pc_bits, time, first)?;
        let next = ip + u32::from(pc_bits);
        let base = next + u32::from(pc_bits);
        let ptr = pointer(&mut c.t, base, time);
        w.srel.hotwire.as_mut().unwrap().regions.push((
            id,
            ptr,
            (ip..next).collect(),
            (next..base).collect(),
        ));
        for &(a, b, out, a_bits, b_bits) in &c.products {
            connect(
                w,
                WireLink::Product {
                    table: id,
                    a,
                    b,
                    out,
                    a_bits,
                    b_bits,
                },
            );
        }
        c.replay = true;
        let inputs = Slabs::pack(cycles.len(), c.t.num_hints as usize, |row, writer| {
            let cycle = cycles[row];
            let s = &steps[cycle];
            if row != 0 {
                c.fields.clear();
                kernel(&mut c, s, pc_bits, time, cycle)?;
            }
            write_fields(writer, &c.fields);
            let d = s.insn;
            let at = |wire| Port(id, row as u32, wire);
            let read = |wire| Port(code, cycle as u32, wire);
            let dst = |wire| Port(reg_id, s.dst_row, wire);
            // Pin the complete routing header, including the displacement
            // whenever the PC equation specializes it.
            let header = if matches!(op, Branch(..)) { 32 } else { 16 };
            pin(w, read(OPCODE), header, d.raw & ((1 << header) - 1));
            pin(w, at(base), 2 * time, selector(cycle as u64, time));
            tie(w, read(FPC), at(ip), pc_bits.into());
            pin(
                w,
                dst(ADDRESS),
                2 * REG_BITS,
                selector(d.dst as u64, REG_BITS),
            );
            let src = if !d.reg {
                read(IMM)
            } else if d.src == d.dst {
                dst(OLD)
            } else {
                let p = |wire| Port(reg_id, s.dst_row - 1, wire);
                pin(
                    w,
                    p(ADDRESS),
                    2 * REG_BITS,
                    selector(d.src as u64, REG_BITS),
                );
                tie(w, p(OLD), p(NEW), 64);
                p(OLD)
            };
            if matches!(op, Branch(..) | Exit | Store(_)) {
                tie(w, dst(OLD), dst(NEW), 64);
            }
            match op {
                Mov | Wide => tie(w, src, dst(NEW), 64),
                Exit => tie(w, dst(OLD), at(2), 64),
                Branch(0, _) => {}
                Branch(_, narrow) => {
                    let n = if narrow { 32 } else { 64 };
                    tie(w, dst(OLD), at(X), n);
                    tie(w, src, at(X + u32::from(n)), n);
                }
                Load(n) | Store(n) => {
                    let (address, value) = if matches!(op, Store(_)) {
                        (dst(OLD), src)
                    } else {
                        (src, dst(NEW))
                    };
                    tie(w, address, at(X), 64);
                    tie(w, read(OFF), at(DISP), 16);
                    pin(w, at(EFFECTIVE), 35, s.addr);
                    access_links(w, ram_id, s, n, value);
                }
                _ => {
                    tie(w, dst(OLD), at(X), 128);
                    match op {
                        Neg => {}
                        Endian(_, n) => pin(w, read(IMM), 32, 8 * u64::from(n)),
                        Left | Right | Arsh => pin(w, src, 6, s.y & 63),
                        Div(true) | Rem(true) if d.short_divisor() => {
                            tie(w, read(IMM + 31), at(Y), 33)
                        }
                        Div(false) | Rem(false) if d.short_divisor() => tie(w, src, at(Y), 32),
                        Hor => tie(w, src, at(Y), 32),
                        _ => tie(w, src, at(Y), 64),
                    }
                }
            }
            Ok(())
        })?;
        w.with_outputs(c.t, inputs, public, 1);
    }
    Ok(ram_id)
}

fn begin(name: &str, version: Version, text: &[u8]) -> Witness {
    let mut w = Witness::new(
        &format!("solana-vm/{version:?}/{name}"),
        blake3::hash(text).as_bytes(),
    );
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![],
    });
    w
}

/// Prove a terminating, single-frame text segment with an empty input region.
pub fn execute(text: &[u8], version: Version, limit: usize) -> Result<Witness> {
    let rom = decode(text, version)?;
    let mut ram = Ram::default();
    let trace = run(&rom, version, &mut ram, limit)?;
    let mut w = begin("text", version, text);
    instructions(&mut w, &rom, trace, version, ram, false)?;
    Ok(w)
}

fn assemble(insns: &[(u8, u8, u8, i16, i32)]) -> Vec<u8> {
    let mut text = Vec::with_capacity(8 * insns.len());
    for &(code, dst, src, off, imm) in insns {
        text.extend([code, dst | (src << 4)]);
        text.extend(off.to_le_bytes());
        text.extend(imm.to_le_bytes());
    }
    text
}

/// The untaken JGE falls through to a multiplication. Returning r0
/// makes the computed value a public endpoint even in a raw-text run.
pub fn arithmetic() -> Result<Witness> {
    execute(
        &assemble(&[
            (0xb7, 0, 0, 0, 255),
            (0x07, 0, 0, 0, 1),
            (0x35, 0, 0, 1, 257),
            (0x27, 0, 0, 0, 257),
            (0x95, 0, 0, 0, 0),
        ]),
        Version::V3,
        5,
    )
}

#[cfg(test)]
mod tests;

// Tokenkeg... (the classic 165-byte SPL account layout).
const TOKEN: Digest = [
    6, 221, 246, 225, 215, 101, 161, 147, 217, 203, 225, 70, 206, 235, 121, 172, 28, 180, 133, 237,
    95, 91, 55, 145, 58, 140, 245, 133, 126, 255, 0, 169,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Account {
    pub key: Digest,
    pub owner: Digest,
    pub lamports: u64,
    pub data: Vec<u8>,
}
impl Account {
    fn image(&self) -> Vec<u8> {
        [
            self.lamports.to_le_bytes().as_slice(),
            &self.data,
            &[0],
            &self.owner,
            &self.key,
        ]
        .concat()
    }
    fn serialized(&self, out: &mut Vec<u8>, signer: bool, writable: bool) -> usize {
        let start = out.len();
        out.extend([255, signer as u8, writable as u8, 0, 0, 0, 0, 0]);
        out.extend(self.key);
        out.extend(self.owner);
        out.extend(self.lamports.to_le_bytes());
        out.extend((self.data.len() as u64).to_le_bytes());
        out.extend(&self.data);
        out.resize(out.len().next_multiple_of(8) + 10240, 0);
        out.extend(u64::MAX.to_le_bytes());
        start
    }
}

#[derive(Clone)]
pub struct Bank {
    pub parent: Digest,
    pub poh: Digest,
    pub signatures: u64,
    pub lattice: [u16; 1024],
}

fn word_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

// Aligned loader serialization. Only the mutable ranges are mapped
// writable. Neither account lengths nor ownership can change here.
struct Input {
    bytes: Vec<u8>,
    starts: [usize; 2],
    amount: usize,
    token: bool,
    text: Vec<u8>,
}
impl Input {
    fn new(accounts: &[Account; 2], amount: u64) -> Result<Self> {
        let token = accounts[0].owner == TOKEN;
        if accounts[0].key == accounts[1].key
            || accounts.iter().any(|a| {
                a.owner != if token { TOKEN } else { [0; 32] }
                    || a.data.len() != if token { 165 } else { 0 }
                    || token && (a.lamports == 0 || a.data[108] != 1 || a.data[109..113] != [0; 4])
            })
        {
            return Err(
                "expected two distinct plain system or initialized non-native SPL accounts".into(),
            );
        }
        let mut bytes = (if token { 3u64 } else { 2 }).to_le_bytes().to_vec();
        let starts = [
            accounts[0].serialized(&mut bytes, !token, true),
            accounts[1].serialized(&mut bytes, false, true),
        ];
        let mut ops = vec![];
        let mut guards = vec![];
        let mut guard = |ops: &mut Vec<_>, insn| {
            guards.push(ops.len());
            ops.push(insn);
        };
        let [a, b] = starts.map(|i| i as i16);
        if token {
            let authority = Account {
                key: accounts[0].data[32..64].try_into()?,
                owner: [0; 32],
                lamports: 0,
                data: vec![],
            };
            let auth = authority.serialized(&mut bytes, true, false) as i16;
            ops.push((0x71, 2, 1, auth + 1, 0));
            guard(&mut ops, (0x15, 2, 0, 0, 0));
            // Both mints and the signed owner must match on all four limbs.
            for j in (0..32).step_by(8) {
                for (left, right) in [(a + 88, b + 88), (a + 120, auth + 8)] {
                    ops.extend([(0x79, 2, 1, left + j, 0), (0x79, 3, 1, right + j, 0)]);
                    guard(&mut ops, (0x5d, 2, 3, 0, 0));
                }
            }
        } else {
            ops.push((0x71, 2, 1, a + 1, 0));
            guard(&mut ops, (0x15, 2, 0, 0, 0));
        }
        bytes.extend((if token { 9u64 } else { 12 }).to_le_bytes());
        if token {
            bytes.push(3);
        } else {
            bytes.extend(2u32.to_le_bytes());
        }
        let offset = bytes.len();
        bytes.extend(amount.to_le_bytes());
        bytes.extend(accounts[0].owner);
        let balance = if token { 88 + 64 } else { 72 };
        ops.extend([
            (0x79, 2, 1, a + balance, 0),
            (0x79, 3, 1, b + balance, 0),
            (0x79, 4, 1, offset as i16, 0),
        ]);
        guard(&mut ops, (0xad, 2, 4, 0, 0));
        ops.extend([(0x1f, 2, 4, 0, 0), (0xbf, 5, 3, 0, 0), (0x0f, 3, 4, 0, 0)]);
        guard(&mut ops, (0xad, 3, 5, 0, 0));
        ops.extend([
            (0x7b, 1, 2, a + balance, 0),
            (0x7b, 1, 3, b + balance, 0),
            (0xb7, 0, 0, 0, 0),
            (0x95, 0, 0, 0, 0),
        ]);
        let fail = ops.len();
        ops.extend([(0xb7, 0, 0, 0, 1), (0x95, 0, 0, 0, 0)]);
        for i in guards {
            ops[i].3 = (fail - 1 - i) as i16;
        }
        Ok(Self {
            bytes,
            starts,
            amount: offset,
            token,
            text: assemble(&ops),
        })
    }
}

fn fixed_bytes(w: &mut Witness, p: Port, data: &[u8]) {
    for (i, b) in data.chunks(8).enumerate() {
        let mut v = [0; 8];
        v[..b.len()].copy_from_slice(b);
        pin(
            w,
            plus(p, 64 * i),
            (b.len() * 8) as u8,
            u64::from_le_bytes(v),
        );
    }
}

// RAM and BLAKE3 consume the same public account wires. For lamports,
// b + amount = a and d + amount = e without overflow imply exact
// conservation even when the combined balance exceeds u64::MAX.
// A token transfer instead fixes every lamport bit on both accounts.
fn account_row(
    w: &mut Witness,
    accounts: &[Account; 4],
    amount: u64,
    token: bool,
) -> Result<([Port; 4], Port)> {
    let len = accounts[0].data.len() + 73;
    let images = accounts.each_ref().map(Account::image);
    let mut public = images.concat();
    public.extend(amount.to_le_bytes());
    let width = public.len() as u32 * 8;
    let mut c = Circuit::new("sbpf_accounts");
    c.t.public_ties = width;
    c.t.num_wires += width;
    let offset = |i: usize| 2 + (i * len * 8) as u32;
    let words = |start: usize| {
        std::array::from_fn::<_, 4, _>(|i| Word {
            w: offset(i) + 8 * start as u32,
            v: word_at(&images[i], start),
        })
    };
    for x in words(0) {
        let nz = c.nonzero(x, 64);
        c.fixed(nz, u64::from(x.v != 0), 1);
    }
    let amt = Word {
        w: offset(4),
        v: amount,
    };
    let [a, b, d, e] = words(if token { 72 } else { 0 });
    for (x, y) in [(b, a), (d, e)] {
        let carry = c.add(x, amt, y);
        c.fixed(carry + 1, 0, 1);
    }
    for i in [0, 2] {
        // Only the transferred u64 may change.
        let changed = if token { 72 * 8 } else { 0 };
        c.equal(offset(i), offset(i + 1), changed);
        let end = changed + 64;
        c.equal(offset(i) + end, offset(i + 1) + end, len as u32 * 8 - end);
        c.fixed(offset(i) + (len as u32 - 65) * 8, 0, 8);
    }
    if token {
        c.equal(offset(0) + 64, offset(2) + 64, 256);
        for i in [0, 2] {
            c.fixed(offset(i) + (8 + 108) * 8, 1, 8);
            c.fixed(offset(i) + (8 + 109) * 8, 0, 32);
        }
    }
    // Do not hand a caller postimages from a guest that returned success
    // without satisfying its transfer contract. Reuse the actual matrix.
    let bits: Vec<_> = public
        .iter()
        .flat_map(|b| (0..8).map(move |i| b >> i & 1 != 0))
        .collect();
    let hints: Vec<_> = c
        .fields
        .iter()
        .flat_map(|&(v, n)| (0..n).map(move |i| v >> i & 1 != 0))
        .collect();
    if !c.t.check_forward_satisfies_matrix(&bits, &hints) {
        return Err("transfer violated the account relation".into());
    }
    let id = c.output(w, public)?;
    Ok((
        std::array::from_fn(|i| Port(id, 0, offset(i))),
        Port(id, 0, amt.w),
    ))
}

// The ABI stores the length between lamports and data, while the
// account hash omits it. Split partial final words at the exact data end.
fn input_links(
    w: &mut Witness,
    input: &Input,
    ram: u16,
    rows: &[(usize, usize, bool)],
    ports: [Port; 4],
    amount: Port,
) {
    let n = if input.token { 165 } else { 0 };
    for &(row, off, post) in rows {
        let addr = |base| Port(ram, row as u32, base);
        pin(
            w,
            addr(ADDRESS),
            2 * RAM_BITS,
            selector(ram_cell(INPUT + off as u64), RAM_BITS),
        );
        if post {
            tie(w, addr(OLD), addr(NEW), 64);
        }
        let word = addr(if post { OLD } else { NEW });
        let mut j = 0;
        while j < 8 {
            let k = off + j;
            let mut end = off + 8;
            let mut source = None;
            for (i, &s) in input.starts.iter().enumerate() {
                let port = ports[2 * i + post as usize];
                for (start, len, dst) in [
                    (s + 8, 32, 41 + n),
                    (s + 40, 32, 9 + n),
                    (s + 72, 8, 0),
                    (s + 88, n, 8),
                ] {
                    if (start..start + len).contains(&k) {
                        source = Some(byte_port(port, dst + k - start));
                        end = end.min(start + len);
                    }
                }
            }
            if (input.amount..input.amount + 8).contains(&k) {
                source = Some(byte_port(amount, k - input.amount));
                end = end.min(input.amount + 8);
            } else if k < input.amount {
                end = end.min(input.amount);
            }
            let dst = byte_port(word, j);
            if let Some(p) = source {
                tie(w, dst, p, (8 * (end - k)) as u16);
            } else {
                fixed_bytes(w, dst, &input.bytes[k..end]);
            }
            j = end - off;
        }
    }
}

// Emit every CV edge and all 32 root blocks. The two supported account
// layouts fit in one BLAKE3 chunk. A zero-lamport side is the identity.
fn account_xof(
    w: &mut Witness,
    accounts: &[Account; 4],
    ports: [Port; 4],
) -> ([Option<u32>; 4], [[u16; 1024]; 4], u16) {
    let id = w.srel.tables.len() as u16;
    let mut blocks = vec![];
    let mut roots = [None; 4];
    let mut values = [[0; 1024]; 4];
    for (i, a) in accounts.iter().enumerate() {
        if a.lamports == 0 {
            continue;
        }
        let input = a.image();
        let first = blocks.len();
        values[i] = xof(&input, &mut blocks);
        let root = blocks.len() - 32;
        roots[i] = Some(root as u32);
        for (j, b) in blocks.iter().enumerate().skip(first) {
            let p = |wire| Port(id, j as u32, wire);
            if j == root {
                // All 32 output blocks share CV, message, length and flags.
                connect(
                    w,
                    WireLink::CopyStride(p(514), Port(id, j as u32 + 1, 514), 832, 31, 1, 1),
                );
            }
            if j <= root {
                if j == first {
                    fixed_bytes(w, p(514), IV.map(u32::to_le_bytes).as_flattened());
                } else {
                    tie(w, p(514), Port(id, j as u32 - 1, 2), 256);
                }
                let len = b.len as usize;
                tie(
                    w,
                    p(770),
                    byte_port(ports[i], 64 * (j - first)),
                    (len * 8) as u16,
                );
                fixed_bytes(w, p(770 + b.len * 8), &[0; 64][len..]);
                pin(w, p(1282), 64, u64::from(b.len) | u64::from(b.flags) << 32);
            }
            pin(w, p(1346), 64, b.counter);
        }
    }
    if !blocks.is_empty() {
        w.packed(hashes::xof_block(), blocks.len(), move |out| {
            out.words(28, |i, j| blocks[i].field(j));
        });
    }
    (roots, values, id)
}

fn lattice_bytes(a: &[u16]) -> Vec<u8> {
    a.iter().copied().flat_map(u16::to_le_bytes).collect()
}

fn bank_transition(
    w: &mut Witness,
    bank: &Bank,
    accounts: &[Account; 4],
    ports: [Port; 4],
) -> Result<Digest> {
    let (roots, values, xof_id) = account_xof(w, accounts, ports);
    let mut state = bank.lattice;
    let mut transitions = Vec::with_capacity(2048);
    for [removed, added] in values.as_chunks::<2>().0 {
        for i in 0..1024 {
            let old = state[i];
            state[i] = old.wrapping_sub(removed[i]).wrapping_add(added[i]);
            transitions.push([old, removed[i], added[i], state[i]]);
        }
    }
    // Both transfers share the intermediate state. Constrain the public
    // endpoints in the same row as the four 512-bit XOF outputs.
    let mut public = Vec::with_capacity(4096);
    for i in 0..32 {
        for values in [&bank.lattice, &state] {
            for value in &values[32 * i..32 * i + 32] {
                public.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    let mut t = public_table("sbpf_bank_lattice", 1024, 5 * 512 + 128);
    journal::delta(&mut t, [2, 1026, 1538, 3074], 3586);
    journal::delta(&mut t, [3074, 2050, 2562, 514], 3650);
    let slabs = Slabs::pack(32, t.num_hints as usize, |i, r| {
        let a = &transitions[32 * i..32 * i + 32];
        let b = &transitions[1024 + 32 * i..1024 + 32 * i + 32];
        for (chunk, j) in [(a, 1), (a, 2), (b, 1), (b, 2), (a, 3)] {
            for row in chunk {
                r.put(row[j].into(), 16);
            }
        }
        for &row in a.iter().chain(b) {
            r.put(journal::wrap(row), 2);
        }
        Ok(())
    })?;
    let lattice = w.with_outputs(t, slabs, Some(public), 1);
    for (j, root) in roots.into_iter().enumerate() {
        let p = Port(lattice, 0, 1026 + 512 * j as u32);
        if let Some(r) = root {
            connect(
                w,
                WireLink::CopyStride(p, Port(xof_id, r, 2), 512, 32, 1, 1),
            );
        } else {
            for k in 0..8 {
                connect(w, WireLink::PinStride(plus(p, 64 * k), 64, 0, 32, 1));
            }
        }
    }
    let mut sha = vec![];
    let sigs = bank.signatures.to_le_bytes();
    let inner = sha_chain(&mut sha, IV, 0, &[&bank.parent, &sigs, &bank.poh]);
    let hash = sha_chain(&mut sha, IV, 0, &[&inner, &lattice_bytes(&state)]);
    let header = [bank.parent.as_slice(), &sigs, &bank.poh, &hash].concat();
    // Convert the public byte stream into the SHA table's u32 words.
    let mut h = Circuit::new("sbpf_bank_hash");
    h.t.public_ties = 104 * 8;
    h.t.num_wires += h.t.public_ties;
    let words = h.t.num_wires;
    for (i, bytes) in header.chunks_exact(4).enumerate() {
        let word = h.bits(u32::from_be_bytes(bytes.try_into()?).into(), 32);
        for j in 0..4 {
            h.equal(2 + 32 * i as u32 + 8 * j, word.w + 8 * (3 - j), 8);
        }
    }
    let head = h.output(w, header)?;
    let id = w.srel.tables.len() as u16;
    // SHA wires are little-endian u32s. Hash bytes are big endian
    // inside a word, so reverse the byte index, never the bits.
    for (i, b) in sha.iter().enumerate() {
        let p = |base| Port(id, i as u32, base);
        if i == 0 || i == 2 {
            fixed_bytes(w, p(258), IV.map(u32::to_le_bytes).as_flattened());
        } else {
            tie(w, p(258), Port(id, i as u32 - 1, 2), 256);
        }
        for j in 0..16 {
            let off = (if i < 2 { i } else { i - 2 }) * 64 + 4 * j;
            let dst = p(514 + 32 * j as u32);
            if i == 2 && j < 8 {
                tie(w, dst, Port(id, 1, 2 + 32 * j as u32), 32);
            } else if i < 2 && off < 72 {
                tie(w, dst, byte_port(Port(head, 0, words), off), 32);
            } else if i >= 2 && off < 2080 {
                // Each following lattice row advances by one SHA block.
                // Only the first 64 bytes need new descriptors.
                let k = off - 32;
                if k < 64 {
                    let src = byte_port(Port(lattice, 0, 514), k);
                    for l in 0..4 {
                        connect(
                            w,
                            WireLink::CopyStride(
                                byte_port(dst, 3 - l),
                                byte_port(src, l),
                                8,
                                32,
                                1,
                                1,
                            ),
                        );
                    }
                }
            } else {
                pin(w, dst, 32, b.words[j].into());
            }
        }
    }
    tie(
        w,
        Port(id, sha.len() as u32 - 1, 2),
        Port(head, 0, words + 576),
        256,
    );
    hashes::compressions(w, Hash::Sha256, sha)?;
    Ok(hash)
}

pub struct Transfer {
    pub witness: Witness,
    pub after: [Account; 2],
    pub bank_hash: Digest,
}

/// Run the built-in transfer text, or a caller's v3 text against the
/// same two-account contract. Signer authorization is an input to this
/// single-frame relation. The System Program is native on Solana.
pub fn transfer(
    accounts: [Account; 2],
    amount: u64,
    bank: &Bank,
    program: Option<&[u8]>,
) -> Result<Transfer> {
    transfer_in(None, accounts, amount, bank, program)
}

fn transfer_in(
    capture: Option<Witness>,
    accounts: [Account; 2],
    amount: u64,
    bank: &Bank,
    program: Option<&[u8]>,
) -> Result<Transfer> {
    let mut input = Input::new(&accounts, amount)?;
    let text = program.unwrap_or(&input.text);
    let version = Version::V3;
    let mut ram = Ram {
        input: input.bytes.len(),
        ..Ram::default()
    };
    let mut rows = vec![];
    input.bytes.resize(input.bytes.len().next_multiple_of(8), 0);
    let len = accounts[0].data.len();
    for off in (0..input.bytes.len()).step_by(8) {
        let word = word_at(&input.bytes, off);
        // Untouched loader padding and heap/stack are implicitly zero.
        if word != 0
            || input
                .starts
                .iter()
                .any(|s| (*s..*s + 88 + len).contains(&off))
            || off + 8 > input.amount && off < input.amount + 8
        {
            rows.push((ram.record(INPUT + off as u64, word), off, false));
        }
    }
    for &s in &input.starts {
        let a = INPUT + s as u64;
        ram.writable.push(if input.token {
            a + 88..a + 88 + len as u64
        } else {
            a + 72..a + 80
        });
    }
    let rom = decode(text, version)?;
    let trace = run(&rom, version, &mut ram, MAX_STEPS)?;
    if trace.result != 0 {
        return Err("transfer program returned an error".into());
    }
    let mut after = accounts.clone();
    for (&s, a) in input.starts.iter().zip(&mut after) {
        for off in (s + 72..s + 88 + len).step_by(8) {
            if off == s + 80 {
                continue;
            }
            let addr = INPUT + off as u64;
            let value = ram.words[&addr];
            rows.push((ram.record(addr, value), off, true));
            if off == s + 72 {
                a.lamports = value;
            } else {
                let k = off - s - 88;
                let n = 8.min(len - k);
                a.data[k..k + n].copy_from_slice(&value.to_le_bytes()[..n]);
            }
        }
    }
    let mut w = if let Some(mut prior) = capture {
        if prior
            .srel
            .hotwire
            .as_ref()
            .is_some_and(|hw| !hw.regions.is_empty())
        {
            return Err("execution must precede certificate wiring".into());
        }
        prior.srel.hotwire.get_or_insert_with(|| HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: vec![],
        });
        prior
    } else {
        begin(
            if input.token {
                "spl-transfer"
            } else {
                "system-transfer"
            },
            version,
            text,
        )
    };
    let ram_id = instructions(&mut w, &rom, trace, version, ram, true)?;
    let [a, b] = accounts;
    let all = [a, after[0].clone(), b, after[1].clone()];
    let (ports, amt) = account_row(&mut w, &all, amount, input.token)?;
    for i in [0, 2] {
        fixed_bytes(&mut w, byte_port(ports[i], 9 + len), &all[i].owner);
        fixed_bytes(&mut w, byte_port(ports[i], 41 + len), &all[i].key);
    }
    input_links(&mut w, &input, ram_id, &rows, ports, amt);
    let bank_hash = bank_transition(&mut w, bank, &all, ports)?;
    w.srel.hotwire.as_mut().unwrap().coalesce_bindings();
    Ok(Transfer {
        witness: w,
        after,
        bank_hash,
    })
}

/// Return the same text and aligned loader parameters used by the
/// built-in guest, for execution by an independent sBPF implementation.
pub fn transfer_parameters(accounts: &[Account; 2], amount: u64) -> Result<(Vec<u8>, Vec<u8>)> {
    let input = Input::new(accounts, amount)?;
    Ok((input.text, input.bytes))
}

/// Deterministic two-account bank used by the CLI demos.
pub fn example(token: bool) -> ([Account; 2], Bank) {
    let accounts = std::array::from_fn(|i| {
        let mut a = Account {
            key: [i as u8 + 1; 32],
            owner: [0; 32],
            lamports: [9_000_000, 2_100_000][i],
            data: vec![],
        };
        if token {
            a.owner = TOKEN;
            a.data.resize(165, 0);
            a.data[..32].fill(9);
            a.data[32..64].fill(20 + i as u8);
            a.data[64..72].copy_from_slice(&[4_294_967_300u64, 255][i].to_le_bytes());
            a.data[108] = 1;
        }
        a
    });
    let mut bank = Bank {
        parent: [42; 32],
        poh: [81; 32],
        signatures: 1,
        lattice: [0; 1024],
    };
    for a in &accounts {
        for (old, v) in bank.lattice.iter_mut().zip(xof(&a.image(), &mut vec![])) {
            *old = old.wrapping_add(v);
        }
    }
    (accounts, bank)
}

pub fn demo(token: bool) -> Result<Witness> {
    let (accounts, bank) = example(token);
    Ok(transfer(accounts, 257, &bank, None)?.witness)
}

/// Select two zero-based SBNK records whose net change is one transfer.
/// Other slot changes contribute to the public lattice before this pair.
/// A sidecar contains source, destination, amount and optional program
/// (raw v3 text as an array of octets). It cannot supply account bytes.
pub(super) struct FullTrace {
    pub(super) indices: [usize; 2],
    amount: u64,
    program: Option<Vec<u8>>,
    accounts: [Option<[Account; 2]>; 2],
    bank: Bank,
}
impl FullTrace {
    pub(super) fn parse(json: &[u8]) -> Result<Self> {
        let doc: serde_json::Value = serde_json::from_slice(json)?;
        let field = |name: &str| doc[name].as_u64().ok_or("expected unsigned transfer field");
        let indices = [
            usize::try_from(field("source")?)?,
            usize::try_from(field("destination")?)?,
        ];
        if indices[0] == indices[1] {
            return Err("duplicate transfer index".into());
        }
        let program = doc
            .get("program")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?;
        Ok(Self {
            indices,
            program,
            amount: field("amount")?,
            accounts: [None, None],
            bank: Bank {
                parent: [0; 32],
                poh: [0; 32],
                signatures: 0,
                lattice: [0; 1024],
            },
        })
    }
    pub(super) fn start(
        &mut self,
        parent: &[u8],
        poh: &[u8],
        sigs: &[u8],
        state: [u16; 1024],
    ) -> Result<()> {
        self.bank = Bank {
            parent: parent.try_into()?,
            poh: poh.try_into()?,
            signatures: u64::from_le_bytes(sigs.try_into()?),
            lattice: state,
        };
        Ok(())
    }
    pub(super) fn record(
        &mut self,
        index: usize,
        key: Digest,
        mut data: &[u8],
        neg: &[u16; 1024],
        pos: &[u16; 1024],
    ) -> Result<()> {
        let Some(j) = self.indices.iter().position(|&k| k == index) else {
            for i in 0..1024 {
                self.bank.lattice[i] = self.bank.lattice[i]
                    .wrapping_sub(neg[i])
                    .wrapping_add(pos[i]);
            }
            return Ok(());
        };
        let mut account = || -> Result<Account> {
            let marker = get::<1>(&mut data)?[0];
            if marker == 0 {
                return Ok(Account {
                    key,
                    owner: [0; 32],
                    lamports: 0,
                    data: vec![],
                });
            }
            if marker != 1 {
                return Err("SBNK account marker".into());
            }
            let lamports = num(&mut data)?;
            let owner = get(&mut data)?;
            if get::<1>(&mut data)? != [0] {
                return Err("executable transfer account".into());
            }
            let len = usize::try_from(num(&mut data)?)?;
            if !matches!(len, 0 | 165) {
                return Err("unsupported transfer account format".into());
            }
            Ok(Account {
                key,
                owner,
                lamports,
                data: take(&mut data, len)?.to_vec(),
            })
        };
        self.accounts[j] = Some([account()?, account()?]);
        Ok(())
    }
    pub(super) fn attach(self, w: Witness, expected: Digest) -> Result<Witness> {
        self.finish(w, expected, true)
    }
    fn finish(self, w: Witness, expected: Digest, join_journal: bool) -> Result<Witness> {
        let [Some([a, b]), Some([d, e])] = self.accounts else {
            return Err("SBNK transfer index missing".into());
        };
        let table = |w: &Witness, name: &str| {
            w.srel
                .tables
                .iter()
                .position(|t| t.name == name)
                .map(|i| i as u16)
                .ok_or("missing bank table")
        };
        let tx = transfer_in(
            Some(w),
            [a, d],
            self.amount,
            &self.bank,
            self.program.as_deref(),
        )?;
        if tx.after != [b, e] || tx.bank_hash != expected {
            return Err("program and SBNK disagree".into());
        }
        let mut w = tx.witness;
        let head = table(&w, "sbpf_bank_hash")?;
        let lattice = table(&w, "sbpf_bank_lattice")?;
        if join_journal {
            let slot = table(&w, "lt_hash_delta")?;
            let last = u32::try_from(w.streams[slot as usize].total_rows())? - 32;
            for i in 0..32 {
                tie(&mut w, Port(slot, last + i, 1538), Port(lattice, i, 2), 512);
            }
        } else {
            fixed_bytes(&mut w, Port(head, 0, 578), &expected);
            for i in 0..32 {
                fixed_bytes(
                    &mut w,
                    Port(lattice, i as u32, 2),
                    &lattice_bytes(&self.bank.lattice[32 * i..32 * i + 32]),
                );
            }
        }
        Ok(w)
    }
}

/// Prove just the selected net account change against a captured bank.
/// The key fixes the other journal entries' aggregate contribution and
/// the expected footer bank hash. It carries no certificate claim.
pub fn capture_transfer(root: &Path, slot: u64, sidecar: &Path) -> Result<Witness> {
    let mut trace = FullTrace::parse(&fs::read(sidecar)?)?;
    let dir = root.join(format!("block-{slot}"));
    let footer = fs::read(dir.join(format!("block-{slot}.footer")))?;
    if !footer.starts_with(b"SOLCAP01") || footer.get(8..16) != Some(&slot.to_le_bytes()) {
        return Err("wrong SOLCAP footer".into());
    }
    let expected = footer.get(16..48).ok_or("short footer")?.try_into()?;
    let journal = fs::read(dir.join(format!("banks/block-{slot}.bank")))?;
    bank(&journal, slot, expected, None, &mut trace)?;
    let [src, dst] = trace.indices;
    let w = Witness::new(
        &format!("solana-vm/V3/{slot}/net-change/{src}/{dst}"),
        &expected,
    );
    trace.finish(w, expected, false)
}

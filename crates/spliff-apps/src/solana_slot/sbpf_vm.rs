//! A path-specialized sBPF relation. The key fixes the instruction classes,
//! routing, memory footprint and byte shifts. Public endpoints are dense row
//! bits. The trace supplies operands, never a trusted result or branch oracle.
//! The two 32-bit Twist lanes of a word share a pointer. An unsplit u64
//! would alias in PM60. Each lane's increment includes the byte carry across
//! its boundary, so its prefix is the exact unsigned value before the write.
use super::*;
use spliff_core::{
    srel::{Port, WireLink},
    HotwireLinkSpec, ShoutRomSpec,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const STACK: u64 = 2 << 32;
const HEAP: u64 = 3 << 32;
const INPUT: u64 = 4 << 32;
const PC: usize = 11;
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
            addr: addr / 8,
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
            self.accesses.push(Access { addr: base / 8, old, new });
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
    let mut r = [0u64; 12];
    let capacity = rom.len().min(limit);
    let mut regs = Vec::with_capacity(2 + 3 * capacity);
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
        let pc = r[PC] as usize;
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
        regs.push(Access {
            addr: d.src as u64,
            old: src,
            new: src,
        });
        regs.push(Access {
            addr: d.dst as u64,
            old: x,
            new: z,
        });
        regs.push(Access {
            addr: PC as u64,
            old: pc as u64,
            new: next as u64,
        });
        r[d.dst] = z;
        r[PC] = next as u64;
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
        });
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
struct Circuit {
    t: TableSpec,
    fields: Vec<(u64, u8)>,
    products: Vec<(u32, u32, u32, u8, u8)>,
    // After the first row of an instruction shape, only collect field values.
    replay: bool,
}

fn carry_mask(a: u64, b: u64, sum: u64) -> u64 {
    // A bit generates a carry when both inputs are set, or when one is
    // set and the sum bit is clear. Gather the high bit of each byte.
    let carries = (a & b) | ((a | b) & !sum);
    ((carries >> 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56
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
    fn equal(&mut self, a: u32, b: u32, n: u32) {
        if self.replay {
            return;
        }
        for j in 0..n {
            linear(&mut self.t, [(a + j, 1), (b + j, -1)]);
        }
    }
    fn fixed(&mut self, a: u32, v: u64, n: u32) {
        if self.replay {
            return;
        }
        for j in 0..n {
            linear(&mut self.t, [(a + j, 1), ((v >> j & 1) as u32, -1)]);
        }
    }
    fn constant(&mut self, v: u64) -> Word {
        let a = self.word(v);
        self.fixed(a.w, v, 64);
        a
    }
    fn and(&mut self, a: u32, b: u32) -> u32 {
        let dst = self.t.num_wires;
        self.t.num_wires += 1;
        self.t.forward_schedule.push(BitSliceOp::And { a, b, dst });
        self.t
            .constraints
            .push(SparseRow::product(vec![(dst, 1)], a, b));
        dst
    }
    fn xor_bit(&mut self, a: u32, b: u32) -> u32 {
        let p = self.and(a, b);
        let dst = self.t.num_wires;
        self.t.num_wires += 1;
        self.t.forward_schedule.push(BitSliceOp::Xor { dst, a, b });
        linear(&mut self.t, [(a, 1), (b, 1), (p, -2), (dst, -1)]);
        dst
    }
    // a + b = c (mod 2^64). For subtraction use b + (a-b) = a,
    // in which case the terminal carry is exactly [a < b].
    fn add(&mut self, a: Word, b: Word, c: Word) -> u32 {
        let base = self.bits(carry_mask(a.v, b.v, a.v.wrapping_add(b.v)), 8).w;
        if !self.replay {
            byte_add(&mut self.t, [a.w, b.w, c.w], base, 8, true);
        }
        base
    }
    fn lt(&mut self, a: Word, b: Word, narrow: bool) -> u32 {
        let diff = self.word(a.v.wrapping_sub(b.v));
        self.add(b, diff, a) + if narrow { 3 } else { 7 }
    }
    fn branch(&mut self, a: Word, b: Word, test: u8, narrow: bool, taken: u32) {
        if test == 0 {
            self.fixed(taken, 1, 1);
            return;
        }
        let reverse = matches!(test, 2 | 6 | 11 | 13);
        let (x, y) = if reverse { (b, a) } else { (a, b) };
        let lt = self.lt(x, y, narrow);
        let gt = matches!(test, 1 | 5).then(|| self.lt(y, x, narrow));
        if self.replay {
            return;
        }
        let mut cmp = vec![(lt, 1)];
        if let Some(gt) = gt {
            cmp.push((gt, 1));
        } else if matches!(test, 6 | 7 | 12 | 13) {
            let sign = if narrow { 31 } else { 63 };
            cmp.extend([(x.w + sign, 1), (y.w + sign, -1)]);
        }
        if matches!(test, 1 | 3 | 7 | 11 | 13) {
            cmp.extend([(taken, 1), (1, -1)]);
        } else {
            cmp.push((taken, -1));
        }
        linear(&mut self.t, cmp);
    }
    // Conditionally negate by complementing all bits and adding the sign.
    fn magnitude(&mut self, x: Word, sign: u32, negative: bool) -> Word {
        let flipped = self.word(if negative { !x.v } else { x.v });
        if !self.replay {
            for i in 0..64 {
                let p = self.and(x.w + i, sign);
                linear(
                    &mut self.t,
                    [(x.w + i, 1), (sign, 1), (p, -2), (flipped.w + i, -1)],
                );
            }
        }
        let bit = self.word(negative as u64);
        self.equal(bit.w, sign, 1);
        self.fixed(bit.w + 1, 0, 63);
        let out = self.word(flipped.v.wrapping_add(bit.v));
        self.add(flipped, bit, out);
        out
    }
    // Split 64-bit operands into 22+22+20-bit limbs constrained by
    // WireLink::Product bindings, then accumulate into 16-bit weighted columns.
    fn product(&mut self, a: Word, b: Word, rem: Option<Word>, out: Word) -> Result<()> {
        const LIMBS: [(u32, u8); 3] = [(0, 22), (22, 22), (44, 20)];
        let cols = if rem.is_some() { 8 } else { 4 };
        let mut col_terms: [Vec<(u32, i8, u8)>; 8] = std::array::from_fn(|_| Vec::new());
        let mut col_sums = [0u64; 8];
        for (oa, ba) in LIMBS {
            let va = (a.v >> oa) & ((1u64 << ba) - 1);
            for (ob, bb) in LIMBS {
                let shift = (oa + ob) as usize;
                if rem.is_none() && shift >= 64 {
                    continue;
                }
                let vb = (b.v >> ob) & ((1u64 << bb) - 1);
                let width = ba + bb;
                let prod = self.bits(va * vb, width);
                let shifted = u128::from(prod.v) << shift;
                for (k, sum) in col_sums[..cols].iter_mut().enumerate().skip(shift / 16) {
                    *sum += (shifted >> (16 * k)) as u16 as u64;
                }
                if self.replay {
                    continue;
                }
                self.products.push((a.w + oa, b.w + ob, prod.w, ba, bb));
                for bit in 0..usize::from(width) {
                    let pos = shift + bit;
                    let col = pos / 16;
                    if col < cols {
                        let s = (pos % 16) as u8;
                        col_terms[col].push((prod.w + bit as u32, 1, s));
                    }
                }
            }
        }
        let mut carry = None::<Word>;
        for k in 0..cols {
            let mut eq = std::mem::take(&mut col_terms[k]);
            let mut acc = col_sums[k];
            if let Some(c) = carry {
                acc += c.v;
                if !self.replay {
                    eq.extend((0..4).map(|i| (c.w + i, 1, i as u8)));
                }
            }
            let out_k = if k < 4 {
                if let Some(r) = rem {
                    acc += (r.v >> (16 * k)) & 0xffff;
                    if !self.replay {
                        eq.extend((0..16).map(|i| (r.w + 16 * k as u32 + i, 1, i as u8)));
                    }
                }
                if !self.replay {
                    eq.extend((0..16).map(|i| (out.w + 16 * k as u32 + i, -1, i as u8)));
                }
                (out.v >> (16 * k)) & 0xffff
            } else {
                0
            };
            if (acc & 0xffff) != out_k {
                return Err("sBPF product column residue mismatch".into());
            }
            let next_carry = acc >> 16;
            if rem.is_none() || k + 1 < cols {
                if next_carry >= 16 {
                    return Err("sBPF product carry out of range".into());
                }
                let c = self.bits(next_carry, 4);
                if !self.replay {
                    eq.extend((0..4).map(|i| (c.w + i, -1, (16 + i) as u8)));
                }
                carry = Some(c);
            } else if next_carry != 0 {
                return Err("sBPF division product overflow".into());
            }
            if !self.replay {
                self.t.constraints.push(SparseRow::weighted(eq));
            }
        }
        Ok(())
    }
    fn division(&mut self, x: Word, y: Word, z: Word, signed: bool, rem: bool) -> Result<()> {
        let sx = x.v >> 63 != 0;
        let sy = y.v >> 63 != 0;
        let (a, b) = if signed {
            (
                self.magnitude(x, x.w + 63, sx),
                self.magnitude(y, y.w + 63, sy),
            )
        } else {
            (x, y)
        };
        let q = self.word(a.v / b.v);
        let r = self.word(a.v % b.v);
        self.product(b, q, Some(r), a)?;
        let lt = self.lt(r, b, false);
        self.fixed(lt, 1, 1);
        let v = if signed {
            let sq = if self.replay {
                0
            } else {
                let sq = self.xor_bit(x.w + 63, y.w + 63);
                // A positive quotient of 2^63 is a trap, also for SREM.
                self.t
                    .constraints
                    .push(SparseRow::product(vec![(q.w + 63, 1)], q.w + 63, sq));
                sq
            };
            if rem {
                self.magnitude(r, x.w + 63, sx)
            } else {
                self.magnitude(q, sq, sx ^ sy)
            }
        } else if rem {
            r
        } else {
            q
        };
        self.equal(z.w, v.w, 64);
        Ok(())
    }
}

fn write_fields(r: &mut Row, fields: &[(u64, u8)]) {
    for &(v, n) in fields {
        r.put(v, n as usize);
    }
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

fn log(n: usize) -> u8 {
    n.next_power_of_two().ilog2().max(1) as u8
}

const OLD: u32 = 2;
const NEW: u32 = 66;
const DELTA: u32 = 130;
const CARRY: u32 = 194;
const ADDRESS: u32 = 202;
fn memory(w: &mut Witness, registers: bool, events: Arc<Vec<Access>>) -> u16 {
    let bits = if registers { 4 } else { 32 };
    let name = if registers {
        "sbpf_registers"
    } else {
        "sbpf_ram"
    };
    let mut t = table(name, 200 + bits + if registers { 16 } else { 64 });
    let base = ADDRESS + bits;
    let ptr = if registers {
        let c = OneHotChunkSpec {
            base_wire: base,
            log_width: 4,
        };
        t.onehot_chunks.push(c);
        vec![c]
    } else {
        pointer(&mut t, base, 32)
    };
    decode_pointer(&mut t, &ptr, ADDRESS);
    byte_add(&mut t, [OLD, DELTA, NEW], CARRY, 8, true);
    let id = w.packed(t, events.len(), move |out| {
        out.words(6, |i, j| {
            let Access { old, new, .. } = events[i];
            let word = match j / 2 {
                0 => old,
                1 => new,
                _ => new.wrapping_sub(old),
            };
            (word >> (32 * (j % 2))) as u32
        });
        out.bits(8, |i| {
            let Access { old, new, .. } = events[i];
            carry_mask(old, new.wrapping_sub(old), new)
        });
        out.bits(bits as usize, |i| events[i].addr);
        if registers {
            out.bits(16, |i| 1 << events[i].addr);
        } else {
            out.pointer(32, |i| events[i].addr);
        }
    });
    for limb in 0..2 {
        let mut delta_wires: Vec<_> = (0..32)
            .map(|i| (DELTA + 32 * limb + i, 1i64 << i))
            .collect();
        if limb != 0 {
            delta_wires.push((CARRY + 3, 1));
        }
        delta_wires.push((CARRY + 3 + 4 * limb, -(1i64 << 32)));
        let index = w.srel.twist_memories.len() as u16;
        w.srel.twist_memories.push(TwistMemSpec {
            name: format!("{name}_{limb}"),
            log_cells: bits as u8,
            block_words: 2,
            accessor_table: id,
            addr_chunks: ptr.clone(),
            delta_wires,
        });
        connect(w, WireLink::Memory(index, OLD + 32 * limb, 32));
    }
    id
}

// Decoded fields are consumed by the register file and instruction
// kernels. Use a separate column for the upper half of LDDW.
const FPC: u32 = 2;
const OPCODE: u32 = 34;
const DST: u32 = 42;
const SRC: u32 = 46;
const OFF: u32 = 50;
const IMM: u32 = 66;
fn fetch(w: &mut Witness, rom: &[Option<Insn>], steps: &[Step]) -> u16 {
    let bits = log(rom.len()).max(3);
    let mut t = table("sbpf_fetch", 128 + 2 * u32::from(bits));
    let addr = pointer(&mut t, 130, bits);
    decode_pointer(&mut t, &addr, FPC);
    linear(&mut t, (FPC + u32::from(bits)..FPC + 32).map(|i| (i, 1)));
    let mut cols = vec![vec![0i64; 1 << bits]; 6];
    for (i, d) in rom.iter().enumerate() {
        if let Some(d) = d {
            for (c, v) in cols.iter_mut().zip([
                d.raw & 255,
                d.dst as u64,
                d.src as u64,
                d.off as u16 as u64,
                d.raw >> 32,
                if d.op == Op::Wide { d.imm >> 32 } else { 0 },
            ]) {
                c[i] = v as i64;
            }
        }
    }
    let rows = steps
        .iter()
        .map(|s| {
            (
                s.pc as u64,
                s.insn.raw,
                if s.insn.op == Op::Wide {
                    s.insn.imm >> 32
                } else {
                    0
                },
            )
        })
        .collect::<Vec<_>>();
    let id = w.packed(t, rows.len(), move |out| {
        out.words(4, |i, j| {
            let (pc, raw, hi) = rows[i];
            match j {
                0 => pc as u32,
                1 => raw as u32,
                2 => (raw >> 32) as u32,
                _ => hi as u32,
            }
        });
        out.pointer(bits, |i| rows[i].0);
    });
    let index = w.srel.shout_roms.len() as u16;
    w.srel.shout_roms.push(ShoutRomSpec {
        name: "sbpf_program".into(),
        log_entries: bits,
        value_cols: cols,
        reader_table: id,
        addr_chunks: addr,
        virtual_out_id: index,
    });
    for (j, (base, b)) in [
        (OPCODE, 8),
        (DST, 4),
        (SRC, 4),
        (OFF, 16),
        (IMM, 32),
        (IMM + 32, 32),
    ]
    .into_iter()
    .enumerate()
    {
        connect(w, WireLink::Rom(index, j as u16, base, b));
    }
    id
}

const IP: u32 = 2;
const NEXT: u32 = 34;
const X: u32 = 66;
const Y: u32 = 130;
const Z: u32 = 194;
const TAKEN: u32 = 258;
const EFFECTIVE: u32 = 259;
const FIRST: u32 = 323;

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

fn kernel(
    c: &mut Circuit,
    step: &Step,
    time: u8,
    cycle: usize,
    version: Version,
    events: &[Access],
) -> Result<()> {
    use Op::*;
    let d = step.insn;
    c.bits(step.pc as u64, 32);
    c.bits(step.next as u64, 32);
    let x = c.word(step.x);
    let y = c.word(step.y);
    let z = c.word(step.z);
    c.bits(step.taken as u64, 1);
    if !c.replay {
        if !d.reg && d.op != Wide {
            let zero = version == Version::V2 && matches!(d.op, Div(false) | Rem(false));
            for j in 32..64 {
                c.equal(Y + j, if zero { 0 } else { Y + 31 }, 1);
            }
        }
        let mut pc = vec![(1, if d.op == Wide { 2 } else { 1 }, 0)];
        for j in 0..32 {
            pc.extend([(IP + j, 1, j as u8), (NEXT + j, -1, j as u8)]);
        }
        if matches!(d.op, Branch(..)) {
            for i in 0..16 {
                if (d.off >> i) & 1 != 0 {
                    pc.push((TAKEN, if i == 15 { -1 } else { 1 }, i));
                }
            }
        } else {
            c.fixed(TAKEN, 0, 1);
        }
        c.t.constraints.push(SparseRow::weighted(pc));
    }
    match d.op {
        Mov | Wide => c.equal(Z, Y, 64),
        Add => {
            c.add(x, y, z);
        }
        Sub => {
            c.add(y, z, x);
        }
        ReverseSub => {
            c.add(x, z, y);
        }
        Neg => {
            let zero = c.constant(0);
            c.add(x, z, zero);
        }
        Branch(test, narrow) => {
            c.equal(X, Z, 64);
            c.branch(x, y, test, narrow, TAKEN);
        }
        // The remaining ALU operations have no extra hint fields.
        Exit | Endian(..) | Hor | Left | Right | Arsh | And | Or | Xor if c.replay => {}
        Exit => c.equal(X, Z, 64),
        Endian(be, n) => {
            let n = u32::from(n);
            for i in 0..n {
                c.equal(Z + 8 * i, X + 8 * if be { n - i - 1 } else { i }, 8);
            }
            c.fixed(Z + 8 * n, 0, 64 - 8 * n);
            c.fixed(Y, u64::from(n * 8), 64);
        }
        Hor => {
            c.equal(X, Z, 32);
            for j in 0..32 {
                let p = c.and(X + 32 + j, Y + j);
                linear(
                    &mut c.t,
                    [(X + 32 + j, 1), (Y + j, 1), (p, -1), (Z + 32 + j, -1)],
                );
            }
        }
        Left => {
            let s = (y.v & 63) as u32;
            c.fixed(Y, u64::from(s), 6);
            c.fixed(Z, 0, s);
            c.equal(Z + s, X, 64 - s);
        }
        Right => {
            let s = (y.v & 63) as u32;
            c.fixed(Y, u64::from(s), 6);
            c.equal(Z, X + s, 64 - s);
            c.fixed(Z + 64 - s, 0, s);
        }
        Arsh => {
            let s = (y.v & 63) as u32;
            c.fixed(Y, u64::from(s), 6);
            c.equal(Z, X + s, 64 - s);
            for i in 0..s {
                c.equal(Z + 64 - s + i, X + 63, 1);
            }
        }
        And => {
            for j in 0..64 {
                c.t.constraints
                    .push(SparseRow::product(vec![(Z + j, 1)], X + j, Y + j));
            }
        }
        Or => {
            for j in 0..64 {
                c.t.constraints.push(SparseRow::product(
                    vec![(X + j, 1), (Y + j, 1), (Z + j, -1)],
                    X + j,
                    Y + j,
                ));
            }
        }
        Xor => {
            for j in 0..64 {
                let p = c.and(X + j, Y + j);
                linear(&mut c.t, [(X + j, 1), (Y + j, 1), (p, -2), (Z + j, -1)]);
            }
        }
        Mul => c.product(x, y, None, z)?,
        Div(s) | Rem(s) => c.division(x, y, z, s, matches!(d.op, Rem(_)))?,
        Load(n) | Store(n) => {
            let store = matches!(d.op, Store(_));
            let address = c.word(step.addr);
            let start = (step.addr & 7) as u32;
            let n = u32::from(n);
            let end = start + n;
            for i in 0..end.div_ceil(8) {
                let event = events[step.mem + i as usize];
                let a = c.word(event.old);
                let b = c.word(event.new);
                for j in 0..8 {
                    let p = 8 * i + j;
                    let within = (start..end).contains(&p);
                    let src = if within && store {
                        Y + 8 * (p - start)
                    } else {
                        a.w + 8 * j
                    };
                    c.equal(b.w + 8 * j, src, 8);
                    if within && !store {
                        c.equal(Z + 8 * (p - start), a.w + 8 * j, 8);
                    }
                }
            }
            if store {
                c.equal(X, Z, 64);
            } else {
                c.fixed(Z + 8 * n, 0, 64 - 8 * n);
            }
            // A single load/store matrix serves every displacement for
            // this width and alignment. Its low bits come from the ROM.
            let off = c.word(d.off as u64);
            for j in 16..64 {
                c.equal(off.w + j, off.w + 15, 1);
            }
            c.add(if store { x } else { y }, off, address);
        }
    }
    for i in (0..time).step_by(2) {
        let width = 1u8 << (time - i).min(2);
        c.bits(1 << ((cycle >> i) & (width as usize - 1)), width);
    }
    Ok(())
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
    let code = fetch(w, rom, &steps);
    let time = log(steps.len());
    let mut groups = BTreeMap::new();
    for (cycle, s) in steps.iter().enumerate() {
        let d = s.insn;
        let offset = if matches!(d.op, Branch(..)) { d.off } else { 0 };
        let shape = match d.op {
            Left | Right | Arsh => s.y & 63,
            Load(_) | Store(_) => s.addr & 7,
            _ => 0,
        };
        groups
            .entry((d.raw as u8, d.op, offset, shape))
            .or_insert_with(Vec::new)
            .push(cycle);
    }
    if groups.len() > 1024 {
        return Err("too many distinct sBPF instruction shapes".into());
    }
    let reg_id = memory(w, true, Arc::new(regs));
    let ram_id = w.srel.tables.len() as u16;
    for (i, v) in [
        (1, INPUT),
        (
            10,
            STACK
                + if version == Version::V2 {
                    64 * 4096
                } else {
                    4096
                },
        ),
    ]
    .into_iter()
    .enumerate()
    {
        pin(w, Port(reg_id, i as u32, ADDRESS), 4, v.0);
        pin(w, Port(reg_id, i as u32, NEW), 64, v.1);
    }
    let events = Arc::new(ram.accesses);
    // Reserve the RAM table before assigning any instruction table indices.
    if !events.is_empty() {
        memory(w, false, Arc::clone(&events));
    }
    let mut exit = None;
    // The opcode, branch displacement, shift and byte alignment above
    // determine all static wiring. Synthesize once and pack each row into
    // the same word layout, checking field widths as we go.
    for ((_, op, _, _), cycles) in groups {
        let id = u16::try_from(w.srel.tables.len())?;
        let mut c = Circuit::new(kernel_name(op));
        let first = cycles[0];
        kernel(&mut c, &steps[first], time, first, version, &events)?;
        let base = c.t.num_wires - 2 * u32::from(time);
        let ptr = pointer(&mut c.t, base, time);
        w.srel.hotwire.as_mut().unwrap().regions.push((
            id,
            ptr.clone(),
            (IP..IP + 32).collect(),
            (NEXT..NEXT + 32).collect(),
        ));
        let widths: Vec<_> = c.fields.iter().map(|&(_, n)| n).collect();
        let bits = c.t.num_hints as usize;
        let stride = bits.div_ceil(64);
        let rows = cycles.len();
        let mut inputs = zeroize::Zeroizing::new(vec![0u64; stride * rows]);
        c.replay = true;
        for (row, cycle) in cycles.into_iter().enumerate() {
            let s = &steps[cycle];
            if row != 0 {
                c.fields.clear();
                kernel(&mut c, s, time, cycle, version, &events)?;
                if c.fields.iter().map(|&(_, n)| n).ne(widths.iter().copied()) {
                    return Err("inconsistent sBPF instruction fields".into());
                }
            }
            let mut writer = Row {
                data: &mut inputs[row * stride..(row + 1) * stride],
                pos: 0,
            };
            write_fields(&mut writer, &c.fields);
            debug_assert_eq!(writer.pos, bits);
            let at = |wire| Port(id, row as u32, wire);
            for (j, ch) in ptr.iter().enumerate() {
                let size = 1u8 << ch.log_width;
                pin(
                    w,
                    at(ch.base_wire),
                    size,
                    1 << ((cycle >> (2 * j)) & (size as usize - 1)),
                );
            }
            if row == 0 {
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
            }
            let d = s.insn;
            let read = |wire| Port(code, cycle as u32, wire);
            let reg = |j, wire| Port(reg_id, 2 + 3 * cycle as u32 + j, wire);
            pin(w, read(OPCODE), 8, d.raw & 255);
            // The key selects legal register ports. Copies force the same
            // selection in the fetched instruction and the Twist accessor.
            pin(w, read(DST), 4, d.dst as u64);
            pin(w, read(SRC), 4, d.src as u64);
            tie(w, read(SRC), reg(0, ADDRESS), 4);
            tie(w, reg(0, OLD), reg(0, NEW), 64);
            tie(w, read(DST), reg(1, ADDRESS), 4);
            tie(w, reg(1, OLD), at(X), 64);
            tie(w, reg(1, NEW), at(Z), 64);
            if d.reg {
                tie(w, reg(0, OLD), at(Y), 64);
            } else {
                tie(w, read(IMM), at(Y), if d.op == Wide { 64 } else { 32 });
            }
            pin(w, reg(2, ADDRESS), 4, PC as u64);
            tie(w, reg(2, OLD), read(FPC), 32);
            tie(w, read(FPC), at(IP), 32);
            tie(w, reg(2, NEW), at(NEXT), 32);
            pin(w, reg(2, NEW + 32), 32, 0);
            if matches!(d.op, Branch(..)) {
                pin(w, read(OFF), 16, d.off as u16 as u64);
            }
            match d.op {
                Load(n) | Store(n) => {
                    // The public footprint was range-checked by Ram::access.
                    // The address equation also binds the base register and
                    // the signed offset for both halves of an unaligned word.
                    pin(w, at(EFFECTIVE), 64, s.addr);
                    let cells = ((s.addr & 7) + u64::from(n)).div_ceil(8);
                    tie(w, read(OFF), at(FIRST + 128 * cells as u32), 16);
                    for k in 0..cells {
                        let ram = |wire| Port(ram_id, s.mem as u32 + k as u32, wire);
                        pin(w, ram(ADDRESS), 32, s.addr / 8 + k);
                        tie(w, ram(OLD), at(FIRST + 128 * k as u32), 128);
                    }
                }
                Exit => exit = Some(at(Z)),
                _ => {}
            }
        }
        w.table(c.t, rows, move |i, r| {
            r.data.copy_from_slice(&inputs[i * stride..(i + 1) * stride]);
            r.pos = bits;
        });
    }
    let mut out = Circuit::new("sbpf_return");
    out.t.public_ties = 64;
    out.t.num_wires += 64;
    let reg = out.word(result);
    out.equal(2, reg.w, 64);
    if transfer {
        linear(&mut out.t, (2..66).map(|i| (i, 1)));
    }
    let id = w.output_table(
        out.t,
        1,
        Some(result.to_le_bytes().to_vec()),
        1,
        move |_, r| write_fields(r, &out.fields),
    );
    tie(w, exit.ok_or("missing exit")?, Port(id, 0, reg.w), 64);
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

fn plus(Port(t, r, w): Port, bits: usize) -> Port {
    Port(t, r, w + bits as u32)
}
fn byte_port(p: Port, n: usize) -> Port {
    plus(p, 8 * n)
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

// One row exposes the four canonical account images and amount. The
// private copy is both the RAM boundary and the BLAKE3 message. Conserve
// the high carry too, including when each sum is greater than u64::MAX.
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
    let base = 2 + width;
    for byte in &public {
        c.bits(u64::from(*byte), 8);
    }
    c.equal(2, base, width);
    let offset = |i: usize| base + (i * len * 8) as u32;
    let words = |start: usize| {
        std::array::from_fn::<_, 4, _>(|i| Word {
            w: offset(i) + 8 * start as u32,
            v: word_at(&images[i], start),
        })
    };
    let lamports = words(0);
    let sum = c.word(lamports[0].v.wrapping_add(lamports[2].v));
    let p = c.add(lamports[0], lamports[2], sum);
    let q = c.add(lamports[1], lamports[3], sum);
    c.equal(p + 7, q + 7, 1);
    let zero = c.constant(0);
    for x in lamports {
        let nz = c.lt(zero, x, false);
        c.fixed(nz, u64::from(x.v != 0), 1);
    }
    let amt = Word {
        w: offset(4),
        v: amount,
    };
    let [a, b, d, e] = words(if token { 72 } else { 0 });
    for (x, y) in [(b, a), (d, e)] {
        let carry = c.add(x, amt, y);
        c.fixed(carry + 7, 0, 1);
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
    public.resize(public.len().next_multiple_of(4), 0);
    let id = w.output_table(c.t, 1, Some(public), 1, move |_, r| {
        write_fields(r, &c.fields)
    });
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
        pin(w, addr(ADDRESS), 32, (INPUT + off as u64) / 8);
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
            let pos = j.min(root);
            if pos == first {
                for (l, v) in IV.iter().enumerate() {
                    pin(w, p(514 + 32 * l as u32), 32, u64::from(*v));
                }
            } else {
                tie(w, p(514), Port(id, pos as u32 - 1, 2), 256);
            }
            let len = b.len as usize;
            tie(
                w,
                p(770),
                byte_port(ports[i], 64 * (pos - first)),
                (len * 8) as u16,
            );
            fixed_bytes(w, p(770 + b.len * 8), &[0; 64][len..]);
            pin(w, p(1282), 32, b.len.into());
            pin(w, p(1314), 32, b.flags.into());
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
    let lattice = w.output_table(t, 32, Some(public), 1, move |i, r| {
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
    });
    for i in 0..32 {
        for (j, root) in roots.iter().enumerate() {
            let p = Port(lattice, i, 1026 + 512 * j as u32);
            if let Some(r) = root {
                tie(w, p, Port(xof_id, r + i, 2), 512);
            } else {
                fixed_bytes(w, p, &[0; 64]);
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
    let head = w.output_table(h.t, 1, Some(header), 1, move |_, r| {
        write_fields(r, &h.fields)
    });
    let id = w.srel.tables.len() as u16;
    // SHA wires are little-endian u32s. Hash bytes are big endian
    // inside a word, so reverse the byte index, never the bits.
    for (i, b) in sha.iter().enumerate() {
        let p = |base| Port(id, i as u32, base);
        if i == 0 || i == 2 {
            for (j, v) in IV.iter().enumerate() {
                pin(w, p(258 + 32 * j as u32), 32, u64::from(*v));
            }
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
                let src = {
                    let k = off - 32;
                    byte_port(Port(lattice, (k / 64) as u32, 514), k % 64)
                };
                for l in 0..4 {
                    tie(w, byte_port(dst, 3 - l), byte_port(src, l), 8);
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

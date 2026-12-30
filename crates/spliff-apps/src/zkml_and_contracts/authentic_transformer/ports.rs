//! Integer ports shared by the evaluator and the relation compiler.
//! Every signed word stores its value plus a bias. All range proofs below
//! use physical Boolean wires, including the two sides of a conditional.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Word {
    pub base: u32,
    pub bits: u32,
    pub n: i64,
    pub bias: i64,
}

impl Word {
    pub fn unsigned(base: u32, bits: u32, n: i64) -> Self {
        Self {
            base,
            bits,
            n,
            bias: 0,
        }
    }
    pub fn add(self, p: &mut Port, k: i64) {
        p.word(self.base, self.bits, k);
        p.add(1, -self.bias * k);
    }
    pub fn raw(self) -> Self {
        Self::unsigned(self.base, self.bits, self.n + self.bias)
    }
    pub fn bit(self, b: u32) -> Self {
        assert!(b < self.bits);
        Self::unsigned(self.base + b, 1, (self.raw().n >> b) & 1)
    }
    pub fn wires(self) -> std::ops::Range<u32> {
        self.base..self.base + self.bits
    }
}

#[derive(Clone, Copy)]
pub(super) struct Hot {
    pub base: u32,
    pub len: usize,
    pub index: usize,
}

impl Hot {
    pub fn bit(self, i: usize) -> Word {
        assert!(i < self.len);
        Word::unsigned(self.base + i as u32, 1, (self.index == i) as i64)
    }
    pub fn read(self, p: &mut Port, f: impl Fn(usize) -> i64) {
        for i in 0..self.len {
            p.add(self.base + i as u32, f(i));
        }
    }
    pub fn chunk(self) -> OneHotChunkSpec {
        OneHotChunkSpec {
            base_wire: self.base,
            log_width: self.len.ilog2() as u8,
        }
    }
}

pub(super) struct Circuit {
    pub roms: Vec<ShoutRomSpec>,
    pub native: bool,
    pub diagonal: Vec<([OneHotChunkSpec; 2], Word)>,
    pub spec: Option<TableSpec>,
    pub hints: Vec<u64>,
    pub pos: u32,
    pub first: u32,
    pub start: Vec<u32>,
    pub end: Vec<u32>,
    pub pointer: Vec<OneHotChunkSpec>,
    pub public: Vec<u8>,
    #[cfg(test)]
    pub marks: std::collections::HashMap<&'static str, u32>,
}

impl Circuit {
    pub fn new(name: &str, compile: bool, public_bytes: usize) -> Self {
        let ties = (8 * public_bytes) as u32;
        Self {
            roms: vec![],
            native: false,
            diagonal: vec![],
            spec: compile.then(|| contracts::public_table(name, ties, 0)),
            hints: vec![],
            pos: 2 + ties,
            first: 2 + ties,
            start: vec![],
            end: vec![],
            pointer: vec![],
            public: vec![0; public_bytes],
            #[cfg(test)]
            marks: Default::default(),
        }
    }

    pub fn mark(&mut self, _name: &'static str, _wire: u32) {
        #[cfg(test)]
        self.marks.entry(_name).or_insert(_wire);
    }

    pub fn eq(&mut self, f: impl FnOnce(&mut Port)) {
        if let Some(t) = &mut self.spec {
            let mut p = Port::default();
            f(&mut p);
            p.check(t);
        }
    }

    fn reserve(&mut self, n: u32) -> u32 {
        let w = self.pos;
        self.pos += n;
        self.hints
            .resize(((self.pos - self.first) as usize).div_ceil(64), 0);
        w
    }

    pub fn uint(&mut self, n: i64, bits: u32) -> Word {
        assert!(
            (0..(1i64 << bits)).contains(&n),
            "{n} out of range for U{bits}"
        );
        let base = self.reserve(bits);
        Row {
            data: &mut self.hints,
            pos: (base - self.first) as usize,
        }
        .put(n as u64, bits as usize);
        Word::unsigned(base, bits, n)
    }
    pub fn signed(&mut self, n: i64, bits: u32) -> Word {
        let bias = 1 << (bits - 1);
        Word {
            n,
            bias,
            ..self.uint(n + bias, bits)
        }
    }

    pub fn hot(&mut self, index: usize, len: usize) -> Hot {
        assert!(len.is_power_of_two() && index < len);
        let base = self.reserve(len as u32);
        let i = (base - self.first) as usize + index;
        self.hints[i / 64] |= 1 << (i % 64);
        let e = Hot { base, len, index };
        if let Some(t) = &mut self.spec {
            t.onehot_chunks.push(e.chunk());
        }
        e
    }

    pub fn address(&mut self, x: Word) -> Hot {
        let h = self.hot(x.raw().n as usize, 1 << x.bits);
        self.eq(|p| {
            h.read(p, |i| i as i64 - x.bias);
            x.add(p, -1);
        });
        h
    }

    // Materialize the single-chunk ROM once in the key. Its output is a
    // V8 port, so verification also checks the read on the local matrix.
    pub fn lut(&mut self, name: &str, addr: Hot, f: impl Fn(usize) -> i64, out: Word) {
        if self.spec.is_some() {
            let values: Vec<_> = (0..addr.len).map(f).collect();
            self.eq(|p| {
                addr.read(p, |i| values[i]);
                out.add(p, -1);
            });
            self.register(name, addr, vec![values]);
        }
    }

    pub fn register(&mut self, name: &str, addr: Hot, value_cols: Vec<Vec<i64>>) {
        self.roms.push(ShoutRomSpec {
            name: format!("{name}_{}", self.roms.len()),
            log_entries: addr.chunk().log_width,
            value_cols,
            reader_table: 0,
            addr_chunks: vec![addr.chunk()],
            virtual_out_id: 0,
        });
    }

    // Force delta=0 when enabled. Otherwise allow +/- bound.
    pub fn conditional(&mut self, flag: Word, delta: i64, bound: i64, f: impl Fn(&mut Port)) {
        let cap = bound * (1 - flag.n);
        let bits = (2 * bound).ilog2() + 1;
        let a = self.uint(cap + delta, bits);
        let b = self.uint(cap - delta, bits);
        self.eq(|p| {
            a.add(p, 1);
            b.add(p, 1);
            flag.add(p, 2 * bound);
            p.add(1, -2 * bound);
        });
        self.eq(|p| {
            f(p);
            flag.add(p, -bound);
            p.add(1, bound);
            a.add(p, -1);
        });
    }

    // Nonnegative magnitudes in every inactive bin sum to zero. One
    // amortized slack suffices, with no product of two witness bits.
    fn bound_bin(&mut self, bin: &[Word], bit: Word, on: bool) {
        let cap = 255 * bin.len() as i64;
        let slack = self.uint(
            if (bit.n == 1) == on { cap } else { 0 } - bin.iter().map(|v| v.n).sum::<i64>(),
            cap.ilog2() + 1,
        );
        self.eq(|p| {
            for x in bin {
                x.add(p, 1);
            }
            slack.add(p, 1);
            bit.add(p, if on { -cap } else { cap });
            if !on {
                p.add(1, -cap);
            }
        });
    }

    // Split each byte among disjoint ROM pages. The same page selector
    // serves every row and column of both selected input projections.
    pub fn pages(&mut self, h: Hot, x: &[Word]) -> Vec<Vec<Word>> {
        let mut pages = vec![];
        for e in 0..h.len {
            let bin: Vec<_> = x
                .iter()
                .map(|v| self.uint(if e == h.index { v.raw().n } else { 0 }, 8))
                .collect();
            self.bound_bin(&bin, h.bit(e), true);
            pages.push(bin);
        }
        for (i, a) in x.iter().enumerate() {
            self.eq(|p| {
                for bin in &pages {
                    bin[i].add(p, 1);
                }
                a.raw().add(p, -1);
            });
        }
        pages
    }

    // Signed saturation. A nonzero overflow is possible only at the
    // corresponding endpoint. The exact equation fixes the rounded value.
    pub fn clamp(&mut self, x: Word, bits: u32) -> Word {
        let lim = 1 << (bits - 1);
        let y = self.signed(x.n.clamp(-lim, lim - 1), bits);
        let mut excess = |high: bool| {
            let v = if high { x.n - y.n } else { y.n - x.n };
            let a = self.uint(v.max(0), x.bits);
            let flag = self.uint((v > 0) as i64, 1);
            let cap = (1 << x.bits) - 1;
            let slack = self.uint(cap * flag.n - a.n, x.bits);
            self.eq(|p| {
                a.add(p, 1);
                slack.add(p, 1);
                flag.add(p, -cap);
            });
            let end = if high { lim - 1 } else { -lim };
            self.conditional(flag, y.n - end, 2 * lim - 1, |p| {
                y.add(p, 1);
                p.add(1, -end);
            });
            a
        };
        let high = excess(true);
        let low = excess(false);
        self.eq(|p| {
            x.add(p, 1);
            y.add(p, -1);
            high.add(p, -1);
            low.add(p, 1);
        });
        y
    }

    pub fn round(&mut self, n: i64, shift: u32, bits: u32, f: impl FnOnce(&mut Port)) -> Word {
        let bias = (1 << shift) / 2;
        let y = self.signed((n + bias) >> shift, 18);
        let rem = self.uint((n + bias) & ((1 << shift) - 1), shift);
        self.eq(|p| {
            f(p);
            p.add(1, bias);
            y.add(p, -(1 << shift));
            rem.add(p, -1);
        });
        self.clamp(y, bits)
    }

    pub fn sum(&mut self, xs: &[Word], bits: u32) -> Word {
        let s = self.uint(xs.iter().map(|x| x.n).sum(), bits);
        self.eq(|p| {
            for x in xs {
                x.add(p, 1);
            }
            s.add(p, -1);
        });
        s
    }
}

// A two-digit Shout ROM can be compiled to V8 if its columns are affine
// in the second byte and its rows affine in the first. Validate the
// factorization on the *entire* ROM before using it. This avoids opening
// a private read in the link transcript. Every read has two real 8-bit
// one-hot chunks in the attention matrices.
pub(super) struct ProductRom {
    values: Vec<i64>,
    constant: i64,
    a: i64,
    b: i64,
    ab: i64,
}

impl ProductRom {
    pub fn signed() -> &'static Self {
        static ROM: std::sync::OnceLock<ProductRom> = std::sync::OnceLock::new();
        ROM.get_or_init(|| {
            let values: Vec<_> = (0..65536i64)
                .map(|i| ((i & 255) - 128) * ((i >> 8) - 128))
                .collect();
            let constant = values[0];
            let a = values[1] - constant;
            let b = values[256] - constant;
            let ab = values[257] - a - b - constant;
            for (i, &v) in values.iter().enumerate() {
                let (x, y) = ((i & 255) as i64, (i >> 8) as i64);
                assert_eq!(v, constant + a * x + b * y + ab * x * y);
            }
            Self {
                values,
                constant,
                a,
                b,
                ab,
            }
        })
    }

    pub fn encoded(&self) -> Vec<i64> {
        self.values.iter().map(|&v| v + 32768).collect()
    }

    pub fn read(&self, c: &mut Circuit, x: Word, ys: &[Word]) -> Vec<Word> {
        self.terms(c, x, ys)
            .into_iter()
            .map(|z| {
                let w = c.signed(z.n, 18);
                c.eq(|p| {
                    z.add(p, 1);
                    w.add(p, -1);
                });
                w
            })
            .collect()
    }

    // Use both one-hot address chunks. In the public model keep the
    // current-token diagonal in the Shout transcript too. Its 16 lanes
    // have the same address layout at every sequence length. Older lags
    // share this table by exact V8 lowering, avoiding a 512 KiB copy per
    // read. For a private prompt never publish the ROM evaluations.
    pub fn attention(
        &self,
        c: &mut Circuit,
        x: Word,
        ys: &[Word],
        self_lane: impl Fn(usize) -> bool,
    ) -> Vec<Lookup> {
        let row = c.address(x);
        let cols: Vec<_> = ys.iter().map(|&y| c.address(y)).collect();
        let mut reads = self.terms(c, x, ys);
        for (j, read) in reads.iter_mut().enumerate() {
            // An address chunk is the lookup's signed coordinate. The
            // affine part can be folded straight into the consumer.
            if c.native && self_lane(j) {
                let signed = self.values[row.index + 256 * cols[j].index];
                let diag = c.signed(signed, 16);
                let adjust = 128 - x.bias;
                c.eq(|p| {
                    read.add(p, 1);
                    diag.add(p, -1);
                    ys[j].add(p, -adjust);
                });
                c.diagonal.push(([row.chunk(), cols[j].chunk()], diag));
                read.diag = Some(diag);
            }
        }
        reads
    }

    // Split v=v0+v1 per bit of u. Inactive bins vanish, so sum 2^i
    // v1[i] is the mixed term of T[u,v]. No separate product wires.
    pub fn terms(&self, c: &mut Circuit, x: Word, ys: &[Word]) -> Vec<Lookup> {
        assert!(x.bits <= 8 && ys.iter().all(|y| y.bits == 8));
        let mut selected = vec![];
        for b in 0..x.bits {
            let bit = x.bit(b);
            let mut l = vec![];
            let mut r = vec![];
            for y in ys {
                let a = c.uint((1 - bit.n) * y.raw().n, 8);
                let d = c.uint(bit.n * y.raw().n, 8);
                c.eq(|p| {
                    a.add(p, 1);
                    d.add(p, 1);
                    y.raw().add(p, -1);
                });
                l.push(a);
                r.push(d);
            }
            c.bound_bin(&l, bit, false);
            c.bound_bin(&r, bit, true);
            selected.push(r);
        }
        ys.iter()
            .enumerate()
            .map(|(i, &y)| {
                let u = x.raw();
                let v = y.raw();
                let n = self.values[(u.n + 256 * v.n) as usize]
                    + (128 - y.bias) * u.n
                    + (128 - x.bias) * v.n
                    + x.bias * y.bias
                    - 128 * 128;
                Lookup {
                    x,
                    y,
                    n,
                    diag: None,
                    selected: selected.iter().map(|bin| bin[i]).collect(),
                }
            })
            .collect()
    }
}

#[derive(Clone)]
pub(super) struct Lookup {
    pub n: i64,
    x: Word,
    y: Word,
    selected: Vec<Word>,
    diag: Option<Word>,
}

impl Lookup {
    pub fn add(&self, p: &mut Port, weight: i64) {
        let (x, y) = (self.x, self.y);
        if let Some(z) = self.diag {
            z.add(p, weight);
            y.add(p, weight * (128 - x.bias));
            return;
        }
        let rom = ProductRom::signed();
        p.add(1, weight * (rom.constant + x.bias * y.bias - 128 * 128));
        x.raw().add(p, weight * (rom.a + 128 - y.bias));
        y.raw().add(p, weight * (rom.b + 128 - x.bias));
        for (b, v) in self.selected.iter().enumerate() {
            v.add(p, (weight * rom.ab) << b);
        }
    }
}

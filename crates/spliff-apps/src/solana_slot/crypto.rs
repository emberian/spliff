//! Fixed wiring for the two epoch-1117 captures. Each opcode has a
//! reusable matrix. Its physical row and every operand edge are chosen by
//! the relation compiler, never by an address in the witness.
use super::*;
use num_bigint::BigUint as Nat;
use spliff_core::srel::{Port, WireLink};
use std::{
    cell::RefCell,
    collections::HashMap,
    ops::{Add, Mul, Neg, Sub},
};

mod arithmetic;
mod bls;
mod ed;
mod ledger;
mod sha;
pub(crate) mod standalone;
pub(crate) use arithmetic::{Field, F};
pub(crate) use sha::sha_byte;
pub(super) use ledger::BlockClaim;

pub(crate) fn at(Port(t, r, w): Port, offset: usize) -> Port {
    Port(t, r, w + offset as u32)
}

struct Batch {
    count: usize,
    spec: TableSpec,
    equation: Option<arithmetic::Equation>,
    rows: zeroize::Zeroizing<Vec<u64>>,
    public: Vec<u8>,
}

impl Batch {
    fn stride(&self) -> usize {
        self.equation.as_ref().map_or(
            self.spec.num_hints.div_ceil(64) as usize,
            arithmetic::Equation::stride,
        )
    }

    fn len(&self) -> usize {
        self.count
    }

    fn emit(self, w: &mut Witness) {
        let n = self.len();
        let stride = self.stride();
        let Self {
            spec,
            rows,
            public,
            equation,
            ..
        } = self;
        let width = spec.num_hints as usize;
        let source = Packed::new(n, &spec, move |out| {
            if let Some(plan) = &equation {
                out.row_tiles(
                    width,
                    || plan.scratch(),
                    |scratch, i, row| {
                        plan.expand(scratch, &rows[i * stride..], row);
                    },
                );
            } else if width != 0 {
                out.row_tiles(
                    width,
                    || (),
                    |_, i, row| {
                        row.data.copy_from_slice(&rows[i * stride..][..stride]);
                        row.pos = width;
                    },
                );
            }
        });
        w.with_outputs(spec, source, (!public.is_empty()).then_some(public), 1);
    }
}

// Slot captures expose the signatures. Standalone batches prove knowledge
// of them and compile the same edges from public records alone.
#[derive(Clone, Copy, PartialEq)]
enum Signatures {
    Public,
    Private,
    Relation,
}

pub(crate) struct Circuit {
    signatures: Signatures,
    registry_rom: bool,
    first: u16,
    first_rom: u16,
    index: RefCell<HashMap<String, usize>>,
    batches: RefCell<Vec<Batch>>,
    roms: RefCell<Vec<spliff_core::ShoutRomSpec>>,
    edges: RefCell<Vec<WireLink>>,
    error: std::cell::Cell<Option<&'static str>>,
}
impl Circuit {
    pub(crate) fn new(w: &Witness) -> Self {
        Self {
            signatures: Signatures::Public,
            registry_rom: false,
            first: w.srel.tables.len() as u16,
            first_rom: w.srel.shout_roms.len() as u16,
            index: RefCell::default(),
            batches: RefCell::default(),
            roms: RefCell::default(),
            edges: RefCell::default(),
            error: std::cell::Cell::new(None),
        }
    }
    pub(crate) fn relation(w: &Witness) -> Self {
        Self { signatures: Signatures::Relation, ..Self::new(w) }
    }
    fn rom(&self, mut spec: spliff_core::ShoutRomSpec) -> u16 {
        let mut roms = self.roms.borrow_mut();
        let id = self.first_rom + roms.len() as u16;
        spec.virtual_out_id = id;
        roms.push(spec);
        id
    }
    pub(crate) fn row(&self, name: &str, build: impl FnOnce() -> TableSpec, data: &[u8]) -> Port {
        self.append(name, build, |batch| {
            let n = batch.spec.public_ties as usize;
            assert_eq!(n % 8, 0);
            assert_eq!(data.len(), (n + batch.spec.num_hints as usize).div_ceil(8));
            if n != 0 {
                batch.public.extend_from_slice(&data[..n / 8]);
                batch
                    .public
                    .resize(batch.public.len().next_multiple_of(4), 0);
            }
            if self.signatures == Signatures::Relation {
                return;
            }
            for chunk in data[n / 8..].chunks(8) {
                let mut bytes = [0; 8];
                bytes[..chunk.len()].copy_from_slice(chunk);
                batch.rows.push(u64::from_le_bytes(bytes));
            }
        })
    }
    fn words(&self, name: &str, build: impl FnOnce() -> TableSpec, data: &[u64]) -> Port {
        self.append(name, build, |batch| {
            assert_eq!(batch.spec.public_ties, 0);
            assert_eq!(data.len(), batch.spec.num_hints.div_ceil(64) as usize);
            batch.rows.extend_from_slice(data);
        })
    }
    fn append(
        &self,
        name: &str,
        build: impl FnOnce() -> TableSpec,
        write: impl FnOnce(&mut Batch),
    ) -> Port {
        let mut batches = self.batches.borrow_mut();
        let mut index = self.index.borrow_mut();
        let id = if let Some(&id) = index.get(name) {
            id
        } else {
            let mut spec = build();
            spec.name = name.into();
            let id = batches.len();
            batches.push(Batch {
                count: 0,
                spec,
                equation: None,
                rows: Default::default(),
                public: vec![],
            });
            index.insert(name.into(), id);
            id
        };
        let b = &mut batches[id];
        let row = b.len();
        b.count += 1;
        if self.signatures != Signatures::Relation || b.spec.public_ties != 0 {
            write(b);
        }
        Port(
            u16::try_from(usize::from(self.first) + id).expect("too many circuit tables"),
            u32::try_from(row).expect("too many circuit rows"),
            2,
        )
    }
    fn table_id(&self, name: &str) -> u16 {
        self.first + self.index.borrow()[name] as u16
    }
    pub(crate) fn copy(&self, a: Port, b: Port, bits: usize) {
        self.edges
            .borrow_mut()
            .push(WireLink::Copy(a, b, bits.try_into().unwrap()));
    }
    pub(crate) fn pin(&self, p: Port, bytes: &[u8]) {
        let mut edges = self.edges.borrow_mut();
        for (i, chunk) in bytes.chunks(8).enumerate() {
            let mut v = [0; 8];
            v[..chunk.len()].copy_from_slice(chunk);
            edges.push(WireLink::Pin(
                at(p, i * 64),
                (8 * chunk.len()) as u8,
                u64::from_le_bytes(v),
            ));
        }
    }
    fn bit(&self, p: Port, v: bool) {
        self.edges.borrow_mut().push(WireLink::Pin(p, 1, v as u64));
    }
    fn fail(&self, message: &'static str) {
        if self.error.get().is_none() {
            self.error.set(Some(message));
        }
    }
    pub(crate) fn finish(self, w: &mut Witness) -> Result<()> {
        if let Some(message) = self.error.get() {
            return Err(message.into());
        }
        assert_eq!(self.first as usize, w.srel.tables.len());
        assert_eq!(self.first_rom as usize, w.srel.shout_roms.len());
        for batch in self.batches.into_inner() {
            batch.emit(w);
        }
        w.srel.shout_roms.extend(self.roms.into_inner());
        let hw = w.srel.hotwire.as_mut().ok_or("missing execution trace")?;
        hw.bindings.extend(self.edges.into_inner());
        bindings::compact(hw);
        Ok(())
    }
}

fn public_table(n: usize) -> TableSpec {
    crate::public_table("", u32::try_from(n).expect("public row width"), 0)
}

fn majority(t: &mut TableSpec, a: u32, b: u32, c: u32) -> u32 {
    if a == b || a == c {
        return a;
    }
    if b == c {
        return b;
    }
    if b <= 1 && c <= 1 {
        return a;
    }
    let dst = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::Maj3 { dst, a, b, c });
    t.constraints.push(SparseRow::affine_bit(vec![
        (a, 1),
        (b, 1),
        (c, 1),
        (dst, -2),
    ]));
    dst
}

// x < p iff x + (2^width - p) has no final carry. A run of zero
// constant bits propagates the incoming carry by AND, a run of ones
// by OR. Bias the population so the predicate is its bit of weight 16.
pub(crate) fn canonical(t: &mut TableSpec, base: u32, width: u32, p: &Nat) {
    let bound = (Nat::from(1u8) << width as usize) - p;
    let mut carry = 0;
    let mut i = 0;
    while i < width {
        let bit = bound.bit(i.into());
        let mut end = i + 1;
        while end < width && end - i < 15 && bound.bit(end.into()) == bit {
            end += 1;
        }
        if end - i <= 5 {
            for j in i..end {
                carry = majority(t, base + j, u32::from(bit), carry);
            }
        } else {
            let bias = if bit { 15 } else { 15 - (end - i) };
            let mut inputs: Vec<_> = (i..end).map(|j| base + j).collect();
            inputs.push(carry);
            let dst = t.num_wires;
            let mut terms: Vec<_> = inputs.iter().map(|&w| (w, 1)).collect();
            if bias != 0 {
                terms.push((1, bias as i8));
            }
            terms.extend((0..5).map(|j| (dst + j, -(1 << j))));
            linear(t, terms);
            inputs.resize(inputs.len() + bias as usize, 1);
            t.forward_schedule
                .push(BitSliceOp::PopCount { dst, inputs });
            t.num_wires += 5;
            carry = dst + 4;
        }
        i = end;
    }
    linear(t, [(carry, 1)]);
}

// Choose(e,f,g) = Maj(f,g,e XOR g). Each affine form must be a bit,
// which determines the corresponding majority uniquely.
fn choose(t: &mut TableSpec, tmp: u32, dst: u32, e: u32, f: u32, g: u32) {
    let carry = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::SkipAdd {
        dst_lo: tmp,
        dst_hi: carry,
        inputs: [e, e, g, g, 0, 0, 0],
    });
    t.forward_schedule.push(BitSliceOp::Maj3 {
        dst,
        a: f,
        b: g,
        c: tmp,
    });
    t.constraints
        .push(SparseRow::affine_bit(vec![(e, 1), (g, 1), (carry, -2)]));
    t.constraints.push(SparseRow::affine_bit(vec![
        (f, 1),
        (g, 2),
        (e, 1),
        (carry, -2),
        (dst, -2),
    ]));
}

fn le(x: &Nat, n: usize) -> Vec<u8> {
    let mut out = x.to_bytes_le();
    assert!(out.len() <= n);
    out.resize(n, 0);
    out
}

impl Cert {
    fn message(&self) -> [u8; 43] {
        let mut msg = [0u8; 43];
        msg[0] = 1;
        msg[1..9].copy_from_slice(&self.target.to_le_bytes());
        msg[9..41].copy_from_slice(&self.id);
        msg[41..].copy_from_slice(&50093u16.to_le_bytes());
        msg
    }
}

pub(super) fn signatures(
    w: &mut Witness,
    claim: &BlockClaim,
    leaders: &[Leader],
    cert: &Cert,
    voters: &[(u64, &[u8])],
    mut sha: Vec<Block>,
) -> Result<()> {
    let msg = cert.message();
    let xmd = sha::Xmd::new(&mut sha, &msg);
    let sha_table = w.srel.tables.len() as u16;
    hashes::compressions(w, Hash::Sha256, sha)?;
    let quorum = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "votor_quorum")
        .ok_or("missing quorum")? as u16;
    let c = Circuit {
        registry_rom: true,
        ..Circuit::new(w)
    };
    let ed = ed::prove(&c, claim.slot, leaders)?;
    for (i, leader) in leaders.iter().enumerate() {
        let root = Port(ed, i as u32, 514);
        // Only the public Ed25519 root needs byte swapping. All 32
        // digests in this FEC set have the same SHA word layout.
        let first = leader.sha_rows[0];
        for j in 0..32 {
            c.copy(at(root, j * 8), sha::sha_byte(sha_table, first, 2, j), 8);
        }
        copy_rows(
            &mut c.edges.borrow_mut(),
            Port(sha_table, first as u32, 2),
            Port(sha_table, (first + ledger::SHRED_ROWS) as u32, 2),
            256,
            31,
            ledger::SHRED_ROWS as u32,
        );
    }
    let vote = bls::prove(&c, cert, &msg, voters, quorum, &xmd, sha_table)?;
    ledger::bind(&c, sha_table, claim, leaders, vote, quorum, cert);
    let head = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "sbpf_bank_hash")
        .ok_or("missing executed bank")?;
    c.copy(
        Port(head as u16, 0, 578),
        Port(c.table_id("solana_block"), 0, 66),
        256,
    );
    c.finish(w)
}

#[cfg(test)]
mod tests;

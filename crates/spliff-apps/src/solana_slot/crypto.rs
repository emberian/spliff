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
use arithmetic::{Field, F};
pub(super) use ledger::BlockClaim;

fn at(Port(t, r, w): Port, offset: usize) -> Port {
    Port(t, r, w + offset as u32)
}

struct Batch {
    spec: TableSpec,
    rows: Vec<u8>,
    public: Vec<u8>,
}

struct Circuit {
    first: u16,
    first_rom: u16,
    index: RefCell<HashMap<String, usize>>,
    batches: RefCell<Vec<Batch>>,
    roms: RefCell<Vec<spliff_core::ShoutRomSpec>>,
    edges: RefCell<Vec<WireLink>>,
    error: std::cell::Cell<Option<&'static str>>,
}
impl Circuit {
    fn new(w: &Witness) -> Self {
        Self {
            first: w.srel.tables.len() as u16,
            first_rom: w.srel.shout_roms.len() as u16,
            index: RefCell::default(),
            batches: RefCell::default(),
            roms: RefCell::default(),
            edges: RefCell::default(),
            error: std::cell::Cell::new(None),
        }
    }
    fn rom(&self, mut spec: spliff_core::ShoutRomSpec) -> u16 {
        let mut roms = self.roms.borrow_mut();
        let id = self.first_rom + roms.len() as u16;
        spec.virtual_out_id = id;
        roms.push(spec);
        id
    }
    fn row(&self, name: &str, build: impl FnOnce() -> TableSpec, data: &[u8]) -> Port {
        let mut batches = self.batches.borrow_mut();
        let mut index = self.index.borrow_mut();
        let id = if let Some(&id) = index.get(name) {
            id
        } else {
            let mut spec = build();
            spec.name = name.into();
            let id = batches.len();
            batches.push(Batch {
                spec,
                rows: vec![],
                public: vec![],
            });
            index.insert(name.into(), id);
            id
        };
        let b = &mut batches[id];
        let n = b.spec.public_ties as usize;
        let m = b.spec.num_hints as usize;
        assert_eq!(n % 8, 0);
        assert_eq!(data.len(), (n + m).div_ceil(8));
        let row = if n == 0 {
            b.rows.len() / data.len()
        } else {
            b.public.len() / (n.div_ceil(32) * 4)
        };
        if n != 0 {
            b.public.extend(&data[..n / 8]);
            b.public.resize(b.public.len().next_multiple_of(4), 0);
        }
        b.rows.extend(&data[n / 8..]);
        Port(
            u16::try_from(usize::from(self.first) + id).expect("too many circuit tables"),
            u32::try_from(row).expect("too many circuit rows"),
            2,
        )
    }
    fn table_id(&self, name: &str) -> u16 {
        self.first + self.index.borrow()[name] as u16
    }
    fn copy(&self, a: Port, b: Port, bits: usize) {
        self.edges
            .borrow_mut()
            .push(WireLink::Copy(a, b, bits.try_into().unwrap()));
    }
    fn pin(&self, p: Port, bytes: &[u8]) {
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
    fn finish(self, w: &mut Witness) -> Result<()> {
        if let Some(message) = self.error.get() {
            return Err(message.into());
        }
        assert_eq!(self.first as usize, w.srel.tables.len());
        assert_eq!(self.first_rom as usize, w.srel.shout_roms.len());
        for Batch { spec, rows, public } in self.batches.into_inner() {
            let m = spec.num_hints as usize;
            let stride = m.div_ceil(8);
            let n = if stride != 0 {
                rows.len() / stride
            } else {
                public.len() / (4 * spec.public_ties.div_ceil(32) as usize)
            };
            w.output_table(
                spec,
                n,
                (!public.is_empty()).then_some(public),
                1,
                move |i, r| {
                    let src = &rows[i * stride..(i + 1) * stride];
                    r.bytes(&src[..m / 8]);
                    if m % 8 != 0 {
                        r.put(src[m / 8] as u64, m % 8);
                    }
                },
            );
        }
        w.srel.shout_roms.extend(self.roms.into_inner());
        let hw = w.srel.hotwire.as_mut().ok_or("missing execution trace")?;
        hw.bindings.extend(self.edges.into_inner());
        hw.coalesce_bindings();
        Ok(())
    }
}

fn public_table(n: usize) -> TableSpec {
    crate::public_table("", u32::try_from(n).expect("public row width"), 0)
}

fn full(t: &mut TableSpec, a: u32, b: u32, c: u32) -> (u32, u32) {
    let lo = t.num_wires;
    t.num_wires += 2;
    t.forward_schedule.push(BitSliceOp::SkipAdd {
        dst_lo: lo,
        dst_hi: lo + 1,
        inputs: [a, a, b, b, c, c, 0],
    });
    linear(t, [(a, 1), (b, 1), (c, 1), (lo, -1), (lo + 1, -2)]);
    (lo, lo + 1)
}
fn and(t: &mut TableSpec, a: u32, b: u32) -> u32 {
    let dst = t.num_wires;
    t.num_wires += 1;
    t.forward_schedule.push(BitSliceOp::And { dst, a, b });
    t.constraints.push(SparseRow::product(vec![(dst, 1)], a, b));
    dst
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
    let c = Circuit::new(w);
    let ed = ed::prove(&c, claim.slot, leaders)?;
    for (i, leader) in leaders.iter().enumerate() {
        let root = Port(ed, i as u32, 514);
        // Only the public Ed25519 root needs byte swapping. All 32
        // digests in this FEC set have the same SHA word layout.
        let first = leader.sha_rows[0];
        for j in 0..32 {
            c.copy(at(root, j * 8), sha::sha_byte(sha_table, first, 2, j), 8);
        }
        for &end in &leader.sha_rows[1..] {
            c.copy(
                Port(sha_table, first as u32, 2),
                Port(sha_table, end as u32, 2),
                256,
            );
        }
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

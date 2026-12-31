//! Fixed byte windows of G use Shout. For the variable bases, Twist
//! holds one 16-entry table, with the same one-hot address on all limbs.
use super::*;
use k256::elliptic_curve::Group;
use rayon::prelude::*;
use spliff_core::{srel::WireLink, OneHotChunkSpec, ShoutRomSpec, TwistMemSpec};
use std::sync::OnceLock;

const GENERATOR: &str = "ecdsa_generator";
const WINDOW: &str = "ecdsa_window16";

// Entry zero is the internal encoding of infinity. Every other entry
// is a finite multiple of the generator. This is public key material.
fn generate<P: Group>(encode: impl Fn(&P) -> [u8; 64] + Sync) -> Vec<[u8; 64]> {
    let mut base = P::generator();
    let bases: Vec<_> = (0..32)
        .map(|_| {
            let window = base;
            for _ in 0..8 {
                base = base.double();
            }
            window
        })
        .collect();
    bases
        .par_iter()
        .flat_map_iter(|&base| {
            let mut point = P::identity();
            let encode = &encode;
            (0..256).map(move |i| {
                if i == 0 {
                    return [0; 64];
                }
                point += base;
                let mut bytes = encode(&point);
                bytes[..32].reverse();
                bytes[32..].reverse();
                bytes
            })
        })
        .collect()
}

fn generators(p256: bool) -> &'static [[u8; 64]] {
    static P: OnceLock<Vec<[u8; 64]>> = OnceLock::new();
    static K: OnceLock<Vec<[u8; 64]>> = OnceLock::new();
    if p256 {
        P.get_or_init(|| {
            generate::<p256::ProjectivePoint>(|p| {
                p.to_encoded_point(false).as_bytes()[1..]
                    .try_into()
                    .unwrap()
            })
        })
    } else {
        K.get_or_init(|| {
            generate::<k256::ProjectivePoint>(|p| {
                p.to_encoded_point(false).as_bytes()[1..]
                    .try_into()
                    .unwrap()
            })
        })
    }
}

fn generator_table() -> TableSpec {
    // Point, byte, pinned window number, then seven little-endian chunks.
    let mut t = table("", 512 + 16 + 26);
    let ptr = crate::pointer(&mut t, 530, 13);
    crate::decode_pointer(&mut t, &ptr, 514);
    t
}

fn window_table() -> TableSpec {
    // Old and new points, one-hot selector, two bits each of d and e.
    let mut t = table("", 1024 + 16 + 4);
    let ptr = OneHotChunkSpec {
        base_wire: 1026,
        log_width: 4,
    };
    t.onehot_chunks.push(ptr);
    crate::decode_pointer(&mut t, &[ptr], 1042);
    t
}

// Install the reader bindings once for the whole batch, after the circuit
// has assigned table IDs. The key depends only on the curve and row counts.
pub(in crate::ecdsa) fn finish(c: Circuit, w: &mut Witness, p256: bool) -> Result<()> {
    c.finish(w)?;
    let s = &mut w.srel;
    let index = |name: &str| s.tables.iter().position(|t| t.name == name).unwrap() as u16;
    let (generator, window) = (index(GENERATOR), index(WINDOW));
    let mut columns = vec![vec![0; 8192]; 16];
    for (i, point) in generators(p256).iter().enumerate() {
        for (col, &word) in columns.iter_mut().zip(point.as_chunks::<4>().0) {
            col[i] = i64::from(u32::from_le_bytes(word));
        }
    }
    let rom = s.shout_roms.len() as u16;
    s.shout_roms.push(ShoutRomSpec {
        name: GENERATOR.into(),
        log_entries: 13,
        value_cols: columns,
        reader_table: generator,
        addr_chunks: s.tables[generator as usize].onehot_chunks.clone(),
        virtual_out_id: rom,
    });
    let links = &mut s.hotwire.as_mut().unwrap().bindings;
    for col in 0..16 {
        let start = 2 + 32 * col;
        links.push(WireLink::Rom(rom, col as u16, start, 32));
        // The read tie fixes old to the previous value. Adding new - old
        // therefore sets the cell exactly to the unsigned 32-bit new limb.
        let memory = s.twist_memories.len() as u16;
        s.twist_memories.push(TwistMemSpec {
            name: format!("{WINDOW}_{col}"),
            log_cells: 4,
            block_words: 16,
            accessor_table: window,
            addr_chunks: s.tables[window as usize].onehot_chunks.clone(),
            delta_wires: (0..32)
                .flat_map(|i| [(start + i, -(1i64 << i)), (start + 512 + i, 1i64 << i)])
                .collect(),
        });
        links.push(WireLink::Memory(memory, start, 32));
    }
    Ok(())
}

impl Point<'_> {
    fn write(self, dst: &mut [u8]) {
        dst[..32].copy_from_slice(&self.x.bytes());
        dst[32..].copy_from_slice(&self.y.bytes());
    }
}

impl Curve<'_> {
    pub(super) fn fixed_sum<'a>(&'a self, t: F<'a>, mut acc: Point<'a>) -> Point<'a> {
        let f = &self.base;
        let entries = generators(self.p256);
        for (w, byte) in t.bytes().into_iter().enumerate() {
            let addr = w * 256 + usize::from(byte);
            let xy = &entries[addr];
            let mut data = [0; 70];
            data[..64].copy_from_slice(xy);
            data[64..66].copy_from_slice(&(addr as u16).to_le_bytes());
            let mut ptr = 0u32;
            for i in 0..7 {
                ptr |= 1 << (4 * i + ((addr >> (2 * i)) & 3));
            }
            data[66..].copy_from_slice(&ptr.to_le_bytes());
            let row = f.c.row(GENERATOR, generator_table, &data);
            f.c.copy(at(t.port, 8 * w), at(row, 512), 8);
            f.c.pin(at(row, 520), &[w as u8]);
            let point = Point {
                x: f.from_port(row, Nat::from_bytes_le(&xy[..32])),
                y: f.from_port(at(row, 256), Nat::from_bytes_le(&xy[32..])),
            };
            acc = self.add(acc, point);
        }
        acc
    }

    fn access(&self, addr: usize, old: Point<'_>, new: Point<'_>) -> Port {
        let mut data = [0; 131];
        old.write(&mut data[..64]);
        new.write(&mut data[64..128]);
        data[128..130].copy_from_slice(&(1u16 << addr).to_le_bytes());
        data[130] = addr as u8;
        self.base.c.row(WINDOW, window_table, &data)
    }

    pub(super) fn joint<'a>(&'a self, r: Point<'a>, q: Point<'a>, d: F<'a>, e: F<'a>) -> Point<'a> {
        let f = &self.base;
        let zero = self.identity();
        let mut entries = [zero; 16];
        for (step, base) in [(1, r), (4, q)] {
            entries[step] = base;
            entries[2 * step] = self.double(base);
            entries[3 * step] = self.add(entries[2 * step], base);
        }
        for b in 1..4 {
            for a in 1..4 {
                entries[4 * b + a] = self.add(entries[a], entries[4 * b]);
            }
        }
        // Cell zero is never written. Pin every other write address, and
        // clear the table after the last read to isolate successive signatures.
        let write = |clear: bool| {
            for (addr, &point) in entries.iter().enumerate().skip(1) {
                let (old, new) = if clear { (point, zero) } else { (zero, point) };
                let row = self.access(addr, old, new);
                f.c.pin(at(row, 1024), &(1u16 << addr).to_le_bytes());
                f.c.copy(new.x.port, at(row, 512), 256);
                f.c.copy(new.y.port, at(row, 768), 256);
            }
        };
        write(false);
        let (db, eb) = (d.bytes(), e.bytes());
        let digits = (0..64).rev().map(|i| {
            let digit = |x: &[u8]| usize::from((x[i / 4] >> (2 * (i % 4))) & 3);
            let addr = digit(&db) + 4 * digit(&eb);
            let selected = entries[addr];
            let row = self.access(addr, selected, selected);
            f.c.copy(at(d.port, 2 * i), at(row, 1040), 2);
            f.c.copy(at(e.port, 2 * i), at(row, 1042), 2);
            f.c.copy(row, at(row, 512), 512);
            Point {
                x: f.from_port(row, selected.x.val()),
                y: f.from_port(at(row, 256), selected.y.val()),
            }
        });
        let acc = self.radix4(digits);
        write(true);
        acc
    }
}

//! Every 64-bit cell has two unsigned 32-bit Twist lanes. Their increments
//! are exact differences, so each prefix stays in [0, 2^32) by induction.
use super::*;

pub(super) fn carries(old: u64, delta: u64) -> u64 {
    u64::from((old as u32).overflowing_add(delta as u32).1)
        | (u64::from(old.overflowing_add(delta).1) << 1)
}
pub(super) fn update(t: &mut TableSpec, old: u32, delta: u32, new: u32, carry: u32) {
    for j in 0..2 {
        let mut eq = vec![(carry + j, -1, 32)];
        if j != 0 {
            eq.push((carry, 1, 0));
        }
        for i in 0..32 {
            let k = j * 32 + i;
            eq.extend([
                (old + k, 1, i as u8),
                (delta + k, 1, i as u8),
                (new + k, -1, i as u8),
            ]);
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
}
fn twist(w: &mut Witness, id: u16, name: &str, addr: Vec<OneHotChunkSpec>, old: u32, new: u32) {
    for j in [0, 32] {
        let index = w.srel.twist_memories.len() as u16;
        let lane = old + j;
        let next = new + j;
        w.srel.twist_memories.push(TwistMemSpec {
            name: if j == 0 {
                name.into()
            } else {
                format!("{name}_hi")
            },
            log_cells: addr.iter().map(|c| c.log_width).sum(),
            block_words: 2,
            accessor_table: id,
            addr_chunks: addr.clone(),
            delta_wires: (0..32)
                .flat_map(|k| [(next + k, 1i64 << k), (lane + k, -(1i64 << k))])
                .collect(),
        });
        links(w).push(WireLink::Memory(index, lane, 32));
    }
}

/// Flag, five-bit index and one 64-bit value: the form in which the
/// retirement row states each of its three register accesses.
pub(super) const RECORD: u16 = 70;
const NEW: u32 = 8;
/// The value before the access, read from the two Twist lanes.
pub(super) const OLD: u32 = NEW + 64;

// Read rs1, read rs2, then read and update rd. Both sources therefore
// see the old value even when all three indices are identical.
//
// A record supplies the value after the access. A read leaves the cell
// unchanged, so its record is also the value read. For a write the old
// value stays inside this table: Twist reads it and nothing else uses it.
pub(super) fn registers(w: &mut Witness, data: &Arc<Data>, base: u32, size: u32) -> u16 {
    let n = data.trace.pc.len();
    let mut t = table("registers", 134 + 10);
    let ptr = pointer(&mut t, 136, 5);
    decode_pointer(&mut t, &ptr, 3);
    let read = not(&mut t, 2);
    for i in 0..64 {
        let saved = and(&mut t, read, OLD + i);
        t.constraints
            .push(SparseRow::product(vec![(saved, 1)], read, NEW + i));
    }
    let mut regs = [0u64; 32];
    let id = w.srel.tables.len() as u16;
    let l = links(w);
    for i in 0..n as u32 {
        for (j, field) in [RS1, RS2, size].into_iter().enumerate() {
            l.push(WireLink::Copy(
                Port(0, i, base + field),
                Port(id, 3 * i + j as u32, 2),
                RECORD,
            ));
        }
        let d = data.at(i as usize);
        regs[d.rd] = regs[d.rd].wrapping_add(data.trace.delta[i as usize]);
    }
    for i in 0..32 {
        l.push(WireLink::Pin(
            Port(id, 3 * n as u32 + i, 2),
            6,
            (i * 2).into(),
        ));
    }
    let data = data.clone();
    w.packed(t, 3 * n + 32, move |out| {
        let index = |i: usize| {
            if i >= 3 * n {
                i - 3 * n
            } else {
                let d = data.at(i / 3);
                [d.a, d.b, d.rd][i % 3]
            }
        };
        out.bits(6, |i| {
            2 * index(i) as u64 + u64::from(i < 3 * n && i % 3 == 2)
        });
        out.generated::<2>(|i| {
            if i >= 3 * n {
                return [regs[i - 3 * n]; 2];
            }
            let old = data.trace.operands[i / 3][i % 3];
            let delta = if i % 3 == 2 {
                data.trace.delta[i / 3]
            } else {
                0
            };
            [old.wrapping_add(delta), old]
        });
        out.pointer(5, |i| index(i) as u64);
    });
    twist(w, id, "registers", ptr, OLD, NEW);
    id
}

#[derive(Clone, Copy)]
pub(super) struct Ram {
    pub id: u16,
    pub first: u32,
    pub old: u32,
}

// An ordinary image is also the initial data RAM, including constants
// read by SHA-256. The sparse guest's entire address map is disjoint
// from the image. Each translated word address is checked in both cases.
pub(super) fn ram(
    w: &mut Witness,
    data: &Arc<Data>,
    code: &[u8],
    chase: bool,
    time: u8,
) -> Result<Option<Ram>> {
    if data.trace.mem.is_empty() {
        return Ok(None);
    }
    let address_bits = if chase { 14 } else { 19 };
    let encode = move |a: u64| if chase { ((a >> 48) << 1) | (a & 1) } else { a };
    for &(_, a, _, _) in &data.trace.mem {
        let v = encode(a);
        let decoded = if chase {
            ((v >> 1) << 48) | 0x1000 | (v & 1)
        } else {
            v
        };
        if v >> address_bits != 0 || decoded != a {
            return Err("address outside guest RAM map".into());
        }
    }
    let mut init = Vec::new();
    let mut final_words = [0; 4];
    if !chase {
        for chunk in code.chunks(8) {
            let mut b = [0; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            init.push(u64::from_le_bytes(b));
        }
        for &(_, a, delta, old) in &data.trace.mem {
            if let Some(x) = final_words.get_mut(a.wrapping_sub(0x300000 / 8) as usize) {
                *x = old.wrapping_add(delta);
            }
        }
    }
    let first = init.len();
    let last = first + data.trace.mem.len();
    let rows = last + if chase { 0 } else { 4 };
    let delta = 2 + 2 * u32::from(address_bits);
    let carry = delta + 64;
    // Keep old, new, architectural word address and cycle contiguous.
    let old = carry + 2;
    let addr = old + 128;
    let clock = addr + 64;
    let mut t = table("ram", clock + u32::from(time) - 2);
    let ptr = pointer(&mut t, 2, address_bits);
    update(&mut t, old, delta, old + 64, carry);
    if chase {
        // The first digit mixes lane and node. The remaining digits
        // are contiguous high bits of the architectural word address.
        linear(&mut t, [(3, 1), (5, 1), (addr, -1)]);
        linear(&mut t, [(4, 1), (5, 1), (addr + 48, -1)]);
        decode_pointer(&mut t, &ptr[1..], addr + 49);
        equal(&mut t, &bits(addr)[1..48], &constant(0x1000)[1..48]);
        equal(&mut t, &bits(addr)[61..], &[0; 3]);
    } else {
        decode_pointer(&mut t, &ptr, addr);
        equal(&mut t, &bits(addr)[19..], &[0; 45]);
    }
    let id = w.srel.tables.len() as u16;
    for i in (0..first).chain(last..rows) {
        let (a, v) = if i < first {
            (START / 8 + i as u64, init[i])
        } else {
            (0x300000 / 8 + (i - last) as u64, 0)
        };
        for (wire, b, x) in [(addr, 64, a), (delta, 64, v), (clock, time, 0)] {
            links(w).push(WireLink::Pin(Port(id, i as u32, wire), b, x));
        }
    }
    let data = data.clone();
    w.packed(t, rows, move |out| {
        let event = |i: usize| {
            if i < first {
                (0, START / 8 + i as u64, init[i], 0)
            } else if i >= last {
                (
                    0,
                    0x300000 / 8 + (i - last) as u64,
                    0,
                    final_words[i - last],
                )
            } else {
                data.trace.mem[i - first]
            }
        };
        out.pointer(address_bits, |i| encode(event(i).1));
        out.bits(64, |i| event(i).2);
        out.bits(2, |i| {
            let (_, _, d, old) = event(i);
            carries(old, d)
        });
        out.generated::<3>(|i| {
            let (_, a, d, old) = event(i);
            [old, old.wrapping_add(d), a]
        });
        out.bits(time.into(), |i| event(i).0.into());
    });
    twist(w, id, "ram", ptr, old, old + 64);
    Ok(Some(Ram {
        id,
        first: first as u32,
        old,
    }))
}

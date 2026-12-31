//! Every 64-bit cell has two unsigned 32-bit Twist lanes. Their increments
//! are exact differences, so each prefix stays in [0, 2^32) by induction.
use super::*;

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

// Both operands are read before the destination is updated, even if
// their indices coincide. Pack a register event as 3 * cycle + port.
pub(super) fn registers(w: &mut Witness, data: &Arc<Data>, base: u32, size: u32) -> (u16, u32) {
    let n = data.trace.pc.len();
    let mut t = table("registers", 134 + 10);
    let ptr = pointer(&mut t, 136, 5);
    decode_pointer(&mut t, &ptr, 3);
    let read = not(&mut t, 2);
    let id = w.srel.tables.len() as u16;
    let l = links(w);
    // Both products share their entire 33-bit output. A read forces
    // OLD = NEW, while a write forces just the shared output to zero.
    for j in [0, 32] {
        let out = t.num_wires;
        t.num_wires += 33;
        for b in [OLD + j, NEW + j] {
            l.push(WireLink::Product {
                table: id,
                a: read,
                b,
                out,
                a_bits: 1,
                b_bits: 32,
            });
        }
        for i in 0..32 {
            t.forward_schedule.push(BitSliceOp::And {
                dst: out + i,
                a: read,
                b: OLD + j + i,
            });
        }
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: out + 32,
            a: 0,
            b: 0,
        });
    }
    let mut regs = [0u64; 32];
    let mut events = Vec::with_capacity(3 * n);
    for i in 0..n {
        let d = data.at(i);
        for (j, used) in accesses(d.op).into_iter().enumerate() {
            if used {
                events.push((3 * i + j) as u32);
            }
        }
        regs[d.rd] = data.writeback(i);
    }
    for (j, field) in [RS1, RS2, size].into_iter().enumerate() {
        copies(
            l,
            (0, base + field),
            (id, 2),
            RECORD,
            events
                .iter()
                .enumerate()
                .filter_map(|(i, &e)| (e % 3 == j as u32).then_some((e / 3, i as u32))),
        );
    }
    let last = events.len();
    for i in 0..32 {
        l.push(WireLink::Pin(
            Port(id, last as u32 + i, 2),
            6,
            (i * 2).into(),
        ));
    }
    let data = data.clone();
    stream::install::<3>(w, t, last + 32, move |i, out| {
        let (reg, write, old, new) = if i >= last {
            let reg = i - last;
            (reg, false, regs[reg], regs[reg])
        } else {
            let e = events[i] as usize;
            let (cycle, j) = (e / 3, e % 3);
            let d = data.at(cycle);
            let old = data.trace.operands[cycle][j];
            (
                [d.a, d.b, d.rd][j],
                j == 2,
                old,
                if j == 2 { data.writeback(cycle) } else { old },
            )
        };
        out.put((2 * reg) as u64 + u64::from(write), 6);
        out.put(new, 64);
        out.put(old, 64);
        out.pointer(reg as u64, 5);
    });
    twist(w, id, "registers", ptr, OLD, NEW);
    (id, last as u32)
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
    layout: Layout,
) -> Result<Option<Ram>> {
    if data.trace.mem.is_empty() {
        return Ok(None);
    }
    let Layout { chase, time, .. } = layout;
    let address_bits = layout.address_bits();
    for &(_, a, _, _) in &data.trace.mem {
        let v = layout.encode(a);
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
    // Twist already increments by NEW - OLD in each 32-bit lane.
    // Do not witness a second wrapping delta or its two carries.
    let old = 2 + 2 * u32::from(address_bits);
    let addr = old + 128;
    let clock = addr + u32::from(address_bits);
    let mut t = table("ram", clock + u32::from(time) - 2);
    let ptr = pointer(&mut t, 2, address_bits);
    decode_pointer(&mut t, &ptr, addr);
    let id = w.srel.tables.len() as u16;
    for i in (0..first).chain(last..rows) {
        let (a, v) = if i < first {
            (START / 8 + i as u64, init[i])
        } else {
            (0x300000 / 8 + (i - last) as u64, 0)
        };
        // Initialization sees zero by the Twist prefix rule. Terminal
        // snapshots read the old value before clearing each distinct cell.
        links(w).push(WireLink::Pin(
            Port(id, i as u32, addr),
            address_bits + time,
            a,
        ));
        links(w).push(WireLink::Pin(Port(id, i as u32, old + 64), 64, v));
    }
    let data = data.clone();
    stream::install::<4>(w, t, rows, move |i, out| {
        let (cycle, a, old, new) = if i < first {
            (0, START / 8 + i as u64, 0, init[i])
        } else if i >= last {
            (
                0,
                0x300000 / 8 + (i - last) as u64,
                final_words[i - last],
                0,
            )
        } else {
            let (cycle, a, delta, old) = data.trace.mem[i - first];
            (cycle, a, old, old.wrapping_add(delta))
        };
        out.pointer(layout.encode(a), address_bits);
        layout.write_memory(out, cycle, a, old, new);
    });
    twist(w, id, "ram", ptr, old, old + 64);
    Ok(Some(Ram {
        id,
        first: first as u32,
        old,
    }))
}

impl Layout {
    pub(super) fn address_bits(self) -> u8 {
        if self.chase {
            14
        } else {
            19
        }
    }

    fn encode(self, a: u64) -> u64 {
        if self.chase {
            ((a >> 48) << 1) | (a & 1)
        } else {
            a
        }
    }

    pub(super) fn write_memory(self, out: &mut Row, cycle: u32, a: u64, old: u64, new: u64) {
        out.put(old, 64);
        out.put(new, 64);
        out.put(self.encode(a), self.address_bits().into());
        out.put(cycle.into(), self.time.into());
    }
}

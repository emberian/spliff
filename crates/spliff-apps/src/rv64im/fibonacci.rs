//! A circuit for one binary, not an RV64IM retirement relation.
//!
//! It accepts exactly the ten instruction words below and proves the
//! recurrence `Z = X + Y` once per loop iteration. Nothing is decoded or
//! executed in the circuit. The exit PC, the loop counter and every
//! register other than the three that hold Fibonacci numbers are constants
//! that this file computes from the retirement count. The closed forms
//! hold for every permitted count because the counter starts at 4,000,000
//! and the count is at most 2^24, so the loop never exits.
//!
//! Fuse the five-instruction basic block. The two moves alias existing
//! registers. The countdown and branch are static for the permitted prefix.
//! A final partial iteration still executes its ADD, then zero to three
//! further instructions. All outputs refer to the last retired instruction.
use super::*;
use spliff_core::srel::{Port, WireLink};

pub(super) fn witness(code: &[u8], n: usize, trace: Trace, public: Vec<u8>) -> Result<Witness> {
    // Match all operands, immediates and the exact back edge. Recompiling
    // the binary cannot silently change the meaning of this specialization.
    let program = [
        0x00000513u32,
        0x00100593,
        0x003d12b7,
        0x90028293,
        0x00b50333,
        0x00058513,
        0x00030593,
        0xfff28293,
        0xfe0298e3,
        0x00000073,
    ];
    if code
        .iter()
        .copied()
        .ne(program.into_iter().flat_map(u32::to_le_bytes))
    {
        return Err("unexpected Fibonacci loop".into());
    }
    let rows = (n - 4).div_ceil(5);
    let last = (rows - 1) as u32;
    let time = rows.next_power_of_two().ilog2().max(1) as u8;
    let mut w = Witness::new(&format!("rv64im/fibonacci/{n}"), &[]);
    // Hint X,Y. Forward-evaluate Z=X+Y with two checked 32-bit carries.
    let mut t = table("retire_5", 128 + 2 * time as u32);
    let clock = pointer(&mut t, 130, time);
    let z = t.num_wires;
    t.num_wires += 66;
    let mut cin = 0;
    for limb in 0..2 {
        let cout = z + 64 + limb;
        let mut eq = vec![(cin, 1, 0), (cout, -1, 32)];
        for j in 0..32 {
            let i = 32 * limb + j;
            let (x, y) = (2 + i, 66 + i);
            t.forward_schedule.push(BitSliceOp::SkipAdd {
                dst_lo: z + i,
                dst_hi: cout,
                inputs: [x, x, y, y, cin, cin, 0],
            });
            cin = cout;
            eq.extend([(x, 1, j as u8), (y, 1, j as u8), (z + i, -1, j as u8)]);
        }
        t.constraints.push(SparseRow::weighted(eq));
    }
    let mut bindings = vec![
        WireLink::Pin(Port(0, 0, 2), 64, 0),
        WireLink::Pin(Port(0, 0, 66), 64, 1),
    ];
    for (j, c) in clock.iter().enumerate() {
        for r in [0, last] {
            let digit = (r >> (2 * j)) & ((1 << c.log_width) - 1);
            bindings.push(WireLink::Pin(Port(0, r, c.base_wire + digit), 1, 1));
        }
    }
    // Reconstruct consecutive input pairs from the interpreter's actual
    // writes to t1. No second copy of either operand or of Z is streamed.
    let mut values = Vec::with_capacity(rows + 2);
    values.extend([0u64, 1]);
    let mut t1 = 0u64;
    for &delta in trace.delta[4..].iter().step_by(5) {
        t1 = t1.wrapping_add(delta);
        values.push(t1);
    }
    w.packed(t, rows, move |out| {
        out.generated::<2>(|i| [values[i], values[i + 1]]);
        out.pointer(time, |i| i as u64);
    });
    // Public image digest, PC, 32 registers and four RAM words.
    let mut exit = table("exit", 0);
    exit.public_ties = 328 * 8;
    exit.num_wires += exit.public_ties;
    let steps = (n - 5) % 5 + 1;
    let pc = START + 4 * (4 + steps % 5) as u64;
    let counter = 4_000_000 - (n - 4 + 1) / 5;
    let mut expected = vec![0u8; 328];
    expected[..32].copy_from_slice(blake3::hash(code).as_bytes());
    expected[32..40].copy_from_slice(&pc.to_le_bytes());
    expected[80..88].copy_from_slice(&(counter as u64).to_le_bytes());
    for (i, byte) in expected.into_iter().enumerate() {
        let register = i / 8;
        let output = 2 + 8 * i as u32;
        let src = match register {
            11 => z, // t1
            15 => {
                if steps >= 2 {
                    66
                } else {
                    2
                }
            } // a0
            16 => {
                if steps >= 3 {
                    z
                } else {
                    66
                }
            } // a1
            _ => {
                for b in 0..8 {
                    linear(&mut exit, [(output + b, 1), (((byte >> b) & 1) as u32, -1)]);
                }
                continue;
            }
        };
        if i % 8 == 0 {
            bindings.push(WireLink::Copy(Port(0, last, src), Port(1, 0, output), 64));
        }
    }
    let empty = Packed::new(1, &exit, |_: &mut Planes| {});
    w.with_outputs(exit, empty, Some(public), 1);
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![(
            0,
            clock,
            (2..130).collect(),
            (66..130).chain(z..z + 64).collect(),
        )],
        bindings,
        virtual_reads: vec![],
    });
    Ok(w)
}

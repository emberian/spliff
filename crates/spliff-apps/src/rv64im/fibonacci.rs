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

pub(super) fn witness(code: &[u8], n: usize) -> Result<Witness> {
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
    let iterations = (n - 4).div_ceil(5);
    // Amortize the input pair and clock over sixteen consecutive ADDs.
    // The exit reads exactly the requested prefix of the final row.
    let batch = iterations.min(16);
    let rows = iterations.div_ceil(batch);
    let tail = (iterations - 1) % batch;
    let last = (rows - 1) as u32;
    let time = rows.next_power_of_two().ilog2().max(1) as u8;
    let mut w = Witness::new(&format!("rv64im/fibonacci/{n}"), &[]);
    // Hint X,Y. Forward-evaluate Z=X+Y with two checked 32-bit carries.
    let mut t = table("retire_5", 128 + 2 * time as u32);
    let clock = pointer(&mut t, 130, time);
    let mut pair = [2, 66];
    let mut outputs = [0; 3];
    for step in 0..batch {
        let [x, y] = pair;
        let z = t.num_wires;
        t.num_wires += 66;
        let mut cin = 0;
        for limb in 0..2 {
            let cout = z + 64 + limb;
            let mut eq = vec![(cin, 1, 0), (cout, -1, 32)];
            for j in 0..32 {
                let i = 32 * limb + j;
                let (a, b) = (x + i, y + i);
                t.forward_schedule.push(BitSliceOp::SkipAdd {
                    dst_lo: z + i,
                    dst_hi: cout,
                    inputs: [a, a, b, b, cin, cin, 0],
                });
                cin = cout;
                eq.extend([(a, 1, j as u8), (b, 1, j as u8), (z + i, -1, j as u8)]);
            }
            t.constraints.push(SparseRow::weighted(eq));
        }
        if step == tail {
            outputs = [x, y, z];
        }
        pair = [y, z];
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
    let mut values = Vec::with_capacity(rows);
    let (mut x, mut y) = (0u64, 1u64);
    for i in 0..iterations {
        if i % batch == 0 {
            values.push([x, y]);
        }
        if i + 1 < iterations {
            (x, y) = (y, x.wrapping_add(y));
        }
    }
    let sum = x.wrapping_add(y);
    stream::install(&mut w, t, rows, |i, out| {
        out.put(values[i][0], 64);
        out.put(values[i][1], 64);
        out.pointer(i as u64, time);
    });
    // Public image digest, PC, 32 registers and four RAM words.
    let mut exit = public_table("exit", 328 * 8, 0);
    let steps = (n - 5) % 5 + 1;
    let pc = START + 4 * (4 + steps % 5) as u64;
    let counter = 4_000_000 - (n - 4 + 1) / 5;
    let mut public = vec![0u8; 328];
    public[..32].copy_from_slice(blake3::hash(code).as_bytes());
    public[32..40].copy_from_slice(&pc.to_le_bytes());
    public[80..88].copy_from_slice(&(counter as u64).to_le_bytes());
    public[88..96].copy_from_slice(&sum.to_le_bytes());
    let a0 = if steps >= 2 { y } else { x };
    let a1 = if steps >= 3 { sum } else { y };
    public[120..128].copy_from_slice(&a0.to_le_bytes());
    public[128..136].copy_from_slice(&a1.to_le_bytes());
    for (i, &byte) in public.iter().enumerate() {
        let register = i / 8;
        let output = 2 + 8 * i as u32;
        let src = match register {
            11 => outputs[2],                           // t1
            15 => outputs[usize::from(steps >= 2)],     // a0
            16 => outputs[1 + usize::from(steps >= 3)], // a1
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
            pair.into_iter().flat_map(|w| w..w + 64).collect(),
        )],
        bindings,
        virtual_reads: vec![],
    });
    Ok(w)
}

#[test]
fn exit_matches_interpreter_including_partial_iterations() -> Result<()> {
    let code = image("fibonacci")?;
    for n in (5..=14).chain(499..=503) {
        let w = witness(code, n)?;
        let (state, _, _) = run(code, n)?;
        assert_eq!(w.statement[32..40], state.pc.to_le_bytes());
        for (bytes, reg) in w.statement[40..296].chunks_exact(8).zip(state.regs) {
            assert_eq!(bytes, reg.to_le_bytes(), "retirements {n}");
        }
        crate::tests::check_row(&w, 0, w.streams[0].total_rows() - 1);
        crate::tests::check_row(&w, 1, 0);
    }
    Ok(())
}

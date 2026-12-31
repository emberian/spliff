//! Map the rollup ABI and the height-indexed cap ROM into one compiled row.
use super::super::symbolic::{literal, SsaBit};
use super::*;
use std::array::from_fn;

pub(super) struct Image {
    pub table: TableSpec,
    pub cycles: Vec<OneHotChunkSpec>,
    pub rom: ShoutRomSpec,
    pub balances: [[[u32; 32]; 2]; 2],
    pub pcs: Vec<u16>,
}

pub(super) fn image(blocks: usize) -> Result<Image> {
    let bits = blocks.next_power_of_two().ilog2().max(2) as u8;
    // The last 12 hints are the dynamic LWU result. The Shout port
    // constrains the entire limb to the indexed word from this binary.
    let mut t = public_table("rv64im_block", 25 * 32, 12 * 32 + CAP_BITS);
    let private = 2 + t.public_ties;
    let height = 2 + 24 * 32;
    // Public height supplies both the Shout address and Hotwire clock
    // without additional hints. Use two binary chunks for the low digit.
    let mut cycles = Vec::new();
    for i in 0..u32::from(bits) {
        let bit = height + i;
        let base = t.num_wires;
        t.num_wires += 2;
        t.forward_schedule
            .push(BitSliceOp::Not { dst: base, a: bit });
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: base + 1,
            a: bit,
            b: 0,
        });
        linear(&mut t, [(bit, 1), (base + 1, -1)]);
        cycles.extend(pointer(&mut t, base, 1));
    }
    linear(
        &mut t,
        (height + u32::from(bits)..height + 32).map(|i| (i, 1)),
    );
    let inputs = (0..21).map(|i| {
        let base = match i {
            0..=7 => 2 + 32 * i,
            8..=19 => private + 32 * (i - 8),
            _ => height,
        };
        from_fn(|j| base + j as u32)
    });
    let mut rom = None;
    let (roots, pcs) = static_image::compile(CODE, &mut t, inputs, 27, |g, d, mut base| {
        // LWU indexed by the bottom two height bits.
        let Decoded { op, f, imm, .. } = d;
        if op != 3
            || f != 6
            || imm != 0
            || base[2..4] != g.external_word([height, height + 1])
            || rom.is_some()
        {
            return Err("unsupported dynamic RAM access".into());
        }
        base[2..4].fill(SsaBit::ZERO);
        let addr = literal(base).ok_or("dynamic ROM base")?;
        let offset = usize::try_from(addr.checked_sub(START).ok_or("ROM outside image")?)?;
        if offset % 16 != 0 {
            return Err("misaligned ROM".into());
        }
        let data = CODE
            .get(offset..)
            .and_then(|tail| tail.get(..16))
            .ok_or("ROM outside image")?;
        let col: Vec<_> = data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as i64)
            .collect();
        if col.iter().any(|&x| x >= 1 << CAP_BITS) {
            return Err("cap exceeds limb".into());
        }
        let mut value = [SsaBit::ZERO; 64];
        for j in 0..CAP_BITS {
            value[j as usize] = g.external(private + 384 + j);
        }
        rom = Some(ShoutRomSpec {
            name: "limit".into(),
            log_entries: 2,
            value_cols: vec![col],
            reader_table: 0,
            addr_chunks: cycles[..2].to_vec(),
            virtual_out_id: 0,
        });
        Ok(value)
    })?;
    gates::equal(&mut t, &roots[..800], &(2..802).collect::<Vec<_>>());
    let balances = from_fn(|i| {
        [
            from_fn(|j| private + 256 + (32 * i + j) as u32),
            from_fn(|j| roots[800 + 32 * i + j]),
        ]
    });
    Ok(Image {
        table: t,
        cycles,
        rom: rom.ok_or("missing ROM read")?,
        balances,
        pcs,
    })
}

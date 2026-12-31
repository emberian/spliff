//! Each extra B4 table incurs a full panel. The slot already uses Shout,
//! so all 644 public rank bits can share one reader and one epoch ROM.
use super::*;
use rayon::prelude::*;

const WIDTH: usize = 4;
const GROUPS: usize = 644 / WIDTH;
const LOG: u8 = 12; // 8 group bits above the 4 accepted rank bits
const ADDR: u32 = 2 + VOTE_START as u32;
const _: () = assert!(GROUPS * WIDTH == 644 && GROUPS <= 1 << (LOG as usize - WIDTH));

fn reader() -> TableSpec {
    let mut t = table("", VOTE_START as u32 + 3 * u32::from(LOG));
    let ptr = pointer(&mut t, ADDR + u32::from(LOG), LOG);
    decode_pointer(&mut t, &ptr, ADDR);
    t
}

fn columns(points: &[Vec<G1Affine>]) -> Vec<Vec<i64>> {
    let mut cols = vec![vec![0; 1 << LOG]; VOTE_START / 32];
    for (address, point) in points.iter().flatten().enumerate() {
        let words = point
            .x
            .into_bigint()
            .0
            .into_iter()
            .chain(point.y.into_bigint().0);
        for (j, word) in words.enumerate() {
            cols[2 * j][address] = i64::from(word as u32);
            cols[2 * j + 1][address] = (word >> 32) as i64;
        }
    }
    cols
}

pub(super) fn accumulate<'a>(
    f: &'a Field<'a>,
    selected: &[bool; 644],
    quorum: u16,
    voters: &[(u64, &[u8])],
    mut acc: G1<'a>,
    mut offset: G1Projective,
) -> Result<(G1<'a>, G1Projective)> {
    let points = voters
        .par_chunks_exact(WIDTH)
        .enumerate()
        .map(|(i, group)| subset_points(i, group, WIDTH))
        .collect::<Result<Vec<_>>>()?;
    for (i, votes) in selected.chunks_exact(WIDTH).enumerate() {
        let mask = votes
            .iter()
            .enumerate()
            .fold(0, |m, (b, &v)| m | (usize::from(v) << b));
        let addr = ((i << WIDTH) | mask) as u64;
        let x = nat(points[i][mask].x);
        let y = nat(points[i][mask].y);
        let mut words = [0; (VOTE_START + 3 * LOG as usize).div_ceil(64)];
        let mut r = Row {
            data: &mut words,
            pos: 0,
        };
        arithmetic::put_nat(&mut r, &x, FQ_BITS);
        arithmetic::put_nat(&mut r, &y, FQ_BITS);
        r.put(addr, LOG as usize);
        r.pointer(addr, LOG);
        let row = f.c.words("votor_bls_agg", reader, &words);
        if i == 0 {
            let rom = f.c.rom(spliff_core::ShoutRomSpec {
                name: "votor_epoch_subsets".into(),
                log_entries: LOG,
                value_cols: columns(&points),
                reader_table: row.0,
                addr_chunks: reader().onehot_chunks,
                virtual_out_id: 0,
            });
            for col in 0..(VOTE_START / 32) as u16 {
                f.c.edges
                    .borrow_mut()
                    .push(WireLink::Rom(rom, col, 2 + 32 * u32::from(col), 32));
            }
        }
        // Every address bit is bound. In particular, a prover cannot
        // substitute another group's keys or read padded ROM entries.
        f.c.copy(
            Port(quorum, 0, 2 + (i * WIDTH) as u32),
            at(row, VOTE_START),
            WIDTH,
        );
        f.c.pin(at(row, VOTE_START + WIDTH), &[i as u8]);
        offset += points[i][0];
        acc = acc.add(G1(f.from_port(row, x), f.from_port(at(row, FQ_BITS), y)));
    }
    Ok((acc, offset))
}

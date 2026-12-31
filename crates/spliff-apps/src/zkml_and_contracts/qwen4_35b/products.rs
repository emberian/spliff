//! Each row authenticates four output channels over a shared 128-byte
//! activation slice. Matrix bytes stay in original low-nibble-first order.
use super::*;
use spliff_core::srel::WireLink;

pub(super) const COLS: usize = 128;
pub(super) const CHANNELS: usize = 4;

pub(super) fn input(bits: u32) -> u32 {
    2 + bits * WIDTH as u32
}

fn endpoints(bits: u32) -> u32 {
    input(bits) + 8 * COLS as u32
}

// Pack the first two biased weights with radix 2^(bits+8). Both
// multiply the same x, so each product is strictly below the radix
// and the two digits of the 24/32-bit result are exact. Keeping the
// other two lanes adjacent saves a second byte of padding per column.
pub(super) fn tile_spec(id: u16, links: &mut Vec<WireLink>, bits: u32, signed: bool) -> TableSpec {
    assert!(matches!(bits, 4 | 8));
    let end = endpoints(bits);
    let x_base = if signed { end + 256 } else { input(bits) };
    let aux = end + 256 + u32::from(signed) * 8 * COLS as u32;
    let radix = bits + 8;
    let stride = 4 * bits + 8 + 4 * radix;
    let shift = 1 << (bits - 1);
    let mut t = table(&format!("w{bits}a8_4x128"), aux + stride * COLS as u32 - 2);
    let mut sums: [Port; CHANNELS] = std::array::from_fn(|_| Port::default());
    links.reserve(3 * COLS);
    for i in 0..COLS as u32 {
        let x = x_base + 8 * i;
        if signed {
            let raw = input(bits) + 8 * i;
            let mut bias = Port::default();
            bias.word(raw, 7, 1);
            bias.add(raw + 7, -128);
            bias.add(1, 128);
            bias.word(x, 8, -1);
            bias.check(&mut t);
        }
        let a = aux + stride * i;
        let out = a + 4 * bits + 8;
        // The first equation also forces all eight spacer bits to zero.
        for (pair, offset, step) in [(0, 0, radix), (1, bits + radix, bits)] {
            let mut bias = Port::default();
            for j in 0..2 {
                let lane = 2 * pair + j;
                let w = 2 + (lane * COLS as u32 + i) * bits;
                let factor = 1i64 << (j * step);
                bias.word(w, bits - 1, factor);
                bias.add(w + bits - 1, -factor * shift);
                bias.add(1, factor * shift);
                let sum = &mut sums[lane as usize];
                // (a - shift)(x - 128) = ax - 128a - shift*x + 128*shift.
                sum.word(out + lane * radix, radix, 1);
                sum.word(a + offset + j * step, bits, -128);
                sum.word(x, 8, -shift);
                sum.add(1, 128 * shift);
            }
            bias.word(a + offset, step + bits, -1);
            bias.check(&mut t);
        }
        for (lane, width) in [(0, bits + radix), (2, bits), (3, bits)] {
            let offset = if lane == 0 { 0 } else { lane * bits + 8 };
            links.push(WireLink::Product {
                table: id,
                a: a + offset,
                b: x,
                out: out + lane * radix,
                a_bits: width as u8,
                b_bits: 8,
            });
        }
    }
    for (j, sum) in sums.into_iter().enumerate() {
        super::super::finish_dot(&mut t, sum, end + 64 * j as u32);
    }
    t
}

pub(super) fn write_tile(m: &Mat, row: usize, r: &mut Row, signed: bool) {
    let parts = m.x.len() / COLS;
    let part = row % parts;
    let channels = m.y.len() / 4;
    let pack = m.x.len() * channels / m.weights.len();
    let col = |j| ((row / parts * CHANNELS + j) % channels) * parts + part;
    let weights: [&[u8]; CHANNELS] =
        std::array::from_fn(|j| &m.weights[col(j) * (COLS / pack)..][..COLS / pack]);
    for w in weights {
        r.bytes(w);
    }
    let x = &m.x[part * COLS..][..COLS];
    if signed {
        for &word in x.as_chunks::<8>().0 {
            r.put(u64::from_le_bytes(word) ^ 0x8080_8080_8080_8080, 64);
        }
    } else {
        r.bytes(x);
    }
    for j in 0..CHANNELS {
        let k = col(j);
        let before = if part == 0 { 0 } else { m.prefixes[k - 1] };
        r.put(
            u64::from(before as u32) | u64::from(m.prefixes[k] as u32) << 32,
            64,
        );
    }
    if signed {
        r.bytes(x);
    }
    // The four products also fit a single host multiply. Clear the
    // spacer byte in the operand as required by the two bias equations.
    let [a, b, c, d] = weights;
    if pack == 1 {
        for (i, &byte) in x.iter().enumerate() {
            let lo = u64::from(a[i] ^ 128) | u64::from(b[i] ^ 128) << 16;
            let hi = u64::from(c[i] ^ 128) | u64::from(d[i] ^ 128) << 8;
            r.put(lo | hi << 24, 40);
            let lanes = lo | (hi & 255) << 32 | (hi >> 8) << 48;
            r.put(lanes * u64::from(byte), 64);
        }
    } else {
        for (i, &[x0, x1]) in x.as_chunks::<2>().0.iter().enumerate() {
            let low = (u64::from(a[i]) | u64::from(b[i]) << 12) ^ 0x88088;
            let high = (u64::from(c[i]) | u64::from(d[i]) << 12) ^ 0x88088;
            for (shift, byte) in [(0, x0), (4, x1)] {
                let lo = (low >> shift) & 0xf00f;
                let hi = (high >> shift) & 0xf00f;
                r.put(lo | (hi & 15) << 16 | (hi >> 12) << 20, 24);
                r.put((lo | hi << 24) * u64::from(byte), 48);
            }
        }
    }
}

// Wire each activation slice once, then copy it along the channel
// groups. The scalar gate repeats its single authenticated channel.
// All four lanes still have pinned starts and checked endpoints.
pub(super) fn bind_tiles(
    m: &Mat,
    trees: &mut Trees,
    matrix: trees::Span,
    x: trees::Span,
    y: trees::Span,
    salt: usize,
    ends: &mut Vec<usize>,
    table: u16,
) {
    let bits = if table == dense::TABLE { 8 } else { 4 };
    let parts = m.x.len() / COLS;
    let channels = m.y.len() / 4;
    assert!(channels == 1 || channels.is_multiple_of(CHANNELS));
    let groups = channels.div_ceil(CHANNELS);
    let base = *ends.last().unwrap();
    let rows = groups * parts;
    let port = |row: usize, wire| P(table, (base + row) as u32, wire);
    for part in 0..parts {
        let dst = port(part, input(bits));
        x.bind(&mut trees.links, salt + part * COLS, dst, COLS);
        if m.x.len() == 2048 && (base != 0 || table == dense::TABLE) {
            trees
                .links
                .push(Copy(P(1, part as u32, input(4)), dst, 8 * COLS as u16));
        }
    }
    copy_rows(
        &mut trees.links,
        port(0, input(bits)),
        port(parts, input(bits)),
        8 * COLS as u16,
        rows - parts,
        1,
    );
    let bytes = COLS * bits as usize / 8;
    for lane in 0..CHANNELS {
        let channel = lane % channels;
        let end = endpoints(bits) + 64 * lane as u32;
        trees::pin_rows(&mut trees.links, port(0, end), 32, 0, groups, parts as u32);
        for part in 0..parts {
            for block in (0..bytes).step_by(64) {
                matrix.bind_rows(
                    &mut trees.links,
                    (channel * parts + part) * bytes + block,
                    port(part, 2 + ((lane * bytes + block) * 8) as u32),
                    64,
                    groups,
                    (CHANNELS * parts * bytes / 64) as u32,
                    parts as u32,
                );
            }
            if part != 0 {
                copy_rows(
                    &mut trees.links,
                    port(part - 1, end + 32),
                    port(part, end),
                    32,
                    groups,
                    parts as u32,
                );
            }
        }
        // Four groups of four little-endian i32s per compression block.
        for g in 0..groups.min(4) {
            y.bind_rows(
                &mut trees.links,
                salt + 4 * (CHANNELS * g + channel),
                port((g + 1) * parts - 1, end + 32),
                4,
                (groups - g).div_ceil(4),
                1,
                (4 * parts) as u32,
            );
        }
    }
    ends.push(base + rows);
}

// Preserve the original product layout for archived verifier keys.
pub(super) fn end(bits: u32) -> u32 {
    2 + (bits + 8) * WIDTH as u32
}

pub(super) fn spec(table_id: u16, links: &mut Vec<WireLink>, bits: u32) -> TableSpec {
    assert!(matches!(bits, 4 | 8));
    let biased = end(bits) + 64;
    let products = biased + bits * WIDTH as u32;
    let shift = 1 << (bits - 1);
    let mut t = table(
        &format!("w{bits}a8_product512"),
        products + (bits + 8) * WIDTH as u32 - 2,
    );
    let mut sum = Port::default();
    for i in 0..WIDTH as u32 {
        let w = 2 + bits * i;
        let x = 2 + bits * WIDTH as u32 + 8 * i;
        let a = biased + bits * i;
        let out = products + (bits + 8) * i;
        let mut bias = Port::default();
        bias.word(w, bits - 1, 1);
        bias.add(w + bits - 1, -shift);
        bias.add(1, shift);
        bias.word(a, bits, -1);
        bias.check(&mut t);
        links.push(WireLink::Product {
            table: table_id,
            a,
            b: x,
            out,
            a_bits: bits as u8,
            b_bits: 8,
        });
        // (a - shift)(x - 128) = out - 128a - shift*x + 128*shift.
        sum.word(out, bits + 8, 1);
        sum.word(a, bits, -128);
        sum.word(x, 8, -shift);
        sum.add(1, 128 * shift);
    }
    super::super::finish_dot(&mut t, sum, end(bits));
    t
}

#[cfg(test)]
pub(super) fn write(r: &mut Row, packed: &[u8], x: &[u8], before: i32, after: i32) {
    debug_assert_eq!(x.len(), WIDTH);
    debug_assert!(packed.len() == WIDTH || packed.len() == WIDTH / 2);
    r.bytes(packed);
    r.bytes(x);
    r.put(before as u32 as u64, 32);
    r.put(after as u32 as u64, 32);
    let dense = packed.len() == WIDTH;
    let bias = u64::from_le_bytes([if dense { 0x80 } else { 0x88 }; 8]);
    for &word in packed.as_chunks::<8>().0 {
        r.put(u64::from_le_bytes(word) ^ bias, 64);
    }
    if dense {
        for (a, b) in packed.as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0) {
            let mut products = 0;
            for j in 0..4 {
                products |= (u64::from(a[j] ^ 128) * u64::from(b[j])) << (16 * j);
            }
            r.put(products, 64);
        }
    } else {
        for (&w, &[lo, hi]) in packed.iter().zip(x.as_chunks::<2>().0) {
            let a = w ^ 0x88;
            let low = u64::from(a & 15) * u64::from(lo);
            let high = u64::from(a >> 4) * u64::from(hi);
            r.put(low | (high << 12), 24);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_signed_pairs() {
        for width in [4, 8] {
            let mut w = Witness::new("products", &[]);
            let mut links = vec![];
            let t = spec(0, &mut links, width);
            assert_eq!(links.len(), WIDTH);
            assert_eq!(t.num_wires, if width == 4 { 14402 } else { 20546 });
            assert!(t.constraints.iter().all(|g| g.is_linear()));
            let rows = 1 << (width - 1);
            w.table(t, rows, move |i, r| {
                let x = std::array::from_fn::<_, WIDTH, _>(|j| j as u8);
                if width == 4 {
                    let packed = std::array::from_fn::<_, { WIDTH / 2 }, _>(|j| {
                        (2 * i + j / 128) as u8 * 17
                    });
                    write(r, &packed, &x, 0, dot(&packed, &x));
                } else {
                    let packed = std::array::from_fn::<_, WIDTH, _>(|j| (2 * i + j / 256) as u8);
                    write(r, &packed, &x, 0, dense::dot8(&packed, &x));
                }
            });
            for i in 0..rows {
                let bits = crate::tests::check_row(&w, 0, i as u64);
                let read = |base: u32, n: u8| -> u32 {
                    (0..n)
                        .map(|j| u32::from(bits[base as usize + j as usize]) << j)
                        .sum()
                };
                for &link in &links {
                    let WireLink::Product {
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                        ..
                    } = link
                    else {
                        panic!()
                    };
                    assert_eq!(
                        read(a, a_bits) * read(b, b_bits),
                        read(out, a_bits + b_bits)
                    );
                }
            }
        }
    }

    #[test]
    fn folded_product_links() {
        use spliff_core::{SpliffProof, TerminalProfile};
        let mut links = Vec::new();
        let mut w = Witness::new("w4a8-products", &[]);
        let t = spec(0, &mut links, 4);
        w.table(t, 128, |i, r| {
            let a = [i as u8 ^ 0x89; WIDTH / 2];
            let x = std::array::from_fn::<_, WIDTH, _>(|j| (i + j) as u8);
            write(r, &a, &x, 0, dot(&a, &x));
        });
        // A single public row provides the fixed-link region.
        let mut t = contracts::public_table("root", 32, 2);
        let ptr = pointer(&mut t, 34, 1);
        let id = w.output_table(t, 1, Some(vec![0; 4]), 1, |_, r| r.pointer(0, 1));
        links.push(WireLink::Copy(P(id, 0, 2), P(0, 0, END), 32));
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![(id, ptr, vec![], vec![])],
            bindings: links,
            virtual_reads: vec![],
        });
        let proof = spliff_prover::try_prove_relation_with_profile(
            &spliff_cpu::CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            TerminalProfile::CompactZk,
        )
        .unwrap();
        assert!(!SpliffProof::from_bytes(&proof).unwrap().needs_replay());
        let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
        assert!(vk.verify(&w.statement, &proof));
    }
}

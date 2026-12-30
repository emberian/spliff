//! Strict Edwards verification. Both bases are fixed for a leader run.
//! Bake [j*16^i]B and -[j*16^i]A into the 64 joint windows, eliminating
//! all witness doublings from the main scalar chain.
use super::*;
use sha2::{Digest as _, Sha512};

pub(super) fn leader(slot: u64) -> Result<Digest> {
    // getSlotLeaders from the capture driver, in original registry order.
    // Bytes 0..32 are the vote account. The identity follows it.
    let index = match slot {
        482653434 => 113,
        482658242 | 482658243 => 333,
        _ => return Err("missing leader schedule".into()),
    };
    Ok(REGISTRY[121 * index + 32..121 * index + 64].try_into()?)
}

type Point = (Nat, Nat);
fn decompress(p: &Nat, d: &Nat, b: &Digest) -> Result<Point> {
    let mut y = *b;
    y[31] &= 127;
    let y = Nat::from_bytes_le(&y);
    if &y >= p {
        return Err("noncanonical Ed25519 y".into());
    }
    let yy = &y * &y % p;
    let xx = (&yy + p - 1u8) * ((d * &yy + 1u8).modinv(p).ok_or("Ed25519 denominator")?) % p;
    let mut x = xx.modpow(&((p + 3u8) >> 3), p);
    if &x * &x % p != xx {
        x = x * Nat::from(2u8).modpow(&((p - 1u8) >> 2), p) % p;
    }
    if &x * &x % p != xx {
        return Err("invalid Ed25519 point".into());
    }
    if x.bit(0) != (b[31] >= 128) {
        x = p - x;
    }
    if &x == p {
        return Err("negative Ed25519 zero".into());
    }
    Ok((x, y))
}

fn plus(p: &Nat, d: &Nat, (x, y): &Point, (u, v): &Point) -> Point {
    let t = d * x * u * y * v % p;
    let xi = (&t + 1u8).modinv(p).unwrap();
    let yi = (p + 1u8 - &t).modinv(p).unwrap();
    ((x * v + y * u) * xi % p, (x * u + y * v) * yi % p)
}

fn windows(p: &Nat, d: &Nat, mut base: Point) -> Vec<Vec<Point>> {
    (0..64)
        .map(|_| {
            let mut pts = vec![(Nat::from(0u8), Nat::from(1u8))];
            for i in 1..16 {
                pts.push(plus(p, d, &pts[i - 1], &base));
            }
            base = plus(p, d, &pts[15], &base);
            pts
        })
        .collect()
}

fn joint_windows(p: &Nat, d: &Nat, bs: &[Vec<Point>], neg: &[Vec<Point>]) -> Vec<Point> {
    let total = 64 * 256;
    let mut nums = Vec::with_capacity(total);
    let mut dens = Vec::with_capacity(2 * total);
    for (b, a) in bs.iter().zip(neg) {
        for (u, v) in a {
            for (x, y) in b {
                let t = (d * x % p) * (u * y % p) % p * v % p;
                nums.push(((x * v + y * u) % p, (x * u + y * v) % p));
                dens.push((&t + 1u8) % p);
                dens.push((p + 1u8 - &t) % p);
            }
        }
    }
    let mut prefix = Vec::with_capacity(dens.len());
    let mut acc = Nat::from(1u8);
    for den in &dens {
        prefix.push(acc.clone());
        acc = &acc * den % p;
    }
    let mut inv = acc.modinv(p).unwrap();
    let mut invs = vec![Nat::from(0u8); dens.len()];
    for idx in (0..dens.len()).rev() {
        invs[idx] = &inv * &prefix[idx] % p;
        inv = &inv * &dens[idx] % p;
    }
    nums.into_iter()
        .enumerate()
        .map(|(idx, (nx, ny))| (nx * &invs[2 * idx] % p, ny * &invs[2 * idx + 1] % p))
        .collect()
}

fn straus_ptr() -> Vec<OneHotChunkSpec> {
    (0..7)
        .map(|c| OneHotChunkSpec {
            base_wire: 528 + 4 * c,
            log_width: 2,
        })
        .collect()
}

fn rom_cols(joint: &[Point]) -> Vec<Vec<i64>> {
    let mut cols = vec![vec![0i64; 1 << 14]; 16];
    for (addr, (x, y)) in joint.iter().enumerate() {
        let xb = le(x, 32);
        let yb = le(y, 32);
        for c in 0..8 {
            cols[c][addr] = u32::from_le_bytes(xb[4 * c..4 * c + 4].try_into().unwrap()) as i64;
            cols[8 + c][addr] =
                u32::from_le_bytes(yb[4 * c..4 * c + 4].try_into().unwrap()) as i64;
        }
    }
    cols
}

// Joint 256-entry double-base window table backed by a single 2^14-entry Shout ROM:
// (x, y) coordinates (512 bits), two 4-bit digits (j, k), 6-bit window index,
// and 14-bit one-hot address pointer (7 chunks of 4 wires).
fn lookup() -> TableSpec {
    let mut t = table("", 512 + 14 + 28);
    let ptr = pointer(&mut t, 528, 14);
    let mut pos = 514;
    for ch in &ptr {
        for bit in 0..ch.log_width {
            linear(
                &mut t,
                (0..1u32 << ch.log_width)
                    .filter(|v| v >> bit & 1 == 1)
                    .map(|v| (ch.base_wire + v, 1))
                    .chain([(pos, -1)]),
            );
            pos += 1;
        }
    }
    t
}

#[derive(Clone, Copy)]
struct Edwards<'a>(F<'a>, F<'a>);
impl<'a> Edwards<'a> {
    fn add(self, b: Self, d: F<'a>) -> Self {
        let Self(x, y) = self;
        let Self(u, v) = b;
        let xx = x * u;
        let yy = y * v;
        let cross = (x + y) * (u + v) - xx - yy;
        let t = d * xx * yy;
        let one = x.f.k(1);
        // The complete a=-1 law has nonzero denominators on this
        // curve. Constrain the quotient by cross multiplication.
        let div = |a: F<'a>, b: F<'a>| {
            let z =
                x.f.var(a.val() * b.val().modinv(&x.f.p).unwrap_or_default() % &x.f.p);
            (b * z).eq(a);
            z
        };
        Self(div(cross, one + t), div(xx + yy, one - t))
    }
    fn times8(mut self, d: F<'a>) -> Self {
        for _ in 0..3 {
            self = self.add(self, d);
        }
        self
    }
    fn eq(self, b: Self) {
        self.0.eq(b.0);
        self.1.eq(b.1);
    }
}

pub(super) fn prove(c: &Circuit, slot: u64, leaders: &[Leader]) -> Result<u16> {
    let key = leader(slot)?;
    let p = (Nat::from(1u8) << 255usize) - 19u8;
    let l = (Nat::from(1u8) << 252usize) + Nat::from(27742317777372353535851937790883648493u128);
    let d = (&p - 121665u32) * Nat::from(121666u32).modinv(&p).unwrap() % &p;
    let mut base = [0x66; 32];
    base[0] = 0x58;
    let bs = windows(&p, &d, decompress(&p, &d, &base)?);
    let (ax, ay) = decompress(&p, &d, &key)?;
    let neg = windows(&p, &d, (&p - ax, ay));
    let joint = joint_windows(&p, &d, &bs, &neg);
    let f = Field::new(c, "ed25519", p, 32);
    let scalar = Field::new(c, "ed25519_scalar", l, 32);
    let d = f.constant(d);
    for Leader {
        signature: sig,
        root,
        ..
    } in leaders
    {
        if Nat::from_bytes_le(&sig[32..]) >= scalar.p {
            return Err("noncanonical Ed25519 S".into());
        }
        let public = [sig.as_slice(), root].concat();
        let row = c.row("ed25519_leader", || sha::leader(&key, &scalar.p), &public);
        let hash: [u8; 64] = Sha512::new()
            .chain_update(&sig[..32])
            .chain_update(key)
            .chain_update(root)
            .finalize()
            .into();
        let (wide, h) = scalar.reduce(&hash);
        let width = c.batches.borrow()[(row.0 - c.first) as usize]
            .spec
            .num_wires;
        c.copy(Port(row.0, row.1, width - 512), wide, 512);
        let (x, y) = decompress(&f.p, &d.val(), sig[..32].try_into()?)?;
        let r = Edwards(f.var(x), f.var(y));
        c.copy(r.1.port, row, 255);
        c.bit(at(r.1.port, 255), false);
        c.copy(r.0.port, at(row, 255), 1);
        let xx = r.0.sq();
        let yy = r.1.sq();
        (yy - xx).eq(f.k(1) + d * xx * yy);
        let mut acc = Edwards(f.k(0), f.k(1));
        let hbytes = h.bytes();
        for i in 0..64 {
            let j = (sig[32 + i / 2] >> (4 * (i % 2))) & 15;
            let k = (hbytes[i / 2] >> (4 * (i % 2))) & 15;
            let addr = (i << 8) | ((k as usize) << 4) | (j as usize);
            let (ref x_val, ref y_val) = joint[addr];
            let mut words = [0u64; 9];
            let mut writer = Row {
                data: &mut words,
                pos: 0,
            };
            writer.bytes(&le(x_val, 32));
            writer.bytes(&le(y_val, 32));
            writer.put(u64::from(j), 4);
            writer.put(u64::from(k), 4);
            writer.put(i as u64, 6);
            writer.pointer(addr as u64, 14);
            let mut data = [0u8; 70];
            for (dst, w) in data.chunks_mut(8).zip(words) {
                dst.copy_from_slice(&w.to_le_bytes()[..dst.len()]);
            }
            let port = c.row("ed25519_straus", lookup, &data);
            if port.1 == 0 {
                let rom_id = c.rom(spliff_core::ShoutRomSpec {
                    name: "ed25519_straus_rom".into(),
                    log_entries: 14,
                    value_cols: rom_cols(&joint),
                    reader_table: port.0,
                    addr_chunks: straus_ptr(),
                    virtual_out_id: 0,
                });
                for col in 0..16u16 {
                    c.edges.borrow_mut().push(WireLink::Rom(
                        rom_id,
                        col,
                        2 + 32 * u32::from(col),
                        32,
                    ));
                }
            }
            c.copy(at(row, 256 + 4 * i), at(port, 512), 4);
            c.copy(at(h.port, 4 * i), at(port, 516), 4);
            c.edges
                .borrow_mut()
                .push(WireLink::Pin(at(port, 520), 6, i as u64));
            let x = f.from_port(port, x_val.clone());
            let y = f.from_port(at(port, 256), y_val.clone());
            acc = acc.add(Edwards(x, y), d);
        }
        // Match verify_strict: acc == R and 8*R is not a small-order point.
        acc.eq(r);
        let r8 = r.times8(d);
        r8.0.inv();
    }
    Ok(c.table_id("ed25519_leader"))
}

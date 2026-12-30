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

// Pack all 64 windows into one row per signature. Giving each
// window a separate table exceeds the folded tensor address budget
// when composed with the slot's tall lattice table.
const WINDOW: usize = 40 + 1024;
fn lookup(bs: &[Vec<Point>], neg: &[Vec<Point>]) -> TableSpec {
    // Two four-bit digits, two one-hot selectors and four coordinates.
    let mut t = table("", (64 * WINDOW) as u32);
    for (i, (b, a)) in bs.iter().zip(neg).enumerate() {
        let base = (i * WINDOW) as u32;
        for (k, rom) in [b, a].into_iter().enumerate() {
            let sel = base + 10 + 16 * k as u32;
            t.onehot_chunks.push(OneHotChunkSpec {
                base_wire: sel,
                log_width: 4,
            });
            for j in 0..4 {
                let bit = base + 2 + 4 * k as u32 + j;
                linear(
                    &mut t,
                    std::iter::once((bit, -1))
                        .chain((0..16).filter(|&v| v >> j & 1 != 0).map(|v| (sel + v, 1))),
                );
            }
            for j in 0..512 {
                let dst = base + 42 + 512 * k as u32 + j;
                let mut terms = vec![(dst, -1)];
                for (i, (x, y)) in rom.iter().enumerate() {
                    if (if j < 256 { x } else { y }).bit(u64::from(j % 256)) {
                        terms.push((sel + i as u32, 1));
                    }
                }
                linear(&mut t, terms);
            }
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
        let mut data = Vec::with_capacity(64 * WINDOW / 8);
        let mut points = Vec::with_capacity(64);
        for i in 0..64 {
            let j = (sig[32 + i / 2] >> (4 * (i % 2))) & 15;
            let k = (hbytes[i / 2] >> (4 * (i % 2))) & 15;
            let (x, y) = &bs[i][j as usize];
            let (u, v) = &neg[i][k as usize];
            data.push(j | (k << 4));
            data.extend((1u16 << j).to_le_bytes());
            data.extend((1u16 << k).to_le_bytes());
            for z in [x, y, u, v] {
                data.extend(le(z, 32));
            }
            points.push([x, y, u, v]);
        }
        let windows = c.row("ed25519_straus", || lookup(&bs, &neg), &data);
        for (i, coords) in points.into_iter().enumerate() {
            let port = at(windows, i * WINDOW);
            c.copy(at(row, 256 + 4 * i), port, 4);
            c.copy(at(h.port, 4 * i), at(port, 4), 4);
            let [x, y, u, v] = std::array::from_fn(|idx| {
                f.from_port(at(port, 40 + idx * 256), coords[idx].clone())
            });
            acc = acc.add(Edwards(x, y).add(Edwards(u, v), d), d);
        }
        // Match verify_strict as well as the cofactored equation.
        acc.eq(r);
        let r8 = r.times8(d);
        acc.times8(d).eq(r8);
        r8.0.inv();
    }
    Ok(c.table_id("ed25519_leader"))
}

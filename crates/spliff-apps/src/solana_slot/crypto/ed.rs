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

// Extended coordinates for compiling the fixed ROM. T = XY/Z, so
// normalizing X,Y,dT supplies all three affine lookup columns at once.
#[derive(Clone)]
struct Extended {
    x: Nat,
    y: Nat,
    z: Nat,
    t: Nat,
}
impl Extended {
    fn affine(p: &Nat, (x, y): Point) -> Self {
        Self {
            t: &x * &y % p,
            x,
            y,
            z: Nat::from(1u8),
        }
    }
    fn add(&self, b: &Self, p: &Nat, d: &Nat) -> Self {
        let xy = (&self.x * &b.y + &self.y * &b.x) % p;
        let yy = (&self.x * &b.x + &self.y * &b.y) % p;
        let zz = &self.z * &b.z % p;
        let dt = d * &self.t * &b.t % p;
        let plus = &zz + &dt;
        let minus = &zz + p - &dt;
        Self {
            x: &xy * &minus % p,
            y: &yy * &plus % p,
            z: &plus * &minus % p,
            t: &xy * &yy % p,
        }
    }
}

fn windows(p: &Nat, d: &Nat, base: Point) -> Vec<Vec<Extended>> {
    let mut base = Extended::affine(p, base);
    (0..64)
        .map(|_| {
            let mut pts = Vec::with_capacity(16);
            pts.push(Extended::affine(p, (Nat::default(), Nat::from(1u8))));
            pts.push(base.clone());
            for i in 2..16 {
                pts.push(pts[i - 1].add(&base, p, d));
            }
            base = pts[15].add(&base, p, d);
            pts
        })
        .collect()
}

fn joint_windows(p: &Nat, d: &Nat, bs: &[Vec<Extended>], neg: &[Vec<Extended>]) -> Vec<[Nat; 3]> {
    use rayon::prelude::*;
    // Each window needs one inversion for all 256 addresses. Indexed
    // collection keeps the low nibble on the generator in every window.
    bs.par_iter()
        .zip(neg)
        .flat_map_iter(|(b, a)| {
            let mut points = Vec::with_capacity(256);
            let mut acc = Nat::from(1u8);
            for u in a {
                for v in b {
                    let point = u.add(v, p, d);
                    let next = &acc * &point.z % p;
                    points.push((point, acc));
                    acc = next;
                }
            }
            let mut inv = acc.modinv(p).unwrap();
            let mut entries = Vec::with_capacity(256);
            for (point, prefix) in points.into_iter().rev() {
                let scale = &inv * prefix % p;
                inv = inv * point.z % p;
                entries.push([
                    point.x * &scale % p,
                    point.y * &scale % p,
                    d * point.t * scale % p,
                ]);
            }
            entries.into_iter().rev()
        })
        .collect()
}

fn straus_ptr() -> Vec<OneHotChunkSpec> {
    (0..7)
        .map(|c| OneHotChunkSpec {
            base_wire: 784 + 4 * c,
            log_width: 2,
        })
        .collect()
}

fn rom_cols(joint: &[[Nat; 3]]) -> Vec<Vec<i64>> {
    let mut cols = vec![vec![0i64; 1 << 14]; 24];
    for (addr, [x, y, dxy]) in joint.iter().enumerate() {
        for (base, value) in [(0, x), (8, y), (16, dxy)] {
            for (c, digit) in value.iter_u32_digits().enumerate() {
                cols[base + c][addr] = i64::from(digit);
            }
        }
    }
    cols
}

// Joint 256-entry double-base window table backed by a single 2^14-entry Shout ROM:
// (x, y, dxy), two 4-bit digits (j, k), 6-bit window index,
// and 14-bit one-hot address pointer (7 chunks of 4 wires).
fn lookup() -> TableSpec {
    let mut t = table("", 768 + 14 + 28);
    let ptr = pointer(&mut t, 784, 14);
    decode_pointer(&mut t, &ptr, 770);
    t
}

#[derive(Clone, Copy)]
struct Edwards<'a>(F<'a>, F<'a>);
impl<'a> Edwards<'a> {
    // The a=-1 addition law is complete on this curve. Generate both
    // quotients with one inversion, and constrain each cross product.
    fn quotients(x: F<'a>, y: F<'a>, dx: F<'a>, dy: F<'a>) -> Self {
        let f = x.f;
        let (u, v) = (dx.val(), dy.val());
        let inv = (&u * &v % &f.p).modinv(&f.p).unwrap_or_default();
        let a = f.var(x.val() * v * &inv % &f.p);
        let b = f.var(y.val() * u * inv % &f.p);
        (dx * a).eq(x);
        (dy * b).eq(y);
        Self(a, b)
    }
    fn add(self, b: Self, duv: F<'a>) -> Self {
        let Self(x, y) = self;
        let [ny, nx] = F::pair([x, y], [b.0, b.1], false);
        let t = x * y * duv;
        let one = x.f.k(1);
        Self::quotients(nx, ny, one + t, one - t)
    }
    fn times8(mut self) -> Self {
        for _ in 0..3 {
            let Self(x, y) = self;
            let (xx, yy) = (x.sq(), y.sq());
            // On the curve 1 + d*x²*y² = y² - x².
            let dx = yy - xx;
            self = Self::quotients((x * y).twice(), xx + yy, dx, x.f.k(2) - dx);
        }
        self
    }
    fn eq(self, b: Self) {
        self.0.eq(b.0);
        self.1.eq(b.1);
    }
}

pub(super) fn prove(c: &Circuit, slot: u64, leaders: &[Leader]) -> Result<u16> {
    records(
        c,
        leader(slot)?,
        leaders.iter().map(|l| (&l.signature, &l.root)),
        32,
    )
}

pub(super) fn records<'a>(
    c: &Circuit,
    key: Digest,
    records: impl ExactSizeIterator<Item = (&'a [u8; 64], &'a Digest)>,
    len: usize,
) -> Result<u16> {
    let n = records.len();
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
    for (sig, root) in records {
        if Nat::from_bytes_le(&sig[32..]) >= scalar.p {
            return Err("noncanonical Ed25519 S".into());
        }
        let mut data = zeroize::Zeroizing::new([0; 96]);
        let row = if c.signatures == Signatures::Public {
            data[..64].copy_from_slice(sig);
            data[64..].copy_from_slice(root);
            c.row("ed25519_leader", || sha::leader(&key, &scalar.p), &data[..])
        } else {
            data[..32].copy_from_slice(root);
            data[32..].copy_from_slice(sig);
            let p = c.row(
                "ed25519_message",
                || sha::ed25519(&key, &scalar.p, false, len),
                &data[..],
            );
            at(p, 256)
        };
        let hash: [u8; 64] = Sha512::new()
            .chain_update(&sig[..32])
            .chain_update(key)
            .chain_update(&root[..len])
            .finalize()
            .into();
        let (wide, h) = scalar.reduce(&hash);
        c.copy(Port(row.0, row.1, sha::DIGEST), wide, 512);
        let (x, y) = if c.signatures == Signatures::Relation {
            Point::default()
        } else {
            decompress(&f.p, &d.val(), sig[..32].try_into()?)?
        };
        let r = Edwards(f.var(x), f.var(y));
        c.copy(r.1.port, row, 255);
        c.bit(at(r.1.port, 255), false);
        c.copy(r.0.port, at(row, 255), 1);
        let xx = r.0.sq();
        let yy = r.1.sq();
        (yy - xx).eq(f.k(1) + d * xx * yy);
        let mut acc: Option<Edwards<'_>> = None;
        let hbytes = h.bytes();
        for i in 0..64 {
            let j = (sig[32 + i / 2] >> (4 * (i % 2))) & 15;
            let k = (hbytes[i / 2] >> (4 * (i % 2))) & 15;
            let addr = (i << 8) | ((k as usize) << 4) | (j as usize);
            let [x_val, y_val, duv] = &joint[addr];
            let mut words = [0u64; 13];
            let mut writer = Row {
                data: &mut words,
                pos: 0,
            };
            for v in &joint[addr] {
                let mut digits = v.iter_u64_digits();
                for _ in 0..4 {
                    writer.put(digits.next().unwrap_or(0), 64);
                }
            }
            writer.put(u64::from(j), 4);
            writer.put(u64::from(k), 4);
            writer.put(i as u64, 6);
            writer.pointer(addr as u64, 14);
            let port = c.words("ed25519_straus", lookup, &words);
            if port.1 == 0 {
                let rom_id = c.rom(spliff_core::ShoutRomSpec {
                    name: "ed25519_straus_rom".into(),
                    log_entries: 14,
                    value_cols: rom_cols(&joint),
                    reader_table: port.0,
                    addr_chunks: straus_ptr(),
                    virtual_out_id: 0,
                });
                for col in 0..24u16 {
                    c.edges.borrow_mut().push(WireLink::Rom(
                        rom_id,
                        col,
                        2 + 32 * u32::from(col),
                        32,
                    ));
                }
            }
            c.copy(at(row, 256 + 4 * i), at(port, 768), 4);
            c.copy(at(h.port, 4 * i), at(port, 772), 4);
            if row.1 == 0 {
                for (start, count) in stride_runs(n) {
                    let p = Port(port.0, port.1 + 64 * start, port.2 + 776);
                    c.edges.borrow_mut().push(if count == 1 {
                        WireLink::Pin(p, 6, i as u64)
                    } else {
                        WireLink::PinStride(p, 6, i as u64, count, 64)
                    });
                }
            }
            let x = f.from_port(port, x_val.clone());
            let y = f.from_port(at(port, 256), y_val.clone());
            let point = Edwards(x, y);
            acc = Some(match acc {
                None => point,
                Some(prev) => prev.add(point, f.from_port(at(port, 512), duv.clone())),
            });
        }
        // Match verify_strict: acc == R and 8*R is not a small-order point.
        acc.unwrap().eq(r);
        let r8 = r.times8();
        r8.0.inv();
    }
    Ok(c.table_id(if c.signatures == Signatures::Public {
        "ed25519_leader"
    } else {
        "ed25519_message"
    }))
}

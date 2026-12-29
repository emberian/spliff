//! Statement -> committed columns -> two quadratic reductions -> one
//! batched linear opening. No witness-dependent transcript summaries.
use crate::{
    field::*,
    freivalds_zk::{self as fv, Adjoint, Eq},
    metal,
    moe_transformer::*,
    ntt::*,
    outer::*,
    positive_cone::*,
    sumcheck::{self as sc, Pair},
    terminal,
    transcript::*,
};
use rayon::prelude::*;
pub struct Offline {
    pub bits: Vec<u32>,
    pub cols: Vec<Vec<i64>>,
    pub root: Root,
}
impl Offline {
    pub fn new(m: &Model, constant_time_zk: bool) -> Self {
        let bits = metal::weights(m);
        let cols = blinds(m.k);
        let key = Key::new("bit columns", m.h + BLIND);
        let mask = constant_time_zk.then(|| metal::public_mask(m, None, m.h * m.k));
        let root = Root::seal(
            "weights",
            cm_digits(&metal::commit(&key, &bits, &cols, mask.as_deref())),
            !constant_time_zk,
        );
        Self { bits, cols, root }
    }
    pub fn bytes(&self, m: &Model) -> Vec<u8> {
        let mut v = m.sh.bytes();
        for x in &self.root.image {
            v.extend(x.to_le_bytes());
        }
        v
    }
}
pub fn request(p: &[usize], o: &[usize]) -> Vec<u8> {
    let mut v = b"SPREQ001".to_vec();
    for a in [p, o] {
        v.extend((a.len() as u32).to_le_bytes());
        for &x in a {
            v.extend((x as u32).to_le_bytes());
        }
    }
    v
}
pub fn public_model(s: &[u8]) -> Check<(Model, Root)> {
    let sh = std::iter::once(Shape::SMALL)
        .chain(Shape::scaling())
        .find(|v| s.starts_with(&v.bytes()))
        .or_else(|| Shape::from_header(s))
        .ok_or("model shape or table")?;
    let m = Model::new(sh, None);
    let d = &s[sh.bytes().len()..];
    if d.len() != C * 8 {
        return Err("model digest size");
    }
    let image: Vec<_> = d
        .chunks_exact(8)
        .map(|a| u64::from_le_bytes(a.try_into().unwrap()))
        .collect();
    if image.iter().any(|&v| v >= P) {
        return Err("model encoding");
    }
    let root = Root::public("weights", m.k * 4 * C, image);
    Ok((m, root))
}
fn unpack(s: &[u8], q: &[u8]) -> Check<(Model, Root, Vec<usize>, Vec<usize>)> {
    let (m, root) = public_model(s)?;
    let (p, o) = parse_request(m.sh, q)?;
    Ok((m, root, p, o))
}
pub fn parse_request(sh: Shape, q: &[u8]) -> Check<(Vec<usize>, Vec<usize>)> {
    let word = |a: &[u8], i: usize| u32::from_le_bytes(a[i..i + 4].try_into().unwrap()) as usize;
    if q.len() < 16 || !q.starts_with(b"SPREQ001") {
        return Err("request header");
    }
    let n = word(q, 8);
    if !(1..=128).contains(&n) || q.len() < 16 + n * 4 {
        return Err("prompt length");
    }
    let k = word(q, 12 + n * 4);
    if !(1..=16).contains(&k) || n + k > 129 || q.len() != 16 + 4 * (n + k) {
        return Err("output length");
    }
    let p: Vec<_> = (0..n).map(|i| word(q, 12 + 4 * i)).collect();
    let o: Vec<_> = (0..k).map(|i| word(q, 16 + 4 * (n + i))).collect();
    if p.iter().chain(&o).any(|&a| a >= sh.vocab) {
        return Err("token range");
    }
    Ok((p, o))
}
pub fn verify(model: &[u8], q: &[u8], proof: Vec<u8>) -> Check<()> {
    let (m, root, p, o) = unpack(model, q)?;
    let mut tr = Tape::new(Some(proof), model, q);
    let (_, c) = run(&m, &p, o.len(), Mode::Verify, Some(&o));
    combined(&mut tr, &m, c, &[], &[], root)
}
pub fn prove(
    m: &Model,
    off: &Offline,
    p: &[usize],
    k: usize,
    options: ProverOptions,
) -> Check<(Vec<usize>, Vec<u8>)> {
    let (o, c) = run(m, p, k, Mode::Prove, None);
    let mut tr = Tape::new(None, &off.bytes(m), &request(p, &o));
    tr.options = options;
    combined(&mut tr, m, c, &off.bits, &off.cols, off.root.clone())?;
    Ok((o, tr.bytes))
}
fn blinds(k: usize) -> Vec<Vec<i64>> {
    (0..k)
        .into_par_iter()
        .map(|_| {
            let mut v = vec![];
            hide(&mut v);
            v
        })
        .collect()
}
struct Blinds {
    u: F,
    v: F,
    delta: F,
    mask: Vec<Pair>,
}
impl Blinds {
    fn new(t: &Tape, n: usize, data: &mut Vec<i64>, zero: bool) -> Self {
        if !t.is_proving() {
            return Self {
                u: ZERO,
                v: ZERO,
                delta: ZERO,
                mask: vec![],
            };
        }
        let mut rng = Coins::secret();
        let s = Self {
            u: rng.f(),
            v: rng.f(),
            delta: if zero { ZERO } else { rng.f() },
            mask: sc::rand_mask(&mut rng, log(n)),
        };
        for x in [s.u, s.v, s.delta] {
            encode_f(data, x);
        }
        encode_mask(data, &s.mask);
        s
    }
    fn size(n: usize) -> usize {
        36 + 24 * log(n)
    }
}
struct Mix {
    a: F,
    b: F,
    sparse: Vec<(usize, F)>,
}
fn tie(
    tr: &mut Tape,
    end: &sc::End,
    n: usize,
    extra: &mut Form,
    off: usize,
    linear: F,
) -> Check<Mix> {
    let x = tr.send(end.last[0])?;
    let y = tr.send(end.last[1])?;
    let mut r = tr.coins("two endpoints and Libra");
    let a = r.f();
    let b = r.f();
    let d = r.f();
    let e = Eq::new(&end.r);
    let len = Blinds::size(n);
    let mut sparse = Vec::new();
    if tr.is_proving() {
        let v = &mut extra.t[off..];
        add_f(v, 0, a * e.at(n - 2));
        add_f(v, 12, b * e.at(n - 1));
        if linear != ZERO {
            add_f(v, 24, d - linear.scale(1 << log(n)));
        }
        add_mask(&mut v[36..], &end.r, d);
    } else {
        let mut tmp = vec![ZERO; len];
        add_f(&mut tmp, 0, a * e.at(n - 2));
        add_f(&mut tmp, 12, b * e.at(n - 1));
        if linear != ZERO {
            add_f(&mut tmp, 24, d - linear.scale(1 << log(n)));
        }
        add_mask(&mut tmp[36..], &end.r, d);
        sparse.extend(
            tmp.into_iter()
                .enumerate()
                .filter(|(_, v)| *v != ZERO)
                .map(|(i, v)| (off + i, v)),
        );
    }
    extra.v += a * x + b * y + d * (end.value - x * y);
    Ok(Mix { a, b, sparse })
}
#[cfg(target_arch = "wasm32")]
use crate::simd::bin1_verifier_dot;
#[cfg(not(target_arch = "wasm32"))]
fn bin1_verifier_dot(seed: &[u8; 32], h: usize, jy: &[F], rows: &[F]) -> F {
    const STRIPE: usize = 1024;
    assert_eq!(jy.len(), 256);
    assert_eq!(rows.len(), h);
    assert_eq!(h % 64, 0);
    let stream = blake3::Hasher::new_keyed(seed).finalize_xof();
    rows.par_chunks(STRIPE)
        .enumerate()
        .map(|(i, stripe)| {
            let tabs: Vec<_> = stripe
                .chunks_exact(8)
                .map(crate::contract::subsets)
                .collect();
            let mut reader = stream.clone();
            let mut buf = [0u8; STRIPE / 4];
            let used = &mut buf[..stripe.len() / 4];
            let mut total = ZERO;
            for (b, &weight) in jy.iter().enumerate() {
                reader.set_position(((b * h + i * STRIPE) / 4) as u64);
                reader.fill(used);
                let mut plus = [0u128; 3];
                let mut minus = [0u128; 3];
                for (group, masks) in tabs.chunks_exact(8).zip(used.chunks_exact(16)) {
                    for j in 0..8 {
                        let a = group[j][masks[j] as usize];
                        let b = group[j][masks[j + 8] as usize];
                        for k in 0..3 {
                            plus[k] += a.0[k] as u128;
                            minus[k] += b.0[k] as u128;
                        }
                    }
                }
                total += weight * (F(plus.map(reduce_u128)) - F(minus.map(reduce_u128)));
            }
            total
        })
        .reduce(|| ZERO, |a, b| a + b)
}

fn pull_projection(j: &[u32], h: usize, b: &[F]) -> Vec<F> {
    // Transpose eight Bin1 rows at a time. Each byte indexes all
    // subset sums of eight coefficients, one lookup per sign plane.
    fn transpose(mut x: u64) -> u64 {
        for (shift, mask) in [
            (7, 0x00aa00aa00aa00aa),
            (14, 0x0000cccc0000cccc),
            (28, 0x00000000f0f0f0f0),
        ] {
            let t = (x ^ (x >> shift)) & mask;
            x ^= t ^ (t << shift);
        }
        x
    }
    let mut v = vec![ZERO; h];
    let step = h / 16;
    let tables: Vec<_> = b.chunks_exact(8).map(crate::contract::subsets).collect();
    v.par_chunks_mut(2048)
        .enumerate()
        .for_each(|(block, chunk)| {
            for (keys, table) in j.chunks_exact(step * 8).zip(&tables) {
                for (k, dst) in chunk.chunks_mut(32).enumerate() {
                    let i = block * 64 + k;
                    for (t, part) in dst.chunks_mut(8).enumerate() {
                        let get = |sign| {
                            transpose(u64::from_le_bytes(std::array::from_fn(|l| {
                                (keys[l * step + 2 * i + sign] >> (8 * t)) as u8
                            })))
                            .to_le_bytes()
                        };
                        let a = get(0usize);
                        let b = get(1usize);
                        for (k, x) in part.iter_mut().enumerate() {
                            *x += table[a[k] as usize] - table[b[k] as usize];
                        }
                    }
                }
            }
        });
    v
}
// Count only online activation data, including its public tail padding.
// Do not examine any private bits to report the public-only schedule.
fn report_skips(c: &Cone, packed: &[u32], live: Option<&[u8]>) {
    let rings = packed.len() / 8;
    let skipped = |i: usize| match live {
        Some(mask) => mask[i] == 0,
        None => packed[8 * i..8 * i + 8].iter().all(|&x| x == 0),
    };
    let zero = (0..rings).filter(|&i| skipped(i)).count();
    let words = match live {
        Some(mask) => mask.iter().map(|x| x.count_zeros() as usize).sum(),
        None => packed.iter().filter(|&&x| x == 0).count(),
    };
    println!("activation_rings={rings} skipped_rings={zero} skip_pct={:.3} skipped_words={words} word_skip_pct={:.3}",
        100. * zero as f64/rings as f64,100. * words as f64/packed.len() as f64);
    if c.report_routed(packed, live) {
        return;
    }
    // The selected-input cells for each matrix are contiguous. Drop
    // partial rings at both ends to exclude neighboring cells.
    let mut routed = 0;
    let mut inactive = 0;
    for g in c.gemms.iter().filter(|g| g.matrices.len() > 1) {
        for col in &g.inputs {
            let first = c.cells[col[0].i as usize];
            let last = c.cells[col.last().unwrap().i as usize];
            let start = (first.start as usize * c.lanes()).div_ceil(D);
            let end = (last.start + last.bits) as usize * c.lanes() / D;
            routed += end - start;
            inactive += (start..end).filter(|&i| skipped(i)).count();
        }
    }
    if routed != 0 {
        println!(
            "routed_input_rings={routed} routed_skipped_rings={inactive} routed_skip_pct={:.3}",
            100. * inactive as f64 / routed as f64
        );
    }
}
pub(crate) fn combined(
    tr: &mut Tape,
    m: &Model,
    mut graph: impl std::borrow::BorrowMut<Cone>,
    model_bits: &[u32],
    model_cols: &[Vec<i64>],
    model_root: Root,
) -> Check<()> {
    let c = graph.borrow_mut();
    let h = m.h;
    let d = c.lanes();
    let k = (m.k + (c.bits * d).div_ceil(h)).next_multiple_of(64);
    let n = k * h;
    let key = if tr.is_proving() {
        Key::new("bit columns", h + BLIND)
    } else {
        Key::verifier("bit columns", h + BLIND)
    };
    let mut data = vec![];
    let mut bits = vec![];
    let mut w = vec![];
    let schedule = (tr.is_proving() && tr.options.constant_time_zk)
        .then(|| metal::public_mask(m, Some(&c), n));
    if tr.is_proving() {
        let start = model_bits.len();
        bits.resize(n / 32, 0);
        bits[..start].copy_from_slice(model_bits);
        metal::activations_into(&c, &mut bits[start..start + c.bits * d / 32]);
        c.pack_routed(&mut bits[start..]);
        let mut act = blinds(k - m.k);
        let live = schedule.as_deref().map(|v| &v[start / 8..]);
        if tr.options.report_skips {
            report_skips(&c, &bits[start..], live);
        }
        data = cm_digits(&metal::commit(&key, &bits[start..], &act, live));
        w.reserve_exact(k);
        w.extend_from_slice(model_cols);
        w.append(&mut act);
    }
    let u1 = Root::send(tr, "activations", 4 * C * (k - m.k), data)?;
    let bin1_seed = tr.seed("Bin1");
    let j = if tr.is_proving() {
        metal::projection(&bin1_seed, h)
    } else {
        Vec::new()
    };
    let circuit = fv::count(&c, m);
    let gheight = n / 64;
    let n1 = n + 2;
    let n2 = circuit + gheight + 2;
    let mut data = vec![];
    if tr.is_proving() {
        let (gram, proj) = metal::stats(&bits, h, &j, schedule.as_deref());
        for x in gram {
            digits(&mut data, x as i64, 2);
        }
        for x in proj {
            digits(&mut data, x as i64, 2);
        }
    }
    let b0 = 2 * (4096 + k * 256);
    let b1 = b0 + Blinds::size(n1);
    let mb = Blinds::new(tr, n1, &mut data, true);
    let mg = Blinds::new(tr, n2, &mut data, false);
    let aux_len = b1 + Blinds::size(n2);
    let mask = LinearMask::append(tr, n, aux_len, &mut data);
    let aux = Root::send(tr, "Gram Bin1 Libra", mask.len(n), data)?;
    tr.profile("commitments");
    let mut extra = Form::empty(if tr.is_proving() { aux_len } else { 0 });
    let seed = tr.seed("Freivalds18 and circuit");
    let mut rng = tr.coins("V6 V7 Bin1 booleanity");
    let mut rand = |n| (0..n).map(|_| rng.f()).collect::<Vec<_>>();
    let ga = rand(64);
    let gb = rand(64);
    // V6 checks sum_j B[i,j] = Gram[i,i] separately from the bilinear
    // Gram projection. Both sides use the same fresh per-row coefficient.
    let lin = rand(64);
    let jy = rand(256);
    let jc = rand(k);
    let sr = rand(log(n1));
    let end = crate::contract::bitness(tr, n, &bits, &sr, &mb.mask, mb.u, mb.v)?;
    tr.profile("bitness");
    let bit = tie(tr, &end, n1, &mut extra, b0, ZERO)?;
    let bit_r = end.r;
    let coeff = fv::Coeff::draw(&c, m, seed);
    let (claim, end) = fv::quadratic(
        tr, c, m, &coeff, n2, &bits, &ga, &gb, &mg.mask, mg.delta, mg.u, mg.v,
    )?;
    tr.profile("quadratic");
    let linear = tr.coins("initial product claim").f();
    let mix = tie(tr, &end, n2, &mut extra, b1, linear)?;
    extra.v -= linear * claim;
    if tr.is_proving() {
        for i in 0..64 {
            for (l, &y) in gb.iter().enumerate() {
                let mut v = -linear * ga[i] * y;
                if i == l {
                    v -= linear * lin[i];
                }
                let off = 2 * (64 * i + l);
                extra.t[off] += v;
                extra.t[off + 1] += v.scale(RADIX);
            }
        }
        extra.t[8192..b0]
            .par_chunks_exact_mut(512)
            .zip(&jc)
            .for_each(|(dst, &x)| {
                let c = -linear * x;
                for (t, &y) in dst.chunks_mut(2).zip(&jy) {
                    let v = c * y;
                    t[0] = v;
                    t[1] = v.scale(RADIX);
                }
            });
    } else {
        extra.sparse.extend(bit.sparse);
        extra.sparse.extend(mix.sparse);
        extra.gram_bin1 = Some(crate::outer::GramBin1Extra {
            linear,
            ga: ga.clone(),
            gb: gb.clone(),
            lin: lin.clone(),
            jc: jc.clone(),
            jy: jy.clone(),
        });
    }
    let proj = if tr.is_proving() {
        pull_projection(&j, h, &jy)
    } else {
        Vec::new()
    };
    tr.profile("projection");
    let ed = log(d);
    let offset = circuit / d;
    let stride = gheight / d;
    let e = Eq::new(&end.r[ed..]);
    let low = eq(&end.r[..ed]);
    let mut form = Form::empty(0);
    let ey = eq(&bit_r[log(h)..]);
    let sy = eq(&sr[log(h)..]);
    form.v = bit.b * ey[..k].iter().copied().fold(ZERO, |x, y| x + y);
    let mut packed = None;
    if !tr.is_proving() {
        let mut p = crate::contract::Point::read(tr, n, h, d)?;
        let mut bx = ONE;
        let mut bit_rows = ONE;
        for ((&x, &y), &z) in bit_r.iter().zip(&sr).zip(&p.r).take(log(h)) {
            bx = bx * ((ONE - x) * (ONE - y) * (ONE - z) + x * y * z);
            bit_rows = bit_rows * ((ONE - x) * (ONE - z) + x * z);
        }
        let mut by = ZERO;
        for i in 0..k {
            by += ey[i] * sy[i] * p.cols[i];
        }
        p.total += bit.a * bx * by + bit.b * bit_rows * sc::dot(&ey[..k], &p.cols[..k]);
        p.total +=
            linear * bin1_verifier_dot(&bin1_seed, h, &jy, &p.rows) * sc::dot(&jc, &p.cols[..k]);
        let blocks = k / 64;
        let scale = sc::dot(&p.low, &low);
        let r = eq(&p.r[ed..log(h)]);
        #[cfg(target_arch = "wasm32")]
        tr.profile("bin1");
        let g: Vec<_> = (0..blocks)
            .into_par_iter()
            .map(|j| {
                scale
                    * r.iter()
                        .enumerate()
                        .fold(ZERO, |s, (i, &u)| s + u * e.at(offset + j * r.len() + i))
            })
            .collect();
        for a in 0..64 {
            let t = &p.cols[a * blocks..(a + 1) * blocks];
            p.total += (mix.a * ga[a] + mix.b * gb[a]) * sc::dot(&g, t)
                + linear * lin[a] * t.iter().copied().fold(ZERO, |a, b| a + b);
        }
        form.point = Some(p);
    } else {
        use crate::contract::{Packed, Term};
        let mut terms = vec![];
        let len = n / d;
        let u = Eq::new(&bit_r[ed..]);
        let v = Eq::new(&sr[ed..]);
        let lowb = eq(&bit_r[..ed]);
        let lows = eq(&sr[..ed]);
        let high = |f: &(dyn Fn(usize) -> F + Sync)| {
            (0..len)
                .into_par_iter()
                .with_min_len(4096)
                .map(f)
                .collect::<Vec<F>>()
        };
        terms.push(Term {
            start: 0,
            lo: lowb.iter().zip(lows).map(|(&x, y)| bit.a * x * y).collect(),
            hi: high(&|i| u.at(i) * v.at(i)),
        });
        terms.push(Term {
            start: 0,
            lo: lowb.iter().map(|&x| bit.b * x).collect(),
            hi: high(&|i| u.at(i)),
        });
        let factors: Vec<_> = (0..64).map(|a| mix.a * ga[a] + mix.b * gb[a]).collect();
        terms.push(Term {
            start: 0,
            lo: low,
            hi: high(&|i| factors[i / stride] * e.at(offset + i % stride)),
        });
        terms.push(Term {
            start: 0,
            lo: vec![linear; d],
            hi: high(&|i| lin[i / stride]),
        });
        packed = Some(Packed {
            bits,
            live: schedule,
            d,
            terms,
            routed_proj: Default::default(),
            spikes: vec![],
            projection: proj,
            columns: jc.into_iter().map(|x| linear * x).collect(),
        });
    }
    #[cfg(target_arch = "wasm32")]
    tr.profile("gram");
    fv::adjoint(
        &c,
        m,
        coeff,
        Adjoint {
            r: &end.r,
            a: mix.a,
            b: mix.b,
            linear,
            f: &mut form,
            packed: packed.as_mut(),
        },
    );
    drop(graph);
    let batch = Batch {
        key,
        cols: w,
        roots: vec![(m.k, model_root), (k - m.k, u1), (0, aux)],
        packed,
        mask,
        extra,
    };
    tr.profile("circuit");
    let first = batch.reduce(tr, form)?;
    tr.profile("bit-column-fold");
    let second = digit_hop(tr, first, 2)?;
    tr.profile("digit-fold-2");
    let mut last = digit_hop(tr, second, 3)?;
    tr.profile("digit-fold-3");
    if last.len > 400_000 {
        last = digit_hop(tr, last, 4)?;
        tr.profile("digit-fold-4");
    }
    terminal::open(tr, last)
}
#[test]
fn roundtrip() {
    let m = Model::new(Shape::SMALL, Some([7; 32]));
    let off = Offline::new(&m, false);
    let p = [3, 1, 7];
    let (o, b) = prove(&m, &off, &p, 2, ProverOptions::default()).unwrap();
    eprintln!("bytes {}", b.len());
    verify(&off.bytes(&m), &request(&p, &o), b).unwrap();
}

#[test]
fn controls() {
    let mut model = Model::new(Shape::SMALL, Some([4; 32]));
    let p = [1, 4];
    let offline = Offline::new(&model, false);
    let digest = offline.bytes(&model);
    let (o, b) = prove(&model, &offline, &p, 1, ProverOptions::default()).unwrap();
    let q = request(&p, &o);
    verify(&digest, &q, b.clone()).unwrap();
    let reject = |name: &str, s: &[u8], r: &[u8], v: Vec<u8>| {
        let error = verify(s, r, v).expect_err(name);
        eprintln!("{name} rejected ({error})");
    };
    let mut bad = digest.clone();
    let j = bad.len() - 8;
    bad[j] ^= 1;
    reject("wrong model commitment", &bad, &q, b.clone());
    reject("prompt", &digest, &request(&[1, 2], &o), b.clone());
    reject("truncated", &digest, &q, b[..b.len() - 1].to_vec());
    let mut v = b.clone();
    v.push(0);
    reject("trailing byte", &digest, &q, v);
    let mut v = b.clone();
    v[..5].copy_from_slice(&((1u64 << 36) - 303).to_le_bytes()[..5]);
    assert_eq!(verify(&digest, &q, v), Err("noncanonical commitment"));
    let mut v = b.clone();
    // Two packed rank-six roots precede the first cubic field element.
    v[3456..3464].copy_from_slice(&P.to_le_bytes());
    assert_eq!(verify(&digest, &q, v), Err("noncanonical field element"));
    let mut v = b.clone();
    let i = v.len() - 6;
    v[i] ^= 1;
    reject("terminal response", &digest, &q, v);
    for name in [
        "weight",
        "activation",
        "router",
        "exp",
        "silu",
        "non-argmax",
    ] {
        if name == "weight" {
            let m = &mut model.mats[1];
            let j = m.w.iter().position(|&u| u == -3).unwrap();
            m.w[j] = -2;
            m.fp[j] = -2.;
        }
        let (mut out, mut c) = run(&model, &p, 1, Mode::Prove, None);
        match name {
            "weight" => {}
            "activation" => {
                let i = c.gemms[0].outputs[0].i;
                c.values[i as usize] ^= 1;
            }
            "router" => {
                let i = c.selections[0] as usize;
                let row = &mut c.values[i..i + model.sh.experts];
                row.rotate_left(1);
            }
            "exp" | "silu" => {
                let i = c
                    .lookups
                    .iter()
                    .find(|l| l.silu == (name == "silu"))
                    .unwrap()
                    .out;
                c.values[i as usize] ^= 1;
            }
            "non-argmax" => {
                let scores = &c.gemms.last().unwrap().outputs;
                let start = (c.tokens.len() - 1) * c.cells.len();
                let score = |j: usize| c.values[start + scores[j].i as usize];
                out[0] = (0..scores.len()).min_by_key(|&j| score(j)).unwrap();
                assert!(score(out[0]) < score(o[0]));
                // Generate the honest graph, then change the claimed token.
                // The verifier compiles the false pin from its own request.
            }
            _ => unreachable!(),
        }
        let req = request(&p, &out);
        let mut tr = Tape::new(None, &digest, &req);
        tr.inject = true;
        combined(
            &mut tr,
            &model,
            c,
            &offline.bits,
            &offline.cols,
            offline.root.clone(),
        )
        .unwrap();
        reject(name, &digest, &req, tr.bytes);
        if name == "weight" {
            model = Model::new(Shape::SMALL, Some([4; 32]));
        }
    }
}

#[test]
fn bin1_transpose() {
    let h = 1024;
    let seed = [33; 32];
    let key = metal::projection(&seed, h);
    let mut r = Coins::new(&[67; 32]);
    let y: Vec<_> = (0..256).map(|_| r.f()).collect();
    let rows: Vec<_> = (0..h).map(|_| r.f()).collect();
    let pulled = pull_projection(&key, h, &y);
    assert_eq!(bin1_verifier_dot(&seed, h, &y, &rows), sc::dot(&pulled, &rows));
    for (i, x) in pulled.into_iter().enumerate() {
        let mut v = ZERO;
        for (j, &f) in y.iter().enumerate() {
            let k = (j * h + i) / 32 * 2;
            v += f.times(((key[k] >> (i % 32)) & 1) as i64 - ((key[k + 1] >> (i % 32)) & 1) as i64);
        }
        assert_eq!(x, v);
    }
}

#[test]
fn identical_proof_with_public_and_audit_schedules() {
    // The isolated worker also supplies all Rayon column blinds. Production
    // proof calls always draw fresh coins and should differ byte-for-byte.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let run_once = |constant_time_zk| {
        pool.install(|| {
            crate::gaussian::REPLAY.set(Some(blake3::Hasher::new_keyed(&[92; 32]).finalize_xof()));
            let m = Model::new(Shape::SMALL, Some([43; 32]));
            let off = Offline::new(&m, constant_time_zk);
            let p = [4, 0, 3];
            let (o, bytes) = prove(
                &m,
                &off,
                &p,
                2,
                ProverOptions {
                    constant_time_zk,
                    report_skips: false,
                },
            )
            .unwrap();
            crate::gaussian::REPLAY.set(None);
            let model = off.bytes(&m);
            verify(&model, &request(&p, &o), bytes.clone()).unwrap();
            (model, o, bytes)
        })
    };
    let (m, o, b) = run_once(false);
    let (mc, oc, bc) = run_once(true);
    assert_eq!(o, oc);
    assert!(m == mc, "model commitment differs");
    assert!(
        b == bc,
        "proof differs at {:?}",
        b.iter().zip(&bc).position(|(x, y)| x != y)
    );
}
